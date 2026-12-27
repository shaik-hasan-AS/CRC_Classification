#!/usr/bin/env python3
"""
Post-training CPU-only (zero GPU) evaluation suite for:
  Plain CNN (base_channels=47, 960,830 params, 0.716545 GMACs) + MobileNetV2 KD (seed 42).

Runs strictly on CPU (CUDA_VISIBLE_DEVICES=""):
  1. ONNX FP32 export + static INT8 QDQ PTQ (500 NCT-100K seed-42 calib patches),
     evaluated on all 7,180 unmasked CRC-VAL-HE-7K images + isolated 1-thread latency & RSS
     (exact Batch 2 protocol).
  2. Frozen zero-shot TSR-CRC Test-set2 evaluation (20,000 Aligned-8 + 22,500 9-Class sensitivity)
     (exact Batch 3 protocol).
  3. Paired exact McNemar comparisons vs seed-42 MedLite-CRC, Plain CNN C=32, Width-Only C=33,
     and ShuffleNetV2 (TSR-CRC).

Consumes 0.00000 GPU hours and preserves all prior batch directories untouched.
"""

import csv
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import CLASS_TO_IDX, CRC_CLASSES, CRCDataset
from data.transforms import get_val_transforms
from models.medlite_crc import build_model

OUT_DIR = REPO_ROOT / "results"
CFG_PATH = REPO_ROOT / "configs/kd_plain_c47_seed42.yaml"
CKPT_PATH = REPO_ROOT / "outputs/checkpoints_plain_c47_kd_seed42/checkpoints/ckpt_epoch054_acc0.9948.pt"
ONNX_DIR = REPO_ROOT / "outputs/onnx_exports_round2"
ONNX_DIR.mkdir(parents=True, exist_ok=True)

TSR_DATA_DIR = REPO_ROOT / "data/TSR-CRC-Test-set2"
TSR_TO_NCT_9 = {
    "ADI": "ADI",
    "BAC": "BACK",
    "DEB": "DEB",
    "LYM": "LYM",
    "MUC": "MUC",
    "MUS": "MUS",
    "NOR": "NORM",
    "STR": "STR",
    "TUM": "TUM",
}
ALIGNED_8 = ["ADI", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
ALIGNED_8_IDX = [CLASS_TO_IDX[c] for c in ALIGNED_8]
ALL_9_IDX = list(range(9))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _CalibReader(CalibrationDataReader):
    def __init__(self, samples_np):
        self.samples = samples_np
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.samples):
            return None
        batch = {"input": self.samples[self.idx][None, ...]}
        self.idx += 1
        return batch

    def rewind(self):
        self.idx = 0


def measure_isolated_rss_and_latency(onnx_path: str, warmup: int = 50, iters: int = 500) -> dict:
    code = f"""
import json, os, resource, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import onnxruntime as ort

def get_rss_mib():
    vmrss_kib = None
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                vmrss_kib = int(line.split()[1])
                break
    ru_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return vmrss_kib / 1024.0, ru_kib / 1024.0

pre_vm, _ = get_rss_mib()
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
sess = ort.InferenceSession({onnx_path!r}, sess_options=opts, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
x = np.random.randn(1, 3, 224, 224).astype(np.float32)

for _ in range({warmup}):
    sess.run(None, {{inp_name: x}})

times = np.empty({iters}, dtype=np.float64)
for i in range({iters}):
    t0 = time.perf_counter()
    sess.run(None, {{inp_name: x}})
    times[i] = (time.perf_counter() - t0) * 1000.0

_, peak_ru = get_rss_mib()
print(json.dumps({{
    "pre_load_rss_mib": round(pre_vm, 2),
    "peak_rss_mib": round(peak_ru, 2),
    "delta_rss_mib": round(peak_ru - pre_vm, 2),
    "latency_mean_ms": round(float(times.mean()), 4),
    "latency_std_ms": round(float(times.std()), 4),
}}))
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    return json.loads(out.splitlines()[-1])


def measure_pytorch_cpu_batch1_latency(model: torch.nn.Module, warmup: int = 30, iters: int = 200) -> tuple[float, float]:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        ts = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            ts[i] = (time.perf_counter() - t0) * 1000.0
    torch.set_num_threads(prev_threads)
    return float(ts.mean()), float(ts.std())


def run_pytorch_cpu(pt_model: torch.nn.Module, imgs_np: np.ndarray, batch_size: int = 128) -> np.ndarray:
    pt_model.eval()
    logits = np.empty((len(imgs_np), 9), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i : i + batch_size])
            logits[i : i + len(xb)] = pt_model(xb).numpy()
    return logits


def run_ort_cpu_batch1(onnx_path: str, imgs_np: np.ndarray) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    logits = np.empty((len(imgs_np), 9), dtype=np.float32)
    for i in range(len(imgs_np)):
        logits[i] = sess.run(None, {inp_name: imgs_np[i : i + 1]})[0][0]
    return logits


def metrics_9class(logits: np.ndarray, labels: np.ndarray) -> dict:
    preds = np.argmax(logits, axis=1)
    acc = float(accuracy_score(labels, preds) * 100.0)
    mf1 = float(f1_score(labels, preds, average="macro"))
    wf1 = float(f1_score(labels, preds, average="weighted"))
    per_cls = f1_score(labels, preds, average=None, labels=list(range(9)))
    return {
        "preds": preds,
        "acc_pct": acc,
        "macro_f1": mf1,
        "weighted_f1": wf1,
        "per_class_f1": {CRC_CLASSES[i]: float(per_cls[i]) for i in range(9)},
    }


def parity_summary(ref_logits: np.ndarray, test_logits: np.ndarray) -> dict:
    ref_p = np.argmax(ref_logits, axis=1)
    test_p = np.argmax(test_logits, axis=1)
    diff = np.abs(test_logits - ref_logits)
    mismatches = int(np.sum(ref_p != test_p))
    return {
        "n_samples": int(len(ref_logits)),
        "agreement_pct": float((1.0 - mismatches / len(ref_logits)) * 100.0),
        "mismatched_predictions": mismatches,
        "max_abs_logit_diff": float(np.max(diff)),
        "mean_abs_logit_diff": float(np.mean(diff)),
    }


def eval_logits_slice(logits: np.ndarray, y_true_9: np.ndarray, label_indices: list[int], class_names: list[str]):
    sub_logits = logits[:, label_indices]
    probs = F.softmax(torch.from_numpy(sub_logits), dim=1).numpy()
    rel_preds = np.argmax(sub_logits, axis=1)
    preds = np.array([label_indices[j] for j in rel_preds], dtype=np.int64)

    acc = float(accuracy_score(y_true_9, preds) * 100.0)
    bal_acc = float(recall_score(y_true_9, preds, labels=label_indices, average="macro", zero_division=0) * 100.0)
    mf1 = float(f1_score(y_true_9, preds, labels=label_indices, average="macro", zero_division=0))
    wf1 = float(f1_score(y_true_9, preds, labels=label_indices, average="weighted", zero_division=0))

    p_cls = precision_score(y_true_9, preds, labels=label_indices, average=None, zero_division=0)
    r_cls = recall_score(y_true_9, preds, labels=label_indices, average=None, zero_division=0)
    f_cls = f1_score(y_true_9, preds, labels=label_indices, average=None, zero_division=0)

    idx_map = {g: r for r, g in enumerate(label_indices)}
    y_rel = np.array([idx_map[g] for g in y_true_9], dtype=np.int64)
    auroc = float(roc_auc_score(y_rel, probs, multi_class="ovr", average="macro", labels=list(range(len(label_indices)))))
    cm = confusion_matrix(y_true_9, preds, labels=label_indices)
    out = {
        "acc_pct": acc,
        "balanced_acc_pct": bal_acc,
        "macro_f1": mf1,
        "weighted_f1": wf1,
        "macro_ovr_auroc": auroc,
        "per_class": {
            class_names[i]: {
                "precision": float(p_cls[i]),
                "recall": float(r_cls[i]),
                "f1": float(f_cls[i]),
            }
            for i in range(len(class_names))
        },
    }
    return out, cm, preds


def mcnemar_exact(a_ok: np.ndarray, b_ok: np.ndarray) -> tuple[int, int, float]:
    a_only = int(np.sum(a_ok & (~b_ok)))
    b_only = int(np.sum((~a_ok) & b_ok))
    n_disc = a_only + b_only
    if n_disc == 0:
        return a_only, b_only, 1.0
    res = stats.binomtest(min(a_only, b_only), n_disc, 0.5)
    return a_only, b_only, float(res.pvalue)


def main():
    t0 = time.perf_counter()
    print(f"Plain CNN C=47 Post-Eval CPU | cuda_available={torch.cuda.is_available()} | ort={ort.__version__}", flush=True)

    with open(CFG_PATH) as f:
        m_cfg = yaml.safe_load(f)
    model = build_model(m_cfg)
    ckpt_obj = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt_obj["model_state_dict"])
    model.eval()
    ckpt_sha = sha256_file(CKPT_PATH)
    n_params = sum(p.numel() for p in model.parameters())

    # ------------------------------------------------------------------
    # PART 1: ONNX FP32 & INT8 PTQ Benchmark (Batch 2 exact protocol)
    # ------------------------------------------------------------------
    with open(REPO_ROOT / "configs/onnx_int8_benchmark.yaml") as f:
        base_cfg = yaml.safe_load(f)
    data_cfg = base_cfg["data"]
    onnx_cfg = base_cfg["onnx"]

    tf_cfg = {
        "data": {
            "image_size": data_cfg["image_size"],
            "augmentation": {
                "use_foreground_masking": False,
                "normalize_mean": data_cfg["normalize_mean"],
                "normalize_std": data_cfg["normalize_std"],
            },
        }
    }
    tf = get_val_transforms(tf_cfg)

    print("[PART 1] Preparing 500-patch seed-42 NCT calibration set & 7,180 CRC-VAL-HE-7K...", flush=True)
    full_train = CRCDataset(str(REPO_ROOT / data_cfg["calib_train_dir"]), transform=tf)
    total = len(full_train)
    val_size = int(data_cfg.get("calib_val_split_ratio", 0.2) * total)
    train_size = total - val_size
    gen = torch.Generator().manual_seed(42)
    train_subset, _ = torch.utils.data.random_split(range(total), [train_size, val_size], generator=gen)
    rng = np.random.default_rng(42)
    calib_sel = rng.choice(np.array(train_subset.indices), size=500, replace=False)
    calib_imgs = [full_train[int(i)][0].numpy().astype(np.float32) for i in calib_sel]

    val_ds = CRCDataset(str(REPO_ROOT / data_cfg["eval_dir"]), transform=tf)
    assert val_ds.classes == CRC_CLASSES
    val_imgs_np = np.empty((len(val_ds), 3, 224, 224), dtype=np.float32)
    val_labels = np.empty(len(val_ds), dtype=np.int64)
    for i in range(len(val_ds)):
        x, y = val_ds[i]
        val_imgs_np[i] = x.numpy()
        val_labels[i] = y

    fp32_onnx = str(ONNX_DIR / "Plain_CNN_C47_KD_Seed_42_fp32.onnx")
    int8_onnx = str(ONNX_DIR / "Plain_CNN_C47_KD_Seed_42_int8.onnx")
    dummy = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        model, dummy, fp32_onnx,
        input_names=["input"], output_names=["output"],
        opset_version=int(onnx_cfg.get("opset_version", 18)),
        do_constant_folding=bool(onnx_cfg.get("do_constant_folding", True)),
        dynamo=bool(onnx_cfg.get("dynamo", True)),
    )
    quantize_static(
        model_input=fp32_onnx,
        model_output=int8_onnx,
        calibration_data_reader=_CalibReader(calib_imgs),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )

    pt_logits = run_pytorch_cpu(model, val_imgs_np)
    pt_m = metrics_9class(pt_logits, val_labels)
    fp32_logits = run_ort_cpu_batch1(fp32_onnx, val_imgs_np)
    fp32_m = metrics_9class(fp32_logits, val_labels)
    fp32_par = parity_summary(pt_logits, fp32_logits)
    fp32_iso = measure_isolated_rss_and_latency(fp32_onnx, 50, 500)

    int8_logits = run_ort_cpu_batch1(int8_onnx, val_imgs_np)
    int8_m = metrics_9class(int8_logits, val_labels)
    int8_vs_pt = parity_summary(pt_logits, int8_logits)
    int8_vs_fp32 = parity_summary(fp32_logits, int8_logits)
    int8_iso = measure_isolated_rss_and_latency(int8_onnx, 50, 500)

    fp32_data = f"{fp32_onnx}.data"
    fp32_mb = os.path.getsize(fp32_onnx) / (1024 ** 2)
    fp32_w_mb = os.path.getsize(fp32_data) / (1024 ** 2) if os.path.exists(fp32_data) else 0.0
    int8_mb = os.path.getsize(int8_onnx) / (1024 ** 2)
    pt_lat_ms, pt_lat_std = measure_pytorch_cpu_batch1_latency(model, 30, 200)

    onnx_row = {
        "model_family": "Plain CNN C=47 + KD",
        "seed": 42,
        "params": n_params,
        "gmacs": 0.716545,
        "gflops_2x": 1.433091,
        "checkpoint": str(CKPT_PATH.relative_to(REPO_ROOT)),
        "checkpoint_sha256": ckpt_sha,
        "pytorch_cpu_batch1_ms": round(pt_lat_ms, 4),
        "pytorch_cpu_batch1_std_ms": round(pt_lat_std, 4),
        "pytorch_fp32_acc_pct": round(pt_m["acc_pct"], 4),
        "pytorch_fp32_macro_f1": round(pt_m["macro_f1"], 5),
        "onnx_fp32_acc_pct": round(fp32_m["acc_pct"], 4),
        "onnx_fp32_macro_f1": round(fp32_m["macro_f1"], 5),
        "fp32_pt_ort_agreement_pct": round(fp32_par["agreement_pct"], 4),
        "fp32_pt_ort_mismatches": fp32_par["mismatched_predictions"],
        "fp32_max_abs_logit_diff": f"{fp32_par['max_abs_logit_diff']:.6e}",
        "fp32_graph_mib": round(fp32_mb, 3),
        "fp32_weights_mib": round(fp32_w_mb, 3),
        "fp32_latency_ms": fp32_iso["latency_mean_ms"],
        "fp32_latency_std_ms": fp32_iso["latency_std_ms"],
        "fp32_peak_rss_mib": fp32_iso["peak_rss_mib"],
        "onnx_int8_acc_pct": round(int8_m["acc_pct"], 4),
        "onnx_int8_macro_f1": round(int8_m["macro_f1"], 5),
        "onnx_int8_weighted_f1": round(int8_m["weighted_f1"], 5),
        "int8_vs_fp32_agreement_pct": round(int8_vs_fp32["agreement_pct"], 4),
        "int8_vs_pt_agreement_pct": round(int8_vs_pt["agreement_pct"], 4),
        "int8_size_mib": round(int8_mb, 3),
        "int8_sha256": sha256_file(Path(int8_onnx)),
        "int8_latency_ms": int8_iso["latency_mean_ms"],
        "int8_latency_std_ms": int8_iso["latency_std_ms"],
        "int8_peak_rss_mib": int8_iso["peak_rss_mib"],
    }
    for cls, fv in int8_m["per_class_f1"].items():
        onnx_row[f"int8_f1_{cls}"] = round(fv, 5)

    pd.DataFrame([onnx_row]).to_csv(OUT_DIR / "plain_c47_onnx_benchmark.csv", index=False)
    print(
        f"[ONNX DONE] PT={pt_m['acc_pct']:.2f}% ({pt_lat_ms:.2f} ms) | "
        f"ORT-FP32={fp32_m['acc_pct']:.2f}% ({fp32_iso['latency_mean_ms']:.2f} ms) | "
        f"ORT-INT8={int8_m['acc_pct']:.2f}% F1={int8_m['macro_f1']:.4f} ({int8_iso['latency_mean_ms']:.2f} ms, {int8_mb:.3f} MiB)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PART 2: TSR-CRC Test-set2 Frozen Zero-Shot CPU Evaluation (Batch 3 exact protocol)
    # ------------------------------------------------------------------
    print("[PART 2] Loading 22,500 TSR-CRC Test-set2 images...", flush=True)
    samples = []
    for src_cls in sorted(os.listdir(TSR_DATA_DIR)):
        cdir = TSR_DATA_DIR / src_cls
        if not cdir.is_dir():
            continue
        for fn in sorted(os.listdir(cdir)):
            fp = cdir / fn
            samples.append((f"{src_cls}/{fn}", src_cls, TSR_TO_NCT_9[src_cls], CLASS_TO_IDX[TSR_TO_NCT_9[src_cls]], fp))
    assert len(samples) == 22500

    mean_t = torch.tensor(data_cfg["normalize_mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(data_cfg["normalize_std"], dtype=torch.float32).view(1, 3, 1, 1)
    imgs_u8 = torch.empty((len(samples), 3, 224, 224), dtype=torch.uint8)
    for i, (_, _, _, _, fp) in enumerate(samples):
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            if rgb.size != (224, 224):
                rgb = rgb.resize((224, 224), Image.BILINEAR)
            imgs_u8[i] = torch.from_numpy(np.asarray(rgb, dtype=np.uint8)).permute(2, 0, 1)

    dyn_onnx = str(ONNX_DIR / "Plain_CNN_C47_KD_Seed_42_dyn.onnx")
    torch.onnx.export(
        model,
        torch.randn(2, 3, 224, 224),
        dyn_onnx,
        input_names=["input"],
        output_names=["output"],
        opset_version=18,
        do_constant_folding=True,
        dynamo=True,
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=256)}},
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 0
    sess = ort.InferenceSession(dyn_onnx, sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    x_chk_t = (imgs_u8[:64].float() / 255.0 - mean_t) / std_t
    with torch.inference_mode():
        pt_chk = model(x_chk_t).numpy()
    ort_chk = sess.run(None, {inp_name: x_chk_t.numpy()})[0]
    parity_max_diff = float(np.max(np.abs(pt_chk - ort_chk)))
    assert parity_max_diff < 1e-4, f"Parity failed: {parity_max_diff}"

    t_inf0 = time.perf_counter()
    logits_all = np.empty((len(samples), 9), dtype=np.float32)
    bs = 128
    for s_i in range(0, len(samples), bs):
        xb = ((imgs_u8[s_i : s_i + bs].float() / 255.0 - mean_t) / std_t).numpy()
        logits_all[s_i : s_i + len(xb)] = sess.run(None, {inp_name: xb})[0]
    inf_wall_s = time.perf_counter() - t_inf0

    y_all_9 = np.array([s[3] for s in samples], dtype=np.int64)
    src_cls_arr = np.array([s[1] for s in samples])
    mask_aligned8 = src_cls_arr != "BAC"
    y_aligned8 = y_all_9[mask_aligned8]

    logits_a8 = logits_all[mask_aligned8]
    m_a8, cm_a8, preds_a8 = eval_logits_slice(logits_a8, y_aligned8, ALIGNED_8_IDX, ALIGNED_8)
    preds_9_on_a8 = np.argmax(logits_a8, axis=1)
    acc_9_on_a8 = float(accuracy_score(y_aligned8, preds_9_on_a8) * 100.0)
    back_spill_pct = float(np.mean(preds_9_on_a8 == CLASS_TO_IDX["BACK"]) * 100.0)
    m_9, cm_9, preds_9 = eval_logits_slice(logits_all, y_all_9, ALL_9_IDX, CRC_CLASSES)

    pd.DataFrame(cm_a8, index=ALIGNED_8, columns=ALIGNED_8).to_csv(OUT_DIR / "cm_tsr_crc_aligned8_Plain_CNN_C47_KD_seed42.csv")
    pd.DataFrame(cm_9, index=CRC_CLASSES, columns=CRC_CLASSES).to_csv(OUT_DIR / "cm_tsr_crc_9class_Plain_CNN_C47_KD_seed42.csv")

    probs_9 = F.softmax(torch.from_numpy(logits_all), dim=1).numpy()
    probs_8_sub = F.softmax(torch.from_numpy(logits_all[:, ALIGNED_8_IDX]), dim=1).numpy()
    pred_8_all = np.array([CRC_CLASSES[ALIGNED_8_IDX[j]] for j in np.argmax(logits_all[:, ALIGNED_8_IDX], axis=1)])
    pred_9_all = np.array([CRC_CLASSES[j] for j in preds_9])

    pred_df = pd.DataFrame({
        "rel_path": [s[0] for s in samples],
        "source_label": [s[1] for s in samples],
        "target_9_label": [s[2] for s in samples],
        "included_in_aligned8": mask_aligned8,
        "pred_aligned8": np.where(mask_aligned8, pred_8_all, "EXCLUDED_BAC"),
        "prob_pred_aligned8": np.where(mask_aligned8, np.max(probs_8_sub, axis=1), np.nan),
        "pred_9class": pred_9_all,
        "prob_pred_9class": np.max(probs_9, axis=1),
    })
    pred_df.to_csv(OUT_DIR / "preds_tsr_crc_Plain_CNN_C47_KD_seed42.csv.gz", index=False, compression="gzip")

    tsr_rows = []
    for proto_name, n_ev, n_ex, ex_reason, res, extra_acc9, extra_spill in [
        ("Primary Aligned-8", 20000, 2500, "Excluded BAC (different definition from NCT BACK)", m_a8, acc_9_on_a8, back_spill_pct),
        ("Sensitivity 9-Class (BAC->BACK)", 22500, 0, "None (BAC mapped to BACK as semantic-mismatch sensitivity)", m_9, m_9["acc_pct"], np.nan),
    ]:
        rec = {
            "dataset": "TSR-CRC Test-set2",
            "protocol": proto_name,
            "model_family": "Plain CNN C=47 + KD",
            "seed": 42,
            "checkpoint_path": str(CKPT_PATH.relative_to(REPO_ROOT)),
            "checkpoint_sha256": ckpt_sha,
            "n_evaluated": n_ev,
            "n_excluded": n_ex,
            "acc_pct": round(res["acc_pct"], 4),
            "balanced_acc_pct": round(res["balanced_acc_pct"], 4),
            "macro_f1": round(res["macro_f1"], 5),
            "weighted_f1": round(res["weighted_f1"], 5),
            "macro_ovr_auroc": round(res["macro_ovr_auroc"], 5),
            "unmasked_9head_acc_pct": round(extra_acc9, 4),
            "unmasked_9head_back_spill_pct": round(extra_spill, 4) if not np.isnan(extra_spill) else "",
            "cpu_batch1_latency_ms": round(pt_lat_ms, 3),
            "cpu_batch1_latency_std_ms": round(pt_lat_std, 3),
            "batched_eval_wall_s": round(inf_wall_s, 2),
            "ort_vs_pt_max_abs_logit_diff": f"{parity_max_diff:.2e}",
        }
        for c in CRC_CLASSES:
            if c in res["per_class"]:
                rec[f"f1_{c}"] = round(res["per_class"][c]["f1"], 5)
            else:
                rec[f"f1_{c}"] = ""
        tsr_rows.append(rec)

    pd.DataFrame(tsr_rows).to_csv(OUT_DIR / "plain_c47_tsr_crc_results.csv", index=False)
    print(
        f"[TSR-CRC DONE] Aligned-8: Acc={m_a8['acc_pct']:.2f}% F1={m_a8['macro_f1']:.5f} AUROC={m_a8['macro_ovr_auroc']:.5f} | "
        f"9-Class Sens: Acc={m_9['acc_pct']:.2f}% F1={m_9['macro_f1']:.5f} (wall={inf_wall_s:.1f}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PART 3: Paired McNemar Tests (Seed 42: C=47 vs MedLite / C=32 / C=33 / ShuffleNetV2)
    # ------------------------------------------------------------------
    mcnemar_rows = []

    def add_crc_val_mcnemar(tag: str, suffix: str):
        c47_df = pd.read_csv(OUT_DIR / f"runs/plain_c47_kd_seed42/logs/crc_val_7k_preds_seed42_{suffix}.csv")
        c47_ok = (c47_df["true_label"].values == c47_df["pred_label"].values)
        for comp_name, p_csv in [
            ("MedLite-CRC + KD (s42)", REPO_ROOT / f"outputs/logs_kd_mobilenet/crc_val_7k_preds_seed42_{suffix}.csv"),
            ("Plain CNN C=32 + KD (s42)", REPO_ROOT / f"outputs/logs_kd_baseline_seed42/crc_val_7k_preds_seed42_{suffix}.csv"),
            ("Width-Only C=33 + KD (s42)", REPO_ROOT / f"outputs/logs_kd_width_only_seed42/crc_val_7k_preds_seed42_{suffix}.csv"),
        ]:
            other = pd.read_csv(p_csv)
            assert (c47_df["filename"].values == other["filename"].values).all(), f"Filename mismatch for {comp_name}"
            oth_ok = (other["true_label"].values == other["pred_label"].values)
            c47_only, oth_only, pval = mcnemar_exact(c47_ok, oth_ok)
            acc_c47 = float(c47_ok.mean() * 100.0)
            acc_oth = float(oth_ok.mean() * 100.0)
            mcnemar_rows.append({
                "dataset": f"CRC-VAL-HE-7K ({tag})",
                "n": len(c47_df),
                "model_a": "Plain CNN C=47 + KD (s42)",
                "model_b": comp_name,
                "acc_a_pct": round(acc_c47, 4),
                "acc_b_pct": round(acc_oth, 4),
                "delta_a_minus_b_pp": round(acc_c47 - acc_oth, 4),
                "a_only_correct": c47_only,
                "b_only_correct": oth_only,
                "mcnemar_exact_p": pval,
            })

    add_crc_val_mcnemar("Unmasked", "unmasked")
    add_crc_val_mcnemar("Masked 0.85", "masked085")

    # TSR-CRC Aligned-8 paired McNemar
    c47_a8 = pred_df[pred_df["included_in_aligned8"]].copy()
    c47_a8_ok = (c47_a8["target_9_label"].values == c47_a8["pred_aligned8"].values)
    tsr_dir = REPO_ROOT / "outputs/tsr_crc_predictions"
    for comp_name, gz_name in [
        ("MedLite-CRC + KD (s42)", "preds_tsr_crc_MedLite-CRC_KD_KD_seed42.csv.gz"),
        ("Plain CNN C=32 + KD (s42)", "preds_tsr_crc_Plain_CNN_KD_KD_seed42.csv.gz"),
        ("Width-Only C=33 + KD (s42)", "preds_tsr_crc_Width-Only_CNN_KD_KD_seed42.csv.gz"),
        ("ShuffleNetV2 + KD (s42)", "preds_tsr_crc_ShuffleNetV2_KD_KD_seed42.csv.gz"),
    ]:
        oth_df = pd.read_csv(tsr_dir / gz_name)
        oth_a8 = oth_df[oth_df["included_in_aligned8"]].copy()
        assert (c47_a8["rel_path"].values == oth_a8["rel_path"].values).all(), f"TSR path mismatch {comp_name}"
        oth_ok = (oth_a8["target_9_label"].values == oth_a8["pred_aligned8"].values)
        c47_only, oth_only, pval = mcnemar_exact(c47_a8_ok, oth_ok)
        acc_c47 = float(c47_a8_ok.mean() * 100.0)
        acc_oth = float(oth_ok.mean() * 100.0)
        mcnemar_rows.append({
            "dataset": "TSR-CRC Test-set2 (Aligned-8)",
            "n": len(c47_a8),
            "model_a": "Plain CNN C=47 + KD (s42)",
            "model_b": comp_name,
            "acc_a_pct": round(acc_c47, 4),
            "acc_b_pct": round(acc_oth, 4),
            "delta_a_minus_b_pp": round(acc_c47 - acc_oth, 4),
            "a_only_correct": c47_only,
            "b_only_correct": oth_only,
            "mcnemar_exact_p": pval,
        })

    pd.DataFrame(mcnemar_rows).to_csv(OUT_DIR / "plain_c47_mcnemar_tests.csv", index=False)
    print(f"[ALL DONE] CPU post-eval finished in {time.perf_counter()-t0:.1f}s (0.00000 GPU hours).", flush=True)


if __name__ == "__main__":
    main()
