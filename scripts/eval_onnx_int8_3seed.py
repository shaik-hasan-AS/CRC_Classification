#!/usr/bin/env python3
"""
Batch 2 CPU-only Existing Checkpoint & ONNX Evaluation Runner.
Strictly CPU execution (CUDA_VISIBLE_DEVICES="") — zero GPU compute consumed.
Preserves all original checkpoints, exports, and outputs.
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
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
import torch
import torchvision.transforms.functional as TF
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import CRC_CLASSES, CLASS_TO_IDX, CRCDataset
from data.transforms import get_val_transforms
from models.medlite_crc import build_model
from utils.metrics import load_checkpoint

OUT_DIR = REPO_ROOT / "outputs/onnx_int8_3seed_eval"
ONNX_DIR = REPO_ROOT / "outputs/onnx_exports_round2"
PREDS_DIR = OUT_DIR / "predictions"
ONNX_DIR.mkdir(parents=True, exist_ok=True)
PREDS_DIR.mkdir(parents=True, exist_ok=True)

OVERLAP_7 = ["ADI", "BACK", "DEB", "LYM", "NORM", "STR", "TUM"]
OVERLAP_7_IDX = [CLASS_TO_IDX[c] for c in OVERLAP_7]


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
    code = f'''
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
'''
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    return json.loads(out.splitlines()[-1])


def run_pytorch_cpu(pt_model: torch.nn.Module, imgs_np: np.ndarray, batch_size: int = 128) -> np.ndarray:
    pt_model.eval()
    logits = np.empty((len(imgs_np), 9), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i : i + batch_size])
            logits[i : i + len(xb)] = pt_model(xb).numpy()
    return logits


def run_ort_cpu(onnx_path: str, imgs_np: np.ndarray) -> np.ndarray:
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


def metrics_crc5000(logits: np.ndarray, labels: np.ndarray) -> dict:
    preds_9 = np.argmax(logits, axis=1)
    acc_9 = float(accuracy_score(labels, preds_9) * 100.0)
    mf1_9 = float(f1_score(labels, preds_9, labels=OVERLAP_7_IDX, average="macro", zero_division=0))

    sub_logits = logits[:, OVERLAP_7_IDX]
    preds_7 = np.array([OVERLAP_7_IDX[j] for j in np.argmax(sub_logits, axis=1)])
    acc_7 = float(accuracy_score(labels, preds_7) * 100.0)
    mf1_7 = float(f1_score(labels, preds_7, labels=OVERLAP_7_IDX, average="macro", zero_division=0))
    spill = float(np.isin(preds_9, [CLASS_TO_IDX["MUC"], CLASS_TO_IDX["MUS"]]).mean() * 100.0)
    return {
        "n_samples": int(len(labels)),
        "7class_restricted_acc_pct": acc_7,
        "7class_restricted_macro_f1": mf1_7,
        "9class_head_acc_pct": acc_9,
        "9class_head_7cls_macro_f1": mf1_9,
        "muc_mus_spillover_pct": spill,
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


def main():
    t_start = time.time()
    print(f"Batch 2 CPU Eval | torch={torch.__version__} | ort={ort.__version__} | onnx={onnx.__version__} | cuda_available={torch.cuda.is_available()}")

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

    # Identical 500-patch NCT-100K training calibration split (seed=42)
    full_train = CRCDataset(str(REPO_ROOT / data_cfg["calib_train_dir"]), transform=tf)
    total = len(full_train)
    val_size = int(data_cfg.get("calib_val_split_ratio", 0.2) * total)
    train_size = total - val_size
    gen = torch.Generator().manual_seed(42)
    train_subset, _ = torch.utils.data.random_split(range(total), [train_size, val_size], generator=gen)
    rng = np.random.default_rng(42)
    calib_sel = rng.choice(np.array(train_subset.indices), size=500, replace=False)
    calib_imgs = [full_train[int(i)][0].numpy().astype(np.float32) for i in calib_sel]

    # Load all 7,180 unmasked CRC-VAL-HE-7K validation images deterministically
    val_ds = CRCDataset(str(REPO_ROOT / data_cfg["eval_dir"]), transform=tf)
    assert val_ds.classes == CRC_CLASSES, f"Class mismatch: {val_ds.classes} vs {CRC_CLASSES}"
    val_imgs_np = np.empty((len(val_ds), 3, 224, 224), dtype=np.float32)
    val_labels = np.empty(len(val_ds), dtype=np.int64)
    for i in range(len(val_ds)):
        x, y = val_ds[i]
        val_imgs_np[i] = x.numpy()
        val_labels[i] = y
    print(f"Loaded CRC-VAL-HE-7K: {len(val_ds)} images, classes={val_ds.classes}")

    # =========================================================================
    # TASK 1 & TASK 2: MedLite-CRC + KD & Plain CNN + KD (Seeds 42, 43, 44)
    # =========================================================================
    specs = [
        ("MedLite-CRC + KD", 42, "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt", "MedLite_CRC_KD_Seed_42"),
        ("MedLite-CRC + KD", 43, "configs/kd_mobilenet_seed43_final60.yaml", "outputs/checkpoints_kd_mobilenet_seed43_final60/ckpt_epoch055_acc0.9938.pt", "MedLite_CRC_KD_Seed_43"),
        ("MedLite-CRC + KD", 44, "configs/kd_mobilenet_seed44_final60.yaml", "outputs/checkpoints_kd_mobilenet_seed44_final60/ckpt_epoch057_acc0.9951.pt", "MedLite_CRC_KD_Seed_44"),
        ("Plain CNN + KD", 42, "configs/kd_baseline_seed42.yaml", "outputs/checkpoints_kd_baseline_seed42/ckpt_epoch056_acc0.9935.pt", "Plain_CNN_KD_Seed_42"),
        ("Plain CNN + KD", 43, "configs/kd_baseline_seed43.yaml", "outputs/checkpoints_kd_baseline_seed43/ckpt_epoch059_acc0.9935.pt", "Plain_CNN_KD_Seed_43"),
        ("Plain CNN + KD", 44, "configs/kd_baseline_seed44.yaml", "outputs/checkpoints_kd_baseline_seed44/ckpt_epoch056_acc0.9942.pt", "Plain_CNN_KD_Seed_44"),
    ]

    dummy = torch.randn(1, 3, 224, 224)
    int8_rows = []
    task2_medlite_s42 = {}
    pt_s42_medlite = None

    for family, seed, cfg_rel, ckpt_rel, safe in specs:
        cfg_path = REPO_ROOT / cfg_rel
        ckpt_path = REPO_ROOT / ckpt_rel
        with open(cfg_path) as f:
            m_cfg = yaml.safe_load(f)
        model = build_model(m_cfg)
        ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_obj["model_state_dict"])
        model.eval()

        ckpt_sha = sha256_file(ckpt_path)
        n_params = sum(p.numel() for p in model.parameters())
        ckpt_meta_seed = ckpt_obj.get("config", {}).get("project", {}).get("seed")
        ckpt_meta_epoch = ckpt_obj.get("epoch")

        fp32_onnx = str(ONNX_DIR / f"{safe}_fp32.onnx")
        int8_onnx = str(ONNX_DIR / f"{safe}_int8.onnx")

        export_error = ""
        try:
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
        except Exception as exc:
            export_error = repr(exc)
            print(f"[EXPORT ERROR] {safe}: {export_error}")

        pt_logits = run_pytorch_cpu(model, val_imgs_np)
        pt_m = metrics_9class(pt_logits, val_labels)
        if family == "MedLite-CRC + KD" and seed == 42:
            pt_s42_medlite = (pt_logits, pt_m, ckpt_sha)

        if not export_error:
            fp32_logits = run_ort_cpu(fp32_onnx, val_imgs_np)
            fp32_m = metrics_9class(fp32_logits, val_labels)
            fp32_par = parity_summary(pt_logits, fp32_logits)
            fp32_iso = measure_isolated_rss_and_latency(fp32_onnx, 50, 500)

            int8_logits = run_ort_cpu(int8_onnx, val_imgs_np)
            int8_m = metrics_9class(int8_logits, val_labels)
            int8_vs_pt = parity_summary(pt_logits, int8_logits)
            int8_vs_fp32 = parity_summary(fp32_logits, int8_logits)
            int8_iso = measure_isolated_rss_and_latency(int8_onnx, 50, 500)

            fp32_data = f"{fp32_onnx}.data"
            fp32_mb = os.path.getsize(fp32_onnx) / (1024 ** 2)
            fp32_w_mb = os.path.getsize(fp32_data) / (1024 ** 2) if os.path.exists(fp32_data) else 0.0
            int8_mb = os.path.getsize(int8_onnx) / (1024 ** 2)
            int8_sha = sha256_file(Path(int8_onnx))

            # Compare fresh Seed-42 export against existing Table 2 ONNX artifact if present
            existing_cmp = None
            if safe == "MedLite_CRC_KD_Seed_42":
                ex_fp32 = REPO_ROOT / "outputs/onnx_benchmark/MedLite_CRC_KD_Seed_42_fp32.onnx"
                ex_int8 = REPO_ROOT / "outputs/onnx_benchmark/MedLite_CRC_KD_Seed_42_int8.onnx"
                ex_fp32_l = run_ort_cpu(str(ex_fp32), val_imgs_np)
                ex_int8_l = run_ort_cpu(str(ex_int8), val_imgs_np)
                task2_medlite_s42 = {
                    "checkpoint": ckpt_rel,
                    "checkpoint_sha256": ckpt_sha,
                    "n_samples": len(val_ds),
                    "class_order": val_ds.classes,
                    "preprocessing": "Resize((224,224)), ToTensor(), Normalize(mean=[0.7406,0.5331,0.7059], std=[0.1651,0.2174,0.1574]), masking=False",
                    "pytorch_cpu": {"acc_pct": pt_m["acc_pct"], "macro_f1": pt_m["macro_f1"], "weighted_f1": pt_m["weighted_f1"]},
                    "existing_table2_fp32_onnx": {
                        "path": "outputs/onnx_benchmark/MedLite_CRC_KD_Seed_42_fp32.onnx",
                        "sha256": sha256_file(ex_fp32),
                        "size_mib": os.path.getsize(ex_fp32) / (1024 ** 2),
                        "weights_mib": os.path.getsize(str(ex_fp32) + ".data") / (1024 ** 2),
                        "acc_pct": metrics_9class(ex_fp32_l, val_labels)["acc_pct"],
                        "macro_f1": metrics_9class(ex_fp32_l, val_labels)["macro_f1"],
                        "vs_pytorch": parity_summary(pt_logits, ex_fp32_l),
                    },
                    "fresh_batch2_fp32_onnx": {
                        "path": str(Path(fp32_onnx).relative_to(REPO_ROOT)),
                        "sha256": sha256_file(Path(fp32_onnx)),
                        "acc_pct": fp32_m["acc_pct"],
                        "macro_f1": fp32_m["macro_f1"],
                        "vs_pytorch": fp32_par,
                        "vs_existing_table2_fp32": parity_summary(ex_fp32_l, fp32_logits),
                    },
                    "existing_table2_int8_onnx": {
                        "path": "outputs/onnx_benchmark/MedLite_CRC_KD_Seed_42_int8.onnx",
                        "sha256": sha256_file(ex_int8),
                        "size_mib": os.path.getsize(ex_int8) / (1024 ** 2),
                        "acc_pct": metrics_9class(ex_int8_l, val_labels)["acc_pct"],
                        "macro_f1": metrics_9class(ex_int8_l, val_labels)["macro_f1"],
                        "vs_pytorch": parity_summary(pt_logits, ex_int8_l),
                        "vs_existing_table2_fp32": parity_summary(ex_fp32_l, ex_int8_l),
                    },
                    "fresh_batch2_int8_onnx": {
                        "path": str(Path(int8_onnx).relative_to(REPO_ROOT)),
                        "sha256": int8_sha,
                        "size_mib": int8_mb,
                        "acc_pct": int8_m["acc_pct"],
                        "macro_f1": int8_m["macro_f1"],
                        "vs_pytorch": int8_vs_pt,
                        "vs_existing_table2_int8": parity_summary(ex_int8_l, int8_logits),
                    },
                }
            elif safe == "Plain_CNN_KD_Seed_42":
                ex_p_int8 = REPO_ROOT / "outputs/onnx_exports_round2/Baseline_CNN_KD_Seed_42_int8.onnx"
                ex_p_int8_l = run_ort_cpu(str(ex_p_int8), val_imgs_np)
                existing_cmp = parity_summary(ex_p_int8_l, int8_logits)
                print(f"Plain s42 fresh INT8 vs Table2 INT8 parity: {existing_cmp}")

            row = {
                "model_family": family,
                "seed": seed,
                "ckpt_meta_seed": ckpt_meta_seed,
                "ckpt_meta_epoch": ckpt_meta_epoch,
                "params": n_params,
                "checkpoint": ckpt_rel,
                "checkpoint_sha256": ckpt_sha,
                "pytorch_fp32_acc_pct": round(pt_m["acc_pct"], 4),
                "pytorch_fp32_macro_f1": round(pt_m["macro_f1"], 5),
                "onnx_fp32_acc_pct": round(fp32_m["acc_pct"], 4),
                "onnx_fp32_macro_f1": round(fp32_m["macro_f1"], 5),
                "fp32_pt_ort_agreement_pct": round(fp32_par["agreement_pct"], 4),
                "fp32_pt_ort_mismatches": fp32_par["mismatched_predictions"],
                "fp32_max_abs_logit_diff": f"{fp32_par['max_abs_logit_diff']:.6e}",
                "fp32_mean_abs_logit_diff": f"{fp32_par['mean_abs_logit_diff']:.6e}",
                "fp32_graph_mib": round(fp32_mb, 3),
                "fp32_weights_mib": round(fp32_w_mb, 3),
                "fp32_latency_ms": round(fp32_iso["latency_mean_ms"], 2),
                "fp32_latency_std_ms": round(fp32_iso["latency_std_ms"], 2),
                "fp32_peak_rss_mib": fp32_iso["peak_rss_mib"],
                "onnx_int8_acc_pct": round(int8_m["acc_pct"], 4),
                "onnx_int8_macro_f1": round(int8_m["macro_f1"], 5),
                "onnx_int8_weighted_f1": round(int8_m["weighted_f1"], 5),
                "int8_vs_fp32_agreement_pct": round(int8_vs_fp32["agreement_pct"], 4),
                "int8_vs_pt_agreement_pct": round(int8_vs_pt["agreement_pct"], 4),
                "int8_size_mib": round(int8_mb, 3),
                "int8_sha256": int8_sha,
                "int8_latency_ms": round(int8_iso["latency_mean_ms"], 2),
                "int8_latency_std_ms": round(int8_iso["latency_std_ms"], 2),
                "int8_peak_rss_mib": int8_iso["peak_rss_mib"],
                "export_error": "",
            }
            for cls_name in CRC_CLASSES:
                row[f"int8_f1_{cls_name}"] = round(int8_m["per_class_f1"][cls_name], 5)
            int8_rows.append(row)
            print(
                f"[TASK1] {family} s{seed}: PT={pt_m['acc_pct']:.2f}% | "
                f"ORT_FP32={fp32_m['acc_pct']:.2f}% (agree={fp32_par['agreement_pct']:.2f}%, maxDiff={fp32_par['max_abs_logit_diff']:.2e}) | "
                f"INT8={int8_m['acc_pct']:.2f}% MF1={int8_m['macro_f1']:.4f} ({int8_iso['latency_mean_ms']:.2f} ms, {int8_mb:.3f} MiB)"
            )

    # Save BATCH2_INT8_RESULTS.csv
    csv_path = REPO_ROOT / "results/onnx_int8_3seed_results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(int8_rows[0].keys()))
        w.writeheader()
        w.writerows(int8_rows)

    # Compute 3-seed INT8 summary stats (unpaired + paired)
    import pandas as pd
    from scipy import stats
    df_int8 = pd.DataFrame(int8_rows)
    summary_stats = {}
    for fam in ["MedLite-CRC + KD", "Plain CNN + KD"]:
        sub = df_int8[df_int8["model_family"] == fam].sort_values("seed")
        summary_stats[fam] = {
            "seeds": sub["seed"].tolist(),
            "int8_acc_vals": sub["onnx_int8_acc_pct"].tolist(),
            "int8_acc_mean": float(sub["onnx_int8_acc_pct"].mean()),
            "int8_acc_sd": float(sub["onnx_int8_acc_pct"].std(ddof=1)),
            "int8_mf1_vals": sub["onnx_int8_macro_f1"].tolist(),
            "int8_mf1_mean": float(sub["onnx_int8_macro_f1"].mean()),
            "int8_mf1_sd": float(sub["onnx_int8_macro_f1"].std(ddof=1)),
            "int8_latency_mean_ms": float(sub["int8_latency_ms"].mean()),
            "int8_latency_sd_ms": float(sub["int8_latency_ms"].std(ddof=1)),
            "int8_size_mean_mib": float(sub["int8_size_mib"].mean()),
            "fp32_acc_mean": float(sub["onnx_fp32_acc_pct"].mean()),
            "fp32_acc_sd": float(sub["onnx_fp32_acc_pct"].std(ddof=1)),
        }
    m_acc = df_int8[df_int8["model_family"] == "MedLite-CRC + KD"].sort_values("seed")["onnx_int8_acc_pct"].to_numpy()
    p_acc = df_int8[df_int8["model_family"] == "Plain CNN + KD"].sort_values("seed")["onnx_int8_acc_pct"].to_numpy()
    diff_acc = m_acc - p_acc
    t_res = stats.ttest_rel(m_acc, p_acc)
    summary_stats["paired_MedLite_minus_Plain_INT8_acc"] = {
        "per_seed_diff_pp": diff_acc.tolist(),
        "mean_diff_pp": float(diff_acc.mean()),
        "sd_diff_pp": float(diff_acc.std(ddof=1)),
        "t_stat": float(t_res.statistic),
        "p_value": float(t_res.pvalue),
    }

    # =========================================================================
    # TASK 3: CRC-5000 Zero-Shot Evaluation (Reflect, FP32 Folding, QDQ, FX)
    # =========================================================================
    from torchvision.datasets import ImageFolder
    crc_raw = ImageFolder(str(REPO_ROOT / "data/CRC-5000_mapped"))
    # Map local CRC-5000 class names into global 9-class NCT index (0..8)
    crc_samples = [(p, CLASS_TO_IDX[crc_raw.classes[y]]) for p, y in crc_raw.samples]
    crc_labels = np.array([y for _, y in crc_samples], dtype=np.int64)

    resize_np = np.empty((len(crc_samples), 3, 224, 224), dtype=np.float32)
    zeropad_np = np.empty((len(crc_samples), 3, 224, 224), dtype=np.float32)
    mean = data_cfg["normalize_mean"]
    std = data_cfg["normalize_std"]
    for i, (p, _) in enumerate(crc_samples):
        im = Image.open(p).convert("RGB")
        resize_np[i] = tf(im).numpy()
        w, h = im.size
        pad_l = (224 - w) // 2
        pad_t = (224 - h) // 2
        im_zp = TF.pad(im, (pad_l, pad_t, 224 - w - pad_l, 224 - h - pad_t), fill=0)
        zeropad_np[i] = TF.normalize(TF.to_tensor(im_zp), mean, std).numpy()

    task3_results = {"n_samples": len(crc_samples), "classes_7": crc_raw.classes, "evaluations": {}}

    # Evaluate Reflect checkpoints on CPU + attempt ONNX FP32/INT8 export of Reflect
    reflect_specs = [
        ("MedLite_CRC_Reflect_v2_v2_ep002", "configs/kd_mobilenet_v2.yaml", "outputs/checkpoints_kd_v2_v2/ckpt_epoch002_acc0.9935.pt"),
        ("MedLite_CRC_Reflect_v2_ep007", "configs/kd_mobilenet_v2.yaml", "outputs/checkpoints_kd_v2/ckpt_epoch007_acc0.9939.pt"),
    ]
    for label, cfg_rel, ckpt_rel in reflect_specs:
        with open(REPO_ROOT / cfg_rel) as f:
            r_cfg = yaml.safe_load(f)
        rmod = build_model(r_cfg)
        r_obj = torch.load(REPO_ROOT / ckpt_rel, map_location="cpu", weights_only=False)
        rmod.load_state_dict(r_obj["model_state_dict"])
        rmod.eval()
        r_sha = sha256_file(REPO_ROOT / ckpt_rel)

        # Also check CRC-VAL-HE-7K unmasked accuracy on CPU for sanity
        r_val_l = run_pytorch_cpu(rmod, val_imgs_np)
        r_val_m = metrics_9class(r_val_l, val_labels)
        r_res_l = run_pytorch_cpu(rmod, resize_np)
        r_zp_l = run_pytorch_cpu(rmod, zeropad_np)

        entry = {
            "checkpoint": ckpt_rel,
            "checkpoint_sha256": r_sha,
            "epoch": r_obj.get("epoch"),
            "padding_mode": r_cfg.get("model", {}).get("padding_mode"),
            "crc_val_7k_unmasked_pytorch_cpu": {"acc_pct": r_val_m["acc_pct"], "macro_f1": r_val_m["macro_f1"]},
            "crc5000_pytorch_resize_224": metrics_crc5000(r_res_l, crc_labels),
            "crc5000_pytorch_zeropad_224": metrics_crc5000(r_zp_l, crc_labels),
        }

        # Test ONNX FP32 and QDQ INT8 export of Reflect
        r_fp32 = str(ONNX_DIR / f"{label}_fp32.onnx")
        r_int8 = str(ONNX_DIR / f"{label}_int8.onnx")
        try:
            torch.onnx.export(
                rmod, dummy, r_fp32,
                input_names=["input"], output_names=["output"],
                opset_version=18, do_constant_folding=True, dynamo=True,
            )
            r_ort_res = run_ort_cpu(r_fp32, resize_np)
            r_ort_zp = run_ort_cpu(r_fp32, zeropad_np)
            entry["onnx_fp32_export"] = "SUCCESS"
            entry["onnx_fp32_crc5000_resize_224"] = metrics_crc5000(r_ort_res, crc_labels)
            entry["onnx_fp32_crc5000_zeropad_224"] = metrics_crc5000(r_ort_zp, crc_labels)
            quantize_static(
                model_input=r_fp32, model_output=r_int8,
                calibration_data_reader=_CalibReader(calib_imgs),
                quant_format=QuantFormat.QDQ,
                weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
            )
            r_i8_res = run_ort_cpu(r_int8, resize_np)
            r_i8_zp = run_ort_cpu(r_int8, zeropad_np)
            entry["onnx_int8_qdq_export"] = "SUCCESS"
            entry["onnx_int8_crc5000_resize_224"] = metrics_crc5000(r_i8_res, crc_labels)
            entry["onnx_int8_crc5000_zeropad_224"] = metrics_crc5000(r_i8_zp, crc_labels)
        except Exception as exc:
            entry["onnx_export_or_qdq_error"] = repr(exc)

        task3_results["evaluations"][label] = entry
        print(f"[TASK3] {label}: CRC5000 resize_224 7cls={entry['crc5000_pytorch_resize_224']['7class_restricted_acc_pct']:.2f}% | zeropad_224 7cls={entry['crc5000_pytorch_zeropad_224']['7class_restricted_acc_pct']:.2f}%")

    # Evaluate existing Canonical Seed-42 ONNX FP32 and QDQ INT8 on CRC-5000 (to compare against PyTorch Seed 42 and Reflect)
    for tag, onnx_rel in [
        ("MedLite_Seed42_Existing_ONNX_FP32", "outputs/onnx_benchmark/MedLite_CRC_KD_Seed_42_fp32.onnx"),
        ("MedLite_Seed42_Existing_ONNX_QDQ_INT8", "outputs/onnx_benchmark/MedLite_CRC_KD_Seed_42_int8.onnx"),
    ]:
        opath = str(REPO_ROOT / onnx_rel)
        l_res = run_ort_cpu(opath, resize_np)
        l_zp = run_ort_cpu(opath, zeropad_np)
        task3_results["evaluations"][tag] = {
            "onnx_path": onnx_rel,
            "sha256": sha256_file(Path(opath)),
            "crc5000_resize_224": metrics_crc5000(l_res, crc_labels),
            "crc5000_zeropad_224": metrics_crc5000(l_zp, crc_labels),
        }

    # Explicit algebraic folding check of LearnableStainNorm -> Stem Conv on Seed 42 & Reflect!
    # In Seed 42 (padding_mode='zeros'): stem.0.0 is Conv2d(3, 32, k=3, stride=2, pad=1, bias=False, padding_mode='zeros') + BN(32)
    # Unfolded: x -> x*s + b -> pad(zeros) -> conv_w -> BN(gamma, beta, mean, var)
    # Because padding_mode='zeros' pads AFTER StainNorm(x), boundary pixels see (0), whereas folded conv pads x before scaling!
    # We test folding ONLY mathematically on a clean copy in memory to measure exact boundary vs interior difference:
    with open(REPO_ROOT / "configs/kd_mobilenet_teacher.yaml") as f:
        s42_cfg = yaml.safe_load(f)
    s42_mod = build_model(s42_cfg)
    s42_mod.load_state_dict(torch.load(REPO_ROOT / "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    s42_mod.eval()
    # Build algebraically folded copy in memory (fold scale into stem.0.0 weight, fold conv(bias) into stem.0.1 bias via running_mean -= conv(bias) or custom bias)
    import copy
    folded_mod = copy.deepcopy(s42_mod)
    scale = folded_mod.stain_norm.scale.detach().view(1, 3, 1, 1)   # (1,3,1,1)
    bias = folded_mod.stain_norm.bias.detach().expand(1, 3, 3, 3)     # constant spatial bias per channel
    with torch.no_grad():
        conv = folded_mod.stem[0][0]
        bn = folded_mod.stem[0][1]
        # W_ij * (x_j * s_j + b_j) = (W_ij * s_j) * x_j + sum_{j,k} W_{i,j,k} * b_j
        bias_shift = (conv.weight.data * bias).sum(dim=(1, 2, 3))     # shape (32,)
        conv.weight.data.mul_(scale)
        bn.running_mean.data.sub_(bias_shift)
        folded_mod.stain_norm = torch.nn.Identity()
    folded_logits_val = run_pytorch_cpu(folded_mod, val_imgs_np)
    folded_logits_res = run_pytorch_cpu(folded_mod, resize_np)
    folded_logits_zp = run_pytorch_cpu(folded_mod, zeropad_np)
    s42_res_l = run_pytorch_cpu(s42_mod, resize_np)
    s42_zp_l = run_pytorch_cpu(s42_mod, zeropad_np)

    # Export in-memory folded FP32 & QDQ INT8 inside batch2_existing_evidence_audit/onnx_exports (does NOT modify original model files)
    f_fp32 = str(ONNX_DIR / "MedLite_CRC_KD_Seed_42_StainFolded_fp32.onnx")
    f_int8 = str(ONNX_DIR / "MedLite_CRC_KD_Seed_42_StainFolded_int8.onnx")
    torch.onnx.export(folded_mod, dummy, f_fp32, input_names=["input"], output_names=["output"], opset_version=18, do_constant_folding=True, dynamo=True)
    quantize_static(f_fp32, f_int8, _CalibReader(calib_imgs), quant_format=QuantFormat.QDQ, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    f_i8_val = run_ort_cpu(f_int8, val_imgs_np)
    f_i8_res = run_ort_cpu(f_int8, resize_np)
    f_i8_zp = run_ort_cpu(f_int8, zeropad_np)

    task3_results["evaluations"]["MedLite_Seed42_Unfolded_PyTorch_CPU"] = {
        "crc5000_resize_224": metrics_crc5000(s42_res_l, crc_labels),
        "crc5000_zeropad_224": metrics_crc5000(s42_zp_l, crc_labels),
    }
    task3_results["evaluations"]["MedLite_Seed42_AlgebraicStainFolded_InMemory_Check"] = {
        "crc_val_7k_pytorch_acc_pct": metrics_9class(folded_logits_val, val_labels)["acc_pct"],
        "crc_val_7k_parity_vs_unfolded": parity_summary(pt_s42_medlite[0], folded_logits_val),
        "crc5000_pytorch_resize_224": metrics_crc5000(folded_logits_res, crc_labels),
        "crc5000_resize_parity_vs_unfolded": parity_summary(s42_res_l, folded_logits_res),
        "crc5000_pytorch_zeropad_224": metrics_crc5000(folded_logits_zp, crc_labels),
        "crc5000_zeropad_parity_vs_unfolded": parity_summary(s42_zp_l, folded_logits_zp),
        "qdq_int8_crc_val_7k_acc_pct": metrics_9class(f_i8_val, val_labels)["acc_pct"],
        "qdq_int8_crc5000_resize_224": metrics_crc5000(f_i8_res, crc_labels),
        "qdq_int8_crc5000_zeropad_224": metrics_crc5000(f_i8_zp, crc_labels),
    }

    # Test existing PyTorch FX INT8 archives (`outputs/medlite_int8.pt`, `outputs/medlite_qat_int8.pt`) on CPU
    for fx_name, fx_rel in [("PyTorch_FX_PTQ_medlite_int8", "outputs/medlite_int8.pt"), ("PyTorch_FX_QAT_medlite_qat_int8", "outputs/medlite_qat_int8.pt")]:
        try:
            fx_mod = torch.jit.load(str(REPO_ROOT / fx_rel), map_location="cpu")
            fx_mod.eval()
            fx_val = np.empty((len(val_imgs_np), 9), dtype=np.float32)
            with torch.inference_mode():
                for i in range(0, len(val_imgs_np), 128):
                    fx_val[i : i + 128] = fx_mod(torch.from_numpy(val_imgs_np[i : i + 128])).numpy()
            fx_res = np.empty((len(resize_np), 9), dtype=np.float32)
            with torch.inference_mode():
                for i in range(0, len(resize_np), 128):
                    fx_res[i : i + 128] = fx_mod(torch.from_numpy(resize_np[i : i + 128])).numpy()
            fx_zp = np.empty((len(zeropad_np), 9), dtype=np.float32)
            with torch.inference_mode():
                for i in range(0, len(zeropad_np), 128):
                    fx_zp[i : i + 128] = fx_mod(torch.from_numpy(zeropad_np[i : i + 128])).numpy()
            task3_results["evaluations"][fx_name] = {
                "path": fx_rel,
                "sha256": sha256_file(REPO_ROOT / fx_rel),
                "crc_val_7k": {"acc_pct": metrics_9class(fx_val, val_labels)["acc_pct"], "macro_f1": metrics_9class(fx_val, val_labels)["macro_f1"]},
                "crc5000_resize_224": metrics_crc5000(fx_res, crc_labels),
                "crc5000_zeropad_224": metrics_crc5000(fx_zp, crc_labels),
            }
        except Exception as exc:
            task3_results["evaluations"][fx_name] = {"path": fx_rel, "error": repr(exc)}

    out_json = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_cuda_is_available": torch.cuda.is_available(),
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
        "task1_3seed_int8_summary": summary_stats,
        "task2_medlite_seed42_parity": task2_medlite_s42,
        "task3_crc5000_zero_shot": task3_results,
    }
    with open(OUT_DIR / "batch2_eval_metrics.json", "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"[DONE] Saved batch2_eval_metrics.json in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
