#!/usr/bin/env python3
"""
Batch 3 Frozen Zero-Shot CPU Evaluation on TSR-CRC Test-set2 (Yunnan Cancer Hospital).
Strictly CPU execution (CUDA_VISIBLE_DEVICES="") — zero GPU compute, zero calibration,
zero threshold optimization, zero fine-tuning.
"""
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnxruntime as ort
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

from data.dataset import CRC_CLASSES, CLASS_TO_IDX
from data.transforms import get_val_transforms
from models.medlite_crc import build_model

OUT_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data/TSR-CRC-Test-set2"
CM_DIR = REPO_ROOT / "outputs/tsr_crc_confusion_matrices"
PRED_DIR = REPO_ROOT / "outputs/tsr_crc_predictions"
CM_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

TSR_TO_NCT_9 = {
    "ADI": "ADI",
    "BAC": "BACK",  # Sensitivity protocol ONLY; semantically distinct from NCT BACK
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

MEAN = [0.7406, 0.5331, 0.7059]
STD = [0.1651, 0.2174, 0.1574]


def measure_cpu_batch1_latency(model: torch.nn.Module, warmup: int = 30, iters: int = 200) -> tuple[float, float]:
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


def eval_logits_slice(logits: np.ndarray, y_true_9: np.ndarray, label_indices: list[int], class_names: list[str]) -> tuple[dict, np.ndarray, np.ndarray]:
    sub_logits = logits[:, label_indices]
    # Softmax probabilities restricted to the evaluated class subset
    t_sub = torch.from_numpy(sub_logits)
    probs = F.softmax(t_sub, dim=1).numpy()
    rel_preds = np.argmax(sub_logits, axis=1)
    preds = np.array([label_indices[j] for j in rel_preds], dtype=np.int64)

    acc = float(accuracy_score(y_true_9, preds) * 100.0)
    bal_acc = float(recall_score(y_true_9, preds, labels=label_indices, average="macro", zero_division=0) * 100.0)
    mf1 = float(f1_score(y_true_9, preds, labels=label_indices, average="macro", zero_division=0))
    wf1 = float(f1_score(y_true_9, preds, labels=label_indices, average="weighted", zero_division=0))

    p_cls = precision_score(y_true_9, preds, labels=label_indices, average=None, zero_division=0)
    r_cls = recall_score(y_true_9, preds, labels=label_indices, average=None, zero_division=0)
    f_cls = f1_score(y_true_9, preds, labels=label_indices, average=None, zero_division=0)

    # Map y_true_9 to relative indices 0..K-1 for OvR AUROC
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


def mcnemar_exact_p(a_ok: np.ndarray, b_ok: np.ndarray) -> tuple[int, int, float]:
    b_only = int(np.sum((~a_ok) & b_ok))
    a_only = int(np.sum(a_ok & (~b_ok)))
    n_disc = a_only + b_only
    if n_disc == 0:
        return a_only, b_only, 1.0
    res = stats.binomtest(min(a_only, b_only), n_disc, 0.5)
    return a_only, b_only, float(res.pvalue)


def main():
    t0 = time.time()
    print(f"Batch 3 Frozen CPU Eval | torch={torch.__version__} | threads={torch.get_num_threads()} | cuda={torch.cuda.is_available()}", flush=True)

    # Load eligible checkpoints from verified BATCH3_MODEL_ELIGIBILITY.csv
    elig_df = pd.read_csv(OUT_DIR / "BATCH3_MODEL_ELIGIBILITY.csv")
    elig_df = elig_df[elig_df["eligible"] == True].copy()
    print(f"Loaded {len(elig_df)} eligible checkpoints across {elig_df['model_family'].nunique()} families.", flush=True)

    # Load all 22,500 TSR-CRC Test-set2 images deterministically into uint8 tensor (22500, 3, 224, 224) ~3.38 GB
    samples = []
    for src_cls in sorted(os.listdir(DATA_DIR)):
        cdir = DATA_DIR / src_cls
        if not cdir.is_dir():
            continue
        for fn in sorted(os.listdir(cdir)):
            fp = cdir / fn
            samples.append((f"{src_cls}/{fn}", src_cls, TSR_TO_NCT_9[src_cls], CLASS_TO_IDX[TSR_TO_NCT_9[src_cls]], fp))

    n_total = len(samples)
    assert n_total == 22500, f"Expected 22500 samples, got {n_total}"

    imgs_u8 = torch.empty((n_total, 3, 224, 224), dtype=torch.uint8)
    for i, (_, _, _, _, fp) in enumerate(samples):
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            if rgb.size != (224, 224):
                rgb = rgb.resize((224, 224), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
            imgs_u8[i] = torch.from_numpy(arr).permute(2, 0, 1)

    # Verify exact numerical parity of fast batch normalization vs data.transforms.get_val_transforms
    tf_ref = get_val_transforms({"data": {"image_size": 224, "augmentation": {"use_foreground_masking": False, "normalize_mean": MEAN, "normalize_std": STD}}})
    mean_t = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    max_norm_diff = 0.0
    for i in range(50):
        ref_t = tf_ref(Image.open(samples[i][4]).convert("RGB"))
        fast_t = (imgs_u8[i : i + 1].float() / 255.0 - mean_t) / std_t
        max_norm_diff = max(max_norm_diff, float((ref_t - fast_t[0]).abs().max().item()))
    assert max_norm_diff < 1e-6, f"Transform parity failed: {max_norm_diff}"
    print(f"Preloaded {n_total} TSR-CRC images | transform max_abs_diff={max_norm_diff:.2e} | elapsed={time.time()-t0:.1f}s", flush=True)

    y_all_9 = np.array([s[3] for s in samples], dtype=np.int64)
    src_cls_arr = np.array([s[1] for s in samples])
    mask_aligned8 = src_cls_arr != "BAC"
    idx_aligned8 = np.where(mask_aligned8)[0]
    y_aligned8 = y_all_9[mask_aligned8]
    assert len(y_aligned8) == 20000

    per_seed_rows = []
    # Keep per-image correctness and logits-free predictions for aligned-8 statistical comparisons
    aligned8_preds_by_model = {}
    latency_by_family = {}
    tmp_onnx_dir = Path("/tmp/batch3_dyn_onnx")
    tmp_onnx_dir.mkdir(parents=True, exist_ok=True)
    dummy_x = torch.randn(2, 3, 224, 224)

    batch_size = 128
    for _, row in elig_df.iterrows():
        fam = row["model_family"]
        tier = row["tier"]
        seed = int(row["verified_ckpt_seed"])
        ckpt_path = REPO_ROOT / row["checkpoint_path"]
        cfg_path = REPO_ROOT / row["config_path"]

        with open(cfg_path) as f:
            m_cfg = yaml.safe_load(f)
        model = build_model(m_cfg)
        ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_obj["model_state_dict"])
        model.eval()

        # Single-threaded PyTorch CPU batch=1 latency once per family
        if fam not in latency_by_family:
            lat_mean, lat_std = measure_cpu_batch1_latency(model)
            latency_by_family[fam] = (lat_mean, lat_std)
        else:
            lat_mean, lat_std = latency_by_family[fam]

        safe_tag = fam.replace(" ", "_").replace("+", "KD").replace("(", "").replace(")", "").replace("__", "_") + f"_seed{seed}"
        dyn_onnx_p = str(tmp_onnx_dir / f"{safe_tag}_dyn.onnx")
        torch.onnx.export(
            model,
            dummy_x,
            dyn_onnx_p,
            input_names=["input"],
            output_names=["output"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=True,
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=256)}},
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 0
        sess = ort.InferenceSession(dyn_onnx_p, sess_options=opts, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name

        # Verify numerical parity between PyTorch CPU and ONNX Runtime FP32 on first 64 real images
        x_chk_t = (imgs_u8[:64].float() / 255.0 - mean_t) / std_t
        with torch.inference_mode():
            pt_chk = model(x_chk_t).numpy()
        ort_chk = sess.run(None, {inp_name: x_chk_t.numpy()})[0]
        parity_max_diff = float(np.max(np.abs(pt_chk - ort_chk)))
        assert parity_max_diff < 1e-4, f"ORT-vs-PyTorch parity failed for {safe_tag}: {parity_max_diff}"

        t_inf0 = time.perf_counter()
        logits_all = np.empty((n_total, 9), dtype=np.float32)
        for s_i in range(0, n_total, batch_size):
            xb = ((imgs_u8[s_i : s_i + batch_size].float() / 255.0 - mean_t) / std_t).numpy()
            logits_all[s_i : s_i + len(xb)] = sess.run(None, {inp_name: xb})[0]
        inf_wall_s = time.perf_counter() - t_inf0

        # Protocol 1: Aligned-8 (n=20,000, BAC excluded)
        logits_a8 = logits_all[mask_aligned8]
        m_a8, cm_a8, preds_a8 = eval_logits_slice(logits_a8, y_aligned8, ALIGNED_8_IDX, ALIGNED_8)
        # Also record unmasked 9-head accuracy & BACK spillover on those 20,000 images
        preds_9_on_a8 = np.argmax(logits_a8, axis=1)
        acc_9_on_a8 = float(accuracy_score(y_aligned8, preds_9_on_a8) * 100.0)
        back_spill_pct = float(np.mean(preds_9_on_a8 == CLASS_TO_IDX["BACK"]) * 100.0)

        # Protocol 2: Full 9-class BAC sensitivity (n=22,500)
        m_9, cm_9, preds_9 = eval_logits_slice(logits_all, y_all_9, ALL_9_IDX, CRC_CLASSES)

        aligned8_preds_by_model[(fam, seed)] = preds_a8

        # Save confusion matrices (Aligned-8 8x8 and Sensitivity 9x9)
        pd.DataFrame(cm_a8, index=ALIGNED_8, columns=ALIGNED_8).to_csv(CM_DIR / f"cm_tsr_crc_aligned8_{safe_tag}.csv")
        pd.DataFrame(cm_9, index=CRC_CLASSES, columns=CRC_CLASSES).to_csv(CM_DIR / f"cm_tsr_crc_9class_{safe_tag}.csv")

        # Save compressed per-image predictions + top probabilities
        probs_9 = F.softmax(torch.from_numpy(logits_all), dim=1).numpy()
        probs_8 = np.zeros_like(probs_9)
        probs_8_sub = F.softmax(torch.from_numpy(logits_all[:, ALIGNED_8_IDX]), dim=1).numpy()
        probs_8[:, ALIGNED_8_IDX] = probs_8_sub

        # Compute restricted-8 argmax across all rows (NA/note for BAC rows in aligned-8, still logged cleanly)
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
        pred_df.to_csv(PRED_DIR / f"preds_tsr_crc_{safe_tag}.csv.gz", index=False, compression="gzip")

        # Append two rows cleanly (Protocol 1: Aligned-8; Protocol 2: 9-Class BAC sensitivity)
        for proto_name, n_ev, n_ex, ex_reason, res, extra_acc9, extra_spill in [
            ("Primary Aligned-8", 20000, 2500, "Excluded BAC (different definition from NCT BACK)", m_a8, acc_9_on_a8, back_spill_pct),
            ("Sensitivity 9-Class (BAC->BACK)", 22500, 0, "None (BAC mapped to BACK as semantic-mismatch sensitivity)", m_9, m_9["acc_pct"], np.nan),
        ]:
            rec = {
                "dataset": "TSR-CRC Test-set2",
                "protocol": proto_name,
                "model_family": fam,
                "tier": tier,
                "seed": seed,
                "checkpoint_path": row["checkpoint_path"],
                "checkpoint_sha256": row["checkpoint_sha256"],
                "n_evaluated": n_ev,
                "n_excluded": n_ex,
                "excluded_reason": ex_reason,
                "acc_pct": round(res["acc_pct"], 4),
                "balanced_acc_pct": round(res["balanced_acc_pct"], 4),
                "macro_f1": round(res["macro_f1"], 5),
                "weighted_f1": round(res["weighted_f1"], 5),
                "macro_ovr_auroc": round(res["macro_ovr_auroc"], 5),
                "unmasked_9head_acc_pct": round(extra_acc9, 4),
                "unmasked_9head_back_spill_pct": round(extra_spill, 4) if not np.isnan(extra_spill) else "",
                "cpu_batch1_latency_ms": round(lat_mean, 3),
                "cpu_batch1_latency_std_ms": round(lat_std, 3),
                "batched_eval_wall_s": round(inf_wall_s, 2),
                "inference_framework": f"ONNX Runtime {ort.__version__} FP32 (CPU)",
                "ort_vs_pt_max_abs_logit_diff": f"{parity_max_diff:.2e}",
            }
            for cls_name in CRC_CLASSES:
                if cls_name in res["per_class"]:
                    rec[f"prec_{cls_name}"] = round(res["per_class"][cls_name]["precision"], 5)
                    rec[f"rec_{cls_name}"] = round(res["per_class"][cls_name]["recall"], 5)
                    rec[f"f1_{cls_name}"] = round(res["per_class"][cls_name]["f1"], 5)
                else:
                    rec[f"prec_{cls_name}"] = ""
                    rec[f"rec_{cls_name}"] = ""
                    rec[f"f1_{cls_name}"] = ""
            per_seed_rows.append(rec)

        print(
            f"[EVAL] {fam:26s} s{seed} | Aligned-8: {m_a8['acc_pct']:.2f}% MF1={m_a8['macro_f1']:.4f} AUROC={m_a8['macro_ovr_auroc']:.4f} (BACK_spill={back_spill_pct:.2f}%) | "
            f"9-Cls: {m_9['acc_pct']:.2f}% MF1={m_9['macro_f1']:.4f} ({inf_wall_s:.1f}s)",
            flush=True,
        )

    out_csv = OUT_DIR / "tsr_crc_per_seed_results.csv"
    pd.DataFrame(per_seed_rows).to_csv(out_csv, index=False)

    # Summary & paired statistical analysis across matched 3-seed families (Protocol 1 & Protocol 2)
    res_df = pd.DataFrame(per_seed_rows)
    fam_summaries = {}
    for proto in ["Primary Aligned-8", "Sensitivity 9-Class (BAC->BACK)"]:
        fam_summaries[proto] = {}
        sub_p = res_df[res_df["protocol"] == proto]
        for fam, grp in sub_p.groupby("model_family"):
            grp = grp.sort_values("seed")
            fam_summaries[proto][fam] = {
                "seeds": grp["seed"].tolist(),
                "acc_vals": grp["acc_pct"].tolist(),
                "acc_mean": float(grp["acc_pct"].mean()),
                "acc_sd": float(grp["acc_pct"].std(ddof=1)),
                "bal_acc_mean": float(grp["balanced_acc_pct"].mean()),
                "bal_acc_sd": float(grp["balanced_acc_pct"].std(ddof=1)),
                "macro_f1_vals": grp["macro_f1"].tolist(),
                "macro_f1_mean": float(grp["macro_f1"].mean()),
                "macro_f1_sd": float(grp["macro_f1"].std(ddof=1)),
                "auroc_mean": float(grp["macro_ovr_auroc"].mean()),
                "auroc_sd": float(grp["macro_ovr_auroc"].std(ddof=1)),
            }

    # Paired comparisons on Aligned-8 (df=2 paired t-tests + image-level McNemar & image-level bootstrap B=2000)
    paired_stats = {}
    comp_pairs = [
        ("MedLite-CRC + KD", "Plain CNN + KD"),
        ("MedLite-CRC + KD", "ShuffleNetV2 + KD"),
        ("Plain CNN + KD", "ShuffleNetV2 + KD"),
        ("MedLite-CRC + KD", "Width-Only CNN + KD"),
        ("MedLite-CRC + KD", "Coordinate Attention + KD"),
        ("MedLite-CRC + KD", "SEBlock + KD"),
    ]
    sub_a8 = res_df[res_df["protocol"] == "Primary Aligned-8"]
    rng_boot = np.random.default_rng(42)
    boot_idx = rng_boot.integers(0, len(y_aligned8), size=(2000, len(y_aligned8)))

    for fam_a, fam_b in comp_pairs:
        a_rows = sub_a8[sub_a8["model_family"] == fam_a].sort_values("seed")
        b_rows = sub_a8[sub_a8["model_family"] == fam_b].sort_values("seed")
        acc_diff = a_rows["acc_pct"].to_numpy() - b_rows["acc_pct"].to_numpy()
        mf1_diff = a_rows["macro_f1"].to_numpy() - b_rows["macro_f1"].to_numpy()
        t_acc = stats.ttest_rel(a_rows["acc_pct"].to_numpy(), b_rows["acc_pct"].to_numpy())
        t_mf1 = stats.ttest_rel(a_rows["macro_f1"].to_numpy(), b_rows["macro_f1"].to_numpy())

        per_seed_mcnemar = {}
        pooled_a_ok = []
        pooled_b_ok = []
        for s in [42, 43, 44]:
            a_ok = (aligned8_preds_by_model[(fam_a, s)] == y_aligned8)
            b_ok = (aligned8_preds_by_model[(fam_b, s)] == y_aligned8)
            pooled_a_ok.append(a_ok)
            pooled_b_ok.append(b_ok)
            a1, b1, p_mc = mcnemar_exact_p(a_ok, b_ok)
            # Image-level paired accuracy bootstrap for seed 42 (or all seeds)
            diff_vec = (a_ok.astype(np.float32) - b_ok.astype(np.float32)) * 100.0
            b_means = diff_vec[boot_idx].mean(axis=1)
            ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
            per_seed_mcnemar[str(s)] = {
                "a_only_ok": a1, "b_only_ok": b1, "mcnemar_exact_p": p_mc,
                "img_boot95_ci_low": float(ci_lo), "img_boot95_ci_high": float(ci_hi),
            }

        # Pooled across 3 seeds (60,000 paired tile outcomes — treat carefully as image-level descriptive)
        p_a = np.concatenate(pooled_a_ok)
        p_b = np.concatenate(pooled_b_ok)
        pa1, pb1, pp_mc = mcnemar_exact_p(p_a, p_b)
        paired_stats[f"{fam_a} vs {fam_b}"] = {
            "per_seed_acc_diff_pp": acc_diff.tolist(),
            "mean_acc_diff_pp": float(acc_diff.mean()),
            "sd_acc_diff_pp": float(acc_diff.std(ddof=1)),
            "paired_t_acc_p": float(t_acc.pvalue),
            "per_seed_mf1_diff": mf1_diff.tolist(),
            "mean_mf1_diff": float(mf1_diff.mean()),
            "paired_t_mf1_p": float(t_mf1.pvalue),
            "per_seed_image_mcnemar_and_boot95": per_seed_mcnemar,
            "pooled_3seed_mcnemar": {"a_only_ok": pa1, "b_only_ok": pb1, "p_exact": pp_mc},
        }

    # Blocked placeholder row for Central Finland (Mendeley Cloudflare anti-bot challenge)
    fin_df = pd.DataFrame([{
        "dataset": "Central Finland (Mendeley DOI: 10.17632/37t2d6xmy2.1)",
        "status": "BLOCKED_CLOUDFLARE_ANTI_BOT_CHALLENGE",
        "http_status": "403 Forbidden (cf-mitigated: challenge; challenges.cloudflare.com)",
        "expected_n_total": 2770,
        "verified_classes": "stroma=973; other=903; tumor=894 (from Mendeley public API)",
        "evaluated_n": 0,
        "accuracy_pct": "",
        "macro_f1": "",
        "balanced_acc_pct": "",
        "macro_ovr_auroc": "",
        "note": "Public file downloads blocked by Cloudflare anti-bot challenge; per strict safety policy anti-bot gates are never bypassed programmatically.",
    }])
    fin_df.to_csv(OUT_DIR / "BATCH3_CENTRAL_FINLAND_PER_SEED_RESULTS.csv", index=False)

    summary_json = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_cuda_is_available": torch.cuda.is_available(),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "family_summaries": fam_summaries,
        "paired_aligned8_stats": paired_stats,
    }
    with open(OUT_DIR / "tsr_crc_summary_stats.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    print(f"[DONE] Batch 3 TSR-CRC CPU evals complete in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
