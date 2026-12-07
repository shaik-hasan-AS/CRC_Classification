#!/usr/bin/env python3
"""
Read-only frozen evaluation of the MedLite-CRC + KD final-60 checkpoints
(seeds 42, 43, 44) on STARC-9 (data/STARC-9-10percent/val) and
CRC-5000 (data/CRC-5000_mapped) with strict GPU time accounting.

Writes outputs strictly inside --out-dir without modifying any existing
checkpoints, JSONs, CSVs, logs, or manuscript files.
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import CLASS_TO_IDX, CRC_CLASSES
from data.transforms import get_val_transforms
from models.medlite_crc import build_model
from scripts.eval_frozen_external import (
    OVERLAP_7,
    OVERLAP_7_IDX,
    STARC9_ALIGNED_8,
    STARC9_ALIGNED_8_IDX,
    build_starc9_dedup_keep_mask,
)
from utils.metrics import load_checkpoint

SPECS = [
    (42, "MedLite-CRC KD (Seed 42)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt"),
    (43, "MedLite-CRC KD (Seed 43, final60)", "configs/kd_mobilenet_seed43_final60.yaml", "outputs/checkpoints_kd_mobilenet_seed43_final60/ckpt_epoch055_acc0.9938.pt"),
    (44, "MedLite-CRC KD (Seed 44, final60)", "configs/kd_mobilenet_seed44_final60.yaml", "outputs/checkpoints_kd_mobilenet_seed44_final60/ckpt_epoch057_acc0.9951.pt"),
]


class PathDataset(Dataset):
    def __init__(self, samples, tf):
        self.samples = samples
        self.tf = tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        return self.tf(rgb), y


class ZeroPadCRC5000(Dataset):
    def __init__(self, samples, mean, std):
        self.samples = samples
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        pad_l = (224 - w) // 2
        pad_t = (224 - h) // 2
        pad_r = 224 - w - pad_l
        pad_b = 224 - h - pad_t
        if pad_l >= 0 and pad_t >= 0:
            rgb = TF.pad(rgb, (pad_l, pad_t, pad_r, pad_b), fill=0)
        else:
            rgb = rgb.resize((224, 224), Image.BILINEAR)
        t = TF.to_tensor(rgb)
        t = TF.normalize(t, self.mean, self.std)
        return t, y


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_batched_inference(model, loader, device, use_amp: bool):
    """Run inference while separating DataLoader I/O/CPU transform time vs GPU compute time."""
    model.eval()
    logits_all, labels_all = [], []
    gpu_time_s = 0.0
    io_time_s = 0.0

    use_cuda = device.type == "cuda"
    t_prev = time.perf_counter()
    with torch.inference_mode():
        for xb, yb in loader:
            t_batch_ready = time.perf_counter()
            io_time_s += t_batch_ready - t_prev

            if use_cuda:
                torch.cuda.synchronize(device)
            t_gpu0 = time.perf_counter()
            xb_dev = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(use_cuda and use_amp)):
                out = model(xb_dev)
            if use_cuda:
                torch.cuda.synchronize(device)
            t_gpu1 = time.perf_counter()
            gpu_time_s += t_gpu1 - t_gpu0

            logits_all.append(out.float().cpu())
            labels_all.append(yb)
            t_prev = time.perf_counter()

    return (
        torch.cat(logits_all, 0).numpy(),
        torch.cat(labels_all, 0).numpy(),
        gpu_time_s,
        io_time_s,
    )


def detailed_metrics(labels, preds, class_names, label_indices):
    acc_pct = accuracy_score(labels, preds) * 100.0
    macro_p = precision_score(labels, preds, labels=label_indices, average="macro", zero_division=0)
    macro_r = recall_score(labels, preds, labels=label_indices, average="macro", zero_division=0)
    macro_f1 = f1_score(labels, preds, labels=label_indices, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, preds, labels=label_indices, average="weighted", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=label_indices)
    rep = classification_report(
        labels, preds, labels=label_indices, target_names=class_names, output_dict=True, zero_division=0
    )
    per_class = {
        c: {
            "precision": round(float(rep[c]["precision"]), 6),
            "recall": round(float(rep[c]["recall"]), 6),
            "f1": round(float(rep[c]["f1-score"]), 6),
            "support": int(rep[c]["support"]),
        }
        for c in class_names
    }
    return {
        "n_samples": int(len(labels)),
        "accuracy_pct": round(float(acc_pct), 4),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "per_class": per_class,
        "confusion_matrix_labels": class_names,
        "confusion_matrix": cm.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--pilot", action="store_true", help="Run 512-image pilot comparing AMP vs FP32 speed & agreement")
    parser.add_argument("--no-amp", action="store_true", help="Use FP32 instead of AMP autocast")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--budget-minutes", type=float, default=30.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.no_amp

    with open(REPO_ROOT / "configs/config.yaml") as f:
        tf_cfg = yaml.safe_load(f)
    tf_cfg["data"]["augmentation"]["use_foreground_masking"] = False
    tf_resize = get_val_transforms(tf_cfg)

    if args.pilot:
        print(f"=== PILOT MODE | device={device} | gpu={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'} ===")
        seed, label, cfg_rel, ckpt_rel = SPECS[0]
        with open(REPO_ROOT / cfg_rel) as f:
            mc = yaml.safe_load(f)
        model = build_model(mc).to(device)
        load_checkpoint(str(REPO_ROOT / ckpt_rel), model)

        for ds_name, ds_root in [("CRC-5000_mapped", "data/CRC-5000_mapped"), ("STARC-9", "data/STARC-9-10percent/val")]:
            t0 = time.perf_counter()
            raw_ds = ImageFolder(str(REPO_ROOT / ds_root))
            mapped = [(p, CLASS_TO_IDX[raw_ds.classes[y]]) for p, y in raw_ds.samples]
            scan_s = time.perf_counter() - t0
            sub = Subset(PathDataset(mapped, tf_resize), list(range(min(512, len(mapped)))))
            loader = DataLoader(sub, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            log_amp, y_amp, gpu_amp, io_amp = run_batched_inference(model, loader, device, use_amp=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            log_fp32, y_fp32, gpu_fp32, io_fp32 = run_batched_inference(model, loader, device, use_amp=False)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            assert np.array_equal(y_amp, y_fp32)
            pred_agree = float((log_amp.argmax(1) == log_fp32.argmax(1)).mean() * 100.0)
            max_diff = float(np.max(np.abs(log_amp - log_fp32)))
            est_full_amp_s = (gpu_amp + io_amp) * (len(mapped) / len(sub))
            print(
                f"{ds_name:16s} | n_total={len(mapped):5d} | scan={scan_s:.3f}s | n_pilot={len(sub)} | "
                f"AMP gpu={gpu_amp:.3f}s io={io_amp:.3f}s (est full={est_full_amp_s:.2f}s/ckpt) | "
                f"FP32 gpu={gpu_fp32:.3f}s io={io_fp32:.3f}s | agree={pred_agree:.2f}% max_logit_diff={max_diff:.5f}"
            )
        return

    budget_s = args.budget_minutes * 60.0
    t_wall_start = time.perf_counter()
    total_gpu_s = 0.0
    total_io_s = 0.0

    # Verify checkpoints first
    ckpt_meta = []
    for seed, label, cfg_rel, ckpt_rel in SPECS:
        p = REPO_ROOT / ckpt_rel
        assert p.exists(), f"Missing checkpoint: {p}"
        ckpt_meta.append({
            "seed": seed,
            "label": label,
            "config_path": cfg_rel,
            "checkpoint_path": ckpt_rel,
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    # Load dataset manifests once (separate dataset loading time)
    t_load0 = time.perf_counter()
    crc5_raw = ImageFolder(str(REPO_ROOT / "data/CRC-5000_mapped"))
    crc5_samples = [(p, CLASS_TO_IDX[crc5_raw.classes[y]]) for p, y in crc5_raw.samples]
    crc5_resize_ds = PathDataset(crc5_samples, tf_resize)
    crc5_zpad_ds = ZeroPadCRC5000(
        crc5_samples,
        tf_cfg["data"]["augmentation"]["normalize_mean"],
        tf_cfg["data"]["augmentation"]["normalize_std"],
    )
    crc5_resize_loader = DataLoader(crc5_resize_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    crc5_zpad_loader = DataLoader(crc5_zpad_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    crc5_scan_s = time.perf_counter() - t_load0

    t_load1 = time.perf_counter()
    starc9_raw = ImageFolder(str(REPO_ROOT / "data/STARC-9-10percent/val"))
    starc9_samples = [(p, CLASS_TO_IDX[starc9_raw.classes[y]]) for p, y in starc9_raw.samples]
    starc9_cohorts = np.array([Path(p).name.split("__")[0] for p, _ in starc9_samples])
    starc9_keep_mask, starc9_pairs = build_starc9_dedup_keep_mask(
        starc9_samples, starc9_cohorts, starc9_raw.classes, str(REPO_ROOT / "results/starc9_duplicate_pairs.csv")
    )
    starc9_ds = PathDataset(starc9_samples, tf_resize)
    starc9_loader = DataLoader(
        starc9_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )
    starc9_scan_s = time.perf_counter() - t_load1

    results = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "amp_autocast": use_amp,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "preprocessing": {
                "use_foreground_masking": False,
                "resize": 224,
                "normalize_mean": tf_cfg["data"]["augmentation"]["normalize_mean"],
                "normalize_std": tf_cfg["data"]["augmentation"]["normalize_std"],
            },
            "dataset_scan_seconds": {
                "crc5000_mapped": round(crc5_scan_s, 4),
                "starc9_val": round(starc9_scan_s, 4),
            },
            "checkpoints": ckpt_meta,
        },
        "runs": [],
        "crc5000": {},
        "starc9": {},
    }

    crc5_preds_path = out_dir / "crc5000_per_image_predictions.csv.gz"
    starc9_preds_path = out_dir / "starc9_per_image_predictions.csv.gz"

    with gzip.open(crc5_preds_path, "wt", newline="", encoding="utf-8") as f_c5, \
         gzip.open(starc9_preds_path, "wt", newline="", encoding="utf-8") as f_s9:
        w_c5 = csv.DictWriter(f_c5, fieldnames=["seed", "preprocessing", "sample_index", "path", "true_label", "pred_9way", "pred_7way_restricted"])
        w_c5.writeheader()
        w_s9 = csv.DictWriter(f_s9, fieldnames=["seed", "sample_index", "path", "cohort", "true_label", "pred_9way", "pred_8way_restricted"])
        w_s9.writeheader()

        for cmeta in ckpt_meta:
            seed = cmeta["seed"]
            with open(REPO_ROOT / cmeta["config_path"]) as f:
                mc = yaml.safe_load(f)
            model = build_model(mc).to(device)
            load_checkpoint(str(REPO_ROOT / cmeta["checkpoint_path"]), model)

            # ── Check remaining budget before CRC-5000 ──
            if (time.perf_counter() - t_wall_start) > budget_s * 0.90:
                print(f"[STOP] Approaching 30-min budget before CRC-5000 seed {seed}")
                break

            # 1. CRC-5000 Resize (224x224) + ZeroPad (224x224) sensitivity
            c5_start = datetime.now(timezone.utc).isoformat()
            log_r, y_r, gpu_r, io_r = run_batched_inference(model, crc5_resize_loader, device, use_amp=use_amp)
            log_z, y_z, gpu_z, io_z = run_batched_inference(model, crc5_zpad_loader, device, use_amp=use_amp)
            c5_end = datetime.now(timezone.utc).isoformat()
            total_gpu_s += gpu_r + gpu_z
            total_io_s += io_r + io_z

            def eval_crc5_block(logits, labels):
                p9 = logits.argmax(axis=1)
                sub = logits[:, OVERLAP_7_IDX]
                p7 = np.array([OVERLAP_7_IDX[j] for j in sub.argmax(axis=1)])
                m7 = detailed_metrics(labels, p7, OVERLAP_7, OVERLAP_7_IDX)
                # Full 9-class head predictions evaluated over the 7 overlapping true classes
                acc9 = accuracy_score(labels, p9) * 100.0
                rep9 = classification_report(labels, p9, labels=OVERLAP_7_IDX, target_names=OVERLAP_7, output_dict=True, zero_division=0)
                cm_7x9 = confusion_matrix(labels, p9, labels=list(range(9)))[OVERLAP_7_IDX, :]
                spill = float(np.isin(p9, [CLASS_TO_IDX["MUC"], CLASS_TO_IDX["MUS"]]).mean() * 100.0)
                return {
                    "7class_restricted": m7,
                    "9class_head_on_7classes": {
                        "n_samples": int(len(labels)),
                        "accuracy_pct": round(float(acc9), 4),
                        "7cls_macro_precision": round(float(rep9["macro avg"]["precision"]), 6),
                        "7cls_macro_recall": round(float(rep9["macro avg"]["recall"]), 6),
                        "7cls_macro_f1": round(float(rep9["macro avg"]["f1-score"]), 6),
                        "muc_mus_spillover_pct": round(spill, 4),
                        "confusion_matrix_7x9": cm_7x9.tolist(),
                    },
                }, p9, p7

            c5_res_metrics, p9_r, p7_r = eval_crc5_block(log_r, y_r)
            c5_zp_metrics, p9_z, p7_z = eval_crc5_block(log_z, y_z)
            for prep_tag, samples_l, y_arr, p9_arr, p7_arr in [
                ("resize_224", crc5_samples, y_r, p9_r, p7_r),
                ("zeropad_224", crc5_samples, y_z, p9_z, p7_z),
            ]:
                for i, ((pth, _), yy, pr9, pr7) in enumerate(zip(samples_l, y_arr, p9_arr, p7_arr)):
                    w_c5.writerow({
                        "seed": seed, "preprocessing": prep_tag, "sample_index": i,
                        "path": os.path.relpath(pth, REPO_ROOT),
                        "true_label": CRC_CLASSES[int(yy)],
                        "pred_9way": CRC_CLASSES[int(pr9)],
                        "pred_7way_restricted": CRC_CLASSES[int(pr7)],
                    })

            results["crc5000"][f"seed_{seed}"] = {
                "checkpoint": cmeta["checkpoint_path"],
                "sha256": cmeta["sha256"],
                "resize_224": c5_res_metrics,
                "zeropad_224": c5_zp_metrics,
                "timing": {
                    "start_utc": c5_start, "end_utc": c5_end,
                    "resize_gpu_s": round(gpu_r, 4), "resize_io_s": round(io_r, 4),
                    "zeropad_gpu_s": round(gpu_z, 4), "zeropad_io_s": round(io_z, 4),
                },
            }
            results["runs"].append({
                "dataset": "CRC-5000_mapped", "seed": seed,
                "start_utc": c5_start, "end_utc": c5_end,
                "gpu_s": round(gpu_r + gpu_z, 4), "io_s": round(io_r + io_z, 4),
            })
            print(
                f"[CRC-5000 s{seed}] Resize 7cls={c5_res_metrics['7class_restricted']['accuracy_pct']:.2f}% "
                f"(MF1={c5_res_metrics['7class_restricted']['macro_f1']:.4f}) | ZeroPad={c5_zp_metrics['7class_restricted']['accuracy_pct']:.2f}% "
                f"| gpu={gpu_r+gpu_z:.2f}s io={io_r+io_z:.2f}s",
                flush=True,
            )

            # ── Check remaining budget before STARC-9 ──
            if (time.perf_counter() - t_wall_start) > budget_s * 0.90:
                print(f"[STOP] Approaching 30-min budget before STARC-9 seed {seed}")
                break

            # 2. STARC-9 (92,000 raw / 82,500 aligned 8-class / 82,430 deduplicated aligned 8-class)
            s9_start = datetime.now(timezone.utc).isoformat()
            log_s9, y_s9, gpu_s9, io_s9 = run_batched_inference(model, starc9_loader, device, use_amp=use_amp)
            s9_end = datetime.now(timezone.utc).isoformat()
            total_gpu_s += gpu_s9
            total_io_s += io_s9

            p9_s9 = log_s9.argmax(axis=1)
            sub_s9 = log_s9[:, STARC9_ALIGNED_8_IDX]
            p8_s9 = np.array([STARC9_ALIGNED_8_IDX[j] for j in sub_s9.argmax(axis=1)])
            for i, ((pth, _), coh, yy, pr9, pr8) in enumerate(zip(starc9_samples, starc9_cohorts, y_s9, p9_s9, p8_s9)):
                w_s9.writerow({
                    "seed": seed, "sample_index": i, "path": os.path.relpath(pth, REPO_ROOT),
                    "cohort": str(coh), "true_label": CRC_CLASSES[int(yy)],
                    "pred_9way": CRC_CLASSES[int(pr9)], "pred_8way_restricted": CRC_CLASSES[int(pr8)],
                })

            non_bld = y_s9 != CLASS_TO_IDX["BACK"]
            dedup_non_bld = starc9_keep_mask & non_bld

            aligned8_orig = detailed_metrics(y_s9[non_bld], p8_s9[non_bld], STARC9_ALIGNED_8, STARC9_ALIGNED_8_IDX)
            aligned8_dedup = detailed_metrics(y_s9[dedup_non_bld], p8_s9[dedup_non_bld], STARC9_ALIGNED_8, STARC9_ALIGNED_8_IDX)
            raw_9cls = detailed_metrics(y_s9, p9_s9, CRC_CLASSES, list(range(9)))

            # 9-way head evaluated over the 8 aligned non-BLD classes
            cm_8x9 = confusion_matrix(y_s9[non_bld], p9_s9[non_bld], labels=list(range(9)))[STARC9_ALIGNED_8_IDX, :]
            acc_9way_non_bld = accuracy_score(y_s9[non_bld], p9_s9[non_bld]) * 100.0
            rep_9way_8 = classification_report(
                y_s9[non_bld], p9_s9[non_bld], labels=STARC9_ALIGNED_8_IDX, target_names=STARC9_ALIGNED_8,
                output_dict=True, zero_division=0
            )
            aligned8_9way = {
                "n_samples": int(non_bld.sum()),
                "accuracy_pct": round(float(acc_9way_non_bld), 4),
                "8cls_macro_precision": round(float(rep_9way_8["macro avg"]["precision"]), 6),
                "8cls_macro_recall": round(float(rep_9way_8["macro avg"]["recall"]), 6),
                "8cls_macro_f1": round(float(rep_9way_8["macro avg"]["f1-score"]), 6),
                "pred_back_pct": round(float((p9_s9[non_bld] == CLASS_TO_IDX["BACK"]).mean() * 100.0), 4),
                "confusion_matrix_8x9": cm_8x9.tolist(),
            }

            cohorts_m = {}
            for coh in ["curated_tcga_20k", "stanford_large_54k", "stanford_small_18k"]:
                cmask = non_bld & (starc9_cohorts == coh)
                cohorts_m[coh] = detailed_metrics(y_s9[cmask], p8_s9[cmask], STARC9_ALIGNED_8, STARC9_ALIGNED_8_IDX)

            results["starc9"][f"seed_{seed}"] = {
                "checkpoint": cmeta["checkpoint_path"],
                "sha256": cmeta["sha256"],
                "aligned_8class_82500": aligned8_orig,
                "aligned_8class_9way_head_82500": aligned8_9way,
                "aligned_8class_deduplicated_82430": aligned8_dedup,
                "aligned_8class_cohorts": cohorts_m,
                "raw_9class_with_bld_confounded_92000": raw_9cls,
                "timing": {
                    "start_utc": s9_start, "end_utc": s9_end,
                    "gpu_s": round(gpu_s9, 4), "io_s": round(io_s9, 4),
                },
            }
            results["runs"].append({
                "dataset": "STARC-9", "seed": seed,
                "start_utc": s9_start, "end_utc": s9_end,
                "gpu_s": round(gpu_s9, 4), "io_s": round(io_s9, 4),
            })
            print(
                f"[STARC-9 s{seed}] Aligned8(82.5K)={aligned8_orig['accuracy_pct']:.2f}% (MF1={aligned8_orig['macro_f1']:.4f}) | "
                f"Dedup(82.43K)={aligned8_dedup['accuracy_pct']:.2f}% | Raw9(92K)={raw_9cls['accuracy_pct']:.2f}% "
                f"| gpu={gpu_s9:.2f}s io={io_s9:.2f}s",
                flush=True,
            )

    wall_total_s = time.perf_counter() - t_wall_start
    results["metadata"]["total_gpu_seconds"] = round(total_gpu_s, 4)
    results["metadata"]["total_io_seconds"] = round(total_io_s, 4)
    results["metadata"]["total_wall_seconds"] = round(wall_total_s, 4)
    results["metadata"]["budget_seconds"] = round(budget_s, 2)

    # 3-seed summary helper (only if all 3 completed)
    def summarize_3seeds(vals):
        arr = np.array(vals, dtype=np.float64)
        return {
            "n_seeds": int(len(arr)),
            "mean": round(float(np.mean(arr)), 4),
            "sample_sd_ddof1": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else None,
        }

    s9_seeds = sorted(results["starc9"].keys())
    c5_seeds = sorted(results["crc5000"].keys())
    results["summary_3seed"] = {}
    if len(s9_seeds) == 3:
        results["summary_3seed"]["starc9_aligned8_82500"] = {
            "accuracy_pct": summarize_3seeds([results["starc9"][k]["aligned_8class_82500"]["accuracy_pct"] for k in s9_seeds]),
            "macro_precision": summarize_3seeds([results["starc9"][k]["aligned_8class_82500"]["macro_precision"] for k in s9_seeds]),
            "macro_recall": summarize_3seeds([results["starc9"][k]["aligned_8class_82500"]["macro_recall"] for k in s9_seeds]),
            "macro_f1": summarize_3seeds([results["starc9"][k]["aligned_8class_82500"]["macro_f1"] for k in s9_seeds]),
            "weighted_f1": summarize_3seeds([results["starc9"][k]["aligned_8class_82500"]["weighted_f1"] for k in s9_seeds]),
        }
        results["summary_3seed"]["starc9_aligned8_dedup_82430"] = {
            "accuracy_pct": summarize_3seeds([results["starc9"][k]["aligned_8class_deduplicated_82430"]["accuracy_pct"] for k in s9_seeds]),
            "macro_f1": summarize_3seeds([results["starc9"][k]["aligned_8class_deduplicated_82430"]["macro_f1"] for k in s9_seeds]),
        }
    if len(c5_seeds) == 3:
        results["summary_3seed"]["crc5000_resize224_7cls_restricted"] = {
            "accuracy_pct": summarize_3seeds([results["crc5000"][k]["resize_224"]["7class_restricted"]["accuracy_pct"] for k in c5_seeds]),
            "macro_precision": summarize_3seeds([results["crc5000"][k]["resize_224"]["7class_restricted"]["macro_precision"] for k in c5_seeds]),
            "macro_recall": summarize_3seeds([results["crc5000"][k]["resize_224"]["7class_restricted"]["macro_recall"] for k in c5_seeds]),
            "macro_f1": summarize_3seeds([results["crc5000"][k]["resize_224"]["7class_restricted"]["macro_f1"] for k in c5_seeds]),
            "weighted_f1": summarize_3seeds([results["crc5000"][k]["resize_224"]["7class_restricted"]["weighted_f1"] for k in c5_seeds]),
        }
        results["summary_3seed"]["crc5000_resize224_9cls_head"] = {
            "accuracy_pct": summarize_3seeds([results["crc5000"][k]["resize_224"]["9class_head_on_7classes"]["accuracy_pct"] for k in c5_seeds]),
            "macro_f1": summarize_3seeds([results["crc5000"][k]["resize_224"]["9class_head_on_7classes"]["7cls_macro_f1"] for k in c5_seeds]),
        }

    with open(out_dir / "frozen_eval_final60_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Export consolidated CSV
    csv_rows = []
    for sk in c5_seeds:
        seed_num = int(sk.split("_")[1])
        for prep in ["resize_224", "zeropad_224"]:
            b7 = results["crc5000"][sk][prep]["7class_restricted"]
            b9 = results["crc5000"][sk][prep]["9class_head_on_7classes"]
            csv_rows.append({
                "dataset": "CRC-5000_mapped",
                "subset": "7class_restricted",
                "preprocessing": prep,
                "seed": seed_num,
                "checkpoint": results["crc5000"][sk]["checkpoint"],
                "checkpoint_sha256": results["crc5000"][sk]["sha256"],
                "n_samples": b7["n_samples"],
                "accuracy_pct": b7["accuracy_pct"],
                "macro_precision": b7["macro_precision"],
                "macro_recall": b7["macro_recall"],
                "macro_f1": b7["macro_f1"],
                "weighted_f1": b7["weighted_f1"],
                "extra_metric_note": f"9cls_head_acc={b9['accuracy_pct']}%, 9cls_head_MF1={b9['7cls_macro_f1']}, muc_mus_spillover={b9['muc_mus_spillover_pct']}%",
            })
    for sk in s9_seeds:
        seed_num = int(sk.split("_")[1])
        for sub_key, sub_name in [
            ("aligned_8class_82500", "aligned_8class_82500"),
            ("aligned_8class_deduplicated_82430", "aligned_8class_deduplicated_82430"),
            ("raw_9class_with_bld_confounded_92000", "raw_9class_92000_bld_confounded"),
        ]:
            b = results["starc9"][sk][sub_key]
            note = ""
            if sub_key == "aligned_8class_82500":
                b9 = results["starc9"][sk]["aligned_8class_9way_head_82500"]
                note = f"9way_head_acc={b9['accuracy_pct']}%, 9way_head_MF1={b9['8cls_macro_f1']}, pred_back={b9['pred_back_pct']}%"
            csv_rows.append({
                "dataset": "STARC-9",
                "subset": sub_name,
                "preprocessing": "resize_224",
                "seed": seed_num,
                "checkpoint": results["starc9"][sk]["checkpoint"],
                "checkpoint_sha256": results["starc9"][sk]["sha256"],
                "n_samples": b["n_samples"],
                "accuracy_pct": b["accuracy_pct"],
                "macro_precision": b["macro_precision"],
                "macro_recall": b["macro_recall"],
                "macro_f1": b["macro_f1"],
                "weighted_f1": b["weighted_f1"],
                "extra_metric_note": note,
            })

    with open(out_dir / "consolidated_final60_frozen_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"[DONE] Total GPU time={total_gpu_s:.2f}s | I/O time={total_io_s:.2f}s | Wall time={wall_total_s:.2f}s")
    print(f"[SAVED] {out_dir / 'frozen_eval_final60_results.json'}")
    print(f"[SAVED] {out_dir / 'consolidated_final60_frozen_eval.csv'}")


if __name__ == "__main__":
    main()
