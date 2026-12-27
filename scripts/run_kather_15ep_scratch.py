#!/usr/bin/env python3
"""
scripts/run_kather_15ep_scratch.py

Controlled Priority A runner for Kather MSI/MSS 15-epoch scratch training &
patient-level evaluation (strictly zero test-label leakage during training/selection).

Reuses exact data split, augmentations, model builder, optimizer, scheduler,
loss criterion, AMP, and checkpoint manager from train.py and data/dataset.py.
Implements a deadline watchdog, per-epoch CSV logging, GPU telemetry via nvidia-smi,
and deterministic patient-level evaluation on all 109 TCGA test patients.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import get_train_val_loaders  # noqa: E402
from data.transforms import get_val_transforms  # noqa: E402
from models.medlite_crc import build_model, count_parameters  # noqa: E402
from train import (  # noqa: E402
    build_criterion,
    build_optimizer,
    build_scheduler,
    evaluate,
    set_seed,
    train_one_epoch,
)
from utils.metrics import CheckpointManager, EarlyStopping, load_checkpoint  # noqa: E402


GPU_LOG_CSV = REPO_ROOT / "outputs/logs_kather_15ep_seed42_gpu.csv"
GLOBAL_MAX_GPU_HOURS = 3.75  # 3h 45m hard GPU activity cap for Batch 5
HARD_MIN_REMAINING_HOURS = 2.30
INITIAL_REMAINING_HOURS = 6.05045


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def query_nvidia_smi():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        util, mem = [x.strip() for x in out.splitlines()[0].split(",")]
        return float(util), float(mem)
    except Exception:
        return -1.0, -1.0


def cumulative_batch5_gpu_hours() -> float:
    if not GPU_LOG_CSV.exists():
        return 0.0
    total = 0.0
    with open(GPU_LOG_CSV, "r", newline="") as f:
        for row in csv.DictReader(f):
            total += float(row["gpu_hours_used"])
    return total


def append_gpu_log(row_dict: dict):
    fieldnames = [
        "experiment_name",
        "pid",
        "start_timestamp",
        "stop_timestamp",
        "wall_seconds",
        "gpu_hours_used",
        "cumulative_batch5_hours",
        "remaining_total_budget_hours",
        "gpu_util_pct",
        "gpu_vram_mib",
        "epoch_completed",
        "ckpt_save_status",
        "exit_status",
    ]
    write_hdr = not GPU_LOG_CSV.exists()
    with open(GPU_LOG_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_hdr:
            w.writeheader()
        w.writerow(row_dict)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / denom
    return (center - half) * 100.0, (center + half) * 100.0


def run_training(cfg_path: Path, max_epochs: int, out_subdir: str, exp_name: str, deadline_ts: float):
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["training"]["epochs"] = max_epochs
    seed = cfg.get("project", {}).get("seed", 42)
    set_seed(seed)

    out_root = REPO_ROOT / "outputs/kather_scratch_15ep_eval" / out_subdir
    ckpt_dir = out_root / "checkpoints"
    log_dir = out_root / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for Batch 5 GPU run"

    pid = os.getpid()
    stop_flag = {"triggered": False}

    def handle_sig(signum, _frame):
        stop_flag["triggered"] = True
        print(f"\n[WATCHDOG] Signal {signum} caught — finishing current step safely.", flush=True)

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    start_ts_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t_run_start = time.perf_counter()

    train_loader, val_loader = get_train_val_loaders(cfg)
    model = build_model(cfg).to(device)
    pstats = count_parameters(model)
    print(f"[MODEL] {exp_name} | seed={seed} | params={pstats['total_params']:,} | epochs={max_epochs}", flush=True)

    criterion = build_criterion(cfg, train_loader.dataset).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = GradScaler(enabled=cfg["training"].get("mixed_precision", True))
    ckpt_mgr = CheckpointManager(str(ckpt_dir), top_k=cfg["outputs"].get("save_top_k", 3))
    early_stop = EarlyStopping(patience=cfg["training"].get("early_stopping_patience", 10), min_delta=1e-4)

    hist_rows = []
    best_val_acc = 0.0
    best_ckpt_path = None
    last_epoch_completed = 0
    ckpt_saved_ok = True
    exit_status = "completed"
    util_samples, vram_samples = [], []

    for epoch in range(max_epochs):
        if time.time() >= deadline_ts or stop_flag["triggered"]:
            exit_status = "deadline_stopped"
            print(f"[WATCHDOG] Deadline/signal reached before epoch {epoch + 1}; stopping safely.", flush=True)
            break

        t_ep0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_m = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, cfg, epoch, teacher=None)
        u, m = query_nvidia_smi()
        if u >= 0:
            util_samples.append(u)
            vram_samples.append(m)
        val_m = evaluate(model, val_loader, criterion, device, cfg, "val")
        scheduler.step()
        torch.cuda.synchronize()
        ep_time = time.perf_counter() - t_ep0
        last_epoch_completed = epoch + 1

        val_acc = float(val_m["accuracy"])
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_ckpt_path = ckpt_mgr.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "seed": seed,
                    "config": cfg,
                },
                val_acc,
                epoch,
            )

        last_path = ckpt_dir / "last_checkpoint.pt"
        tmp_last = ckpt_dir / "last_checkpoint.pt.tmp"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_acc": best_val_acc,
                "early_stop_best": early_stop.best_score,
                "early_stop_counter": early_stop.counter,
                "seed": seed,
                "config": cfg,
            },
            tmp_last,
        )
        os.replace(tmp_last, last_path)

        hist_rows.append(
            {
                "epoch_1idx": epoch + 1,
                "epoch_0idx": epoch,
                "epochs_cap": max_epochs,
                "lr": round(lr, 8),
                "train_loss": train_m["loss"],
                "train_acc": train_m["accuracy"],
                "train_macro_f1": train_m["macro_f1"],
                "val_loss": val_m["loss"],
                "val_acc": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "epoch_time_s": round(ep_time, 2),
                "is_best": bool(is_best),
            }
        )
        print(
            f"[EP {epoch+1:02d}/{max_epochs:02d}] train_acc={train_m['accuracy']:.4f} val_acc={val_acc:.4f} "
            f"val_mf1={val_m['macro_f1']:.4f} best={best_val_acc:.4f} time={ep_time:.1f}s",
            flush=True,
        )

        if early_stop.step(val_acc):
            print(f"[EARLY STOP] Triggered at epoch {epoch + 1}", flush=True)
            exit_status = "early_stopped"
            break

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_run_start
    stop_ts_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gpu_h = wall_s / 3600.0
    cum_b5 = cumulative_batch5_gpu_hours() + gpu_h
    rem_budget = INITIAL_REMAINING_HOURS - cum_b5

    pd.DataFrame(hist_rows).to_csv(log_dir / "epoch_history.csv", index=False)
    append_gpu_log(
        {
            "experiment_name": exp_name,
            "pid": pid,
            "start_timestamp": start_ts_str,
            "stop_timestamp": stop_ts_str,
            "wall_seconds": round(wall_s, 2),
            "gpu_hours_used": round(gpu_h, 6),
            "cumulative_batch5_hours": round(cum_b5, 6),
            "remaining_total_budget_hours": round(rem_budget, 6),
            "gpu_util_pct": round(float(np.mean(util_samples)), 1) if util_samples else -1.0,
            "gpu_vram_mib": round(float(np.max(vram_samples)), 1) if vram_samples else -1.0,
            "epoch_completed": last_epoch_completed,
            "ckpt_save_status": "OK" if ckpt_saved_ok and best_ckpt_path else "FAILED",
            "exit_status": exit_status,
        }
    )

    summary = {
        "experiment_name": exp_name,
        "seed": seed,
        "epochs_completed": last_epoch_completed,
        "wall_seconds": round(wall_s, 2),
        "gpu_hours_used": round(gpu_h, 6),
        "best_val_acc": best_val_acc,
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path else None,
        "best_checkpoint_sha256": sha256_file(Path(best_ckpt_path)) if best_ckpt_path else None,
        "exit_status": exit_status,
    }
    (log_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def evaluate_kather_patient_level(ckpt_path: Path, cfg_path: Path, exp_name: str, out_json: Path, pred_csv: Path):
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["data"]["augmentation"]["use_foreground_masking"] = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = ImageFolder(str(REPO_ROOT / cfg["data"]["test_dir"]), transform=get_val_transforms(cfg))
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    patch_pids = []
    patch_labels = np.array([lbl for _, lbl in ds.samples], dtype=np.int64)
    for path, _ in ds.samples:
        m = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", path)
        assert m, f"Missing TCGA barcode in {path}"
        patch_pids.append(m.group(1))

    patient_indices = defaultdict(list)
    patient_true = {}
    for i, (pid, lbl) in enumerate(zip(patch_pids, patch_labels)):
        patient_indices[pid].append(i)
        if pid in patient_true:
            assert patient_true[pid] == lbl
        patient_true[pid] = int(lbl)
    pids_sorted = sorted(patient_indices.keys())
    y_pat_true = np.array([patient_true[p] for p in pids_sorted], dtype=np.int64)
    assert len(pids_sorted) == 109 and len(ds) == 78249

    model = build_model(cfg).to(device)
    load_checkpoint(str(ckpt_path), model)
    model.eval()

    start_ts_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.perf_counter()
    probs_all = np.empty((len(ds), 2), dtype=np.float32)
    idx = 0
    with torch.inference_mode():
        for xb, _ in loader:
            bs = xb.size(0)
            xb = xb.to(device, non_blocking=True)
            probs_all[idx : idx + bs] = torch.softmax(model(xb), dim=1).cpu().numpy()
            idx += bs
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    stop_ts_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    u, m_vram = query_nvidia_smi()

    if device.type == "cuda":
        gpu_h = wall_s / 3600.0
        cum_b5 = cumulative_batch5_gpu_hours() + gpu_h
        rem_b = INITIAL_REMAINING_HOURS - cum_b5
        append_gpu_log(
            {
                "experiment_name": f"{exp_name}_eval",
                "pid": os.getpid(),
                "start_timestamp": start_ts_str,
                "stop_timestamp": stop_ts_str,
                "wall_seconds": round(wall_s, 2),
                "gpu_hours_used": round(gpu_h, 6),
                "cumulative_batch5_hours": round(cum_b5, 6),
                "remaining_total_budget_hours": round(rem_b, 6),
                "gpu_util_pct": u,
                "gpu_vram_mib": m_vram,
                "epoch_completed": "eval_109pt",
                "ckpt_save_status": "NA",
                "exit_status": "completed",
            }
        )

    # Patch metrics (strictly FP32 inference_mode)
    y_patch_pred = np.argmax(probs_all, axis=1)
    patch_acc = float(accuracy_score(patch_labels, y_patch_pred))
    patch_mf1 = float(f1_score(patch_labels, y_patch_pred, average="macro"))
    patch_auc = float(roc_auc_score(patch_labels, probs_all[:, 1]))

    # Patient-level metrics: class 0 = MSIMUT (positive minority), class 1 = MSS
    pat_probs = np.zeros((len(pids_sorted), 2), dtype=np.float64)
    pat_n_tiles = []
    for r_i, pid in enumerate(pids_sorted):
        idxs = patient_indices[pid]
        pat_n_tiles.append(len(idxs))
        pat_probs[r_i] = probs_all[idxs].mean(axis=0)
    y_pat_pred = np.argmax(pat_probs, axis=1)
    pat_correct = int(np.sum(y_pat_pred == y_pat_true))
    pat_acc = float(accuracy_score(y_pat_true, y_pat_pred))
    pat_mf1 = float(f1_score(y_pat_true, y_pat_pred, average="macro"))
    ci_low, ci_high = wilson_ci(pat_correct, len(pids_sorted))
    # Confusion matrix with labels=[0 (MSIMUT), 1 (MSS)]
    cm = confusion_matrix(y_pat_true, y_pat_pred, labels=[0, 1])
    tp_msi, fn_msi = int(cm[0, 0]), int(cm[0, 1])
    fp_msi, tn_mss = int(cm[1, 0]), int(cm[1, 1])
    sens_msimut = tp_msi / (tp_msi + fn_msi)
    spec_msimut = tn_mss / (tn_mss + fp_msi)
    # AUROC for binary positive=MSIMUT and positive=MSS (symmetric in binary classification)
    pat_auroc_msimut = float(roc_auc_score(1 - y_pat_true, pat_probs[:, 0]))
    pat_auroc_mss = float(roc_auc_score(y_pat_true, pat_probs[:, 1]))

    # Save per-patient predictions
    rows = []
    for i, pid in enumerate(pids_sorted):
        rows.append(
            {
                "patient_id": pid,
                "true_label_idx": int(y_pat_true[i]),
                "true_class": ds.classes[int(y_pat_true[i])],
                "n_patches": int(pat_n_tiles[i]),
                "prob_MSIMUT": round(float(pat_probs[i, 0]), 6),
                "prob_MSS": round(float(pat_probs[i, 1]), 6),
                "pred_label_idx": int(y_pat_pred[i]),
                "pred_class": ds.classes[int(y_pat_pred[i])],
                "correct": int(y_pat_pred[i] == y_pat_true[i]),
            }
        )
    pd.DataFrame(rows).to_csv(pred_csv, index=False)

    res = {
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "n_patches": int(len(ds)),
        "n_patients": int(len(pids_sorted)),
        "patch_acc_pct": round(patch_acc * 100.0, 2),
        "patch_macro_f1": round(patch_mf1, 4),
        "patch_auroc": round(patch_auc, 4),
        "patient_correct": pat_correct,
        "patient_acc_pct": round(pat_acc * 100.0, 2),
        "patient_wilson_95ci_low": round(ci_low, 2),
        "patient_wilson_95ci_high": round(ci_high, 2),
        "patient_macro_f1": round(pat_mf1, 4),
        "patient_msimut_sensitivity_pct": round(sens_msimut * 100.0, 2),
        "patient_msimut_specificity_pct": round(spec_msimut * 100.0, 2),
        "patient_mss_sensitivity_pct": round(spec_msimut * 100.0, 2),
        "patient_mss_specificity_pct": round(sens_msimut * 100.0, 2),
        "patient_auroc_binary_msimut_pos": round(pat_auroc_msimut, 4),
        "patient_auroc_binary_mss_pos": round(pat_auroc_mss, 4),
        "confusion_matrix_rows_true_0MSIMUT_1MSS": cm.tolist(),
    }
    out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["benchmark1ep", "train15ep", "eval_only"], required=True)
    ap.add_argument("--cfg", default="configs/kather_scratch_15ep_seed42.yaml")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--max_window_hours", type=float, default=3.50)
    args = ap.parse_args()

    cfg_p = REPO_ROOT / args.cfg
    deadline = time.time() + args.max_window_hours * 3600.0

    if args.mode == "benchmark1ep":
        run_training(cfg_p, max_epochs=1, out_subdir="benchmark_1ep_kather", exp_name="Kather_scratch_1ep_benchmark", deadline_ts=deadline)
    elif args.mode == "train15ep":
        s = run_training(cfg_p, max_epochs=15, out_subdir="kather_scratch_15ep_run", exp_name="Kather_scratch_15ep_seed42", deadline_ts=deadline)
        best_p = Path(s["best_checkpoint"])
        evaluate_kather_patient_level(
            best_p,
            cfg_p,
            exp_name="Kather_scratch_15ep_seed42",
            out_json=REPO_ROOT / "results/kather_15ep_patient_metrics_seed42.json",
            pred_csv=REPO_ROOT / "results/kather_15ep_patient_predictions_seed42.csv",
        )
    elif args.mode == "eval_only":
        evaluate_kather_patient_level(
            REPO_ROOT / args.ckpt,
            cfg_p,
            exp_name="Kather_eval_only",
            out_json=REPO_ROOT / "results/kather_15ep_patient_metrics_seed42.json",
            pred_csv=REPO_ROOT / "results/kather_15ep_patient_predictions_seed42.csv",
        )
