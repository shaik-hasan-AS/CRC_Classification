#!/usr/bin/env python3
"""
scripts/run_kather_multiseed.py

Runs independent 15-epoch Kather MSI/MSS scratch training & 109-patient evaluation
for seeds 43 and 44 while locking the internal 80/20 train/val partition strictly to
split_seed=42 (sha256: b5774f2b130720c2eeb0ac903f1175dbfb12a804ea96feabf5cadb783809b907).
Enforces Batch 6 hard GPU budget limits (<= 1.75 h Batch 6 cap, >= 2.30 h remaining).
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset, random_split
from torchvision.datasets import ImageFolder

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.transforms import get_train_transforms, get_val_transforms  # noqa: E402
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

EXPECTED_SPLIT_SHA256 = "b5774f2b130720c2eeb0ac903f1175dbfb12a804ea96feabf5cadb783809b907"
STARTING_REMAINING_HOURS = 5.304227  # Verified from BATCH5_GPU_USAGE_LOG.csv
BATCH6_MAX_GPU_HOURS = 1.75
HARD_MIN_REMAINING_HOURS = 2.30
GPU_LOG_CSV = REPO_ROOT / "outputs/logs_kather_15ep_multiseed_gpu.csv"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def query_nvidia_smi():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        util, mem = [x.strip() for x in out.splitlines()[0].split(",")]
        return float(util), float(mem)
    except Exception:
        return -1.0, -1.0


def cumulative_batch6_gpu_hours() -> float:
    if not GPU_LOG_CSV.exists():
        return 0.0
    tot = 0.0
    with open(GPU_LOG_CSV, "r", newline="") as f:
        for r in csv.DictReader(f):
            tot += float(r["gpu_hours_used"])
    return tot


def append_gpu_log(row_dict: dict):
    fieldnames = [
        "experiment_name",
        "seed",
        "pid",
        "start_timestamp",
        "stop_timestamp",
        "wall_seconds",
        "gpu_hours_used",
        "cumulative_batch6_hours",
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
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / d
    return (c - h) * 100.0, (c + h) * 100.0


def build_locked_loaders(cfg: dict):
    split_seed = int(cfg["data"].get("split_seed", 42))
    train_seed = int(cfg["project"]["seed"])
    train_dir = str(REPO_ROOT / cfg["data"]["train_dir"])
    bs = cfg["training"]["batch_size"]
    val_bs = cfg["training"]["val_batch_size"]
    nw = cfg["data"]["num_workers"]
    pin = cfg["data"]["pin_memory"]

    train_dataset = ImageFolder(train_dir, transform=get_train_transforms(cfg))
    val_dataset = ImageFolder(train_dir, transform=get_val_transforms(cfg))

    total = len(train_dataset)
    val_size = int(0.2 * total)
    train_size = total - val_size
    gen_split = torch.Generator().manual_seed(split_seed)
    tr_idx, va_idx = random_split(range(total), [train_size, val_size], generator=gen_split)
    split_hash = hashlib.sha256(
        json.dumps({"train": list(tr_idx.indices), "val": list(va_idx.indices)}).encode()
    ).hexdigest()
    assert split_hash == EXPECTED_SPLIT_SHA256, f"Split mismatch! {split_hash} != {EXPECTED_SPLIT_SHA256}"
    print(f"[SPLIT LOCKED] split_seed={split_seed} | Train={len(tr_idx)} | Val={len(va_idx)} | sha256={split_hash}", flush=True)

    train_subset = Subset(train_dataset, tr_idx.indices)
    val_subset = Subset(val_dataset, va_idx.indices)

    # Now set randomness seed purely for DataLoader shuffle, augmentation, and model init
    set_seed(train_seed)
    gen_loader = torch.Generator().manual_seed(train_seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=bs,
        shuffle=True,
        generator=gen_loader,
        num_workers=nw,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=val_bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=(nw > 0),
    )
    return train_loader, val_loader, split_hash


def run_seed(cfg_path: Path):
    cfg = yaml.safe_load(cfg_path.read_text())
    seed = int(cfg["project"]["seed"])
    max_epochs = int(cfg["training"]["epochs"])
    exp_name = f"Kather_scratch_15ep_seed{seed}"

    cum_before = cumulative_batch6_gpu_hours()
    rem_before = STARTING_REMAINING_HOURS - cum_before
    assert cum_before < BATCH6_MAX_GPU_HOURS - 0.55, f"Insufficient Batch 6 cap remaining: {BATCH6_MAX_GPU_HOURS - cum_before:.3f}h"
    assert rem_before >= HARD_MIN_REMAINING_HOURS + 0.70, f"Insufficient total reserve remaining: {rem_before:.3f}h"

    out_root = REPO_ROOT / "outputs/kather_15ep_multiseed" / "runs" / f"seed{seed}"
    ckpt_dir = out_root / "checkpoints"
    log_dir = out_root / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required"

    stop_flag = {"triggered": False}
    def handle_sig(signum, _frame):
        stop_flag["triggered"] = True
        print(f"\n[WATCHDOG] Signal {signum} caught — halting cleanly after current step.", flush=True)
    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    b6_budget_left_s = (BATCH6_MAX_GPU_HOURS - cum_before) * 3600.0 - 120.0  # preserve 2m buffer before 1.75h
    deadline_ts = time.time() + b6_budget_left_s

    start_ts_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t_run_start = time.perf_counter()

    train_loader, val_loader, split_hash = build_locked_loaders(cfg)
    model = build_model(cfg).to(device)
    pstats = count_parameters(model)
    print(f"[MODEL] {exp_name} | train_seed={seed} | params={pstats['total_params']:,} | epochs={max_epochs}", flush=True)

    criterion = build_criterion(cfg, train_loader.dataset).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = GradScaler(enabled=cfg["training"].get("mixed_precision", True))
    ckpt_mgr = CheckpointManager(str(ckpt_dir), top_k=cfg["outputs"].get("save_top_k", 3))
    early_stop = EarlyStopping(patience=cfg["training"].get("early_stopping_patience", 10), min_delta=1e-4)

    hist_rows = []
    best_val_acc = 0.0
    best_val_epoch_1idx = 0
    best_ckpt_path = None
    last_epoch_completed = 0
    exit_status = "completed"
    util_samples, vram_samples = [], []

    for epoch in range(max_epochs):
        if time.time() >= deadline_ts or stop_flag["triggered"]:
            exit_status = "deadline_stopped"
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
            best_val_epoch_1idx = epoch + 1
            best_ckpt_path = ckpt_mgr.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "seed": seed,
                    "split_seed": 42,
                    "split_sha256": split_hash,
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
                "seed": seed,
                "split_seed": 42,
                "split_sha256": split_hash,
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
            f"[SEED {seed} EP {epoch+1:02d}/{max_epochs:02d}] train_acc={train_m['accuracy']:.4f} "
            f"val_acc={val_acc:.4f} val_mf1={val_m['macro_f1']:.4f} best={best_val_acc:.4f} time={ep_time:.1f}s",
            flush=True,
        )

        if early_stop.step(val_acc):
            exit_status = "early_stopped"
            break

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_run_start
    stop_ts_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gpu_h = wall_s / 3600.0
    cum_b6 = cumulative_batch6_gpu_hours() + gpu_h
    rem_budget = STARTING_REMAINING_HOURS - cum_b6

    pd.DataFrame(hist_rows).to_csv(log_dir / "epoch_history.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(REPO_ROOT / f"outputs/kather_15ep_multiseed/epoch_history_seed{seed}.csv", index=False)
    append_gpu_log(
        {
            "experiment_name": exp_name,
            "seed": seed,
            "pid": os.getpid(),
            "start_timestamp": start_ts_str,
            "stop_timestamp": stop_ts_str,
            "wall_seconds": round(wall_s, 2),
            "gpu_hours_used": round(gpu_h, 6),
            "cumulative_batch6_hours": round(cum_b6, 6),
            "remaining_total_budget_hours": round(rem_budget, 6),
            "gpu_util_pct": round(float(np.mean(util_samples)), 1) if util_samples else -1.0,
            "gpu_vram_mib": round(float(np.max(vram_samples)), 1) if vram_samples else -1.0,
            "epoch_completed": last_epoch_completed,
            "ckpt_save_status": "OK" if best_ckpt_path else "FAILED",
            "exit_status": exit_status,
        }
    )

    # Evaluate selected checkpoint strictly after training
    best_p = Path(best_ckpt_path)
    ds = ImageFolder(str(REPO_ROOT / cfg["data"]["test_dir"]), transform=get_val_transforms(cfg))
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    patch_pids = []
    patch_labels = np.array([lbl for _, lbl in ds.samples], dtype=np.int64)
    for path, _ in ds.samples:
        m = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", path)
        assert m, path
        patch_pids.append(m.group(1))
    patient_indices = defaultdict(list)
    patient_true = {}
    for i, (pid, lbl) in enumerate(zip(patch_pids, patch_labels)):
        patient_indices[pid].append(i)
        patient_true[pid] = int(lbl)
    pids_sorted = sorted(patient_indices.keys())
    y_pat_true = np.array([patient_true[p] for p in pids_sorted], dtype=np.int64)
    assert len(pids_sorted) == 109 and len(ds) == 78249

    eval_model = build_model(cfg).to(device)
    load_checkpoint(str(best_p), eval_model)
    eval_model.eval()

    ev_start_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t_ev0 = time.perf_counter()
    probs_all = np.empty((len(ds), 2), dtype=np.float32)
    idx = 0
    with torch.inference_mode():
        for xb, _ in loader:
            bs = xb.size(0)
            xb = xb.to(device, non_blocking=True)
            probs_all[idx : idx + bs] = torch.softmax(eval_model(xb), dim=1).cpu().numpy()
            idx += bs
    torch.cuda.synchronize()
    ev_wall_s = time.perf_counter() - t_ev0
    ev_stop_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    u_ev, m_ev = query_nvidia_smi()
    ev_gpu_h = ev_wall_s / 3600.0
    cum_b6_ev = cumulative_batch6_gpu_hours() + ev_gpu_h
    rem_budget_ev = STARTING_REMAINING_HOURS - cum_b6_ev

    append_gpu_log(
        {
            "experiment_name": f"{exp_name}_eval",
            "seed": seed,
            "pid": os.getpid(),
            "start_timestamp": ev_start_str,
            "stop_timestamp": ev_stop_str,
            "wall_seconds": round(ev_wall_s, 2),
            "gpu_hours_used": round(ev_gpu_h, 6),
            "cumulative_batch6_hours": round(cum_b6_ev, 6),
            "remaining_total_budget_hours": round(rem_budget_ev, 6),
            "gpu_util_pct": u_ev,
            "gpu_vram_mib": m_ev,
            "epoch_completed": "eval_109pt",
            "ckpt_save_status": "NA",
            "exit_status": "completed",
        }
    )

    y_patch_pred = np.argmax(probs_all, axis=1)
    patch_acc = float(accuracy_score(patch_labels, y_patch_pred))
    patch_mf1 = float(f1_score(patch_labels, y_patch_pred, average="macro"))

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
    ci_lo, ci_hi = wilson_ci(pat_correct, 109)
    cm = confusion_matrix(y_pat_true, y_pat_pred, labels=[0, 1])
    tp_m, fn_m = int(cm[0, 0]), int(cm[0, 1])
    fp_m, tn_s = int(cm[1, 0]), int(cm[1, 1])
    sens = tp_m / (tp_m + fn_m) * 100.0
    spec = tn_s / (tn_s + fp_m) * 100.0
    pat_auroc = float(roc_auc_score(1 - y_pat_true, pat_probs[:, 0]))

    pred_rows = []
    for i, pid in enumerate(pids_sorted):
        pred_rows.append(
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
    pred_csv = REPO_ROOT / f"results/kather_15ep_patient_predictions_seed{seed}.csv"
    pd.DataFrame(pred_rows).to_csv(pred_csv, index=False)

    summary = {
        "seed": seed,
        "split_seed": 42,
        "split_sha256": split_hash,
        "epochs_completed": last_epoch_completed,
        "best_val_epoch_1idx": best_val_epoch_1idx,
        "best_val_acc": round(best_val_acc, 5),
        "best_checkpoint": str(best_p.relative_to(REPO_ROOT)),
        "best_checkpoint_sha256": sha256_file(best_p),
        "patient_correct": pat_correct,
        "patient_n": 109,
        "patient_acc_pct": round(pat_acc * 100.0, 2),
        "wilson_95ci_low": round(ci_lo, 2),
        "wilson_95ci_high": round(ci_hi, 2),
        "patient_macro_f1": round(pat_mf1, 4),
        "msimut_sensitivity_pct": round(sens, 2),
        "msimut_specificity_pct": round(spec, 2),
        "binary_patient_auroc": round(pat_auroc, 4),
        "confusion_matrix_rows_true_0MSIMUT_1MSS": cm.tolist(),
        "patch_acc_pct": round(patch_acc * 100.0, 2),
        "patch_macro_f1": round(patch_mf1, 4),
        "train_gpu_hours": round(gpu_h, 6),
        "eval_gpu_hours": round(ev_gpu_h, 6),
        "exit_status": exit_status,
    }
    (log_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()
    run_seed(REPO_ROOT / args.cfg)
