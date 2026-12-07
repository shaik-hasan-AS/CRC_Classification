#!/usr/bin/env python3
"""
scripts/run_controlled_kd.py

Controlled sequential runner and evaluator for MedLite-CRC KD ablation runs.
Preserves exact training RNG behavior while capturing:
  1. Best checkpoint (via train.py)
  2. Complete stdout training log + parsed per-epoch history CSV
  3. CRC-VAL-HE-7K unmasked & masked (0.85) accuracy, Macro-F1, Weighted-F1
  4. Per-class precision, recall, F1, and support
  5. 9x9 confusion matrices (JSON + CSV)
  6. Per-image predictions CSV (filename, true_label, pred_label, true_idx, pred_idx, confidence)
  7. Resolved training configuration copy + seed
  8. Exact wall-clock duration and CUDA peak memory (allocated & reserved)
  9. Consolidated multi-seed summary CSV/JSON updated after every run
"""

import argparse
import contextlib
import csv
import glob
import io
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import train as train_mod
from data.dataset import CRC_CLASSES, get_crossval_loader
from models.medlite_crc import build_model, count_parameters
from utils.metrics import load_checkpoint


class _TeeStream(io.TextIOBase):
    """Mirror stdout/stderr to both console and log file line-buffered."""

    def __init__(self, file_obj, mirror=None):
        self.file_obj = file_obj
        self.mirror = mirror

    def write(self, data):
        self.file_obj.write(data)
        self.file_obj.flush()
        if self.mirror is not None:
            self.mirror.write(data)
            self.mirror.flush()
        return len(data)

    def flush(self):
        self.file_obj.flush()
        if self.mirror is not None:
            self.mirror.flush()


def find_best_checkpoint(ckpt_dir: str) -> str:
    pts = glob.glob(os.path.join(ckpt_dir, "ckpt_epoch*_acc*.pt"))
    if not pts:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    def _score(path: str):
        m = re.search(r"epoch(\d+)_acc([0-9.]+)\.pt$", path)
        return (float(m.group(2)), int(m.group(1))) if m else (0.0, 0)

    return max(pts, key=_score)


def parse_epoch_history(log_path: Path, out_csv: Path) -> dict:
    """Parse per-epoch train/val/cross-val lines from train_stdout.log."""
    if not log_path.exists():
        return {}

    text = log_path.read_text(errors="replace")
    rows = []
    cur = None
    best_val_acc = None
    best_ckpt = None
    early_stop_epoch = None

    for line in text.splitlines():
        m_ep = re.match(r"^Epoch \[(\d+)/(\d+)\]\s+lr=([0-9.eE+-]+)", line.strip())
        if m_ep:
            if cur is not None:
                rows.append(cur)
            cur = {
                "epoch_1idx": int(m_ep.group(1)),
                "epoch_0idx": int(m_ep.group(1)) - 1,
                "epochs_cap": int(m_ep.group(2)),
                "lr": float(m_ep.group(3)),
                "train_loss": None,
                "train_acc": None,
                "train_f1": None,
                "val_loss": None,
                "val_acc": None,
                "val_f1": None,
                "epoch_time_s": None,
                "crossval_acc": None,
                "crossval_f1": None,
            }
            continue

        if cur is not None:
            m_tr = re.search(r"\[TRAIN\]\s+loss=([0-9.]+)\s+acc=([0-9.]+)\s+F1=([0-9.]+)", line)
            if m_tr:
                cur["train_loss"] = float(m_tr.group(1))
                cur["train_acc"] = float(m_tr.group(2))
                cur["train_f1"] = float(m_tr.group(3))
            m_va = re.search(r"\[VAL\]\s+loss=([0-9.]+)\s+acc=([0-9.]+)\s+F1=([0-9.]+)\s+time=([0-9.]+)s", line)
            if m_va:
                cur["val_loss"] = float(m_va.group(1))
                cur["val_acc"] = float(m_va.group(2))
                cur["val_f1"] = float(m_va.group(3))
                cur["epoch_time_s"] = float(m_va.group(4))
            m_cv = re.search(r"\[CROSS-VAL\]\s+acc=([0-9.]+)\s+F1=([0-9.]+)", line)
            if m_cv:
                cur["crossval_acc"] = float(m_cv.group(1))
                cur["crossval_f1"] = float(m_cv.group(2))

        m_es = re.search(r"\[EARLY STOP\] Triggered at epoch (\d+)", line)
        if m_es:
            early_stop_epoch = int(m_es.group(1))
        m_done_acc = re.search(r"\[DONE\] Best val accuracy:\s*([0-9.]+)", line)
        if m_done_acc:
            best_val_acc = float(m_done_acc.group(1))
        m_done_ckpt = re.search(r"\[DONE\] Best checkpoint:\s*(.+)$", line)
        if m_done_ckpt:
            best_ckpt = m_done_ckpt.group(1).strip()

    if cur is not None:
        rows.append(cur)

    if rows:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return {
        "epochs_completed": len(rows),
        "early_stop_epoch_1idx": early_stop_epoch,
        "best_val_acc": best_val_acc,
        "best_checkpoint": best_ckpt,
        "sum_epoch_time_s": round(sum(r["epoch_time_s"] for r in rows if r["epoch_time_s"] is not None), 2),
    }


def save_confusion_matrix_csv(cm: np.ndarray, classes: list, out_csv: Path):
    df = pd.DataFrame(cm, index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])
    df.to_csv(out_csv)


@torch.no_grad()
def evaluate_checkpoint(model, cfg_path: str, masked: bool, device: torch.device,
                        pred_csv: Path, cm_csv: Path) -> dict:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["augmentation"]["use_foreground_masking"] = masked
    loader = get_crossval_loader(cfg)
    classes = loader.dataset.classes

    preds, labels, confs = [], [], []
    use_amp = device.type == "cuda"
    model.eval()
    for imgs, yb in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(imgs)
        probs = torch.softmax(logits.float(), dim=1)
        max_conf, pred_idx = probs.max(dim=1)
        preds.extend(pred_idx.cpu().numpy().tolist())
        confs.extend(max_conf.cpu().numpy().tolist())
        labels.extend(yb.numpy().tolist())

    acc = accuracy_score(labels, preds) * 100.0
    mf1 = f1_score(labels, preds, average="macro")
    wf1 = f1_score(labels, preds, average="weighted")
    rep = classification_report(labels, preds, target_names=classes, digits=4, output_dict=True)
    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))

    rows = [
        {
            "filename": os.path.relpath(path, cfg["data"]["nct_crc_val_dir"]),
            "true_idx": int(lbl),
            "true_label": classes[lbl],
            "pred_idx": int(pr),
            "pred_label": classes[pr],
            "confidence": round(float(cf), 6),
        }
        for (path, lbl), pr, cf in zip(loader.dataset.samples, preds, confs)
    ]
    pd.DataFrame(rows).to_csv(pred_csv, index=False)
    save_confusion_matrix_csv(cm, classes, cm_csv)

    return {
        "acc_pct": round(acc, 4),
        "macro_f1": round(mf1, 5),
        "weighted_f1": round(wf1, 5),
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "per_class": rep,
    }


def evaluate_only(cfg_path: str) -> dict:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    log_dir = Path(cfg["outputs"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_path, log_dir / "config_resolved.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = find_best_checkpoint(cfg["outputs"]["checkpoint_dir"])
    model = build_model(cfg).to(device)
    load_checkpoint(ckpt, model)
    pstats = count_parameters(model)

    m = re.search(r"epoch(\d+)_acc([0-9.]+)\.pt$", ckpt)
    sel_epoch = int(m.group(1)) if m else None
    best_val_acc = float(m.group(2)) if m else None

    unmasked = evaluate_checkpoint(
        model, cfg_path, False, device,
        log_dir / f"crc_val_7k_preds_seed{seed}_unmasked.csv",
        log_dir / f"confusion_matrix_seed{seed}_unmasked.csv",
    )
    masked085 = evaluate_checkpoint(
        model, cfg_path, True, device,
        log_dir / f"crc_val_7k_preds_seed{seed}_masked085.csv",
        log_dir / f"confusion_matrix_seed{seed}_masked085.csv",
    )

    summary = {
        "project_name": cfg["project"]["name"],
        "seed": seed,
        "checkpoint": ckpt,
        "selected_epoch_0idx": sel_epoch,
        "selected_epoch_1idx": (sel_epoch + 1) if sel_epoch is not None else None,
        "best_val_acc": best_val_acc,
        "params": pstats,
        "unmasked": unmasked,
        "masked_085": masked085,
    }
    with open(log_dir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    parse_epoch_history(log_dir / "train_stdout.log", log_dir / "epoch_history.csv")

    eval_txt = (
        f"[Seed {seed}] ckpt={ckpt}\n"
        f"  Params    : {pstats['total_params']:,} ({pstats['total_M']}M)\n"
        f"  Unmasked  : Acc={unmasked['acc_pct']:.2f}% | Macro-F1={unmasked['macro_f1']:.4f} | Wtd-F1={unmasked['weighted_f1']:.4f}\n"
        f"  Masked0.85: Acc={masked085['acc_pct']:.2f}% | Macro-F1={masked085['macro_f1']:.4f} | Wtd-F1={masked085['weighted_f1']:.4f}\n"
    )
    (log_dir / "eval_stdout.log").write_text(eval_txt)
    print(eval_txt, end="")
    return summary


def run_single(cfg_path: str, skip_completed: bool = True):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    log_dir = Path(cfg["outputs"]["log_dir"])
    ckpt_dir = Path(cfg["outputs"]["checkpoint_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_json = log_dir / "eval_summary.json"
    meta_json = log_dir / "run_metadata.json"
    err_file = log_dir / "error.txt"

    if skip_completed and eval_json.exists() and meta_json.exists():
        print(f"[SKIP] Completed run already exists: {cfg_path}")
        return

    shutil.copy2(cfg_path, log_dir / "config_resolved.yaml")
    train_log_path = log_dir / "train_stdout.log"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    resume_arg = str(last_ckpt_path) if last_ckpt_path.exists() else None
    log_mode = "a" if (resume_arg and train_log_path.exists()) else "w"

    if err_file.exists():
        err_file.unlink()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    t0 = time.perf_counter()
    try:
        with open(train_log_path, log_mode) as lf:
            if resume_arg:
                lf.write(f"\n[AUTO-RESUME] Resuming from {resume_arg} at ts={t_start:.2f}\n")
                lf.flush()
            tee_out = _TeeStream(lf, sys.__stdout__)
            tee_err = _TeeStream(lf, sys.__stderr__)
            with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
                best_ckpt = train_mod.train(cfg_path, resume=resume_arg)
        duration_s = time.perf_counter() - t0
        t_end = time.time()

        peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if torch.cuda.is_available() else 0.0
        )
        peak_reserved_mb = (
            round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
            if torch.cuda.is_available() else 0.0
        )

        hist_info = parse_epoch_history(train_log_path, log_dir / "epoch_history.csv")
        evaluate_only(cfg_path)

        metadata = {
            "config_path": cfg_path,
            "project_name": cfg["project"]["name"],
            "seed": int(cfg["project"]["seed"]),
            "started_epoch_ts": t_start,
            "finished_epoch_ts": t_end,
            "resumed_from": resume_arg,
            "duration_seconds": round(duration_s, 2),
            "duration_hours": round(duration_s / 3600.0, 4),
            "peak_gpu_allocated_mib": peak_alloc_mb,
            "peak_gpu_reserved_mib": peak_reserved_mb,
            "best_checkpoint": best_ckpt,
            "history_summary": hist_info,
            "model_cfg": cfg["model"],
            "training_cfg": cfg["training"],
            "status": "completed",
        }
        with open(meta_json, "w") as f:
            json.dump(metadata, f, indent=2)
    except Exception as exc:
        duration_s = time.perf_counter() - t0
        tb = traceback.format_exc()
        err_file.write_text(f"FAILED: {exc}\n\n{tb}")
        metadata = {
            "config_path": cfg_path,
            "project_name": cfg["project"]["name"],
            "seed": int(cfg["project"]["seed"]),
            "started_epoch_ts": t_start,
            "finished_epoch_ts": time.time(),
            "duration_seconds": round(duration_s, 2),
            "duration_hours": round(duration_s / 3600.0, 4),
            "status": "failed",
            "error": str(exc),
        }
        with open(meta_json, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"[ERROR] Run failed for {cfg_path}: {exc}. Continuing queue...")


def _slug(family: str, seed: int) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", family.lower()).strip("_")
    return f"{s}_s{seed}"


def consolidate_summary():
    """Write consolidated multi-seed runs, mean±SD summary, per-class table, and paired predictions."""
    specs = [
        ("MedLite-CRC + KD", 42, "configs/kd_mobilenet_teacher.yaml", "outputs/logs_kd_mobilenet", "outputs/checkpoints_kd_mobilenet", 96.27, 0.9494, 0.9629),
        ("MedLite-CRC + KD", 43, None, "outputs/logs_kd_mobilenet_seed43", "outputs/checkpoints_kd_mobilenet_seed43", 96.44, 0.9537, None),
        ("MedLite-CRC + KD", 44, None, "outputs/logs_kd_mobilenet_seed44", "outputs/checkpoints_kd_mobilenet_seed44", 96.70, 0.9579, None),
        ("Baseline CNN + KD", 42, "configs/kd_baseline_seed42.yaml", "outputs/logs_kd_baseline_seed42", "outputs/checkpoints_kd_baseline_seed42", None, None, None),
        ("Baseline CNN + KD", 43, "configs/kd_baseline_seed43.yaml", "outputs/logs_kd_baseline_seed43", "outputs/checkpoints_kd_baseline_seed43", None, None, None),
        ("Baseline CNN + KD", 44, "configs/kd_baseline_seed44.yaml", "outputs/logs_kd_baseline_seed44", "outputs/checkpoints_kd_baseline_seed44", None, None, None),
        ("SEBlock + KD", 42, "configs/kd_seblock_seed42.yaml", "outputs/logs_kd_seblock_seed42", "outputs/checkpoints_kd_seblock_seed42", None, None, None),
        ("SEBlock + KD", 43, "configs/kd_seblock_seed43.yaml", "outputs/logs_kd_seblock_seed43", "outputs/checkpoints_kd_seblock_seed43", None, None, None),
        ("SEBlock + KD", 44, "configs/kd_seblock_seed44.yaml", "outputs/logs_kd_seblock_seed44", "outputs/checkpoints_kd_seblock_seed44", None, None, None),
        ("Coordinate Attention + KD", 42, "configs/kd_coord_seed42.yaml", "outputs/logs_kd_coord_seed42", "outputs/checkpoints_kd_coord_seed42", None, None, None),
        ("Coordinate Attention + KD", 43, "configs/kd_coord_seed43.yaml", "outputs/logs_kd_coord_seed43", "outputs/checkpoints_kd_coord_seed43", None, None, None),
        ("Coordinate Attention + KD", 44, "configs/kd_coord_seed44.yaml", "outputs/logs_kd_coord_seed44", "outputs/checkpoints_kd_coord_seed44", None, None, None),
        ("Width-Only CNN + KD", 42, "configs/kd_width_only_seed42.yaml", "outputs/logs_kd_width_only_seed42", "outputs/checkpoints_kd_width_only_seed42", None, None, None),
        ("Width-Only CNN + KD", 43, "configs/kd_width_only_seed43.yaml", "outputs/logs_kd_width_only_seed43", "outputs/checkpoints_kd_width_only_seed43", None, None, None),
        ("Width-Only CNN + KD", 44, "configs/kd_width_only_seed44.yaml", "outputs/logs_kd_width_only_seed44", "outputs/checkpoints_kd_width_only_seed44", None, None, None),
    ]

    per_run_rows = []
    per_class_rows = []
    paired_unmasked = None
    paired_masked = None

    for family, seed, cfg_p, log_d, ckpt_d, fb_acc, fb_mf1, fb_wf1 in specs:
        log_path = Path(log_d)
        eval_p = log_path / "eval_summary.json"
        meta_p = log_path / "run_metadata.json"
        err_p = log_path / "error.txt"
        hist_p = log_path / "train_stdout.log"

        row = {
            "model_family": family,
            "seed": seed,
            "config_path": cfg_p or "",
            "checkpoint": "",
            "best_val_acc": None,
            "selected_epoch_0idx": None,
            "crc_val_acc_pct": fb_acc,
            "crc_val_macro_f1": fb_mf1,
            "crc_val_weighted_f1": fb_wf1,
            "masked085_acc_pct": None,
            "masked085_macro_f1": None,
            "masked085_weighted_f1": None,
            "duration_hours": None,
            "peak_gpu_allocated_mib": None,
            "status": "pending",
        }

        if err_p.exists():
            row["status"] = "failed"

        if eval_p.exists():
            ev = json.loads(eval_p.read_text())
            row["checkpoint"] = ev.get("checkpoint", "")
            row["best_val_acc"] = ev.get("best_val_acc")
            row["selected_epoch_0idx"] = ev.get("selected_epoch_0idx")
            u = ev.get("unmasked", {})
            mk = ev.get("masked_085", {})
            row["crc_val_acc_pct"] = u.get("acc_pct")
            row["crc_val_macro_f1"] = u.get("macro_f1")
            row["crc_val_weighted_f1"] = u.get("weighted_f1")
            row["masked085_acc_pct"] = mk.get("acc_pct")
            row["masked085_macro_f1"] = mk.get("macro_f1")
            row["masked085_weighted_f1"] = mk.get("weighted_f1")
            row["status"] = "completed"

            pc = u.get("per_class", {})
            for cls in CRC_CLASSES:
                if cls in pc:
                    per_class_rows.append({
                        "model_family": family,
                        "seed": seed,
                        "class": cls,
                        "precision": round(float(pc[cls]["precision"]), 5),
                        "recall": round(float(pc[cls]["recall"]), 5),
                        "f1": round(float(pc[cls]["f1-score"]), 5),
                        "support": int(pc[cls]["support"]),
                    })

        elif fb_acc is not None:
            row["status"] = "existing_summary"

        if meta_p.exists():
            mt = json.loads(meta_p.read_text())
            if mt.get("status") == "failed":
                row["status"] = "failed"
            row["duration_hours"] = mt.get("duration_hours")
            row["peak_gpu_allocated_mib"] = mt.get("peak_gpu_allocated_mib")
        elif hist_p.exists() and row["status"] == "completed":
            parsed = parse_epoch_history(hist_p, log_path / "epoch_history.csv")
            if parsed.get("sum_epoch_time_s"):
                row["duration_hours"] = round(parsed["sum_epoch_time_s"] / 3600.0, 4)

        col_name = _slug(family, seed)
        pred_u = log_path / f"crc_val_7k_preds_seed{seed}_unmasked.csv"
        if pred_u.exists():
            df_u = pd.read_csv(pred_u)
            if paired_unmasked is None:
                paired_unmasked = df_u[["filename", "true_label"]].copy()
            paired_unmasked[col_name] = df_u["pred_label"].values

        pred_m = log_path / f"crc_val_7k_preds_seed{seed}_masked085.csv"
        if pred_m.exists():
            df_m = pd.read_csv(pred_m)
            if paired_masked is None:
                paired_masked = df_m[["filename", "true_label"]].copy()
            paired_masked[col_name] = df_m["pred_label"].values

        per_run_rows.append(row)

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_run_rows).to_csv(out_dir / "ablation_complete_runs.csv", index=False)

    if per_class_rows:
        pd.DataFrame(per_class_rows).to_csv(out_dir / "ablation_per_class_comparison.csv", index=False)
    if paired_unmasked is not None:
        paired_unmasked.to_csv(out_dir / "ablation_paired_predictions_unmasked.csv", index=False)
    if paired_masked is not None:
        paired_masked.to_csv(out_dir / "ablation_paired_predictions_masked085.csv", index=False)

    agg_rows = []
    for family in ["MedLite-CRC + KD", "Baseline CNN + KD", "SEBlock + KD", "Coordinate Attention + KD", "Width-Only CNN + KD"]:
        sub = [r for r in per_run_rows if r["model_family"] == family]
        by_s = {r["seed"]: r for r in sub}
        accs = [by_s[s]["crc_val_acc_pct"] for s in (42, 43, 44) if by_s[s]["crc_val_acc_pct"] is not None]
        mf1s = [by_s[s]["crc_val_macro_f1"] for s in (42, 43, 44) if by_s[s]["crc_val_macro_f1"] is not None]
        wf1s = [by_s[s]["crc_val_weighted_f1"] for s in (42, 43, 44) if by_s[s]["crc_val_weighted_f1"] is not None]
        agg_rows.append({
            "model_family": family,
            "seed_42_acc": by_s[42]["crc_val_acc_pct"],
            "seed_43_acc": by_s[43]["crc_val_acc_pct"],
            "seed_44_acc": by_s[44]["crc_val_acc_pct"],
            "mean_acc_pct": round(float(np.mean(accs)), 4) if accs else None,
            "sd_acc_pct": round(float(np.std(accs, ddof=1)), 4) if len(accs) > 1 else None,
            "mean_macro_f1": round(float(np.mean(mf1s)), 4) if mf1s else None,
            "sd_macro_f1": round(float(np.std(mf1s, ddof=1)), 4) if len(mf1s) > 1 else None,
            "mean_weighted_f1": round(float(np.mean(wf1s)), 4) if wf1s else None,
            "sd_weighted_f1": round(float(np.std(wf1s, ddof=1)), 4) if len(wf1s) > 1 else None,
            "n_seeds_done": len(accs),
        })

    pd.DataFrame(agg_rows).to_csv(out_dir / "ablation_complete_summary.csv", index=False)
    with open(out_dir / "ablation_complete_summary.json", "w") as f:
        json.dump({"per_run": per_run_rows, "summary": agg_rows}, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", default=[])
    p.add_argument("--eval-only", nargs="+", default=[])
    p.add_argument("--skip-completed", action="store_true", default=True)
    p.add_argument("--consolidate-only", action="store_true")
    args = p.parse_args()

    for cfg_p in args.eval_only:
        evaluate_only(cfg_p)
        consolidate_summary()

    for cfg_p in args.configs:
        run_single(cfg_p, skip_completed=args.skip_completed)
        consolidate_summary()

    if args.consolidate_only:
        consolidate_summary()


if __name__ == "__main__":
    main()
