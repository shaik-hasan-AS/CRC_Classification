#!/usr/bin/env python3
"""
scripts/run_medlite_final60.py

Final 60-epoch MedLite-CRC + MobileNetV2 KD runner & verifier for Seeds 43 and 44.
Strictly starts each run from scratch (resume=None) into fresh output directories.
"""

import argparse
import contextlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import train as train_mod
from data.dataset import CRC_CLASSES
from models.medlite_crc import build_model, count_parameters
from scripts.run_controlled_kd import (
    _TeeStream,
    evaluate_checkpoint,
    find_best_checkpoint,
    parse_epoch_history,
)
from utils.metrics import load_checkpoint

EXPECTED_CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def preflight_verify(cfg_path: str, expected_seed: int):
    cfg = yaml.safe_load(open(cfg_path))
    assert int(cfg["project"]["seed"]) == expected_seed, f"Seed mismatch in {cfg_path}"
    assert int(cfg["training"]["epochs"]) == 60, f"Epochs must be 60 in {cfg_path}"
    assert cfg["data"]["classes"] == EXPECTED_CLASSES, "Class order mismatch"

    for key in ("nct_crc_train_dir", "nct_crc_val_dir"):
        p = Path(cfg["data"][key])
        assert p.exists(), f"Missing dataset dir: {p}"

    tckpt = Path(cfg["training"]["teacher_checkpoint"])
    assert tckpt.exists(), f"Missing teacher checkpoint: {tckpt}"

    ckpt_dir = Path(cfg["outputs"]["checkpoint_dir"])
    log_dir = Path(cfg["outputs"]["log_dir"])
    if ckpt_dir.exists() and list(ckpt_dir.glob("*.pt")):
        raise RuntimeError(f"Refusing to run into non-empty checkpoint dir: {ckpt_dir}")
    if (log_dir / "eval_summary.json").exists():
        raise RuntimeError(f"Refusing to overwrite existing eval_summary.json in {log_dir}")

    m = build_model(cfg)
    pstats = count_parameters(m)
    assert pstats["total_params"] == 482095, f"Unexpected param count: {pstats}"
    print(
        f"[PREFLIGHT OK] {cfg_path} | seed={expected_seed} | epochs=60 | "
        f"params={pstats['total_params']:,} | ckpt_dir={ckpt_dir}"
    )


def run_seed_from_scratch(cfg_path: str, expected_seed: int) -> dict:
    preflight_verify(cfg_path, expected_seed)
    cfg = yaml.safe_load(open(cfg_path))

    ckpt_dir = Path(cfg["outputs"]["checkpoint_dir"])
    log_dir = Path(cfg["outputs"]["log_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(cfg_path, log_dir / "config_resolved.yaml")
    train_log = log_dir / "train_stdout.log"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    t0 = time.perf_counter()
    with open(train_log, "w") as lf:
        tee_out = _TeeStream(lf, sys.__stdout__)
        tee_err = _TeeStream(lf, sys.__stderr__)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            best_ckpt = train_mod.train(cfg_path, resume=None, finetune=None)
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

    hist_info = parse_epoch_history(train_log, log_dir / "epoch_history.csv")

    # Select best checkpoint strictly from this run's checkpoint directory
    resolved_best = find_best_checkpoint(str(ckpt_dir))
    assert Path(resolved_best).resolve().parent == ckpt_dir.resolve(), "Checkpoint outside run dir!"
    m = re.search(r"epoch(\d+)_acc([0-9.]+)\.pt$", resolved_best)
    sel_ep0 = int(m.group(1))
    best_val_acc = float(m.group(2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    load_checkpoint(resolved_best, model)
    pstats = count_parameters(model)

    pred_u = log_dir / f"crc_val_7k_preds_seed{expected_seed}_unmasked.csv"
    cm_u = log_dir / f"confusion_matrix_seed{expected_seed}_unmasked.csv"
    pred_m = log_dir / f"crc_val_7k_preds_seed{expected_seed}_masked085.csv"
    cm_m = log_dir / f"confusion_matrix_seed{expected_seed}_masked085.csv"

    unmasked = evaluate_checkpoint(model, cfg_path, False, device, pred_u, cm_u)
    masked085 = evaluate_checkpoint(model, cfg_path, True, device, pred_m, cm_m)

    unmasked_payload = {
        "seed": expected_seed,
        "condition": "unmasked",
        "foreground_masking": False,
        "num_images": int(sum(sum(r) for r in unmasked["confusion_matrix"])),
        "checkpoint": resolved_best,
        "selected_epoch_0idx": sel_ep0,
        "selected_epoch_1idx": sel_ep0 + 1,
        "best_val_acc": best_val_acc,
        **unmasked,
    }
    masked_payload = {
        "seed": expected_seed,
        "condition": "masked_0.85",
        "foreground_masking": True,
        "mask_threshold": 0.85,
        "num_images": int(sum(sum(r) for r in masked085["confusion_matrix"])),
        "checkpoint": resolved_best,
        "selected_epoch_0idx": sel_ep0,
        "selected_epoch_1idx": sel_ep0 + 1,
        "best_val_acc": best_val_acc,
        **masked085,
    }
    (log_dir / "eval_unmasked_summary.json").write_text(json.dumps(unmasked_payload, indent=2))
    (log_dir / "eval_masked085_summary.json").write_text(json.dumps(masked_payload, indent=2))

    ckpt_meta = {
        "seed": expected_seed,
        "resumed_from_old_checkpoint": False,
        "best_checkpoint": resolved_best,
        "returned_best_checkpoint": best_ckpt,
        "selected_epoch_0idx": sel_ep0,
        "selected_epoch_1idx": sel_ep0 + 1,
        "best_val_acc": best_val_acc,
        "epochs_completed": hist_info.get("epochs_completed"),
        "early_stop_epoch_1idx": hist_info.get("early_stop_epoch_1idx"),
        "duration_seconds": round(duration_s, 2),
        "duration_hours": round(duration_s / 3600.0, 4),
        "peak_gpu_allocated_mib": peak_alloc_mb,
        "peak_gpu_reserved_mib": peak_reserved_mb,
        "started_epoch_ts": t_start,
        "finished_epoch_ts": t_end,
        "params": pstats,
    }
    (log_dir / "checkpoint_metadata.json").write_text(json.dumps(ckpt_meta, indent=2))
    (log_dir / "run_metadata.json").write_text(json.dumps({
        "config_path": cfg_path,
        "project_name": cfg["project"]["name"],
        **ckpt_meta,
        "model_cfg": cfg["model"],
        "training_cfg": cfg["training"],
    }, indent=2))

    combined_eval = {
        "project_name": cfg["project"]["name"],
        "seed": expected_seed,
        "checkpoint": resolved_best,
        "selected_epoch_0idx": sel_ep0,
        "selected_epoch_1idx": sel_ep0 + 1,
        "best_val_acc": best_val_acc,
        "params": pstats,
        "unmasked": unmasked,
        "masked_085": masked085,
    }
    (log_dir / "eval_summary.json").write_text(json.dumps(combined_eval, indent=2))

    # Section 7 verification checks
    df_u = pd.read_csv(pred_u)
    df_m = pd.read_csv(pred_m)
    assert len(df_u) == 7180 and len(df_m) == 7180, "Expected 7,180 rows"
    assert (df_u["filename"] == df_m["filename"]).all(), "Image ordering mismatch"
    assert (df_u["true_label"] == df_m["true_label"]).all(), "Ground truth mismatch"
    assert (df_u["true_idx"] == df_m["true_idx"]).all(), "Ground truth idx mismatch"
    recalc_u = round(accuracy_score(df_u["true_idx"], df_u["pred_idx"]) * 100.0, 4)
    recalc_m = round(accuracy_score(df_m["true_idx"], df_m["pred_idx"]) * 100.0, 4)
    assert recalc_u == unmasked["acc_pct"], f"Recalc mismatch unmasked: {recalc_u} vs {unmasked['acc_pct']}"
    assert recalc_m == masked085["acc_pct"], f"Recalc mismatch masked: {recalc_m} vs {masked085['acc_pct']}"
    assert sum(sum(r) for r in unmasked["confusion_matrix"]) == 7180
    assert sum(sum(r) for r in masked085["confusion_matrix"]) == 7180
    assert hist_info.get("epochs_completed", 999) <= 60

    return {
        "seed": expected_seed,
        "config_path": cfg_path,
        "checkpoint": resolved_best,
        "selected_epoch_0idx": sel_ep0,
        "selected_epoch_1idx": sel_ep0 + 1,
        "best_val_acc": best_val_acc,
        "epochs_completed": hist_info.get("epochs_completed"),
        "early_stop_epoch_1idx": hist_info.get("early_stop_epoch_1idx"),
        "unmasked_acc_pct": unmasked["acc_pct"],
        "unmasked_macro_f1": unmasked["macro_f1"],
        "unmasked_weighted_f1": unmasked["weighted_f1"],
        "masked_acc_pct": masked085["acc_pct"],
        "masked_macro_f1": masked085["macro_f1"],
        "masked_weighted_f1": masked085["weighted_f1"],
        "duration_seconds": round(duration_s, 2),
        "duration_hours": round(duration_s / 3600.0, 4),
        "peak_gpu_allocated_mib": peak_alloc_mb,
        "verified": True,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()

    runs = [
        ("configs/kd_mobilenet_seed43_final60.yaml", 43),
        ("configs/kd_mobilenet_seed44_final60.yaml", 44),
    ]
    for cfg_p, seed in runs:
        preflight_verify(cfg_p, seed)
    if args.preflight_only:
        return

    results = []
    for cfg_p, seed in runs:
        res = run_seed_from_scratch(cfg_p, seed)
        results.append(res)
        pd.DataFrame(results).to_csv("results/medlite_final60_seed43_44_summary.csv", index=False)
        Path("results/medlite_final60_seed43_44_summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
