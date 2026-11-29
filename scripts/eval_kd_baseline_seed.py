import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.insert(0, os.getcwd())
from data.dataset import CRCDataset, get_crossval_loader
from models.medlite_crc import build_model
from utils.metrics import load_checkpoint


def best_ckpt(ckpt_dir: str) -> str:
    pts = glob.glob(os.path.join(ckpt_dir, "ckpt_epoch*_acc*.pt"))
    if not pts:
        raise FileNotFoundError(f"No checkpoints in {ckpt_dir}")
    def score(p):
        m = re.search(r"epoch(\d+)_acc([0-9.]+)\.pt$", p)
        return (float(m.group(2)), int(m.group(1))) if m else (0.0, 0)
    return max(pts, key=score)


@torch.no_grad()
def eval_split(model, cfg_path: str, ckpt_path: str, masked: bool, device: torch.device, save_csv: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["augmentation"]["use_foreground_masking"] = masked
    loader = get_crossval_loader(cfg)
    classes = loader.dataset.classes

    preds, labels = [], []
    use_amp = device.type == "cuda"
    model.eval()
    for imgs, yb in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(imgs)
        preds.extend(out.argmax(dim=1).cpu().numpy().tolist())
        labels.extend(yb.numpy().tolist())

    acc = accuracy_score(labels, preds) * 100.0
    mf1 = f1_score(labels, preds, average="macro")
    wf1 = f1_score(labels, preds, average="weighted")
    rep = classification_report(labels, preds, target_names=classes, digits=4, output_dict=True)
    if save_csv:
        rows = [
            {
                "filename": os.path.relpath(p, cfg["data"]["nct_crc_val_dir"]),
                "true_label": classes[lbl],
                "pred_label": classes[pr],
            }
            for (p, lbl), pr in zip(loader.dataset.samples, preds)
        ]
        pd.DataFrame(rows).to_csv(save_csv, index=False)
    return {"acc_pct": round(acc, 4), "macro_f1": round(mf1, 5), "weighted_f1": round(wf1, 5), "per_class": rep}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = best_ckpt(cfg["outputs"]["checkpoint_dir"])
    model = build_model(cfg).to(device)
    load_checkpoint(ckpt, model)

    log_dir = Path(cfg["outputs"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg["project"]["seed"]

    res_unmasked = eval_split(model, args.config, ckpt, False, device, str(log_dir / f"crc_val_7k_preds_seed{seed}_unmasked.csv"))
    res_masked = eval_split(model, args.config, ckpt, True, device, str(log_dir / f"crc_val_7k_preds_seed{seed}_masked085.csv"))
    summary = {
        "seed": seed,
        "checkpoint": ckpt,
        "unmasked": res_unmasked,
        "masked_085": res_masked,
    }
    out_json = log_dir / "eval_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Seed {seed}] ckpt={ckpt}")
    print(f"  Unmasked  : Acc={res_unmasked['acc_pct']:.2f}% | Macro-F1={res_unmasked['macro_f1']:.4f}")
    print(f"  Masked0.85: Acc={res_masked['acc_pct']:.2f}% | Macro-F1={res_masked['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
