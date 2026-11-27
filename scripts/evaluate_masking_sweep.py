#!/usr/bin/env python3
"""
scripts/evaluate_masking_sweep.py

Evaluates foreground masking sensitivity across brightness thresholds
(0.80, 0.85, 0.90) and 10 Gaussian noise seeds on CRC-VAL-HE-7K.

Usage:
    python scripts/evaluate_masking_sweep.py --config configs/masking_eval.yaml
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import CRCDataset
from models.medlite_crc import build_model
from utils.metrics import load_checkpoint


def load_images(val_dir: Path, device: torch.device) -> tuple:
    """Load and resize CRC-VAL-HE-7K images once for repeated noise-seed passes."""
    ds = CRCDataset(str(val_dir), transform=None)
    n = len(ds.samples)
    imgs_u8 = np.empty((n, 224, 224, 3), dtype=np.uint8)
    labels = np.empty(n, dtype=np.int64)
    for i, (path, lbl) in enumerate(ds.samples):
        with Image.open(path) as im:
            im_rgb = im.convert("RGB")
            if im_rgb.size != (224, 224):
                im_rgb = im_rgb.resize((224, 224), Image.BILINEAR)
            imgs_u8[i] = np.asarray(im_rgb, dtype=np.uint8)
        labels[i] = lbl
    imgs_t = torch.from_numpy(np.transpose(imgs_u8, (0, 3, 1, 2))).contiguous().to(device)
    labels_t = torch.from_numpy(labels).to(device)
    return imgs_t, labels_t


def eval_threshold(models, imgs_t, labels_t, mean_t, std_t, thr, seeds, noise_mean, noise_std, bs, device):
    """Evaluate all configured models at one brightness threshold across all noise seeds."""
    n = imgs_t.size(0)
    accs = {m_label: [] for m_label, _ in models}
    masked_px = 0

    for s in seeds:
        gen = torch.Generator(device=device).manual_seed(int(s))
        corr = {m_label: torch.zeros((), device=device, dtype=torch.long) for m_label, _ in models}
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            for start in range(0, n, bs):
                end = min(start + bs, n)
                xb_u8 = imgs_t[start:end]
                bright = xb_u8.float().mean(dim=1, keepdim=True).div_(255.0)
                mask = bright > thr
                if s == seeds[0]:
                    masked_px += int(mask.sum().item())

                noise = torch.empty(xb_u8.shape, device=device, dtype=torch.float32)
                noise.normal_(noise_mean, noise_std, generator=gen).clamp_(0.0, 1.0)
                noise_u8 = (noise * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
                xb = torch.where(mask, noise_u8, xb_u8).float().div_(255.0).sub_(mean_t).div_(std_t)

                yb = labels_t[start:end]
                for m_label, net in models:
                    corr[m_label] += (net(xb).argmax(1) == yb).sum()

        for m_label, _ in models:
            accs[m_label].append(corr[m_label].item() / n * 100.0)

    masked_pct = masked_px / (n * 224 * 224) * 100.0
    return masked_pct, accs


def main():
    parser = argparse.ArgumentParser(description="Foreground Masking Sensitivity Evaluation")
    parser.add_argument("--config", default="configs/masking_eval.yaml")
    parser.add_argument("--save_csv", action="store_true", help="Write summary CSV")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    val_dir = Path(cfg["data"]["val_dir"])
    if not val_dir.exists():
        raise SystemExit(f"[ERROR] Validation dataset not found: {val_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models = []
    for spec in cfg["models"]:
        if not Path(spec["checkpoint"]).exists():
            raise SystemExit(f"[ERROR] Checkpoint not found for {spec['label']}: {spec['checkpoint']}")
        with open(spec["config"], "r") as f:
            m_cfg = yaml.safe_load(f)
        net = build_model(m_cfg).to(device)
        load_checkpoint(spec["checkpoint"], net)
        net.eval()
        loaded_models.append((spec["label"], net))

    imgs_t, labels_t = load_images(val_dir, device)
    mean_t = torch.tensor(cfg["data"]["normalize_mean"], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(cfg["data"]["normalize_std"], device=device).view(1, 3, 1, 1)

    m_cfg = cfg["masking"]
    seeds = m_cfg["noise_seeds"]
    rows = []

    for thr in m_cfg["thresholds"]:
        masked_pct, accs = eval_threshold(
            loaded_models,
            imgs_t,
            labels_t,
            mean_t,
            std_t,
            float(thr),
            seeds,
            float(m_cfg.get("noise_mean", 0.85)),
            float(m_cfg.get("noise_std", 0.05)),
            int(m_cfg.get("batch_size", 128)),
            device,
        )
        print(f"\nThreshold {thr:.2f} (avg masked pixels: {masked_pct:.2f}%):")
        for label, _ in loaded_models:
            vals = accs[label]
            print(
                f"  {label:<25}: {np.mean(vals):.2f}% ± {np.std(vals, ddof=1):.2f}% "
                f"(min {np.min(vals):.2f}%, max {np.max(vals):.2f}%)"
            )

        kd_vals = accs[loaded_models[0][0]]
        eff_vals = accs[loaded_models[1][0]]
        rows.append({
            "threshold": f"{thr:.2f}",
            "avg_masked_pixels_pct": round(masked_pct, 2),
            "noise_seeds": f"{seeds[0]}-{seeds[-1]}",
            "medlite_kd_mean_acc_pct": round(float(np.mean(kd_vals)), 2),
            "medlite_kd_sd_pct": round(float(np.std(kd_vals, ddof=1)), 2),
            "medlite_kd_min_pct": round(float(np.min(kd_vals)), 2),
            "medlite_kd_max_pct": round(float(np.max(kd_vals)), 2),
            "efficientnet_b0_mean_acc_pct": round(float(np.mean(eff_vals)), 2),
            "efficientnet_b0_sd_pct": round(float(np.std(eff_vals, ddof=1)), 2),
            "efficientnet_b0_min_pct": round(float(np.min(eff_vals)), 2),
            "efficientnet_b0_max_pct": round(float(np.max(eff_vals)), 2),
        })

    if args.save_csv:
        csv_path = Path(cfg["outputs"]["csv_path"])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[SAVED] {csv_path}")


if __name__ == "__main__":
    main()
