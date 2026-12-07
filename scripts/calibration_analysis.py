"""
scripts/calibration_analysis.py

Confidence Calibration & Expected Calibration Error (ECE) Analysis for MedLite-CRC.

Fits positive temperature scaling T = exp(log_T) on the NCT-100K validation
split (20,000 images, seed 42) and evaluates 15-bin ECE on unmasked CRC-VAL-HE-7K
(7,180 images).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from models.medlite_crc import build_model
from data.dataset import get_train_val_loaders, get_crossval_loader


class PositiveTemperatureScaler(nn.Module):
    """Optimizes scalar T = exp(log_T) > 0 via NLL on validation logits."""

    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_t)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature()

    def calibrate(self, logits: torch.Tensor, labels: torch.Tensor, lr: float = 0.05, max_iter: int = 100) -> float:
        optimizer = torch.optim.LBFGS([self.log_t], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")
        nll = nn.CrossEntropyLoss()

        def eval_val():
            optimizer.zero_grad()
            loss = nll(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(eval_val)
        temp_val = float(self.temperature().item())
        print(f"  Optimized temperature (T = exp(log_T)): {temp_val:.4f}")
        return temp_val


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15):
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = torch.zeros(1)
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(labels)

    bin_accuracies, bin_confidences, bin_weights = [], [], []
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = confidences.gt(lo.item()) & confidences.le(hi.item())
        prop = in_bin.float().mean()
        if prop.item() > 0:
            acc_bin = accuracies[in_bin].float().mean()
            conf_bin = confidences[in_bin].mean()
            bin_accuracies.append(acc_bin.item())
            bin_confidences.append(conf_bin.item())
            bin_weights.append(prop.item())
            ece += torch.abs(conf_bin - acc_bin) * prop
        else:
            bin_accuracies.append(0.0)
            bin_confidences.append(0.0)
            bin_weights.append(0.0)
    return float(ece.item()), bin_accuracies, bin_confidences, bin_weights


def plot_reliability_diagram(accs_before, ece_before, accs_after, ece_after, temp, save_path, n_bins=15):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=300)
    fig.patch.set_facecolor("#16213e")
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_centers = 0.5 * (bin_boundaries[:-1] + bin_boundaries[1:])

    panels = [
        (axes[0], accs_before, ece_before, "#ff4b5c",
         "Uncalibrated MedLite-CRC (MobileNetV2 KD, Seed 42)",
         f"Uncalibrated (ECE: {ece_before*100:.2f}%)"),
        (axes[1], accs_after, ece_after, "#07d35f",
         f"Calibrated via Temp Scaling (T = {temp:.4f})",
         f"Calibrated (ECE: {ece_after*100:.2f}%)"),
    ]
    for ax, accs, _, col, title, lbl in panels:
        ax.set_facecolor("#1a1a2e")
        ax.plot([0, 1], [0, 1], "--", color="#888888", label="Perfect Calibration")
        accs_arr = np.array(accs)
        ax.bar(bin_centers, accs_arr, width=1.0 / n_bins, edgecolor="#1a1a2e",
               color=col, alpha=0.82, label=lbl)
        ax.bar(bin_centers, bin_centers - accs_arr, bottom=accs_arr,
               width=1.0 / n_bins, color=col, alpha=0.28, edgecolor=col,
               hatch="//", label="Calibration Gap")
        ax.set_title(title, color="white", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Confidence", color="#cccccc")
        ax.set_ylabel("Accuracy", color="#cccccc")
        ax.tick_params(colors="#bbbbbb")
        for sp in ("bottom", "left"):
            ax.spines[sp].set_edgecolor("#444444")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", facecolor="#2a2a4a", edgecolor="#555555", labelcolor="white")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    plt.suptitle(
        "Reliability Diagrams for MedLite-CRC (MobileNetV2 KD, Seed 42, Unmasked)\n"
        "Temperature Fitted on NCT-100K Validation Split; 15-Bin ECE Evaluated on CRC-VAL-HE-7K",
        color="white", fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[SAVED] {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Calibration & ECE Analysis")
    parser.add_argument("--checkpoint", default="outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt")
    parser.add_argument("--config", default="configs/kd_mobilenet_teacher.yaml")
    parser.add_argument("--output_dir", default="assets/")
    parser.add_argument("--output", default=None, help="Optional explicit output image path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(REPO_ROOT / args.config, "r") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["num_workers"] = 0
    cfg["data"]["augmentation"]["use_foreground_masking"] = False

    model = build_model(cfg).to(device)
    ckpt = torch.load(REPO_ROOT / args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()

    _, val_loader = get_train_val_loaders(cfg)
    test_loader = get_crossval_loader(cfg)

    val_logits_l, val_labels_l = [], []
    test_logits_l, test_labels_l = [], []
    with torch.inference_mode():
        for imgs, lbls in val_loader:
            val_logits_l.append(model(imgs.to(device)).float().cpu())
            val_labels_l.append(lbls)
        for imgs, lbls in test_loader:
            test_logits_l.append(model(imgs.to(device)).float().cpu())
            test_labels_l.append(lbls)

    val_logits = torch.cat(val_logits_l, dim=0)
    val_labels = torch.cat(val_labels_l, dim=0)
    test_logits = torch.cat(test_logits_l, dim=0)
    test_labels = torch.cat(test_labels_l, dim=0)

    scaler = PositiveTemperatureScaler()
    temp = scaler.calibrate(val_logits, val_labels)

    ece_before, accs_before, _, _ = compute_ece(F.softmax(test_logits, dim=1), test_labels)
    ece_after, accs_after, _, _ = compute_ece(F.softmax(scaler(test_logits), dim=1), test_labels)
    print(f"RESULT | T={temp:.4f} | uncal_ECE={ece_before*100:.2f}% | cal_ECE={ece_after*100:.2f}% | drop={(ece_before-ece_after)*100:.2f}pp")

    out_path = Path(args.output) if args.output else (REPO_ROOT / args.output_dir / "calibration_diagram.png")
    plot_reliability_diagram(accs_before, ece_before, accs_after, ece_after, temp, str(out_path))


if __name__ == "__main__":
    main()
