"""
scripts/plot_pareto_efficiency.py

Generates the Accuracy vs. Model Parameters Pareto efficiency plot using
verified final 60-epoch 3-seed KD means and single-checkpoint baselines.
"""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Plot accuracy vs. parameter count")
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "assets"))
    parser.add_argument("--output", default=None, help="Optional explicit output image path")
    args = parser.parse_args()

    models = {
        "MedLite-CRC + KD (3 seeds)": {
            "params": 0.482,
            "accuracy": 95.73,
            "sd": 0.61,
            "color": "#d81b60",
            "marker": "P",
            "size": 210,
            "legend": "MedLite-CRC + KD (3 seeds: 95.73 ± 0.61%, 0.48M)",
        },
        "Baseline CNN + KD (3 seeds)": {
            "params": 0.453,
            "accuracy": 95.66,
            "sd": 0.08,
            "color": "#1e88e5",
            "marker": "*",
            "size": 240,
            "legend": "Distilled Plain Baseline + KD (3 seeds: 95.66 ± 0.08%, 0.45M)",
        },
        "ShuffleNetV2": {
            "params": 1.26,
            "accuracy": 95.08,
            "sd": None,
            "color": "#ff7f0e",
            "marker": "o",
            "size": 130,
            "legend": "ShuffleNetV2 (single ckpt: 95.08%, 1.26M)",
        },
        "MobileNetV2": {
            "params": 2.24,
            "accuracy": 94.82,
            "sd": None,
            "color": "#2ca02c",
            "marker": "s",
            "size": 125,
            "legend": "MobileNetV2 Teacher (single ckpt: 94.82%, 2.24M)",
        },
        "EfficientNet-B0": {
            "params": 4.02,
            "accuracy": 94.81,
            "sd": None,
            "color": "#d62728",
            "marker": "^",
            "size": 135,
            "legend": "EfficientNet-B0 (single ckpt: 94.81%, 4.02M)",
        },
        "ResNet-50": {
            "params": 23.53,
            "accuracy": 94.33,
            "sd": None,
            "color": "#7b1fa2",
            "marker": "D",
            "size": 120,
            "legend": "ResNet-50 (single ckpt: 94.33%, 23.53M)",
        },
        "MobileNetV3-Small": {
            "params": 1.53,
            "accuracy": 93.86,
            "sd": None,
            "color": "#00897b",
            "marker": "v",
            "size": 130,
            "legend": "MobileNetV3-Small (single ckpt: 93.86%, 1.53M)",
        },
    }

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.edgecolor"] = "#bbbbbb"
    plt.rcParams["axes.linewidth"] = 0.8

    fig, ax = plt.subplots(figsize=(10.2, 6.4), dpi=300)
    ax.grid(True, linestyle="--", alpha=0.45, color="#dddddd")
    ax.set_axisbelow(True)

    for _, d in models.items():
        if d["sd"] is not None:
            ax.errorbar(
                d["params"],
                d["accuracy"],
                yerr=d["sd"],
                fmt="none",
                ecolor=d["color"],
                elinewidth=1.8,
                capsize=4,
                capthick=1.6,
                zorder=3,
            )
        ax.scatter(
            d["params"],
            d["accuracy"],
            s=d["size"],
            color=d["color"],
            marker=d["marker"],
            label=d["legend"],
            edgecolors="black",
            linewidths=0.9,
            alpha=0.95,
            zorder=4,
        )

    annotations = {
        "MedLite-CRC + KD (3 seeds)": (
            r"$\mathbf{MedLite\text{-}CRC + KD}$" + "\n(0.48M, 95.73% ± 0.61%, 3 seeds)",
            (18, 28), "left", "bottom",
        ),
        "Baseline CNN + KD (3 seeds)": (
            "Distilled Plain Baseline + KD\n(0.45M, 95.66% ± 0.08%, 3 seeds)",
            (92, -2), "left", "center",
        ),
        "ShuffleNetV2": (
            "ShuffleNetV2\n(1.26M, 95.08%, single ckpt)",
            (16, 14), "left", "bottom",
        ),
        "MobileNetV2": (
            "MobileNetV2\n(2.24M, 94.82%, single ckpt)",
            (6, -34), "center", "top",
        ),
        "EfficientNet-B0": (
            "EfficientNet-B0\n(4.02M, 94.81%, single ckpt)",
            (18, 6), "left", "center",
        ),
        "ResNet-50": (
            "ResNet-50\n(23.53M, 94.33%, single ckpt)",
            (-14, 18), "right", "bottom",
        ),
        "MobileNetV3-Small": (
            "MobileNetV3-Small\n(1.53M, 93.86%, single ckpt)",
            (18, -6), "left", "center",
        ),
    }

    for name, (txt, offset, ha, va) in annotations.items():
        d = models[name]
        ax.annotate(
            txt,
            xy=(d["params"], d["accuracy"]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.8,
            fontweight="bold" if "MedLite-CRC" in name else "normal",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8, shrinkA=0, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", alpha=0.88, ec="#e0e0e0", lw=0.5),
            zorder=5,
        )

    ax.set_xlabel("Model Parameters (Millions)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("CRC-VAL-HE-7K Accuracy (%)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        "Accuracy vs. Parameter Count on CRC-VAL-HE-7K\n"
        "(60-Epoch 3-Seed Mean ± SD for KD Students; Single Checkpoint for Baselines)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    ax.set_xlim(-0.8, 25.4)
    ax.set_ylim(93.45, 96.70)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#cccccc",
        fontsize=8.3,
        title="Models Evaluated (Unmasked CRC-VAL-HE-7K)",
        title_fontsize=8.8,
    )

    if args.output:
        out_path = Path(args.output)
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "pareto_efficiency.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
