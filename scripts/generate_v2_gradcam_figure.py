"""
scripts/generate_v2_gradcam_figure.py

Generates Grad-CAM overlays from the canonical Seed-42 MobileNetV2 KD
checkpoint (`ckpt_epoch058_acc0.9946.pt`) with 8-pixel border masking
explicitly annotated.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision.datasets as datasets
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from models.medlite_crc import build_model
from utils.gradcam import GradCAM, overlay_heatmap
from data.transforms import get_val_transforms


def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM figure")
    parser.add_argument("--config", default="configs/kd_mobilenet_teacher.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt")
    parser.add_argument("--output_dir", default="assets/")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with open(REPO_ROOT / args.config, "r") as f:
        cfg = yaml.safe_load(f)
    # Use unmasked inputs matching canonical evaluation
    cfg["data"]["augmentation"]["use_foreground_masking"] = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)

    ckpt_path = REPO_ROOT / args.checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()

    target_layer = model.res_blocks[-1].conv2.pw[0]
    gcam = GradCAM(model, target_layer)

    val_dir = REPO_ROOT / cfg["data"]["nct_crc_val_dir"]
    transform = get_val_transforms(cfg)
    val_dataset = datasets.ImageFolder(str(val_dir))

    classes_to_plot = ["STR", "MUS", "TUM", "LYM"]
    fig, _axes = plt.subplots(len(classes_to_plot), 2, figsize=(10, 5 * len(classes_to_plot)), dpi=150)
    plt.suptitle(
        "MedLite-CRC (MobileNetV2 KD, Seed 42) Grad-CAM Overlays\n"
        "(Visualized with 8-Pixel Border Masking on Attribution Map)",
        fontsize=15.5,
        fontweight="bold",
        y=0.985,
    )

    random.seed(42)
    for row, cls_name in enumerate(classes_to_plot):
        cls_idx = val_dataset.class_to_idx[cls_name]
        indices = [i for i, (_, label) in enumerate(val_dataset.imgs) if label == cls_idx]
        random.shuffle(indices)

        selected_idx = None
        for idx in indices:
            img_path, label = val_dataset.imgs[idx]
            img_pil = Image.open(img_path).convert("RGB")
            tensor = transform(img_pil).to(device)
            with torch.no_grad():
                pred_class = model(tensor.unsqueeze(0)).argmax(dim=1).item()
            if pred_class == label:
                selected_idx = idx
                break
        if selected_idx is None:
            selected_idx = indices[0]

        img_path, label = val_dataset.imgs[selected_idx]
        rel_path = os.path.relpath(img_path, val_dir)
        print(f"SELECTED | class={cls_name} | sample={rel_path}")

        img_pil = Image.open(img_path).convert("RGB")
        img_resized = img_pil.resize((224, 224))
        tensor = transform(img_pil).to(device)

        cam, _, _ = gcam.generate(tensor, target_class=label, mask_border_width=8)
        overlay = overlay_heatmap(img_pil, cam, alpha=0.45)

        _axes[row, 0].imshow(img_resized)
        _axes[row, 0].set_title(f"Original: {cls_name} ({Path(rel_path).name})", fontsize=12)
        _axes[row, 0].axis("off")

        _axes[row, 1].imshow(overlay)
        _axes[row, 1].set_title("Grad-CAM Overlay (8-px border masked)", fontsize=12)
        _axes[row, 1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = Path(args.output) if args.output else (REPO_ROOT / args.output_dir / "gradcam_results.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
