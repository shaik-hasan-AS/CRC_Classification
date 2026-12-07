"""
scripts/visualize_embeddings.py

t-SNE visualization of MedLite-CRC learned 256-dim GAP feature embeddings across
the deterministic 20,000-image NCT-100K validation split (seed=42) and
CRC-VAL-HE-7K, colored by Tissue Class and Cohort Origin.
"""

import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, random_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from data.dataset import CRC_CLASSES, CRCDataset
from models.medlite_crc import MedLiteCRC


CLASS_COLORS = {
    "ADI": "#F4A460",
    "BACK": "#708090",
    "DEB": "#8B4513",
    "LYM": "#1E90FF",
    "MUC": "#9370DB",
    "MUS": "#FF8C00",
    "NORM": "#32CD32",
    "STR": "#DC143C",
    "TUM": "#FF1493",
}

COHORT_COLORS = {
    "NCT-100K validation": "#2196F3",
    "CRC-VAL-HE-7K": "#F44336",
}


def deterministic_class_sample(samples_with_labels, class_list, n_per_cls, seed=42):
    """Sort paths per class deterministically and sample n_per_cls items."""
    rng = random.Random(seed)
    by_cls = {i: [] for i in range(len(class_list))}
    for path, lbl in samples_with_labels:
        by_cls[lbl].append(path)

    selected = []
    for lbl in range(len(class_list)):
        paths = sorted(by_cls[lbl])
        assert len(paths) >= n_per_cls, f"Class {class_list[lbl]} has only {len(paths)} < {n_per_cls}"
        chosen = sorted(rng.sample(paths, n_per_cls))
        for p in chosen:
            selected.append((p, lbl))
    return selected


class PathSampleDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return self.transform(img), label


def extract_features(model, loader, device):
    model.eval()
    feats, labels = [], []
    gap_out = []

    def hook(module, inp, out):
        gap_out.append(out.detach().cpu())

    handle = model.pool2.register_forward_hook(hook)
    with torch.inference_mode():
        for imgs, lbls in loader:
            _ = model(imgs.to(device, non_blocking=True))
            feats.append(gap_out[-1])
            labels.extend(lbls.numpy())
            gap_out.clear()
    handle.remove()
    return torch.cat(feats, 0).numpy(), np.array(labels)


def plot_tsne(embedding, labels, color_map, title, legend_labels, save_path):
    fig, ax = plt.subplots(figsize=(11.5, 8.5), dpi=150)
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#16213e")

    for label_name, color in color_map.items():
        mask = np.array([legend_labels[int(l)] == label_name for l in labels])
        if mask.sum() == 0:
            continue
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=color,
            s=15,
            alpha=0.75,
            linewidths=0,
            label=label_name,
        )

    ax.set_title(title, color="white", fontsize=13.5, fontweight="bold", pad=12)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")
    ax.legend(
        loc="upper right",
        fontsize=9.5,
        framealpha=0.25,
        facecolor="#2a2a4a",
        edgecolor="#555555",
        labelcolor="white",
        markerscale=1.8,
    )
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[SAVED] {save_path}")


def main():
    parser = argparse.ArgumentParser(description="t-SNE visualization of MedLite-CRC embeddings")
    parser.add_argument("--checkpoint", default="outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt")
    parser.add_argument("--nct_dir", default="data/NCT-CRC-HE-100K")
    parser.add_argument("--val7k_dir", default="data/CRC-VAL-HE-7K")
    parser.add_argument("--n_samples", type=int, default=810)
    parser.add_argument("--output_dir", default="assets/")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MedLiteCRC(
        num_classes=9,
        base_channels=32,
        dropout=0.4,
        use_stain_norm=True,
        use_multiscale=True,
        use_se_block=False,
        stain_norm_space="rgb",
    ).to(device)

    ckpt_path = REPO_ROOT / args.checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.7406, 0.5331, 0.7059], std=[0.1651, 0.2174, 0.1574]),
    ])

    # Recover exact 20,000-image NCT-100K validation split matching data/dataset.py (seed 42)
    full_100k = CRCDataset(str(REPO_ROOT / args.nct_dir), transform=None)
    total = len(full_100k)
    val_size = int(0.2 * total)
    train_size = total - val_size
    gen = torch.Generator().manual_seed(42)
    _, val_idx = random_split(range(total), [train_size, val_size], generator=gen)
    nct_val_pool = [full_100k.samples[i] for i in val_idx.indices]
    print(f"[DATA] Recovered NCT-100K validation pool: {len(nct_val_pool):,} samples")

    val7k_ds = CRCDataset(str(REPO_ROOT / args.val7k_dir), transform=None)
    print(f"[DATA] CRC-VAL-HE-7K pool: {len(val7k_ds.samples):,} samples")

    n_per_cls = args.n_samples // 9
    nct_sampled = deterministic_class_sample(nct_val_pool, CRC_CLASSES, n_per_cls, seed=42)
    val7k_sampled = deterministic_class_sample(val7k_ds.samples, CRC_CLASSES, n_per_cls, seed=42)
    print(f"[SAMPLE] NCT-100K val sampled: {len(nct_sampled)} ({n_per_cls}/class)")
    print(f"[SAMPLE] CRC-VAL-HE-7K sampled: {len(val7k_sampled)} ({n_per_cls}/class)")

    loader_nct = DataLoader(PathSampleDataset(nct_sampled, transform), batch_size=128, shuffle=False, num_workers=0)
    loader_v7k = DataLoader(PathSampleDataset(val7k_sampled, transform), batch_size=128, shuffle=False, num_workers=0)

    feats_nct, labels_nct = extract_features(model, loader_nct, device)
    feats_v7k, labels_v7k = extract_features(model, loader_v7k, device)

    all_feats = np.concatenate([feats_nct, feats_v7k], axis=0)
    all_labels = np.concatenate([labels_nct, labels_v7k], axis=0)
    cohort_ids = np.array([0] * len(feats_nct) + [1] * len(feats_v7k))

    tsne = TSNE(n_components=2, perplexity=40, max_iter=1000, random_state=42, n_jobs=-1)
    embedding = tsne.fit_transform(all_feats)

    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_to_class = {i: c for i, c in enumerate(CRC_CLASSES)}
    plot_tsne(
        embedding,
        all_labels,
        color_map=CLASS_COLORS,
        title="MedLite-CRC Feature Embeddings — Colored by Tissue Class\n"
              "(NCT-100K 20k Validation Split + CRC-VAL-HE-7K Combined, Seed-42 KD)",
        legend_labels=idx_to_class,
        save_path=out_dir / "tsne_class_separation.png",
    )

    cohort_legend = {0: "NCT-100K validation", 1: "CRC-VAL-HE-7K"}
    plot_tsne(
        embedding,
        cohort_ids,
        color_map=COHORT_COLORS,
        title="MedLite-CRC Feature Embeddings — Colored by Cohort Origin\n"
              "(NCT-100K validation vs. CRC-VAL-HE-7K, Seed-42 KD)",
        legend_labels=cohort_legend,
        save_path=out_dir / "tsne_scanner_origin.png",
    )


if __name__ == "__main__":
    main()
