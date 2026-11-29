import os
import sys
import json
import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

sys.path.insert(0, os.getcwd())
from data.dataset import CRC_CLASSES, CLASS_TO_IDX
from data.transforms import get_val_transforms
from models.medlite_crc import build_model
from utils.metrics import load_checkpoint

OVERLAP_7 = ["ADI", "BACK", "DEB", "LYM", "NORM", "STR", "TUM"]
OVERLAP_7_IDX = [CLASS_TO_IDX[c] for c in OVERLAP_7]


class ResizeDS(Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        return self.tf(Image.open(p).convert("RGB")), y


def dataset_rgb_stats(root, max_imgs=1000):
    ds = ImageFolder(root)
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(ds.samples), size=min(max_imgs, len(ds.samples)), replace=False)
    means, stds, sizes = [], [], set()
    for i in idxs:
        im = Image.open(ds.samples[i][0]).convert("RGB")
        sizes.add(im.size)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        means.append(arr.mean(axis=(0, 1)))
        stds.append(arr.std(axis=(0, 1)))
    return {
        "n": len(ds.samples),
        "sizes": sorted(list(sizes))[:5],
        "mean": np.mean(means, axis=0).round(4).tolist(),
        "std": np.mean(stds, axis=0).round(4).tolist(),
    }


@torch.no_grad()
def run_eval(model, loader, device):
    logits_all, labels_all = [], []
    model.eval()
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(xb)
        logits_all.append(out.float().cpu())
        labels_all.append(yb)
    logits = torch.cat(logits_all, 0).numpy()
    labels = torch.cat(labels_all, 0).numpy()
    preds_9 = logits.argmax(axis=1)
    sub_logits = logits[:, OVERLAP_7_IDX]
    preds_7 = np.array([OVERLAP_7_IDX[j] for j in sub_logits.argmax(axis=1)])
    return logits, labels, preds_9, preds_7


def main():
    print("=== Dataset RGB Statistics ===")
    for name, path in [
        ("NCT-CRC-HE-100K", "data/NCT-CRC-HE-100K"),
        ("CRC-VAL-HE-7K", "data/CRC-VAL-HE-7K"),
        ("CRC-5000_mapped", "data/CRC-5000_mapped"),
    ]:
        print(f"  {name:18s}: {dataset_rgb_stats(path)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_ds = ImageFolder("data/CRC-5000_mapped")
    mapped_samples = [(p, CLASS_TO_IDX[raw_ds.classes[y]]) for p, y in raw_ds.samples]
    with open("configs/config.yaml") as f:
        tf_cfg = yaml.safe_load(f)
    tf_cfg["data"]["augmentation"]["use_foreground_masking"] = False
    loader = DataLoader(ResizeDS(mapped_samples, get_val_transforms(tf_cfg)), batch_size=128, shuffle=False, num_workers=0)

    specs = [
        ("Abl1 Baseline (NoSN,NoMS,NoKD,ep185)", "configs/ablation/config_1_baseline.yaml", "outputs/checkpoints_ablation_baseline/ckpt_epoch185_acc0.9954.pt"),
        ("Abl2 +StainNorm (NoMS,NoKD,ep185)", "configs/ablation/config_2_stainnorm.yaml", "outputs/checkpoints_ablation_stainnorm/ckpt_epoch185_acc0.9951.pt"),
        ("Abl3 +MultiScale (SN+MS,NoKD,ep195)", "configs/ablation/config_3_multiscale.yaml", "outputs/checkpoints_ablation_multiscale/ckpt_epoch195_acc0.9946.pt"),
        ("MedLite-CRC KD Seed42 (ep58)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt"),
        ("MedLite-CRC KD Seed43 (ep80)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet_seed43/ckpt_epoch080_acc0.9948.pt"),
        ("MedLite-CRC KD Seed43 (ep100)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet_seed43/ckpt_epoch100_acc0.9957.pt"),
        ("MedLite-CRC KD Seed44 (ep87)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet_seed44/ckpt_epoch087_acc0.9953.pt"),
        ("MedLite-CRC KD Seed44 (ep106)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet_seed44/ckpt_epoch106_acc0.9956.pt"),
        ("Baseline+KD Seed42 (ep56)", "configs/kd_baseline_seed42.yaml", "outputs/checkpoints_kd_baseline_seed42/ckpt_epoch056_acc0.9935.pt"),
        ("Baseline+KD Seed43 (ep59)", "configs/kd_baseline_seed43.yaml", "outputs/checkpoints_kd_baseline_seed43/ckpt_epoch059_acc0.9935.pt"),
        ("Baseline+KD Seed44 (ep56)", "configs/kd_baseline_seed44.yaml", "outputs/checkpoints_kd_baseline_seed44/ckpt_epoch056_acc0.9942.pt"),
    ]

    print("\n=== CRC-5000 Diagnostic Breakdown ===")
    cm_summary = {}
    for label, cfg_p, ckpt_p in specs:
        with open(cfg_p) as f:
            mc = yaml.safe_load(f)
        m = build_model(mc).to(device)
        load_checkpoint(ckpt_p, m)
        logits, labels, preds_9, preds_7 = run_eval(m, loader, device)
        acc9 = accuracy_score(labels, preds_9) * 100.0
        acc7 = accuracy_score(labels, preds_7) * 100.0
        f1_7 = f1_score(labels, preds_7, labels=OVERLAP_7_IDX, average="macro", zero_division=0)
        # per class recall under 9-class & 7-class
        rec9 = {}
        rec7 = {}
        for c, idx in zip(OVERLAP_7, OVERLAP_7_IDX):
            mask = labels == idx
            rec9[c] = round(float((preds_9[mask] == idx).mean() * 100.0), 1)
            rec7[c] = round(float((preds_7[mask] == idx).mean() * 100.0), 1)
        muc_s = float((preds_9 == CLASS_TO_IDX["MUC"]).mean() * 100.0)
        mus_s = float((preds_9 == CLASS_TO_IDX["MUS"]).mean() * 100.0)
        print(f"{label:40s} | 9cls={acc9:5.2f}% 7cls={acc7:5.2f}% F1={f1_7:.4f} | MUC={muc_s:4.1f}% MUS={mus_s:4.1f}%")
        print(f"   9cls recall: {rec9}")
        print(f"   7cls recall: {rec7}")
        if "ep58)" in label or "ep100)" in label or "Seed42 (ep56)" in label or "Seed43 (ep59)" in label:
            cm9 = confusion_matrix(labels, preds_9, labels=list(range(9)))
            # print only the 7 true rows x 9 pred cols
            cm_summary[label] = cm9[OVERLAP_7_IDX, :].tolist()

    os.makedirs("results", exist_ok=True)
    out_p = "results/crc5000_diag.json"
    with open(out_p, "w") as f:
        json.dump({"classes": CRC_CLASSES, "overlap7": OVERLAP_7, "cm_7x9": cm_summary}, f, indent=2)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
