#!/usr/bin/env python3
"""
scripts/train_grouped_transfer.py

Leak-free grouped-split retraining (Scratch vs. Pretrained) for downstream
cohorts with proper Train / Val / Test partitioning by slide or case ID.
Early stopping monitors validation accuracy on the Val split exclusively;
final metrics are reported once on the held-out Test split.

Usage:
    python scripts/train_grouped_transfer.py \
        --configs configs/grouped_crc5000.yaml configs/grouped_ebhi.yaml configs/grouped_hgd.yaml
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import default_loader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.transforms import get_train_transforms, get_val_transforms
from models.medlite_crc import MedLiteCRC
from utils.metrics import CheckpointManager, EarlyStopping, load_checkpoint


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class _GroupedListDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label, _ = self.items[idx]
        img = default_loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _greedy_stratified_group_split(items, classes, ratios=(0.70, 0.15, 0.15), seed=42, pinned=None):
    pinned = pinned or {}
    n_cls = len(classes)
    group_counts = defaultdict(lambda: [0] * n_cls)
    group_items = defaultdict(list)
    for p, ci, g in items:
        group_counts[g][ci] += 1
        group_items[g].append((p, ci, g))

    total_per_cls = [sum(group_counts[g][c] for g in group_counts) for c in range(n_cls)]
    split_names = ["train", "val", "test"]
    target_per_cls = {s: [total_per_cls[c] * r for c in range(n_cls)] for s, r in zip(split_names, ratios)}
    curr_per_cls = {s: [0] * n_cls for s in split_names}
    assigned = {s: set() for s in split_names}

    for g, s in pinned.items():
        if g in group_counts:
            assigned[s].add(g)
            for c in range(n_cls):
                curr_per_cls[s][c] += group_counts[g][c]

    rng = random.Random(seed)
    rem = [g for g in group_counts if g not in pinned]
    rng.shuffle(rem)
    rem.sort(key=lambda g: (
        min([total_per_cls[c] for c in range(n_cls) if group_counts[g][c] > 0] or [10**9]),
        -sum(group_counts[g]),
    ))

    for g in rem:
        best_s, best_score = None, float("inf")
        for s in split_names:
            score = 0.0
            for c in range(n_cls):
                after = curr_per_cls[s][c] + group_counts[g][c]
                for s2 in split_names:
                    val = after if s2 == s else curr_per_cls[s2][c]
                    t2 = max(target_per_cls[s2][c], 1.0)
                    err = (val - t2) / t2
                    score += err * err
                    if val == 0 and total_per_cls[c] >= 3 and target_per_cls[s2][c] >= 1.0:
                        score += 5.0
            if score < best_score:
                best_score, best_s = score, s
        assigned[best_s].add(g)
        for c in range(n_cls):
            curr_per_cls[best_s][c] += group_counts[g][c]

    splits = {s: [item for g in sorted(assigned[s]) for item in group_items[g]] for s in split_names}
    return splits, assigned


def build_splits_from_config(cfg: dict):
    """Build leak-free grouped Train / Val / Test splits for a cohort config."""
    data_cfg = cfg["data"]
    cohort = data_cfg["cohort"]
    root = Path(data_cfg["dataset_dir"])
    if not root.exists():
        raise SystemExit(f"[ERROR] Dataset directory not found for {cohort}: {root}")

    classes = list(data_cfg["classes"])
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    seed = int(cfg["project"].get("seed", 42))

    if cohort == "CRC-5000":
        train_slides = set(data_cfg["train_slides"])
        val_slides = set(data_cfg["val_slides"])
        test_slides = set(data_cfg["test_slides"])
        splits = {"train": [], "val": [], "test": []}
        groups = {"train": set(), "val": set(), "test": set()}
        for c in classes:
            for fn in sorted(os.listdir(root / c)):
                m = re.search(r"(CRC-Prim-HE-\d+)", fn)
                if not m:
                    continue
                slide = m.group(1)
                item = (str(root / c / fn), cls_to_idx[c], slide)
                if slide in train_slides:
                    splits["train"].append(item); groups["train"].add(slide)
                elif slide in val_slides:
                    splits["val"].append(item); groups["val"].add(slide)
                elif slide in test_slides:
                    splits["test"].append(item); groups["test"].add(slide)
        return classes, splits, groups

    if cohort == "EBHI-SEG":
        items = []
        for c in classes:
            img_dir = root / c / "image"
            for fn in sorted(os.listdir(img_dir)):
                if fn.lower().endswith((".png", ".jpg", ".tif")):
                    m = re.match(r"([A-Za-z0-9]+)-", fn)
                    gid = (m.group(1) if m else fn).upper()
                    items.append((str(img_dir / fn), cls_to_idx[c], gid))
        ratios = tuple(data_cfg.get("split_ratios", [0.70, 0.15, 0.15]))
        return (classes, *_greedy_stratified_group_split(items, classes, ratios=ratios, seed=seed))

    if cohort == "CRC-HGD-v1":
        items = []
        for c in classes:
            for dp, _, fns in os.walk(root / c):
                for fn in sorted(fns):
                    if not fn.lower().endswith(".jpg"):
                        continue
                    m = re.search(r"CRC_G\d+__?(\d+)_", fn)
                    if m:
                        gid = "CASE_" + m.group(1)
                    elif "_Normal_" in fn:
                        gid = "NORM_" + fn.split("_")[0]
                    else:
                        gid = "MIXED_" + fn.split(".")[0].split("_")[0]
                    items.append((os.path.join(dp, fn), cls_to_idx[c], gid))
        ratios = tuple(data_cfg.get("split_ratios", [0.70, 0.15, 0.15]))
        pinned = data_cfg.get("pinned_groups", {})
        return (classes, *_greedy_stratified_group_split(items, classes, ratios=ratios, seed=seed, pinned=pinned))

    raise ValueError(f"Unsupported grouped cohort: {cohort}")


def train_and_eval_one(cfg: dict, classes, splits, groups, mode: str, device: torch.device) -> dict:
    set_seed(int(cfg["project"].get("seed", 42)))
    cohort = cfg["data"]["cohort"]
    num_classes = len(classes)
    tr = cfg["training"]

    train_ds = _GroupedListDataset(splits["train"], transform=get_train_transforms(cfg))
    val_ds = _GroupedListDataset(splits["val"], transform=get_val_transforms(cfg))
    test_ds = _GroupedListDataset(splits["test"], transform=get_val_transforms(cfg))

    nw = int(cfg["data"].get("num_workers", 4))
    pin = bool(cfg["data"].get("pin_memory", True))
    train_loader = DataLoader(train_ds, batch_size=tr["batch_size"], shuffle=True, num_workers=nw, pin_memory=pin, drop_last=len(train_ds) > tr["batch_size"])
    val_loader = DataLoader(val_ds, batch_size=tr["val_batch_size"], shuffle=False, num_workers=nw, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=tr["val_batch_size"], shuffle=False, num_workers=nw, pin_memory=pin)

    m_cfg = cfg["model"]
    model = MedLiteCRC(
        num_classes=9 if mode == "pretrained" else num_classes,
        base_channels=m_cfg.get("base_channels", 32),
        reduction=m_cfg.get("attention_reduction", 16),
        dropout=m_cfg.get("dropout", 0.4),
        use_stain_norm=m_cfg.get("use_stain_norm", True),
        use_multiscale=m_cfg.get("use_multiscale", True),
        use_se_block=m_cfg.get("use_se_block", False),
        stain_norm_space=m_cfg.get("stain_norm_space", "rgb"),
        padding_mode=m_cfg.get("padding_mode", "reflect"),
    ).to(device)

    if mode == "pretrained":
        pre_ckpt = Path(tr["pretrain_checkpoint"])
        if not pre_ckpt.exists():
            raise SystemExit(f"[ERROR] Pretrained checkpoint not found: {pre_ckpt}")
        load_checkpoint(str(pre_ckpt), model)
        if num_classes != 9:
            model.classifier[4] = nn.Linear(m_cfg.get("base_channels", 32) * 8, num_classes).to(device)

    class_weights = None
    if tr.get("use_class_weights", False):
        counts = np.bincount([lbl for _, lbl, _ in splits["train"]], minlength=num_classes)
        w = 1.0 / (counts + 1e-6)
        class_weights = torch.tensor(w / np.sum(w) * num_classes, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=tr.get("label_smoothing", 0.1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    epochs, warmup = int(tr["epochs"]), int(tr["warmup_epochs"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (ep + 1) / warmup if ep < warmup else 0.5 * (1.0 + np.cos(np.pi * (ep - warmup) / max(epochs - warmup, 1))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    ckpt_dir = Path(cfg["outputs"]["checkpoint_dir"]) / f"{cohort}_{mode}"
    ckpt_mgr = CheckpointManager(str(ckpt_dir), top_k=1)
    early_stop = EarlyStopping(patience=int(tr["early_stopping_patience"]), min_delta=1e-4)

    best_val_acc, best_epoch = -1.0, 0
    mixup_alpha = float(tr.get("mixup_alpha", 0.0))

    for epoch in range(epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            if mixup_alpha > 0:
                lam = max(np.random.beta(mixup_alpha, mixup_alpha), 0.5)
                perm = torch.randperm(imgs.size(0), device=device)
                m_imgs = lam * imgs + (1.0 - lam) * imgs[perm]
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(m_imgs)
                    loss = lam * criterion(logits, labels) + (1.0 - lam) * criterion(logits, labels[perm])
            else:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(tr.get("grad_clip", 1.0)))
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        v_preds, v_labels = [], []
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            for imgs, labels in val_loader:
                v_preds.extend(model(imgs.to(device, non_blocking=True)).argmax(1).cpu().numpy())
                v_labels.extend(labels.numpy())
        val_acc = float(accuracy_score(v_labels, v_preds))
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch + 1
            ckpt_mgr.save({"epoch": epoch, "model_state_dict": model.state_dict(), "best_val_acc": best_val_acc}, val_acc, epoch)
        if early_stop.step(val_acc):
            break

    load_checkpoint(ckpt_mgr.best_checkpoint(), model)
    model.eval()
    t_preds, t_labels = [], []
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for imgs, labels in test_loader:
            t_preds.extend(model(imgs.to(device, non_blocking=True)).argmax(1).cpu().numpy())
            t_labels.extend(labels.numpy())

    test_acc = float(accuracy_score(t_labels, t_preds)) * 100.0
    test_mf1 = float(f1_score(t_labels, t_preds, average="macro", zero_division=0))
    test_wf1 = float(f1_score(t_labels, t_preds, average="weighted", zero_division=0))
    print(f"\n[{cohort} | {mode.upper()}] Ep {best_epoch}/{epochs} | Val={best_val_acc*100:.2f}% | Test={test_acc:.2f}% | Macro-F1={test_mf1:.4f}")
    print(classification_report(t_labels, t_preds, labels=list(range(num_classes)), target_names=classes, digits=4, zero_division=0))

    return {
        "dataset": cohort,
        "num_classes": num_classes,
        "split_strategy": f"{cfg['data']['split_strategy']} ({len(groups['train'])}/{len(groups['val'])}/{len(groups['test'])})",
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        "training_mode": mode.capitalize(),
        "best_epoch": best_epoch,
        "val_acc_pct": round(best_val_acc * 100.0, 2),
        "test_acc_pct": round(test_acc, 2),
        "test_macro_f1": round(test_mf1, 4),
        "test_weighted_f1": round(test_wf1, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Grouped-Split Retraining for MedLite-CRC")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["configs/grouped_crc5000.yaml", "configs/grouped_ebhi.yaml", "configs/grouped_hgd.yaml"],
    )
    parser.add_argument("--save_csv", action="store_true", help="Write summary CSV to results/grouped_transfer_results.csv")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for cfg_path in args.configs:
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f)
        classes, splits, groups = build_splits_from_config(cfg)
        assert not (groups["train"] & groups["val"]) and not (groups["train"] & groups["test"]) and not (groups["val"] & groups["test"])
        scratch_res = train_and_eval_one(cfg, classes, splits, groups, "scratch", device)
        pre_res = train_and_eval_one(cfg, classes, splits, groups, "pretrained", device)
        scratch_res["acc_delta_pp"] = 0.0
        scratch_res["macro_f1_delta"] = 0.0
        pre_res["acc_delta_pp"] = round(pre_res["test_acc_pct"] - scratch_res["test_acc_pct"], 2)
        pre_res["macro_f1_delta"] = round(pre_res["test_macro_f1"] - scratch_res["test_macro_f1"], 4)
        results.extend([scratch_res, pre_res])

    if args.save_csv:
        csv_path = Path("results/grouped_transfer_results.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"[SAVED] {csv_path}")


if __name__ == "__main__":
    main()
