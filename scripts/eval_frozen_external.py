import argparse
import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

sys.path.insert(0, os.getcwd())
from data.dataset import CRC_CLASSES, CLASS_TO_IDX
from data.transforms import get_val_transforms
from models.medlite_crc import build_model
from utils.metrics import load_checkpoint

OVERLAP_7 = ["ADI", "BACK", "DEB", "LYM", "NORM", "STR", "TUM"]
OVERLAP_7_IDX = [CLASS_TO_IDX[c] for c in OVERLAP_7]


class ZeroPadCRC5000(Dataset):
    def __init__(self, samples, mean, std):
        self.samples = samples
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        im = Image.open(p).convert("RGB")
        w, h = im.size
        pad_l = (224 - w) // 2
        pad_t = (224 - h) // 2
        pad_r = 224 - w - pad_l
        pad_b = 224 - h - pad_t
        if pad_l >= 0 and pad_t >= 0:
            im = TF.pad(im, (pad_l, pad_t, pad_r, pad_b), fill=0)
        else:
            im = im.resize((224, 224), Image.BILINEAR)
        t = TF.to_tensor(im)
        t = TF.normalize(t, self.mean, self.std)
        return t, y


@torch.no_grad()
def eval_ds(model, loader, device):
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
    acc_9 = accuracy_score(labels, preds_9) * 100.0
    mf1_9 = f1_score(labels, preds_9, labels=OVERLAP_7_IDX, average="macro", zero_division=0)

    sub_logits = logits[:, OVERLAP_7_IDX]
    preds_7_rel = sub_logits.argmax(axis=1)
    preds_7 = np.array([OVERLAP_7_IDX[j] for j in preds_7_rel])
    acc_7 = accuracy_score(labels, preds_7) * 100.0
    mf1_7 = f1_score(labels, preds_7, labels=OVERLAP_7_IDX, average="macro", zero_division=0)
    return {
        "9class_acc": round(acc_9, 2),
        "9class_7cls_macro_f1": round(mf1_9, 4),
        "7class_restricted_acc": round(acc_7, 2),
        "7class_restricted_macro_f1": round(mf1_7, 4),
        "muc_mus_spillover_pct": round(float(np.isin(preds_9, [CLASS_TO_IDX["MUC"], CLASS_TO_IDX["MUS"]]).mean() * 100.0), 2),
    }


class ResizeDS(Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        return self.tf(Image.open(p).convert("RGB")), y


@torch.no_grad()
def predict_logits(model, loader, device):
    logits_all, labels_all = [], []
    model.eval()
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(xb)
        logits_all.append(out.float().cpu())
        labels_all.append(yb)
    return torch.cat(logits_all, 0).numpy(), torch.cat(labels_all, 0).numpy()


STARC9_ALIGNED_8 = ["ADI", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
STARC9_ALIGNED_8_IDX = [CLASS_TO_IDX[c] for c in STARC9_ALIGNED_8]


def compute_metrics_for_labels(labels, preds, class_names, label_indices):
    acc = accuracy_score(labels, preds) * 100.0
    mf1 = f1_score(labels, preds, labels=label_indices, average="macro", zero_division=0)
    wf1 = f1_score(labels, preds, labels=label_indices, average="weighted", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=label_indices)
    rep = classification_report(
        labels, preds, labels=label_indices, target_names=class_names, output_dict=True, zero_division=0
    )
    per_class = {
        c: {
            "precision": round(rep[c]["precision"], 4),
            "recall": round(rep[c]["recall"], 4),
            "f1": round(rep[c]["f1-score"], 4),
            "support": int(rep[c]["support"]),
        }
        for c in class_names
    }
    return {
        "n": int(len(labels)),
        "acc": round(acc, 2),
        "macro_f1": round(mf1, 4),
        "weighted_f1": round(wf1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_aligned8_block(logits, labels):
    non_bld_mask = labels != CLASS_TO_IDX["BACK"]
    lbl8 = labels[non_bld_mask]
    log8 = logits[non_bld_mask]

    # 1. 8-class logit-restricted argmax (excluding unaligned BACK/BLD logit)
    sub_logits = log8[:, STARC9_ALIGNED_8_IDX]
    preds8_restricted = np.array([STARC9_ALIGNED_8_IDX[j] for j in sub_logits.argmax(axis=1)])
    res_8 = compute_metrics_for_labels(lbl8, preds8_restricted, STARC9_ALIGNED_8, STARC9_ALIGNED_8_IDX)

    # 2. Unmasked 9-way head evaluated over the 8 non-BLD classes
    preds9_non_bld = log8.argmax(axis=1)
    acc_9way_non_bld = accuracy_score(lbl8, preds9_non_bld) * 100.0
    pred_back_pct = float((preds9_non_bld == CLASS_TO_IDX["BACK"]).mean() * 100.0)
    cm_8x9 = confusion_matrix(lbl8, preds9_non_bld, labels=list(range(9)))[STARC9_ALIGNED_8_IDX, :]
    f1s_9way = []
    for idx in STARC9_ALIGNED_8_IDX:
        tp = cm_8x9[STARC9_ALIGNED_8_IDX.index(idx), idx]
        fp = cm_8x9[:, idx].sum() - tp
        fn = cm_8x9[STARC9_ALIGNED_8_IDX.index(idx), :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s_9way.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
    res_8["9way_head_acc"] = round(acc_9way_non_bld, 2)
    res_8["9way_head_macro_f1"] = round(float(np.mean(f1s_9way)), 4)
    res_8["9way_pred_back_pct"] = round(pred_back_pct, 2)
    res_8["9way_8x9_confusion_matrix"] = cm_8x9.tolist()
    return res_8


def _cohort_from_audit_name(name):
    mapping = {
        "STARC_TCGA20K": "curated_tcga_20k",
        "STARC_STANL54K": "stanford_large_54k",
        "STARC_STANS18K": "stanford_small_18k",
    }
    if name not in mapping:
        raise ValueError(f"Unknown cohort name in duplicate audit: {name!r}")
    return mapping[name]


def _audit_endpoint_key(cohort_code, audit_path):
    """Key an audit path by cohort, mapped class folder, and original filename."""
    q = Path(audit_path)
    filename = q.name.split("__", 1)[-1]
    return (_cohort_from_audit_name(cohort_code), q.parent.name, filename)


def build_starc9_dedup_keep_mask(mapped_samples, cohorts, raw_classes, duplicate_pairs_path):
    """Return a deterministic keep mask; fail closed if any audit endpoint is unmatched."""
    required = {"scope", "cohort_a", "path_a", "cohort_b", "path_b", "sha1_a", "sha1_b", "dhash_a", "dhash_b"}
    with open(duplicate_pairs_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Duplicate audit is missing required columns: {sorted(missing)}")
        audit_rows = list(reader)
    if not audit_rows:
        raise ValueError("Duplicate audit contains no duplicate pairs")
    for row in audit_rows:
        if row["sha1_a"] != row["sha1_b"] or row["dhash_a"] != row["dhash_b"]:
            raise ValueError("Duplicate audit contains a pair without matching SHA-1 and dHash values")

    # Evaluation ImageFolder samples are indexed by cohort/class/filename. The audit
    # paths come from the unpacked source tree, so directory prefixes are not used.
    lookup = {}
    for i, ((path, y), cohort) in enumerate(zip(mapped_samples, cohorts)):
        key = (str(cohort), raw_classes[y], Path(path).name.split("__", 1)[-1])
        if key in lookup:
            raise ValueError(f"Ambiguous evaluation sample key {key}: {lookup[key]} and {i}")
        lookup[key] = i

    priority = {"curated_tcga_20k": 0, "stanford_large_54k": 1, "stanford_small_18k": 2}
    drop = set()
    seen_endpoints = set()
    resolved_pairs = []
    for row in audit_rows:
        ka = _audit_endpoint_key(row["cohort_a"], row["path_a"])
        kb = _audit_endpoint_key(row["cohort_b"], row["path_b"])
        if ka in seen_endpoints or kb in seen_endpoints or ka == kb:
            raise ValueError(f"Duplicate audit pairs are not disjoint: {ka} / {kb}")
        seen_endpoints.update((ka, kb))
        if ka not in lookup or kb not in lookup:
            raise ValueError(
                "Could not map duplicate-audit endpoint to the evaluation dataset. "
                f"Missing key(s): {[k for k in (ka, kb) if k not in lookup]}"
            )
        ia, ib = lookup[ka], lookup[kb]
        if mapped_samples[ia][1] != mapped_samples[ib][1]:
            raise ValueError(f"Duplicate pair has inconsistent mapped labels: {ka} vs {kb}")
        if row["sha1_a"] != row["sha1_b"] or row["dhash_a"] != row["dhash_b"]:
            raise ValueError(f"Hash mismatch for duplicate pair: {ka} vs {kb}")
        # Retain TCGA over Stanford-Large over Stanford-Small for cross-cohort
        # pairs; within a cohort retain the lexicographically smaller full path.
        ca, cb = ka[0], kb[0]
        if ca != cb:
            keep_i, drop_i = (ia, ib) if priority[ca] < priority[cb] else (ib, ia)
        else:
            keep_i, drop_i = (ia, ib) if str(mapped_samples[ia][0]) <= str(mapped_samples[ib][0]) else (ib, ia)
        if drop_i in drop:
            raise ValueError(f"Duplicate audit is not a set of disjoint pairs; repeated endpoint index {drop_i}")
        if keep_i in drop:
            raise ValueError(f"Duplicate audit creates conflicting representative for index {keep_i}")
        drop.add(drop_i)
        resolved_pairs.append({"scope": row["scope"], "keep_index": int(keep_i), "drop_index": int(drop_i),
                               "keep_path": str(mapped_samples[keep_i][0]),
                               "drop_path": str(mapped_samples[drop_i][0]), "sha1": row["sha1_a"]})

    keep = np.ones(len(mapped_samples), dtype=bool)
    keep[list(drop)] = False
    return keep, resolved_pairs


def _write_starc9_prediction_rows(writer, label, mapped_samples, cohorts, logits, labels):
    preds9 = logits.argmax(axis=1)
    sub = logits[:, STARC9_ALIGNED_8_IDX]
    preds8 = np.array([STARC9_ALIGNED_8_IDX[j] for j in sub.argmax(axis=1)])
    for i, ((path, _), cohort, y, p9, p8) in enumerate(zip(mapped_samples, cohorts, labels, preds9, preds8)):
        writer.writerow({
            "model": label,
            "sample_index": i,
            "path": str(path),
            "cohort": str(cohort),
            "true_label": CRC_CLASSES[int(y)],
            "pred_9way": CRC_CLASSES[int(p9)],
            "pred_8way_restricted": CRC_CLASSES[int(p8)],
        })


def eval_starc9(device, tf_cfg, specs, predictions_path, duplicate_pairs_path, dedup_output_path):
    raw_ds = ImageFolder("data/STARC-9-10percent/val")
    mapped_samples = [(p, CLASS_TO_IDX[raw_ds.classes[y]]) for p, y in raw_ds.samples]
    cohorts = np.array([Path(p).name.split("__")[0] for p, _ in mapped_samples])
    raw_classes = raw_ds.classes
    keep_mask, resolved_pairs = build_starc9_dedup_keep_mask(
        mapped_samples, cohorts, raw_classes, duplicate_pairs_path
    )
    tf_resize = get_val_transforms(tf_cfg)
    ds = ResizeDS(mapped_samples, tf_resize)
    loader = DataLoader(
        ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True, persistent_workers=True
    )

    # Image statistics on a deterministic sample of 1000 images per cohort
    stats = {}
    rng = np.random.default_rng(42)
    for coh in ["curated_tcga_20k", "stanford_large_54k", "stanford_small_18k"]:
        idx = np.where(cohorts == coh)[0]
        pick = rng.choice(idx, size=min(1000, len(idx)), replace=False)
        means, stds, sizes = [], [], set()
        for k in pick:
            im = Image.open(mapped_samples[k][0]).convert("RGB")
            sizes.add(im.size)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            means.append(arr.mean(axis=(0, 1)))
            stds.append(arr.std(axis=(0, 1)))
        stats[coh] = {
            "n_total": int(len(idx)),
            "n_non_bld": int((cohorts[idx] != "").sum() - sum(mapped_samples[j][1] == CLASS_TO_IDX["BACK"] for j in idx)),
            "sizes": sorted(list(sizes))[:5],
            "mean": np.mean(means, axis=0).round(4).tolist(),
            "std": np.mean(stds, axis=0).round(4).tolist(),
        }
    print(f"STARC-9 cohort stats: {json.dumps(stats)}", flush=True)
    print(
        "\nFrozen Zero-Shot STARC-9 Evaluation (Aligned 8 classes excluding BLD->BACK, n=82,500; FCT->STR, NCS->DEB, NOR->NORM):",
        flush=True,
    )

    out = {
        "methodology": {
            "excluded_class": "BLD (mapped in raw STARC-9 prep to BACK; blood/hemorrhage, not empty glass slide background)",
            "taxonomy_mappings": {"FCT": "STR", "NCS": "DEB", "NOR": "NORM"},
            "aligned_classes_8": STARC9_ALIGNED_8,
            "legacy_raw_classes_9": CRC_CLASSES,
        },
        "cohort_stats": stats,
        "models": {},
    }
    os.makedirs(os.path.dirname(predictions_path) or ".", exist_ok=True)
    with gzip.open(predictions_path, "wt", newline="", encoding="utf-8") as pred_file:
        pred_writer = csv.DictWriter(pred_file, fieldnames=[
            "model", "sample_index", "path", "cohort", "true_label", "pred_9way", "pred_8way_restricted"
        ])
        pred_writer.writeheader()
        dedup_out = {
            "deduplication_policy": {
                "basis": "exact decoded-RGB SHA-1 duplicate pairs from the supplied audit CSV",
                "representative_priority": ["curated_tcga_20k", "stanford_large_54k", "stanford_small_18k"],
                "within_cohort_tie_break": "lexicographically smaller evaluation path retained",
                "original_metrics_preserved": True,
                "duplicate_pairs": len(resolved_pairs),
                "removed_samples": int((~keep_mask).sum()),
                "removed_by_scope": {
                    scope: sum(x["scope"] == scope for x in resolved_pairs)
                    for scope in sorted({x["scope"] for x in resolved_pairs})
                },
                "pairs": resolved_pairs,
            },
            "models": {},
        }
        for label, cfg_p, ckpt_p in specs:
            with open(cfg_p) as f:
                mc = yaml.safe_load(f)
            m = build_model(mc).to(device)
            load_checkpoint(ckpt_p, m)
            logits, labels = predict_logits(m, loader, device)
            preds_9 = logits.argmax(axis=1)
            _write_starc9_prediction_rows(pred_writer, label, mapped_samples, cohorts, logits, labels)

            # Separate deduplicated sensitivity analysis; the original benchmark above
            # remains computed on every original sample and is not overwritten.
            dedup_mask = keep_mask & (labels != CLASS_TO_IDX["BACK"])
            dedup_combined = compute_aligned8_block(logits[dedup_mask], labels[dedup_mask])
            dedup_cohorts = {}
            for coh in ["curated_tcga_20k", "stanford_large_54k", "stanford_small_18k"]:
                cmask = keep_mask & (cohorts == coh)
                dedup_cohorts[coh] = compute_aligned8_block(logits[cmask], labels[cmask])
            dedup_out["models"][label] = {
                "checkpoint": ckpt_p,
                "aligned_8cls_deduplicated": {
                    "combined": dedup_combined,
                    "cohorts": dedup_cohorts,
                },
                "sample_counts": {
                    "original_total": int(len(labels)),
                    "deduplicated_total": int(keep_mask.sum()),
                    "original_non_bld": int((labels != CLASS_TO_IDX["BACK"]).sum()),
                    "deduplicated_non_bld": int(dedup_mask.sum()),
                },
            }

            # Aligned 8-class metrics (combined + per-cohort)
            aligned_comb = compute_aligned8_block(logits, labels)
            aligned_cohorts = {}
            raw_cohorts = {}
            for coh in ["curated_tcga_20k", "stanford_large_54k", "stanford_small_18k"]:
                mask = cohorts == coh
                aligned_cohorts[coh] = compute_aligned8_block(logits[mask], labels[mask])
                raw_cohorts[coh] = compute_metrics_for_labels(labels[mask], preds_9[mask], CRC_CLASSES, list(range(9)))

            raw_comb = compute_metrics_for_labels(labels, preds_9, CRC_CLASSES, list(range(9)))
            bld_mask = labels == CLASS_TO_IDX["BACK"]
            bld_pred_dist = {
                CRC_CLASSES[i]: int((preds_9[bld_mask] == i).sum()) for i in range(9)
            }

            out["models"][label] = {
                "checkpoint": ckpt_p,
                "aligned_8cls": {"combined_82500": aligned_comb, "cohorts": aligned_cohorts},
                "raw_9cls_with_bld_confounded": {"combined_92k": raw_comb, "cohorts": raw_cohorts},
                "bld_prediction_distribution": bld_pred_dist,
            }
            print(
                f"  {label:30s} | Aligned8(82.5K): Restr={aligned_comb['acc']:5.2f}% (F1={aligned_comb['macro_f1']:.4f}), 9way={aligned_comb['9way_head_acc']:5.2f}%"
                f" | TCGA(18.5K)={aligned_cohorts['curated_tcga_20k']['acc']:5.2f}% ({aligned_cohorts['curated_tcga_20k']['macro_f1']:.4f})"
                f" | StanL(48K)={aligned_cohorts['stanford_large_54k']['acc']:5.2f}% ({aligned_cohorts['stanford_large_54k']['macro_f1']:.4f})"
                f" | StanS(16K)={aligned_cohorts['stanford_small_18k']['acc']:5.2f}% ({aligned_cohorts['stanford_small_18k']['macro_f1']:.4f})",
                flush=True,
            )
    os.makedirs("results", exist_ok=True)
    out_path = "results/frozen_starc9_eval.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)

    os.makedirs(os.path.dirname(dedup_output_path) or ".", exist_ok=True)
    with open(dedup_output_path, "w") as f:
        json.dump(dedup_out, f, indent=2)
    print(f"Saved deduplicated sensitivity results: {dedup_output_path}", flush=True)
    print(f"Saved per-image predictions: {predictions_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["crc5000", "starc9"], default="crc5000")
    parser.add_argument("--starc9-predictions", default="results/starc9_per_image_predictions.csv.gz")
    parser.add_argument("--duplicate-pairs", default="results/starc9_duplicate_pairs.csv")
    parser.add_argument("--dedup-output", default="results/frozen_starc9_dedup_sensitivity.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open("configs/config.yaml") as f:
        tf_cfg = yaml.safe_load(f)
    tf_cfg["data"]["augmentation"]["use_foreground_masking"] = False

    specs = [
        ("MedLite-CRC KD (Seed 42)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt"),
        ("MedLite-CRC KD (Seed 43)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet_seed43/ckpt_epoch100_acc0.9957.pt"),
        ("MedLite-CRC KD (Seed 44)", "configs/kd_mobilenet_teacher.yaml", "outputs/checkpoints_kd_mobilenet_seed44/ckpt_epoch106_acc0.9956.pt"),
        ("MedLite-CRC Abl3 (No KD, s42)", "configs/ablation/config_3_multiscale.yaml", "outputs/checkpoints_ablation_multiscale/ckpt_epoch195_acc0.9946.pt"),
        ("Baseline CNN + KD (Seed 42)", "configs/kd_baseline_seed42.yaml", "outputs/checkpoints_kd_baseline_seed42/ckpt_epoch056_acc0.9935.pt"),
        ("Baseline CNN + KD (Seed 43)", "configs/kd_baseline_seed43.yaml", "outputs/checkpoints_kd_baseline_seed43/ckpt_epoch059_acc0.9935.pt"),
        ("Baseline CNN + KD (Seed 44)", "configs/kd_baseline_seed44.yaml", "outputs/checkpoints_kd_baseline_seed44/ckpt_epoch056_acc0.9942.pt"),
        ("ShuffleNetV2 (Seed 42)", "configs/baseline_shufflenetv2.yaml", "outputs/checkpoints_shufflenetv2/ckpt_epoch080_acc0.9918.pt"),
        ("MobileNetV2 (Seed 42)", "configs/baseline_mobilenetv2.yaml", "outputs/checkpoints_mobilenetv2/ckpt_epoch057_acc0.9918.pt"),
        ("EfficientNet-B0 (Seed 42)", "configs/baseline_efficientnetb0.yaml", "outputs/checkpoints_efficientnetb0/ckpt_epoch053_acc0.9904.pt"),
        ("ResNet-50 (Seed 42)", "configs/baseline_resnet50.yaml", "outputs/checkpoints_resnet50/ckpt_epoch036_acc0.9853.pt"),
    ]

    if args.dataset == "starc9":
        eval_starc9(device, tf_cfg, specs, args.starc9_predictions, args.duplicate_pairs, args.dedup_output)
        return

    raw_ds = ImageFolder("data/CRC-5000_mapped")
    mapped_samples = [(p, CLASS_TO_IDX[raw_ds.classes[y]]) for p, y in raw_ds.samples]
    tf_resize = get_val_transforms(tf_cfg)

    ds_resize = ResizeDS(mapped_samples, tf_resize)
    ds_zpad = ZeroPadCRC5000(mapped_samples, tf_cfg["data"]["augmentation"]["normalize_mean"], tf_cfg["data"]["augmentation"]["normalize_std"])
    ld_resize = DataLoader(ds_resize, batch_size=128, shuffle=False, num_workers=0)
    ld_zpad = DataLoader(ds_zpad, batch_size=128, shuffle=False, num_workers=0)

    out = {}
    print(f"Frozen Zero-Shot Evaluation on data/CRC-5000_mapped ({len(mapped_samples)} images, 7 overlapping classes):")
    for label, cfg_p, ckpt_p in specs:
        with open(cfg_p) as f:
            mc = yaml.safe_load(f)
        m = build_model(mc).to(device)
        load_checkpoint(ckpt_p, m)
        r_res = eval_ds(m, ld_resize, device)
        r_zp = eval_ds(m, ld_zpad, device)
        out[label] = {"checkpoint": ckpt_p, "resize_224": r_res, "zeropad_224": r_zp}
        print(
            f"  {label:30s} | Resize: 9cls={r_res['9class_acc']:5.2f}% (7cls-masked={r_res['7class_restricted_acc']:5.2f}%, F1={r_res['7class_restricted_macro_f1']:.4f}, MUC/MUS={r_res['muc_mus_spillover_pct']:4.1f}%)"
            f" | ZeroPad: 9cls={r_zp['9class_acc']:5.2f}% (7cls={r_zp['7class_restricted_acc']:5.2f}%, F1={r_zp['7class_restricted_macro_f1']:.4f})"
        )

    os.makedirs("results", exist_ok=True)
    out_path = "results/frozen_crc5000_eval.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
