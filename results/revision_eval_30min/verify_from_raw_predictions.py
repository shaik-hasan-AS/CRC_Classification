#!/usr/bin/env python3
"""Independent metrics recomputation from raw frozen final-60 predictions.

Recomputes per-seed and 3-seed summary metrics (sample SD, ddof=1) directly from:
  - crc5000_per_image_predictions.csv.gz
  - starc9_per_image_predictions.csv.gz
and verifies exact agreement with consolidated_final60_frozen_eval.csv
for all standalone CSV/GZIP-verifiable subsets:
  - CRC-5000_mapped / 7class_restricted (resize_224 and zeropad_224, n=4,375)
  - STARC-9 / aligned_8class_82500 (n=82,500)
  - STARC-9 / raw_9class_92000_bld_confounded (n=92,000)

Requires only the Python 3 standard library.
(Note: aligned_8class_deduplicated_82430 additionally removes 70 exact-byte PNG
duplicates that require access to the local STARC-9 image files to hash.)
"""
import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path


def sample_mean_sd(vals):
    n = len(vals)
    mean = sum(vals) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / (n - 1))
    return mean, sd


def compute_metrics(y_true, y_pred):
    n = len(y_true)
    labels = sorted(set(y_true))
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = 100.0 * correct / n

    tp = Counter()
    fp = Counter()
    fn = Counter()
    sup = Counter(y_true)
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    ps, rs, fs = [], [], []
    wf1_num = 0.0
    for c in labels:
        p_c = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        r_c = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        ps.append(p_c)
        rs.append(r_c)
        fs.append(f_c)
        wf1_num += sup[c] * f_c

    k = len(labels)
    return {
        "n": n,
        "acc": acc,
        "mp": sum(ps) / k,
        "mr": sum(rs) / k,
        "mf1": sum(fs) / k,
        "wf1": wf1_num / n,
    }


def check_and_print(group_name, dataset_key, subset_key, prep_key, groups_by_seed, ref_rows):
    seed_metrics = {}
    for seed in [42, 43, 44]:
        m = compute_metrics(*groups_by_seed[seed])
        seed_metrics[seed] = m
        ref = ref_rows[(dataset_key, subset_key, prep_key, str(seed))]
        assert m["n"] == int(ref["n_samples"]), (group_name, seed, m["n"], ref["n_samples"])
        assert abs(m["acc"] - float(ref["accuracy_pct"])) < 1e-3, (group_name, seed, m, ref)
        assert abs(m["mf1"] - float(ref["macro_f1"])) < 1e-4, (group_name, seed, m, ref)
        assert abs(m["mp"] - float(ref["macro_precision"])) < 1e-4, (group_name, seed, m, ref)
        assert abs(m["mr"] - float(ref["macro_recall"])) < 1e-4, (group_name, seed, m, ref)
        assert abs(m["wf1"] - float(ref["weighted_f1"])) < 1e-4, (group_name, seed, m, ref)

    acc_m, acc_sd = sample_mean_sd([seed_metrics[s]["acc"] for s in [42, 43, 44]])
    mf1_m, mf1_sd = sample_mean_sd([seed_metrics[s]["mf1"] for s in [42, 43, 44]])
    mp_m, mp_sd = sample_mean_sd([seed_metrics[s]["mp"] for s in [42, 43, 44]])
    mr_m, mr_sd = sample_mean_sd([seed_metrics[s]["mr"] for s in [42, 43, 44]])
    wf1_m, wf1_sd = sample_mean_sd([seed_metrics[s]["wf1"] for s in [42, 43, 44]])
    print(
        f"{group_name}: "
        f"Acc={acc_m:.2f}+/-{acc_sd:.2f}% | "
        f"MF1={mf1_m:.4f}+/-{mf1_sd:.4f} | "
        f"MP={mp_m:.4f}+/-{mp_sd:.4f} | "
        f"MR={mr_m:.4f}+/-{mr_sd:.4f} | "
        f"WF1={wf1_m:.4f}+/-{wf1_sd:.4f}"
    )


def main():
    here = Path(__file__).resolve().parent
    ref_rows = {}
    with open(here / "consolidated_final60_frozen_eval.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["subset"], row["preprocessing"], row["seed"])
            ref_rows[key] = row

    crc_groups = {
        "resize_224": defaultdict(lambda: ([], [])),
        "zeropad_224": defaultdict(lambda: ([], [])),
    }
    with gzip.open(here / "crc5000_per_image_predictions.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            prep = row["preprocessing"]
            seed = int(row["seed"])
            crc_groups[prep][seed][0].append(row["true_label"])
            crc_groups[prep][seed][1].append(row["pred_7way_restricted"])

    for prep in ["resize_224", "zeropad_224"]:
        check_and_print(
            f"CRC-5000 ({prep}, n=4375)",
            "CRC-5000_mapped",
            "7class_restricted",
            prep,
            crc_groups[prep],
            ref_rows,
        )

    starc_aligned = defaultdict(lambda: ([], []))
    starc_raw9 = defaultdict(lambda: ([], []))
    with gzip.open(here / "starc9_per_image_predictions.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            starc_raw9[seed][0].append(row["true_label"])
            starc_raw9[seed][1].append(row["pred_9way"])
            if row["true_label"] != "BACK":
                starc_aligned[seed][0].append(row["true_label"])
                starc_aligned[seed][1].append(row["pred_8way_restricted"])

    check_and_print(
        "STARC-9 aligned_8class (resize_224, n=82500)",
        "STARC-9",
        "aligned_8class_82500",
        "resize_224",
        starc_aligned,
        ref_rows,
    )
    check_and_print(
        "STARC-9 raw_9class_bld_confounded (resize_224, n=92000)",
        "STARC-9",
        "raw_9class_92000_bld_confounded",
        "resize_224",
        starc_raw9,
        ref_rows,
    )
    print("RAW_PREDICTIONS_PARITY_VERIFIED: ALL_12_STANDALONE_ROWS_PASSED")


if __name__ == "__main__":
    main()
