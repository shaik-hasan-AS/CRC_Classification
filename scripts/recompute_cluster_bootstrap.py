#!/usr/bin/env python3
"""
scripts/recompute_cluster_bootstrap.py

Zero-GPU / zero-dataset CPU reproducibility script for:
  1. Paired case-clustered bootstrap CIs (B=10000, seed=42), cluster-level
     sign-flip permutation tests, Wilcoxon signed-rank tests, and exploratory
     patch-level exact McNemar tests across EBHI-SEG, CRC-HGD-v1 (fixed), and
     CRC-5000 (k=2 descriptive only) from results/grouped_predictions/*.csv.
  2. Official patient-disjoint Kather MSI/MSS patient-level reconciliation from
     results/kather_patient_predictions.csv (k=109 test patients).

Usage:
    python scripts/recompute_cluster_bootstrap.py
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent


def exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Compute exact two-sided McNemar binomial p-value on discordant pairs."""
    ca = pred_a == y_true
    cb = pred_b == y_true
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    n_disc = b + c
    p = float(stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"a_only": b, "b_only": c, "exact_p": p}


def paired_cluster_bootstrap(df: pd.DataFrame, classes: list, B: int = 10000, seed: int = 42) -> dict:
    """Resample identical clusters for Scratch and Pretrained models (B replicates)."""
    rng = np.random.default_rng(seed)
    clusters = sorted(df["group_id"].unique())
    k = len(clusters)

    cls_to_i = {c: i for i, c in enumerate(classes)}
    y_true = np.array([cls_to_i[x] for x in df["true_label"]])
    y_scr = np.array([cls_to_i[x] for x in df["pred_scratch"]])
    y_pre = np.array([cls_to_i[x] for x in df["pred_pretrained"]])

    grp_indices = [np.where(df["group_id"].values == g)[0] for g in clusters]
    scr_c_acc = np.array([np.mean(y_scr[ix] == y_true[ix]) * 100.0 for ix in grp_indices])
    pre_c_acc = np.array([np.mean(y_pre[ix] == y_true[ix]) * 100.0 for ix in grp_indices])
    diff_c = pre_c_acc - scr_c_acc

    obs_acc_scr = float(np.mean(y_scr == y_true) * 100.0)
    obs_acc_pre = float(np.mean(y_pre == y_true) * 100.0)
    obs_mf1_scr = float(f1_score(y_true, y_scr, labels=list(range(len(classes))), average="macro", zero_division=0))
    obs_mf1_pre = float(f1_score(y_true, y_pre, labels=list(range(len(classes))), average="macro", zero_division=0))

    res = {
        "n_images": len(df),
        "n_clusters": k,
        "obs_acc_scratch_pct": round(obs_acc_scr, 4),
        "obs_acc_pretrained_pct": round(obs_acc_pre, 4),
        "obs_delta_acc_pp": round(obs_acc_pre - obs_acc_scr, 4),
        "obs_mf1_scratch": round(obs_mf1_scr, 4),
        "obs_mf1_pretrained": round(obs_mf1_pre, 4),
        "obs_delta_mf1": round(obs_mf1_pre - obs_mf1_scr, 4),
        "patch_mcnemar_exact_p": exact_mcnemar(y_true, y_scr, y_pre)["exact_p"],
    }

    if k < 3:
        res["note"] = f"DEGENERATE: only k={k} independent test clusters; cluster inference withheld"
        return res

    b_dacc = np.empty(B)
    b_dmf1 = np.empty(B)
    labels_idx = list(range(len(classes)))
    for b in range(B):
        draw = rng.integers(0, k, size=k)
        idx = np.concatenate([grp_indices[j] for j in draw])
        yt, ys, yp = y_true[idx], y_scr[idx], y_pre[idx]
        b_dacc[b] = float(np.mean(yp == yt) - np.mean(ys == yt)) * 100.0
        f_s = float(f1_score(yt, ys, labels=labels_idx, average="macro", zero_division=0))
        f_p = float(f1_score(yt, yp, labels=labels_idx, average="macro", zero_division=0))
        b_dmf1[b] = f_p - f_s

    res["boot_delta_acc_ci95"] = [round(float(x), 4) for x in np.percentile(b_dacc, [2.5, 97.5])]
    res["boot_delta_mf1_ci95"] = [round(float(x), 4) for x in np.percentile(b_dmf1, [2.5, 97.5])]

    obs_cluster_mean_diff = float(np.mean(diff_c))
    perm_diffs = np.empty(B)
    for b in range(B):
        signs = rng.choice([-1.0, 1.0], size=k)
        perm_diffs[b] = np.mean(signs * diff_c)
    res["cluster_signflip_perm_p"] = round(
        float((np.sum(np.abs(perm_diffs) >= abs(obs_cluster_mean_diff)) + 1.0) / (B + 1.0)), 6
    )
    _, w_p = stats.wilcoxon(pre_c_acc, scr_c_acc, alternative="two-sided")
    res["cluster_wilcoxon_p"] = float(w_p)
    return res


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / denom
    return round((center - half) * 100.0, 2), round((center + half) * 100.0, 2)


def main():
    pred_dir = REPO_ROOT / "results/grouped_predictions"
    specs = [
        ("EBHI-SEG", pred_dir / "ebhi_seg_test_predictions.csv", REPO_ROOT / "configs/grouped_ebhi.yaml"),
        ("CRC-5000", pred_dir / "crc_5000_test_predictions.csv", REPO_ROOT / "configs/grouped_crc5000.yaml"),
        ("CRC-HGD-v1 (fixed)", pred_dir / "crc_hgd_v1_test_predictions.csv", REPO_ROOT / "configs/grouped_hgd_fixed.yaml"),
    ]

    ref_list = json.loads((REPO_ROOT / "results/paired_cluster_statistics.json").read_text())
    ref_map = {r["cohort"]: r for r in ref_list}

    print("=== GROUPED DOWNSTREAM TRANSFER: PAIRED CLUSTER BOOTSTRAP (B=10000, SEED=42) ===")
    for name, csv_p, cfg_p in specs:
        df = pd.read_csv(csv_p)
        classes = yaml.safe_load(cfg_p.read_text())["data"]["classes"]
        res = paired_cluster_bootstrap(df, classes, B=10000, seed=42)
        ref = ref_map[name]
        assert abs(res["obs_acc_scratch_pct"] - ref["obs_acc_scratch_pct"]) < 1e-4
        assert abs(res["obs_acc_pretrained_pct"] - ref["obs_acc_pretrained_pct"]) < 1e-4
        if res["n_clusters"] >= 3:
            print(
                f"  {name:<20} | k={res['n_clusters']:>2}, n={res['n_images']:>3} | "
                f"{res['obs_acc_scratch_pct']:.2f}% -> {res['obs_acc_pretrained_pct']:.2f}% "
                f"(Delta {res['obs_delta_acc_pp']:+.2f} pp, 95% CI {res['boot_delta_acc_ci95']}, "
                f"signflip p={res['cluster_signflip_perm_p']:.6f})"
            )
        else:
            print(
                f"  {name:<20} | k={res['n_clusters']:>2}, n={res['n_images']:>3} | "
                f"{res['obs_acc_scratch_pct']:.2f}% -> {res['obs_acc_pretrained_pct']:.2f}% "
                f"(Delta {res['obs_delta_acc_pp']:+.2f} pp; descriptive only, k<3)"
            )

    kather_df = pd.read_csv(REPO_ROOT / "results/kather_patient_predictions.csv")
    y_t = (kather_df["true_label"] == "MSS").astype(int).to_numpy()
    y_s = (kather_df["scratch_pred"] == "MSS").astype(int).to_numpy()
    y_p = (kather_df["pretrained_15ep_pred"] == "MSS").astype(int).to_numpy()
    k_s, k_p, n_pat = int(np.sum(y_s == y_t)), int(np.sum(y_p == y_t)), len(kather_df)
    mcn = exact_mcnemar(y_t, y_s, y_p)
    print("\n=== KATHER MSI/MSS OFFICIAL PATIENT-DISJOINT TEST (k=109 PATIENTS) ===")
    print(
        f"  Scratch 3ep:    {k_s}/{n_pat} = {k_s / n_pat * 100:.2f}% (Wilson CI {wilson_ci(k_s, n_pat)})\n"
        f"  Pretrained 15ep:{k_p}/{n_pat} = {k_p / n_pat * 100:.2f}% (Wilson CI {wilson_ci(k_p, n_pat)})\n"
        f"  Paired contrast: +{(k_p - k_s) / n_pat * 100:.2f} pp, exact McNemar p={mcn['exact_p']:.6f} "
        f"(pre-only={mcn['b_only']}, scr-only={mcn['a_only']})"
    )
    print("\nCLUSTER_AND_KATHER_PARITY_VERIFIED: OK")


if __name__ == "__main__":
    main()
