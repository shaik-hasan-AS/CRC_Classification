#!/usr/bin/env python3
"""
scripts/recompute_round2_comparisons.py

Zero-GPU / zero-dataset CPU reproducibility script verifying:
  1. Exploratory seed-42 2x2 factorial component ablation (Cells A, B, C, D)
     from results/component_ablation_results.csv.
  2. Matched 3-seed (42, 43, 44; 60-epoch MobileNetV2 KD) comparison across
     MedLite-CRC + KD, Plain CNN + KD, and ShuffleNetV2 + KD from
     results/matched_baseline_results.csv.

Usage:
    python scripts/recompute_round2_comparisons.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent


def _paired_contrast(vals_a: list, vals_b: list) -> dict:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    n = len(d)
    se = sd_d / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_stat, p_val = stats.ttest_rel(a, b)
    return {
        "mean_diff_pp": round(mean_d, 4),
        "ci95_low": round(mean_d - t_crit * se, 4),
        "ci95_high": round(mean_d + t_crit * se, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": float(p_val),
    }


def main():
    abl_df = pd.read_csv(REPO_ROOT / "results/component_ablation_results.csv")
    s42 = abl_df[abl_df["seed"] == 42].set_index("cell")["unmasked_acc_pct"].to_dict()
    a, b, c, d = s42["A"], s42["B"], s42["C"], s42["D"]
    stain_me = ((b - a) + (d - c)) / 2.0
    ms_me = ((c - a) + (d - b)) / 2.0
    inter = (d - c) - (b - a)

    ref_abl = json.loads((REPO_ROOT / "results/component_ablation_stats.json").read_text())["seed42_unmasked_acc_factorial"]
    assert abs(stain_me - ref_abl["stain_norm_main_effect"]) < 1e-3
    assert abs(ms_me - ref_abl["multiscale_main_effect"]) < 1e-3

    print("=== EXPLORATORY SEED-42 2x2 COMPONENT FACTORIAL (UNMASKED CRC-VAL-HE-7K) ===")
    print(f"  Cell A (Plain CNN + KD):      {a:.4f}%")
    print(f"  Cell B (+StainNorm only):     {b:.4f}% (B - A = {b - a:+.4f} pp)")
    print(f"  Cell C (+MultiScale only):    {c:.4f}% (C - A = {c - a:+.4f} pp)")
    print(f"  Cell D (Full MedLite-CRC):    {d:.4f}% (D - A = {d - a:+.4f} pp)")
    print(f"  StainNorm main effect:        {stain_me:+.4f} pp")
    print(f"  MultiScale main effect:       {ms_me:+.4f} pp")
    print(f"  Interaction effect:           {inter:+.4f} pp")

    mb_df = pd.read_csv(REPO_ROOT / "results/matched_baseline_results.csv")
    ref_mb = json.loads((REPO_ROOT / "results/matched_baseline_stats.json").read_text())["matched_3seed_42_43_44"]
    print("\n=== MATCHED 3-SEED (42-44) 60-EPOCH KD ARCHITECTURE COMPARISON ===")
    fam_vals = {}
    for fam in ["MedLite-CRC + KD", "Plain CNN + KD", "ShuffleNetV2 + KD"]:
        sub = mb_df[mb_df["model_family"] == fam].sort_values("seed")
        accs = sub["unmasked_acc_pct"].tolist()
        mf1s = sub["unmasked_macro_f1"].tolist()
        fam_vals[fam] = accs
        assert abs(np.mean(accs) - ref_mb[fam]["unmasked_acc_mean"]) < 1e-3
        print(
            f"  {fam:<20} | Acc={np.mean(accs):.2f}% +/- {np.std(accs, ddof=1):.2f}% | "
            f"MF1={np.mean(mf1s):.4f} +/- {np.std(mf1s, ddof=1):.4f}"
        )

    c_mp = _paired_contrast(fam_vals["MedLite-CRC + KD"], fam_vals["Plain CNN + KD"])
    c_ps = _paired_contrast(fam_vals["Plain CNN + KD"], fam_vals["ShuffleNetV2 + KD"])
    c_ms = _paired_contrast(fam_vals["MedLite-CRC + KD"], fam_vals["ShuffleNetV2 + KD"])
    print("\n=== EXPLORATORY 3-SEED PAIRED COMPARISONS (df=2, NO EQUIVALENCE CLAIMED) ===")
    print(f"  MedLite vs Plain CNN:     {c_mp['mean_diff_pp']:+.2f} pp (95% CI [{c_mp['ci95_low']:+.2f}, {c_mp['ci95_high']:+.2f}], p={c_mp['p_value']:.4f})")
    print(f"  Plain CNN vs ShuffleNet:  {c_ps['mean_diff_pp']:+.2f} pp (95% CI [{c_ps['ci95_low']:+.2f}, {c_ps['ci95_high']:+.2f}], p={c_ps['p_value']:.4f})")
    print(f"  MedLite vs ShuffleNet:    {c_ms['mean_diff_pp']:+.2f} pp (95% CI [{c_ms['ci95_low']:+.2f}, {c_ms['ci95_high']:+.2f}], p={c_ms['p_value']:.4f})")
    print("\nROUND2_COMPARISONS_PARITY_VERIFIED: OK")


if __name__ == "__main__":
    main()
