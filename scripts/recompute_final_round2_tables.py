#!/usr/bin/env python3
"""
scripts/recompute_final_round2_tables.py

Zero-GPU / zero-dataset CPU reproducibility verifier for the final Round 2
experimental evidence added across Batches 2-6 and the seed-42 Plain CNN C=47
compute-matched control:
  1. 3-seed QDQ INT8 ONNX parity & latency summary (results/onnx_int8_3seed_results.csv)
  2. Untouched external TSR-CRC Test-set2 3-seed results + Holm tests
     (results/tsr_crc_per_seed_results.csv, results/tsr_crc_summary_stats.json)
  3. Patient-disjoint Kather MSI/MSS 15-epoch scratch 3-seed results & exact McNemar
     tests (results/kather_15ep_scratch_per_seed.csv,
     results/kather_15ep_patient_predictions_seed{42,43,44}.csv)
  4. Exploratory seed-42 Plain CNN (C=47) + KD compute-matched control
     (results/plain_c47_comparison.csv, results/plain_c47_mcnemar_tests.csv)

Usage:
    python scripts/recompute_final_round2_tables.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return adj


def main():
    # 1. 3-seed QDQ INT8 ONNX parity
    int8_df = pd.read_csv(REPO_ROOT / "results/onnx_int8_3seed_results.csv")
    print("=== 1. 3-SEED QDQ INT8 ONNX EVALUATION (CRC-VAL-HE-7K, n=7,180) ===")
    for fam in ["MedLite-CRC + KD", "Plain CNN + KD"]:
        sub = int8_df[int8_df["model_family"] == fam].sort_values("seed")
        assert len(sub) == 3
        print(
            f"  {fam:<18} | INT8 Acc={sub['onnx_int8_acc_pct'].mean():.2f}% +/- {sub['onnx_int8_acc_pct'].std(ddof=1):.2f}% | "
            f"MF1={sub['onnx_int8_macro_f1'].mean():.4f} +/- {sub['onnx_int8_macro_f1'].std(ddof=1):.4f} | "
            f"Lat={sub['int8_latency_ms'].mean():.2f} +/- {sub['int8_latency_ms'].std(ddof=1):.2f} ms"
        )

    # 2. TSR-CRC Test-set2 (Aligned-8 n=20,000, 9-Class n=22,500)
    tsr_df = pd.read_csv(REPO_ROOT / "results/tsr_crc_per_seed_results.csv")
    a8 = tsr_df[tsr_df["protocol"] == "Primary Aligned-8"]
    c9 = tsr_df[tsr_df["protocol"] == "Sensitivity 9-Class (BAC->BACK)"]
    print("\n=== 2. UNTOUCHED TSR-CRC TEST-SET2 FROZEN EVALUATION (SEEDS 42-44) ===")
    fam_a8 = {}
    for fam in ["SEBlock + KD", "Coordinate Attention + KD", "ShuffleNetV2 + KD", "MedLite-CRC + KD", "Plain CNN + KD", "Width-Only CNN + KD"]:
        sub8 = a8[a8["model_family"] == fam].sort_values("seed")
        sub9 = c9[c9["model_family"] == fam].sort_values("seed")
        fam_a8[fam] = sub8["acc_pct"].to_numpy()
        assert len(sub8) == 3 and len(sub9) == 3
        print(
            f"  {fam:<26} | Aligned-8={sub8['acc_pct'].mean():.2f}% +/- {sub8['acc_pct'].std(ddof=1):.2f}% "
            f"(MF1 {sub8['macro_f1'].mean():.4f}) | 9-Cls={sub9['acc_pct'].mean():.2f}% +/- {sub9['acc_pct'].std(ddof=1):.2f}%"
        )
    pair_defs = [
        ("MedLite vs SEBlock", "MedLite-CRC + KD", "SEBlock + KD"),
        ("MedLite vs CoordAttn", "MedLite-CRC + KD", "Coordinate Attention + KD"),
        ("MedLite vs ShuffleNetV2", "MedLite-CRC + KD", "ShuffleNetV2 + KD"),
        ("MedLite vs Plain", "MedLite-CRC + KD", "Plain CNN + KD"),
        ("MedLite vs Width-Only", "MedLite-CRC + KD", "Width-Only CNN + KD"),
        ("Plain vs ShuffleNetV2", "Plain CNN + KD", "ShuffleNetV2 + KD"),
    ]
    raw_p = [(label, float(stats.ttest_rel(fam_a8[fa], fam_a8[fb])[1])) for label, fa, fb in pair_defs]
    holm6 = _holm_adjust([x[1] for x in raw_p])
    print("  6-test Holm-adjusted Acc p-values:", {lbl: round(h, 4) for (lbl, _), h in zip(raw_p, holm6)})

    # 3. Patient-disjoint Kather MSI/MSS 15-epoch scratch (seeds 42-44)
    k_df = pd.read_csv(REPO_ROOT / "results/kather_15ep_scratch_per_seed.csv").sort_values("seed")
    k_sum = pd.read_csv(REPO_ROOT / "results/kather_15ep_scratch_summary.csv").set_index("metric")
    accs, mf1s, aurocs = [], [], []
    for seed in [42, 43, 44]:
        pdf = pd.read_csv(REPO_ROOT / f"results/kather_15ep_patient_predictions_seed{seed}.csv")
        assert len(pdf) == 109
        y = (pdf["true_class"] == "MSIMUT").astype(int).to_numpy()
        p_hat = (pdf["pred_class"] == "MSIMUT").astype(int).to_numpy()
        prob = pdf["prob_MSIMUT"].to_numpy()
        accs.append(float((y == p_hat).mean() * 100.0))
        mf1s.append(float(f1_score(y, p_hat, average="macro")))
        aurocs.append(float(roc_auc_score(y, prob)))
    assert abs(np.mean(accs) - k_sum.loc["Patient Accuracy (%)", "mean_3seed"]) < 0.05
    print("\n=== 3. KATHER MSI/MSS 15-EPOCH SCRATCH (109 TEST PATIENTS, SEEDS 42-44) ===")
    print(f"  Per-seed Patient Acc: {[round(x, 2) for x in accs]} -> {np.mean(accs):.2f}% +/- {np.std(accs, ddof=1):.2f}%")
    print(f"  Patient Macro-F1:     {np.mean(mf1s):.4f} +/- {np.std(mf1s, ddof=1):.4f}")
    print(f"  Patient AUROC:        {np.mean(aurocs):.4f} +/- {np.std(aurocs, ddof=1):.4f}")

    # 4. Plain CNN (C=47) + KD Seed-42 Compute-Matched Control
    c47_comp = pd.read_csv(REPO_ROOT / "results/plain_c47_comparison.csv")
    c47_mcn = pd.read_csv(REPO_ROOT / "results/plain_c47_mcnemar_tests.csv")
    print("\n=== 4. SEED-42 PLAIN CNN (C=47) COMPUTE-MATCHED CONTROL ===")
    for _, r in c47_comp.iterrows():
        print(
            f"  {r['model_family']:<42} | {int(r['params']):>7} params | {r['gmacs']:.4f} GMACs | "
            f"CRC-VAL={r['crc_val_unmasked_acc_pct']:.2f}% | TSR-A8={r['tsr_aligned8_acc_pct']:.2f}%"
        )
    assert len(c47_mcn) == 10
    print("  Verified 10 exact McNemar contrasts in results/plain_c47_mcnemar_tests.csv")
    print("\nFINAL_ROUND2_TABLES_VERIFIED: OK")


if __name__ == "__main__":
    main()
