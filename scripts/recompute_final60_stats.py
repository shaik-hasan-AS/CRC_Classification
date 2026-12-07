#!/usr/bin/env python3
"""
scripts/recompute_final60_stats.py

Reproducibly computes the canonical 60-epoch 3-seed (42, 43, 44) tables,
Mean ± SD (ddof=1), 95% t-CIs, per-class F1 summaries, paired per-image
prediction matrices, and statistical comparisons (paired t-tests across seeds
and paired McNemar tests on CRC-VAL-HE-7K) from saved eval_summary.json and
prediction CSV outputs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as t_dist
from sklearn.metrics import accuracy_score, classification_report, f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import CRC_CLASSES

SPECS = [
    ("MedLite-CRC + KD", 0.482, 482095, 42, "configs/kd_mobilenet_teacher.yaml", "outputs/logs_kd_mobilenet"),
    ("MedLite-CRC + KD", 0.482, 482095, 43, "configs/kd_mobilenet_seed43_final60.yaml", "outputs/logs_kd_mobilenet_seed43_final60"),
    ("MedLite-CRC + KD", 0.482, 482095, 44, "configs/kd_mobilenet_seed44_final60.yaml", "outputs/logs_kd_mobilenet_seed44_final60"),
    ("Width-Only CNN + KD", 0.481, 480588, 42, "configs/kd_width_only_seed42.yaml", "outputs/logs_kd_width_only_seed42"),
    ("Width-Only CNN + KD", 0.481, 480588, 43, "configs/kd_width_only_seed43.yaml", "outputs/logs_kd_width_only_seed43"),
    ("Width-Only CNN + KD", 0.481, 480588, 44, "configs/kd_width_only_seed44.yaml", "outputs/logs_kd_width_only_seed44"),
    ("Baseline CNN + KD", 0.453, 452585, 42, "configs/kd_baseline_seed42.yaml", "outputs/logs_kd_baseline_seed42"),
    ("Baseline CNN + KD", 0.453, 452585, 43, "configs/kd_baseline_seed43.yaml", "outputs/logs_kd_baseline_seed43"),
    ("Baseline CNN + KD", 0.453, 452585, 44, "configs/kd_baseline_seed44.yaml", "outputs/logs_kd_baseline_seed44"),
    ("Coordinate Attention + KD", 0.488, 488255, 42, "configs/kd_coord_seed42.yaml", "outputs/logs_kd_coord_seed42"),
    ("Coordinate Attention + KD", 0.488, 488255, 43, "configs/kd_coord_seed43.yaml", "outputs/logs_kd_coord_seed43"),
    ("Coordinate Attention + KD", 0.488, 488255, 44, "configs/kd_coord_seed44.yaml", "outputs/logs_kd_coord_seed44"),
    ("SEBlock + KD", 0.490, 490287, 42, "configs/kd_seblock_seed42.yaml", "outputs/logs_kd_seblock_seed42"),
    ("SEBlock + KD", 0.490, 490287, 43, "configs/kd_seblock_seed43.yaml", "outputs/logs_kd_seblock_seed43"),
    ("SEBlock + KD", 0.490, 490287, 44, "configs/kd_seblock_seed44.yaml", "outputs/logs_kd_seblock_seed44"),
]

FAMILY_ORDER = [
    "MedLite-CRC + KD",
    "Width-Only CNN + KD",
    "Baseline CNN + KD",
    "Coordinate Attention + KD",
    "SEBlock + KD",
]


def _slug(family: str, seed: int) -> str:
    return (
        family.lower()
        .replace("+", "")
        .replace("-", "_")
        .replace("  ", " ")
        .strip()
        .replace(" ", "_")
        + f"_s{seed}"
    )


def _mcnemar(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict:
    ca = p_a == y_true
    cb = p_b == y_true
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    n = b + c
    chi2 = ((abs(b - c) - 1) ** 2 / n) if n > 0 else 0.0
    p_exact = float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue) if n > 0 else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "discordant": n, "chi2_cc": round(chi2, 4), "p_exact": p_exact}


def _paired_t(vals_a: list, vals_b: list) -> dict:
    diffs = np.array(vals_a, dtype=np.float64) - np.array(vals_b, dtype=np.float64)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / np.sqrt(n)
    t_stat = mean_d / se_d if se_d > 0 else 0.0
    p_val = float(2.0 * t_dist.sf(abs(t_stat), df=n - 1)) if se_d > 0 else 1.0
    t_crit = float(t_dist.ppf(0.975, df=n - 1))
    return {
        "mean_diff": round(mean_d, 4),
        "sd_diff": round(sd_d, 4),
        "ci95_low": round(mean_d - t_crit * se_d, 4),
        "ci95_high": round(mean_d + t_crit * se_d, 4),
        "t_stat": round(t_stat, 4),
        "p_value": p_val,
    }


def main():
    p = argparse.ArgumentParser(description="Recompute final 60-epoch 3-seed tables and statistical tests")
    p.add_argument(
        "--from-paired",
        action="store_true",
        help="Compute metrics/tests directly from Git-tracked results/final60_paired_predictions_*.csv (zero outputs/ required)",
    )
    args = p.parse_args()

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    has_outputs = all((Path(s[5]) / "eval_summary.json").exists() for s in SPECS)
    use_paired = args.from_paired or not has_outputs

    run_rows = []
    per_class_rows = []

    if use_paired:
        paired_u = pd.read_csv(out_dir / "final60_paired_predictions_unmasked.csv")
        paired_m = pd.read_csv(out_dir / "final60_paired_predictions_masked085.csv")
        y_u = paired_u["true_label"].values
        y_m = paired_m["true_label"].values
        for family, params_m, params_exact, seed, cfg_path, _ in SPECS:
            col = _slug(family, seed)
            pu = paired_u[col].values
            pm = paired_m[col].values
            rep_u = classification_report(y_u, pu, labels=CRC_CLASSES, target_names=CRC_CLASSES, digits=5, output_dict=True)
            run_rows.append({
                "model_family": family,
                "params_m": params_m,
                "params_exact": params_exact,
                "seed": seed,
                "config_path": cfg_path,
                "checkpoint": "",
                "best_val_acc": None,
                "selected_epoch_0idx": None,
                "unmasked_acc_pct": round(accuracy_score(y_u, pu) * 100.0, 4),
                "unmasked_macro_f1": round(f1_score(y_u, pu, average="macro"), 5),
                "unmasked_weighted_f1": round(f1_score(y_u, pu, average="weighted"), 5),
                "masked085_acc_pct": round(accuracy_score(y_m, pm) * 100.0, 4),
                "masked085_macro_f1": round(f1_score(y_m, pm, average="macro"), 5),
                "masked085_weighted_f1": round(f1_score(y_m, pm, average="weighted"), 5),
                "duration_hours": None,
                "peak_gpu_allocated_mib": None,
            })
            for cls in CRC_CLASSES:
                pc_u = rep_u[cls]
                per_class_rows.append({
                    "model_family": family,
                    "seed": seed,
                    "class": cls,
                    "precision": round(float(pc_u["precision"]), 5),
                    "recall": round(float(pc_u["recall"]), 5),
                    "f1": round(float(pc_u["f1-score"]), 5),
                    "support": int(pc_u["support"]),
                })
    else:
        paired_u = None
        paired_m = None
        for family, params_m, params_exact, seed, cfg_path, log_dir_str in SPECS:
            ld = Path(log_dir_str)
            eval_p = ld / "eval_summary.json"
            ev = json.loads(eval_p.read_text())
            u = ev["unmasked"]
            mk = ev["masked_085"]

            meta_p = ld / "run_metadata.json"
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}

            pred_u_p = ld / f"crc_val_7k_preds_seed{seed}_unmasked.csv"
            pred_m_p = ld / f"crc_val_7k_preds_seed{seed}_masked085.csv"
            df_u = pd.read_csv(pred_u_p)
            df_m = pd.read_csv(pred_m_p)
            assert len(df_u) == 7180 and len(df_m) == 7180
            assert (df_u["filename"] == df_m["filename"]).all()
            assert (df_u["true_label"] == df_m["true_label"]).all()
            assert round(accuracy_score(df_u["true_label"], df_u["pred_label"]) * 100.0, 4) == u["acc_pct"]
            assert round(accuracy_score(df_m["true_label"], df_m["pred_label"]) * 100.0, 4) == mk["acc_pct"]

            col = _slug(family, seed)
            if paired_u is None:
                paired_u = df_u[["filename", "true_label"]].copy()
                paired_m = df_m[["filename", "true_label"]].copy()
            else:
                assert (paired_u["filename"] == df_u["filename"]).all()
                assert (paired_m["filename"] == df_m["filename"]).all()
            paired_u[col] = df_u["pred_label"].values
            paired_m[col] = df_m["pred_label"].values

            run_rows.append({
                "model_family": family,
                "params_m": params_m,
                "params_exact": params_exact,
                "seed": seed,
                "config_path": cfg_path,
                "checkpoint": ev["checkpoint"],
                "best_val_acc": ev.get("best_val_acc"),
                "selected_epoch_0idx": ev.get("selected_epoch_0idx"),
                "unmasked_acc_pct": u["acc_pct"],
                "unmasked_macro_f1": u["macro_f1"],
                "unmasked_weighted_f1": u["weighted_f1"],
                "masked085_acc_pct": mk["acc_pct"],
                "masked085_macro_f1": mk["macro_f1"],
                "masked085_weighted_f1": mk["weighted_f1"],
                "duration_hours": meta.get("duration_hours"),
                "peak_gpu_allocated_mib": meta.get("peak_gpu_allocated_mib"),
            })

            for cls in CRC_CLASSES:
                pc_u = u["per_class"][cls]
                per_class_rows.append({
                    "model_family": family,
                    "seed": seed,
                    "class": cls,
                    "precision": round(float(pc_u["precision"]), 5),
                    "recall": round(float(pc_u["recall"]), 5),
                    "f1": round(float(pc_u["f1-score"]), 5),
                    "support": int(pc_u["support"]),
                })

        paired_u.to_csv(out_dir / "final60_paired_predictions_unmasked.csv", index=False)
        paired_m.to_csv(out_dir / "final60_paired_predictions_masked085.csv", index=False)

    df_runs = pd.DataFrame(run_rows)
    if not use_paired:
        df_runs.to_csv(out_dir / "final60_ablation_runs.csv", index=False)

    df_pc = pd.DataFrame(per_class_rows)
    df_pc.to_csv(out_dir / "final60_per_class_runs.csv", index=False)
    piv = df_pc.groupby(["model_family", "class"])["f1"].agg(["mean", "std"]).reset_index()
    piv["f1_mean_sd"] = piv.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
    wide_pc = piv.pivot(index="class", columns="model_family", values="f1_mean_sd")[FAMILY_ORDER]
    wide_pc.to_csv(out_dir / "final60_per_class_family_means.csv")

    summary_rows = []
    t_crit = float(t_dist.ppf(0.975, df=2))
    for fam in FAMILY_ORDER:
        sub = df_runs[df_runs["model_family"] == fam].sort_values("seed")
        ua = sub["unmasked_acc_pct"].to_numpy()
        um = sub["unmasked_macro_f1"].to_numpy()
        uw = sub["unmasked_weighted_f1"].to_numpy()
        ma = sub["masked085_acc_pct"].to_numpy()
        mm = sub["masked085_macro_f1"].to_numpy()
        summary_rows.append({
            "model_family": fam,
            "params_m": float(sub["params_m"].iloc[0]),
            "seed42_acc": round(float(ua[0]), 2),
            "seed43_acc": round(float(ua[1]), 2),
            "seed44_acc": round(float(ua[2]), 2),
            "unmasked_acc_mean": round(float(ua.mean()), 4),
            "unmasked_acc_sd": round(float(ua.std(ddof=1)), 4),
            "unmasked_acc_ci95_low": round(float(ua.mean() - t_crit * ua.std(ddof=1) / np.sqrt(3)), 4),
            "unmasked_acc_ci95_high": round(float(ua.mean() + t_crit * ua.std(ddof=1) / np.sqrt(3)), 4),
            "unmasked_macro_f1_mean": round(float(um.mean()), 4),
            "unmasked_macro_f1_sd": round(float(um.std(ddof=1)), 4),
            "unmasked_weighted_f1_mean": round(float(uw.mean()), 4),
            "unmasked_weighted_f1_sd": round(float(uw.std(ddof=1)), 4),
            "masked085_acc_mean": round(float(ma.mean()), 4),
            "masked085_acc_sd": round(float(ma.std(ddof=1)), 4),
            "masked085_macro_f1_mean": round(float(mm.mean()), 4),
            "masked085_macro_f1_sd": round(float(mm.std(ddof=1)), 4),
        })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "final60_ablation_summary.csv", index=False)

    # Statistical comparisons: MedLite-CRC + KD vs every comparator
    med = df_runs[df_runs["model_family"] == "MedLite-CRC + KD"].sort_values("seed")
    y_true_1 = paired_u["true_label"].values
    y_pooled = np.concatenate([y_true_1, y_true_1, y_true_1])
    p_med_pooled = np.concatenate([paired_u[_slug("MedLite-CRC + KD", s)].values for s in (42, 43, 44)])

    stat_rows = []
    for comp in FAMILY_ORDER[1:]:
        sub = df_runs[df_runs["model_family"] == comp].sort_values("seed")
        pt_acc = _paired_t(med["unmasked_acc_pct"].tolist(), sub["unmasked_acc_pct"].tolist())
        pt_f1 = _paired_t(med["unmasked_macro_f1"].tolist(), sub["unmasked_macro_f1"].tolist())
        p_comp_pooled = np.concatenate([paired_u[_slug(comp, s)].values for s in (42, 43, 44)])
        mc_pooled = _mcnemar(y_pooled, p_med_pooled, p_comp_pooled)

        per_seed_mc = {}
        for s in (42, 43, 44):
            mc_s = _mcnemar(
                y_true_1,
                paired_u[_slug("MedLite-CRC + KD", s)].values,
                paired_u[_slug(comp, s)].values,
            )
            per_seed_mc[str(s)] = mc_s

        stat_rows.append({
            "comparison": f"MedLite-CRC + KD vs. {comp}",
            "acc_paired_diff_pp": pt_acc["mean_diff"],
            "acc_diff_sd_pp": pt_acc["sd_diff"],
            "acc_ci95_low": pt_acc["ci95_low"],
            "acc_ci95_high": pt_acc["ci95_high"],
            "acc_paired_t_df2": pt_acc["t_stat"],
            "acc_paired_t_p": round(pt_acc["p_value"], 6),
            "macro_f1_paired_diff": pt_f1["mean_diff"],
            "macro_f1_paired_t_p": round(pt_f1["p_value"], 6),
            "pooled_mcnemar_med_right_comp_wrong": mc_pooled["a_right_b_wrong"],
            "pooled_mcnemar_med_wrong_comp_right": mc_pooled["a_wrong_b_right"],
            "pooled_mcnemar_chi2": mc_pooled["chi2_cc"],
            "pooled_mcnemar_p_exact": mc_pooled["p_exact"],
            "seed42_mcnemar_b": per_seed_mc["42"]["a_right_b_wrong"],
            "seed42_mcnemar_c": per_seed_mc["42"]["a_wrong_b_right"],
            "seed42_mcnemar_p": per_seed_mc["42"]["p_exact"],
            "seed43_mcnemar_b": per_seed_mc["43"]["a_right_b_wrong"],
            "seed43_mcnemar_c": per_seed_mc["43"]["a_wrong_b_right"],
            "seed43_mcnemar_p": per_seed_mc["43"]["p_exact"],
            "seed44_mcnemar_b": per_seed_mc["44"]["a_right_b_wrong"],
            "seed44_mcnemar_c": per_seed_mc["44"]["a_wrong_b_right"],
            "seed44_mcnemar_p": per_seed_mc["44"]["p_exact"],
        })

    df_stat = pd.DataFrame(stat_rows)
    df_stat.to_csv(out_dir / "final60_statistical_comparisons.csv", index=False)
    (out_dir / "final60_statistical_comparisons.json").write_text(
        json.dumps({"summary": summary_rows, "comparisons": stat_rows}, indent=2)
    )

    print("=== FINAL 60-EPOCH SUMMARY ===")
    print(df_sum.to_string(index=False))
    print("\n=== STATISTICAL COMPARISONS (MedLite-CRC + KD vs Comparators) ===")
    print(df_stat[["comparison", "acc_paired_diff_pp", "acc_diff_sd_pp", "acc_paired_t_df2", "acc_paired_t_p", "pooled_mcnemar_med_right_comp_wrong", "pooled_mcnemar_med_wrong_comp_right", "pooled_mcnemar_p_exact"]].to_string(index=False))
    print("\n=== PER-CLASS F1 (MEAN ± SD) ===")
    print(wide_pc.to_string())


if __name__ == "__main__":
    main()
