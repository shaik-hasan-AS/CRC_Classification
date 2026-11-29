import json
import numpy as np
from scipy import stats

seeds = [42, 43, 44]
u_acc, u_f1, u_wf1, m_acc, m_f1 = [], [], [], [], []
print("=== Baseline CNN + MobileNetV2 KD (3 Seeds: 42, 43, 44; 60 epochs) ===")
for s in seeds:
    d = json.load(open(f"outputs/logs_kd_baseline_seed{s}/eval_summary.json"))
    u = d["unmasked"]
    m = d["masked_085"]
    u_acc.append(u["acc_pct"])
    u_f1.append(u["macro_f1"])
    u_wf1.append(u["weighted_f1"])
    m_acc.append(m["acc_pct"])
    m_f1.append(m["macro_f1"])
    ckpt = d["checkpoint"]
    print(f"  Seed {s} ({ckpt}):")
    print(f"    Unmasked  : Acc={u['acc_pct']:.2f}% | Macro-F1={u['macro_f1']:.4f} | Wtd-F1={u['weighted_f1']:.4f}")
    print(f"    Masked0.85: Acc={m['acc_pct']:.2f}% | Macro-F1={m['macro_f1']:.4f}")

print("\n=== 3-Seed Summary (Sample SD ddof=1, 95% t-CI df=2) ===")
for lbl, arr in [
    ("Baseline+KD Unmasked Acc (%)", u_acc),
    ("Baseline+KD Unmasked Macro-F1", u_f1),
    ("Baseline+KD Unmasked Wtd-F1", u_wf1),
    ("Baseline+KD Masked0.85 Acc (%)", m_acc),
    ("Baseline+KD Masked0.85 Macro-F1", m_f1),
]:
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    hw = float(stats.t.ppf(0.975, df=2) * sd / np.sqrt(3))
    print(f"  {lbl:32s}: {mu:.4f} ± {sd:.4f} (95% t-CI [{mu-hw:.4f}, {mu+hw:.4f}])")

med_kd = np.array([96.27, 96.44, 96.70])
med_kd_f1 = np.array([0.9494, 0.9537, 0.9579])
base_no_kd = np.array([93.76, 94.71, 93.69])

diffs_arch = med_kd - np.array(u_acc)
t_arch, p_arch = stats.ttest_rel(med_kd, u_acc)
print(f"\n  MedLite+KD (96.47 ± 0.22%) vs Baseline+KD ({np.mean(u_acc):.2f} ± {np.std(u_acc, ddof=1):.2f}%):")
print(f"    Per-seed diff (42/43/44): {diffs_arch.round(2).tolist()} pp -> mean={diffs_arch.mean():+.2f} pp ± {diffs_arch.std(ddof=1):.2f} pp | paired t={t_arch:.3f}, p={p_arch:.4f}")
print(f"  Baseline+KD vs Non-KD Baseline ({np.mean(base_no_kd):.2f} ± {np.std(base_no_kd, ddof=1):.2f}%): diff={np.mean(u_acc)-np.mean(base_no_kd):+.2f} pp")
