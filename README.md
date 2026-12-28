# MedLite-CRC: A Lightweight Attention-Free CNN for Cross-Cohort Colorectal Histopathology Tissue Classification

[![Parameters](https://img.shields.io/badge/Parameters-0.482M-blue.svg)](#architecture--key-findings)
[![ONNX INT8 Size](https://img.shields.io/badge/ONNX%20INT8%20Size-0.60MB-blue.svg)](#matched-runtime-onnx-benchmark-fp32--static-int8)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

**MedLite-CRC** is an attention-free convolutional neural network with **0.482M parameters** (**0.7259 GMACs / 1.4517 GFLOPs** at 224×224) designed for nine-class colorectal histopathology tissue classification under cross-site stain and scanner shifts. It pairs a 6-parameter learnable RGB stain adaptation layer (`LearnableStainNorm`) with a parallel depthwise-separable multi-scale branch (`3×3`, `5×5`, `7×7` kernels), depthwise residual blocks (`DWResBlock`), and knowledge distillation (KD) from a structurally aligned MobileNetV2 teacher.

Key revision-verified numbers on the cross-patient `CRC-VAL-HE-7K` external development/validation cohort (7,180 images, 50 patients):
- **Canonical Seed-42 KD (`ckpt_epoch058_acc0.9946.pt`, 60-epoch cap):** **96.27%** FP32 accuracy (`0.9494` Macro-F1); **96.20%** ONNX static INT8 accuracy (`0.9490` Macro-F1), **0.60 MB** INT8 ONNX size, **12.04 ± 0.34 ms** FP32 / **5.45 ± 0.16 ms** INT8 single-threaded CPU latency (**81.80 MiB** INT8 peak RSS on x86_64 CPU).
- **Controlled 3-Seed KD Mean (Strict 60-Epoch Protocol, Seeds 42, 43, 44):** **95.73% ± 0.61%** unmasked (`96.27%`, `95.07%`, `95.85%`; Macro-F1 `0.9437 ± 0.0085` (0.0084 CSV-rounded), Masked `0.85`: `95.73% ± 0.28%`), versus **95.71% ± 0.44%** for Width-Only CNN + KD (`0.481M` params), **95.66% ± 0.08%** for Baseline CNN + KD (`0.453M`), **95.26% ± 0.35%** for Coordinate Attention + KD (`0.488M`), and **95.19% ± 0.20%** for SEBlock + KD (`0.490M`). See [results/final60_ablation_summary.csv](results/final60_ablation_summary.csv).

> [!NOTE]
> `CRC-VAL-HE-7K` guided architectural ablations and model selection and is therefore reported as an **external development/validation cohort** rather than an untouched final test set.

---

## Architecture & Key Findings

1. **Compact Parameter Budget (`0.482M` params, `0.7259 GMACs` (`1.4517 GFLOPs`, `1 MAC = 2 FLOPs`)):**
   - `LearnableStainNorm` (6 parameters): per-channel affine RGB color adaptation at the network input.
   - `MultiScaleBranch`: parallel depthwise-separable `3×3`, `5×5`, and `7×7` branches fused via `1×1` pointwise convolution (`ReLU6`).
   - `DWResBlock × 3`: depthwise-separable residual blocks (`128 → 256` channels) without attention modules (SE and Coordinate Attention ablations did not improve OOD accuracy over the attention-free design).
2. **Controlled Multi-Seed KD Ablation (`60` Epochs, Seeds `42, 43, 44`):**
   - Under an identical `60`-epoch MobileNetV2 distillation protocol (`results/final60_ablation_summary.csv` & `results/final60_statistical_comparisons.csv`), the three attention-free student families—`MedLite-CRC + KD` (`95.73% ± 0.61%`), parameter-matched `Width-Only CNN + KD` (`0.481M`, `95.71% ± 0.44%`), and `Baseline CNN + KD` (`0.453M`, `95.66% ± 0.08%`)—had similar observed three-seed mean accuracies. No statistically significant difference was detected in the exploratory paired comparisons (`p = 0.876` vs. `Baseline CNN + KD` and `p = 0.970` vs. `Width-Only CNN + KD`, paired `df = 2` $t$-test; exploratory pooled tile-level McNemar `p = 0.551` and `p = 0.858`); these results do not establish statistical equivalence, nor were matched `60`-epoch non-KD baselines trained to isolate distillation causally. Both attention variants (`Coordinate Attention + KD`: `95.26% ± 0.35%`; `SEBlock + KD`: `95.19% ± 0.20%`) scored lower overall on `CRC-VAL-HE-7K` (exploratory pooled tile-level McNemar $p = 4.1\times 10^{-5}$ and $p = 2.8\times 10^{-6}$; seed-level paired $t$-test $p = 0.322$ and $p = 0.358$, non-significant).
3. **Footprint vs. Latency Trade-off (`x86_64` CPU ONNX Runtime 1.32.0):**
   - Because the `112×112` multi-scale branch requires `0.7259 GMACs` (`1.4517 GFLOPs`, `1 MAC = 2 FLOPs`), **MedLite-CRC is not the fastest model** on single-threaded CPU inference (`MobileNetV3-Small`, `ShuffleNetV2`, `MobileNetV2`, and `Baseline CNN + KD` have lower single-thread ONNX Runtime latency and lower INT8 RSS). Relative to the five historical CNN baselines, MedLite-CRC achieves the smallest INT8 disk footprint (**0.60 MB**) and parameter count (**0.482M**), and the highest seed-42 FP32 (**96.27%**) and INT8 (**96.20%**) accuracy across all eight ONNX-exported models (`81.80 MiB` INT8 peak RSS), whereas `Baseline CNN + KD` (`0.453M`, `0.55 MB` INT8 ONNX, `76.59 MiB` RSS) achieves `95.85%` INT8 accuracy at `2.72 ms` (`2.67 ms` isolated; `results/onnx_cpu_peak_memory.csv`).

---

## Matched-Runtime ONNX Benchmark (FP32 & Static INT8)

**Benchmark Environment & Methodology:**
Exported all 8 models to ONNX (`MedLite-CRC`, `Baseline CNN + KD`, `Width-Only CNN + KD`, plus the 5 historical baselines) (`opset 18`, `dynamo=True`) and quantized using **ONNX Runtime 1.32.0** static QDQ INT8 (`QInt8` weights, `QUInt8` activations), calibrated on **500 `NCT-CRC-HE-100K` training patches** (seed `42`, unmasked). Latency was measured on an **AMD Ryzen 7 7840HS** CPU (`CPUExecutionProvider`, `intra_op_num_threads=1`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, batch size `1`, `50` warmup + `500` timed runs). Accuracy was evaluated on all 7,180 unmasked `CRC-VAL-HE-7K` images. See [results/onnx_benchmark.csv](results/onnx_benchmark.csv).

| Model | Params (M) | FP32 Acc (7K) | FP32 Latency (ms) | FP32 ONNX Disk* | INT8 Acc (7K) | INT8 Macro-F1 | INT8 Latency (ms) | INT8 ONNX (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MedLite-CRC (KD Seed 42)** | **0.482** | **96.27%** | 12.04 ± 0.34 | 0.15 + 1.90 MB | **96.20%** | **0.9490** | 5.45 ± 0.16 | **0.60** |
| **ShuffleNetV2** | 1.263 | 95.08% | 3.27 ± 0.08 | 0.35 + 4.80 MB | 95.10% | 0.9353 | 2.18 ± 0.07 | 1.57 |
| **MobileNetV2** | 2.235 | 94.81% | 5.43 ± 0.08 | 0.28 + 8.50 MB | 94.90% | 0.9299 | 2.43 ± 0.05 | 2.41 |
| **EfficientNet-B0** | 4.019 | 94.81% | 9.65 ± 0.34 | 0.69 + 16.00 MB | 94.65% | 0.9276 | 7.66 ± 0.26 | 4.70 |
| **ResNet-50** | 23.526 | 94.33% | 58.13 ± 1.17 | 0.25 + 90.00 MB | 94.62% | 0.9171 | 16.96 ± 0.52 | 22.71 |
| **Baseline CNN + KD (Seed 42)** | **0.453** | 95.63% | 5.58 ± 0.15 | 0.12 + 1.72 MB | 95.85% | 0.9465 | 2.72 ± 0.07 | **0.55** |
| **Width-Only CNN + KD (Seed 42)** | 0.481 | 95.19% | 7.97 ± 0.29 | 0.12 + 1.82 MB | 95.36% | 0.9402 | 4.70 ± 0.24 | 0.58 |
| **Plain CNN (`C = 47`) + KD (Seed 42)\*\*** | 0.961 | 95.77% | 13.33 ± 0.19 | 0.12 + 3.65 MB | 95.96% | 0.9464 | 7.77 ± 0.21 | 1.04 |
| **MobileNetV3-Small** | 1.530 | 94.03% | **1.27 ± 0.07** | 0.33 + 5.90 MB | 92.92% | 0.9125 | **1.48 ± 0.10** | 1.84 |

*   *\*`torch.onnx.export(..., dynamo=True)` stores FP32 graph metadata (`.onnx`) alongside external weights (`.onnx.data`), whereas static QDQ INT8 embeds weights directly into a single `.onnx` file.*  
*\*\*Standalone identical-protocol ORT `1.32.0` session (`1` thread, batch size `1`, `500` NCT calibration patches; `86.98 MiB` INT8 peak RSS); exact INT8 size `1.040 MiB`. Across seeds `42–44`, QDQ INT8 averaged `95.82% ± 0.58%` (`5.60 ± 0.10 ms`, `0.604 MiB`) for `MedLite-CRC + KD`, `95.77% ± 0.16%` (`2.72 ± 0.02 ms`, `0.549 MiB`) for `Plain CNN (C = 32) + KD`, `95.55% ± 0.57%` (`2.79 ± 0.02 ms`, `0.553 MiB`) for `Cell B (+StainNorm)`, and `95.75% ± 0.23%` (`5.49 ± 0.07 ms`, `0.601 MiB`) for `Cell C (+MultiScale)` (`results/onnx_int8_3seed_results.csv`, `results/onnx_int8_cellB_3seed_results.csv`, `results/onnx_int8_cellC_3seed_results.csv`).*

---

## Foreground Masking Sensitivity (CRC-VAL-HE-7K)

Evaluated with `ForegroundMasking` (`mean(RGB / 255.0) > threshold`, replaced by `N(0.85, 0.05)` clipped to `[0, 1]` and quantized to `uint8` before normalization) across **10 noise seeds (`0–9`)**. See [results/masking_sensitivity.csv](results/masking_sensitivity.csv).

| Threshold | Avg Masked Pixels | MedLite-CRC KD (Seed 42) Mean ± SD [Min–Max] | EfficientNet-B0 Mean ± SD [Min–Max] |
| :---: | :---: | :---: | :---: |
| **0.80** | 29.43% | **94.03% ± 0.05%** [93.96%–94.11%] | **69.87% ± 0.09%** [69.76%–70.03%] |
| **0.85** | 23.14% | **95.99% ± 0.05%** [95.93%–96.07%] | **80.52% ± 0.08%** [80.36%–80.67%] |
| **0.90** | 17.16% | **96.45% ± 0.05%** [96.38%–96.55%] | **89.93% ± 0.08%** [89.75%–90.04%] |

---

## Controlled 60-Epoch 3-Seed KD Ablation (`CRC-VAL-HE-7K`, Seeds `42, 43, 44`)

All five families trained from scratch for `60` epochs with `AdamW` (`lr=0.001`), `MobileNetV2` KD (`T=3.0`, `alpha=0.4`), and identical preprocessing/augmentations. Reproducible without GPUs via `python scripts/recompute_final60_stats.py --from-paired`. See [results/final60_ablation_summary.csv](results/final60_ablation_summary.csv) and [results/final60_statistical_comparisons.csv](results/final60_statistical_comparisons.csv).

| Model Family | Params (M) | Seed 42 / 43 / 44 Acc | Unmasked Acc Mean ± SD | Unmasked Macro-F1 | Unmasked Wtd-F1 | Masked `0.85` Acc Mean ± SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MedLite-CRC + KD** | `0.482` | `96.27%` / `95.07%` / `95.85%` | **`95.73% ± 0.61%`** | **`0.9437 ± 0.0085` (0.0084 CSV-rounded)** | **`0.9574 ± 0.0062`** | `95.73% ± 0.28%` |
| **Width-Only CNN + KD** (`bc=33`) | `0.481` | `95.21%` / `95.85%` / `96.06%` | `95.71% ± 0.44%` | `0.9431 ± 0.0054` | `0.9572 ± 0.0043` | `95.83% ± 0.32%` |
| **Baseline CNN + KD** (`bc=32`) | `0.453` | `95.63%` / `95.75%` / `95.60%` | `95.66% ± 0.08%` | `0.9432 ± 0.0018` | `0.9567 ± 0.0009` | `95.69% ± 0.09%` |
| **Coordinate Attention + KD** | `0.488` | `95.08%` / `95.03%` / `95.67%` | `95.26% ± 0.35%` | `0.9353 ± 0.0042` | `0.9528 ± 0.0034` | `95.19% ± 0.18%` |
| **SEBlock + KD** | `0.490` | `95.11%` / `95.42%` / `95.04%` | `95.19% ± 0.20%` | `0.9368 ± 0.0024` | `0.9521 ± 0.0020` | `95.24% ± 0.20%` |

---

## Grouped-Split Downstream Transfer Results

Fine-tuned vs. trained from scratch under **slide- or case-grouped Train / Val / Test splits** (early stopping monitored strictly on the `Val` split, with final metrics measured once on the held-out `Test` split; these are **fine-tuning transfer** experiments, not zero-shot evaluation). See [results/grouped_transfer_results.csv](results/grouped_transfer_results.csv) and `configs/grouped_hgd_fixed.yaml`.

| Dataset | Classes | Split Strategy (Train / Val / Test) | Mode | Best Ep | Val Acc | Test Acc | Test Macro-F1 | Test Wtd-F1 | Gain (Acc / Macro-F1) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRC-5000** | 7 | Slide-grouped (`3,217 / 687 / 471`; 6/2/2 slides) | Scratch | 26 | 88.21% | 88.32% | 0.8895 | 0.8876 | — |
| | | | **Pretrained** | 10 | 89.96% | **91.51%** | **0.9284** | **0.9177** | **+3.19 pp / +0.0389** |
| **EBHI-SEG** | 6 | Case-prefix grouped (`1,530 / 347 / 351`; 296/27/31 cases) | Scratch | 23 | 46.40% | 47.58% FP32 (47.29% AMP) | 0.4319 / 0.4282 | 0.4876 | — |
| | | | **Pretrained** | 36 | 64.27% | **79.49%** | **0.7549** | **0.8157** | **+31.91 pp** (cluster CI [+22.71, +41.04], $p=0.0001$) |
| **CRC-HGD-v1** *(fixed)* | 5 | Case-ID grouped (`1,330 / 289 / 295`; 125/18/18 cases) | Scratch | 27 | — | 47.80% | 0.2334 | 0.4379 | — |
| | | | **Pretrained** | 21 | — | **54.92%** | **0.3071** | **0.5388** | **+7.12 pp** (cluster CI [$-$3.09, +17.30], $p=0.0844$ ns) |

---

## Multi-Cohort Benchmarks (STARC-9 & CRC-5000 Legacy Split)

Fixed-architecture runs (`15` epochs; checkpoint selected by internal 20% validation split of each training folder, then evaluated on the cohort holdout):
- **STARC-9 (54,000-tile official val split, trained on 63,000 sampled tiles):** MedLite-CRC (Standard) **99.79%**, MedLite-CRC (KD) **99.75%**, EfficientNet-B0 **99.68%**, ShuffleNetV2 **99.68%**, MobileNetV2 **99.63%**, ResNet-50 **99.60%**.
- **CRC-5000 (legacy 80/20 image-level 7-class split):** MedLite-CRC (KD) **93.94%**, MedLite-CRC (Standard) **92.00%**, EfficientNet-B0 **92.00%**, ResNet-50 **89.43%**, MobileNetV2 **89.00%**, ShuffleNetV2 **87.14%** (see grouped slide-disjoint split above for the leak-free comparison).
- **Kather MSI/MSS (official patient-disjoint split, $k=109$ test patients, $78{,}249$ test tiles):** Extending scratch training to 15 epochs across seeds `42, 43, 44` (locked split seed `42`) yields **`77.98% ± 1.59%`** patient-level accuracy (`79.82%`, `77.06%`, `77.06%`; Macro-F1 **`0.7258 ± 0.0192`**, Binary AUROC **`0.8058 ± 0.0139`**) and **`67.94% ± 1.21%`** separate patch-level FP32 accuracy (`67.05%–69.32%`), improving over the undertrained 3-epoch scratch baseline (`66.06%` patient / `63.85%` FP32 [`63.88%` AMP] patch; `+11.01 to +13.76 pp`, exact McNemar `p = 0.00260–0.02896`). Single-seed (`seed 42`) Pretrained runs reached `81.65%` patient accuracy (3-ep and 15-ep CE, `15-ep` AUROC `0.8578`; `p = 0.2266–0.8036`, not establishing statistical equivalence) and `83.49%` (30-ep focal, `p = 0.0391–0.3438`; 15-ep CE used `mixup=0.1` and `2` warmup epochs).

### Untouched External Validation (`TSR-CRC Test-set2`), Complete `2×2` Factorial, & `Plain CNN (C = 47)` Control

Frozen zero-shot ONNX Runtime FP32 evaluation across untouched `TSR-CRC Test-set2` (`Zenodo 4024676`, `48` Yunnan WSIs, zero SHA-256 / dHash overlap; `TCGA`-overlapping `Training-set-part1` excluded; `results/tsr_crc_per_seed_results.csv`):
- **Aligned-8 (`n = 20,000`, `NOR→NORM`, excluding empty-glass `BAC`, 3-seed mean ± SD):** `SEBlock + KD` **`78.85% ± 2.96%`** (`0.7651` MF1, 6-test Holm `p = 0.0324` vs. MedLite; joint 12-test Holm `p = 0.0647`), `Coordinate Attention + KD` **`78.36% ± 2.44%`**, `ShuffleNetV2 + KD` **`77.73% ± 1.53%`**, `MedLite-CRC + KD` `75.18% ± 2.71%`, `Plain CNN (C=32) + KD` `74.00% ± 2.21%`, `Width-Only (C=33) + KD` `73.40% ± 1.70%`.
- **Complete 12-Run Matched `2×2` Component Factorial (`CRC-VAL-HE-7K`, 60-ep `MobileNetV2 KD`, Seeds `42–44`; `results/factorial_ablation_final.csv`):**
  - `Cell A (Plain CNN C=32 + KD, OFF/OFF)`: `95.66% ± 0.08%` unmasked (`95.69% ± 0.09%` masked `0.85`; INT8 `95.77% ± 0.16%`, `2.72 ± 0.02 ms`).
  - `Cell B (+LearnableStainNorm, ON/OFF)`: `95.62% ± 0.37%` unmasked (`95.81% ± 0.13%` masked `0.85`; INT8 `95.55% ± 0.57%`, `2.79 ± 0.02 ms`).
  - `Cell C (+MultiScaleBranch, OFF/ON)`: `95.77% ± 0.38%` unmasked (`95.80% ± 0.52%` masked `0.85`; INT8 `95.75% ± 0.23%`, `5.49 ± 0.07 ms`).
  - `Cell D (Full MedLite-CRC, ON/ON)`: `95.73% ± 0.61%` unmasked (`95.73% ± 0.28%` masked `0.85`; INT8 `95.82% ± 0.58%`, `5.60 ± 0.10 ms`).
  - **Paired 3-Seed Effects (Unmasked):** StainNorm main effect `-0.0395 ± 0.5084 pp`, MultiScaleBranch main effect `+0.1091 ± 0.4923 pp`, Interaction `-0.0047 ± 0.4059 pp` (effects flip sign across seeds; `MultiScaleBranch` doubles GMACs `0.3493 → 0.7259` and CPU INT8 latency `2.72–2.79 → 5.49–5.60 ms` without consistent gain).
- **Compute-Matched `Plain CNN (C = 47) + KD` (Seed 42 Control; `960,830` params, `0.7165 GMACs` / `1.4331 GFLOPs`):** Cuts parameters by `49.8%` (`482,095` vs. `960,830`) and INT8 ONNX binary size by `41.9%` (`0.604` vs. `1.040 MiB`) in MedLite-CRC's favor while running faster on CPU INT8 (`5.45–5.70 ms` vs. `7.77 ms`). On accuracy, seed-42 MedLite leads unmasked `CRC-VAL-HE-7K` (`96.27%` vs. `95.77%`, patch-level McNemar `p = 0.0122`), matches under `0.85` masking (`95.95%` vs. `96.17%`, `p = 0.3097`), and trails `C = 47` on seed-42 `TSR-CRC` Aligned-8 (`72.14%` vs. `76.18%`, `p = 5.54e-78`; `results/plain_c47_comparison.csv`).
- **Blocked Candidate Cohort:** `Central Finland` (`Mendeley 37t2d6xmy2.1`, `2,770` tiles) returned HTTP 403 CDN anti-bot challenges (`n = 0` evaluated).

---

## Limitations

1. **Development vs. Final External Test Set:** `CRC-VAL-HE-7K` was used during architectural ablation and model selection, so it functions as an external development/validation cohort rather than a completely untouched final test cohort.
2. **Absence of Patient IDs in NCT-100K, CRC-VAL-HE-7K, & TSR-CRC:** Public Zenodo records strip patient/slide identifiers, so statistical intervals and McNemar tests on those three cohorts remain patch-level rather than patient- or slide-clustered inference.
3. **Matched Three-Seed vs. Single-Seed Baselines:** `ShuffleNetV2 + KD` (`94.49% ± 0.12%`; `Plain CNN + KD` `+1.17 pp, p=0.0092`, `MedLite-CRC + KD` `+1.23 pp, p=0.0616` ns) and all four `2×2` factorial cells (`Cells A–D`) have matched 3-seed coverage, whereas `Plain CNN (C = 47)` (`seed 42`), `MobileNetV2`, `EfficientNet-B0`, `ResNet-50`, `MobileNetV3-Small` (200-ep non-KD), and Table 22 Kather pretraining remain single-seed/single-checkpoint runs.
4. **Hardware Scope:** CPU latency and peak RSS (`81.80 MiB` INT8) were measured on an x86-64 laptop processor (AMD Ryzen 7 7840HS); direct execution on ARM/embedded edge boards (e.g., Raspberry Pi or Jetson) or direct power draw was not measured.
5. **Grouped-Split Class Coverage Constraints:** In `CRC-5000`, `BACK` patches exist only in two slides (`CRC-Prim-HE-06`, `CRC-Prim-HE-10`), so the `Val` slide split omits `BACK` while `Train` and `Test` retain all 7 classes. In `CRC-HGD-v1`, `Normal_Colon` contains only 2 case IDs (`01_Normal`, `02_Normal`), which are placed in `Train` and `Test`, leaving `Val` with 4 classes.
6. **Implementation Notes:** `train.py` triggers early stopping on validation accuracy (`val_acc`), and all `models/medlite_crc.py` blocks use `nn.ReLU6(inplace=True)` / `F.relu6` (including the `base_channels=48` wide variant).

---

## Quick Start & Replication

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full hardware/software versions, dataset instructions, calibration details, and split definitions.

```bash
git clone https://github.com/shaik-hasan-AS/CRC_Classification.git
cd CRC_Classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
```

Run the interactive replication console or non-interactive suite:
```bash
bash scripts/replicate_all.sh       # Interactive menu (tasks 1-21)
bash scripts/replicate_all.sh all   # Run all evaluation & benchmark tasks (1, 3-11, 14, 18-21)
```

Direct commands for the revision experiments:
- **Recompute 60-Epoch 3-Seed Tables & Statistical Tests (CPU, zero GPU/dataset needed):** `python scripts/recompute_final60_stats.py --from-paired`
- **Verify Complete 12-Run `2×2` Component Factorial, 3-Seed Cell B/C ONNX INT8, & `ShuffleNetV2 + KD` Contrasts (CPU, zero GPU/dataset needed):** `python scripts/recompute_round2_comparisons.py`
- **Verify Paired Case-Clustered Transfer CIs & Kather Patient-Level Results (CPU, zero GPU/dataset needed):** `python scripts/recompute_cluster_bootstrap.py`
- **Verify 3-Seed ONNX INT8, Untouched `TSR-CRC Test-set2`, 15-Ep Kather Scratch, & `C = 47` Tables (CPU, zero GPU/dataset needed):** `python scripts/recompute_final_round2_tables.py`
- **Run Frozen Untouched `TSR-CRC Test-set2` CPU Inference (requires `data/TSR-CRC-Test-set2`):** `python scripts/eval_tsr_crc_frozen.py`
- **Run 15-Ep Kather MSI/MSS Multi-Seed Scratch & `Plain CNN (C = 47)` Control:** `python scripts/run_kather_15ep_scratch.py --config configs/kather_scratch_15ep_seed42.yaml`, `python scripts/run_kather_multiseed.py --seeds 43 44`, `python scripts/run_plain_c47_control.py`, and `python scripts/eval_plain_c47_post.py`
- **Verify Frozen Final-60 `CRC-5000` & `STARC-9` External Metrics from Raw Predictions (CPU, zero GPU/dataset needed):** `python results/revision_eval_30min/verify_from_raw_predictions.py` (`CRC-5000`: `72.06% ± 0.96%`, `STARC-9` aligned 8-class: `57.00% ± 1.55%`)
- **Final 60-Epoch MedLite-CRC KD (Seeds 43 & 44):** `python scripts/run_medlite_final60.py`
- **Controlled KD Ablations, Complete `2×2` Factorial (`Cells B/C` Seeds `42–44`), & Matched `ShuffleNetV2 + KD`:** `python scripts/run_controlled_kd.py --configs configs/kd_seblock_seed*.yaml configs/kd_coord_seed*.yaml configs/kd_width_only_seed*.yaml configs/kd_shufflenetv2_seed*.yaml configs/kd_cellB_stainnorm_seed*.yaml configs/kd_cellC_multiscale_seed*.yaml`
- **ONNX Runtime FP32 & Static INT8 Benchmark (8 Models):** `python scripts/benchmark_onnx_int8.py --config configs/onnx_int8_benchmark.yaml --save_csv`
- **Masking Sensitivity Sweep:** `python scripts/evaluate_masking_sweep.py --config configs/masking_eval.yaml`
- **Grouped-Split Transfer Retraining (fixed HGD):** `python scripts/train_grouped_transfer.py --configs configs/grouped_crc5000.yaml configs/grouped_ebhi.yaml configs/grouped_hgd_fixed.yaml`
- **STARC-9 Deduplication Sensitivity:** `python scripts/eval_frozen_external.py --dataset starc9 --duplicate-pairs results/starc9_duplicate_pairs.csv --starc9-predictions results/starc9_per_image_predictions.csv.gz --dedup-output results/frozen_starc9_dedup_sensitivity.json`

---

## Repository Structure

```text
CRC_Classification/
├── README.md
├── REPRODUCIBILITY.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── assets/                 # Figures and visualization plots
├── configs/                # Training, ablation, masking, ONNX, and grouped-split YAMLs
├── data/                   # Dataset loaders and transforms (raw datasets excluded via .gitignore)
├── docs/                   # Ablation notes, experimental logbook, supplementary materials
├── models/                 # MedLite-CRC architecture and torchvision baseline wrappers
├── results/                # Machine-readable CSV/JSON summaries & paired prediction tables
│   ├── final60_ablation_summary.csv
│   ├── final60_ablation_runs.csv
│   ├── final60_per_class_family_means.csv
│   ├── final60_statistical_comparisons.csv
│   ├── final60_paired_predictions_unmasked.csv
│   ├── final60_paired_predictions_masked085.csv
│   ├── onnx_benchmark.csv
│   ├── onnx_cpu_peak_memory.csv
│   ├── onnx_int8_3seed_results.csv
│   ├── onnx_int8_cellB_3seed_results.csv
│   ├── onnx_int8_cellC_3seed_results.csv
│   ├── masking_sensitivity.csv
│   ├── component_ablation_results.csv
│   ├── component_ablation_stats.json
│   ├── factorial_ablation_final.csv
│   ├── matched_baseline_results.csv
│   ├── matched_baseline_stats.json
│   ├── tsr_crc_class_mapping.csv
│   ├── tsr_crc_per_seed_results.csv
│   ├── tsr_crc_summary_stats.json
│   ├── plain_c47_comparison.csv
│   ├── plain_c47_mcnemar_tests.csv
│   ├── plain_c47_onnx_benchmark.csv
│   ├── plain_c47_tsr_crc_results.csv
│   ├── grouped_transfer_results.csv
│   ├── paired_cluster_statistics.csv
│   ├── paired_cluster_statistics.json
│   ├── kather_patient_predictions.csv
│   ├── kather_15ep_scratch_per_seed.csv
│   ├── kather_15ep_scratch_summary.csv
│   ├── kather_15ep_paired_comparisons.csv
│   ├── kather_15ep_patient_predictions_seed42.csv
│   ├── kather_15ep_patient_predictions_seed43.csv
│   ├── kather_15ep_patient_predictions_seed44.csv
│   ├── kather_reconciliation.json
│   ├── grouped_predictions/    # Per-image grouped test predictions (EBHI-SEG, CRC-HGD-v1, CRC-5000)
│   ├── frozen_starc9_dedup_sensitivity.json
│   ├── starc9_duplicate_pairs.csv
│   └── revision_eval_30min/    # Frozen final-60 CRC-5000 & STARC-9 raw predictions & CPU verifier
├── scripts/                # Evaluation, ONNX quantization, grouped transfer, and replication scripts
├── utils/                  # Metrics, early stopping, Grad-CAM, and losses
├── evaluate.py
└── train.py
```

---

## License & Dataset Attribution

- **Code License:** Released under the [MIT License](LICENSE).
- **Dataset Attribution:** This repository uses only publicly available, de-identified datasets (not redistributed here):
  - **NCT-CRC-HE-100K & CRC-VAL-HE-7K:** Kather et al., *Zenodo 1214456* (2018) / *PLOS Medicine* (2019).
  - **STARC-9:** Subramanian et al., *NeurIPS Datasets and Benchmarks* (2025).
  - **CRC-5000:** Kather et al., *Scientific Reports* 6, 27988 (2016), *Zenodo 53169*.
  - **EBHI-SEG:** Shi et al., *Frontiers in Medicine* 10, 1114673 (2023).
  - **CRC-HGD-v1:** Amjadi et al., *Mendeley Data V4* (2026).
  - **Kather MSI/MSS:** Kather et al., *Nature Medicine* 25(7), 1054–1056 (2019).
  - **TSR-CRC Test-set2:** Zhao et al., *EBioMedicine* 61, 103054 (2020), *Zenodo 4024676*.
  - **Central Finland:** Petäinen et al., *PLOS ONE* 18(5), e0286270 (2023), *Mendeley 37t2d6xmy2.1*.

## Citation

```bibtex
@misc{hasan2026medlite,
  title={MedLite-CRC: A Lightweight Attention-Free CNN for Cross-Cohort Colorectal Histopathology Tissue Classification},
  author={Shaik Hasan A S},
  howpublished={\url{https://github.com/shaik-hasan-AS/CRC_Classification}},
  year={2026}
}
```
