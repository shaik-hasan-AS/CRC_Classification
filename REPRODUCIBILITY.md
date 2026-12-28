# Reproducibility Guide (IEEE Access Revision)

This document records the exact software/hardware environments, dataset preparations, configurations, random seeds, calibration procedures, and grouped-split definitions for both the **original manuscript experiments** and the **IEEE Access revision experiments**.

---

## 1. Hardware & Software Environments

All experiments were executed on the same Linux workstation (`hasan-LOQ-15APH8`, GPU UUID `GPU-900ac193-48e2-4eb0-76f7-170a9a758dab`), with an NVIDIA driver patch update between the initial submission and the revision experiments.

### A. Earlier Manuscript Experiments (May – October 2026)
- **OS:** Ubuntu Linux (`x86_64`, Linux kernels `7.0.0-27` / `7.0.0-31` / `7.0.0-34`)
- **Python:** `3.14.4`
- **PyTorch:** `2.12.0+cu130`
- **TorchVision:** `0.27.0+cu130`
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM)
- **NVIDIA Driver:** `595.91.07` (reported at Oct 2 submission, commit `008b7fcd875ae62eb4f90ecb5d978273e08dba8a`)
- **CPU:** AMD Ryzen 7 7840HS (8 cores, 16 threads)
- **Key historical commits:**
  - Seed-42 KD training (Jul 11, 2026): `248a7018e9c8d0a480c68bd05ce02c26a07423a2`
  - Seeds 43 & 44 KD training (Sep 21–22, 2026): `e097567d1d1380f00496dbe0a67813582b004282`
  - Oct 2 manuscript figures snapshot: `008b7fcd875ae62eb4f90ecb5d978273e08dba8a`
  - Oct 4 multi-seed ablation runs: `91cf9ec2cf74ac81e42f915d40e6a679d231cfb7`

### B. IEEE Access Revision Experiments (November – December 2026)
- **Python:** `3.14.4`
- **PyTorch:** `2.12.0+cu130`
- **TorchVision:** `0.27.0+cu130`
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM)
- **NVIDIA Driver:** `595.99.02` (Batches 1–6 / `v1`) and `595.112.07` (C=47 audit/run & Cells B/C factorial completions)
- **CPU:** AMD Ryzen 7 7840HS (8 cores, 16 threads)
- **ONNX Runtime:** `1.32.0` (`onnx 1.23.2`, `onnxscript 0.7.2`)

---

## 2. Dataset Preparation

Datasets are **not** tracked in Git (`data/*/` is excluded in `.gitignore`).

1. **NCT-CRC-HE-100K, CRC-VAL-HE-7K, NCT-CRC-HE-100K-NONORM, and CRC-5000:**
   ```bash
   python scripts/download_data.py
   python scripts/prepare_crc5000.py
   python scripts/split_crc5000.py
   ```
   - `NCT-CRC-HE-100K` (100,000 patches, 9 classes, 224×224) is partitioned in `data/dataset.py` via `torch.utils.data.random_split` (80,000 train / 20,000 in-distribution validation, seed `42`). Because this split is patch-level, patches from the same patient may appear in both subsets.
   - `CRC-VAL-HE-7K` (7,180 patches, 9 classes, 50 patients from the DACHS cohort) serves as the cross-patient external development/validation cohort (used for ablation and model selection, not an untouched final test set).
   - `CRC-5000` (5,000 tiles, 150×150) is mapped to 7 overlapping classes (`ADI`, `BACK`, `DEB`, `LYM`, `NORM`, `STR`, `TUM`; 4,375 tiles total, excluding `03_COMPLEX`) via `scripts/prepare_crc5000.py`.

2. **STARC-9:**
   Download from the official STARC-9 release (`Subramanian et al., NeurIPS 2025`), then run:
   ```bash
   python scripts/prepare_starc9.py
   python scripts/subset_starc9.py
   ```
   This samples 7,000 training tiles per class (63,000 total, seed `42`) into `data/STARC-9-10percent/train` and links all 54,000 validation tiles into `data/STARC-9-10percent/val`.

3. **Downstream Transfer Cohorts:**
   - **EBHI-SEG** (`Shi et al., 2023`): Place in `data/EBHI-SEG/<Class>/image/*.png` (2,228 biopsy images across 6 classes; segmentation `label/` masks are filtered out automatically).
   - **CRC-HGD-v1** (`Amjadi et al., 2026`): Place in `data/CRC-HGD-v1/<Class>/**/*.jpg` (1,914 images across 5 classes).
   - **Kather MSI/MSS** (`Kather et al., 2019`): Place official `train/` and `test/` folders in `data/Kather_MSI_MSS/` (139,143 patches, 2 classes).

---

## 3. Training & Evaluation Protocols, Seeds, and Checkpoints

- **Checkpoint Selection & Early Stopping (`train.py`, `utils/metrics.py`):**
  All training loops save top-`k` checkpoints (`save_top_k: 3`) and trigger early stopping using **validation accuracy (`val_acc`, `min_delta=1e-4`)** on the internal validation split—never validation loss and never `CRC-VAL-HE-7K`.
- **Canonical Seed-42 KD Model:**
  - Config: `configs/kd_mobilenet_teacher.yaml` (`epochs: 60`, `batch_size: 64`, `AdamW`, `lr: 0.001`, `warmup_epochs: 3`, `early_stopping_patience: 15`, `kd_temperature: 3.0`, `kd_alpha: 0.4`, teacher `outputs/checkpoints_mobilenetv2/ckpt_epoch057_acc0.9918.pt`, `use_foreground_masking: true` during training).
  - Checkpoint: `outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt` (99.46% NCT-100K val; **96.27%** unmasked on `CRC-VAL-HE-7K`).
- **3-Seed KD Runs (Canonical 60-Epoch Protocol — Seeds 42, 43, 44):**
  - All five controlled 3-seed KD families share the identical **60-epoch** budget, `MobileNetV2` teacher (`ckpt_epoch057_acc0.9918.pt`, `T=3.0`, `alpha=0.4`), `AdamW` (`lr: 0.001`, `warmup_epochs: 3`, `patience: 15`), and `NCT-CRC-HE-100K` preprocessing/augmentation:
    - **MedLite-CRC + KD (`0.482M`, `482,095` params):** `configs/kd_mobilenet_teacher.yaml` (`42`), `configs/kd_mobilenet_seed43_final60.yaml` (`43`), `configs/kd_mobilenet_seed44_final60.yaml` (`44`) → Unmasked Mean **`95.73% ± 0.61%`** (`96.27%`, `95.07%`, `95.85%`; Macro-F1 `0.9437 ± 0.0085` (`0.0084` CSV-rounded)); Masked `0.85` Mean **`95.73% ± 0.28%`**. *(Note: Earlier Sep 21–22 200-epoch `200`-cap runs early-stopped at epochs 116/122 with `96.44%`/`96.70%`; the 60-epoch runs replace them for strict epoch-budget parity.)*
    - **Width-Only CNN + KD (`0.481M`, `480,588` params, `base_channels: 33`):** `configs/kd_width_only_seed{42,43,44}.yaml` (`use_stain_norm: false`, `use_multiscale: false`, `attention_type: none`) → Unmasked Mean **`95.71% ± 0.44%`** (`95.21%`, `95.85%`, `96.06%`).
    - **Baseline CNN + KD (`0.453M`, `452,585` params, `base_channels: 32`):** `configs/kd_baseline_seed{42,43,44}.yaml` → Unmasked Mean **`95.66% ± 0.08%`** (`95.63%`, `95.75%`, `95.60%`).
    - **Coordinate Attention + KD (`0.488M`, `488,255` params):** `configs/kd_coord_seed{42,43,44}.yaml` (`attention_type: coord`) → Unmasked Mean **`95.26% ± 0.35%`** (`95.08%`, `95.03%`, `95.67%`).
    - **SEBlock + KD (`0.490M`, `490,287` params):** `configs/kd_seblock_seed{42,43,44}.yaml` (`use_se_block: true`, `attention_type: se`) → Unmasked Mean **`95.19% ± 0.20%`** (`95.11%`, `95.42%`, `95.04%`).
  - Recompute all 60-epoch tables, per-class metrics, and statistical tests on CPU directly from the Git-tracked paired prediction CSVs (`results/final60_paired_predictions_*.csv`) without GPUs or raw datasets:
    ```bash
    python scripts/recompute_final60_stats.py --from-paired
    ```
  - Re-run training from scratch:
    ```bash
    python scripts/run_medlite_final60.py
    python scripts/run_controlled_kd.py --configs configs/kd_baseline_seed*.yaml configs/kd_width_only_seed*.yaml configs/kd_seblock_seed*.yaml configs/kd_coord_seed*.yaml
    ```
- **Single-Seed Baselines (`seed: 42`):**
  - Configs: `configs/baseline_mobilenetv2.yaml`, `configs/baseline_efficientnetb0.yaml`, `configs/baseline_shufflenetv2.yaml`, `configs/baseline_resnet50.yaml`, `configs/baseline_mobilenetv3small.yaml`.
  - Note on test-time masking: Baselines were trained/evaluated in May 2026 prior to `ForegroundMasking` (`commit fe726c5`, July 12). When evaluating with `evaluate.py`, pass `configs/config.yaml` (`use_foreground_masking: false`) so `data/transforms.py`'s `aug.get("use_foreground_masking", True)` default does not inadvertently apply masking.
- **Architectural & Attention Ablations (`seed: 42`):**
  - Configs: `configs/ablation/config_1_baseline.yaml` through `config_5_coord.yaml` (`Adam`, `lr: 0.001`, `warmup_epochs: 2`, `patience: 20`, `epochs: 200`).
  - Note on Wide Variant (`MedLite-CRC-v2`, `base_channels: 48`, `1.084M` params): Although YAML descriptions and prior docs referenced SiLU/Swish, all `models/medlite_crc.py` commits in Git history instantiate `nn.ReLU6(inplace=True)` / `F.relu6`.
- **STARC-9 & CRC-5000 Fixed-Architecture Runs:**
  - Trained for `15` epochs (`early_stopping_patience: 20`), selecting the best checkpoint (`save_top_k: 3`) by internal 20% validation accuracy on the training split before evaluating on the held-out `STARC-9-10percent/val` (54,000 tiles) or `CRC-5000/val` (875 tiles) split.

---

## 4. Matched-Runtime ONNX Export & Static INT8 Calibration

- **Config:** `configs/onnx_int8_benchmark.yaml`
- **Command:**
  ```bash
  python scripts/benchmark_onnx_int8.py --config configs/onnx_int8_benchmark.yaml --save_csv
  ```
- **Procedure:**
  1. Export each FP32 PyTorch checkpoint to ONNX (`opset_version=18`, `do_constant_folding=True`, `dynamo=True`, input `(1, 3, 224, 224)`).
  2. Sample **500 calibration patches** (`calib_seed=42`) from the 80,000-image `NCT-CRC-HE-100K` training split (resized to 224×224, CRC normalization, no foreground masking).
  3. Quantize with ONNX Runtime `1.32.0` `quantize_static` using QDQ format (`QuantType.QInt8` weights, `QuantType.QUInt8` activations).
  4. Benchmark both FP32 and INT8 ONNX models on AMD Ryzen 7 7840HS (`CPUExecutionProvider`, `intra_op_num_threads=1`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, batch size `1`, `50` warmup + `500` timed iterations).
  5. Evaluate all 7,180 unmasked `CRC-VAL-HE-7K` images through both FP32 and INT8 ONNX sessions.

---

## 5. Foreground Masking Sensitivity Sweep

- **Config:** `configs/masking_eval.yaml`
- **Command:**
  ```bash
  python scripts/evaluate_masking_sweep.py --config configs/masking_eval.yaml --save_csv
  ```
- Applies `ForegroundMasking` (`brightness = mean(RGB / 255.0) > threshold`, replaced by `N(0.85, 0.05)` clipped to `[0, 1]` and quantized to `uint8` **before** channel normalization) across thresholds `0.80`, `0.85`, and `0.90` and 10 noise seeds (`0..9`) on `CRC-VAL-HE-7K`.

---

## 6. Grouped-Split Definitions (Downstream Transfer)

- **Configs:** `configs/grouped_crc5000.yaml`, `configs/grouped_ebhi.yaml`, `configs/grouped_hgd_fixed.yaml`
- **Command:**
  ```bash
  python scripts/train_grouped_transfer.py \
      --configs configs/grouped_crc5000.yaml configs/grouped_ebhi.yaml configs/grouped_hgd_fixed.yaml \
      --save_csv
  ```
- **Group partitioning (zero group overlap between Train, Val, and Test; early stopping on Val only):**
  1. **CRC-5000 (7 classes, 4,375 images):** Grouped by base slide ID (`CRC-Prim-HE-01`..`10`, keeping `01b` with `01` and `10c` with `10`).
     - Train (6 slides: `01, 03, 04, 05, 06, 08`): 3,217 images (all 7 classes).
     - Val (2 slides: `02, 07`): 687 images (6 classes; `BACK` appears only on slides `06` and `10`).
     - Test (2 slides: `09, 10`): 471 images (all 7 classes).
  2. **EBHI-SEG (6 classes, 2,228 biopsy `image/` PNGs):** Grouped by case-ID filename prefix (e.g., `GT2001837`, case-insensitive) via greedy stratified group splitting (`70/15/15`, seed `42`).
     - Train: 1,530 images (296 prefixes) | Val: 347 images (27 prefixes) | Test: 351 images (31 prefixes); all 6 classes present in all three splits.
  3. **CRC-HGD-v1 (5 classes, 1,914 images, fixed regex `r"CRC_G\d+__?(\d+)_"`):** Case/slide-grouped by `CASE_<ID>`, `MIXED_M1`..`M7`, and `NORM_01`/`02`.
     - Train: 1,330 images (125 groups) | Val: 289 images (18 groups) | Test: 295 images (18 groups); Scratch `47.80%` vs. Pretrained `54.92%` (`+7.12 pp`, paired cluster 95% CI `[-3.09, +17.30] pp`, cluster sign-flip `p=0.0844` inconclusive; exploratory tile McNemar `p=0.0375`).

---

## 7. STARC-9 Deduplication Sensitivity & x86_64 CPU Peak RSS

- **STARC-9 Duplicate Sensitivity (`results/frozen_starc9_dedup_sensitivity.json`):**
  - Identified 89 disjoint SHA-1 & dHash duplicate pairs (`13` cross-cohort, `76` within-cohort; `results/starc9_duplicate_pairs.csv`). Re-evaluating `82,430` deduplicated aligned images (down from `82,500`) preserves all 11 model rankings with max accuracy delta `0.03 pp`.
- **x86_64 CPU Peak RSS (`results/onnx_cpu_peak_memory.csv`):**
  - Measured in isolated single-threaded ONNX Runtime `1.32.0` subprocesses (`AMD Ryzen 7 7840HS`, `batch_size=1`): `MedLite-CRC (KD Seed 42)` uses `81.80 MiB` peak RSS (`INT8`) / `114.36 MiB` (`FP32`).

---

## 8. Frozen Final-60 External Validation (`CRC-5000` & `STARC-9`, Seeds `42, 43, 44`)

Evaluates the frozen 60-epoch `NCT-100K`-trained `MedLite-CRC + KD` checkpoints directly on `CRC-5000` (`4,375` mapped 7-class images) and `STARC-9` (`82,500` aligned 8-class / `82,430` deduplicated images) without cohort retraining:
- **Re-run GPU inference:** `python results/revision_eval_30min/eval_final60_frozen.py`
- **Verify metrics on CPU from bundled raw `.csv.gz` predictions:**
  ```bash
  python results/revision_eval_30min/verify_from_raw_predictions.py
  ```
  - **CRC-5000 (`resize_224`, `n=4,375`):** `72.06% ± 0.96%` Acc (`Macro-F1 0.6844 ± 0.0135`)
  - **STARC-9 aligned 8-class (`n=82,500`):** `57.00% ± 1.55%` Acc (`Macro-F1 0.5535 ± 0.0202`; deduplicated `82,430`: `56.98% ± 1.54%`)

---

## 9. Complete 12-Run `2×2` Component Factorial, 3-Seed `ShuffleNetV2 + KD`, & Cluster Bootstrap

- **Complete `2×2` Component Factorial (`configs/kd_cellB_stainnorm_seed{42,43,44}.yaml`, `configs/kd_cellC_multiscale_seed{42,43,44}.yaml`; `results/factorial_ablation_final.csv`):**
  - Evaluates all 4 factorial cells across all 3 matched seeds (`42, 43, 44`; 12 runs total) under the identical `60`-epoch `MobileNetV2` KD protocol (`AdamW lr=1e-3`, `T=3.0`, `alpha=0.4`, `ForegroundMasking(0.85)`):
    - `Cell A (Plain CNN C=32 + KD)`: `95.66% ± 0.08%` unmasked / `95.69% ± 0.09%` masked `0.85`
    - `Cell B (+LearnableStainNorm only)`: `95.62% ± 0.37%` (`95.40%`, `95.42%`, `96.04%`) unmasked / `95.81% ± 0.13%` masked `0.85`
    - `Cell C (+MultiScaleBranch only)`: `95.77% ± 0.38%` (`96.11%`, `95.84%`, `95.36%`) unmasked / `95.80% ± 0.52%` masked `0.85`
    - `Cell D (Full MedLite-CRC + KD)`: `95.73% ± 0.61%` (`96.27%`, `95.07%`, `95.85%`) unmasked / `95.73% ± 0.28%` masked `0.85`
  - Paired 3-seed unmasked effects: `StainNorm` main effect `-0.0395 ± 0.5084 pp` (`+0.00006 ± 0.00771` MF1), `MultiScaleBranch` main effect `+0.1091 ± 0.4923 pp` (`+0.00052 ± 0.00487` MF1), Interaction `-0.0047 ± 0.4059 pp` (`+0.00030 ± 0.00651` MF1); masked `0.85`: `+0.0232 ± 0.3420`, `+0.0186 ± 0.2948`, `-0.1857 ± 0.3790 pp`.
- **Matched 3-Seed `ShuffleNetV2 + KD` (`configs/kd_shufflenetv2_seed{42,43,44}.yaml`):**
  - Sequential `60`-epoch `MobileNetV2` distillation across seeds `42, 43, 44` (`94.47%`, `94.39%`, `94.62%` → `94.49% ± 0.12%` unmasked).
- **Verify All Round 2 Factorial Effects, ONNX Cell B/C Means, & Paired Case-Clustered Transfer Bootstrap on CPU (zero GPU / zero dataset needed):**
  ```bash
  python scripts/recompute_round2_comparisons.py
  python scripts/recompute_cluster_bootstrap.py
  ```
  Recomputes the seed-42 contrasts (`results/component_ablation_results.csv`), the complete 12-run `2×2` factorial main/interaction effects (`results/factorial_ablation_final.csv`), 3-seed Cell B & Cell C ONNX INT8 means (`results/onnx_int8_cellB_3seed_results.csv`, `results/onnx_int8_cellC_3seed_results.csv`), the exploratory `df=2` paired tests (`results/matched_baseline_results.csv`), `B=10,000` paired case-clustered bootstrap CIs (`EBHI-SEG`, `CRC-HGD-v1`, descriptive `CRC-5000`), and official `k=109` patient-disjoint `Kather MSI/MSS` metrics.

---

## 10. Round 2 Compute-Matched Control (`C = 47`), 3-Seed ONNX INT8, Untouched `TSR-CRC Test-set2`, & 15-Epoch Kather Scratch

- **Verify All Additional Round 2 Tables on CPU (zero GPU / zero dataset needed):**
  ```bash
  python scripts/recompute_final_round2_tables.py
  ```
- **3-Seed QDQ INT8 ONNX (`scripts/eval_onnx_int8_3seed.py`, `results/onnx_int8_3seed_results.csv`, `results/onnx_int8_cellB_3seed_results.csv`, `results/onnx_int8_cellC_3seed_results.csv`):**
  - Re-exports and quantizes seeds `42, 43, 44` across all four factorial cells under the identical single-threaded Ryzen 7 7840HS ORT `1.32.0` QDQ protocol: `Cell A / Plain C=32 + KD` (`95.77% ± 0.16%`, `2.72 ± 0.02 ms`, `0.549 MiB`), `Cell B (+StainNorm)` (`95.55% ± 0.57%`, `2.79 ± 0.02 ms`, `0.553 MiB`), `Cell C (+MultiScale)` (`95.75% ± 0.23%`, `5.49 ± 0.07 ms`, `0.601 MiB`), and `Cell D / MedLite-CRC + KD` (`95.82% ± 0.58%`, `5.60 ± 0.10 ms`, `0.604 MiB`).
- **Frozen Zero-Shot Untouched `TSR-CRC Test-set2` (`scripts/eval_tsr_crc_frozen.py`, `results/tsr_crc_per_seed_results.csv`):**
  - Evaluates `data/TSR-CRC-Test-set2` (`20,000` Aligned-8 tiles excluding `BAC`, `22,500` 9-class sensitivity) on CPU using the 60-epoch `NCT-100K` checkpoints (`SEBlock + KD`: `78.85% ± 2.96%`, `Coordinate Attention + KD`: `78.36% ± 2.44%`, `ShuffleNetV2 + KD`: `77.73% ± 1.53%`, `MedLite-CRC + KD`: `75.18% ± 2.71%`, `Plain CNN C=32 + KD`: `74.00% ± 2.21%`, `Width-Only C=33 + KD`: `73.40% ± 1.70%`).
- **15-Epoch Patient-Disjoint Kather MSI/MSS Scratch (`configs/kather_scratch_15ep_seed{42,43,44}.yaml`, `scripts/run_kather_15ep_scratch.py`, `scripts/run_kather_multiseed.py`):**
  - Locks internal 80/20 split to `split_seed: 42` (`SHA-256 b5774f2b...`) while sweeping training seeds `42, 43, 44` (`77.98% ± 1.59%` patient accuracy across `k=109` test patients; `results/kather_15ep_patient_predictions_seed{42,43,44}.csv`).
- **Seed-42 Compute-Matched `Plain CNN (C = 47) + KD` Control (`configs/kd_plain_c47_seed42.yaml`, `scripts/run_plain_c47_control.py`, `scripts/eval_plain_c47_post.py`):**
  - `base_channels=47`, `960,830` params, `0.716545` GMACs (`1.433091` GFLOPs) under identical 60-epoch `MobileNetV2` KD (`95.77%` unmasked / `96.17%` masked-0.85 on `CRC-VAL-HE-7K`; `76.18%` Aligned-8 on `TSR-CRC Test-set2`; `7.77 ms` / `1.040 MiB` ONNX QDQ INT8).
