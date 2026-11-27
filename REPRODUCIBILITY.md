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

### B. IEEE Access Revision Experiments (November 2026 / Tag `ieee-access-revision-v1`)
- **Python:** `3.14.4`
- **PyTorch:** `2.12.0+cu130`
- **TorchVision:** `0.27.0+cu130`
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM)
- **NVIDIA Driver:** `595.99.02`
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
- **3-Seed KD Runs (Seeds 42, 43, 44):**
  - **Seed 42** used the original `60`-epoch cap (`configs/kd_mobilenet_teacher.yaml`), reaching `96.27%`.
  - **Seeds 43 & 44** (Sep 21–22, 2026) used the same config with `epochs: 200` and early stopping (`patience=15`), stopping at **epoch 116** (seed 43, best checkpoint epoch 100, `96.44%`) and **epoch 122** (seed 44, best checkpoint epoch 106, `96.70%`). Three-seed mean: **96.47% ± 0.22%** (Macro-F1: **0.9537 ± 0.0053**).
- **Distilled Baseline CNN (Revision Experiment, Single Seed 42):**
  - Config: `configs/kd_baseline_seed42.yaml` (`use_stain_norm: false`, `use_multiscale: false`, `0.453M` params, `epochs: 60`, `seed: 42`, MobileNetV2 teacher).
  - Command:
    ```bash
    python train.py --config configs/kd_baseline_seed42.yaml
    python evaluate.py --config configs/config.yaml --checkpoint outputs/checkpoints_kd_baseline_seed42/ckpt_epoch056_acc0.9935.pt
    ```
  - Result: `99.35%` NCT-100K val, **95.63%** unmasked (`0.9435` Macro-F1) and **95.77%** masked at threshold `0.85` (`0.9473` Macro-F1) on `CRC-VAL-HE-7K`.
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

- **Configs:** `configs/grouped_crc5000.yaml`, `configs/grouped_ebhi.yaml`, `configs/grouped_hgd.yaml`
- **Command:**
  ```bash
  python scripts/train_grouped_transfer.py \
      --configs configs/grouped_crc5000.yaml configs/grouped_ebhi.yaml configs/grouped_hgd.yaml \
      --save_csv
  ```
- **Group partitioning (zero group overlap between Train, Val, and Test; early stopping on Val only):**
  1. **CRC-5000 (7 classes, 4,375 images):** Grouped by base slide ID (`CRC-Prim-HE-01`..`10`, keeping `01b` with `01` and `10c` with `10`).
     - Train (6 slides: `01, 03, 04, 05, 06, 08`): 3,217 images (all 7 classes).
     - Val (2 slides: `02, 07`): 687 images (6 classes; `BACK` appears only on slides `06` and `10`).
     - Test (2 slides: `09, 10`): 471 images (all 7 classes).
  2. **EBHI-SEG (6 classes, 2,228 biopsy `image/` PNGs):** Grouped by case-ID filename prefix (e.g., `GT2001837`, case-insensitive) via greedy stratified group splitting (`70/15/15`, seed `42`).
     - Train: 1,530 images (296 prefixes) | Val: 347 images (27 prefixes) | Test: 351 images (31 prefixes); all 6 classes present in all three splits.
  3. **CRC-HGD-v1 (5 classes, 1,914 images):** Grouped by `CASE_<ID>` for Grades 1–3 (`01_CRC_G1_16130_10x_1.jpg` → `CASE_16130`), `MIXED_M1`..`MIXED_M7` for `Mixed_Normal_Tumoral_Colon`, and `NORM_01`/`NORM_02` for `Normal_Colon` (pinned to Train/Test since only 2 normal cases exist).
     - Train: 1,331 images (126 groups, all 5 classes) | Val: 288 images (19 groups, 4 classes) | Test: 295 images (18 groups, all 5 classes).
