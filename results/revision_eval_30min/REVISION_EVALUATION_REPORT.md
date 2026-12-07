# REVISION EVALUATION REPORT — Final-60 Frozen Cross-Cohort Evaluation (STARC-9 & CRC-5000)

**Evaluation Directory:** `results/revision_eval_30min/`  
**Evaluation Runner (Read-Only):** [`results/revision_eval_30min/eval_final60_frozen.py`](eval_final60_frozen.py)  
**Machine Outputs:** [`frozen_eval_final60_results.json`](frozen_eval_final60_results.json), [`consolidated_final60_frozen_eval.csv`](consolidated_final60_frozen_eval.csv), [`crc5000_per_image_predictions.csv.gz`](crc5000_per_image_predictions.csv.gz), [`starc9_per_image_predictions.csv.gz`](starc9_per_image_predictions.csv.gz)  
**Hardware / Precision:** `NVIDIA GeForce RTX 4060 Laptop GPU` (`CUDA`, `torch.amp.autocast("cuda")`, `batch_size=128`, `num_workers=4`)

---

## 1. Checkpoints Evaluated & SHA-256 Hashes

All three checkpoints come from the matched **60-epoch** MobileNetV2-KD protocol (`base_channels=32`, `use_stain_norm=true` (`rgb`), `use_multiscale=true`, `use_se_block=false`, teacher `outputs/checkpoints_mobilenetv2/ckpt_epoch057_acc0.9918.pt`, `T_kd=3.0`, `alpha=0.4`). Zero checkpoints were modified.

| Seed | Config YAML | Checkpoint Path | Size (bytes) | SHA-256 |
|---:|---|---|---:|---|
| 42 | `configs/kd_mobilenet_teacher.yaml` | `outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt` | `5,957,429` | `2cd5ebe39e9f510f7c90131e56a193cfd540b1b7e06d4506e84e217a8149da13` |
| 43 | `configs/kd_mobilenet_seed43_final60.yaml` | `outputs/checkpoints_kd_mobilenet_seed43_final60/ckpt_epoch055_acc0.9938.pt` | `5,957,557` | `bde8733803ba60a312e4c555360cd95781d2bad0fd5c1cb6835d611af83cc1f5` |
| 44 | `configs/kd_mobilenet_seed44_final60.yaml` | `outputs/checkpoints_kd_mobilenet_seed44_final60/ckpt_epoch057_acc0.9951.pt` | `5,957,557` | `963edfc88f6cabc6abd55d7393877dd3804a0943f62bfcf04d45962dd511c4f1` |

---

## 2. Dataset & Split Details

### A. CRC-5000 (`data/CRC-5000_mapped`)
- **Total evaluated samples:** **`4,375`** (`625` patches per class across `7` classes mapped to NCT-CRC taxonomy: `ADI, BACK, DEB, LYM, NORM, STR, TUM`; the original 8th class `03_COMPLEX` = `625` tiles has no NCT equivalent and is excluded).
- **Split & patient-independence note:** Image-level public Kather-2016 archive (`150x150` px). Not a patient-disjoint clinical cohort split, and `CRC-5000` was used elsewhere in cohort retraining runs, so this frozen evaluation is retrospective rather than a pristine prospective patient-independent test.

### B. STARC-9 (`data/STARC-9-10percent/val` -> `data/STARC-9-Unpacked/val`)
- **Subsets audited (kept strictly separate):**
  1. **Aligned 8-class (`n = 82,500`):** `curated_tcga_20k` (`18,500`), `stanford_large_54k` (`48,000`), `stanford_small_18k` (`16,000`), spanning `ADI` (`10,300`), `DEB` (`10,100`), `LYM` (`10,500`), `MUC` (`10,500`), `MUS` (`10,100`), `NORM` (`10,200`), `STR` (`10,400`), `TUM` (`10,400`) after taxonomy mappings `FCT->STR`, `NCS->DEB`, `NOR->NORM`. Excludes `9,500` `BLD` (blood/erythrocytes) tiles mis-mapped to empty-glass `BACK`.
  2. **Deduplicated aligned 8-class sensitivity (`n = 82,430`):** Deterministic removal of one image per exact decoded-RGB SHA-1 duplicate pair using `results/starc9_duplicate_pairs.csv` (`70` non-BLD pairs removed out of `89` total archive pairs).
  3. **Raw 9-class (`n = 92,000`, `BLD->BACK` confounded):** Reported only for completeness alongside the `9,500` mis-mapped `BLD` tiles.
- **Split & patient-independence note:** Official STARC-9 validation split (`256x256` px, `40x`); STARC-9 was also used elsewhere in dataset-specific retraining experiments, so this is a retrospective frozen-weight evaluation.

---

## 3. Preprocessing & Precision Protocol

Matching `scripts/eval_frozen_external.py` (with `use_foreground_masking` overridden to `false`):
- **Primary STARC-9 (`resize_224`) & CRC-5000 (`resize_224`):**
  1. `torchvision.transforms.Resize((224, 224))`
  2. `ForegroundMasking`: **disabled** (`use_foreground_masking: false`)
  3. `ToTensor()`
  4. `Normalize(mean=[0.7406, 0.5331, 0.7059], std=[0.1651, 0.2174, 0.1574])`
- **CRC-5000 Sensitivity (`zeropad_224`, kept separate):** Symmetric zero-padding of `150x150` images to `224x224` (`TF.pad(..., fill=0)`) before `ToTensor()` + CRC normalization.
- **Inference precision & pilot safety check:** 512-image pilot (`--pilot`, `batch_size=128`) confirmed `torch.amp.autocast("cuda")` (`AMP`) matches strict `FP32` with **`100.00%`** prediction agreement on STARC-9 (`max_logit_diff = 0.00551`) and **`99.80%`** on CRC-5000 (`max_logit_diff = 0.00931`). (Note: `FP32` at `batch_size=256` exceeded 8 GiB VRAM, so `batch_size=128` + `AMP` matching `scripts/eval_frozen_external.py` was used throughout.)

---

## 4. Metrics for Every Completed Seed (`42, 43, 44`)

### A. CRC-5000 (`data/CRC-5000_mapped`, `n = 4,375`, Primary `resize_224`, 7-Class Restricted Logits)

| Seed | Accuracy (%) | Macro-Prec | Macro-Recall | Macro-F1 | Weighted-F1 | 9-Way Head Acc / 7-Cls MF1 / MUC-MUS Spill | `zeropad_224` 7-Cls Acc / MF1 |
|---:|---:|---:|---:|---:|---:|---|---|
| **42** | `71.3143` | `0.774272` | `0.713143` | `0.671651` | `0.671651` | `68.1143%` / `0.684673` / `12.55%` | `14.2857%` / `0.035714` |
| **43** | `73.1429` | `0.763497` | `0.731429` | `0.698621` | `0.698621` | `66.7886%` / `0.700987` / `17.83%` | `18.2629%` / `0.099573` |
| **44** | `71.7257` | `0.764492` | `0.717257` | `0.682950` | `0.682950` | `65.2114%` / `0.680568` / `17.49%` | `14.2857%` / `0.035714` |
| **Mean ± SD (`ddof=1`)** | **`72.0610 ± 0.9593`** | **`0.7674 ± 0.0060`** | **`0.7206 ± 0.0096`** | **`0.6844 ± 0.0135`** | **`0.6844 ± 0.0135`** | **`66.7048% ± 1.4533%` / `0.6887 ± 0.0108`** | Range `14.29%–18.26%` |

#### CRC-5000 (`resize_224`, 7-Class Restricted) Per-Class Precision / Recall / F1 (`support = 625` each)
| Class | Seed 42 (`P / R / F1`) | Seed 43 (`P / R / F1`) | Seed 44 (`P / R / F1`) |
|---|---|---|---|
| `ADI` | `0.9417 / 0.8784 / 0.9089` | `0.9477 / 0.8992 / 0.9228` | `0.9608 / 0.9024 / 0.9307` |
| `BACK` | `0.5870 / 0.9984 / 0.7393` | `0.7200 / 1.0000 / 0.8372` | `0.6035 / 0.9984 / 0.7523` |
| `DEB` | `0.7261 / 0.2800 / 0.4042` | `0.4601 / 0.2768 / 0.3457` | `0.5315 / 0.3104 / 0.3919` |
| `LYM` | `1.0000 / 0.1696 / 0.2900` | `1.0000 / 0.2416 / 0.3892` | `1.0000 / 0.1904 / 0.3199` |
| `NORM` | `0.6290 / 0.9632 / 0.7611` | `0.6595 / 0.9792 / 0.7882` | `0.7430 / 0.9296 / 0.8259` |
| `STR` | `0.6628 / 0.9088 / 0.7665` | `0.6239 / 0.9184 / 0.7430` | `0.5985 / 0.9232 / 0.7262` |
| `TUM` | `0.8732 / 0.7936 / 0.8315` | `0.9332 / 0.8048 / 0.8643` | `0.9141 / 0.7664 / 0.8338` |

Confusion matrices (rows = True, cols = Pred, order `ADI, BACK, DEB, LYM, NORM, STR, TUM`):
- **Seed 42:** `[[549,67,3,0,6,0,0], [0,624,1,0,0,0,0], [23,46,175,0,251,130,0], [0,240,23,106,58,138,60], [0,8,1,0,602,2,12], [11,17,2,0,27,568,0], [0,61,36,0,13,19,496]]`
- **Seed 43:** `[[562,54,0,0,9,0,0], [0,625,0,0,0,0,0], [22,61,173,0,208,156,5], [0,86,152,151,46,165,25], [0,3,0,0,612,4,6], [9,11,4,0,27,574,0], [0,28,47,0,26,21,503]]`
- **Seed 44:** `[[564,57,0,0,4,0,0], [0,624,1,0,0,0,0], [15,78,194,0,162,175,1], [0,195,103,119,8,170,30], [0,19,2,0,581,9,14], [8,17,5,0,18,577,0], [0,44,60,0,9,33,479]]`

### B. STARC-9 (`Aligned 8-Class`, `n = 82,500`, `resize_224`)

| Seed | Aligned-8 Acc (%) | Macro-Prec | Macro-Recall | Macro-F1 | Weighted-F1 | Dedup `82,430` Acc / MF1 | 9-Way Head `82,500` Acc / MF1 | Raw `92,000` (BLD confounded) Acc |
|---:|---:|---:|---:|---:|---:|---|---|---|
| **42** | `55.3491` | `0.663560` | `0.551759` | `0.531584` | `0.532045` | `55.3306%` / `0.531503` | `54.9091%` / `0.529831` | `49.2598%` (`MF1=0.446414`) |
| **43** | `57.2218` | `0.696715` | `0.570593` | `0.557713` | `0.557961` | `57.2013%` / `0.557592` | `56.9455%` / `0.556479` | `51.0924%` (`MF1=0.470873`) |
| **44** | `58.4218` | `0.663830` | `0.581783` | `0.571351` | `0.572479` | `58.3950%` / `0.571203` | `58.0848%` / `0.570428` | `52.3043%` (`MF1=0.487671`) |
| **Mean ± SD (`ddof=1`)** | **`56.9976 ± 1.5486`** | **`0.6747 ± 0.0191`** | **`0.5680 ± 0.0152`** | **`0.5535 ± 0.0202`** | **`0.5542 ± 0.0205`** | **`56.9756% ± 1.5446%` / `0.5534 ± 0.0202`** | — | — |

Per-cohort breakdown (`curated_tcga_20k` `n=18,500` / `stanford_large_54k` `n=48,000` / `stanford_small_18k` `n=16,000`):
- **Seed 42:** `58.1568%` (`0.5411`) / `54.3854%` (`0.5205`) / `54.9937%` (`0.5295`)
- **Seed 43:** `56.9351%` (`0.5356`) / `57.2625%` (`0.5600`) / `57.4312%` (`0.5588`)
- **Seed 44:** `60.9351%` (`0.5868`) / `57.3542%` (`0.5577`) / `58.7188%` (`0.5712`)

#### STARC-9 (`82,500`) Per-Class Precision / Recall / F1
| Class (Support) | Seed 42 (`P / R / F1`) | Seed 43 (`P / R / F1`) | Seed 44 (`P / R / F1`) |
|---|---|---|---|
| `ADI` (`10,300`) | `0.7212 / 0.9626 / 0.8246` | `0.8314 / 0.9416 / 0.8831` | `0.8227 / 0.9541 / 0.8835` |
| `DEB` (`10,100`) | `0.9812 / 0.4921 / 0.6555` | `0.9875 / 0.5012 / 0.6649` | `0.9853 / 0.4788 / 0.6445` |
| `LYM` (`10,500`) | `0.9744 / 0.3228 / 0.4849` | `0.9759 / 0.3548 / 0.5204` | `0.9568 / 0.5870 / 0.7277` |
| `MUC` (`10,500`) | `0.6029 / 0.9238 / 0.7296` | `0.5379 / 0.9358 / 0.6831` | `0.5654 / 0.9361 / 0.7050` |
| `MUS` (`10,100`) | `0.5165 / 0.1067 / 0.1769` | `0.6795 / 0.1156 / 0.1976` | `0.3925 / 0.1043 / 0.1648` |
| `NORM` (`10,200`) | `0.9329 / 0.4606 / 0.6167` | `0.9456 / 0.5759 / 0.7158` | `0.9136 / 0.4416 / 0.5954` |
| `STR` (`10,400`) | `0.1344 / 0.1892 / 0.1571` | `0.1494 / 0.2173 / 0.1771` | `0.1570 / 0.2392 / 0.1896` |
| `TUM` (`10,400`) | `0.4450 / 0.9563 / 0.6074` | `0.4665 / 0.9226 / 0.6197` | `0.5174 / 0.9132 / 0.6605` |

Confusion matrices (rows = True, cols = Pred, order `ADI, DEB, LYM, MUC, MUS, NORM, STR, TUM`):
- **Seed 42:** `[[9915,17,0,324,5,19,17,3], [69,4970,84,1032,2,151,2881,911], [55,19,3389,3,0,106,9,6919], [252,0,0,9700,0,6,520,22], [7,3,0,103,1078,0,8907,2], [134,1,3,1032,1,4698,67,4264], [3304,42,0,3776,1001,27,1968,282], [12,13,2,120,0,29,279,9945]]`
- **Seed 43:** `[[9698,12,0,570,3,5,9,3], [1,5062,86,1127,8,142,2779,895], [19,19,3725,12,0,122,77,6526], [237,2,0,9826,0,5,425,5], [1,7,3,182,1168,0,8738,1], [44,1,3,703,0,5874,249,3326], [1656,15,0,5695,539,19,2260,216], [8,8,0,153,1,45,590,9595]]`
- **Seed 44:** `[[9827,28,0,425,7,1,9,3], [3,4836,256,1170,6,247,3015,567], [10,0,6164,5,3,149,30,4139], [91,1,0,9829,0,2,576,1], [0,2,1,113,1053,0,8931,0], [26,2,20,1467,3,4504,153,4025], [1980,26,1,4161,1610,9,2488,125], [8,13,0,214,1,18,649,9497]]`

---

## 5. Comparison with Old Manuscript Values

| Benchmark | Old Manuscript Value (Used 200-ep `seed43 ep100` & `seed44 ep106`) | Corrected Final-60 Value | Delta |
|---|---|---|---|
| **STARC-9 Aligned-8 (`82,500`)** | `56.87% ± 1.89%` (`MF1 0.5503 ± 0.0223`) | **`57.00% ± 1.55%`** (`MF1 0.5535 ± 0.0202`) | `+0.13 pp` mean Acc, `-0.34 pp` SD |
| **STARC-9 Dedup (`82,430`)** | `s42: 55.33%`, `s43 (200ep): 56.25%`, `s44 (200ep): 58.97%` | **`s42: 55.33%`, `s43: 57.20%`, `s44: 58.40%`** (`56.98% ± 1.54%`) | Consistent 60-ep protocol |
| **CRC-5000 Resize (`4,375`)** | `69.30% ± 1.77%` (`MF1 0.6460 ± 0.0223`) | **`72.06% ± 0.96%`** (`MF1 0.6844 ± 0.0135`) | **`+2.76 pp` mean Acc, `-0.81 pp` SD** |

Note: Even with the corrected final-60 checkpoints (`72.06% ± 0.96%`), MedLite-CRC KD remains slightly below the Distilled Plain Baseline + KD on frozen CRC-5000 (`72.92% ± 1.43%` in `results/frozen_crc5000_eval.json`) and tied with it on frozen STARC-9 (`57.00% ± 1.55%` vs `56.94% ± 0.49%`).

---

## 6. Reproducibility of Old Manuscript Values

- **Seed 42 (canonical checkpoint `ckpt_epoch058_acc0.9946.pt`):** **Reproducible.** `CRC-5000` matches to two decimals (`71.31%`, `MF1=0.6717`, `9cls=68.11%`, `ZeroPad=14.29%`); `STARC-9` matches `55.35%` (`82,500`), `55.33%` (`82,430` dedup), `54.91%` (`9way`), `49.26%` (`92k`), with a `0.0001` AMP rounding shift in Macro-F1 (`0.5316` at `bs=128` vs `0.5315` at `bs=256`).
- **Seeds 43 & 44 (old manuscript `56.26% / 58.99%` on STARC-9 and `68.62% / 67.98%` on CRC-5000):** **Confirmed to originate from superseded 200-epoch checkpoints** (`outputs/checkpoints_kd_mobilenet_seed43/ckpt_epoch100_acc0.9957.pt` and `seed44/ckpt_epoch106_acc0.9956.pt`), **not** the final-60 runs; therefore the old three-seed manuscript averages do **not** reflect the final-60 protocol.

---

## 7. Incomplete Evaluations

**None.** All `3` seeds (`42, 43, 44`) completed cleanly across both `CRC-5000_mapped` (`Resize` + `ZeroPad`) and `STARC-9` (`92,000` / `82,500` / `82,430`) well within the 30-minute limit.

---

## 8. GPU Time Accounting

- **Dataset directory scan times (CPU disk I/O):** `CRC-5000_mapped` = `0.0050 s`, `STARC-9` + dedup mask = `0.4194 s`.
- **Per-run timing log (GPU compute vs DataLoader CPU/I/O separated cleanly):**

| Dataset | Seed | Start (UTC) | End (UTC) | GPU Time (s) | DataLoader I/O Time (s) |
|---|---:|---|---|---:|---:|
| `CRC-5000_mapped` (`Resize`+`ZeroPad`) | 42 | `2026-12-06T17:10:31.07Z` | `2026-12-06T17:10:42.54Z` | `8.9347` | `2.4905` |
| `STARC-9` (`92,000`) | 42 | `2026-12-06T17:10:42.62Z` | `2026-12-06T17:12:06.77Z` | `78.7654` | `5.1946` |
| `CRC-5000_mapped` (`Resize`+`ZeroPad`) | 43 | `2026-12-06T17:12:07.61Z` | `2026-12-06T17:12:15.62Z` | `7.3247` | `0.6261` |
| `STARC-9` (`92,000`) | 43 | `2026-12-06T17:12:15.71Z` | `2026-12-06T17:13:39.14Z` | `78.1924` | `5.0374` |
| `CRC-5000_mapped` (`Resize`+`ZeroPad`) | 44 | `2026-12-06T17:13:39.88Z` | `2026-12-06T17:13:47.98Z` | `7.3570` | `0.6907` |
| `STARC-9` (`92,000`) | 44 | `2026-12-06T17:13:48.07Z` | `2026-12-06T17:15:12.04Z` | `78.4936` | `5.2858` |
| **TOTAL (All 3 Seeds)** | **42–44** | — | — | **`259.0679 s` (`4.32 min`)** | **`19.3251 s`** |

- **Total wall-clock runtime (including checkpoint loading & gzipped prediction CSV export):** **`282.43 s` (`4.71 min`)** out of the `1,800 s` (`30 min`) budget.

---

## 9. Exact Reproduction Commands

1. **512-image pilot & AMP/FP32 verification:**
```bash
.venv/bin/python3 results/revision_eval_30min/eval_final60_frozen.py --pilot
```
2. **Full 3-seed frozen evaluation (read-only on checkpoints/datasets/existing logs):**
```bash
.venv/bin/python3 results/revision_eval_30min/eval_final60_frozen.py \
    --out-dir results/revision_eval_30min \
    --batch-size 128 \
    --num-workers 4 \
    --budget-minutes 28
```
