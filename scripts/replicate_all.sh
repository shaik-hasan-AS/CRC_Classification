#!/bin/bash
# ==============================================================================
# MedLite-CRC: Peer-Reviewer Replication Console (IEEE Access Revision)
# ==============================================================================
# Usage:
#   Interactive menu:      bash scripts/replicate_all.sh
#   Direct task execution: bash scripts/replicate_all.sh <1-21|all>
# ==============================================================================

set -euo pipefail

BOLD="\033[1m"
GREEN="\033[32m"
BLUE="\033[34m"
CYAN="\033[36m"
YELLOW="\033[33m"
RED="\033[31m"
MAGENTA="\033[35m"
RESET="\033[0m"

# Auto-detect Python interpreter
if [ -n "${VIRTUAL_ENV:-}" ]; then
    PYTHON="python"
elif [ -f ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
elif command -v python3 &>/dev/null; then
    PYTHON="python3"
elif command -v python &>/dev/null; then
    PYTHON="python"
else
    echo -e "${RED}[ERROR] No Python interpreter found. Activate a virtual environment or install Python 3.${RESET}" >&2
    exit 1
fi

require_file() {
    local path="$1"
    local hint="${2:-}"
    if [ ! -f "$path" ]; then
        echo -e "${RED}[ERROR] Required file not found: $path${RESET}" >&2
        if [ -n "$hint" ]; then
            echo -e "${YELLOW}Hint: $hint${RESET}" >&2
        fi
        exit 1
    fi
}

require_dir() {
    local path="$1"
    local hint="${2:-}"
    if [ ! -d "$path" ]; then
        echo -e "${RED}[ERROR] Required directory not found: $path${RESET}" >&2
        if [ -n "$hint" ]; then
            echo -e "${YELLOW}Hint: $hint${RESET}" >&2
        fi
        exit 1
    fi
}

require_py_module() {
    local mod="$1"
    if ! "$PYTHON" -c "import ${mod}" &>/dev/null; then
        echo -e "${RED}[ERROR] Missing Python dependency: '${mod}'. Install dependencies with: pip install -r requirements.txt${RESET}" >&2
        exit 1
    fi
}

check_core_deps() {
    require_py_module torch
    require_py_module torchvision
    require_py_module yaml
    require_py_module sklearn
}

show_menu() {
    echo -e "${BOLD}${GREEN}======================================================================${RESET}"
    echo -e "${BOLD}${GREEN}       MedLite-CRC Replication Console (IEEE Access Revision)        ${RESET}"
    echo -e "${BOLD}${GREEN}======================================================================${RESET}"
    echo -e "Using Python: ${CYAN}$PYTHON${RESET}\n"
    echo -e "  ${BOLD}1${RESET})  [Eval]  MedLite-CRC KD (Seed 42) on CRC-VAL-HE-7K (96.27% FP32 Acc)"
    echo -e "  ${BOLD}2${RESET})  [Train] Multi-Cohort STARC-9 & CRC-5000 Benchmark Suites"
    echo -e "  ${BOLD}3${RESET})  [Arch]  Architectural Leave-One-Out Ablation Params & GFLOPs"
    echo -e "  ${BOLD}4${RESET})  [Stat]  Paired McNemar's Test (MedLite-CRC KD vs. EfficientNet-B0)"
    echo -e "  ${BOLD}5${RESET})  [Calib] Expected Calibration Error (ECE) & Reliability Diagram"
    echo -e "  ${BOLD}6${RESET})  [XAI]   Grad-CAM Spatial Alignment & Mitigation Analysis"
    echo -e "  ${BOLD}7${RESET})  [Cost]  Computational Efficiency & Carbon Footprint Analysis"
    echo -e "  ${BOLD}8${RESET})  [CPU]   PyTorch CPU Inference Latency Microbenchmark (Batch Size 1)"
    echo -e "  ${BOLD}9${RESET})  [PTQ]   PyTorch FX INT8 Static Quantization Benchmark"
    echo -e "  ${BOLD}10${RESET}) [ONNX]  Matched-Runtime ONNX FP32 & Static INT8 Benchmark (8 Models)"
    echo -e "  ${BOLD}11${RESET}) [Mask]  Foreground Masking Sensitivity Sweep (0.80 / 0.85 / 0.90, 10 Seeds)"
    echo -e "  ${BOLD}12${RESET}) [Train] Grouped-Split Transfer Retraining (CRC-5000, EBHI-SEG, CRC-HGD-v1 fixed)"
    echo -e "  ${BOLD}13${RESET}) [Train] Distilled Baseline CNN + MobileNetV2 KD (Seeds 42, 43, 44; 60 Epochs)"
    echo -e "  ${BOLD}14${RESET}) [Stat]  Recompute Final 60-Epoch 3-Seed Tables & Statistical Tests (CPU)"
    echo -e "  ${BOLD}15${RESET}) [Train] Final 60-Epoch MedLite-CRC KD (Seeds 43 & 44 from scratch)"
    echo -e "  ${BOLD}16${RESET}) [Train] Controlled KD Ablations (SEBlock, CoordAttn, Width-Only, ShuffleNetV2, Cells B/C)"
    echo -e "  ${BOLD}17${RESET}) [Audit] STARC-9 Deduplication Sensitivity Check"
    echo -e "  ${BOLD}18${RESET}) [Eval]  Verify Frozen Final-60 CRC-5000 & STARC-9 Metrics (CPU)"
    echo -e "  ${BOLD}19${RESET}) [Stat]  Verify Paired Cluster Bootstrap & Kather Patient Results (CPU)"
    echo -e "  ${BOLD}20${RESET}) [Stat]  Verify Round 2 2x2 Ablation & 3-Seed ShuffleNetV2 Contrasts (CPU)"
    echo -e "  ${BOLD}21${RESET}) [Stat]  Verify Round 2 ONNX INT8, TSR-CRC, Kather 15ep & C=47 Tables (CPU)"
    echo -e "  ${BOLD}all${RESET})       Run all evaluation & analytical benchmarks (1, 3-11, 14, 18-21)"
    echo -e "  ${BOLD}0${RESET})         Exit Console\n"
}

if [ $# -ge 1 ] && [ -n "${1:-}" ]; then
    choice="$1"
    NON_INTERACTIVE=true
else
    show_menu
    read -r -p "Select a task to run (1-21, all, or 0): " choice
    NON_INTERACTIVE=false
fi

run_task() {
    local task="$1"
    check_core_deps
    case "$task" in
        1)
            echo -e "\n${BOLD}${BLUE}--- [1] MedLite-CRC KD (Seed 42) on CRC-VAL-HE-7K ---${RESET}"
            local ckpt="outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "configs/config.yaml"
            require_file "$ckpt" "Train seed-42 KD model first: $PYTHON train.py --config configs/kd_mobilenet_teacher.yaml"
            "$PYTHON" evaluate.py --config configs/config.yaml --checkpoint "$ckpt"
            ;;
        2)
            echo -e "\n${BOLD}${BLUE}--- [2] Multi-Cohort STARC-9 & CRC-5000 Benchmarks ---${RESET}"
            require_dir "data/STARC-9-10percent" "Prepare STARC-9 subset using scripts/prepare_starc9.py and scripts/subset_starc9.py"
            require_dir "data/CRC-5000" "Prepare CRC-5000 split using scripts/prepare_crc5000.py and scripts/split_crc5000.py"
            if [ "$NON_INTERACTIVE" = "true" ]; then
                bash scripts/run_starc9_benchmarks.sh
                bash scripts/run_crc5000_benchmarks.sh
            else
                echo "Available suites:"
                echo "  - STARC-9:  bash scripts/run_starc9_benchmarks.sh"
                echo "  - CRC-5000: bash scripts/run_crc5000_benchmarks.sh"
                read -r -p "Run both training suites now? (y/n): " run_opt
                if [[ "$run_opt" =~ ^[Yy]$ ]]; then
                    bash scripts/run_starc9_benchmarks.sh
                    bash scripts/run_crc5000_benchmarks.sh
                fi
            fi
            ;;
        3)
            echo -e "\n${BOLD}${BLUE}--- [3] Architectural Leave-One-Out Ablations (Params & GFLOPs) ---${RESET}"
            require_file "scripts/architectural_ablation.py"
            require_py_module thop
            "$PYTHON" scripts/architectural_ablation.py
            ;;
        4)
            echo -e "\n${BOLD}${BLUE}--- [4] Paired McNemar's Statistical Significance Test ---${RESET}"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt"
            require_file "outputs/checkpoints_efficientnetb0/ckpt_epoch053_acc0.9904.pt"
            require_py_module statsmodels
            "$PYTHON" scripts/statistical_test.py
            ;;
        5)
            echo -e "\n${BOLD}${BLUE}--- [5] Expected Calibration Error (ECE) Analysis ---${RESET}"
            require_dir "data/NCT-CRC-HE-100K" "Run: $PYTHON scripts/download_data.py"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt"
            "$PYTHON" scripts/calibration_analysis.py
            ;;
        6)
            echo -e "\n${BOLD}${BLUE}--- [6] Grad-CAM Spatial Interpretability Analysis ---${RESET}"
            local v2_ckpt="outputs/checkpoints_kd_v2_v2/ckpt_epoch002_acc0.9935.pt"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "configs/kd_mobilenet_v2.yaml"
            require_file "$v2_ckpt" "Train or provide MedLite-CRC-Reflect checkpoint at $v2_ckpt"
            "$PYTHON" scripts/analyze_gradcam_spatial.py \
                --config configs/kd_mobilenet_v2.yaml \
                --checkpoint "$v2_ckpt" \
                --mask_border_width 8
            ;;
        7)
            echo -e "\n${BOLD}${BLUE}--- [7] Computational Efficiency & Carbon Footprint Analysis ---${RESET}"
            require_file "scripts/compute_efficiency_analysis.py"
            "$PYTHON" scripts/compute_efficiency_analysis.py
            ;;
        8)
            echo -e "\n${BOLD}${BLUE}--- [8] PyTorch CPU Inference Latency Microbenchmark (Batch Size 1) ---${RESET}"
            require_file "scripts/benchmark_all_cpu.py"
            "$PYTHON" scripts/benchmark_all_cpu.py
            ;;
        9)
            echo -e "\n${BOLD}${BLUE}--- [9] PyTorch FX Static INT8 Quantization Benchmark ---${RESET}"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt"
            "$PYTHON" scripts/quantize_int8.py
            ;;
        10)
            echo -e "\n${BOLD}${BLUE}--- [10] Matched-Runtime ONNX FP32 & Static INT8 Benchmark (8 Models) ---${RESET}"
            require_dir "data/NCT-CRC-HE-100K" "Run: $PYTHON scripts/download_data.py"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "configs/onnx_int8_benchmark.yaml"
            require_py_module onnx
            require_py_module onnxruntime
            "$PYTHON" scripts/benchmark_onnx_int8.py --config configs/onnx_int8_benchmark.yaml --save_csv
            ;;
        11)
            echo -e "\n${BOLD}${BLUE}--- [11] Foreground Masking Sensitivity Sweep (0.80/0.85/0.90, 10 Seeds) ---${RESET}"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "configs/masking_eval.yaml"
            "$PYTHON" scripts/evaluate_masking_sweep.py --config configs/masking_eval.yaml
            ;;
        12)
            echo -e "\n${BOLD}${BLUE}--- [12] Grouped-Split Transfer Retraining (CRC-5000, EBHI-SEG, CRC-HGD-v1 fixed) ---${RESET}"
            require_dir "data/CRC-5000_mapped" "Run: $PYTHON scripts/prepare_crc5000.py"
            require_dir "data/EBHI-SEG" "Download EBHI-SEG into data/EBHI-SEG"
            require_dir "data/CRC-HGD-v1" "Download CRC-HGD-v1 into data/CRC-HGD-v1"
            require_file "outputs/checkpoints_kd_mobilenet/ckpt_epoch058_acc0.9946.pt"
            "$PYTHON" scripts/train_grouped_transfer.py \
                --configs configs/grouped_crc5000.yaml configs/grouped_ebhi.yaml configs/grouped_hgd_fixed.yaml
            ;;
        13)
            echo -e "\n${BOLD}${BLUE}--- [13] Baseline CNN + MobileNetV2 KD (Seeds 42, 43, 44; 60 Epochs) ---${RESET}"
            require_dir "data/NCT-CRC-HE-100K" "Run: $PYTHON scripts/download_data.py"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "outputs/checkpoints_mobilenetv2/ckpt_epoch057_acc0.9918.pt"
            "$PYTHON" scripts/run_controlled_kd.py --configs \
                configs/kd_baseline_seed42.yaml configs/kd_baseline_seed43.yaml configs/kd_baseline_seed44.yaml
            ;;
        14)
            echo -e "\n${BOLD}${BLUE}--- [14] Final 60-Epoch 3-Seed Tables & Statistical Tests (CPU) ---${RESET}"
            require_file "scripts/recompute_final60_stats.py"
            require_py_module pandas
            require_py_module scipy
            if [ -d "outputs/logs_kd_mobilenet" ]; then
                "$PYTHON" scripts/recompute_final60_stats.py
            else
                "$PYTHON" scripts/recompute_final60_stats.py --from-paired
            fi
            ;;
        15)
            echo -e "\n${BOLD}${BLUE}--- [15] Final 60-Epoch MedLite-CRC KD (Seeds 43 & 44) ---${RESET}"
            require_dir "data/NCT-CRC-HE-100K" "Run: $PYTHON scripts/download_data.py"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "outputs/checkpoints_mobilenetv2/ckpt_epoch057_acc0.9918.pt"
            "$PYTHON" scripts/run_medlite_final60.py
            ;;
        16)
            echo -e "\n${BOLD}${BLUE}--- [16] Controlled KD Ablations & Round 2 Configs ---${RESET}"
            require_dir "data/NCT-CRC-HE-100K" "Run: $PYTHON scripts/download_data.py"
            require_dir "data/CRC-VAL-HE-7K" "Run: $PYTHON scripts/download_data.py"
            require_file "outputs/checkpoints_mobilenetv2/ckpt_epoch057_acc0.9918.pt"
            "$PYTHON" scripts/run_controlled_kd.py --configs \
                configs/kd_seblock_seed42.yaml configs/kd_seblock_seed43.yaml configs/kd_seblock_seed44.yaml \
                configs/kd_coord_seed42.yaml configs/kd_coord_seed43.yaml configs/kd_coord_seed44.yaml \
                configs/kd_width_only_seed42.yaml configs/kd_width_only_seed43.yaml configs/kd_width_only_seed44.yaml \
                configs/kd_shufflenetv2_seed42.yaml configs/kd_shufflenetv2_seed43.yaml configs/kd_shufflenetv2_seed44.yaml \
                configs/kd_cellB_stainnorm_seed42.yaml configs/kd_cellB_stainnorm_seed43.yaml configs/kd_cellB_stainnorm_seed44.yaml \
                configs/kd_cellC_multiscale_seed42.yaml configs/kd_cellC_multiscale_seed43.yaml configs/kd_cellC_multiscale_seed44.yaml
            ;;
        17)
            echo -e "\n${BOLD}${BLUE}--- [17] STARC-9 Deduplication Sensitivity Check ---${RESET}"
            require_file "scripts/eval_frozen_external.py"
            require_file "results/starc9_duplicate_pairs.csv"
            require_file "results/starc9_per_image_predictions.csv.gz"
            "$PYTHON" scripts/eval_frozen_external.py --dataset starc9 \
                --duplicate-pairs results/starc9_duplicate_pairs.csv \
                --starc9-predictions results/starc9_per_image_predictions.csv.gz \
                --dedup-output results/frozen_starc9_dedup_sensitivity.json
            ;;
        18)
            echo -e "\n${BOLD}${BLUE}--- [18] Frozen Final-60 CRC-5000 & STARC-9 Verification (CPU) ---${RESET}"
            require_file "results/revision_eval_30min/verify_from_raw_predictions.py"
            require_file "results/revision_eval_30min/consolidated_final60_frozen_eval.csv"
            "$PYTHON" results/revision_eval_30min/verify_from_raw_predictions.py
            ;;
        19)
            echo -e "\n${BOLD}${BLUE}--- [19] Paired Case-Clustered Transfer & Kather Patient Verification (CPU) ---${RESET}"
            require_file "scripts/recompute_cluster_bootstrap.py"
            require_py_module pandas
            require_py_module scipy
            "$PYTHON" scripts/recompute_cluster_bootstrap.py
            ;;
        20)
            echo -e "\n${BOLD}${BLUE}--- [20] Round 2 2x2 Factorial & 3-Seed ShuffleNetV2 Verification (CPU) ---${RESET}"
            require_file "scripts/recompute_round2_comparisons.py"
            require_py_module pandas
            require_py_module scipy
            "$PYTHON" scripts/recompute_round2_comparisons.py
            ;;
        21)
            echo -e "\n${BOLD}${BLUE}--- [21] Round 2 ONNX INT8, TSR-CRC, Kather 15ep & C=47 Tables Verification (CPU) ---${RESET}"
            require_file "scripts/recompute_final_round2_tables.py"
            require_py_module pandas
            require_py_module scipy
            require_py_module sklearn
            "$PYTHON" scripts/recompute_final_round2_tables.py
            ;;
        a|all)
            echo -e "\n${BOLD}${MAGENTA}======================================================================${RESET}"
            echo -e "${BOLD}${MAGENTA}  Running All Evaluation & Analytical Benchmarks (Tasks 1, 3-11, 14, 18-21)  ${RESET}"
            echo -e "${BOLD}${MAGENTA}======================================================================${RESET}"
            run_task 1
            run_task 3
            run_task 4
            run_task 5
            run_task 6
            run_task 7
            run_task 8
            run_task 9
            run_task 10
            run_task 11
            run_task 14
            run_task 18
            run_task 19
            run_task 20
            run_task 21
            local kd_base_ckpt="outputs/checkpoints_kd_baseline_seed42/ckpt_epoch056_acc0.9935.pt"
            if [ -f "$kd_base_ckpt" ]; then
                echo -e "\n${BOLD}${BLUE}--- [Extra] Distilled Baseline CNN (Seed 42) Evaluation ---${RESET}"
                "$PYTHON" evaluate.py --config configs/config.yaml --checkpoint "$kd_base_ckpt"
            else
                echo -e "\n${YELLOW}[NOTE] Distilled Baseline CNN checkpoint ($kd_base_ckpt) not present; run task 13 to train it.${RESET}"
            fi
            echo -e "\n${BOLD}${GREEN}✓ All evaluation & analytical replications completed successfully!${RESET}"
            echo -e "${CYAN}Note: Multi-hour training suites (tasks 2, 12, 13, 15, 16) can be invoked individually.${RESET}"
            ;;
        0|exit|q)
            echo -e "\nExiting replication console."
            exit 0
            ;;
        *)
            echo -e "${RED}[ERROR] Invalid option: '$task'. Choose 1-21, all, or 0.${RESET}" >&2
            exit 1
            ;;
    esac
}

run_task "$choice"
