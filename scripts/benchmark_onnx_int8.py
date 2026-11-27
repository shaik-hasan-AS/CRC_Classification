#!/usr/bin/env python3
"""
scripts/benchmark_onnx_int8.py

Matched-runtime ONNX export, static QDQ INT8 quantization (calibrated on
NCT-CRC-HE-100K training patches), single-threaded CPU latency benchmark
(batch size 1, 500 warmed-up runs), and CRC-VAL-HE-7K accuracy/Macro-F1
evaluation across MedLite-CRC and all baseline architectures.

Usage:
    python scripts/benchmark_onnx_int8.py --config configs/onnx_int8_benchmark.yaml
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
except ImportError as exc:
    raise SystemExit(
        "[ERROR] onnxruntime is required for ONNX benchmarking. "
        "Install with: pip install onnx onnxruntime onnxscript"
    ) from exc

from data.dataset import CRCDataset
from data.transforms import get_val_transforms
from models.medlite_crc import build_model
from utils.metrics import load_checkpoint


class _CalibReader(CalibrationDataReader):
    """Sequential calibration data reader for ONNX Runtime static quantization."""

    def __init__(self, samples_np):
        self.samples = samples_np
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.samples):
            return None
        batch = {"input": self.samples[self.idx][None, ...]}
        self.idx += 1
        return batch

    def rewind(self):
        self.idx = 0


def benchmark_ort(onnx_path: str, bench_cfg: dict) -> dict:
    """Measure single-threaded CPU inference latency in ONNX Runtime."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(bench_cfg.get("intra_op_num_threads", 1))
    opts.inter_op_num_threads = int(bench_cfg.get("inter_op_num_threads", 1))
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    provider = bench_cfg.get("provider", "CPUExecutionProvider")
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=[provider])
    inp_name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)

    warmup = int(bench_cfg.get("warmup_runs", 50))
    iters = int(bench_cfg.get("timed_runs", 500))

    for _ in range(warmup):
        sess.run(None, {inp_name: x})

    times = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        times[i] = (time.perf_counter() - t0) * 1000.0

    data_file = f"{onnx_path}.data"
    weights_mb = os.path.getsize(data_file) / (1024 * 1024) if os.path.exists(data_file) else 0.0
    return {
        "mean_ms": float(times.mean()),
        "std_ms": float(times.std()),
        "graph_mb": os.path.getsize(onnx_path) / (1024 * 1024),
        "weights_mb": weights_mb,
    }


def evaluate_ort(onnx_path: str, val_imgs_np: np.ndarray, val_labels: np.ndarray) -> tuple:
    """Evaluate an exported ONNX model on CRC-VAL-HE-7K."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 0  # multi-thread only for accuracy pass on fixed batch=1 graph
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    preds = np.empty(len(val_imgs_np), dtype=np.int64)
    for i in range(len(val_imgs_np)):
        out = sess.run(None, {inp_name: val_imgs_np[i : i + 1]})[0]
        preds[i] = int(np.argmax(out, axis=1)[0])

    return accuracy_score(val_labels, preds) * 100.0, f1_score(val_labels, preds, average="macro")


def main():
    parser = argparse.ArgumentParser(description="ONNX Runtime FP32 & Static INT8 Benchmark")
    parser.add_argument("--config", default="configs/onnx_int8_benchmark.yaml")
    parser.add_argument("--save_csv", action="store_true", help="Write results CSV")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    train_dir = Path(data_cfg["calib_train_dir"])
    eval_dir = Path(data_cfg["eval_dir"])
    if not train_dir.exists():
        raise SystemExit(f"[ERROR] Calibration dataset directory not found: {train_dir}")
    if not eval_dir.exists():
        raise SystemExit(f"[ERROR] Evaluation dataset directory not found: {eval_dir}")

    for spec in cfg["models"]:
        if not Path(spec["checkpoint"]).exists():
            raise SystemExit(f"[ERROR] Missing checkpoint for {spec['label']}: {spec['checkpoint']}")
        if not Path(spec["config"]).exists():
            raise SystemExit(f"[ERROR] Missing model config for {spec['label']}: {spec['config']}")

    tf_cfg = {
        "data": {
            "image_size": data_cfg["image_size"],
            "augmentation": {
                "use_foreground_masking": data_cfg.get("use_foreground_masking", False),
                "normalize_mean": data_cfg["normalize_mean"],
                "normalize_std": data_cfg["normalize_std"],
            },
        }
    }
    tf = get_val_transforms(tf_cfg)

    # Sample calibration patches from NCT-100K training split (deterministic seed 42)
    full_train = CRCDataset(str(train_dir), transform=tf)
    total = len(full_train)
    val_size = int(data_cfg.get("calib_val_split_ratio", 0.2) * total)
    train_size = total - val_size
    gen = torch.Generator().manual_seed(int(cfg["project"].get("seed", 42)))
    train_subset, _ = torch.utils.data.random_split(range(total), [train_size, val_size], generator=gen)

    rng = np.random.default_rng(int(data_cfg.get("calib_seed", 42)))
    n_calib = int(data_cfg.get("calib_samples", 500))
    calib_sel = rng.choice(np.array(train_subset.indices), size=n_calib, replace=False)
    calib_imgs = [full_train[int(i)][0].numpy().astype(np.float32) for i in calib_sel]

    val_ds = CRCDataset(str(eval_dir), transform=tf)
    val_imgs_np = np.empty((len(val_ds), 3, 224, 224), dtype=np.float32)
    val_labels = np.empty(len(val_ds), dtype=np.int64)
    for i in range(len(val_ds)):
        x, y = val_ds[i]
        val_imgs_np[i] = x.numpy()
        val_labels[i] = y

    out_dir = Path(cfg["outputs"]["onnx_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224)

    onnx_cfg = cfg["onnx"]
    bench_cfg = cfg["benchmark"]
    rows = []

    print(f"ONNX Runtime {ort.__version__} | Calib: {n_calib} imgs | 1-thread batch=1 ({bench_cfg['timed_runs']} runs)")
    for spec in cfg["models"]:
        with open(spec["config"], "r") as f:
            m_cfg = yaml.safe_load(f)
        model = build_model(m_cfg)
        load_checkpoint(spec["checkpoint"], model)
        model.eval()

        safe = spec["label"].replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        fp32_path = str(out_dir / f"{safe}_fp32.onnx")
        int8_path = str(out_dir / f"{safe}_int8.onnx")

        torch.onnx.export(
            model,
            dummy,
            fp32_path,
            input_names=["input"],
            output_names=["output"],
            opset_version=int(onnx_cfg.get("opset_version", 18)),
            do_constant_folding=bool(onnx_cfg.get("do_constant_folding", True)),
            dynamo=bool(onnx_cfg.get("dynamo", True)),
        )
        fp32_b = benchmark_ort(fp32_path, bench_cfg)
        fp32_acc, _ = evaluate_ort(fp32_path, val_imgs_np, val_labels)

        quantize_static(
            model_input=fp32_path,
            model_output=int8_path,
            calibration_data_reader=_CalibReader(calib_imgs),
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
        )
        int8_b = benchmark_ort(int8_path, bench_cfg)
        int8_acc, int8_f1 = evaluate_ort(int8_path, val_imgs_np, val_labels)

        print(
            f"  {spec['label']:<25} | FP32: {fp32_b['mean_ms']:.2f}±{fp32_b['std_ms']:.2f} ms ({fp32_acc:.2f}%) | "
            f"INT8: {int8_b['mean_ms']:.2f}±{int8_b['std_ms']:.2f} ms, {int8_b['graph_mb']:.2f} MB, "
            f"{int8_acc:.2f}% (F1={int8_f1:.4f})"
        )
        rows.append({
            "model": spec["label"],
            "params_m": spec["params_m"],
            "fp32_acc_pct": round(fp32_acc, 2),
            "fp32_latency_mean_ms": round(fp32_b["mean_ms"], 2),
            "fp32_latency_std_ms": round(fp32_b["std_ms"], 2),
            "fp32_onnx_graph_mb": round(fp32_b["graph_mb"], 2),
            "fp32_onnx_weights_mb": round(fp32_b["weights_mb"], 2),
            "int8_acc_pct": round(int8_acc, 2),
            "int8_macro_f1": round(int8_f1, 4),
            "int8_latency_mean_ms": round(int8_b["mean_ms"], 2),
            "int8_latency_std_ms": round(int8_b["std_ms"], 2),
            "int8_onnx_mb": round(int8_b["graph_mb"], 2),
            "calib_dataset": "NCT-CRC-HE-100K",
            "calib_samples": n_calib,
            "runtime": f"ONNX Runtime {ort.__version__}",
            "threads": bench_cfg.get("intra_op_num_threads", 1),
            "batch_size": bench_cfg.get("batch_size", 1),
            "warmup_runs": bench_cfg.get("warmup_runs", 50),
            "timed_runs": bench_cfg.get("timed_runs", 500),
        })

    if args.save_csv:
        csv_path = Path(cfg["outputs"]["csv_path"])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[SAVED] {csv_path}")


if __name__ == "__main__":
    main()
