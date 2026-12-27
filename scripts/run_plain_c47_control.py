#!/usr/bin/env python3
"""
Isolated 60-epoch training + CRC-VAL-HE-7K dual-protocol evaluator for:
  Plain CNN (base_channels=47) + MobileNetV2 KD (seed 42).

Does NOT call consolidate_summary() so existing results/ tables and prior
batch directories remain untouched. Logs telemetry into
round2_plain_c47_control/GPU_USAGE_LOG.csv against the new 6.000 GPU-h ceiling.
"""

import csv
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_controlled_kd import run_single

CFG_PATH = REPO_ROOT / "configs/kd_plain_c47_seed42.yaml"
OUT_DIR = REPO_ROOT / "outputs/checkpoints_plain_c47_kd_seed42"
GPU_LOG = OUT_DIR / "GPU_USAGE_LOG.csv"

NEW_CEILING_H = 6.000000
RESERVE_H = 0.900000
BENCHMARK_AUDIT_H = 0.081440  # From gpu_benchmark_audit/MICRO_BENCHMARK_SUMMARY.json


class TelemetrySampler:
    def __init__(self, interval_s: float = 5.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.utils = []
        self.vrams = []
        self.temps = []

    def _run(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                line = subprocess.check_output(cmd, text=True, timeout=2.0).strip().splitlines()[0]
                u, m, t = [float(x.strip()) for x in line.split(",")]
                self.utils.append(u)
                self.vrams.append(m)
                self.temps.append(t)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        return {
            "gpu_util_mean_pct": round(sum(self.utils) / len(self.utils), 2) if self.utils else None,
            "gpu_vram_max_mib": round(max(self.vrams), 1) if self.vrams else None,
            "gpu_temp_max_c": round(max(self.temps), 1) if self.temps else None,
        }


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sampler = TelemetrySampler(interval_s=5.0)
    start_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.perf_counter()
    sampler.start()

    run_single(str(CFG_PATH), skip_completed=False)

    wall_s = time.perf_counter() - t0
    tel = sampler.stop()
    stop_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gpu_h = wall_s / 3600.0
    cum_new_h = BENCHMARK_AUDIT_H + gpu_h
    rem_total_h = NEW_CEILING_H - cum_new_h
    rem_spendable_h = (NEW_CEILING_H - RESERVE_H) - cum_new_h

    log_dir = OUT_DIR / "runs/plain_c47_kd_seed42/logs"
    meta = json.loads((log_dir / "run_metadata.json").read_text())
    best_ckpt = meta.get("best_checkpoint")
    ckpt_sha = sha256_file(pathlib.Path(best_ckpt)) if best_ckpt and pathlib.Path(best_ckpt).exists() else ""

    rows = [
        {
            "task": "gpu_benchmark_audit_microbench",
            "pid": "microbench",
            "start_timestamp": "2026-12-26 19:17:00",
            "stop_timestamp": "2026-12-26 19:21:55",
            "wall_seconds": 293.17,
            "gpu_hours_used": round(BENCHMARK_AUDIT_H, 6),
            "cumulative_new_hours": round(BENCHMARK_AUDIT_H, 6),
            "remaining_total_hours": round(NEW_CEILING_H - BENCHMARK_AUDIT_H, 6),
            "remaining_above_reserve_hours": round((NEW_CEILING_H - RESERVE_H) - BENCHMARK_AUDIT_H, 6),
            "gpu_util_pct": "various",
            "gpu_vram_max_mib": 6206.0,
            "status": "completed",
            "best_checkpoint": "",
            "checkpoint_sha256": "",
        },
        {
            "task": "PlainCNN_C47_KD_seed42_60ep_and_eval",
            "pid": os.getpid(),
            "start_timestamp": start_str,
            "stop_timestamp": stop_str,
            "wall_seconds": round(wall_s, 2),
            "gpu_hours_used": round(gpu_h, 6),
            "cumulative_new_hours": round(cum_new_h, 6),
            "remaining_total_hours": round(rem_total_h, 6),
            "remaining_above_reserve_hours": round(rem_spendable_h, 6),
            "gpu_util_pct": tel["gpu_util_mean_pct"],
            "gpu_vram_max_mib": tel["gpu_vram_max_mib"],
            "status": meta.get("status", "unknown"),
            "best_checkpoint": best_ckpt or "",
            "checkpoint_sha256": ckpt_sha,
        },
    ]

    with open(GPU_LOG, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(
        f"\n[DONE] PlainCNN_C47_KD_seed42 finished in {wall_s:.2f}s ({gpu_h:.5f} GPU h). "
        f"Cum new={cum_new_h:.5f}/6.00000 h | Rem above reserve={rem_spendable_h:.5f} h | "
        f"ckpt={best_ckpt} sha256={ckpt_sha}",
        flush=True,
    )


if __name__ == "__main__":
    main()
