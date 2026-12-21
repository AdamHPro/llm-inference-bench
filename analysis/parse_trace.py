# Parse a PyTorch / vLLM Chrome trace (.json or .json.gz) and group GPU kernel
# time into 4 buckets: GEMM, Attention, Norm/RoPE/Elementwise, and Other.

import csv
import glob
import gzip
import json
import os
import sys


def classify_kernel(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("gemm", "rocblas", "hipblas", "cutlass", "cublas", "matmul", "ck_tile", "cijk")):
        return "GEMM / Linear"
    if any(k in n for k in ("flash", "paged", "attn", "attention", "sdpa", "fmha")):
        return "Attention"
    if any(k in n for k in ("rms", "norm", "rope", "rotary", "silu", "gelu", "act", "add", "elementwise", "softmax")):
        return "Norm / RoPE / Elementwise"
    return "Other"


def load_trace_events(path: str):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
    else:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    return data.get("traceEvents", data if isinstance(data, list) else [])


def summarize_trace(events) -> dict:
    totals_us = {
        "GEMM / Linear": 0.0,
        "Attention": 0.0,
        "Norm / RoPE / Elementwise": 0.0,
        "Other": 0.0,
    }
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if "kernel" not in cat and "gpu" not in cat:
            continue
        dur = float(ev.get("dur", 0.0))
        if dur <= 0:
            continue
        bucket = classify_kernel(ev.get("name", ""))
        totals_us[bucket] += dur
    return totals_us


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 analysis/parse_trace.py <trace_dir_or_file> <out.csv>")
        sys.exit(1)

    target, out_csv = sys.argv[1], sys.argv[2]
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "*.json*")))
        if not files:
            print(f"No trace JSON files found in {target}")
            sys.exit(1)
        trace_path = files[0]
    else:
        trace_path = target

    totals_us = summarize_trace(load_trace_events(trace_path))
    total_all = sum(totals_us.values()) or 1.0

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "time_ms", "share_pct"])
        for cat, us in totals_us.items():
            w.writerow([cat, f"{us / 1000.0:.3f}", f"{100.0 * us / total_all:.2f}"])

    for cat, us in totals_us.items():
        print(f"{cat:26s}: {us / 1000.0:8.2f} ms ({100.0 * us / total_all:5.1f}%)")


if __name__ == "__main__":
    main()
