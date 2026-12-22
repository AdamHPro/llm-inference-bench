#!/usr/bin/env bash
set -euo pipefail

# Benchmark Qwen2.5-1.5B-Instruct (FP16, Q8_0, Q4_K_M) on Apple M4 with llama-bench.
# Measures prefill (pp512), decode (tg128), and Model Bandwidth Utilization (MBU %).

BASE_URL="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main"
MODEL_DIR="models"
OUT_DIR="results/apple_m4"
CSV="${OUT_DIR}/m4_llamacpp.csv"
PEAK_BW_GBS="${PEAK_BW_GBS:-120.0}" # Apple M4 unified memory bandwidth (GB/s)

mkdir -p "${MODEL_DIR}" "${OUT_DIR}"
rm -f "${CSV}"
echo "device,model,quant,file_size_gb,streamed_gb,prefill_tok_s,decode_tok_s,max_decode_tok_s,mbu_pct" > "${CSV}"

download_if_missing() {
    local file="$1"
    if [ ! -f "${MODEL_DIR}/${file}" ]; then
        echo "Downloading ${file}..."
        curl -fL -C - -o "${MODEL_DIR}/${file}" "${BASE_URL}/${file}"
    fi
}

run_one() {
    local quant="$1"
    local file="$2"
    download_if_missing "${file}"

    echo "=== Benchmarking Qwen2.5-1.5B (${quant}) on Apple M4 ==="
    local raw_json
    raw_json="$(llama-bench -m "${MODEL_DIR}/${file}" -p 512 -n 128 -r 3 -o json)"

    RAW_JSON="${raw_json}" PYTHONPATH="." python3 - "${quant}" "${MODEL_DIR}/${file}" "${PEAK_BW_GBS}" "${CSV}" <<'PY'
import json, os, sys
from analysis.metrics import compute_mbu, gguf_decode_weight_gb, max_decode_tps

quant, path, peak_bw, csv_path = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
rows = json.loads(os.environ["RAW_JSON"])

file_size_gb = os.path.getsize(path) / 1e9
streamed_gb = gguf_decode_weight_gb(path)
prefill_tps = next(r["avg_ts"] for r in rows if r["n_prompt"] > 0)
decode_tps = next(r["avg_ts"] for r in rows if r["n_gen"] > 0)
ceiling = max_decode_tps(streamed_gb, peak_bw)
mbu = compute_mbu(streamed_gb, decode_tps, peak_bw)

print(f"  {quant:6s} (streamed {streamed_gb:.2f} / {file_size_gb:.2f} GB) | prefill: {prefill_tps:7.1f} tok/s | decode: {decode_tps:6.1f} tok/s | MBU: {mbu:5.1f}% (ceiling {ceiling:.1f})")

with open(csv_path, "a") as f:
    f.write(f"Apple_M4_16GB,Qwen2.5-1.5B,{quant},{file_size_gb:.2f},{streamed_gb:.2f},{prefill_tps:.2f},{decode_tps:.2f},{ceiling:.2f},{mbu:.1f}\n")
PY
}

run_one "FP16"   "qwen2.5-1.5b-instruct-fp16.gguf"
run_one "Q8_0"   "qwen2.5-1.5b-instruct-q8_0.gguf"
run_one "Q4_K_M" "qwen2.5-1.5b-instruct-q4_k_m.gguf"

echo "Saved Apple M4 results to ${CSV}"
