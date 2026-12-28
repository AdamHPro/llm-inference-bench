#!/usr/bin/env bash
set -euo pipefail

# Run 4 vLLM serving configs on an NVIDIA L4 (24 GB GDDR6, 300 GB/s, Ada sm_89)
# and save summary metrics to CSV.

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
PEAK_BW_GBS="${PEAK_BW_GBS:-300.0}"
OUT_DIR="results/nvidia_l4"
CSV="${OUT_DIR}/vllm_bench.csv"
TMP_JSON_DIR="${OUT_DIR}/raw_bench_json"

mkdir -p "${OUT_DIR}" "${TMP_JSON_DIR}"
rm -f "${CSV}"
echo "config,qps,ttft_ms,tpot_ms,throughput_tok_s,mbu_pct" > "${CSV}"

# Streamed decode weights for Qwen2.5-7B (excl. ~1.09 GB BF16 embed_tokens lookup):
# ~14.1 GB in BF16, ~7.1 GB in FP8.
run_config() {
    local name="$1"
    local weight_gb="$2"
    shift 2
    local extra_args=("$@")

    echo "=== Starting vLLM server: ${name} ==="
    vllm serve "${MODEL}" \
        --port "${PORT}" \
        --max-model-len 4096 \
        --gpu-memory-utilization 0.90 \
        --disable-log-requests \
        "${extra_args[@]}" \
        > "${OUT_DIR}/server_${name}.log" 2>&1 &
    local pid=$!
    trap "kill ${pid} 2>/dev/null || true" EXIT

    # Wait until the server is ready
    for _ in $(seq 1 90); do
        if curl -sf "http://localhost:${PORT}/health" >/dev/null; then
            break
        fi
        sleep 2
    done

    for qps in 1 4 12; do
        local out_json="${TMP_JSON_DIR}/${name}_qps${qps}.json"
        echo "--- Benchmarking ${name} @ ${qps} req/s ---"
        vllm bench serve \
            --host localhost --port "${PORT}" \
            --model "${MODEL}" \
            --dataset-name random \
            --random-input-len 512 \
            --random-output-len 128 \
            --num-prompts 60 \
            --request-rate "${qps}" \
            --save-result \
            --result-dir "${TMP_JSON_DIR}" \
            --result-filename "${name}_qps${qps}.json"

        PYTHONPATH="." python3 - "${out_json}" "${name}" "${qps}" "${weight_gb}" "${PEAK_BW_GBS}" "${CSV}" <<'PY'
import json, sys
from analysis.metrics import compute_mbu

json_path, name, qps, weight_gb, peak_bw, csv_path = sys.argv[1:]
with open(json_path) as f:
    d = json.load(f)

ttft = d.get("mean_ttft_ms", 0.0)
tpot = d.get("mean_tpot_ms", 0.0)
tps = d.get("output_throughput", 0.0)
decode_tps_single = (1000.0 / tpot) if tpot > 0 else 0.0
mbu = compute_mbu(float(weight_gb), decode_tps_single, peak_bw_gbs=float(peak_bw))

with open(csv_path, "a") as out:
    out.write(f"{name},{qps},{ttft:.2f},{tpot:.2f},{tps:.2f},{mbu:.2f}\n")
PY
    done

    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
    trap - EXIT
}

run_config "bf16_eager" 14.1 --dtype bfloat16 --enforce-eager
run_config "bf16_opt"   14.1 --dtype bfloat16 --enable-chunked-prefill
run_config "fp8"         7.1 --quantization fp8 --enable-chunked-prefill
run_config "fp8_kv"      7.1 --quantization fp8 --kv-cache-dtype fp8 --enable-chunked-prefill

echo "Saved NVIDIA L4 vLLM results to ${CSV}"
