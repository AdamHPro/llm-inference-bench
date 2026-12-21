#!/usr/bin/env bash
set -euo pipefail

# Capture a short PyTorch profiler trace from vLLM (prefill + decode) on MI300X,
# then summarize kernel time into results/amd_mi300x/profiler_breakdown.csv.

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
TRACE_DIR="results/amd_mi300x/raw_trace"
OUT_CSV="results/amd_mi300x/profiler_breakdown.csv"

mkdir -p "${TRACE_DIR}"

echo "=== Launching vLLM with PyTorch profiler enabled ==="
VLLM_TORCH_PROFILER_DIR="${TRACE_DIR}" \
    vllm serve "${MODEL}" --port "${PORT}" --dtype bfloat16 --enable-chunked-prefill \
    > results/amd_mi300x/server_profile.log 2>&1 &
PID=$!
trap "kill ${PID} 2>/dev/null || true" EXIT

for _ in $(seq 1 90); do
    if curl -sf "http://localhost:${PORT}/health" >/dev/null; then
        break
    fi
    sleep 2
done

# Start profiler, send a short burst of prompts, then stop profiler
curl -s -X POST "http://localhost:${PORT}/start_profile"
vllm bench serve \
    --host localhost --port "${PORT}" \
    --model "${MODEL}" \
    --dataset-name random \
    --random-input-len 512 \
    --random-output-len 64 \
    --num-prompts 4 \
    --request-rate 2
curl -s -X POST "http://localhost:${PORT}/stop_profile"
sleep 3

kill "${PID}" 2>/dev/null || true
wait "${PID}" 2>/dev/null || true
trap - EXIT

python3 analysis/parse_trace.py "${TRACE_DIR}" "${OUT_CSV}"
echo "Saved profiler breakdown to ${OUT_CSV}"
