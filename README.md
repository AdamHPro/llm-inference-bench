# llm-inference-bench

[![CI](https://github.com/AdamHPro/llm-inference-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/AdamHPro/llm-inference-bench/actions/workflows/ci.yml)

Small, self-contained benchmark repo to study what actually limits LLM inference speed: **memory bandwidth during decode**, **serving settings in vLLM**, and **kernel fusion in Triton**.

Built as a practical companion to [`cross-arch-gemm`](https://github.com/AdamHPro/cross-arch-gemm).

---

## 1. Local Baseline: Quantization & MBU on Apple M4 (16 GB)

To verify why batch-1 decode is memory-bandwidth bound, I benchmarked `Qwen2.5-1.5B-Instruct` with `llama.cpp` (`llama-bench`, Metal backend) at three precisions against Apple M4's **120 GB/s** unified memory bandwidth.

Because `token_embd.weight` is only indexed by a single row (~3 KB) per generated token rather than streamed in full, the GGUF parser in `analysis/metrics.py` excludes it from the streamed weight size (keeping all transformer layers + `output.weight`):

| Quantization | File Size | Streamed Weights | Prefill (`pp512`) | Decode (`tg128`) | Ceiling (`120 GB/s / streamed`) | MBU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP16` | 3.56 GB | 3.09 GB | 936.7 tok/s | 31.2 tok/s | 38.9 tok/s | **80.4%** |
| `Q8_0` | 1.89 GB | 1.64 GB | 899.7 tok/s | 54.4 tok/s | 73.1 tok/s | **74.4%** |
| `Q4_K_M` | 1.12 GB | 0.98 GB | 874.0 tok/s | **82.4 tok/s** | 122.4 tok/s | **67.3%** |

![Apple M4 Quantization and MBU](figures/m4_quantization_mbu.png)

What the numbers show:
- **Decode scales almost linearly with weight size** (`31.2 -> 82.4 tok/s`, **2.64x faster** from `FP16` to `Q4_K_M`), because each generated token streams all layer weights and `lm_head` from memory.
- **Prefill barely moves** (`937 -> 874 tok/s`) because processing 512 tokens at once is compute-bound, and 4-bit weights add a small dequantization cost.
- **FP16 reaches 80.4% MBU** on Apple M4 Metal; `Q4_K_M` drops slightly to **67.3% MBU** due to on-the-fly 4-bit unpacking overhead.

---

## 2. NVIDIA L4 Suite (vLLM + Profiler + Triton)

The CUDA / NVIDIA L4 scripts are ready to run in one GPU session (`Qwen/Qwen2.5-7B-Instruct`, 24 GB GDDR6, 300 GB/s, Ada `sm_89` with native FP8 Tensor Cores):

- **vLLM serving sweep (`scripts/run_vllm_l4.sh`):** benchmarks `vllm bench serve` across `QPS = 1, 4, 12` for 4 configurations:
  1. `bf16_eager` (`--dtype bfloat16 --enforce-eager`) — baseline without CUDA Graphs,
  2. `bf16_opt` (CUDA Graphs + `--enable-chunked-prefill`),
  3. `fp8` (`--quantization fp8 --enable-chunked-prefill`),
  4. `fp8_kv` (`--quantization fp8 --kv-cache-dtype fp8 --enable-chunked-prefill`).
- **Profiler breakdown (`scripts/run_vllm_profile.sh` + `analysis/parse_trace.py`):** captures a PyTorch profiler trace from vLLM (`VLLM_TORCH_PROFILER_DIR`) and groups GPU kernel time into GEMM, Attention, Norm/RoPE/Elementwise, and Other.
- **Fused Triton kernel (`triton/fused_rmsnorm.py`):** fuses `x + residual` and `RMSNorm` into a single pass over VRAM, validated against PyTorch (`max_abs_err < 1e-2` in FP16) and benchmarked in GB/s against PyTorch eager and `torch.compile`.

Once executed on NVIDIA L4, running `python3 analysis/plot_all.py` automatically generates `l4_vllm_pareto.png`, `l4_profiler_breakdown.png`, and `l4_triton_rmsnorm.png` from `results/nvidia_l4/`.

---

## Quick Start

### On macOS (Apple Silicon)
```bash
brew install llama.cpp
./scripts/run_m4_llamacpp.sh          # downloads Qwen2.5-1.5B GGUFs into models/ and runs llama-bench
python3 analysis/plot_all.py          # regenerates figures/m4_quantization_mbu.png
python3 -m unittest discover -s tests
```

### On NVIDIA L4 (CUDA + vLLM, e.g. Google Colab)
```bash
./scripts/run_vllm_l4.sh              # 4 vLLM configs -> results/nvidia_l4/vllm_bench.csv
./scripts/run_vllm_profile.sh         # trace capture + summary -> profiler_breakdown.csv
python3 triton/fused_rmsnorm.py       # Triton vs PyTorch -> triton_rmsnorm.csv
python3 analysis/plot_all.py          # generates all NVIDIA L4 plots
```

---

## Repo Layout

- `analysis/metrics.py` — MBU, decode bandwidth ceiling, and KV-cache size helpers.
- `analysis/parse_trace.py` — parses vLLM/PyTorch JSON traces into 4 kernel categories.
- `analysis/plot_all.py` — plots all available CSVs into `figures/`.
- `triton/fused_rmsnorm.py` — fused `RMSNorm + Residual` kernel in Triton.
- `scripts/` — runnable scripts for Apple M4 (`llama.cpp`) and NVIDIA L4 (`vLLM`).
- `docs/CONCEPTS_EXPLAINED.md` — short notes on prefill/decode, MBU, TTFT/TPOT, FP8, and fusion.
