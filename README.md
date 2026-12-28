# llm-inference-bench

[![CI](https://github.com/AdamHPro/llm-inference-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/AdamHPro/llm-inference-bench/actions/workflows/ci.yml)

Small, self-contained benchmark repo to study what actually limits LLM inference speed: **memory bandwidth during decode**, **serving optimizations in vLLM**, and **kernel fusion in Triton**.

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

## 2. Serving Benchmark: vLLM on NVIDIA L4 (24 GB GDDR6, 300 GB/s)

Measured `Qwen/Qwen2.5-7B-Instruct` (`512` input / `128` output tokens, `60` prompts) with `vllm bench serve` across 4 configurations and 3 arrival rates (`QPS = 1, 4, 12`) on an NVIDIA L4 (Ada `sm_89` with native FP8 Tensor Cores):

| Config | Flags | QPS=1 TPOT | QPS=1 MBU | QPS=4 TTFT | QPS=12 TPOT | QPS=12 Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` | `--dtype bfloat16 --enforce-eager` | 69.0 ms | 68.1% | 329.7 ms | 78.4 ms | 521.6 tok/s |
| `bf16_opt` | `+ CUDA Graphs + chunked prefill` | 67.9 ms | **69.3%** | 199.8 ms | 76.4 ms | 532.5 tok/s |
| `fp8` | `--quantization fp8` | 38.3 ms | 61.9% | 114.1 ms | 47.1 ms | 718.1 tok/s |
| **`fp8_kv`** | **`+ --kv-cache-dtype fp8`** | **37.9 ms** | 62.5% | **109.6 ms** | **42.8 ms** | **750.4 tok/s** |

![NVIDIA L4 vLLM Pareto and TTFT](figures/l4_vllm_pareto.png)

What the numbers show:
- **CUDA Graphs + Chunked Prefill (`bf16_opt`)** cut QPS=4 TTFT by **39%** (`330 -> 200 ms`) and keep TPOT flat under moderate load (`82 -> 69 ms`).
- **FP8 weights + activations (`fp8`)** nearly **halve per-token latency** (`67.9 -> 38.3 ms`, **1.77x faster decode**) and push QPS=12 throughput up by **+35%** (`533 -> 718 tok/s`).
- **FP8 KV-cache (`fp8_kv`)** shows its benefit under high concurrency (`QPS=12`), cutting TPOT another **9%** (`47.1 -> 42.8 ms`) and reaching **750.4 tok/s** (**+44% throughput at ~half the latency** vs `bf16_eager`).

---

## 3. Kernel Fusion: Fused `RMSNorm + Residual` in Triton (NVIDIA L4)

`triton/fused_rmsnorm.py` fuses `x + residual` and `RMSNorm` into a single pass over VRAM (`D = 4096`, FP16), validated against PyTorch eager and benchmarked against both eager and `torch.compile`:

| Batch (tokens) | Data Moved | PyTorch eager | `torch.compile` | **Triton fused** | Speedup vs eager |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | 32 KB | 24.63 µs (1.3 GB/s) | 5.88 µs (5.6 GB/s) | **5.80 µs (5.7 GB/s)** | **4.2x** |
| `8` | 256 KB | 29.80 µs (8.8 GB/s) | 4.76 µs (55.1 GB/s) | **4.72 µs (55.5 GB/s)** | **6.3x** |
| `32` | 1 MB | 37.20 µs (28.2 GB/s) | 4.98 µs (210.7 GB/s) | **5.01 µs (209.3 GB/s)** | **7.4x** |
| `512` | 16 MB (< 48 MB L2) | 179.25 µs (93.6 GB/s) | 22.04 µs (761.4 GB/s) | **23.57 µs (711.7 GB/s)** | **7.6x** |
| `2048` | 64 MB (> 48 MB L2) | 1089.06 µs (61.6 GB/s) | 224.71 µs (298.6 GB/s) | **236.93 µs (283.2 GB/s)** | **4.6x** |

![NVIDIA L4 Fused RMSNorm Triton vs PyTorch](figures/l4_triton_rmsnorm.png)

What the numbers show:
- At small decode batches (`B = 1..32`), kernel fusion eliminates Python/CUDA launch overhead and intermediate VRAM round-trips (**4.2x–7.4x faster** than eager, matching `torch.compile`).
- At `B = 512`, the 16 MB working set fits entirely inside the L4's **48 MB L2 cache**, pushing effective bandwidth to **712 GB/s**.
- At `B = 2048`, the 64 MB working set spills into GDDR6, where the fused Triton kernel settles at **283.2 GB/s** — **94.4% of the L4's 300 GB/s GDDR6 peak** (vs 61.6 GB/s in eager mode).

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
python3 triton/fused_rmsnorm.py       # Triton vs PyTorch -> results/nvidia_l4/triton_rmsnorm.csv
./scripts/run_vllm_profile.sh         # optional: PyTorch profiler trace breakdown
python3 analysis/plot_all.py          # regenerates all plots
```

---

## Repo Layout

- `analysis/metrics.py` — MBU, decode bandwidth ceiling, KV-cache size, and GGUF streamed-weight parser.
- `analysis/parse_trace.py` — parses vLLM/PyTorch JSON traces into 4 kernel categories.
- `analysis/plot_all.py` — plots all available CSVs into `figures/`.
- `triton/fused_rmsnorm.py` — fused `RMSNorm + Residual` kernel in Triton.
- `scripts/` — runnable scripts for Apple M4 (`llama.cpp`) and NVIDIA L4 (`vLLM`).
- `docs/CONCEPTS_EXPLAINED.md` — short notes on prefill/decode, MBU, TTFT/TPOT, FP8, and fusion.
