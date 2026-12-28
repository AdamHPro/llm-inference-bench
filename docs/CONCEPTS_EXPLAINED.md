# LLM Inference Concepts (Short Notes)

A one-page summary of the ideas behind this repo.

## 1. Prefill vs Decode

Generating text with a Transformer has two very different phases:

- **Prefill** processes all prompt tokens in parallel (for example 512 tokens at once). This turns into large matrix multiplications (GEMMs), so it is usually **compute-bound**.
- **Decode** generates one token at a time. For every new token, the GPU (or CPU) has to read **all model weights** plus the **KV-cache** from memory, do a small matrix-vector product (GEMV), and output one token. At small batch sizes, decode is **memory-bandwidth bound**.

## 2. MBU (Model Bandwidth Utilization)

Because batch-1 decode reads all active layer weights (plus `output.weight` / `lm_head`) once per token, the theoretical speed limit is:

$$\text{Max Decode (tok/s)} \approx \frac{\text{Memory Bandwidth (GB/s)}}{\text{Streamed Weights (GB)}}$$

Note that `token_embd.weight` is **excluded** from streamed weights: during decode, the model only looks up a single row (~3 KB) for the current token instead of scanning the full embedding table. Counting the raw file size would artificially inflate MBU (on `Qwen2.5-1.5B` FP16, `token_embd.weight` is 0.47 GB out of 3.56 GB).

For example, **0.98 GB** of streamed `Q4_K_M` weights on an Apple M4 (**120 GB/s**) cannot exceed ~**122 tok/s** at batch 1.
**MBU** measures how close we get to that ceiling:

$$\text{MBU} = \frac{\text{Streamed Weights (GB)} \times \text{Measured Decode (tok/s)}}{\text{Memory Bandwidth (GB/s)}}$$

This also explains why quantization (`FP16 -> Q8 -> Q4` or `BF16 -> FP8`) speeds up decode almost linearly: smaller weights mean fewer bytes moved per token.

## 3. Serving Metrics (TTFT and TPOT)

- **TTFT (Time To First Token):** how long the user waits before the first token appears (driven by prefill + queueing).
- **TPOT (Time Per Output Token):** average delay between consecutive generated tokens (driven by decode).
- **Throughput (tok/s):** total tokens generated per second across all concurrent requests. Increasing batch size improves throughput, up to the point where TPOT starts rising.

## 4. The 4 vLLM Knobs Tested Here

1. **CUDA Graphs:** capture the decode kernel sequence once and replay it as a single graph, removing CPU kernel-launch overhead between small ops.
2. **Chunked Prefill:** split long prompts into smaller chunks so a long prompt does not stall decode steps for other users.
3. **FP8 Weights & Activations:** halves weight memory traffic and uses native FP8 Tensor Cores on NVIDIA L4 (Ada `sm_89`).
4. **FP8 KV-Cache:** halves KV-cache memory (`2 * batch * seq * layers * kv_heads * head_dim * bytes`), allowing larger batches or longer contexts before running out of VRAM.

## 5. Why Kernel Fusion Matters (`triton/fused_rmsnorm.py`)

Elementwise layers like `x = x + residual` followed by `RMSNorm(x)` do very few FLOPs per byte. Running them separately forces the GPU to write `x + residual` out to VRAM and immediately read it back. Fusing both into one Triton kernel keeps the intermediate tensor in registers/SRAM and cuts memory traffic roughly in half.
