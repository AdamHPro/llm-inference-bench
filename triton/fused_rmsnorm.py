"""
Fused RMSNorm + Residual Add in Triton (y = RMSNorm(x + residual) * weight).

In standard PyTorch eager mode, `x = x + residual` writes the full tensor back to
HBM, then RMSNorm reads it again. Fusing both into one Triton kernel cuts memory
traffic from 4 tensor passes down to 2 reads + 2 writes (or 1 write if residual
update is fused in-place).
"""

import argparse
import csv
import os
import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr, res_ptr, w_ptr, y_ptr,
    stride_x, stride_res, stride_y,
    D, eps,
    BLOCK_D: tl.constexpr,
):
    # Each Triton program handles one token (one row of length D)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    h = x + r
    mean_sq = tl.sum(h * h, axis=0) / D
    inv_rms = tl.rsqrt(mean_sq + eps)
    y = h * inv_rms * w

    tl.store(res_ptr + row * stride_res + cols, h.to(tl.float16), mask=mask)
    tl.store(y_ptr + row * stride_y + cols, y.to(tl.float16), mask=mask)


def triton_fused_rmsnorm(x: torch.Tensor, res: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    rows, D = x.shape
    y = torch.empty_like(x)
    block_d = triton.next_power_of_2(D)
    fused_add_rmsnorm_kernel[(rows,)](
        x, res, weight, y,
        x.stride(0), res.stride(0), y.stride(0),
        D, eps,
        BLOCK_D=block_d,
    )
    return y


def eager_rmsnorm(x: torch.Tensor, res: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    h = x + res
    inv_rms = torch.rsqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return (h.float() * inv_rms).to(x.dtype) * weight


def benchmark(hidden_dim: int, csv_path: str):
    torch.manual_seed(0)
    compiled_fn = torch.compile(eager_rmsnorm)
    weight = torch.ones(hidden_dim, device="cuda", dtype=torch.float16)

    # Numerical check on B=32
    x_t = torch.randn((32, hidden_dim), device="cuda", dtype=torch.float16)
    r_t = torch.randn((32, hidden_dim), device="cuda", dtype=torch.float16)
    ref = eager_rmsnorm(x_t, r_t, weight)
    out = triton_fused_rmsnorm(x_t, r_t.clone(), weight)
    max_err = (out - ref).abs().max().item()
    print(f"Numerical check (B=32, D={hidden_dim}): max_abs_err = {max_err:.2e}")
    assert max_err < 1e-2, f"Mismatch too large: {max_err}"

    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch_tokens", "hidden_dim", "impl", "time_us", "bw_gbs"])

        for batch in [1, 8, 32, 128, 512, 2048]:
            x = torch.randn((batch, hidden_dim), device="cuda", dtype=torch.float16)
            res = torch.randn((batch, hidden_dim), device="cuda", dtype=torch.float16)

            # Effective bytes moved for fused op: read x, read res, write res, write y (4 * B * D * 2B)
            bytes_moved = 4 * batch * hidden_dim * 2

            for name, fn in [
                ("pytorch_eager", lambda: eager_rmsnorm(x, res, weight)),
                ("torch_compile", lambda: compiled_fn(x, res, weight)),
                ("triton_fused",  lambda: triton_fused_rmsnorm(x, res, weight)),
            ]:
                ms = triton.testing.do_bench(fn, warmup=25, rep=100)
                bw_gbs = bytes_moved / (ms * 1e-3) / 1e9
                print(f"B={batch:4d} | {name:14s} | {ms * 1000:7.2f} us | {bw_gbs:7.1f} GB/s")
                w.writerow([batch, hidden_dim, name, f"{ms * 1000:.2f}", f"{bw_gbs:.1f}"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=4096)
    p.add_argument("--csv", type=str, default="results/amd_mi300x/triton_rmsnorm.csv")
    args = p.parse_args()
    benchmark(args.dim, args.csv)
