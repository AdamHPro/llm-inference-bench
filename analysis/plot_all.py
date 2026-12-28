# Generate benchmark plots from CSV files in results/.
# Runs locally with Apple M4 data now, and automatically generates the
# NVIDIA L4 plots (vLLM Pareto, profiler breakdown, Triton RMSNorm) once present.

import csv
import os
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_m4_llamacpp():
    rows = load_csv("results/apple_m4/m4_llamacpp.csv")
    if not rows:
        return

    quants = [r["quant"] for r in rows]
    streamed = [float(r["streamed_gb"]) for r in rows]
    prefill = [float(r["prefill_tok_s"]) for r in rows]
    decode = [float(r["decode_tok_s"]) for r in rows]
    ceilings = [float(r["max_decode_tok_s"]) for r in rows]
    mbus = [float(r["mbu_pct"]) for r in rows]

    x = np.arange(len(quants))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))

    # Left: Measured decode speed vs theoretical memory ceiling (120 GB/s / streamed weights)
    b1 = ax1.bar(x - w / 2, decode, w, label="Measured decode (tg128)", color="#2563EB")
    b2 = ax1.bar(x + w / 2, ceilings, w, label="Memory ceiling (120 GB/s / streamed)", color="#CBD5E1")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{q}\n({s:.2f} GB)" for q, s in zip(quants, streamed)])
    ax1.set_ylabel("Decode throughput (tokens/s)")
    ax1.set_title("Apple M4 (16 GB) — Decode vs Memory Ceiling\nQwen2.5-1.5B (batch = 1, excl. token_embd)")
    ax1.set_ylim(0, max(ceilings) * 1.25)
    ax1.legend(loc="upper left", fontsize=8.8)

    # Right: MBU (%) with prefill speed noted on top
    colors = ["#60A5FA", "#3B82F6", "#1D4ED8"]
    bars = ax2.bar(x, mbus, width=0.5, color=colors)
    for bar, m, pf in zip(bars, mbus, prefill):
        ax2.text(bar.get_x() + bar.get_width() / 2, m + 2, f"{m:.1f}%\n(pp512: {pf:.0f} tok/s)",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(quants)
    ax2.set_ylabel("Model Bandwidth Utilization (%)")
    ax2.set_title("Memory Bandwidth Utilization (120 GB/s peak)\nStreamed weights only (excl. token_embd)")
    ax2.set_ylim(0, 102)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "m4_quantization_mbu.png"), dpi=160)
    plt.close()


def plot_vllm_pareto():
    rows = load_csv("results/nvidia_l4/vllm_bench.csv")
    if not rows:
        return

    configs = {}
    for r in rows:
        configs.setdefault(r["config"], []).append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    palette = {
        "bf16_eager": "#94A3B8",
        "bf16_opt":   "#2563EB",
        "fp8":        "#10B981",
        "fp8_kv":     "#7C3AED",
    }

    for cfg, items in configs.items():
        items.sort(key=lambda d: float(d["qps"]))
        tps = [float(i["throughput_tok_s"]) for i in items]
        tpot = [float(i["tpot_ms"]) for i in items]
        ttft = [float(i["ttft_ms"]) for i in items]
        qps = [float(i["qps"]) for i in items]
        col = palette.get(cfg, "#334155")

        ax1.plot(tps, tpot, "-o", lw=2, color=col, label=cfg)
        ax2.plot(qps, ttft, "-o", lw=2, color=col, label=cfg)

    ax1.set_xlabel("Output Throughput (tokens/s)")
    ax1.set_ylabel("Mean TPOT Latency (ms/token)")
    ax1.set_title("NVIDIA L4 vLLM — Latency vs Throughput (Pareto)\nLower-right is better")
    ax1.legend()

    ax2.set_xlabel("Request Arrival Rate (req/s)")
    ax2.set_ylabel("Mean TTFT (ms)")
    ax2.set_title("NVIDIA L4 vLLM — Time To First Token")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "l4_vllm_pareto.png"), dpi=160)
    plt.close()


def plot_profiler_breakdown():
    rows = load_csv("results/nvidia_l4/profiler_breakdown.csv")
    if not rows:
        return

    cats = [r["category"] for r in rows]
    pcts = [float(r["share_pct"]) for r in rows]
    colors = ["#2563EB", "#10B981", "#F59E0B", "#94A3B8"]

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    bars = ax.barh(cats[::-1], pcts[::-1], color=colors[:len(cats)][::-1], height=0.55)
    for bar, p in zip(bars, pcts[::-1]):
        ax.text(p + 1, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%",
                va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, max(pcts) * 1.25)
    ax.set_xlabel("Share of GPU Kernel Time (%)")
    ax.set_title("NVIDIA L4 vLLM — GPU Time Breakdown (PyTorch Profiler)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "l4_profiler_breakdown.png"), dpi=160)
    plt.close()


def plot_triton_rmsnorm():
    rows = load_csv("results/nvidia_l4/triton_rmsnorm.csv")
    if not rows:
        return

    by_impl = {}
    for r in rows:
        by_impl.setdefault(r["impl"], []).append((int(r["batch_tokens"]), float(r["bw_gbs"])))

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    styles = {
        "pytorch_eager": ("#94A3B8", "PyTorch eager"),
        "torch_compile": ("#2563EB", "torch.compile"),
        "triton_fused":  ("#DC2626", "Triton fused RMSNorm+Add"),
    }
    for impl, pts in by_impl.items():
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        col, lbl = styles.get(impl, ("#334155", impl))
        ax.plot(xs, ys, "-o", lw=2, color=col, label=lbl)

    ax.axhline(300.0, linestyle="--", lw=1.4, color="#64748B", label="L4 GDDR6 peak (300 GB/s)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 8, 32, 128, 512, 2048])
    ax.set_xticklabels(["1", "8", "32", "128", "512\n(16 MB < L2)", "2048\n(64 MB > L2)"])
    ax.set_xlabel("Batch Size (tokens, D = 4096, FP16)")
    ax.set_ylabel("Effective Memory Bandwidth (GB/s)")
    ax.set_title("NVIDIA L4 — Fused RMSNorm + Residual Add (Triton vs PyTorch)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "l4_triton_rmsnorm.png"), dpi=160)
    plt.close()


if __name__ == "__main__":
    plot_m4_llamacpp()
    plot_vllm_pareto()
    plot_profiler_breakdown()
    plot_triton_rmsnorm()
    print(f"Plots updated in {FIG_DIR}/")
