# Small helper functions for LLM inference roofline / memory math.


def compute_mbu(model_size_gb: float, decode_tok_s: float, peak_bw_gbs: float) -> float:
    """Model Bandwidth Utilization (%) during batch-1 decode."""
    if peak_bw_gbs <= 0:
        return 0.0
    used_bw = model_size_gb * decode_tok_s
    return (used_bw / peak_bw_gbs) * 100.0


def max_decode_tps(model_size_gb: float, peak_bw_gbs: float) -> float:
    """Theoretical upper bound on batch-1 decode speed if 100% memory-bound."""
    if model_size_gb <= 0:
        return 0.0
    return peak_bw_gbs / model_size_gb


def kv_cache_gb(
    batch: int,
    seq_len: int,
    num_layers: int,
    kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> float:
    """KV-cache memory footprint in GB (factor 2 is for K and V)."""
    total_bytes = 2 * batch * seq_len * num_layers * kv_heads * head_dim * bytes_per_elem
    return total_bytes / 1e9
