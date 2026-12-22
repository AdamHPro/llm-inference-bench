# Small helper functions for LLM inference roofline / memory math.

import struct

# GGUF ggml_type id -> (elements_per_block, bytes_per_block)
_GGML_BLOCK_SIZES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    30: (1, 2),     # BF16
}


def compute_mbu(streamed_gb: float, decode_tok_s: float, peak_bw_gbs: float) -> float:
    """Model Bandwidth Utilization (%) during batch-1 decode."""
    if peak_bw_gbs <= 0:
        return 0.0
    used_bw = streamed_gb * decode_tok_s
    return (used_bw / peak_bw_gbs) * 100.0


def max_decode_tps(streamed_gb: float, peak_bw_gbs: float) -> float:
    """Theoretical upper bound on batch-1 decode speed if 100% memory-bound."""
    if streamed_gb <= 0:
        return 0.0
    return peak_bw_gbs / streamed_gb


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


def gguf_decode_weight_gb(path: str) -> float:
    """
    Read a GGUF header and sum all tensor bytes streamed per decode token.
    Excludes `token_embd.weight` because decode only looks up one row (~3 KB),
    while keeping `output.weight` (lm_head) and all transformer layers.
    """
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_str(f) -> str:
        length = struct.unpack("<Q", f.read(8))[0]
        return f.read(length).decode("utf-8", errors="replace")

    def skip_val(f, vtype: int):
        if vtype in scalar_sizes:
            f.read(scalar_sizes[vtype])
        elif vtype == 8:
            read_str(f)
        elif vtype == 9:
            elem_type, count = struct.unpack("<IQ", f.read(12))
            for _ in range(count):
                skip_val(f, elem_type)

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        for _ in range(n_kv):
            read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            skip_val(f, vtype)

        streamed_bytes = 0
        for _ in range(n_tensors):
            name = read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            ttype, _offset = struct.unpack("<IQ", f.read(12))

            if name == "token_embd.weight":
                continue

            nelems = 1
            for d in dims:
                nelems *= d
            block_elems, block_bytes = _GGML_BLOCK_SIZES[ttype]
            streamed_bytes += (nelems // block_elems) * block_bytes

    return streamed_bytes / 1e9
