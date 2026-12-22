import os
import struct
import tempfile
import unittest

from analysis.metrics import compute_mbu, gguf_decode_weight_gb, kv_cache_gb, max_decode_tps
from analysis.parse_trace import summarize_trace


def _write_gguf_str(buf: bytearray, text: str):
    raw = text.encode("utf-8")
    buf += struct.pack("<Q", len(raw)) + raw


class TestMetrics(unittest.TestCase):
    def test_mbu_and_ceiling(self):
        # 3.0877 GB streamed FP16 weights on Apple M4 (120 GB/s): 31.23 tok/s -> ~80.4% MBU
        self.assertAlmostEqual(compute_mbu(3.0877, 31.23, 120.0), 80.357, places=2)
        self.assertAlmostEqual(max_decode_tps(1.0, 120.0), 120.0)

    def test_kv_cache_qwen7b(self):
        # Qwen2.5-7B: 28 layers, 4 KV heads, head_dim=128, FP16 (2 bytes)
        gb = kv_cache_gb(batch=32, seq_len=4096, num_layers=28, kv_heads=4, head_dim=128, bytes_per_elem=2)
        self.assertAlmostEqual(gb, 7.516192768, places=4)

        gb_fp8 = kv_cache_gb(batch=32, seq_len=4096, num_layers=28, kv_heads=4, head_dim=128, bytes_per_elem=1)
        self.assertAlmostEqual(gb_fp8, gb / 2.0, places=6)

    def test_gguf_excludes_token_embd(self):
        # Minimal GGUF v3 header with 2 FP16 tensors:
        #   token_embd.weight: 1000 x 1000 FP16 (2 MB) -> excluded
        #   output.weight:     1000 x 1000 FP16 (2 MB) -> included
        buf = bytearray(b"GGUF")
        buf += struct.pack("<IQQ", 3, 2, 0)  # version=3, n_tensors=2, n_kv=0

        for name in ("token_embd.weight", "output.weight"):
            _write_gguf_str(buf, name)
            buf += struct.pack("<IQQ", 2, 1000, 1000)  # ndims=2, dims=(1000, 1000)
            buf += struct.pack("<IQ", 1, 0)            # type=1 (F16), offset=0

        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
            tmp.write(buf)
            path = tmp.name
        try:
            gb = gguf_decode_weight_gb(path)
            self.assertAlmostEqual(gb, 0.002, places=6)  # only output.weight (2 MB)
        finally:
            os.remove(path)

    def test_trace_parser(self):
        fake_events = [
            {"ph": "X", "cat": "kernel", "name": "rocblas_gemm_f16", "dur": 500.0},
            {"ph": "X", "cat": "kernel", "name": "flash_attn_fwd", "dur": 300.0},
            {"ph": "X", "cat": "kernel", "name": "fused_rmsnorm", "dur": 100.0},
            {"ph": "X", "cat": "kernel", "name": "memcpy_async", "dur": 100.0},
            {"ph": "X", "cat": "cpu_op", "name": "ignored_cpu", "dur": 9999.0},
        ]
        summary = summarize_trace(fake_events)
        self.assertEqual(summary["GEMM / Linear"], 500.0)
        self.assertEqual(summary["Attention"], 300.0)
        self.assertEqual(summary["Norm / RoPE / Elementwise"], 100.0)
        self.assertEqual(summary["Other"], 100.0)


if __name__ == "__main__":
    unittest.main()
