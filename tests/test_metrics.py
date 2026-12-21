import unittest
from analysis.metrics import compute_mbu, kv_cache_gb, max_decode_tps
from analysis.parse_trace import summarize_trace


class TestMetrics(unittest.TestCase):
    def test_mbu_and_ceiling(self):
        # 1.0 GB Q4 model on Apple M4 (120 GB/s): 90 tok/s -> 75% MBU
        self.assertAlmostEqual(compute_mbu(1.0, 90.0, 120.0), 75.0)
        self.assertAlmostEqual(max_decode_tps(1.0, 120.0), 120.0)

    def test_kv_cache_qwen7b(self):
        # Qwen2.5-7B: 28 layers, 4 KV heads, head_dim=128, FP16 (2 bytes)
        # batch=32, seq_len=4096 -> ~7.52 GB
        gb = kv_cache_gb(batch=32, seq_len=4096, num_layers=28, kv_heads=4, head_dim=128, bytes_per_elem=2)
        self.assertAlmostEqual(gb, 7.516192768, places=4)

        # FP8 KV-cache cuts memory exactly in half
        gb_fp8 = kv_cache_gb(batch=32, seq_len=4096, num_layers=28, kv_heads=4, head_dim=128, bytes_per_elem=1)
        self.assertAlmostEqual(gb_fp8, gb / 2.0, places=6)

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
