from __future__ import annotations

import unittest

from gpu_doctor.kv import estimate_kv_cache, estimate_many


class KvCacheTests(unittest.TestCase):
    def model_info(self) -> dict:
        return {
            "general.architecture": "llama",
            "llama.block_count": 32,
            "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 8,
            "llama.embedding_length": 4096,
        }

    def test_estimate_derived_head_dim(self) -> None:
        estimate = estimate_kv_cache(self.model_info(), 4096)
        self.assertIsNotNone(estimate)
        assert estimate is not None
        # 32 layers * 8 kv heads * (128 + 128) dims * 4096 tokens * 2 bytes
        self.assertEqual(estimate.key_length, 128)
        self.assertEqual(estimate.kv_heads_total, 256)
        self.assertEqual(estimate.total_bytes, 32 * 8 * 256 * 4096 * 2)
        self.assertAlmostEqual(estimate.gib, 0.5)

    def test_q8_halves_cache(self) -> None:
        f16 = estimate_kv_cache(self.model_info(), 4096, "f16")
        q8 = estimate_kv_cache(self.model_info(), 4096, "q8_0")
        assert f16 is not None and q8 is not None
        self.assertAlmostEqual(q8.total_bytes, f16.total_bytes / 2)

    def test_explicit_key_and_value_length(self) -> None:
        info = self.model_info()
        info["llama.attention.key_length"] = 64
        info["llama.attention.value_length"] = 64
        estimate = estimate_kv_cache(info, 1024)
        assert estimate is not None
        self.assertEqual(estimate.key_length, 64)
        self.assertEqual(estimate.value_length, 64)
        self.assertEqual(estimate.total_bytes, 32 * 8 * 128 * 1024 * 2)

    def test_per_layer_kv_heads_list(self) -> None:
        info = self.model_info()
        info["llama.block_count"] = 4
        info["llama.attention.head_count_kv"] = [8, 8, 4, 4]
        estimate = estimate_kv_cache(info, 100)
        assert estimate is not None
        self.assertEqual(estimate.kv_heads_total, 24)
        self.assertEqual(estimate.total_bytes, 24 * 256 * 100 * 2)

    def test_missing_metadata_returns_none(self) -> None:
        self.assertIsNone(estimate_kv_cache({}, 4096))
        self.assertIsNone(estimate_kv_cache({"general.architecture": "llama"}, 4096))
        self.assertIsNone(estimate_kv_cache({"general.architecture": "llama", "llama.block_count": 4}, 4096))

    def test_unknown_dtype_raises(self) -> None:
        with self.assertRaises(ValueError):
            estimate_kv_cache(self.model_info(), 4096, "bfloat99")

    def test_estimate_many_keys(self) -> None:
        estimates = estimate_many(self.model_info(), [2048, 4096])
        self.assertEqual(sorted(estimates), [2048, 4096])
        self.assertAlmostEqual(estimates[2048].gib, 0.25)


if __name__ == "__main__":
    unittest.main()
