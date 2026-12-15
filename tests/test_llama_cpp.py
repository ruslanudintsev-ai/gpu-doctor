from __future__ import annotations

import unittest
from typing import Any, Dict, List, Tuple
from unittest import mock

from gpu_doctor.benchmark import run_llama_cpp_benchmark
from gpu_doctor.llama_cpp import (
    LlamaCppClient,
    LlamaCppError,
    LlamaCppInfo,
    probe_llama_cpp,
)


class StubLlamaClient(LlamaCppClient):
    def __init__(self, responses: Dict[str, Any]) -> None:
        super().__init__("http://127.0.0.1:8080/")
        self.responses = responses
        self.calls: List[Tuple[str, Any]] = []

    def _request(self, path: str, payload: Any = None) -> Dict[str, Any]:
        self.calls.append((path, payload))
        value = self.responses[path]
        if isinstance(value, Exception):
            raise value
        return value


class LlamaCppInfoTests(unittest.TestCase):
    def test_info_parses_props_and_models(self) -> None:
        client = StubLlamaClient(
            {
                "/health": {"status": "ok"},
                "/props": {
                    "model_path": "C:\\models\\qwen2.5-7b-q4_k_m.gguf",
                    "model_alias": "qwen2.5",
                    "default_generation_settings": {"n_ctx": 8192},
                    "total_slots": 4,
                    "build_info": "b4500",
                },
                "/v1/models": {
                    "data": [
                        {
                            "id": "qwen2.5",
                            "meta": {"n_params": 7615616512, "size": 4683073952},
                        }
                    ]
                },
            }
        )
        info = client.info()
        self.assertEqual(info.host, "http://127.0.0.1:8080")
        self.assertEqual(info.display_name, "qwen2.5")
        self.assertEqual(info.n_ctx, 8192)
        self.assertEqual(info.total_slots, 4)
        self.assertEqual(info.build_info, "b4500")
        self.assertEqual(info.n_params, 7615616512)
        self.assertEqual(info.model_size_bytes, 4683073952)
        self.assertEqual([path for path, _ in client.calls], ["/health", "/props", "/v1/models"])

    def test_display_name_falls_back_to_model_path(self) -> None:
        client = StubLlamaClient(
            {
                "/health": {"status": "ok"},
                "/props": {
                    "model_path": "C:\\models\\llama-3.2-3b-instruct-q4_k_m.gguf",
                    "default_generation_settings": {"n_ctx": 4096},
                    "total_slots": 1,
                },
                "/v1/models": {"data": []},
            }
        )
        info = client.info()
        self.assertEqual(info.display_name, "llama-3.2-3b-instruct-q4_k_m.gguf")
        self.assertEqual(info.n_ctx, 4096)
        self.assertEqual(info.total_slots, 1)

    def test_models_endpoint_failure_does_not_break_info(self) -> None:
        client = StubLlamaClient(
            {
                "/health": {"status": "ok"},
                "/props": {"model_alias": "tiny", "default_generation_settings": {"n_ctx": 2048}},
                "/v1/models": LlamaCppError("not found"),
            }
        )
        info = client.info()
        self.assertEqual(info.display_name, "tiny")
        self.assertIsNone(info.n_params)

    def test_completion_payload(self) -> None:
        client = StubLlamaClient({"/completion": {"content": "hi"}})
        client.completion("hello", n_predict=16)
        path, payload = client.calls[0]
        self.assertEqual(path, "/completion")
        self.assertEqual(
            payload,
            {"prompt": "hello", "n_predict": 16, "temperature": 0.0, "stream": False},
        )

    def test_health_loading_error_propagates(self) -> None:
        client = StubLlamaClient({"/health": LlamaCppError("llama.cpp server returned HTTP 503")})
        with self.assertRaises(LlamaCppError):
            client.info()


class LlamaCppBenchmarkTests(unittest.TestCase):
    def test_uses_server_timings(self) -> None:
        client = StubLlamaClient(
            {
                "/completion": {
                    "content": "...",
                    "timings": {
                        "predicted_n": 20,
                        "predicted_ms": 500.0,
                        "predicted_per_second": 40.0,
                    },
                }
            }
        )
        result = run_llama_cpp_benchmark(
            client, model="qwen2.5", tokens=20, num_ctx=8192
        )
        self.assertEqual(result.model, "qwen2.5")
        self.assertEqual(result.num_ctx, 8192)
        self.assertEqual(result.generated_tokens, 20)
        self.assertAlmostEqual(result.eval_duration_s, 0.5)
        self.assertAlmostEqual(result.tokens_per_second or 0, 40.0)

    def test_falls_back_to_tokens_predicted(self) -> None:
        client = StubLlamaClient({"/completion": {"tokens_predicted": 12}})
        result = run_llama_cpp_benchmark(client, tokens=12)
        self.assertEqual(result.generated_tokens, 12)
        self.assertIsNotNone(result.tokens_per_second)


class ProbeTests(unittest.TestCase):
    def test_probe_returns_info(self) -> None:
        info = LlamaCppInfo(host="http://127.0.0.1:8080", model_alias="qwen")
        with mock.patch("gpu_doctor.llama_cpp.LlamaCppClient.info", return_value=info):
            self.assertIs(probe_llama_cpp(), info)

    def test_probe_returns_none_on_error(self) -> None:
        with mock.patch(
            "gpu_doctor.llama_cpp.LlamaCppClient.info",
            side_effect=LlamaCppError("connection refused"),
        ):
            self.assertIsNone(probe_llama_cpp("http://127.0.0.1:9999"))


if __name__ == "__main__":
    unittest.main()
