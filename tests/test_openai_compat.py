from __future__ import annotations

import unittest
from typing import Any, Dict, List, Tuple
from unittest import mock

from gpu_doctor.benchmark import run_openai_benchmark
from gpu_doctor.openai_compat import (
    OpenAICompatClient,
    OpenAICompatError,
    OpenAICompatInfo,
    OpenAICompatModel,
    probe_openai_compat,
)


class StubOpenAIClient(OpenAICompatClient):
    def __init__(self, responses: Dict[str, Any]) -> None:
        super().__init__("http://127.0.0.1:1234/")
        self.responses = responses
        self.calls: List[Tuple[str, Any]] = []

    def _request(self, path: str, payload: Any = None) -> Dict[str, Any]:
        self.calls.append((path, payload))
        value = self.responses[path]
        if isinstance(value, Exception):
            raise value
        return value


class OpenAICompatInfoTests(unittest.TestCase):
    def test_lmstudio_metadata(self) -> None:
        client = StubOpenAIClient(
            {
                "/api/v0/models": {
                    "data": [
                        {
                            "id": "qwen2.5-7b",
                            "state": "not-loaded",
                            "max_context_length": 32768,
                        },
                        {
                            "id": "llama-3.2-3b",
                            "state": "loaded",
                            "max_context_length": 131072,
                            "loaded_context_length": 8192,
                        },
                    ]
                }
            }
        )
        info = client.info("lmstudio")
        self.assertEqual(info.kind, "lmstudio")
        self.assertEqual(info.host, "http://127.0.0.1:1234")
        self.assertEqual(info.loaded_model, "llama-3.2-3b")
        self.assertEqual(info.display_model(), "llama-3.2-3b")
        selected = info.selected_model_details()
        assert selected is not None
        self.assertEqual(selected.loaded_context_length, 8192)
        self.assertEqual(selected.max_context_length, 131072)
        self.assertEqual(info.to_dict()["models"][1]["id"], "llama-3.2-3b")

    def test_lmstudio_falls_back_to_v1_models(self) -> None:
        client = StubOpenAIClient(
            {
                "/api/v0/models": OpenAICompatError("Runtime returned HTTP 404 for /api/v0/models"),
                "/v1/models": {"data": [{"id": "model-a"}]},
            }
        )
        info = client.info("lmstudio")
        self.assertIsNone(info.loaded_model)
        self.assertEqual(info.display_model(), "model-a")
        self.assertEqual([path for path, _ in client.calls], ["/api/v0/models", "/v1/models"])

    def test_lmstudio_network_error_does_not_fallback(self) -> None:
        client = StubOpenAIClient(
            {
                "/api/v0/models": OpenAICompatError("Cannot reach runtime: connection refused"),
                "/v1/models": {"data": [{"id": "model-a"}]},
            }
        )
        with self.assertRaises(OpenAICompatError):
            client.info("lmstudio")
        self.assertEqual([path for path, _ in client.calls], ["/api/v0/models"])

    def test_vllm_metadata(self) -> None:
        client = StubOpenAIClient(
            {
                "/v1/models": {
                    "data": [{"id": "meta-llama/Llama-3.1-8B", "max_model_len": 131072}]
                }
            }
        )
        info = client.info("vllm")
        self.assertEqual(info.loaded_model, "meta-llama/Llama-3.1-8B")
        selected = info.selected_model_details()
        assert selected is not None
        self.assertEqual(selected.max_context_length, 131072)

    def test_chat_completion_payload(self) -> None:
        client = StubOpenAIClient(
            {"/v1/chat/completions": {"usage": {"completion_tokens": 4}}}
        )
        client.chat_completion("qwen", "hello", max_tokens=8)
        path, payload = client.calls[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload["model"], "qwen")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(payload["max_tokens"], 8)
        self.assertFalse(payload["stream"])


class ProbeTests(unittest.TestCase):
    def test_probe_returns_info(self) -> None:
        info = OpenAICompatInfo(kind="lmstudio", host="http://127.0.0.1:1234")
        with mock.patch("gpu_doctor.openai_compat.OpenAICompatClient.info", return_value=info):
            self.assertIs(probe_openai_compat("lmstudio"), info)

    def test_probe_returns_none_on_error(self) -> None:
        with mock.patch(
            "gpu_doctor.openai_compat.OpenAICompatClient.info",
            side_effect=OpenAICompatError("connection refused"),
        ):
            self.assertIsNone(probe_openai_compat("vllm"))


class OpenAIBenchmarkTests(unittest.TestCase):
    def test_run_openai_benchmark_uses_usage(self) -> None:
        class Client:
            def chat_completion(self, model: str, prompt: str, max_tokens: int = 32) -> Dict[str, Any]:
                return {"usage": {"completion_tokens": 16, "prompt_tokens": 5}}

        with mock.patch("gpu_doctor.benchmark.time.perf_counter", side_effect=[10.0, 12.0]):
            result = run_openai_benchmark(Client(), "qwen", tokens=16)
        self.assertEqual(result.model, "qwen")
        self.assertEqual(result.generated_tokens, 16)
        self.assertAlmostEqual(result.wall_time_s, 2.0)
        self.assertAlmostEqual(result.tokens_per_second or 0, 8.0)
        self.assertEqual(result.runs, 1)


if __name__ == "__main__":
    unittest.main()
