from __future__ import annotations

import errno
import unittest

from gpu_doctor.ollama import (
    OllamaClient,
    parse_models,
    parse_running_models,
)


class ParseOllamaTests(unittest.TestCase):
    def test_parse_models(self) -> None:
        payload = {
            "models": [
                {
                    "name": "llama3.2:3b",
                    "size": 2019393189,
                    "details": {"quantization_level": "Q4_K_M"},
                },
                {"size": 123},
            ]
        }
        models = parse_models(payload)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0].name, "llama3.2:3b")
        self.assertEqual(models[0].size_bytes, 2019393189)

    def test_parse_running_models_and_offload(self) -> None:
        payload = {
            "models": [
                {
                    "name": "qwen2.5:7b",
                    "size": 4_000_000_000,
                    "size_vram": 2_000_000_000,
                    "context_length": 16384,
                },
                {
                    "name": "tiny:latest",
                    "size": 1_000_000_000,
                    "size_vram": 1_000_000_000,
                },
            ]
        }
        running = parse_running_models(payload)
        self.assertEqual(len(running), 2)
        self.assertAlmostEqual(running[0].offload_ratio or 0, 0.5)
        self.assertFalse(running[0].fully_on_gpu)
        self.assertEqual(running[0].context_length, 16384)
        self.assertTrue(running[1].fully_on_gpu)

    def test_offload_ratio_unknown_without_size(self) -> None:
        running = parse_running_models({"models": [{"name": "x"}]})[0]
        self.assertIsNone(running.offload_ratio)
        self.assertFalse(running.fully_on_gpu)

    def test_network_error_is_readable(self) -> None:
        import urllib.error

        from gpu_doctor.ollama import _describe_network_error

        refused = urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "refused"))
        self.assertEqual(_describe_network_error(refused), "connection refused (is Ollama running?)")
        win_refused = urllib.error.URLError(OSError(0, "localized"))
        setattr(win_refused.reason, "winerror", 10061)
        self.assertEqual(_describe_network_error(win_refused), "connection refused (is Ollama running?)")

    def test_generate_builds_payload(self) -> None:
        client = OllamaClient("http://localhost:11434/")
        captured = {}

        def fake_request(path, payload=None):
            captured["path"] = path
            captured["payload"] = payload
            return {"eval_count": 10}

        client._request = fake_request  # type: ignore[method-assign]
        client.generate("llama3.2:3b", "hello", num_predict=16, num_ctx=4096)
        self.assertEqual(captured["path"], "/api/generate")
        self.assertEqual(captured["payload"]["model"], "llama3.2:3b")
        self.assertFalse(captured["payload"]["stream"])
        self.assertEqual(captured["payload"]["options"], {"num_predict": 16, "num_ctx": 4096})
        self.assertEqual(client.host, "http://localhost:11434")

    def test_create_model_builds_payload(self) -> None:
        client = OllamaClient("http://localhost:11434")
        captured = {}

        def fake_request(path, payload=None):
            captured["path"] = path
            captured["payload"] = payload
            return {"status": "success"}

        client._request = fake_request  # type: ignore[method-assign]
        status = client.create_model(
            "llama3.2:3b-ctx4096", "llama3.2:3b", {"num_ctx": 4096}
        )
        self.assertEqual(status, "success")
        self.assertEqual(captured["path"], "/api/create")
        self.assertEqual(
            captured["payload"],
            {
                "model": "llama3.2:3b-ctx4096",
                "from": "llama3.2:3b",
                "stream": False,
                "parameters": {"num_ctx": 4096},
            },
        )


if __name__ == "__main__":
    unittest.main()
