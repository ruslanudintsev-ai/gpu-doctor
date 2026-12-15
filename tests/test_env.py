from __future__ import annotations

import unittest
from unittest import mock

from gpu_doctor.env import inspect_environment, read_registry_environment


class EnvironmentTests(unittest.TestCase):
    def test_returns_only_set_and_relevant_keys(self) -> None:
        env = {
            "OLLAMA_NUM_PARALLEL": "2",
            "OLLAMA_KV_CACHE_TYPE": " q8_0 ",
            "OLLAMA_CONTEXT_LENGTH": "",
            "OLLAMA_KEEP_ALIVE": "5m",
            "PATH": "/usr/bin",
        }
        found = inspect_environment(env)
        self.assertEqual(
            found,
            {
                "OLLAMA_NUM_PARALLEL": "2",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "OLLAMA_KEEP_ALIVE": "5m",
            },
        )

    def test_empty_environment(self) -> None:
        self.assertEqual(inspect_environment({}), {})

    def test_explicit_env_ignores_registry(self) -> None:
        with mock.patch(
            "gpu_doctor.env.read_registry_environment",
            return_value={"OLLAMA_MAX_LOADED_MODELS": "3"},
        ):
            self.assertEqual(inspect_environment({"OLLAMA_NUM_PARALLEL": "1"}), {"OLLAMA_NUM_PARALLEL": "1"})

    def test_registry_merged_when_env_is_none(self) -> None:
        with mock.patch("gpu_doctor.env.read_registry_environment", return_value={"OLLAMA_MAX_LOADED_MODELS": "3"}), mock.patch.dict(
            "os.environ", {"OLLAMA_NUM_PARALLEL": "2"}, clear=True
        ):
            found = inspect_environment()
        self.assertEqual(found["OLLAMA_NUM_PARALLEL"], "2")
        self.assertEqual(found["OLLAMA_MAX_LOADED_MODELS"], "3")

    def test_registry_reader_injection(self) -> None:
        found = read_registry_environment(reader=lambda: {"OLLAMA_KEEP_ALIVE": " 10m "})
        self.assertEqual(found, {"OLLAMA_KEEP_ALIVE": "10m"})
        self.assertEqual(read_registry_environment(platform="linux"), {})


if __name__ == "__main__":
    unittest.main()
