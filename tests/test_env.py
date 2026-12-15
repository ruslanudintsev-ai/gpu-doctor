from __future__ import annotations

import unittest

from gpu_doctor.env import inspect_environment


class EnvironmentTests(unittest.TestCase):
    def test_returns_only_set_and_relevant_keys(self) -> None:
        env = {
            "OLLAMA_NUM_PARALLEL": "2",
            "OLLAMA_KV_CACHE_TYPE": " q8_0 ",
            "OLLAMA_CONTEXT_LENGTH": "",
            "PATH": "/usr/bin",
        }
        found = inspect_environment(env)
        self.assertEqual(found, {"OLLAMA_NUM_PARALLEL": "2", "OLLAMA_KV_CACHE_TYPE": "q8_0"})

    def test_empty_environment(self) -> None:
        self.assertEqual(inspect_environment({}), {})


if __name__ == "__main__":
    unittest.main()
