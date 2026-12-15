from __future__ import annotations

import unittest

from gpu_doctor.diagnose import Finding, ScanReport
from gpu_doctor.fixes import recommend_env, render_env_script


def report_with(findings) -> ScanReport:
    return ScanReport(
        gpus=[],
        processes=[],
        gpu_error=None,
        ollama_host="http://127.0.0.1:11434",
        ollama_version="0.40.21",
        ollama_error=None,
        running=[],
        installed=[],
        selected_model=None,
        model_info=None,
        kv_estimates={},
        findings=list(findings),
    )


class RecommendEnvTests(unittest.TestCase):
    def test_context_pressure_recommends_env(self) -> None:
        report = report_with(
            [
                Finding(
                    "warn",
                    "context_pressure",
                    "Context pressure",
                    ["Set context to 4096: `OLLAMA_CONTEXT_LENGTH=4096`."],
                )
            ]
        )
        env = recommend_env(report)
        self.assertEqual(env["OLLAMA_CONTEXT_LENGTH"], "4096")
        self.assertEqual(env["OLLAMA_KV_CACHE_TYPE"], "q8_0")
        self.assertEqual(env["OLLAMA_NUM_PARALLEL"], "1")

    def test_partial_offload_defaults_context(self) -> None:
        env = recommend_env(report_with([Finding("warn", "partial_cpu_offload", "m")]))
        self.assertEqual(env["OLLAMA_CONTEXT_LENGTH"], "4096")
        self.assertEqual(env["OLLAMA_KV_CACHE_TYPE"], "q8_0")

    def test_parallel_and_loaded_models(self) -> None:
        env = recommend_env(
            report_with(
                [
                    Finding("info", "parallel_slots", "p"),
                    Finding("info", "max_loaded_models", "m"),
                ]
            )
        )
        self.assertEqual(env["OLLAMA_NUM_PARALLEL"], "1")
        self.assertEqual(env["OLLAMA_MAX_LOADED_MODELS"], "1")
        self.assertNotIn("OLLAMA_KV_CACHE_TYPE", env)

    def test_context_exceeds_model_uses_limit(self) -> None:
        env = recommend_env(
            report_with(
                [
                    Finding(
                        "warn",
                        "context_exceeds_model",
                        "Configured context exceeds the model's trained context length (8192): OLLAMA_CONTEXT_LENGTH=32768.",
                    )
                ]
            )
        )
        self.assertEqual(env["OLLAMA_CONTEXT_LENGTH"], "8192")

    def test_no_findings_no_env(self) -> None:
        self.assertEqual(recommend_env(report_with([])), {})


class RenderScriptTests(unittest.TestCase):
    def test_powershell_script(self) -> None:
        script = render_env_script(
            {"OLLAMA_NUM_PARALLEL": "1", "OLLAMA_CONTEXT_LENGTH": "4096"}, "powershell"
        )
        self.assertIn(
            "[Environment]::SetEnvironmentVariable('OLLAMA_NUM_PARALLEL', '1', 'User')", script
        )
        self.assertIn(
            "[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH', '4096', 'User')",
            script,
        )
        self.assertIn("Restart Ollama", script)

    def test_bash_script(self) -> None:
        script = render_env_script({"OLLAMA_NUM_PARALLEL": "1"}, "bash")
        self.assertIn("export OLLAMA_NUM_PARALLEL='1'", script)
        self.assertIn("# GPU Doctor recommended Ollama environment", script)

    def test_empty_env_script(self) -> None:
        script = render_env_script({}, "bash")
        self.assertIn("No Ollama environment changes recommended", script)
        self.assertNotIn("export ", script)

    def test_unsupported_shell(self) -> None:
        with self.assertRaises(ValueError):
            render_env_script({}, "fish")

    def test_quotes_are_escaped(self) -> None:
        script = render_env_script({"OLLAMA_MODELS": "it's"}, "powershell")
        self.assertIn("'it''s'", script)


if __name__ == "__main__":
    unittest.main()
