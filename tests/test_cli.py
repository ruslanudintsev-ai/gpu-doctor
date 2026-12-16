from __future__ import annotations

import contextlib
import csv
import io
import json
import unittest
from unittest import mock

from gpu_doctor.benchmark import BenchmarkResult
from gpu_doctor.cli import main, parse_contexts
from gpu_doctor.diagnose import Finding, ScanReport
from gpu_doctor.llama_cpp import LlamaCppInfo
from gpu_doctor.ollama import OllamaModel, RunningModel
from gpu_doctor.openai_compat import OpenAICompatInfo, OpenAICompatModel


class ContextParsingTests(unittest.TestCase):
    def test_parse_and_deduplicate(self) -> None:
        self.assertEqual(parse_contexts("4096, 2048,4096"), [2048, 4096])

    def test_invalid_context(self) -> None:
        with self.assertRaises(ValueError):
            parse_contexts("abc")
        with self.assertRaises(ValueError):
            parse_contexts("0")
        with self.assertRaises(ValueError):
            parse_contexts("")


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("gpu_doctor.cli.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def dummy_report(self, findings=None) -> ScanReport:
        return ScanReport(
            gpus=[],
            processes=[],
            gpu_error="nvidia-smi not found",
            ollama_host="http://127.0.0.1:11434",
            ollama_version=None,
            ollama_error="connection refused",
            running=[],
            installed=[],
            selected_model=None,
            model_info=None,
            kv_estimates={},
            findings=list(findings or []),
            cuda_version="12.8",
            environment={"OLLAMA_KV_CACHE_TYPE": "q8_0"},
            benchmark=BenchmarkResult(
                model="llama3.2:3b",
                num_ctx=None,
                generated_tokens=32,
                eval_duration_s=1.5,
                wall_time_s=2.0,
                tokens_per_second=21.3,
            ),
        )

    def test_scan_csv_preserves_json_fields(self) -> None:
        report = self.dummy_report()
        for flags in ([], ["--redact"]):
            with self.subTest(flags=flags), mock.patch("gpu_doctor.cli.scan", return_value=report):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = main(["scan", "--csv", *flags])
                self.assertEqual(code, 0)
                rows = csv.reader(io.StringIO(out.getvalue()))
                self.assertEqual(next(rows), ["field", "value"])
                pairs = list(rows)
                expected = report.to_dict(redact=bool(flags))
                self.assertEqual(len(pairs), len(expected))
                self.assertEqual({k: json.loads(v) for k, v in pairs}, expected)

    def test_scan_csv_conflicts_with_json(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
            main(["scan", "--json", "--csv"])
        self.assertEqual(err.exception.code, 2)

    def test_scan_json_output(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()):
            with contextlib.redirect_stdout(out):
                code = main(["scan", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertFalse(payload["gpu"]["detected"])
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["environment"], {"OLLAMA_KV_CACHE_TYPE": "q8_0"})
        self.assertEqual(payload["benchmark"]["tokens_per_second"], 21.3)

    def test_scan_benchmark_flags_forwarded(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()) as scan_mock:
            with contextlib.redirect_stdout(out):
                code = main(["scan", "--benchmark", "--tokens", "16", "--llama-host", "http://127.0.0.1:9999"])
        self.assertEqual(code, 0)
        self.assertTrue(scan_mock.call_args.kwargs["benchmark"])
        self.assertEqual(scan_mock.call_args.kwargs["benchmark_tokens"], 16)
        self.assertEqual(scan_mock.call_args.kwargs["llama_host"], "http://127.0.0.1:9999")
        self.assertGreaterEqual(scan_mock.call_args.args[0].timeout, 120.0)

    def test_scan_log_flags_forwarded(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()) as scan_mock:
            with contextlib.redirect_stdout(out):
                code = main(["scan", "--ollama-log", "server.log"])
        self.assertEqual(code, 0)
        self.assertEqual(scan_mock.call_args.kwargs["ollama_log_path"], "server.log")
        self.assertFalse(scan_mock.call_args.kwargs["scan_logs"])

    def test_scan_gpu_events_flag_forwarded(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()) as scan_mock:
            with contextlib.redirect_stdout(out):
                code = main(["scan", "--gpu-events"])
        self.assertEqual(code, 0)
        self.assertTrue(scan_mock.call_args.kwargs["check_gpu_events"])

    def test_scan_runtime_host_flags_forwarded(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()) as scan_mock:
            with contextlib.redirect_stdout(out):
                code = main(
                    [
                        "scan",
                        "--lmstudio-host",
                        "http://127.0.0.1:1234",
                        "--vllm-host",
                        "http://127.0.0.1:8000",
                    ]
                )
        self.assertEqual(code, 0)
        self.assertEqual(scan_mock.call_args.kwargs["lmstudio_host"], "http://127.0.0.1:1234")
        self.assertEqual(scan_mock.call_args.kwargs["vllm_host"], "http://127.0.0.1:8000")

    def test_benchmark_lmstudio_backend(self) -> None:
        result = BenchmarkResult(
            model="qwen2.5-7b",
            num_ctx=None,
            generated_tokens=8,
            eval_duration_s=1.0,
            wall_time_s=1.1,
            tokens_per_second=8.0,
        )
        info = OpenAICompatInfo(
            kind="lmstudio",
            host="http://127.0.0.1:1234",
            models=[OpenAICompatModel(id="qwen2.5-7b", state="loaded")],
            loaded_model="qwen2.5-7b",
        )
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.OpenAICompatClient") as client_cls, mock.patch(
            "gpu_doctor.cli.run_openai_benchmark", return_value=result
        ) as bench:
            client_cls.return_value.info.return_value = info
            with contextlib.redirect_stdout(out):
                code = main(["benchmark", "--backend", "lmstudio", "--tokens", "8"])
        self.assertEqual(code, 0)
        self.assertEqual(bench.call_count, 1)
        self.assertIn("Benchmark: qwen2.5-7b", out.getvalue())

    def test_benchmark_lmstudio_rejects_context_override(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["benchmark", "--backend", "vllm", "--contexts", "4096"])
        self.assertEqual(code, 2)
        self.assertIn("managed by the vllm server", err.getvalue())

    def test_scan_export_env_dry_run(self) -> None:
        report = self.dummy_report(
            [
                Finding(
                    "warn",
                    "context_pressure",
                    "Context pressure",
                    ["Set context to 4096: `OLLAMA_CONTEXT_LENGTH=4096`."],
                )
            ]
        )
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=report):
            with contextlib.redirect_stdout(out):
                code = main(["scan", "--export-env", "bash"])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("Recommended environment script", text)
        self.assertIn("export OLLAMA_CONTEXT_LENGTH='4096'", text)
        self.assertIn("export OLLAMA_NUM_PARALLEL='1'", text)
        self.assertIn("export OLLAMA_KV_CACHE_TYPE='q8_0'", text)

    def test_scan_export_env_to_file(self) -> None:
        import tempfile
        from pathlib import Path

        report = self.dummy_report([Finding("info", "parallel_slots", "parallel")])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "fix.ps1"
            out = io.StringIO()
            with mock.patch("gpu_doctor.cli.scan", return_value=report):
                with contextlib.redirect_stdout(out):
                    code = main(
                        ["scan", "--export-env", "powershell", "--export-path", str(target)]
                    )
            self.assertEqual(code, 0)
            self.assertIn(
                "[Environment]::SetEnvironmentVariable('OLLAMA_NUM_PARALLEL', '1', 'User')",
                target.read_text(encoding="utf-8"),
            )
            self.assertIn("Environment fix script saved", out.getvalue())

    def test_scan_export_path_requires_export_env(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["scan", "--export-path", "fix.sh"])
        self.assertEqual(code, 2)
        self.assertIn("--export-path requires --export-env", err.getvalue())

    def test_scan_fail_on_thresholds(self) -> None:
        info_report = self.dummy_report([Finding("info", "parallel_slots", "parallel")])
        warn_report = self.dummy_report(
            [Finding("warn", "partial_cpu_offload", "partial")]
        )
        empty_report = self.dummy_report([])
        cases = [
            (info_report, ["scan", "--fail-on", "warn"], 0),
            (info_report, ["scan", "--fail-on", "info"], 1),
            (warn_report, ["scan", "--fail-on", "warn"], 1),
            (empty_report, ["scan", "--fail-on", "warn"], 0),
        ]
        for report, args, expected in cases:
            out = io.StringIO()
            with mock.patch("gpu_doctor.cli.scan", return_value=report):
                with contextlib.redirect_stdout(out):
                    code = main(args)
            self.assertEqual(code, expected, args)

    def test_scan_fail_on_regression(self) -> None:
        import tempfile
        from pathlib import Path

        report = self.dummy_report([Finding("warn", "partial_cpu_offload", "partial")])
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.json"
            baseline.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "gpu": {"devices": []},
                        "models": {},
                        "benchmark": None,
                        "findings": [],
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with mock.patch("gpu_doctor.cli.scan", return_value=report):
                with contextlib.redirect_stdout(out):
                    code = main(
                        [
                            "scan",
                            "--compare",
                            str(baseline),
                            "--fail-on-regression",
                            "--json",
                        ]
                    )
            self.assertEqual(code, 1)
            payload = json.loads(out.getvalue())
            self.assertIn("partial_cpu_offload", payload["comparison"]["findings"]["added"])

            baseline.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "gpu": {"devices": []},
                        "models": {},
                        "benchmark": None,
                        "findings": [{"code": "partial_cpu_offload"}],
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with mock.patch("gpu_doctor.cli.scan", return_value=report):
                with contextlib.redirect_stdout(out):
                    code = main(
                        ["scan", "--compare", str(baseline), "--fail-on-regression"]
                    )
            self.assertEqual(code, 0)

    def test_scan_fail_on_regression_requires_compare(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["scan", "--fail-on-regression"])
        self.assertEqual(code, 2)
        self.assertIn("requires --compare", err.getvalue())

    def test_scan_rejects_non_positive_tokens(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["scan", "--benchmark", "--tokens", "0"])
        self.assertEqual(code, 2)
        self.assertIn("--tokens must be positive", err.getvalue())

    def test_scan_text_output(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()):
            with contextlib.redirect_stdout(out):
                code = main(["scan"])
        self.assertEqual(code, 0)
        self.assertIn("GPU Doctor Report", out.getvalue())
        self.assertIn("CUDA: 12.8", out.getvalue())
        self.assertIn("Environment overrides:", out.getvalue())
        self.assertIn("Benchmark: llama3.2:3b", out.getvalue())

    def test_scan_html_report_and_redact(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "report.html"
            out = io.StringIO()
            with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()):
                with contextlib.redirect_stdout(out):
                    code = main(["scan", "--html", str(target), "--redact"])
            self.assertEqual(code, 0)
            self.assertTrue(target.is_file())
            html = target.read_text(encoding="utf-8")
            self.assertIn("GPU Doctor Report", html)
            self.assertIn("redacted", html)
            self.assertIn(f"HTML report written to {target}", out.getvalue())

    def test_scan_json_redact(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()):
            with contextlib.redirect_stdout(out):
                code = main(["scan", "--json", "--redact"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["ollama"]["host"], "http://<redacted>")
        self.assertEqual(payload["environment"]["OLLAMA_KV_CACHE_TYPE"], "<redacted>")

    def test_invalid_contexts_returns_error_code(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["scan", "--contexts", "nope"])
        self.assertEqual(code, 2)
        self.assertIn("Invalid context size", err.getvalue())

    def test_benchmark_runs_for_each_context(self) -> None:
        result = BenchmarkResult(
            model="llama3.2:3b",
            num_ctx=4096,
            generated_tokens=64,
            eval_duration_s=2.0,
            wall_time_s=2.5,
            tokens_per_second=32.0,
        )
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.OllamaClient") as client_cls, mock.patch(
            "gpu_doctor.cli.resolve_model", return_value="llama3.2:3b"
        ), mock.patch("gpu_doctor.cli.run_benchmark", return_value=result) as bench:
            client_cls.return_value = mock.Mock()
            with contextlib.redirect_stdout(out):
                code = main(["benchmark", "--contexts", "2048,4096", "--tokens", "32"])
        self.assertEqual(code, 0)
        self.assertEqual(bench.call_count, 2)
        self.assertIn("32.0 tok/s", out.getvalue())

    def test_benchmark_without_models(self) -> None:
        err = io.StringIO()
        with mock.patch("gpu_doctor.cli.OllamaClient") as client_cls, mock.patch(
            "gpu_doctor.cli.resolve_model", return_value=None
        ):
            client_cls.return_value = mock.Mock()
            with contextlib.redirect_stderr(err):
                code = main(["benchmark"])
        self.assertEqual(code, 1)
        self.assertIn("no model found", err.getvalue())

    def test_benchmark_llama_cpp_backend(self) -> None:
        result = BenchmarkResult(
            model="qwen2.5",
            num_ctx=8192,
            generated_tokens=16,
            eval_duration_s=0.4,
            wall_time_s=0.5,
            tokens_per_second=40.0,
        )
        out = io.StringIO()
        info = LlamaCppInfo(host="http://127.0.0.1:8080", model_alias="qwen2.5", n_ctx=8192)
        with mock.patch("gpu_doctor.cli.LlamaCppClient") as client_cls, mock.patch(
            "gpu_doctor.cli.run_llama_cpp_benchmark", return_value=result
        ) as bench:
            client_cls.return_value.info.return_value = info
            with contextlib.redirect_stdout(out):
                code = main(["benchmark", "--backend", "llama-cpp", "--tokens", "16"])
        self.assertEqual(code, 0)
        self.assertEqual(bench.call_count, 1)
        self.assertIn("Benchmark: qwen2.5 (num_ctx=8192)", out.getvalue())

    def test_benchmark_llama_cpp_rejects_context_override(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["benchmark", "--backend", "llama-cpp", "--contexts", "4096"])
        self.assertEqual(code, 2)
        self.assertIn("managed by llama.cpp server startup", err.getvalue())


if __name__ == "__main__":
    unittest.main()
