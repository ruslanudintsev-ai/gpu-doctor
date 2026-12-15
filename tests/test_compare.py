from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gpu_doctor.cli import main
from gpu_doctor.compare import compare_reports
from gpu_doctor.diagnose import ScanReport
from gpu_doctor.benchmark import BenchmarkResult


def report_dict(findings, free_mib=5000, used_mib=1000, tps=None, model="m"):
    return {
        "schema_version": 1,
        "gpu": {
            "detected": True,
            "devices": [{"memory_free_mib": free_mib, "memory_used_mib": used_mib}],
        },
        "models": {"selected": model},
        "benchmark": (
            {"tokens_per_second": tps} if tps is not None else None
        ),
        "findings": [{"code": code} for code in findings],
    }


class CompareReportsTests(unittest.TestCase):
    def test_added_resolved_and_deltas(self) -> None:
        current = report_dict(
            ["context_pressure", "wddm_desktop_usage"],
            free_mib=4500,
            used_mib=1500,
            tps=30.0,
            model="new",
        )
        baseline = report_dict(
            ["context_pressure", "partial_cpu_offload"],
            free_mib=5000,
            used_mib=1000,
            tps=20.0,
            model="old",
        )
        comparison = compare_reports(current, baseline)
        self.assertEqual(comparison["schema_version"], 1)
        self.assertEqual(comparison["findings"]["added"], ["wddm_desktop_usage"])
        self.assertEqual(comparison["findings"]["resolved"], ["partial_cpu_offload"])
        self.assertEqual(comparison["findings"]["persisted"], ["context_pressure"])
        self.assertEqual(comparison["gpu"]["memory_free_mib_delta"], -500.0)
        self.assertEqual(comparison["gpu"]["memory_used_mib_delta"], 500.0)
        self.assertEqual(comparison["benchmark"]["delta_tokens_per_second"], 10.0)
        self.assertEqual(comparison["models"], {"current": "new", "baseline": "old"})

    def test_invalid_reports_raise(self) -> None:
        with self.assertRaises(ValueError):
            compare_reports({}, report_dict([]))
        with self.assertRaises(ValueError):
            compare_reports("nope", report_dict([]))  # type: ignore[arg-type]


class ScanSaveCompareCliTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("gpu_doctor.cli.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def dummy_report(self) -> ScanReport:
        return ScanReport(
            gpus=[],
            processes=[],
            gpu_error="nvidia-smi not found",
            ollama_host="http://127.0.0.1:11434",
            ollama_version=None,
            ollama_error="connection refused",
            running=[],
            installed=[],
            selected_model="llama3.2:3b",
            model_info=None,
            kv_estimates={},
            findings=[],
            cuda_version="12.8",
            environment={},
            benchmark=BenchmarkResult(
                model="llama3.2:3b",
                num_ctx=None,
                generated_tokens=32,
                eval_duration_s=1.0,
                wall_time_s=1.2,
                tokens_per_second=21.3,
            ),
        )

    def test_save_writes_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "scan.json"
            out = io.StringIO()
            with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()):
                with contextlib.redirect_stdout(out):
                    code = main(["scan", "--save", str(target)])
            self.assertEqual(code, 0)
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["cuda_version"], "12.8")
            self.assertNotIn("comparison", payload)
            self.assertIn("JSON report saved", out.getvalue())

    def test_compare_with_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = Path(tmp) / "baseline.json"
            baseline_path.write_text(
                json.dumps(
                    report_dict(
                        ["old_finding"],
                        free_mib=5000,
                        used_mib=1000,
                        tps=20.0,
                        model="old",
                    )
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()):
                with contextlib.redirect_stdout(out):
                    code = main(["scan", "--compare", str(baseline_path), "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(out.getvalue())
            comparison = payload["comparison"]
            self.assertIn("old_finding", comparison["findings"]["resolved"])
            self.assertEqual(comparison["benchmark"]["delta_tokens_per_second"], 1.3)

            text_out = io.StringIO()
            with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()):
                with contextlib.redirect_stdout(text_out):
                    code = main(["scan", "--compare", str(baseline_path)])
            self.assertEqual(code, 0)
            self.assertIn("Comparison with baseline", text_out.getvalue())
            self.assertIn("old_finding", text_out.getvalue())

    def test_compare_invalid_baseline(self) -> None:
        err = io.StringIO()
        with mock.patch("gpu_doctor.cli.scan", return_value=self.dummy_report()):
            with contextlib.redirect_stderr(err):
                code = main(["scan", "--compare", "definitely-missing.json"])
        self.assertEqual(code, 2)
        self.assertIn("cannot compare with baseline", err.getvalue())


if __name__ == "__main__":
    unittest.main()
