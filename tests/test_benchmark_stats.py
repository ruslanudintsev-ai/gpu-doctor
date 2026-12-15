from __future__ import annotations

import contextlib
import io
import json
import unittest
from unittest import mock

from gpu_doctor.benchmark import BenchmarkResult, summarize_benchmarks
from gpu_doctor.cli import main
from gpu_doctor.report import format_benchmark


def make_result(tps: float) -> BenchmarkResult:
    return BenchmarkResult(
        model="llama3.2:3b",
        num_ctx=4096,
        generated_tokens=10,
        eval_duration_s=1.0,
        wall_time_s=1.1,
        tokens_per_second=tps,
    )


class BenchmarkStatsTests(unittest.TestCase):
    def test_summarize_benchmarks_median_min_max(self) -> None:
        summary = summarize_benchmarks(
            [make_result(10.0), make_result(20.0), make_result(30.0)],
            model="llama3.2:3b",
            num_ctx=4096,
        )
        self.assertEqual(summary.runs, 3)
        self.assertEqual(summary.tokens_per_second, 20.0)
        self.assertEqual(summary.median_tokens_per_second, 20.0)
        self.assertEqual(summary.min_tokens_per_second, 10.0)
        self.assertEqual(summary.max_tokens_per_second, 30.0)
        self.assertEqual(summary.samples_tok_s, [10.0, 20.0, 30.0])
        data = summary.to_dict()
        self.assertEqual(data["runs"], 3)
        self.assertEqual(data["median_tokens_per_second"], 20.0)
        text = format_benchmark(summary)
        self.assertIn("runs: 3 (median 20.0, min 10.0, max 30.0 tok/s)", text)

    def test_summarize_requires_results(self) -> None:
        with self.assertRaises(ValueError):
            summarize_benchmarks([], model="m", num_ctx=None)


class BenchmarkCliStatsTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("gpu_doctor.cli.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_runs_and_warmup_json(self) -> None:
        samples = [make_result(12.0), make_result(16.0), make_result(14.0)]
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.OllamaClient"), mock.patch(
            "gpu_doctor.cli.resolve_model", return_value="llama3.2:3b"
        ), mock.patch(
            "gpu_doctor.cli.run_benchmark", side_effect=[make_result(5.0)] + samples
        ) as bench:
            with contextlib.redirect_stdout(out):
                code = main(["benchmark", "--runs", "3", "--warmup", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(bench.call_count, 4)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["schema_version"], 1)
        result = payload["results"][0]
        self.assertEqual(result["runs"], 3)
        self.assertEqual(result["median_tokens_per_second"], 14.0)
        self.assertEqual(result["min_tokens_per_second"], 12.0)
        self.assertEqual(result["max_tokens_per_second"], 16.0)

    def test_invalid_runs(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["benchmark", "--runs", "0"])
        self.assertEqual(code, 2)
        self.assertIn("--runs must be positive", err.getvalue())


if __name__ == "__main__":
    unittest.main()
