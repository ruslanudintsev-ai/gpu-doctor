from __future__ import annotations

import contextlib
import io
import json
import subprocess
import unittest
from typing import Any, Dict, List, Optional
from unittest import mock

from gpu_doctor.cli import main
from gpu_doctor.ollama import OllamaError, OllamaModel, RunningModel
from gpu_doctor.report import format_tune
from gpu_doctor.tune import TuneResult, apply_tune, derived_model_name, tune

GIB = 1024 ** 3
GPU_CSV = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 1024 MiB, 5120 MiB, 621.47\n"


def completed(stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def fake_nvidia_smi() -> Any:
    def runner(args, **kwargs):
        if any("compute-apps" in str(part) for part in args):
            return completed("")
        if any("--query-gpu" in str(part) for part in args):
            return completed(GPU_CSV)
        return completed("CUDA Version: 12.8\n")

    return runner


class FakeTuneClient:
    host = "http://127.0.0.1:11434"

    def __init__(
        self,
        installed: Optional[List[OllamaModel]] = None,
        running: Optional[List[RunningModel]] = None,
        model_info: Optional[Dict[str, Any]] = None,
        speeds: Optional[Dict[int, float]] = None,
        fail_ctx: Optional[int] = None,
    ) -> None:
        self._installed = installed or []
        self._running = running or []
        self._model_info = model_info or {}
        self._speeds = speeds or {}
        self._fail_ctx = fail_ctx
        self.generate_contexts: List[Optional[int]] = []
        self.create_calls: List[Dict[str, Any]] = []

    def version(self) -> str:
        return "0.40.21"

    def list_models(self) -> List[OllamaModel]:
        return self._installed

    def running_models(self) -> List[RunningModel]:
        return self._running

    def show(self, model: str) -> Dict[str, Any]:
        return self._model_info

    def generate(
        self,
        model: str,
        prompt: str,
        num_predict: int = 64,
        num_ctx: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.generate_contexts.append(num_ctx)
        if self._fail_ctx is not None and num_ctx == self._fail_ctx:
            raise OllamaError("generation failed")
        speed = self._speeds.get(num_ctx if num_ctx is not None else 0, 20.0)
        return {"eval_count": int(round(speed)), "eval_duration": 1_000_000_000}

    def create_model(
        self,
        model: str,
        from_model: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> str:
        self.create_calls.append(
            {"model": model, "from": from_model, "parameters": parameters}
        )
        return "success"


def llama_info() -> Dict[str, Any]:
    return {
        "general.architecture": "llama",
        "llama.block_count": 32,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
        "llama.embedding_length": 4096,
    }


def model_client(
    weights_gib: float = 2.0,
    speeds: Optional[Dict[int, float]] = None,
    fail_ctx: Optional[int] = None,
    model_info: Optional[Dict[str, Any]] = None,
) -> FakeTuneClient:
    size = int(weights_gib * GIB)
    return FakeTuneClient(
        installed=[OllamaModel(name="llama3.2:3b", size_bytes=size)],
        running=[
            RunningModel(
                name="llama3.2:3b",
                size_bytes=size,
                size_vram_bytes=size,
                context_length=4096,
            )
        ],
        model_info=llama_info() if model_info is None else model_info,
        speeds=speeds,
        fail_ctx=fail_ctx,
    )


class NoWddmMixin:
    def setUp(self) -> None:
        patcher = mock.patch("gpu_doctor.diagnose.query_wddm_memory", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)


class TuneTests(NoWddmMixin, unittest.TestCase):
    def test_recommends_largest_context_within_ten_percent(self) -> None:
        client = model_client(speeds={2048: 30.0, 4096: 29.0, 8192: 20.0})
        result = tune(
            client,
            contexts=[2048, 4096, 8192],
            tokens=32,
            nvidia_smi_runner=fake_nvidia_smi(),
        )
        self.assertEqual(result.model, "llama3.2:3b")
        self.assertEqual(result.recommended, 4096)
        self.assertEqual(client.generate_contexts, [2048, 4096, 8192])
        self.assertTrue(all(candidate.fits_vram is True for candidate in result.candidates))
        self.assertAlmostEqual(result.to_dict()["candidates"][0]["speed_tok_s"] or 0, 30.0)

    def test_skips_contexts_that_do_not_fit_vram(self) -> None:
        client = model_client(weights_gib=4.0, speeds={2048: 30.0, 4096: 29.0, 8192: 20.0})
        result = tune(
            client,
            contexts=[2048, 4096, 8192],
            nvidia_smi_runner=fake_nvidia_smi(),
        )
        candidate_8192 = next(c for c in result.candidates if c.num_ctx == 8192)
        self.assertFalse(candidate_8192.fits_vram)
        self.assertIsNone(candidate_8192.speed_tok_s)
        self.assertEqual(client.generate_contexts, [2048, 4096])
        self.assertEqual(result.recommended, 4096)
        self.assertTrue(any("Skipped benchmarking" in note for note in result.notes))

    def test_reports_benchmark_failure_and_continues(self) -> None:
        client = model_client(speeds={2048: 30.0, 4096: 30.0}, fail_ctx=4096)
        result = tune(client, contexts=[2048, 4096], nvidia_smi_runner=fake_nvidia_smi())
        failed = next(c for c in result.candidates if c.num_ctx == 4096)
        self.assertIsNotNone(failed.error)
        self.assertEqual(result.recommended, 2048)
        self.assertTrue(any("Benchmark failed" in note for note in result.notes))

    def test_missing_metadata_still_benchmarks(self) -> None:
        client = model_client(model_info={}, speeds={2048: 25.0, 4096: 20.0})
        result = tune(client, contexts=[2048, 4096], nvidia_smi_runner=fake_nvidia_smi())
        self.assertTrue(all(candidate.fits_vram is None for candidate in result.candidates))
        self.assertEqual(client.generate_contexts, [2048, 4096])
        self.assertEqual(result.recommended, 2048)
        self.assertTrue(any("metadata is missing" in note for note in result.notes))

    def test_no_models_returns_empty_result(self) -> None:
        client = FakeTuneClient()
        result = tune(client, contexts=[2048], nvidia_smi_runner=fake_nvidia_smi())
        self.assertIsNone(result.model)
        self.assertIsNone(result.recommended)
        self.assertEqual(result.candidates, [])

    def test_ollama_unreachable_raises(self) -> None:
        class BrokenClient(FakeTuneClient):
            def version(self) -> str:
                raise OllamaError("connection refused")

        with self.assertRaises(OllamaError):
            tune(BrokenClient(), contexts=[2048], nvidia_smi_runner=fake_nvidia_smi())


class TuneFormattingTests(NoWddmMixin, unittest.TestCase):
    def test_format_tune_table(self) -> None:
        client = model_client(speeds={2048: 30.0, 4096: 29.0, 8192: 20.0})
        result = tune(client, contexts=[2048, 4096, 8192], nvidia_smi_runner=fake_nvidia_smi())
        text = format_tune(result)
        self.assertIn("GPU Doctor Tune", text)
        self.assertIn("Model: llama3.2:3b", text)
        self.assertIn("Recommended: num_ctx=4096", text)
        self.assertIn("30.0 tok/s", text)
        self.assertIn("num_ctx", text)


class TuneApplyTests(unittest.TestCase):
    def test_derived_model_name(self) -> None:
        self.assertEqual(derived_model_name("llama3.2:3b", 4096), "llama3.2:3b-ctx4096")

    def test_apply_tune_creates_derived_model(self) -> None:
        client = FakeTuneClient()
        result = TuneResult(
            model="llama3.2:3b", free_vram_gib=5.0, weights_gib=2.0, recommended=4096
        )
        target = apply_tune(client, result)
        self.assertEqual(target, "llama3.2:3b-ctx4096")
        self.assertEqual(result.applied_model, target)
        self.assertEqual(
            client.create_calls,
            [
                {
                    "model": "llama3.2:3b-ctx4096",
                    "from": "llama3.2:3b",
                    "parameters": {"num_ctx": 4096},
                }
            ],
        )

    def test_apply_tune_custom_name(self) -> None:
        client = FakeTuneClient()
        result = TuneResult(
            model="llama3.2:3b", free_vram_gib=5.0, weights_gib=2.0, recommended=2048
        )
        self.assertEqual(apply_tune(client, result, name="llama-fast"), "llama-fast")
        self.assertEqual(client.create_calls[0]["parameters"], {"num_ctx": 2048})

    def test_apply_tune_requires_recommendation(self) -> None:
        client = FakeTuneClient()
        with self.assertRaises(OllamaError):
            apply_tune(client, TuneResult(model="m", free_vram_gib=1.0, weights_gib=1.0))
        with self.assertRaises(OllamaError):
            apply_tune(
                client,
                TuneResult(model=None, free_vram_gib=1.0, weights_gib=None, recommended=4096),
            )
        self.assertEqual(client.create_calls, [])


class TuneCliTests(NoWddmMixin, unittest.TestCase):
    def sample_result(self) -> TuneResult:
        return TuneResult(
            model="llama3.2:3b",
            free_vram_gib=5.0,
            weights_gib=2.0,
            recommended=4096,
            notes=["Recommended num_ctx=4096."],
        )

    def test_tune_json_output(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.tune", return_value=self.sample_result()):
            with contextlib.redirect_stdout(out):
                code = main(["tune", "--json", "--contexts", "2048,4096"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["recommended"], 4096)

    def test_tune_text_output(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.tune", return_value=self.sample_result()):
            with contextlib.redirect_stdout(out):
                code = main(["tune"])
        self.assertEqual(code, 0)
        self.assertIn("GPU Doctor Tune", out.getvalue())

    def test_tune_without_model_returns_one(self) -> None:
        result = TuneResult(model=None, free_vram_gib=5.0, weights_gib=None)
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.tune", return_value=result):
            with contextlib.redirect_stdout(out):
                code = main(["tune"])
        self.assertEqual(code, 1)

    def test_tune_rejects_bad_tokens(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["tune", "--tokens", "0"])
        self.assertEqual(code, 2)
        self.assertIn("--tokens must be positive", err.getvalue())

    def test_tune_apply_creates_model_and_prints_it(self) -> None:
        result = self.sample_result()
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.tune", return_value=result), mock.patch(
            "gpu_doctor.cli.apply_tune", return_value="llama3.2:3b-ctx4096"
        ) as apply_mock:
            with contextlib.redirect_stdout(out):
                code = main(["tune", "--apply", "--name", "custom-name"])
        self.assertEqual(code, 0)
        self.assertEqual(apply_mock.call_count, 1)
        self.assertEqual(apply_mock.call_args.kwargs["name"], "custom-name")
        self.assertIn("Applied model: llama3.2:3b-ctx4096", out.getvalue())
        self.assertIn("ollama rm llama3.2:3b-ctx4096", out.getvalue())

    def test_tune_apply_json_includes_applied_model(self) -> None:
        result = self.sample_result()
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.tune", return_value=result), mock.patch(
            "gpu_doctor.cli.apply_tune", return_value="llama3.2:3b-ctx4096"
        ):
            with contextlib.redirect_stdout(out):
                code = main(["tune", "--apply", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["applied_model"], "llama3.2:3b-ctx4096")

    def test_tune_apply_without_recommendation(self) -> None:
        result = TuneResult(
            model="llama3.2:3b", free_vram_gib=5.0, weights_gib=2.0, recommended=None
        )
        err = io.StringIO()
        with mock.patch("gpu_doctor.cli.tune", return_value=result), mock.patch(
            "gpu_doctor.cli.apply_tune"
        ) as apply_mock:
            with contextlib.redirect_stderr(err):
                code = main(["tune", "--apply"])
        self.assertEqual(code, 1)
        self.assertEqual(apply_mock.call_count, 0)
        self.assertIn("no recommended context", err.getvalue())


if __name__ == "__main__":
    unittest.main()
