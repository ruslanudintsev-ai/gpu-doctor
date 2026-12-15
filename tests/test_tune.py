from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
from typing import Any, Dict, List, Optional
from unittest import mock

from gpu_doctor.cli import main
from gpu_doctor.llama_cpp import LlamaCppError, LlamaCppInfo
from gpu_doctor.ollama import OllamaError, OllamaModel, RunningModel
from gpu_doctor.report import format_llama_cpp_tune, format_tune
from gpu_doctor.tune import (
    LlamaCppTuneResult,
    TuneResult,
    apply_tune,
    derived_model_name,
    tune,
    tune_llama_cpp,
)

GIB = 1024 ** 3
GPU_CSV = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 1024 MiB, 5120 MiB, 621.47\n"


def completed(stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def fake_nvidia_smi(gpu_csv: str = GPU_CSV) -> Any:
    def runner(args, **kwargs):
        if any("compute-apps" in str(part) for part in args):
            return completed("")
        if any("--query-gpu" in str(part) for part in args):
            return completed(gpu_csv)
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


def _enc_gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_llama_gguf(path: str) -> None:
    entries = [
        ("general.architecture", 8, _enc_gguf_string("llama")),
        ("llama.block_count", 4, struct.pack("<I", 32)),
        ("llama.embedding_length", 4, struct.pack("<I", 4096)),
        ("llama.attention.head_count", 4, struct.pack("<I", 32)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 8)),
    ]
    data = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", len(entries))
    )
    for key, value_type, raw in entries:
        data += _enc_gguf_string(key) + struct.pack("<I", value_type) + raw
    with open(path, "wb") as handle:
        handle.write(data)


class FakeLlamaTuneClient:
    def __init__(
        self,
        info: LlamaCppInfo,
        completion_response: Optional[Dict[str, Any]] = None,
        completion_error: Optional[str] = None,
    ) -> None:
        self._info = info
        self._completion_response = completion_response or {
            "timings": {
                "predicted_n": 16,
                "predicted_ms": 500.0,
                "predicted_per_second": 32.0,
            }
        }
        self._completion_error = completion_error
        self.completion_calls: List[int] = []

    def info(self) -> LlamaCppInfo:
        return self._info

    def completion(
        self, prompt: str, n_predict: int = 32, temperature: float = 0.0
    ) -> Dict[str, Any]:
        self.completion_calls.append(n_predict)
        if self._completion_error:
            raise LlamaCppError(self._completion_error)
        return dict(self._completion_response)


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
            nvidia_smi_runner=fake_nvidia_smi(
                "NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 5120 MiB, 1024 MiB, 621.47\n"
            ),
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


class LlamaCppTuneTests(NoWddmMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.gguf_path = os.path.join(tempdir.name, "model.gguf")
        write_llama_gguf(self.gguf_path)

    def make_info(
        self,
        model_path: Optional[str] = None,
        model_size_bytes: Optional[int] = 4 * GIB,
    ) -> LlamaCppInfo:
        return LlamaCppInfo(
            host="http://127.0.0.1:8080",
            model_alias="qwen2.5",
            model_path=self.gguf_path if model_path is None else model_path,
            n_ctx=8192,
            total_slots=2,
            model_size_bytes=model_size_bytes,
        )

    def test_recommends_ctx_size_and_parallel(self) -> None:
        client = FakeLlamaTuneClient(self.make_info())
        result = tune_llama_cpp(
            client,
            contexts=[2048, 4096, 8192, 16384],
            tokens=16,
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertEqual(result.model, "qwen2.5")
        self.assertEqual(result.recommended_ctx_size, 4096)
        self.assertEqual(result.recommended_parallel, 1)
        fits = {candidate.ctx_size: candidate.fits_vram for candidate in result.candidates}
        self.assertEqual(fits, {2048: True, 4096: True, 8192: False, 16384: False})
        self.assertFalse(result.current_fits_vram)
        self.assertIsNotNone(result.benchmark)
        assert result.benchmark is not None
        self.assertAlmostEqual(result.benchmark.tokens_per_second or 0, 32.0)
        self.assertTrue(any("parallel slots" in note for note in result.notes))
        self.assertTrue(any("Current n_ctx=8192" in note for note in result.notes))
        self.assertIsNotNone(result.suggested_command)
        assert result.suggested_command is not None
        self.assertIn("llama-server", result.suggested_command)
        self.assertIn("-m", result.suggested_command)
        self.assertIn("--ctx-size 4096", result.suggested_command)
        self.assertIn("--parallel 1", result.suggested_command)
        self.assertIn("--host 127.0.0.1", result.suggested_command)
        self.assertIn("--port 8080", result.suggested_command)
        data = result.to_dict()
        self.assertEqual(data["recommended_ctx_size"], 4096)
        self.assertEqual(data["benchmark"]["generated_tokens"], 16)
        self.assertIn("--ctx-size 4096", data["suggested_command"])

        text = format_llama_cpp_tune(result)
        self.assertIn("llama.cpp Tune", text)
        self.assertIn("Recommended: --ctx-size 4096 --parallel 1", text)
        self.assertIn("Suggested restart: llama-server", text)
        self.assertIn("Current settings may exceed the estimated free VRAM.", text)

    def test_missing_gguf_skips_kv_estimates(self) -> None:
        client = FakeLlamaTuneClient(self.make_info(model_path="missing-model.gguf"))
        result = tune_llama_cpp(
            client,
            contexts=[2048, 4096],
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertEqual(result.candidates, [])
        self.assertIsNone(result.recommended_ctx_size)
        self.assertEqual(result.recommended_parallel, 1)
        self.assertTrue(any("GGUF metadata unavailable" in note for note in result.notes))
        self.assertIsNotNone(result.benchmark)

    def test_weights_fall_back_to_file_size(self) -> None:
        client = FakeLlamaTuneClient(self.make_info(model_size_bytes=None))
        result = tune_llama_cpp(
            client,
            contexts=[2048],
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertIsNotNone(result.weights_gib)
        assert result.weights_gib is not None
        self.assertGreater(result.weights_gib, 0)

    def test_benchmark_failure_is_recorded(self) -> None:
        client = FakeLlamaTuneClient(self.make_info(), completion_error="generation failed")
        result = tune_llama_cpp(
            client,
            contexts=[2048],
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertIsNone(result.benchmark)
        self.assertTrue(any("Benchmark failed" in note for note in result.notes))

    def test_healthy_benchmark_note_and_command(self) -> None:
        info = LlamaCppInfo(
            host="http://127.0.0.1:8080",
            model_alias="qwen2.5",
            model_path=self.gguf_path,
            n_ctx=2048,
            total_slots=1,
            model_size_bytes=2 * GIB,
        )
        client = FakeLlamaTuneClient(info)
        result = tune_llama_cpp(
            client,
            contexts=[2048, 4096],
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertTrue(result.current_fits_vram)
        self.assertEqual(result.recommended_ctx_size, 4096)
        self.assertTrue(any("current flags are reasonable" in note for note in result.notes))
        self.assertIsNotNone(result.suggested_command)
        assert result.suggested_command is not None
        self.assertIn("--ctx-size 4096", result.suggested_command)
        self.assertNotIn("--parallel", result.suggested_command)

    def test_restart_command_quotes_path_with_spaces(self) -> None:
        path_with_spaces = self.gguf_path.replace("model.gguf", "my model.gguf")
        write_llama_gguf(path_with_spaces)
        info = LlamaCppInfo(
            host="http://127.0.0.1:8080",
            model_alias="qwen2.5",
            model_path=path_with_spaces,
            n_ctx=2048,
            total_slots=1,
            model_size_bytes=2 * GIB,
        )
        client = FakeLlamaTuneClient(info)
        result = tune_llama_cpp(
            client,
            contexts=[2048],
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertIsNotNone(result.suggested_command)
        assert result.suggested_command is not None
        self.assertIn('"{}"'.format(path_with_spaces), result.suggested_command)


class TuneCliTests(NoWddmMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch("gpu_doctor.cli.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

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

    def test_tune_llama_cpp_backend(self) -> None:
        result = LlamaCppTuneResult(
            host="http://127.0.0.1:8080",
            model="qwen2.5",
            n_ctx_current=8192,
            total_slots=2,
            free_vram_gib=5.0,
            weights_gib=4.0,
            recommended_ctx_size=4096,
            recommended_parallel=1,
        )
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.LlamaCppClient"), mock.patch(
            "gpu_doctor.cli.tune_llama_cpp", return_value=result
        ) as llama_tune_mock:
            with contextlib.redirect_stdout(out):
                code = main(["tune", "--backend", "llama-cpp"])
        self.assertEqual(code, 0)
        self.assertEqual(llama_tune_mock.call_count, 1)
        self.assertIn("llama.cpp Tune", out.getvalue())
        self.assertIn("Recommended: --ctx-size 4096 --parallel 1", out.getvalue())

    def test_tune_llama_cpp_rejects_apply(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["tune", "--backend", "llama-cpp", "--apply"])
        self.assertEqual(code, 2)
        self.assertIn("only supported with --backend ollama", err.getvalue())


if __name__ == "__main__":
    unittest.main()
