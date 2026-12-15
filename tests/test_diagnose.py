from __future__ import annotations

import subprocess
import unittest
from typing import Any, Dict, List, Optional
from unittest import mock

from gpu_doctor.diagnose import ScanReport, diagnose_speed, scan
from gpu_doctor.llama_cpp import LlamaCppInfo
from gpu_doctor.ollama import OllamaError, OllamaModel, RunningModel
from gpu_doctor.openai_compat import OpenAICompatInfo, OpenAICompatModel
from gpu_doctor.report import format_report
from gpu_doctor.windows import (
    GpuAdapterMemory,
    GpuEventInfo,
    GpuProcessMemory,
    GpuResetEvent,
    WddmMemoryInfo,
    is_ollama_related_process,
)

GIB = 1024 ** 3
GPU_CSV = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 1024 MiB, 5120 MiB, 621.47\n"
CUDA_HEADER = (
    "| NVIDIA-SMI 621.47     Driver Version: 621.47     CUDA Version: 12.8 |\n"
)


def completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def fake_nvidia_smi(gpu_csv: str = GPU_CSV, header: str = CUDA_HEADER):
    def runner(args, **kwargs):
        if any("compute-apps" in str(part) for part in args):
            return completed("")
        if any("--query-gpu" in str(part) for part in args):
            return completed(gpu_csv)
        return completed(header)

    return runner


class FakeClient:
    host = "http://127.0.0.1:11434"

    def __init__(
        self,
        installed: Optional[List[OllamaModel]] = None,
        running: Optional[List[RunningModel]] = None,
        model_info: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        generate_response: Optional[Dict[str, Any]] = None,
        generate_error: Optional[str] = None,
    ) -> None:
        self._installed = installed or []
        self._running = running or []
        self._model_info = model_info or {}
        self._error = error
        self._generate_response = generate_response or {}
        self._generate_error = generate_error
        self.generate_calls: List[Dict[str, Any]] = []

    def generate(
        self,
        model: str,
        prompt: str,
        num_predict: int = 64,
        num_ctx: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.generate_calls.append(
            {"model": model, "num_predict": num_predict, "num_ctx": num_ctx}
        )
        if self._generate_error:
            raise OllamaError(self._generate_error)
        return dict(self._generate_response)

    def version(self) -> str:
        if self._error:
            raise OllamaError(self._error)
        return "0.40.21"

    def list_models(self) -> List[OllamaModel]:
        if self._error:
            raise OllamaError(self._error)
        return self._installed

    def running_models(self) -> List[RunningModel]:
        if self._error:
            raise OllamaError(self._error)
        return self._running

    def show(self, model: str) -> Dict[str, Any]:
        if self._error:
            raise OllamaError(self._error)
        return self._model_info


def llama_info() -> Dict[str, Any]:
    return {
        "general.architecture": "llama",
        "llama.block_count": 32,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
        "llama.embedding_length": 4096,
    }


def finding_codes(report: ScanReport) -> List[str]:
    return [finding.code for finding in report.findings]


class NoWddmMixin:
    def setUp(self) -> None:
        patchers = [
            mock.patch("gpu_doctor.diagnose.query_wddm_memory", return_value=None),
            mock.patch("gpu_doctor.diagnose.probe_llama_cpp", return_value=None),
            mock.patch("gpu_doctor.diagnose.probe_openai_compat", return_value=None),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)


class ScanTests(NoWddmMixin, unittest.TestCase):
    def test_partial_cpu_offload_detected(self) -> None:
        running = [
            RunningModel(
                name="qwen2.5:9b",
                size_bytes=6 * GIB,
                size_vram_bytes=3 * GIB,
                context_length=16384,
            )
        ]
        client = FakeClient(
            installed=[OllamaModel(name="qwen2.5:9b", size_bytes=6 * GIB)],
            running=running,
            model_info=llama_info(),
        )
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi(), environment={})
        codes = finding_codes(report)
        self.assertIn("partial_cpu_offload", codes)
        offload = next(f for f in report.findings if f.code == "partial_cpu_offload")
        self.assertEqual(offload.severity, "warn")
        self.assertIn("50%", offload.message)
        self.assertTrue(any("q8_0" in advice for advice in offload.advice))

    def test_context_pressure_recommends_smaller_context(self) -> None:
        running = [
            RunningModel(
                name="qwen2.5:7b",
                size_bytes=4 * GIB,
                size_vram_bytes=4 * GIB,
                context_length=16384,
            )
        ]
        client = FakeClient(
            installed=[OllamaModel(name="qwen2.5:7b", size_bytes=4 * GIB)],
            running=running,
            model_info=llama_info(),
        )
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi(), environment={})
        pressure = next(f for f in report.findings if f.code == "context_pressure")
        self.assertEqual(pressure.severity, "warn")
        self.assertTrue(any("num_ctx=8192" in advice for advice in pressure.advice))
        self.assertEqual(report.kv_estimates[16384].total_bytes, 2 * GIB)

    def test_healthy_report_has_no_warnings(self) -> None:
        running = [
            RunningModel(
                name="llama3.2:3b",
                size_bytes=2 * GIB,
                size_vram_bytes=2 * GIB,
                context_length=4096,
            )
        ]
        client = FakeClient(
            installed=[OllamaModel(name="llama3.2:3b", size_bytes=2 * GIB)],
            running=running,
            model_info=llama_info(),
        )
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi(), environment={})
        self.assertIn("model_fully_on_gpu", finding_codes(report))
        self.assertIn("context_fits", finding_codes(report))
        self.assertEqual(report.cuda_version, "12.8")
        self.assertFalse([f for f in report.findings if f.severity in ("warn", "error")])

    def test_nested_model_info_response_is_unwrapped(self) -> None:
        client = FakeClient(
            installed=[OllamaModel(name="llama3.2:3b", size_bytes=2 * GIB)],
            running=[
                RunningModel(
                    name="llama3.2:3b",
                    size_bytes=2 * GIB,
                    size_vram_bytes=2 * GIB,
                    context_length=4096,
                )
            ],
            model_info={
                "license": "text",
                "details": {"family": "llama"},
                "model_info": llama_info(),
            },
        )
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
        )
        self.assertEqual(report.model_info, llama_info())
        self.assertIsNotNone(report.kv_estimates[4096])
        self.assertNotIn("context_pressure", finding_codes(report))
        self.assertIn("context_fits", finding_codes(report))

    def test_ollama_unreachable(self) -> None:
        client = FakeClient(error="connection refused")
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi(), environment={})
        self.assertEqual(finding_codes(report), ["ollama_unreachable"])
        self.assertTrue(report.ollama_error)

    def test_no_gpu_detected(self) -> None:
        def runner(args, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        client = FakeClient(error="connection refused")
        report = scan(client, nvidia_smi_runner=runner, environment={})
        codes = finding_codes(report)
        self.assertIn("gpu_not_found", codes)
        self.assertFalse(report.gpus)

    def test_report_to_dict_is_json_friendly(self) -> None:
        client = FakeClient(
            installed=[OllamaModel(name="llama3.2:3b", size_bytes=2 * GIB)],
            running=[
                RunningModel(
                    name="llama3.2:3b",
                    size_bytes=2 * GIB,
                    size_vram_bytes=2 * GIB,
                )
            ],
            model_info=llama_info(),
        )
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi(), environment={})
        data = report.to_dict()
        self.assertTrue(data["gpu"]["detected"])
        self.assertEqual(data["models"]["selected"], "llama3.2:3b")
        self.assertIn("4096", data["kv_cache_gib_f16"])
        self.assertIsInstance(data["findings"], list)
        self.assertEqual(data["cuda_version"], "12.8")
        self.assertEqual(data["environment"], {})
        self.assertIsNone(data["benchmark"])


class BenchmarkScanTests(NoWddmMixin, unittest.TestCase):
    def make_client(
        self,
        running_ratio: float = 1.0,
        response: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> FakeClient:
        size = 2 * GIB
        return FakeClient(
            installed=[OllamaModel(name="llama3.2:3b", size_bytes=size)],
            running=[
                RunningModel(
                    name="llama3.2:3b",
                    size_bytes=size,
                    size_vram_bytes=int(size * running_ratio),
                    context_length=4096,
                )
            ],
            model_info=llama_info(),
            generate_response=(
                response
                if response is not None
                else {"eval_count": 32, "eval_duration": 1_000_000_000}
            ),
            generate_error=error,
        )

    def test_scan_benchmark_adds_speed_and_report_data(self) -> None:
        client = self.make_client()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            benchmark=True,
            benchmark_tokens=32,
            environment={},
        )
        self.assertIsNotNone(report.benchmark)
        assert report.benchmark is not None
        self.assertAlmostEqual(report.benchmark.tokens_per_second or 0, 32.0)
        self.assertIn("speed_ok", finding_codes(report))
        self.assertEqual(client.generate_calls[0]["num_predict"], 32)
        self.assertEqual(report.to_dict()["benchmark"]["generated_tokens"], 32)

    def test_scan_benchmark_penalizes_partial_offload(self) -> None:
        client = self.make_client(running_ratio=0.5)
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            benchmark=True,
            environment={},
        )
        self.assertIn("speed_slow_offload", finding_codes(report))

    def test_scan_benchmark_failure_is_reported(self) -> None:
        client = self.make_client(error="generation failed")
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            benchmark=True,
            environment={},
        )
        self.assertIn("benchmark_failed", finding_codes(report))
        self.assertIsNone(report.benchmark)


class EnvironmentFindingTests(NoWddmMixin, unittest.TestCase):
    def test_parallel_slots_finding(self) -> None:
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={"OLLAMA_NUM_PARALLEL": "4", "OLLAMA_KV_CACHE_TYPE": "q8_0"},
        )
        self.assertIn("parallel_slots", finding_codes(report))
        self.assertEqual(report.environment["OLLAMA_KV_CACHE_TYPE"], "q8_0")

    def test_parallel_one_is_not_flagged(self) -> None:
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={"OLLAMA_NUM_PARALLEL": "1"},
        )
        self.assertNotIn("parallel_slots", finding_codes(report))


class SpeedTests(unittest.TestCase):
    def test_speed_thresholds(self) -> None:
        self.assertEqual(diagnose_speed(None).code, "speed_unknown")
        self.assertEqual(diagnose_speed(1.5, True).code, "speed_very_slow")
        self.assertEqual(diagnose_speed(5.0, True).code, "speed_low")
        self.assertEqual(diagnose_speed(30.0, True).code, "speed_ok")
        self.assertEqual(diagnose_speed(30.0, False).code, "speed_slow_offload")


class WddmDiagnosticTests(NoWddmMixin, unittest.TestCase):
    def make_wddm(self, dedicated_gib: float, shared_gib: float) -> WddmMemoryInfo:
        adapter = GpuAdapterMemory(
            name="luid_0x00000000_0x0000D6B0_phys_0",
            dedicated_usage_bytes=int(dedicated_gib * GIB),
            shared_usage_bytes=int(shared_gib * GIB),
            total_committed_bytes=int((dedicated_gib + shared_gib) * GIB),
        )
        process = GpuProcessMemory(
            pid=1234,
            process_name="chrome",
            dedicated_usage_bytes=int(0.25 * GIB),
            shared_usage_bytes=int(0.25 * GIB),
            adapter_id="luid_0x00000000_0x0000D6B0_phys_0",
        )
        return WddmMemoryInfo(adapters=[adapter], processes=[process])

    def test_wddm_dedicated_usage_reduces_effective_free_vram(self) -> None:
        size = 3 * GIB
        client = FakeClient(
            installed=[OllamaModel(name="llama3.2:3b", size_bytes=size)],
            running=[
                RunningModel(
                    name="llama3.2:3b",
                    size_bytes=size,
                    size_vram_bytes=size,
                    context_length=4096,
                )
            ],
            model_info=llama_info(),
        )
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(
                gpu_csv="NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 0 MiB, 6144 MiB, 621.47\n"
            ),
            environment={},
            wddm_memory=self.make_wddm(4.0, 1.5),
        )
        codes = finding_codes(report)
        self.assertIn("context_pressure", codes)
        self.assertNotIn("context_fits", codes)
        self.assertIn("wddm_desktop_usage", codes)
        self.assertIn("wddm_shared_memory", codes)
        self.assertTrue(any(f.severity == "warn" for f in report.findings if f.code == "wddm_desktop_usage"))
        data = report.to_dict()
        self.assertEqual(data["wddm"]["primary_adapter"]["dedicated_usage_gib"], 4.0)
        self.assertEqual(data["wddm"]["processes"][0]["process_name"], "chrome")

    def test_small_wddm_usage_is_info(self) -> None:
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(
                gpu_csv="NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 0 MiB, 6144 MiB, 621.47\n"
            ),
            environment={},
            wddm_memory=self.make_wddm(0.44, 0.83),
        )
        desktop = next(f for f in report.findings if f.code == "wddm_desktop_usage")
        shared = next(f for f in report.findings if f.code == "wddm_shared_memory")
        self.assertEqual(desktop.severity, "info")
        self.assertEqual(shared.severity, "info")

    def test_no_wddm_section_without_data(self) -> None:
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            wddm_memory=None,
        )
        self.assertIsNone(report.to_dict()["wddm"])
        self.assertNotIn("wddm_desktop_usage", finding_codes(report))

    def test_report_renders_wddm_section(self) -> None:
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            wddm_memory=self.make_wddm(0.44, 0.83),
        )
        text = format_report(report)
        self.assertIn("Windows GPU memory (WDDM):", text)
        self.assertIn("chrome (pid 1234)", text)
        self.assertIn("dedicated: 0.44 GiB", text)

    def test_process_attribution_and_competition(self) -> None:
        adapter = GpuAdapterMemory(
            name="luid_0x00000000_0x0000D6B0_phys_0",
            dedicated_usage_bytes=int(2.0 * GIB),
            shared_usage_bytes=int(0.2 * GIB),
            total_committed_bytes=int(2.2 * GIB),
        )
        processes = [
            GpuProcessMemory(
                pid=100,
                process_name="ollama",
                dedicated_usage_bytes=int(0.8 * GIB),
                shared_usage_bytes=int(0.1 * GIB),
                adapter_id="luid_0x00000000_0x0000D6B0_phys_0",
            ),
            GpuProcessMemory(
                pid=200,
                process_name="chrome",
                dedicated_usage_bytes=int(0.75 * GIB),
                shared_usage_bytes=int(0.3 * GIB),
                adapter_id="luid_0x00000000_0x0000D6B0_phys_0",
            ),
        ]
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            wddm_memory=WddmMemoryInfo(adapters=[adapter], processes=processes),
        )
        codes = finding_codes(report)
        self.assertIn("ollama_vram_process", codes)
        self.assertIn("gpu_process_competition", codes)
        ollama = next(f for f in report.findings if f.code == "ollama_vram_process")
        competitor = next(f for f in report.findings if f.code == "gpu_process_competition")
        self.assertIn("ollama", ollama.message)
        self.assertIn("0.80 GiB", ollama.message)
        self.assertIn("chrome (pid 200)", competitor.message)
        self.assertEqual(competitor.severity, "warn")

    def test_small_non_ollama_process_is_not_competition(self) -> None:
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            wddm_memory=self.make_wddm(0.44, 0.83),
        )
        self.assertNotIn("gpu_process_competition", finding_codes(report))
        self.assertNotIn("ollama_vram_process", finding_codes(report))

    def test_llama_cpp_model_larger_than_vram_warns(self) -> None:
        client = FakeClient(error="connection refused")
        llama_info = LlamaCppInfo(
            host="http://127.0.0.1:8080",
            model_alias="big-model",
            n_ctx=8192,
            model_size_bytes=8 * GIB,
        )
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(
                gpu_csv="NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 0 MiB, 6144 MiB, 621.47\n"
            ),
            environment={},
            llama_cpp=llama_info,
        )
        self.assertIn("llama_cpp_model_larger_than_vram", finding_codes(report))

    def test_llama_cpp_model_fits_has_no_vram_warning(self) -> None:
        client = FakeClient(error="connection refused")
        llama_info = LlamaCppInfo(
            host="http://127.0.0.1:8080",
            model_alias="small-model",
            n_ctx=4096,
            model_size_bytes=2 * GIB,
        )
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(
                gpu_csv="NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 0 MiB, 6144 MiB, 621.47\n"
            ),
            environment={},
            llama_cpp=llama_info,
        )
        self.assertNotIn("llama_cpp_model_larger_than_vram", finding_codes(report))


    def test_wddm_command_line_rendered_and_redacted(self) -> None:
        adapter = GpuAdapterMemory(
            name="luid_0x00000000_0x0000D6B0_phys_0",
            dedicated_usage_bytes=GIB,
            shared_usage_bytes=0,
        )
        process = GpuProcessMemory(
            pid=77,
            process_name="ollama",
            dedicated_usage_bytes=GIB // 2,
            shared_usage_bytes=0,
            adapter_id="luid_0x00000000_0x0000D6B0_phys_0",
            command_line="ollama runner --model C:\\Users\\secret\\m.gguf",
        )
        wddm = WddmMemoryInfo(adapters=[adapter], processes=[process])
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            wddm_memory=wddm,
        )
        text = format_report(report)
        self.assertIn("cmd: ollama runner", text)
        redacted = report.to_dict(redact=True)
        self.assertEqual(
            redacted["wddm"]["processes"][0]["command_line"], "<redacted>"
        )
        redacted_text = format_report(report, redact=True)
        self.assertNotIn("secret", redacted_text)

    def test_gpu_driver_reset_events_finding(self) -> None:
        events = GpuEventInfo(
            days=7,
            events=[
                GpuResetEvent(
                    timestamp="2026-12-01T10:00:00Z",
                    event_id=4101,
                    provider="Display",
                    level="Warning",
                )
            ],
        )
        client = FakeClient()
        with mock.patch(
            "gpu_doctor.diagnose.query_gpu_reset_events", return_value=events
        ):
            report = scan(
                client,
                nvidia_smi_runner=fake_nvidia_smi(),
                environment={},
                check_gpu_events=True,
            )
        codes = finding_codes(report)
        self.assertIn("gpu_driver_reset_events", codes)
        self.assertEqual(report.to_dict()["gpu_events"]["events"][0]["event_id"], 4101)
        self.assertIn("GPU driver events (last 7 days):", format_report(report))


class OpenAICompatRuntimeTests(NoWddmMixin, unittest.TestCase):
    def test_lmstudio_and_vllm_ready(self) -> None:
        client = FakeClient(error="connection refused")
        lmstudio = OpenAICompatInfo(
            kind="lmstudio",
            host="http://127.0.0.1:1234",
            models=[
                OpenAICompatModel(
                    id="qwen2.5-7b",
                    state="loaded",
                    max_context_length=32768,
                    loaded_context_length=8192,
                )
            ],
            loaded_model="qwen2.5-7b",
        )
        vllm = OpenAICompatInfo(
            kind="vllm",
            host="http://127.0.0.1:8000",
            models=[
                OpenAICompatModel(id="meta-llama/Llama-3.1-8B", max_context_length=131072)
            ],
            loaded_model="meta-llama/Llama-3.1-8B",
        )
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            lmstudio=lmstudio,
            vllm=vllm,
        )
        codes = finding_codes(report)
        self.assertIn("lmstudio_ready", codes)
        self.assertIn("vllm_ready", codes)
        self.assertEqual(report.to_dict()["lmstudio"]["loaded_model"], "qwen2.5-7b")
        self.assertEqual(
            report.to_dict()["vllm"]["models"][0]["max_context_length"], 131072
        )
        text = format_report(report)
        self.assertIn("LM Studio: http://127.0.0.1:1234 (qwen2.5-7b)", text)
        self.assertIn("loaded_ctx=8192", text)
        self.assertIn("vLLM: http://127.0.0.1:8000 (meta-llama/Llama-3.1-8B)", text)
        redacted = report.to_dict(redact=True)
        self.assertEqual(redacted["lmstudio"]["host"], "http://<redacted>")
        self.assertEqual(redacted["vllm"]["host"], "http://<redacted>")

    def test_explicit_runtime_hosts_unreachable(self) -> None:
        client = FakeClient(error="connection refused")
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            lmstudio_host="http://127.0.0.1:9999",
            vllm_host="http://127.0.0.1:9998",
        )
        codes = finding_codes(report)
        self.assertIn("lmstudio_unreachable", codes)
        self.assertIn("vllm_unreachable", codes)

    def test_generic_process_vram_without_runtime(self) -> None:
        adapter = GpuAdapterMemory(
            name="luid_0x00000000_0x0000D6B0_phys_0",
            dedicated_usage_bytes=int(0.4 * GIB),
            shared_usage_bytes=0,
        )
        process = GpuProcessMemory(
            pid=555,
            process_name="unknown-runtime",
            dedicated_usage_bytes=int(0.3 * GIB),
            shared_usage_bytes=0,
            adapter_id="luid_0x00000000_0x0000D6B0_phys_0",
        )
        client = FakeClient(error="connection refused")
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            wddm_memory=WddmMemoryInfo(adapters=[adapter], processes=[process]),
        )
        self.assertIn("generic_process_vram", finding_codes(report))


    def test_non_nvidia_fallback_detection(self) -> None:
        def runner(args, **kwargs):
            if "nvidia-smi" in str(args[0]):
                raise FileNotFoundError("nvidia-smi")
            if "rocm-smi" in str(args[0]):
                if "--showmeminfo" in args:
                    return completed(
                        "device,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
                        "card0,17179869184,4294967296\n"
                    )
                if "--showproductname" in args:
                    return completed("Card series: Radeon RX 7900 XTX\n")
            return completed(returncode=1)

        client = FakeClient(error="connection refused")
        report = scan(client, nvidia_smi_runner=runner, environment={})
        self.assertEqual(len(report.gpus), 1)
        self.assertEqual(report.gpus[0].vendor, "amd")
        codes = finding_codes(report)
        self.assertIn("gpu_vendor_fallback", codes)
        self.assertNotIn("gpu_not_found", codes)
        self.assertEqual(report.to_dict()["gpu"]["devices"][0]["vendor"], "amd")


class LlamaCppScanTests(NoWddmMixin, unittest.TestCase):
    def test_llama_cpp_info_and_slots_are_reported(self) -> None:
        client = FakeClient(error="connection refused")
        llama_info = LlamaCppInfo(
            host="http://127.0.0.1:8080",
            model_alias="qwen2.5",
            n_ctx=8192,
            total_slots=2,
            build_info="b4500",
        )
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            llama_cpp=llama_info,
        )
        codes = finding_codes(report)
        self.assertIn("llama_cpp_ready", codes)
        self.assertIn("llama_cpp_slots", codes)
        self.assertEqual(report.to_dict()["llama_cpp"]["n_ctx"], 8192)
        text = format_report(report)
        self.assertIn("llama.cpp: http://127.0.0.1:8080 (qwen2.5)", text)
        self.assertIn("n_ctx=8192, slots=2, build b4500", text)

    def test_explicit_llama_host_unreachable_warns(self) -> None:
        client = FakeClient(error="connection refused")
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
            llama_host="http://127.0.0.1:9999",
        )
        self.assertIn("llama_cpp_unreachable", finding_codes(report))

    def test_auto_probe_failure_is_silent(self) -> None:
        client = FakeClient(error="connection refused")
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={},
        )
        self.assertNotIn("llama_cpp_unreachable", finding_codes(report))
        self.assertIsNone(report.to_dict()["llama_cpp"])


class OllamaRuntimeDiagnosticTests(NoWddmMixin, unittest.TestCase):
    def test_multiple_loaded_models_warns(self) -> None:
        size = 2 * GIB
        client = FakeClient(
            installed=[
                OllamaModel(name="llama3.2:3b", size_bytes=size),
                OllamaModel(name="qwen2.5:7b", size_bytes=size),
            ],
            running=[
                RunningModel(name="llama3.2:3b", size_bytes=size, size_vram_bytes=size),
                RunningModel(name="qwen2.5:7b", size_bytes=size, size_vram_bytes=size),
            ],
            model_info=llama_info(),
        )
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi(), environment={})
        finding = next(f for f in report.findings if f.code == "multiple_loaded_models")
        self.assertEqual(finding.severity, "warn")
        self.assertIn("2 models", finding.message)

    def test_context_exceeds_model(self) -> None:
        info = llama_info()
        info["llama.context_length"] = 8192
        client = FakeClient(
            installed=[OllamaModel(name="llama3.2:3b", size_bytes=2 * GIB)],
            running=[
                RunningModel(
                    name="llama3.2:3b",
                    size_bytes=2 * GIB,
                    size_vram_bytes=2 * GIB,
                    context_length=32768,
                )
            ],
            model_info=info,
        )
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={"OLLAMA_CONTEXT_LENGTH": "32768"},
        )
        finding = next(f for f in report.findings if f.code == "context_exceeds_model")
        self.assertIn("8192", finding.message)
        self.assertIn("32768", finding.message)

    def test_context_within_limit_no_finding(self) -> None:
        info = llama_info()
        info["llama.context_length"] = 32768
        client = FakeClient(
            installed=[OllamaModel(name="llama3.2:3b", size_bytes=2 * GIB)],
            running=[
                RunningModel(
                    name="llama3.2:3b",
                    size_bytes=2 * GIB,
                    size_vram_bytes=2 * GIB,
                    context_length=4096,
                )
            ],
            model_info=info,
        )
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi(), environment={})
        self.assertNotIn("context_exceeds_model", finding_codes(report))

    def test_max_loaded_models_env_finding(self) -> None:
        client = FakeClient()
        report = scan(
            client,
            nvidia_smi_runner=fake_nvidia_smi(),
            environment={"OLLAMA_MAX_LOADED_MODELS": "3"},
        )
        self.assertIn("max_loaded_models", finding_codes(report))

    def test_log_scan_findings(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            log.write_text("CUDA error: out of memory\nfalling back to CPU\n", encoding="utf-8")
            client = FakeClient()
            report = scan(
                client,
                nvidia_smi_runner=fake_nvidia_smi(),
                environment={},
                ollama_log_path=str(log),
            )
        codes = finding_codes(report)
        self.assertIn("ollama_log_cuda_fallback", codes)
        self.assertIn("ollama_log_memory_error", codes)

    def test_log_scan_disabled_by_default(self) -> None:
        client = FakeClient()
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi(), environment={})
        self.assertFalse(
            [f for f in report.findings if f.code.startswith("ollama_log_")]
        )


if __name__ == "__main__":
    unittest.main()
