from __future__ import annotations

import subprocess
import unittest
from typing import Any, Dict, List, Optional

from gpu_doctor.diagnose import ScanReport, diagnose_speed, scan
from gpu_doctor.ollama import OllamaError, OllamaModel, RunningModel

GIB = 1024 ** 3
GPU_CSV = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 1024 MiB, 5120 MiB, 621.47\n"


def completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def fake_nvidia_smi(gpu_csv: str = GPU_CSV):
    def runner(args, **kwargs):
        if any("compute-apps" in str(part) for part in args):
            return completed("")
        return completed(gpu_csv)

    return runner


class FakeClient:
    host = "http://127.0.0.1:11434"

    def __init__(
        self,
        installed: Optional[List[OllamaModel]] = None,
        running: Optional[List[RunningModel]] = None,
        model_info: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        self._installed = installed or []
        self._running = running or []
        self._model_info = model_info or {}
        self._error = error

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


class ScanTests(unittest.TestCase):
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
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi())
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
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi())
        pressure = next(f for f in report.findings if f.code == "context_pressure")
        self.assertEqual(pressure.severity, "warn")
        self.assertTrue(any("num_ctx=4096" in advice for advice in pressure.advice))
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
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi())
        self.assertIn("model_fully_on_gpu", finding_codes(report))
        self.assertIn("context_fits", finding_codes(report))
        self.assertFalse([f for f in report.findings if f.severity in ("warn", "error")])

    def test_ollama_unreachable(self) -> None:
        client = FakeClient(error="connection refused")
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi())
        self.assertEqual(finding_codes(report), ["ollama_unreachable"])
        self.assertTrue(report.ollama_error)

    def test_no_gpu_detected(self) -> None:
        def runner(args, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        client = FakeClient(error="connection refused")
        report = scan(client, nvidia_smi_runner=runner)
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
        report = scan(client, nvidia_smi_runner=fake_nvidia_smi())
        data = report.to_dict()
        self.assertTrue(data["gpu"]["detected"])
        self.assertEqual(data["models"]["selected"], "llama3.2:3b")
        self.assertIn("4096", data["kv_cache_gib_f16"])
        self.assertIsInstance(data["findings"], list)


class SpeedTests(unittest.TestCase):
    def test_speed_thresholds(self) -> None:
        self.assertEqual(diagnose_speed(None).code, "speed_unknown")
        self.assertEqual(diagnose_speed(1.5, True).code, "speed_very_slow")
        self.assertEqual(diagnose_speed(5.0, True).code, "speed_low")
        self.assertEqual(diagnose_speed(30.0, True).code, "speed_ok")
        self.assertEqual(diagnose_speed(30.0, False).code, "speed_slow_offload")


if __name__ == "__main__":
    unittest.main()
