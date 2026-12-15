from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from gpu_doctor.diagnose import scan
from gpu_doctor.llama_cpp import LlamaCppInfo
from gpu_doctor.ollama import OllamaError, OllamaModel, RunningModel
from gpu_doctor.openai_compat import OpenAICompatInfo, OpenAICompatModel
from gpu_doctor.schema_check import validate
from gpu_doctor.windows import (
    GpuAdapterMemory,
    GpuProcessMemory,
    WddmMemoryInfo,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
SCAN_SCHEMA = json.loads(
    (Path(__file__).resolve().parents[1] / "schema" / "scan-report.schema.json").read_text(
        encoding="utf-8"
    )
)
GIB = 1024 ** 3
ADAPTER_NAME = "luid_0x00000000_0x0000D6B0_phys_0"


def completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=""
    )


class FixtureClient:
    host = "http://127.0.0.1:11434"

    def __init__(self, fixture: Dict[str, Any]) -> None:
        self._error = fixture.get("ollama_error")
        self._installed = [
            OllamaModel(name=item["name"], size_bytes=int(item.get("size_bytes", 0)))
            for item in fixture.get("installed", [])
        ]
        self._running = [
            RunningModel(
                name=item["name"],
                size_bytes=int(item.get("size_bytes", 0)),
                size_vram_bytes=int(item.get("size_vram_bytes", 0)),
                context_length=item.get("context_length"),
            )
            for item in fixture.get("running", [])
        ]
        self._model_info = fixture.get("model_info") or {}
        self._show_error = fixture.get("show_error")
        self._generate_response = fixture.get("generate_response") or {}
        self._generate_error = fixture.get("generate_error")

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
        if self._show_error:
            raise OllamaError(self._show_error)
        return self._model_info

    def generate(
        self,
        model: str,
        prompt: str,
        num_predict: int = 64,
        num_ctx: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self._generate_error:
            raise OllamaError(self._generate_error)
        return dict(self._generate_response)


def make_runner(fixture: Dict[str, Any]):
    gpu_csv = fixture.get(
        "gpu_csv", "NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 0 MiB, 6144 MiB, 621.47\n"
    )

    def runner(args, **kwargs):
        if fixture.get("gpu_missing"):
            raise FileNotFoundError("nvidia-smi")
        if any("compute-apps" in str(part) for part in args):
            return completed("")
        if any("--query-gpu" in str(part) for part in args):
            return completed(gpu_csv)
        return completed("CUDA Version: 12.8\n")

    return runner


def make_wddm(payload: Optional[Dict[str, Any]]) -> Optional[WddmMemoryInfo]:
    if not payload:
        return None
    adapter = GpuAdapterMemory(
        name=ADAPTER_NAME,
        dedicated_usage_bytes=int(float(payload.get("dedicated_gib", 0)) * GIB),
        shared_usage_bytes=int(float(payload.get("shared_gib", 0)) * GIB),
        total_committed_bytes=int(
            (float(payload.get("dedicated_gib", 0)) + float(payload.get("shared_gib", 0)))
            * GIB
        ),
    )
    processes = [
        GpuProcessMemory(
            pid=int(item.get("pid", 0)),
            process_name=str(item.get("name", "")),
            dedicated_usage_bytes=int(float(item.get("dedicated_gib", 0)) * GIB),
            shared_usage_bytes=int(float(item.get("shared_gib", 0)) * GIB),
            adapter_id=ADAPTER_NAME,
        )
        for item in payload.get("processes", [])
    ]
    return WddmMemoryInfo(adapters=[adapter], processes=processes)


def make_openai_info(payload: Optional[Dict[str, Any]]) -> Optional[OpenAICompatInfo]:
    if not payload:
        return None
    models = [
        OpenAICompatModel(
            id=str(item.get("id", "")),
            state=item.get("state"),
            max_context_length=item.get("max_context_length"),
            loaded_context_length=item.get("loaded_context_length"),
        )
        for item in payload.get("models", [])
    ]
    return OpenAICompatInfo(
        kind=str(payload.get("kind", "lmstudio")),
        host=str(payload.get("host", "http://127.0.0.1")),
        models=models,
        loaded_model=payload.get("loaded_model"),
    )


def make_llama_info(payload: Optional[Dict[str, Any]]) -> Optional[LlamaCppInfo]:
    if not payload:
        return None
    return LlamaCppInfo(
        host=str(payload.get("host", "http://127.0.0.1:8080")),
        model_alias=str(payload.get("model_alias", "")),
        model_path=str(payload.get("model_path", "")),
        n_ctx=payload.get("n_ctx"),
        total_slots=payload.get("total_slots"),
        build_info=str(payload.get("build_info", "")),
        model_size_bytes=payload.get("model_size_bytes"),
    )


class RegressionFixtureTests(unittest.TestCase):
    def test_all_fixtures(self) -> None:
        fixture_paths = sorted(FIXTURE_DIR.glob("*.json"))
        self.assertTrue(fixture_paths)
        for path in fixture_paths:
            with self.subTest(fixture=path.name):
                fixture = json.loads(path.read_text(encoding="utf-8"))
                client = FixtureClient(fixture)
                report = scan(
                    client,
                    nvidia_smi_runner=make_runner(fixture),
                    environment=fixture.get("environment", {}),
                    wddm_memory=make_wddm(fixture.get("wddm")),
                    llama_host=fixture.get("llama_host"),
                    llama_cpp=make_llama_info(fixture.get("llama_cpp")),
                    benchmark=bool(fixture.get("benchmark")),
                    benchmark_tokens=int(fixture.get("benchmark_tokens", 16)),
                    lmstudio=make_openai_info(fixture.get("lmstudio")),
                    vllm=make_openai_info(fixture.get("vllm")),
                )
                codes = {finding.code for finding in report.findings}
                for expected in fixture.get("expected_codes", []):
                    self.assertIn(expected, codes, f"{path.name}: missing {expected}")
                for absent in fixture.get("absent_codes", []):
                    self.assertNotIn(absent, codes, f"{path.name}: unexpected {absent}")
                schema_errors = validate(report.to_dict(), SCAN_SCHEMA)
                self.assertEqual(schema_errors, [], f"{path.name}: {schema_errors}")


if __name__ == "__main__":
    unittest.main()
