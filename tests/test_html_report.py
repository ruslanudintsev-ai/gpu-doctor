from __future__ import annotations

import unittest

from gpu_doctor.benchmark import BenchmarkResult
from gpu_doctor.diagnose import Finding, ScanReport
from gpu_doctor.gpu import GpuInfo, GpuProcess
from gpu_doctor.html_report import render_html_report
from gpu_doctor.kv import estimate_kv_cache
from gpu_doctor.llama_cpp import LlamaCppInfo
from gpu_doctor.ollama import OllamaModel, RunningModel
from gpu_doctor.report import format_report
from gpu_doctor.windows import GpuAdapterMemory, GpuProcessMemory, WddmMemoryInfo

GIB = 1024 ** 3


def llama_info() -> dict:
    return {
        "general.architecture": "llama",
        "llama.block_count": 32,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
        "llama.embedding_length": 4096,
    }


def make_report() -> ScanReport:
    return ScanReport(
        gpus=[GpuInfo("NVIDIA GeForce RTX 3060", 6144, 1024, 5120, "621.47")],
        processes=[GpuProcess(42, "python.exe", 512)],
        gpu_error=None,
        ollama_host="http://192.168.1.5:11434",
        ollama_version="0.40.21",
        ollama_error="Cannot reach Ollama at http://192.168.1.5:11434: connection refused",
        running=[
            RunningModel(
                name="llama3.2:3b",
                size_bytes=2 * GIB,
                size_vram_bytes=2 * GIB,
                context_length=4096,
            )
        ],
        installed=[OllamaModel(name="llama3.2:3b", size_bytes=2 * GIB)],
        selected_model="llama3.2:3b",
        model_info=llama_info(),
        kv_estimates={4096: estimate_kv_cache(llama_info(), 4096)},
        findings=[
            Finding(
                "warn",
                "partial_cpu_offload",
                "Bad <script>alert(1)</script> & stuff at http://192.168.1.5:11434",
                ["Do <b>this</b>", "Docs: https://example.com/ollama"],
            )
        ],
        cuda_version="12.8",
        environment={
            "OLLAMA_CONTEXT_LENGTH": "4096",
            "OLLAMA_MODELS": "C:\\Users\\secret\\models",
        },
        benchmark=BenchmarkResult(
            model="llama3.2:3b",
            num_ctx=4096,
            generated_tokens=32,
            eval_duration_s=1.0,
            wall_time_s=1.2,
            tokens_per_second=32.0,
        ),
        wddm=WddmMemoryInfo(
            adapters=[
                GpuAdapterMemory(
                    name="luid_0x1_0x2_phys_0",
                    dedicated_usage_bytes=GIB,
                    shared_usage_bytes=GIB // 2,
                )
            ],
            processes=[
                GpuProcessMemory(
                    pid=99,
                    process_name="secretapp.exe",
                    dedicated_usage_bytes=GIB // 2,
                    shared_usage_bytes=0,
                    adapter_id="luid_0x1_0x2_phys_0",
                )
            ],
        ),
        llama_cpp=LlamaCppInfo(
            host="http://127.0.0.1:8080",
            model_alias="qwen2.5",
            model_path="C:\\Users\\secret\\model.gguf",
            n_ctx=8192,
            total_slots=2,
            build_info="b4500",
            model_size_bytes=8 * GIB,
        ),
    )


class HtmlReportTests(unittest.TestCase):
    def test_render_contains_sections_and_escapes_html(self) -> None:
        html = render_html_report(make_report())
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("GPU Doctor Report", html)
        self.assertIn("partial_cpu_offload", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("Windows GPU memory (WDDM)", html)
        self.assertIn("secretapp.exe", html)
        self.assertIn("Benchmark", html)
        self.assertIn("KV cache estimates", html)
        self.assertIn("llama.cpp", html)
        self.assertIn("Effective free VRAM", html)
        self.assertIn("5.00 GiB", html)

    def test_redacted_html_hides_sensitive_values(self) -> None:
        html = render_html_report(make_report(), redact=True)
        self.assertNotIn("192.168.1.5", html)
        self.assertNotIn("secretapp.exe", html)
        self.assertNotIn("C:\\Users\\secret", html)
        self.assertNotIn("127.0.0.1:8080", html)
        self.assertNotIn("example.com", html)
        self.assertIn("http://&lt;redacted&gt;", html)
        self.assertIn("qwen2.5", html)
        self.assertIn("1 process(es)", html)

    def test_redacted_dict_and_text(self) -> None:
        report = make_report()
        data = report.to_dict(redact=True)
        self.assertEqual(data["ollama"]["host"], "http://<redacted>")
        self.assertNotIn("192.168.1.5", data["ollama"]["error"])
        self.assertIn("http://<redacted>", data["ollama"]["error"])
        self.assertNotIn("192.168.1.5", data["findings"][0]["message"])
        self.assertNotIn("example.com", data["findings"][0]["advice"][1])
        self.assertEqual(data["effective_free_vram_gib"], 5.0)
        self.assertEqual(data["environment"]["OLLAMA_MODELS"], "<redacted>")
        self.assertEqual(data["llama_cpp"]["model_path"], "<redacted>")
        self.assertEqual(data["llama_cpp"]["host"], "http://<redacted>")
        self.assertEqual(data["wddm"]["processes"][0]["process_name"], "<redacted>")

        text = format_report(report, redact=True)
        self.assertNotIn("192.168.1.5", text)
        self.assertNotIn("secretapp.exe", text)
        self.assertNotIn("C:\\Users\\secret", text)
        self.assertNotIn("example.com", text)
        self.assertIn("<redacted>", text)
        self.assertIn("Effective free VRAM: 5.00 GiB", text)

        normal_text = format_report(report)
        self.assertIn("192.168.1.5", normal_text)
        self.assertIn("secretapp.exe", normal_text)
        self.assertIn("example.com", normal_text)


if __name__ == "__main__":
    unittest.main()
