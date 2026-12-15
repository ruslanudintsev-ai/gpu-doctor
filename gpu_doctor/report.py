"""Human-readable rendering of scan reports and benchmark results."""

from __future__ import annotations

from typing import List

from .benchmark import BenchmarkResult
from .diagnose import ScanReport

SEVERITY_LABELS = {
    "error": "ERROR",
    "warn": "WARN",
    "info": "INFO",
    "ok": "OK",
}


def format_report(report: ScanReport) -> str:
    lines: List[str] = ["GPU Doctor Report", "================="]

    if report.gpus:
        for gpu in report.gpus:
            lines.append(
                f"GPU: {gpu.name} "
                f"({gpu.memory_total_gib:.1f} GiB VRAM, "
                f"{gpu.memory_free_gib:.1f} GiB free, "
                f"{gpu.memory_used_gib:.1f} GiB used)"
            )
            if gpu.driver_version:
                lines.append(f"Driver: {gpu.driver_version}")
    else:
        lines.append("GPU: not detected")
    if report.cuda_version:
        lines.append(f"CUDA: {report.cuda_version}")

    if report.processes:
        lines.append("GPU processes:")
        for proc in report.processes:
            lines.append(
                f"  pid {proc.pid}: {proc.process_name} ({proc.used_memory_gib:.2f} GiB)"
            )

    if report.ollama_version:
        lines.append(f"Ollama: {report.ollama_version} at {report.ollama_host}")
    else:
        lines.append(f"Ollama: not reachable at {report.ollama_host}")

    lines.append("Running models:")
    if report.running:
        for model in report.running:
            ratio = model.offload_ratio
            if ratio is None:
                placement = "offload unknown"
            elif ratio >= 0.95:
                placement = f"{ratio * 100:.0f}% on GPU"
            else:
                placement = f"{ratio * 100:.0f}% on GPU, {100 - ratio * 100:.0f}% on CPU"
            ctx = f", context {model.context_length}" if model.context_length else ""
            lines.append(
                f"  {model.name}: {model.size_bytes / (1024 ** 3):.2f} GiB, {placement}{ctx}"
            )
    else:
        lines.append("  (none)")

    if report.selected_model:
        lines.append(f"Selected model: {report.selected_model}")

    if report.kv_estimates:
        lines.append("KV cache estimates (f16):")
        for context in sorted(report.kv_estimates):
            estimate = report.kv_estimates[context]
            if estimate is None:
                lines.append(f"  num_ctx={context}: insufficient model metadata")
            else:
                lines.append(f"  num_ctx={context}: {estimate.gib:.2f} GiB")

    if report.environment:
        lines.append("Environment overrides:")
        for key in sorted(report.environment):
            lines.append(f"  {key}={report.environment[key]}")

    if report.benchmark is not None:
        lines.append(format_benchmark(report.benchmark))

    lines.append("Findings:")
    if report.findings:
        for finding in report.findings:
            label = SEVERITY_LABELS.get(finding.severity, finding.severity.upper())
            lines.append(f"[{label}] {finding.code}: {finding.message}")
            for item in finding.advice:
                lines.append(f"    - {item}")
    else:
        lines.append("  (none)")

    problems = [f for f in report.findings if f.severity in ("warn", "error")]
    if not problems:
        lines.append("No warnings detected.")
    return "\n".join(lines)


def format_benchmark(result: BenchmarkResult) -> str:
    ctx = f"num_ctx={result.num_ctx}" if result.num_ctx is not None else "default context"
    lines = [f"Benchmark: {result.model} ({ctx})"]
    lines.append(f"  generated: {result.generated_tokens} tokens")
    lines.append(f"  eval time: {result.eval_duration_s:.2f}s (wall {result.wall_time_s:.2f}s)")
    if result.tokens_per_second is None:
        lines.append("  speed: unknown")
    else:
        lines.append(f"  speed: {result.tokens_per_second:.1f} tok/s")
    return "\n".join(lines)
