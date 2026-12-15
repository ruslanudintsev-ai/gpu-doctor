"""Human-readable rendering of scan reports and benchmark results."""

from __future__ import annotations

from typing import Any, Dict, List

from .benchmark import BenchmarkResult
from .diagnose import ScanReport
from .fit import FitCollection, FitResult
from .redaction import redact_urls
from .rules import Rule
from .tune import LlamaCppTuneResult, TuneResult
from .windows import effective_free_vram_bytes

SEVERITY_LABELS = {
    "error": "ERROR",
    "warn": "WARN",
    "info": "INFO",
    "ok": "OK",
}


def format_report(report: ScanReport, redact: bool = False) -> str:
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
    effective_bytes = effective_free_vram_bytes(report.gpus, report.wddm)
    if effective_bytes is not None:
        lines.append(f"Effective free VRAM: {effective_bytes / (1024.0 ** 3):.2f} GiB")

    if report.processes:
        lines.append("GPU processes:")
        for proc in report.processes:
            label = "<redacted>" if redact else proc.process_name
            lines.append(
                f"  pid {proc.pid}: {label} ({proc.used_memory_gib:.2f} GiB)"
            )

    if report.wddm is not None and report.wddm.primary_adapter is not None:
        adapter = report.wddm.primary_adapter
        lines.append("Windows GPU memory (WDDM):")
        lines.append(
            f"  dedicated: {adapter.dedicated_usage_gib:.2f} GiB, "
            f"shared: {adapter.shared_usage_gib:.2f} GiB, "
            f"committed: {adapter.total_committed_gib:.2f} GiB"
        )
        top_processes = report.wddm.primary_processes[:5]
        if top_processes:
            lines.append("  Top GPU processes:")
            for proc in top_processes:
                label = "<redacted>" if redact else (proc.process_name or "unknown")
                lines.append(
                    f"    {label} (pid {proc.pid}): "
                    f"{proc.dedicated_usage_gib:.2f} GiB dedicated, "
                    f"{proc.shared_usage_gib:.2f} GiB shared"
                )
                if proc.command_line:
                    cmd = "<redacted>" if redact else proc.command_line[:140]
                    lines.append(f"      cmd: {cmd}")

    if report.gpu_events is not None and report.gpu_events.events:
        lines.append(f"GPU driver events (last {report.gpu_events.days} days):")
        for event in report.gpu_events.events[:5]:
            lines.append(
                f"  {event.timestamp} event {event.event_id} ({event.provider}) {event.level}".rstrip()
            )

    if report.ollama_version:
        host_display = "<redacted>" if redact else report.ollama_host
        lines.append(f"Ollama: {report.ollama_version} at {host_display}")
    else:
        host_display = "<redacted>" if redact else report.ollama_host
        lines.append(f"Ollama: not reachable at {host_display}")

    if report.llama_cpp is not None:
        llama = report.llama_cpp
        host_display = "<redacted>" if redact else llama.host
        model_display = (
            (llama.model_alias or "llama.cpp model") if redact else llama.display_name
        )
        lines.append(f"llama.cpp: {host_display} ({model_display})")
        details: List[str] = []
        if llama.n_ctx is not None:
            details.append(f"n_ctx={llama.n_ctx}")
        if llama.total_slots is not None:
            details.append(f"slots={llama.total_slots}")
        if llama.build_info:
            details.append(f"build {llama.build_info}")
        if details:
            lines.append("  " + ", ".join(details))

    for label, runtime in (("LM Studio", report.lmstudio), ("vLLM", report.vllm)):
        if runtime is None:
            continue
        host_display = "<redacted>" if redact else runtime.host
        model_name = runtime.display_model() or "no models"
        lines.append(f"{label}: {host_display} ({model_name})")
        selected = runtime.selected_model_details()
        if selected is not None:
            details = []
            if selected.loaded_context_length is not None:
                details.append(f"loaded_ctx={selected.loaded_context_length}")
            if selected.max_context_length is not None:
                details.append(f"max_ctx={selected.max_context_length}")
            if selected.state:
                details.append(f"state={selected.state}")
            if details:
                lines.append("  " + ", ".join(details))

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
            value = "<redacted>" if redact else report.environment[key]
            lines.append(f"  {key}={value}")

    if report.benchmark is not None:
        lines.append(format_benchmark(report.benchmark))

    lines.append("Findings:")
    if report.findings:
        for finding in report.findings:
            label = SEVERITY_LABELS.get(finding.severity, finding.severity.upper())
            message = redact_urls(finding.message) if redact else finding.message
            lines.append(f"[{label}] {finding.code}: {message}")
            for item in finding.advice:
                advice = redact_urls(item) if redact else item
                lines.append(f"    - {advice}")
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
    if result.runs > 1 and result.median_tokens_per_second is not None:
        minimum = result.min_tokens_per_second or result.median_tokens_per_second
        maximum = result.max_tokens_per_second or result.median_tokens_per_second
        lines.append(
            f"  runs: {result.runs} (median {result.median_tokens_per_second:.1f}, "
            f"min {minimum:.1f}, max {maximum:.1f} tok/s)"
        )
    return "\n".join(lines)


def format_comparison(comparison: Dict[str, Any]) -> str:
    lines: List[str] = ["Comparison with baseline", "========================"]
    findings = comparison.get("findings") or {}
    for label, key in (
        ("Added findings", "added"),
        ("Resolved findings", "resolved"),
        ("Persisted findings", "persisted"),
    ):
        values = findings.get(key) or []
        lines.append(f"{label}: " + (", ".join(str(item) for item in values) or "none"))
    gpu = comparison.get("gpu") or {}
    if gpu.get("memory_free_mib_delta") is not None:
        lines.append(f"Free VRAM change: {gpu['memory_free_mib_delta']:+.1f} MiB")
    if gpu.get("memory_used_mib_delta") is not None:
        lines.append(f"Used VRAM change: {gpu['memory_used_mib_delta']:+.1f} MiB")
    benchmark = comparison.get("benchmark") or {}
    if benchmark.get("delta_tokens_per_second") is not None:
        lines.append(
            f"Benchmark speed change: {benchmark['delta_tokens_per_second']:+.2f} tok/s "
            f"({benchmark.get('baseline_tokens_per_second')} -> "
            f"{benchmark.get('current_tokens_per_second')})"
        )
    return "\n".join(lines)


def format_tune(result: TuneResult) -> str:
    lines: List[str] = ["GPU Doctor Tune", "================"]
    lines.append(f"Model: {result.model or 'not found'}")
    if result.free_vram_gib is not None:
        lines.append(f"Free VRAM: {result.free_vram_gib:.2f} GiB")
    if result.weights_gib is not None:
        lines.append(f"Model weights: {result.weights_gib:.2f} GiB")

    if result.candidates:
        lines.append("")
        lines.append(f"{'num_ctx':>8}  {'KV f16':>10}  {'est total':>10}  {'fits':>5}  {'speed':>12}")
        for candidate in result.candidates:
            kv = (
                f"{candidate.kv_cache_gib:.2f} GiB"
                if candidate.kv_cache_gib is not None
                else "unknown"
            )
            total = (
                f"{candidate.estimated_total_gib:.2f} GiB"
                if candidate.estimated_total_gib is not None
                else "unknown"
            )
            if candidate.fits_vram is True:
                fits = "yes"
            elif candidate.fits_vram is False:
                fits = "no"
            else:
                fits = "?"
            if candidate.error:
                speed = "failed"
            elif candidate.speed_tok_s is not None:
                speed = f"{candidate.speed_tok_s:.1f} tok/s"
            elif candidate.fits_vram is False:
                speed = "skipped"
            else:
                speed = "n/a"
            lines.append(
                f"{candidate.num_ctx:>8}  {kv:>10}  {total:>10}  {fits:>5}  {speed:>12}"
            )

    if result.recommended is not None:
        lines.append(f"Recommended: num_ctx={result.recommended}")
    else:
        lines.append("Recommended: none")

    if result.applied_model:
        lines.append(f"Applied model: {result.applied_model}")
        if result.recommended is not None:
            lines.append(
                f"  Run it with `ollama run {result.applied_model}`; "
                f"remove with `ollama rm {result.applied_model}`."
            )

    if result.notes:
        lines.append("Notes:")
        for note in result.notes:
            lines.append(f"  - {note}")
    return "\n".join(lines)


def format_fit(result: FitResult) -> str:
    lines: List[str] = ["GPU Doctor Fit", "=============="]
    lines.append(f"Model: {result.model_name}")
    if result.weights_gib is not None:
        lines.append(f"Weights: {result.weights_gib:.2f} GiB")
    if result.free_vram_gib is not None:
        lines.append(f"Free VRAM: {result.free_vram_gib:.2f} GiB")
    if result.fits_vram is not None:
        lines.append(f"Weights fit VRAM: {'yes' if result.fits_vram else 'no'}")
    if result.kv_per_1k_tokens_gib is not None:
        lines.append(
            f"KV cache (f16) per 1k tokens: {result.kv_per_1k_tokens_gib:.3f} GiB"
        )
    if result.candidates:
        lines.append("")
        lines.append(f"{'ctx_size':>8}  {'KV f16':>10}  {'est total':>10}  {'fits':>5}")
        for candidate in result.candidates:
            kv = (
                f"{candidate.kv_cache_gib:.2f} GiB"
                if candidate.kv_cache_gib is not None
                else "unknown"
            )
            total = (
                f"{candidate.estimated_total_gib:.2f} GiB"
                if candidate.estimated_total_gib is not None
                else "unknown"
            )
            fits = "yes" if candidate.fits_vram is True else "no" if candidate.fits_vram is False else "?"
            lines.append(
                f"{candidate.ctx_size:>8}  {kv:>10}  {total:>10}  {fits:>5}"
            )
    if result.recommended_ctx_size is not None:
        lines.append(f"Recommended ctx_size: {result.recommended_ctx_size}")
    else:
        lines.append("Recommended ctx_size: none")
    if result.notes:
        lines.append("Notes:")
        for note in result.notes:
            lines.append(f"  - {note}")
    return "\n".join(lines)


def format_fit_collection(collection: FitCollection) -> str:
    if len(collection.results) == 1 and not collection.notes:
        return format_fit(collection.results[0])
    lines: List[str] = ["GPU Doctor Fit", "=============="]
    if collection.free_vram_gib is not None:
        lines.append(f"Free VRAM: {collection.free_vram_gib:.2f} GiB")
    if collection.results:
        lines.append("")
        lines.append(f"{'Model':<36}  {'Weights':>9}  {'Rec ctx':>8}  {'Total@rec':>10}  {'Fits':>4}")
        for result in collection.results:
            weights = f"{result.weights_gib:.2f} GiB" if result.weights_gib is not None else "-"
            rec = str(result.recommended_ctx_size) if result.recommended_ctx_size is not None else "none"
            total_at_rec = "-"
            if result.recommended_ctx_size is not None:
                for candidate in result.candidates:
                    if candidate.ctx_size == result.recommended_ctx_size and candidate.estimated_total_gib is not None:
                        total_at_rec = f"{candidate.estimated_total_gib:.2f} GiB"
                        break
            fits = "yes" if result.fits_vram is True else "no" if result.fits_vram is False else "?"
            name = result.model_name
            if len(name) > 36:
                name = name[:33] + "..."
            lines.append(
                f"{name:<36}  {weights:>9}  {rec:>8}  {total_at_rec:>10}  {fits:>4}"
            )
    if collection.notes:
        lines.append("Notes:")
        for note in collection.notes:
            lines.append(f"  - {note}")
    return "\n".join(lines)


def format_rules(rules: List[Rule]) -> str:
    lines: List[str] = ["GPU Doctor Rules", "================"]
    for rule in rules:
        lines.append(
            f"[{rule.severity.upper()}] {rule.code} ({rule.category}): {rule.summary}"
        )
    return "\n".join(lines)


def format_llama_cpp_tune(result: LlamaCppTuneResult) -> str:
    lines: List[str] = ["llama.cpp Tune", "================"]
    lines.append(f"Server: {result.host} ({result.model})")
    current = []
    if result.n_ctx_current is not None:
        current.append(f"n_ctx={result.n_ctx_current}")
    if result.total_slots is not None:
        current.append(f"slots={result.total_slots}")
    if current:
        lines.append("Current: " + ", ".join(current))
    if result.free_vram_gib is not None:
        lines.append(f"Free VRAM: {result.free_vram_gib:.2f} GiB")
    if result.weights_gib is not None:
        lines.append(f"Model weights: {result.weights_gib:.2f} GiB")
    if result.kv_per_1k_tokens_gib is not None:
        lines.append(f"KV cache (f16) per 1k tokens: {result.kv_per_1k_tokens_gib:.3f} GiB")

    if result.candidates:
        lines.append("")
        lines.append(f"{'ctx_size':>8}  {'KV f16':>10}  {'est total':>10}  {'fits':>5}")
        for candidate in result.candidates:
            kv = (
                f"{candidate.kv_cache_gib:.2f} GiB"
                if candidate.kv_cache_gib is not None
                else "unknown"
            )
            total = (
                f"{candidate.estimated_total_gib:.2f} GiB"
                if candidate.estimated_total_gib is not None
                else "unknown"
            )
            if candidate.fits_vram is True:
                fits = "yes"
            elif candidate.fits_vram is False:
                fits = "no"
            else:
                fits = "?"
            lines.append(f"{candidate.ctx_size:>8}  {kv:>10}  {total:>10}  {fits:>5}")

    if result.benchmark is not None:
        lines.append(format_benchmark(result.benchmark))

    if result.recommended_ctx_size is not None:
        parallel = result.recommended_parallel or 1
        lines.append(
            f"Recommended: --ctx-size {result.recommended_ctx_size} --parallel {parallel}"
        )
    elif result.recommended_parallel is not None:
        lines.append(f"Recommended: --parallel {result.recommended_parallel}")
    else:
        lines.append("Recommended: none")

    if result.current_fits_vram is True:
        lines.append("Current settings fit the estimated free VRAM.")
    elif result.current_fits_vram is False:
        lines.append("Current settings may exceed the estimated free VRAM.")

    if result.suggested_command:
        lines.append(f"Suggested restart: {result.suggested_command}")

    if result.notes:
        lines.append("Notes:")
        for note in result.notes:
            lines.append(f"  - {note}")
    return "\n".join(lines)
