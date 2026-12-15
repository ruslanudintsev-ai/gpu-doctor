"""Automatic context-size tuning by estimating memory and benchmarking candidates."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlparse

from .benchmark import BenchmarkResult, run_benchmark, run_llama_cpp_benchmark
from .diagnose import AUTO_WDDM, DEFAULT_CONTEXTS, diagnose_speed, models_match, scan
from .gguf import GgufError, read_gguf_metadata
from .gpu import NvidiaSmiError, query_gpus
from .kv import estimate_kv_cache
from .llama_cpp import LlamaCppClient, LlamaCppError, LlamaCppInfo
from .ollama import OllamaClient, OllamaError
from .schema import SCHEMA_VERSION
from .windows import (
    WddmMemoryInfo,
    available_for_model_bytes,
    effective_free_vram_bytes,
    query_wddm_memory,
)

GIB = 1024.0 ** 3


@dataclass
class TuneCandidate:
    num_ctx: int
    kv_cache_gib: Optional[float]
    estimated_total_gib: Optional[float]
    fits_vram: Optional[bool]
    benchmark: Optional[BenchmarkResult] = None
    error: Optional[str] = None

    @property
    def speed_tok_s(self) -> Optional[float]:
        if self.benchmark is None:
            return None
        return self.benchmark.tokens_per_second

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_ctx": self.num_ctx,
            "kv_cache_gib": (
                round(self.kv_cache_gib, 3) if self.kv_cache_gib is not None else None
            ),
            "estimated_total_gib": (
                round(self.estimated_total_gib, 3)
                if self.estimated_total_gib is not None
                else None
            ),
            "fits_vram": self.fits_vram,
            "speed_tok_s": (
                round(self.speed_tok_s, 2) if self.speed_tok_s is not None else None
            ),
            "error": self.error,
        }


@dataclass
class TuneResult:
    model: Optional[str]
    free_vram_gib: Optional[float]
    weights_gib: Optional[float]
    candidates: List[TuneCandidate] = field(default_factory=list)
    recommended: Optional[int] = None
    notes: List[str] = field(default_factory=list)
    applied_model: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "model": self.model,
            "free_vram_gib": (
                round(self.free_vram_gib, 2) if self.free_vram_gib is not None else None
            ),
            "weights_gib": (
                round(self.weights_gib, 2) if self.weights_gib is not None else None
            ),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "recommended": self.recommended,
            "notes": list(self.notes),
            "applied_model": self.applied_model,
        }


def tune(
    client: OllamaClient,
    model: Optional[str] = None,
    contexts: Sequence[int] = DEFAULT_CONTEXTS,
    tokens: int = 32,
    nvidia_smi_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    nvidia_smi_executable: str = "nvidia-smi",
    wddm_memory: Any = AUTO_WDDM,
) -> TuneResult:
    """Benchmark candidate context sizes and recommend one that fits VRAM."""
    context_list = sorted({int(ctx) for ctx in contexts if int(ctx) > 0})
    report = scan(
        client,
        nvidia_smi_runner=nvidia_smi_runner,
        nvidia_smi_executable=nvidia_smi_executable,
        model=model,
        contexts=context_list,
        benchmark=False,
        environment={},
        wddm_memory=wddm_memory,
        llama_cpp=None,
        lmstudio=None,
        vllm=None,
    )
    if report.ollama_error:
        raise OllamaError(report.ollama_error)

    base_free_bytes = effective_free_vram_bytes(report.gpus, report.wddm)
    free_vram_gib = base_free_bytes / GIB if base_free_bytes is not None else None

    selected = report.selected_model
    if not selected:
        return TuneResult(
            model=None,
            free_vram_gib=free_vram_gib,
            weights_gib=None,
            notes=["No model found in Ollama. Pull one with `ollama pull <model>` or pass --model."],
        )

    weights_bytes = 0
    for installed_model in report.installed:
        if models_match(installed_model.name, selected):
            weights_bytes = installed_model.size_bytes
            break
    running_selected = None
    for running_model in report.running:
        if models_match(running_model.name, selected):
            running_selected = running_model
            if not weights_bytes:
                weights_bytes = running_model.size_bytes
            break
    free_bytes = available_for_model_bytes(
        report.gpus,
        base_free_bytes,
        running_selected.size_vram_bytes if running_selected is not None else 0,
    )
    free_vram_gib = free_bytes / GIB if free_bytes is not None else None
    weights_gib = weights_bytes / GIB if weights_bytes else None

    candidates: List[TuneCandidate] = []
    for context in context_list:
        estimate = (
            estimate_kv_cache(report.model_info, context, "f16") if report.model_info else None
        )
        kv_gib = estimate.gib if estimate is not None else None
        estimated_total_gib: Optional[float] = None
        if estimate is not None and weights_bytes:
            estimated_total_gib = (estimate.total_bytes + weights_bytes) / GIB
        fits: Optional[bool] = None
        if estimated_total_gib is not None and free_bytes is not None:
            fits = estimated_total_gib * GIB <= free_bytes * 0.90
        candidates.append(
            TuneCandidate(
                num_ctx=context,
                kv_cache_gib=kv_gib,
                estimated_total_gib=estimated_total_gib,
                fits_vram=fits,
            )
        )

    for candidate in candidates:
        if candidate.fits_vram is False:
            continue
        try:
            candidate.benchmark = run_benchmark(
                client,
                selected,
                tokens=tokens,
                num_ctx=candidate.num_ctx,
            )
        except OllamaError as exc:
            candidate.error = str(exc)

    measured = [
        candidate
        for candidate in candidates
        if candidate.speed_tok_s is not None and candidate.fits_vram is not False
    ]
    recommended: Optional[int] = None
    if measured:
        best_speed = max(candidate.speed_tok_s or 0.0 for candidate in measured)
        within = [
            candidate
            for candidate in measured
            if (candidate.speed_tok_s or 0.0) >= best_speed * 0.9
        ]
        recommended = max(within, key=lambda candidate: candidate.num_ctx).num_ctx
    else:
        fitting = [candidate for candidate in candidates if candidate.fits_vram is True]
        if fitting:
            recommended = max(fitting, key=lambda candidate: candidate.num_ctx).num_ctx

    notes: List[str] = []
    skipped = [candidate for candidate in candidates if candidate.fits_vram is False]
    if skipped:
        notes.append(
            f"Skipped benchmarking {len(skipped)} context(s) that do not fit the VRAM estimate."
        )
    failed = [candidate for candidate in candidates if candidate.error]
    if failed:
        ctx_values = ", ".join(str(candidate.num_ctx) for candidate in failed)
        notes.append(f"Benchmark failed for num_ctx={ctx_values}.")
    if not report.model_info:
        notes.append("KV cache could not be estimated because model metadata is missing.")
    if free_bytes is None:
        notes.append("Free VRAM is unknown; VRAM fit estimates are skipped.")
    if free_bytes is not None and candidates and all(
        candidate.fits_vram is False for candidate in candidates
    ):
        notes.append(
            "No candidate context fits the VRAM estimate; use a smaller quantization/model."
        )
    if recommended is not None and measured:
        notes.append(
            f"Recommended num_ctx={recommended} "
            "(largest context within 10% of the fastest measured speed)."
        )

    return TuneResult(
        model=selected,
        free_vram_gib=free_vram_gib,
        weights_gib=weights_gib,
        candidates=candidates,
        recommended=recommended,
        notes=notes,
    )


def derived_model_name(base_model: str, num_ctx: int) -> str:
    """Name for a derived Ollama model created from a tune recommendation."""
    return f"{base_model}-ctx{int(num_ctx)}"


def apply_tune(
    client: OllamaClient,
    result: TuneResult,
    name: Optional[str] = None,
) -> str:
    """Create a derived Ollama model using the recommended num_ctx."""
    if not result.model:
        raise OllamaError("No model selected for tuning.")
    if result.recommended is None:
        raise OllamaError("No recommended context to apply.")
    target = name or derived_model_name(result.model, result.recommended)
    client.create_model(
        target,
        from_model=result.model,
        parameters={"num_ctx": int(result.recommended)},
    )
    result.applied_model = target
    return target


@dataclass
class LlamaCppContextOption:
    ctx_size: int
    kv_cache_gib: Optional[float]
    estimated_total_gib: Optional[float]
    fits_vram: Optional[bool]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ctx_size": self.ctx_size,
            "kv_cache_gib": (
                round(self.kv_cache_gib, 3) if self.kv_cache_gib is not None else None
            ),
            "estimated_total_gib": (
                round(self.estimated_total_gib, 3)
                if self.estimated_total_gib is not None
                else None
            ),
            "fits_vram": self.fits_vram,
        }


@dataclass
class LlamaCppTuneResult:
    host: str
    model: str
    n_ctx_current: Optional[int]
    total_slots: Optional[int]
    free_vram_gib: Optional[float]
    weights_gib: Optional[float]
    kv_per_1k_tokens_gib: Optional[float] = None
    candidates: List[LlamaCppContextOption] = field(default_factory=list)
    recommended_ctx_size: Optional[int] = None
    recommended_parallel: Optional[int] = None
    current_fits_vram: Optional[bool] = None
    benchmark: Optional[BenchmarkResult] = None
    suggested_command: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "host": self.host,
            "model": self.model,
            "n_ctx_current": self.n_ctx_current,
            "total_slots": self.total_slots,
            "free_vram_gib": (
                round(self.free_vram_gib, 2) if self.free_vram_gib is not None else None
            ),
            "weights_gib": (
                round(self.weights_gib, 2) if self.weights_gib is not None else None
            ),
            "kv_per_1k_tokens_gib": (
                round(self.kv_per_1k_tokens_gib, 4)
                if self.kv_per_1k_tokens_gib is not None
                else None
            ),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "recommended_ctx_size": self.recommended_ctx_size,
            "recommended_parallel": self.recommended_parallel,
            "current_fits_vram": self.current_fits_vram,
            "benchmark": self.benchmark.to_dict() if self.benchmark is not None else None,
            "suggested_command": self.suggested_command,
            "notes": list(self.notes),
        }


def build_llama_restart_command(
    info: LlamaCppInfo,
    recommended_ctx_size: Optional[int],
    recommended_parallel: Optional[int],
) -> Optional[str]:
    """Build a copy-pasteable llama-server restart command when guidance exists."""
    if recommended_ctx_size is None and recommended_parallel is None:
        return None
    parts = ["llama-server"]
    if info.model_path:
        path = info.model_path
        parts.extend(["-m", f'"{path}"' if " " in path else path])
    if recommended_ctx_size is not None:
        parts.extend(["--ctx-size", str(int(recommended_ctx_size))])
    if recommended_parallel is not None:
        parts.extend(["--parallel", str(int(recommended_parallel))])
    parsed = urlparse(info.host if "://" in info.host else f"http://{info.host}")
    if parsed.hostname:
        parts.extend(["--host", parsed.hostname])
    if parsed.port:
        parts.extend(["--port", str(parsed.port)])
    return " ".join(parts)


def tune_llama_cpp(
    client: LlamaCppClient,
    contexts: Sequence[int] = DEFAULT_CONTEXTS,
    tokens: int = 32,
    nvidia_smi_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    nvidia_smi_executable: str = "nvidia-smi",
    wddm_memory: Any = AUTO_WDDM,
) -> LlamaCppTuneResult:
    """Estimate context sizes for llama.cpp using local GGUF metadata and VRAM."""
    info = client.info()
    context_list = sorted({int(ctx) for ctx in contexts if int(ctx) > 0})

    gpus: List[Any] = []
    try:
        gpus = query_gpus(runner=nvidia_smi_runner, executable=nvidia_smi_executable)
    except NvidiaSmiError:
        gpus = []
    wddm = query_wddm_memory() if wddm_memory is AUTO_WDDM else wddm_memory
    free_bytes = effective_free_vram_bytes(gpus, wddm)
    free_vram_gib = free_bytes / GIB if free_bytes is not None else None

    metadata: Optional[Dict[str, Any]] = None
    notes: List[str] = []
    model_path = info.model_path
    if not model_path:
        notes.append("llama.cpp did not report model_path; KV-cache estimates are skipped.")
    else:
        try:
            metadata = read_gguf_metadata(model_path)
        except GgufError as exc:
            notes.append(f"GGUF metadata unavailable ({exc}); KV-cache estimates are skipped.")

    weights_bytes = info.model_size_bytes
    if not weights_bytes and model_path and os.path.isfile(model_path):
        try:
            weights_bytes = os.path.getsize(model_path)
        except OSError:
            weights_bytes = None
    weights_gib = weights_bytes / GIB if weights_bytes else None

    candidates: List[LlamaCppContextOption] = []
    kv_per_1k: Optional[float] = None
    if metadata is not None:
        per_1k = estimate_kv_cache(metadata, 1024, "f16")
        if per_1k is not None:
            kv_per_1k = per_1k.gib
        for context in context_list:
            estimate = estimate_kv_cache(metadata, context, "f16")
            kv_gib = estimate.gib if estimate is not None else None
            estimated_total = (
                (weights_bytes + estimate.total_bytes) / GIB
                if estimate is not None and weights_bytes
                else None
            )
            fits: Optional[bool] = None
            if estimated_total is not None and free_bytes is not None:
                fits = estimated_total * GIB <= free_bytes * 0.95
            candidates.append(
                LlamaCppContextOption(
                    ctx_size=context,
                    kv_cache_gib=kv_gib,
                    estimated_total_gib=estimated_total,
                    fits_vram=fits,
                )
            )

    fitting = [candidate for candidate in candidates if candidate.fits_vram is True]
    recommended_ctx_size = (
        max(fitting, key=lambda candidate: candidate.ctx_size).ctx_size if fitting else None
    )
    recommended_parallel = 1 if (info.total_slots or 1) > 1 else None

    current_fits: Optional[bool] = None
    if metadata is not None and info.n_ctx is not None and weights_bytes:
        total_ctx = info.n_ctx * (info.total_slots or 1)
        current_estimate = estimate_kv_cache(metadata, total_ctx, "f16")
        if current_estimate is not None and free_bytes is not None:
            current_fits = (weights_bytes + current_estimate.total_bytes) <= free_bytes * 0.95

    total_slots = info.total_slots or 1
    if total_slots > 1:
        notes.append(
            f"Server runs {total_slots} parallel slots; each slot multiplies KV-cache memory. "
            "Start llama-server with `--parallel 1` for single-user inference."
        )
    if free_bytes is None:
        notes.append("Free VRAM is unknown; VRAM fit estimates are skipped.")
    if metadata is not None and candidates and all(
        candidate.fits_vram is False for candidate in candidates
    ):
        notes.append(
            "No candidate --ctx-size fits the VRAM estimate; use a smaller quantization/model."
        )
    if current_fits is False:
        target_hint = f"--ctx-size {recommended_ctx_size}" if recommended_ctx_size else "a smaller --ctx-size"
        notes.append(
            f"Current n_ctx={info.n_ctx} across {total_slots} slot(s) may exceed free VRAM; "
            f"restart llama-server with `{target_hint} --parallel 1`."
        )
    elif current_fits is True:
        notes.append("Current llama.cpp context fits the free VRAM estimate.")

    benchmark: Optional[BenchmarkResult] = None
    try:
        benchmark = run_llama_cpp_benchmark(
            client,
            model=info.display_name,
            tokens=tokens,
            num_ctx=info.n_ctx,
        )
    except LlamaCppError as exc:
        notes.append(f"Benchmark failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive for custom clients
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        notes.append(f"Benchmark failed: {exc}")

    speed = benchmark.tokens_per_second if benchmark is not None else None
    if current_fits is True and total_slots == 1 and speed is not None:
        assessment = diagnose_speed(speed, fully_on_gpu=True)
        if assessment.severity == "ok":
            notes.append(
                f"Benchmark measured {speed:.1f} tok/s and current settings fit VRAM; "
                "current flags are reasonable."
            )
        else:
            notes.append(
                f"Benchmark measured {speed:.1f} tok/s despite fitting VRAM; "
                "check competing GPU apps or model quantization."
            )

    suggested_command = build_llama_restart_command(
        info, recommended_ctx_size, recommended_parallel
    )
    if suggested_command:
        notes.append("Keep your other llama-server flags (such as `-ngl`) when restarting.")

    return LlamaCppTuneResult(
        host=info.host,
        model=info.display_name,
        n_ctx_current=info.n_ctx,
        total_slots=info.total_slots,
        free_vram_gib=free_vram_gib,
        weights_gib=weights_gib,
        kv_per_1k_tokens_gib=kv_per_1k,
        candidates=candidates,
        recommended_ctx_size=recommended_ctx_size,
        recommended_parallel=recommended_parallel,
        current_fits_vram=current_fits,
        benchmark=benchmark,
        suggested_command=suggested_command,
        notes=notes,
    )
