"""Automatic context-size tuning by estimating memory and benchmarking candidates."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .benchmark import BenchmarkResult, run_benchmark
from .diagnose import AUTO_WDDM, DEFAULT_CONTEXTS, models_match, scan
from .kv import estimate_kv_cache
from .ollama import OllamaClient, OllamaError
from .windows import WddmMemoryInfo, effective_free_vram_bytes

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
    )
    if report.ollama_error:
        raise OllamaError(report.ollama_error)

    free_bytes = effective_free_vram_bytes(report.gpus, report.wddm)
    free_vram_gib = free_bytes / GIB if free_bytes is not None else None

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
    if not weights_bytes:
        for running_model in report.running:
            if models_match(running_model.name, selected):
                weights_bytes = running_model.size_bytes
                break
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
            fits = estimated_total_gib * GIB <= free_bytes * 0.95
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
