"""VRAM fit planning for GGUF model files and directories."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .diagnose import AUTO_WDDM, DEFAULT_CONTEXTS
from .gguf import GgufError, read_gguf_metadata
from .gpu import NvidiaSmiError, query_gpus
from .kv import estimate_kv_cache
from .schema import SCHEMA_VERSION
from .windows import effective_free_vram_bytes, query_wddm_memory

GIB = 1024.0 ** 3
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*$")
_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024 ** 2,
    "mb": 1024 ** 2,
    "mib": 1024 ** 2,
    "g": 1024 ** 3,
    "gb": 1024 ** 3,
    "gib": 1024 ** 3,
    "t": 1024 ** 4,
    "tb": 1024 ** 4,
    "tib": 1024 ** 4,
}


def parse_size(text: str) -> int:
    """Parse a human-readable size such as ``4.5GiB`` or ``4096MiB`` into bytes."""
    match = _SIZE_RE.match(str(text or ""))
    if not match:
        raise ValueError(f"Invalid size: {text!r}")
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit not in _SIZE_UNITS:
        raise ValueError(f"Unknown size unit: {unit!r}")
    return int(value * _SIZE_UNITS[unit])


@dataclass
class FitCandidate:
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
class FitResult:
    model_path: str
    model_name: str
    weights_gib: Optional[float]
    free_vram_gib: Optional[float]
    kv_per_1k_tokens_gib: Optional[float] = None
    candidates: List[FitCandidate] = field(default_factory=list)
    recommended_ctx_size: Optional[int] = None
    fits_vram: Optional[bool] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_path": self.model_path,
            "model_name": self.model_name,
            "weights_gib": (
                round(self.weights_gib, 3) if self.weights_gib is not None else None
            ),
            "free_vram_gib": (
                round(self.free_vram_gib, 2) if self.free_vram_gib is not None else None
            ),
            "kv_per_1k_tokens_gib": (
                round(self.kv_per_1k_tokens_gib, 4)
                if self.kv_per_1k_tokens_gib is not None
                else None
            ),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "recommended_ctx_size": self.recommended_ctx_size,
            "fits_vram": self.fits_vram,
            "notes": list(self.notes),
        }


@dataclass
class FitCollection:
    free_vram_gib: Optional[float]
    results: List[FitResult] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "free_vram_gib": (
                round(self.free_vram_gib, 2) if self.free_vram_gib is not None else None
            ),
            "models": [result.to_dict() for result in self.results],
            "notes": list(self.notes),
        }


def fit_model(
    path: str,
    free_bytes: Optional[int],
    contexts: Sequence[int] = DEFAULT_CONTEXTS,
) -> FitResult:
    """Estimate context sizes for a single GGUF file."""
    file_path = Path(path)
    weights_bytes: Optional[int]
    try:
        weights_bytes = os.path.getsize(file_path)
    except OSError:
        weights_bytes = None
    weights_gib = weights_bytes / GIB if weights_bytes is not None else None
    free_vram_gib = free_bytes / GIB if free_bytes is not None else None
    notes: List[str] = []

    fits_vram: Optional[bool] = None
    if weights_bytes is not None and free_bytes is not None:
        fits_vram = weights_bytes <= free_bytes * 0.95

    metadata: Optional[Dict[str, Any]] = None
    try:
        metadata = read_gguf_metadata(str(file_path))
    except GgufError as exc:
        notes.append(f"GGUF metadata unavailable ({exc}); KV-cache estimates are skipped.")

    kv_per_1k: Optional[float] = None
    candidates: List[FitCandidate] = []
    if metadata is not None:
        per_1k = estimate_kv_cache(metadata, 1024, "f16")
        if per_1k is not None:
            kv_per_1k = per_1k.gib
        for context in sorted({int(ctx) for ctx in contexts if int(ctx) > 0}):
            estimate = estimate_kv_cache(metadata, context, "f16")
            kv_gib = estimate.gib if estimate is not None else None
            total_gib = (
                (weights_bytes + estimate.total_bytes) / GIB
                if estimate is not None and weights_bytes is not None
                else None
            )
            fits: Optional[bool] = None
            if total_gib is not None and free_bytes is not None:
                fits = total_gib * GIB <= free_bytes * 0.95
            candidates.append(
                FitCandidate(
                    ctx_size=context,
                    kv_cache_gib=kv_gib,
                    estimated_total_gib=total_gib,
                    fits_vram=fits,
                )
            )

    fitting = [candidate for candidate in candidates if candidate.fits_vram is True]
    recommended = (
        max(fitting, key=lambda candidate: candidate.ctx_size).ctx_size if fitting else None
    )
    if free_bytes is None:
        notes.append("Free VRAM is unknown; VRAM fit estimates are skipped.")
    if candidates and free_bytes is not None and all(
        candidate.fits_vram is False for candidate in candidates
    ):
        notes.append(
            "No candidate context fits free VRAM; use a smaller quantization or free memory."
        )
    if fits_vram is False:
        notes.append("Model weights alone exceed free VRAM; the model will spill to system RAM.")

    return FitResult(
        model_path=str(file_path),
        model_name=file_path.name,
        weights_gib=weights_gib,
        free_vram_gib=free_vram_gib,
        kv_per_1k_tokens_gib=kv_per_1k,
        candidates=candidates,
        recommended_ctx_size=recommended,
        fits_vram=fits_vram,
        notes=notes,
    )


def fit_size(size_bytes: int, free_bytes: Optional[int]) -> FitResult:
    """Fit check for a model when only its size is known."""
    free_vram_gib = free_bytes / GIB if free_bytes is not None else None
    fits: Optional[bool] = None
    if free_bytes is not None:
        fits = size_bytes <= free_bytes * 0.95
    notes = ["Provide a GGUF file to estimate context sizes and KV cache."]
    if fits is False:
        notes.append("Model weights exceed free VRAM; use a smaller quantization or free memory.")
    if free_bytes is None:
        notes.append("Free VRAM is unknown; VRAM fit estimates are skipped.")
    return FitResult(
        model_path="",
        model_name=f"{size_bytes / GIB:.2f} GiB model",
        weights_gib=size_bytes / GIB,
        free_vram_gib=free_vram_gib,
        fits_vram=fits,
        notes=notes,
    )


def collect_fit(
    path: Optional[str] = None,
    size_bytes: Optional[int] = None,
    contexts: Sequence[int] = DEFAULT_CONTEXTS,
    nvidia_smi_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    nvidia_smi_executable: str = "nvidia-smi",
    wddm_memory: Any = AUTO_WDDM,
) -> FitCollection:
    """Collect GPU headroom and fit one model, a directory of GGUF files, or a raw size."""
    gpus: List[Any] = []
    try:
        gpus = query_gpus(runner=nvidia_smi_runner, executable=nvidia_smi_executable)
    except NvidiaSmiError:
        gpus = []
    wddm = query_wddm_memory() if wddm_memory is AUTO_WDDM else wddm_memory
    free_bytes = effective_free_vram_bytes(gpus, wddm)
    free_vram_gib = free_bytes / GIB if free_bytes is not None else None

    context_list = sorted({int(ctx) for ctx in contexts if int(ctx) > 0})
    notes: List[str] = []
    results: List[FitResult] = []
    if size_bytes is not None:
        results = [fit_size(size_bytes, free_bytes)]
    elif path is not None:
        target = Path(path)
        if target.is_dir():
            files = sorted(target.rglob("*.gguf"))
            if not files:
                notes.append(f"No .gguf files found in {path}.")
            results = [fit_model(str(file_path), free_bytes, context_list) for file_path in files]
        elif target.is_file():
            results = [fit_model(str(target), free_bytes, context_list)]
        else:
            raise ValueError(f"Model path not found: {path}")

    if free_bytes is None:
        notes.append("GPU free VRAM is unknown; fit estimates are skipped.")
    return FitCollection(free_vram_gib=free_vram_gib, results=results, notes=notes)
