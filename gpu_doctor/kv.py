"""Rough KV-cache estimation from Ollama /api/show model metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional

DTYPE_BYTES = {
    "f16": 2.0,
    "q8_0": 1.0,
    "q4_0": 0.5,
}

GIB = 1024.0 ** 3


@dataclass
class KvCacheEstimate:
    architecture: str
    context: int
    dtype: str
    layers: int
    kv_heads_total: float
    key_length: int
    value_length: int
    bytes_per_element: float
    total_bytes: float

    @property
    def gib(self) -> float:
        return self.total_bytes / GIB


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _kv_heads_total(raw: Any, layers: int) -> Optional[float]:
    if isinstance(raw, (list, tuple)):
        values = [v for v in raw if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not values:
            return None
        return float(sum(int(v) for v in values))
    heads = _as_int(raw)
    if heads is None:
        return None
    return float(heads * layers)


def estimate_kv_cache(
    model_info: Mapping[str, Any],
    context: int,
    dtype: str = "f16",
) -> Optional[KvCacheEstimate]:
    """Estimate KV-cache size for a GGUF model at ``context`` tokens.

    Returns ``None`` when essential GGUF metadata is missing.
    """
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"Unsupported KV cache dtype: {dtype}")
    if not model_info or context <= 0:
        return None
    architecture = model_info.get("general.architecture")
    if not architecture:
        return None
    arch = str(architecture)
    layers = _as_int(model_info.get(f"{arch}.block_count"))
    if not layers or layers <= 0:
        return None
    head_count = _as_int(model_info.get(f"{arch}.attention.head_count"))
    kv_heads = model_info.get(f"{arch}.attention.head_count_kv")
    if kv_heads is None:
        kv_heads = head_count
    kv_heads_total = _kv_heads_total(kv_heads, layers)
    if not kv_heads_total:
        return None
    embedding_length = _as_int(model_info.get(f"{arch}.embedding_length"))
    key_length = _as_int(model_info.get(f"{arch}.attention.key_length"))
    if not key_length:
        if head_count and embedding_length:
            key_length = max(1, embedding_length // head_count)
        else:
            return None
    value_length = _as_int(model_info.get(f"{arch}.attention.value_length")) or key_length
    bytes_per_element = DTYPE_BYTES[dtype]
    total_bytes = float(kv_heads_total) * float(key_length + value_length) * float(context) * bytes_per_element
    return KvCacheEstimate(
        architecture=arch,
        context=context,
        dtype=dtype,
        layers=layers,
        kv_heads_total=kv_heads_total,
        key_length=key_length,
        value_length=value_length,
        bytes_per_element=bytes_per_element,
        total_bytes=total_bytes,
    )


def estimate_many(
    model_info: Mapping[str, Any],
    contexts: List[int],
    dtype: str = "f16",
) -> dict:
    """Estimate KV cache for several context sizes keyed by context length."""
    result = {}
    for ctx in contexts:
        result[int(ctx)] = estimate_kv_cache(model_info, int(ctx), dtype=dtype)
    return result
