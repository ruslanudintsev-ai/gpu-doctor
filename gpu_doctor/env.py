"""Inspect Ollama-related environment overrides on the host."""

from __future__ import annotations

import os
from typing import Dict, Mapping, Optional

OLLAMA_ENV_KEYS = (
    "OLLAMA_HOST",
    "OLLAMA_MODELS",
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_KV_CACHE_TYPE",
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_GPU_OVERHEAD",
    "OLLAMA_NOPRUNE",
    "CUDA_VISIBLE_DEVICES",
)


def inspect_environment(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Return Ollama-related variables that are set to non-empty values."""
    source = os.environ if env is None else env
    found: Dict[str, str] = {}
    for key in OLLAMA_ENV_KEYS:
        value = source.get(key)
        if value is not None and str(value).strip():
            found[key] = str(value).strip()
    return found
