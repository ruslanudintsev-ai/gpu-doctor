"""Inspect Ollama-related environment overrides on the host."""

from __future__ import annotations

import os
import sys
from typing import Callable, Dict, Mapping, Optional

OLLAMA_ENV_KEYS = (
    "OLLAMA_HOST",
    "OLLAMA_MODELS",
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_KEEP_ALIVE",
    "OLLAMA_KV_CACHE_TYPE",
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_GPU_OVERHEAD",
    "OLLAMA_NOPRUNE",
    "CUDA_VISIBLE_DEVICES",
)


def _read_windows_registry() -> Dict[str, str]:
    """Read user-level environment variables from the Windows registry."""
    if sys.platform != "win32":
        return {}
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return {}
    found: Dict[str, str] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            for name in OLLAMA_ENV_KEYS:
                try:
                    value, _value_type = winreg.QueryValueEx(key, name)
                except OSError:
                    continue
                if isinstance(value, str) and value.strip():
                    found[name] = value.strip()
    except OSError:
        return {}
    return found


def read_registry_environment(
    platform: Optional[str] = None,
    reader: Optional[Callable[[], Dict[str, str]]] = None,
) -> Dict[str, str]:
    """Return relevant environment values stored in the Windows user registry."""
    if reader is not None:
        return {key: str(value).strip() for key, value in reader().items() if str(value).strip()}
    if platform is not None and platform != "win32":
        return {}
    return _read_windows_registry()


def inspect_environment(
    env: Optional[Mapping[str, str]] = None,
    include_registry: bool = True,
) -> Dict[str, str]:
    """Return Ollama-related variables that are set to non-empty values.

    When ``env`` is given explicitly, only that mapping is used (useful for
    tests and snapshots). With ``env=None`` the current process environment is
    combined with Windows user registry values, process environment winning.
    """
    if env is not None:
        source = env
        registry: Dict[str, str] = {}
    else:
        source = os.environ
        registry = read_registry_environment() if include_registry else {}
    found: Dict[str, str] = {}
    for key in OLLAMA_ENV_KEYS:
        value = source.get(key)
        if value is not None and str(value).strip():
            found[key] = str(value).strip()
    for key, value in registry.items():
        if key in OLLAMA_ENV_KEYS and key not in found and value:
            found[key] = value
    return found
