"""User configuration loading for GPU Doctor."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


class ConfigError(RuntimeError):
    """Raised when the GPU Doctor config file cannot be read or parsed."""


def config_path(
    env: Optional[Mapping[str, str]] = None,
    platform: Optional[str] = None,
) -> Path:
    """Return the config file path, respecting GPU_DOCTOR_CONFIG and platform conventions."""
    source = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    override = source.get("GPU_DOCTOR_CONFIG")
    if override:
        return Path(override).expanduser()
    if plat == "win32":
        appdata = source.get("APPDATA")
        if appdata:
            return Path(appdata) / "gpu-doctor" / "config.json"
        return Path.home() / ".config" / "gpu-doctor" / "config.json"
    xdg = source.get("XDG_CONFIG_HOME")
    root = Path(xdg) if xdg else Path.home() / ".config"
    return root / "gpu-doctor" / "config.json"


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the JSON config; a missing file is treated as an empty config."""
    target = Path(path) if path is not None else config_path()
    if not target.is_file():
        return {}
    try:
        raw = target.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read config {target}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config {target} must contain a JSON object.")
    return data
