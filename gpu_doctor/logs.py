"""Best-effort scanning of Ollama server logs for GPU/CUDA problems."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Mapping, Optional, Sequence

_MAX_TAIL_BYTES = 2_000_000
FINDING_CODES = ("ollama_log_cuda_fallback", "ollama_log_memory_error")

_CUDA_PATTERNS = (
    re.compile(r"cuda.{0,80}(error|failed|unavailable|not found|insufficient)", re.IGNORECASE),
    re.compile(r"failed to initialize.{0,40}cuda", re.IGNORECASE),
    re.compile(r"no compatible gpus", re.IGNORECASE),
    re.compile(r"ggml_cuda.{0,80}(error|failed)", re.IGNORECASE),
    re.compile(r"falling back to cpu", re.IGNORECASE),
    re.compile(r"running on cpu", re.IGNORECASE),
    re.compile(r"inference compute.{0,40}cpu", re.IGNORECASE),
)
_MEMORY_PATTERNS = (
    re.compile(r"out of memory", re.IGNORECASE),
    re.compile(r"cudamalloc failed", re.IGNORECASE),
    re.compile(r"failed to allocate", re.IGNORECASE),
    re.compile(r"alloc.{0,40}cuda.{0,40}fail", re.IGNORECASE),
)


@dataclass
class LogFinding:
    code: str
    log_name: str
    matches: int


def analyze_log_text(text: str) -> List[str]:
    """Return finding codes for CUDA fallback or memory errors found in log text."""
    codes: List[str] = []
    if any(pattern.search(text) for pattern in _CUDA_PATTERNS):
        codes.append("ollama_log_cuda_fallback")
    if any(pattern.search(text) for pattern in _MEMORY_PATTERNS):
        codes.append("ollama_log_memory_error")
    return codes


def _match_count(text: str, patterns: Sequence[re.Pattern]) -> int:
    count = 0
    for line in text.splitlines():
        if any(pattern.search(line) for pattern in patterns):
            count += 1
    return count


def scan_ollama_logs(paths: Sequence[Path]) -> List[LogFinding]:
    """Scan existing log files and return findings with match counts."""
    findings: List[LogFinding] = []
    for path in paths:
        try:
            if not path.is_file():
                continue
            size = path.stat().st_size
            with open(path, "rb") as handle:
                if size > _MAX_TAIL_BYTES:
                    handle.seek(size - _MAX_TAIL_BYTES)
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        codes = analyze_log_text(text)
        for code in codes:
            patterns = _CUDA_PATTERNS if code == "ollama_log_cuda_fallback" else _MEMORY_PATTERNS
            findings.append(
                LogFinding(code=code, log_name=path.name, matches=_match_count(text, patterns))
            )
    return findings


def default_ollama_log_paths(
    env: Optional[Mapping[str, str]] = None,
    platform: Optional[str] = None,
) -> List[Path]:
    """Likely Ollama log locations for the current platform."""
    source = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        base = source.get("LOCALAPPDATA")
        if not base:
            return []
        root = Path(base) / "Ollama"
        return [root / "server.log", root / "app.log"]
    home = Path.home()
    return [
        home / ".ollama" / "logs" / "server.log",
        Path("/var/log/ollama/ollama.log"),
    ]
