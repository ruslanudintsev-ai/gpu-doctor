"""Environment fix recommendations and script rendering."""

from __future__ import annotations

import re
from typing import Dict

from .diagnose import ScanReport

_CONTEXT_RE = re.compile(r"OLLAMA_CONTEXT_LENGTH=(\d+)")
_LIMIT_RE = re.compile(r"trained context length \((\d+)\)")


def recommend_env(report: ScanReport) -> Dict[str, str]:
    """Derive recommended Ollama environment variables from scan findings."""
    by_code = {finding.code: finding for finding in report.findings}
    env: Dict[str, str] = {}

    degraded = any(
        code in by_code
        for code in ("partial_cpu_offload", "context_pressure", "model_larger_than_free_vram")
    )
    if degraded:
        env["OLLAMA_NUM_PARALLEL"] = "1"
        env["OLLAMA_KV_CACHE_TYPE"] = "q8_0"
        for code in ("partial_cpu_offload", "context_pressure"):
            finding = by_code.get(code)
            if finding is None:
                continue
            for advice in finding.advice:
                match = _CONTEXT_RE.search(advice)
                if match:
                    env["OLLAMA_CONTEXT_LENGTH"] = match.group(1)
                    break
            if "OLLAMA_CONTEXT_LENGTH" in env:
                break
        if "OLLAMA_CONTEXT_LENGTH" not in env:
            env["OLLAMA_CONTEXT_LENGTH"] = "4096"

    if "parallel_slots" in by_code:
        env["OLLAMA_NUM_PARALLEL"] = "1"
    if "multiple_loaded_models" in by_code or "max_loaded_models" in by_code:
        env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    if "context_exceeds_model" in by_code:
        match = _LIMIT_RE.search(by_code["context_exceeds_model"].message)
        if match:
            env["OLLAMA_CONTEXT_LENGTH"] = match.group(1)
    return env


def render_env_script(env: Dict[str, str], shell: str) -> str:
    """Render a copy-pasteable environment script for PowerShell or bash."""
    normalised = shell.lower()
    if normalised not in ("powershell", "bash"):
        raise ValueError(f"Unsupported shell for --export-env: {shell}")
    lines = [
        "# GPU Doctor recommended Ollama environment",
        "# Generated from scan findings. Review before applying.",
    ]
    if not env:
        lines.append("# No Ollama environment changes recommended by this scan.")
        return "\n".join(lines) + "\n"
    for key in sorted(env):
        value = env[key]
        if normalised == "powershell":
            safe_value = value.replace("'", "''")
            lines.append(
                f"[Environment]::SetEnvironmentVariable('{key}', '{safe_value}', 'User')"
            )
        else:
            safe_value = value.replace("'", "'\"'\"'")
            lines.append(f"export {key}='{safe_value}'")
    if normalised == "powershell":
        lines.append("# Restart Ollama so the new user environment variables take effect.")
    else:
        lines.append("# Restart Ollama so the new environment variables take effect.")
    return "\n".join(lines) + "\n"
