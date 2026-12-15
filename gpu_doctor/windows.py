"""Windows WDDM GPU memory telemetry via performance counters.

``nvidia-smi`` on Windows can under-report VRAM used by the desktop, browsers
and other WDDM clients. The GPU performance counters expose dedicated and
shared memory usage per adapter and per process without third-party packages.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

BYTES_PER_GIB = 1024.0 ** 3
_LUID_RE = re.compile(r"(luid_0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+_phys_\d+)")
_PID_RE = re.compile(r"^pid_(\d+)_")
OLLAMA_PROCESS_HINTS = ("ollama", "llama-server", "llama_server", "llama.cpp")

WDDM_QUERY_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
$adapters = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | ForEach-Object {
  [pscustomobject]@{
    Name = [string]$_.Name
    DedicatedUsage = [int64]$_.DedicatedUsage
    SharedUsage = [int64]$_.SharedUsage
    TotalCommitted = [int64]$_.TotalCommitted
  }
})
$processes = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object { $_.DedicatedUsage -gt 0 -or $_.SharedUsage -gt 0 } | ForEach-Object {
  $procId = 0
  if ($_.Name -match '^pid_(\d+)_') { $procId = [int]$Matches[1] }
  $procName = ''
  if ($procId -gt 0) {
    $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($proc) { $procName = [string]$proc.ProcessName }
  }
  [pscustomobject]@{
    Name = [string]$_.Name
    Pid = $procId
    ProcessName = $procName
    DedicatedUsage = [int64]$_.DedicatedUsage
    SharedUsage = [int64]$_.SharedUsage
  }
})
[pscustomobject]@{ adapters = $adapters; processes = $processes } | ConvertTo-Json -Depth 4 -Compress
"""


@dataclass
class GpuAdapterMemory:
    name: str
    dedicated_usage_bytes: int
    shared_usage_bytes: int
    total_committed_bytes: int = 0

    @property
    def dedicated_usage_gib(self) -> float:
        return self.dedicated_usage_bytes / BYTES_PER_GIB

    @property
    def shared_usage_gib(self) -> float:
        return self.shared_usage_bytes / BYTES_PER_GIB

    @property
    def total_committed_gib(self) -> float:
        return self.total_committed_bytes / BYTES_PER_GIB

    @property
    def luid(self) -> Optional[str]:
        match = _LUID_RE.search(self.name or "")
        return match.group(1) if match else None


@dataclass
class GpuProcessMemory:
    pid: int
    process_name: str
    dedicated_usage_bytes: int
    shared_usage_bytes: int
    adapter_id: Optional[str] = None

    @property
    def dedicated_usage_gib(self) -> float:
        return self.dedicated_usage_bytes / BYTES_PER_GIB

    @property
    def shared_usage_gib(self) -> float:
        return self.shared_usage_bytes / BYTES_PER_GIB

    @property
    def total_usage_bytes(self) -> int:
        return self.dedicated_usage_bytes + self.shared_usage_bytes


@dataclass
class WddmMemoryInfo:
    adapters: List[GpuAdapterMemory] = field(default_factory=list)
    processes: List[GpuProcessMemory] = field(default_factory=list)

    @property
    def primary_adapter(self) -> Optional[GpuAdapterMemory]:
        if not self.adapters:
            return None
        return max(
            self.adapters,
            key=lambda adapter: (adapter.dedicated_usage_bytes, adapter.total_committed_bytes),
        )

    @property
    def primary_processes(self) -> List[GpuProcessMemory]:
        primary = self.primary_adapter
        if primary is None:
            return []
        luid = primary.luid
        if luid is None:
            return []
        matching = [proc for proc in self.processes if proc.adapter_id == luid]
        return sorted(matching, key=lambda proc: proc.total_usage_bytes, reverse=True)


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def parse_wddm_memory(payload: Any) -> Optional[WddmMemoryInfo]:
    """Parse JSON produced by ``WDDM_QUERY_SCRIPT``."""
    if not isinstance(payload, dict):
        return None
    adapters: List[GpuAdapterMemory] = []
    for item in _as_list(payload.get("adapters")):
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or item.get("name") or "")
        if not name:
            continue
        adapters.append(
            GpuAdapterMemory(
                name=name,
                dedicated_usage_bytes=_as_int(
                    item.get("DedicatedUsage", item.get("dedicated_usage_bytes"))
                ),
                shared_usage_bytes=_as_int(
                    item.get("SharedUsage", item.get("shared_usage_bytes"))
                ),
                total_committed_bytes=_as_int(
                    item.get("TotalCommitted", item.get("total_committed_bytes"))
                ),
            )
        )
    processes: List[GpuProcessMemory] = []
    for item in _as_list(payload.get("processes")):
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or item.get("name") or "")
        pid = _as_int(item.get("Pid", item.get("pid")))
        if not pid and name:
            match = _PID_RE.search(name)
            if match:
                pid = int(match.group(1))
        luid_match = _LUID_RE.search(name)
        processes.append(
            GpuProcessMemory(
                pid=pid,
                process_name=str(item.get("ProcessName") or item.get("process_name") or ""),
                dedicated_usage_bytes=_as_int(
                    item.get("DedicatedUsage", item.get("dedicated_usage_bytes"))
                ),
                shared_usage_bytes=_as_int(
                    item.get("SharedUsage", item.get("shared_usage_bytes"))
                ),
                adapter_id=luid_match.group(1) if luid_match else None,
            )
        )
    if not adapters and not processes:
        return None
    return WddmMemoryInfo(adapters=adapters, processes=processes)


def query_wddm_memory(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    timeout: float = 10.0,
    platform: str = sys.platform,
) -> Optional[WddmMemoryInfo]:
    """Return WDDM GPU memory usage on Windows, or ``None`` when unavailable."""
    if platform != "win32":
        return None
    try:
        proc = runner(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                WDDM_QUERY_SCRIPT,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    output = (proc.stdout or "").lstrip("\ufeff").strip()
    if not output:
        return None
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return None
    return parse_wddm_memory(payload)


def is_ollama_related_process(process: GpuProcessMemory) -> bool:
    """Best-effort classification of Ollama/llama.cpp processes by name."""
    name = (process.process_name or "").lower()
    return any(hint in name for hint in OLLAMA_PROCESS_HINTS)


def effective_free_vram_bytes(
    gpus: List[Any],
    wddm: Optional[WddmMemoryInfo],
) -> Optional[int]:
    """Estimate free VRAM in bytes, accounting for WDDM dedicated usage on Windows.

    ``gpus`` is a list of :class:`gpu_doctor.gpu.GpuInfo`. Returns ``None`` when
    no GPU information is available.
    """
    if not gpus:
        return None
    gpu = gpus[0]
    reserved_mib = float(gpu.memory_used_mib)
    if wddm is not None and wddm.primary_adapter is not None:
        dedicated_mib = wddm.primary_adapter.dedicated_usage_bytes / (1024.0 * 1024.0)
        reserved_mib = max(reserved_mib, dedicated_mib)
    free_mib = max(0.0, float(gpu.memory_total_mib) - reserved_mib)
    return int(free_mib * 1024 * 1024)
