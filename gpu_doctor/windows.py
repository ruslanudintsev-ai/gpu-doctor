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
$rawProcesses = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object { $_.DedicatedUsage -gt 0 -or $_.SharedUsage -gt 0 } | ForEach-Object {
  $procId = 0
  if ($_.Name -match '^pid_(\d+)_') { $procId = [int]$Matches[1] }
  [pscustomobject]@{
    Name = [string]$_.Name
    Pid = $procId
    DedicatedUsage = [int64]$_.DedicatedUsage
    SharedUsage = [int64]$_.SharedUsage
  }
})
$procInfo = @{}
$targetPids = @($rawProcesses | ForEach-Object { $_.Pid } | Where-Object { $_ -gt 0 } | Select-Object -Unique)
if ($targetPids.Count -gt 0) {
  Get-CimInstance Win32_Process | Where-Object { $targetPids -contains [int]$_.ProcessId } | ForEach-Object {
    $procInfo[[int]$_.ProcessId] = [string]$_.CommandLine
  }
}
$processes = @($rawProcesses | ForEach-Object {
  $procId = [int]$_.Pid
  $procName = ''
  $procCmd = ''
  if ($procId -gt 0) {
    $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($proc) { $procName = [string]$proc.ProcessName }
    if ($procInfo.ContainsKey($procId)) { $procCmd = [string]$procInfo[$procId] }
  }
  [pscustomobject]@{
    Name = [string]$_.Name
    Pid = $procId
    ProcessName = $procName
    CommandLine = $procCmd
    DedicatedUsage = [int64]$_.DedicatedUsage
    SharedUsage = [int64]$_.SharedUsage
  }
})
[pscustomobject]@{ adapters = $adapters; processes = $processes } | ConvertTo-Json -Depth 4 -Compress
"""

GPU_EVENTS_SCRIPT = r"""
$cutoff = (Get-Date).AddDays(-__DAYS__)
$events = @(Get-WinEvent -FilterHashtable @{ LogName='System'; StartTime=$cutoff } -ErrorAction SilentlyContinue | Where-Object { $_.Id -eq 4101 -or $_.ProviderName -match 'nvlddmkm|NVRM|Display' } | Select-Object -First 10 | ForEach-Object {
  [pscustomobject]@{
    TimeCreated = $_.TimeCreated.ToString('o')
    Id = [int]$_.Id
    ProviderName = [string]$_.ProviderName
    LevelDisplayName = [string]$_.LevelDisplayName
  }
})
$events | ConvertTo-Json -Compress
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
    command_line: str = ""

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
                command_line=str(item.get("CommandLine") or item.get("command_line") or ""),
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


@dataclass
class GpuResetEvent:
    timestamp: str
    event_id: int
    provider: str = ""
    level: str = ""


@dataclass
class GpuEventInfo:
    days: int = 7
    events: List[GpuResetEvent] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "days": self.days,
            "events": [
                {
                    "timestamp": event.timestamp,
                    "event_id": event.event_id,
                    "provider": event.provider,
                    "level": event.level,
                }
                for event in self.events
            ],
        }


def parse_gpu_events(payload: Any, days: int = 7) -> GpuEventInfo:
    if not payload:
        return GpuEventInfo(days=days, events=[])
    items = payload if isinstance(payload, list) else [payload]
    events: List[GpuResetEvent] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        events.append(
            GpuResetEvent(
                timestamp=str(item.get("TimeCreated") or item.get("timestamp") or ""),
                event_id=_as_int(item.get("Id", item.get("event_id"))),
                provider=str(item.get("ProviderName") or item.get("provider") or ""),
                level=str(item.get("LevelDisplayName") or item.get("level") or ""),
            )
        )
    return GpuEventInfo(days=days, events=events)


def query_gpu_reset_events(
    days: int = 7,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    timeout: float = 15.0,
    platform: str = sys.platform,
) -> Optional[GpuEventInfo]:
    """Check the Windows System event log for GPU driver timeout/reset events."""
    if platform != "win32":
        return None
    script = GPU_EVENTS_SCRIPT.replace("__DAYS__", str(int(days)))
    try:
        proc = runner(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                script,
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
        return parse_gpu_events(None, days)
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return None
    return parse_gpu_events(payload, days)


def available_for_model_bytes(
    gpus: List[Any],
    free_bytes: Optional[int],
    model_vram_bytes: int = 0,
) -> Optional[int]:
    """Estimate VRAM available to a model, including its own currently loaded VRAM.

    When the model is already resident, ``free_bytes`` excludes its allocation;
    adding that allocation back (while keeping other reserved VRAM excluded)
    gives a realistic budget for evaluating other context sizes.
    """
    if free_bytes is None:
        return None
    if not gpus or not model_vram_bytes:
        return free_bytes
    total_bytes = int(gpus[0].memory_total_mib * 1024 * 1024)
    reserved = max(0, total_bytes - free_bytes)
    other_reserved = max(0, reserved - int(model_vram_bytes))
    return max(0, min(total_bytes, total_bytes - other_reserved))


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
