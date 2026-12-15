"""GPU discovery through ``nvidia-smi``.

Only the standard library is used so the package works in a fresh Python
installation without extra dependencies.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Callable, List, Optional

NVIDIA_SMI_GPU_QUERY = "name,memory.total,memory.used,memory.free,driver_version"
NVIDIA_SMI_PROCESS_QUERY = "pid,process_name,used_memory"

MIB_PER_GIB = 1024.0
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_CUDA_VERSION_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+(?:\.[0-9]+)?)")


class NvidiaSmiError(RuntimeError):
    """Raised when ``nvidia-smi`` is missing, fails or returns no data."""


@dataclass
class GpuInfo:
    name: str
    memory_total_mib: float
    memory_used_mib: float
    memory_free_mib: float
    driver_version: Optional[str] = None

    @property
    def memory_total_gib(self) -> float:
        return self.memory_total_mib / MIB_PER_GIB

    @property
    def memory_used_gib(self) -> float:
        return self.memory_used_mib / MIB_PER_GIB

    @property
    def memory_free_gib(self) -> float:
        return self.memory_free_mib / MIB_PER_GIB


@dataclass
class GpuProcess:
    pid: int
    process_name: str
    used_memory_mib: float

    @property
    def used_memory_gib(self) -> float:
        return self.used_memory_mib / MIB_PER_GIB


def _parse_mib(value: str) -> Optional[float]:
    match = _NUMBER_RE.search(value or "")
    if not match:
        return None
    return float(match.group(0))


def _split_csv_line(line: str, expected: int) -> Optional[List[str]]:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < expected:
        return None
    if len(parts) > expected:
        # Process names can contain commas; glue the middle fields back together.
        head = parts[: expected - 1]
        tail = parts[-(expected - 2) :] if expected > 2 else []
        middle = ", ".join(parts[expected - 1 : len(parts) - len(tail)]) if tail else parts[expected - 1]
        parts = head + [middle] + tail
    return parts


def parse_gpus(output: str) -> List[GpuInfo]:
    """Parse ``nvidia-smi --format=csv,noheader`` GPU query output."""
    gpus: List[GpuInfo] = []
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = _split_csv_line(line, 5)
        if not parts:
            continue
        name, total_raw, used_raw, free_raw, driver = parts[:5]
        total = _parse_mib(total_raw)
        used = _parse_mib(used_raw)
        free = _parse_mib(free_raw)
        if total is None or used is None or free is None:
            continue
        gpus.append(
            GpuInfo(
                name=name,
                memory_total_mib=total,
                memory_used_mib=used,
                memory_free_mib=free,
                driver_version=driver if driver and driver.upper() != "[N/A]" else None,
            )
        )
    return gpus


def parse_processes(output: str) -> List[GpuProcess]:
    """Parse ``nvidia-smi --query-compute-apps`` CSV output."""
    processes: List[GpuProcess] = []
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = _split_csv_line(line, 3)
        if not parts:
            continue
        pid_raw, name, mem_raw = parts[:3]
        used = _parse_mib(mem_raw)
        if used is None:
            continue
        try:
            pid = int(pid_raw)
        except ValueError:
            pid = 0
        processes.append(GpuProcess(pid=pid, process_name=name, used_memory_mib=used))
    return processes


def _run_nvidia_smi(
    args: List[str],
    runner: Callable[..., subprocess.CompletedProcess],
    executable: str,
    timeout: float,
) -> str:
    try:
        proc = runner(
            [executable, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise NvidiaSmiError(
            f"'{executable}' was not found. Install an NVIDIA driver or add nvidia-smi to PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise NvidiaSmiError(f"'{executable}' timed out after {timeout:g}s.") from exc
    except OSError as exc:
        raise NvidiaSmiError(f"Failed to run '{executable}': {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        message = f"'{executable}' exited with code {proc.returncode}"
        if detail:
            message = f"{message}: {detail}"
        raise NvidiaSmiError(message)
    return proc.stdout or ""


def parse_cuda_version(output: str) -> Optional[str]:
    """Extract the CUDA version from the ``nvidia-smi`` header."""
    match = _CUDA_VERSION_RE.search(output or "")
    return match.group(1) if match else None


def query_cuda_version(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    executable: str = "nvidia-smi",
    timeout: float = 5.0,
) -> Optional[str]:
    """Return the driver's CUDA version, or ``None`` when unavailable."""
    try:
        output = _run_nvidia_smi([], runner=runner, executable=executable, timeout=timeout)
    except NvidiaSmiError:
        return None
    return parse_cuda_version(output)


def query_gpus(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    executable: str = "nvidia-smi",
    timeout: float = 5.0,
) -> List[GpuInfo]:
    """Return GPUs reported by ``nvidia-smi``."""
    output = _run_nvidia_smi(
        [
            f"--query-gpu={NVIDIA_SMI_GPU_QUERY}",
            "--format=csv,noheader",
        ],
        runner=runner,
        executable=executable,
        timeout=timeout,
    )
    gpus = parse_gpus(output)
    if not gpus:
        raise NvidiaSmiError("nvidia-smi returned no GPU information.")
    return gpus


def query_processes(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    executable: str = "nvidia-smi",
    timeout: float = 5.0,
) -> List[GpuProcess]:
    """Return GPU compute processes; an empty list is fine when none are running."""
    try:
        output = _run_nvidia_smi(
            [
                f"--query-compute-apps={NVIDIA_SMI_PROCESS_QUERY}",
                "--format=csv,noheader",
            ],
            runner=runner,
            executable=executable,
            timeout=timeout,
        )
    except NvidiaSmiError:
        return []
    return parse_processes(output)
