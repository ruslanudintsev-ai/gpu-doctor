"""GPU discovery through ``nvidia-smi``.

Only the standard library is used so the package works in a fresh Python
installation without extra dependencies.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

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
    vendor: str = "nvidia"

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


def parse_amd_rocm_csv(output: str) -> List[Tuple[str, float, float]]:
    """Parse ``rocm-smi --showmeminfo vram --csv`` into (device, total_mib, used_mib)."""
    lines = [line.strip() for line in (output or "").splitlines() if line.strip()]
    if not lines:
        return []
    start = 0
    total_idx: Optional[int] = None
    used_idx: Optional[int] = None
    header = lines[0].lower()
    if "device" in header or "vram" in header:
        start = 1
        columns = [column.strip().lower() for column in lines[0].split(",")]
        for index, column in enumerate(columns):
            if "total" in column and "vram" in column and "used" not in column:
                total_idx = index
            if "used" in column and "vram" in column:
                used_idx = index
    results: List[Tuple[str, float, float]] = []
    for line in lines[start:]:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            total_raw = parts[total_idx if total_idx is not None else 1]
            used_raw = parts[used_idx if used_idx is not None else 2]
        except IndexError:
            continue
        match_total = _NUMBER_RE.search(total_raw)
        match_used = _NUMBER_RE.search(used_raw)
        if not match_total or not match_used:
            continue
        total_bytes = float(match_total.group(0))
        used_bytes = float(match_used.group(0))
        results.append((parts[0], total_bytes / (1024.0 * 1024.0), used_bytes / (1024.0 * 1024.0)))
    return results


def parse_amd_product_names(output: str) -> List[str]:
    names: List[str] = []
    for line in (output or "").splitlines():
        match = re.search(r"Card (?:series|model):\s*(.+)", line)
        if match:
            name = match.group(1).strip()
            if name and name not in names:
                names.append(name)
    return names


def query_amd_gpus(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    executable: str = "rocm-smi",
    timeout: float = 5.0,
) -> List[GpuInfo]:
    try:
        proc = runner(
            [executable, "--showmeminfo", "vram", "--csv"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []
    specs = parse_amd_rocm_csv(proc.stdout or "")
    if not specs:
        return []
    names: List[str] = []
    try:
        name_proc = runner(
            [executable, "--showproductname"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if name_proc.returncode == 0:
            names = parse_amd_product_names(name_proc.stdout or "")
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        names = []
    gpus: List[GpuInfo] = []
    for index, (device, total_mib, used_mib) in enumerate(specs):
        name = names[index] if index < len(names) else f"AMD GPU {device}"
        gpus.append(
            GpuInfo(
                name=name,
                memory_total_mib=total_mib,
                memory_used_mib=used_mib,
                memory_free_mib=max(0.0, total_mib - used_mib),
                driver_version=None,
                vendor="amd",
            )
        )
    return gpus


def query_apple_gpu(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    timeout: float = 5.0,
    platform: Optional[str] = None,
) -> List[GpuInfo]:
    plat = sys.platform if platform is None else platform
    if plat != "darwin":
        return []

    def read_sysctl(key: str) -> Optional[str]:
        try:
            proc = runner(
                ["sysctl", "-n", key],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return None
        if proc.returncode != 0:
            return None
        value = (proc.stdout or "").strip()
        return value if value else None

    total_raw = read_sysctl("hw.memsize")
    if not total_raw or not re.fullmatch(r"\d+", total_raw):
        return []
    total_bytes = float(total_raw)
    page_raw = read_sysctl("hw.pagesize") or "16384"
    free_raw = read_sysctl("vm.page_free_count")
    free_bytes = total_bytes * 0.5
    if free_raw and re.fullmatch(r"\d+", free_raw) and re.fullmatch(r"\d+", page_raw):
        free_bytes = min(total_bytes, max(0.0, float(free_raw) * float(page_raw)))
    mib = 1024.0 * 1024.0
    return [
        GpuInfo(
            name="Apple Silicon (unified memory)",
            memory_total_mib=total_bytes / mib,
            memory_used_mib=(total_bytes - free_bytes) / mib,
            memory_free_mib=free_bytes / mib,
            driver_version=None,
            vendor="apple",
        )
    ]


def parse_intel_xpu_discovery(output: str) -> List[Tuple[str, Optional[float]]]:
    try:
        payload = json.loads(output or "")
    except json.JSONDecodeError:
        return []
    if isinstance(payload, dict):
        for key in ("devices", "device_list", "data"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            payload = [payload]
    if not isinstance(payload, list):
        return []
    results: List[Tuple[str, Optional[float]]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        name = str(
            item.get("device_name")
            or item.get("name")
            or item.get("device_type")
            or "Intel GPU"
        )
        memory_raw = (
            item.get("memory_physical_size")
            or item.get("physical_memory_size")
            or item.get("total_memory")
        )
        memory_bytes: Optional[float] = None
        if memory_raw is not None:
            match = _NUMBER_RE.search(str(memory_raw))
            if match:
                memory_bytes = float(match.group(0))
        results.append((name, memory_bytes))
    return results


def query_intel_gpus(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    executable: str = "xpu-smi",
    timeout: float = 5.0,
) -> List[GpuInfo]:
    try:
        proc = runner(
            [executable, "discovery", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []
    mib = 1024.0 * 1024.0
    gpus: List[GpuInfo] = []
    for name, memory_bytes in parse_intel_xpu_discovery(proc.stdout or ""):
        total_mib = (memory_bytes / mib) if memory_bytes else 0.0
        gpus.append(
            GpuInfo(
                name=name,
                memory_total_mib=total_mib,
                memory_used_mib=0.0,
                memory_free_mib=total_mib,
                driver_version=None,
                vendor="intel",
            )
        )
    return gpus


def query_fallback_gpus(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    timeout: float = 5.0,
    platform: Optional[str] = None,
) -> List[GpuInfo]:
    """Best-effort detection for Apple Silicon, AMD ROCm and Intel XPU."""
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        apple = query_apple_gpu(runner=runner, timeout=timeout, platform=plat)
        if apple:
            return apple
    amd = query_amd_gpus(runner=runner, timeout=timeout)
    if amd:
        return amd
    return query_intel_gpus(runner=runner, timeout=timeout)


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
