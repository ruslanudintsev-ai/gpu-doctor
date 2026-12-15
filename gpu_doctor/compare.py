"""Comparison helpers for saved scan reports."""

from __future__ import annotations

from typing import Any, Dict, Optional

from .schema import SCHEMA_VERSION


def _finding_codes(report: Dict[str, Any]) -> set:
    findings = report.get("findings")
    if not isinstance(findings, list):
        raise ValueError("Report has no findings list.")
    codes = set()
    for finding in findings:
        if isinstance(finding, dict) and finding.get("code"):
            codes.add(str(finding["code"]))
    return codes


def _first_device(report: Dict[str, Any]) -> Dict[str, Any]:
    gpu = report.get("gpu")
    if not isinstance(gpu, dict):
        return {}
    devices = gpu.get("devices")
    if isinstance(devices, list) and devices and isinstance(devices[0], dict):
        return devices[0]
    return {}


def _delta(current: Any, baseline: Any) -> Optional[float]:
    if current is None or baseline is None:
        return None
    try:
        return round(float(current) - float(baseline), 1)
    except (TypeError, ValueError):
        return None


def _benchmark_tps(report: Dict[str, Any]) -> Optional[float]:
    benchmark = report.get("benchmark")
    if isinstance(benchmark, dict):
        value = benchmark.get("tokens_per_second")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def compare_reports(current: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    """Compare a current scan report dict with a saved baseline."""
    if not isinstance(current, dict) or not isinstance(baseline, dict):
        raise ValueError("Reports must be JSON objects.")
    current_codes = _finding_codes(current)
    baseline_codes = _finding_codes(baseline)

    current_device = _first_device(current)
    baseline_device = _first_device(baseline)
    free_delta = _delta(
        current_device.get("memory_free_mib"), baseline_device.get("memory_free_mib")
    )
    used_delta = _delta(
        current_device.get("memory_used_mib"), baseline_device.get("memory_used_mib")
    )

    current_tps = _benchmark_tps(current)
    baseline_tps = _benchmark_tps(baseline)
    delta_tps: Optional[float] = None
    if current_tps is not None and baseline_tps is not None:
        delta_tps = round(current_tps - baseline_tps, 2)

    current_model = None
    baseline_model = None
    if isinstance(current.get("models"), dict):
        current_model = current["models"].get("selected")
    if isinstance(baseline.get("models"), dict):
        baseline_model = baseline["models"].get("selected")

    return {
        "schema_version": SCHEMA_VERSION,
        "findings": {
            "added": sorted(current_codes - baseline_codes),
            "resolved": sorted(baseline_codes - current_codes),
            "persisted": sorted(current_codes & baseline_codes),
        },
        "gpu": {
            "memory_free_mib_delta": free_delta,
            "memory_used_mib_delta": used_delta,
        },
        "benchmark": {
            "current_tokens_per_second": current_tps,
            "baseline_tokens_per_second": baseline_tps,
            "delta_tokens_per_second": delta_tps,
        },
        "models": {"current": current_model, "baseline": baseline_model},
    }
