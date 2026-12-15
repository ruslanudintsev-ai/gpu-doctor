"""Diagnostic rules for local LLM hardware and Ollama configuration."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .benchmark import BenchmarkResult, run_benchmark
from .env import inspect_environment
from .gpu import (
    GpuInfo,
    GpuProcess,
    NvidiaSmiError,
    query_cuda_version,
    query_fallback_gpus,
    query_gpus,
    query_processes,
)
from .kv import KvCacheEstimate, estimate_kv_cache
from .llama_cpp import LlamaCppInfo, probe_llama_cpp
from .logs import (
    default_ollama_log_paths,
    scan_ollama_logs,
)
from .ollama import OllamaClient, OllamaError, OllamaModel, RunningModel
from .openai_compat import (
    OpenAICompatInfo,
    probe_openai_compat,
)
from .redaction import redact_url, redact_urls
from .schema import SCHEMA_VERSION
from .windows import (
    GpuEventInfo,
    WddmMemoryInfo,
    available_for_model_bytes,
    effective_free_vram_bytes,
    is_ollama_related_process,
    query_gpu_reset_events,
    query_wddm_memory,
)

DEFAULT_CONTEXTS = (2048, 4096, 8192, 16384)
GIB = 1024.0 ** 3
AUTO_WDDM = object()
AUTO_LLAMA = object()
AUTO_LMSTUDIO = object()
AUTO_VLLM = object()


@dataclass
class Finding:
    severity: str  # ok | info | warn | error
    code: str
    message: str
    advice: List[str] = field(default_factory=list)

    def to_dict(self, redact: bool = False) -> Dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": redact_urls(self.message) if redact else self.message,
            "advice": (
                [redact_urls(item) for item in self.advice]
                if redact
                else list(self.advice)
            ),
        }


@dataclass
class ScanReport:
    gpus: List[GpuInfo]
    processes: List[GpuProcess]
    gpu_error: Optional[str]
    ollama_host: str
    ollama_version: Optional[str]
    ollama_error: Optional[str]
    running: List[RunningModel]
    installed: List[OllamaModel]
    selected_model: Optional[str]
    model_info: Optional[Dict[str, Any]]
    kv_estimates: Dict[int, Optional[KvCacheEstimate]]
    findings: List[Finding]
    cuda_version: Optional[str] = None
    environment: Dict[str, str] = field(default_factory=dict)
    benchmark: Optional[BenchmarkResult] = None
    wddm: Optional[WddmMemoryInfo] = None
    llama_cpp: Optional[LlamaCppInfo] = None
    gpu_events: Optional[GpuEventInfo] = None
    lmstudio: Optional[OpenAICompatInfo] = None
    vllm: Optional[OpenAICompatInfo] = None

    def to_dict(self, redact: bool = False) -> Dict[str, Any]:
        effective_bytes = effective_free_vram_bytes(self.gpus, self.wddm)
        effective_free_gib = (
            round(effective_bytes / (1024.0 ** 3), 2)
            if effective_bytes is not None
            else None
        )
        ollama_host = _redact_url(self.ollama_host) if redact else self.ollama_host
        ollama_error = (
            redact_urls(self.ollama_error)
            if redact and self.ollama_error
            else self.ollama_error
        )
        processes = [
            {
                "pid": proc.pid,
                "process_name": "<redacted>" if redact else proc.process_name,
                "used_memory_mib": proc.used_memory_mib,
            }
            for proc in self.processes
        ]
        environment = {
            key: ("<redacted>" if redact else value)
            for key, value in self.environment.items()
        }
        llama_cpp = self.llama_cpp.to_dict() if self.llama_cpp is not None else None
        if llama_cpp is not None and redact:
            llama_cpp["host"] = _redact_url(llama_cpp.get("host", ""))
            llama_cpp["model_path"] = "<redacted>"
            llama_cpp["model"] = self.llama_cpp.model_alias or "<redacted>" if self.llama_cpp else "<redacted>"
        lmstudio = self.lmstudio.to_dict() if self.lmstudio is not None else None
        if lmstudio is not None and redact:
            lmstudio["host"] = _redact_url(lmstudio.get("host", ""))
        vllm = self.vllm.to_dict() if self.vllm is not None else None
        if vllm is not None and redact:
            vllm["host"] = _redact_url(vllm.get("host", ""))
        return {
            "schema_version": SCHEMA_VERSION,
            "effective_free_vram_gib": effective_free_gib,
            "gpu": {
                "detected": bool(self.gpus),
                "error": self.gpu_error,
                "devices": [
                    {
                        "name": gpu.name,
                        "memory_total_mib": gpu.memory_total_mib,
                        "memory_used_mib": gpu.memory_used_mib,
                        "memory_free_mib": gpu.memory_free_mib,
                        "driver_version": gpu.driver_version,
                        "vendor": gpu.vendor,
                    }
                    for gpu in self.gpus
                ],
                "processes": processes,
            },
            "ollama": {
                "host": ollama_host,
                "version": self.ollama_version,
                "error": ollama_error,
            },
            "models": {
                "selected": self.selected_model,
                "running": [
                    {
                        "name": model.name,
                        "size_bytes": model.size_bytes,
                        "size_vram_bytes": model.size_vram_bytes,
                        "offload_ratio": model.offload_ratio,
                        "context_length": model.context_length,
                    }
                    for model in self.running
                ],
                "installed": [
                    {"name": model.name, "size_bytes": model.size_bytes} for model in self.installed
                ],
                "metadata_present": self.model_info is not None,
            },
            "kv_cache_gib_f16": {
                str(context): (round(estimate.gib, 3) if estimate else None)
                for context, estimate in sorted(self.kv_estimates.items())
            },
            "cuda_version": self.cuda_version,
            "environment": environment,
            "benchmark": self.benchmark.to_dict() if self.benchmark is not None else None,
            "wddm": _wddm_to_dict(self.wddm, redact=redact),
            "llama_cpp": llama_cpp,
            "lmstudio": lmstudio,
            "vllm": vllm,
            "gpu_events": self.gpu_events.to_dict() if self.gpu_events is not None else None,
            "findings": [
                finding.to_dict(redact=redact) for finding in self.findings
            ],
        }


def _redact_url(url: str) -> str:
    return redact_url(url)


def _normalise_model_name(name: str) -> str:
    return name[: -len(":latest")] if name.endswith(":latest") else name


def _wddm_to_dict(
    wddm: Optional[WddmMemoryInfo], redact: bool = False
) -> Optional[Dict[str, Any]]:
    if wddm is None or wddm.primary_adapter is None:
        return None
    adapter = wddm.primary_adapter
    return {
        "primary_adapter": {
            "name": adapter.name,
            "dedicated_usage_gib": round(adapter.dedicated_usage_gib, 3),
            "shared_usage_gib": round(adapter.shared_usage_gib, 3),
            "total_committed_gib": round(adapter.total_committed_gib, 3),
        },
        "processes": [
            {
                "pid": proc.pid,
                "process_name": "<redacted>" if redact else proc.process_name,
                "command_line": (
                    "<redacted>" if redact else (proc.command_line[:500] if proc.command_line else "")
                ),
                "dedicated_usage_gib": round(proc.dedicated_usage_gib, 3),
                "shared_usage_gib": round(proc.shared_usage_gib, 3),
            }
            for proc in wddm.primary_processes[:10]
        ],
    }


def models_match(left: str, right: str) -> bool:
    return _normalise_model_name(left) == _normalise_model_name(right)


def diagnose_speed(tokens_per_second: Optional[float], fully_on_gpu: bool = True) -> Finding:
    """Heuristic speed assessment; thresholds are intentionally conservative."""
    if tokens_per_second is None:
        return Finding("info", "speed_unknown", "Could not determine generation speed from the response.")
    speed = f"{tokens_per_second:.1f} tok/s"
    if not fully_on_gpu:
        return Finding(
            "warn",
            "speed_slow_offload",
            f"Generation speed is {speed} while part of the model runs on CPU.",
            ["Fix partial CPU offload first: lower context, quantize KV cache or use a smaller model."],
        )
    if tokens_per_second < 3.0:
        return Finding(
            "warn",
            "speed_very_slow",
            f"Generation speed is {speed}, which is very slow for a fully GPU-resident model.",
            ["Check nvidia-smi during generation and try a smaller context or model."],
        )
    if tokens_per_second < 8.0:
        return Finding(
            "info",
            "speed_low",
            f"Generation speed is {speed}; acceptable for large models, low for small ones.",
        )
    return Finding("ok", "speed_ok", f"Generation speed is {speed}.")


def _add_model_findings(
    client: OllamaClient,
    installed: List[OllamaModel],
    running: List[RunningModel],
    gpus: List[GpuInfo],
    requested_model: Optional[str],
    contexts: List[int],
    findings: List[Finding],
    free_bytes: Optional[int],
    environment: Dict[str, str],
) -> tuple:
    selected: Optional[str] = requested_model
    if not selected and running:
        selected = running[0].name
    if not selected and installed:
        selected = installed[0].name

    if not installed and not running:
        findings.append(
            Finding(
                "info",
                "no_models",
                "Ollama is running, but no local models were found.",
                ["Pull a model with `ollama pull <model>` and rerun the scan."],
            )
        )
    else:
        for model in running:
            ratio = model.offload_ratio
            if ratio is None:
                continue
            ctx_part = f" at context {model.context_length}" if model.context_length else ""
            if ratio < 0.95:
                offloaded_gib = max(0.0, model.size_bytes - model.size_vram_bytes) / GIB
                findings.append(
                    Finding(
                        "warn",
                        "partial_cpu_offload",
                        (
                            f"Partial CPU offload detected for {model.name}: "
                            f"{ratio * 100:.0f}% of {model.size_bytes / GIB:.2f} GiB is on the GPU "
                            f"({offloaded_gib:.2f} GiB in system RAM){ctx_part}."
                        ),
                        [
                            "Reduce context size: `OLLAMA_CONTEXT_LENGTH=4096` (or `options.num_ctx=4096`).",
                            "Enable KV-cache quantization: `OLLAMA_KV_CACHE_TYPE=q8_0` (about half the KV memory).",
                            "Keep one request at a time: `OLLAMA_NUM_PARALLEL=1`.",
                            "Use a smaller quantization/model or close other GPU applications.",
                        ],
                    )
                )
            else:
                findings.append(
                    Finding(
                        "ok",
                        "model_fully_on_gpu",
                        (
                            f"{model.name} is fully on the GPU "
                            f"({model.size_vram_bytes / GIB:.2f} GiB VRAM, "
                            f"context {model.context_length or 'unknown'})."
                        ),
                    )
                )

        if not running:
            findings.append(
                Finding(
                    "info",
                    "no_model_loaded",
                    "No model is currently loaded in Ollama.",
                    ["Run a prompt or `ollama run <model>` first to inspect live offload."],
                )
            )
        elif len(running) > 1:
            total_size_gib = sum(model.size_bytes for model in running) / GIB
            total_vram_gib = sum(model.size_vram_bytes for model in running) / GIB
            findings.append(
                Finding(
                    "warn",
                    "multiple_loaded_models",
                    (
                        f"{len(running)} models are loaded in Ollama simultaneously "
                        f"({total_size_gib:.2f} GiB total, {total_vram_gib:.2f} GiB VRAM)."
                    ),
                    [
                        "Set `OLLAMA_MAX_LOADED_MODELS=1` to keep only one model resident.",
                        "Unload models you are not using with `ollama stop <model>`.",
                    ],
                )
            )

    if not selected:
        return selected, None, {}

    model_info: Optional[Dict[str, Any]] = None
    try:
        show_response = client.show(selected)
        if isinstance(show_response, dict) and isinstance(show_response.get("model_info"), dict):
            model_info = show_response["model_info"]
        else:
            model_info = show_response
    except OllamaError as exc:
        findings.append(
            Finding(
                "warn",
                "model_inspection_failed",
                f"Could not read metadata for {selected}: {exc}",
                ["Check that the model exists with `ollama list`."],
            )
        )

    if model_info:
        arch = model_info.get("general.architecture")
        limit_raw = model_info.get(f"{arch}.context_length") if arch else None
        limit: Optional[int] = None
        if isinstance(limit_raw, (int, float)) and not isinstance(limit_raw, bool):
            limit = int(limit_raw)
        if limit and limit > 0:
            requested_contexts: List[tuple] = []
            env_ctx_raw = environment.get("OLLAMA_CONTEXT_LENGTH")
            if env_ctx_raw:
                try:
                    requested_contexts.append(("OLLAMA_CONTEXT_LENGTH", int(env_ctx_raw)))
                except ValueError:
                    pass
            for model in running:
                if model.context_length and models_match(model.name, selected):
                    requested_contexts.append((f"running model {model.name}", model.context_length))
            offenders = [
                (source, value) for source, value in requested_contexts if value > limit
            ]
            if offenders:
                detail = ", ".join(f"{source}={value}" for source, value in offenders)
                findings.append(
                    Finding(
                        "warn",
                        "context_exceeds_model",
                        (
                            f"Configured context exceeds the model's trained context length "
                            f"({limit}): {detail}. Prompts may be truncated or quality may degrade."
                        ),
                        [
                            f"Lower the context to {limit} (for example `OLLAMA_CONTEXT_LENGTH={limit}`).",
                            "Use `options.num_ctx` to request a smaller context per call.",
                        ],
                    )
                )

    kv_estimates: Dict[int, Optional[KvCacheEstimate]] = {}
    if model_info:
        for context in contexts:
            kv_estimates[int(context)] = estimate_kv_cache(model_info, int(context), "f16")

    weights_bytes = 0
    for model in installed:
        if models_match(model.name, selected):
            weights_bytes = model.size_bytes
            break
    if not weights_bytes:
        for model in running:
            if models_match(model.name, selected):
                weights_bytes = model.size_bytes
                break

    if free_bytes and weights_bytes and not running and weights_bytes > free_bytes * 0.95:
        findings.append(
            Finding(
                "warn",
                "model_larger_than_free_vram",
                (
                    f"{selected} weights ({weights_bytes / GIB:.2f} GiB) exceed free VRAM "
                    f"({free_bytes / GIB:.2f} GiB). The model will spill to system RAM."
                ),
                [
                    "Use a smaller quantization or model that fits in VRAM.",
                    "Close GPU applications that consume VRAM and rerun the scan.",
                ],
            )
        )

    running_selected = None
    if selected:
        for running_model in running:
            if models_match(running_model.name, selected):
                running_selected = running_model
                break
    available_bytes = available_for_model_bytes(
        gpus,
        free_bytes,
        running_selected.size_vram_bytes if running_selected is not None else 0,
    )
    if model_info and available_bytes and weights_bytes and contexts:
        reference = max(int(context) for context in contexts)
        reference_est = kv_estimates.get(reference)
        if reference_est is not None:
            budget = available_bytes * 0.90
            required = weights_bytes + reference_est.total_bytes
            if required > budget:
                fitting = [
                    ctx
                    for ctx in sorted(int(c) for c in contexts)
                    if kv_estimates.get(ctx) is not None
                    and weights_bytes + kv_estimates[ctx].total_bytes <= budget
                ]
                recommended = max(fitting) if fitting else min(int(c) for c in contexts)
                advice = [
                    f"Set context to {recommended}: `OLLAMA_CONTEXT_LENGTH={recommended}` "
                    f"(or `options.num_ctx={recommended}`)."
                ]
                q8_est = estimate_kv_cache(model_info, reference, "q8_0")
                if q8_est is not None:
                    advice.append(
                        f"Try `OLLAMA_KV_CACHE_TYPE=q8_0`: KV cache at {reference} drops from "
                        f"{reference_est.gib:.2f} GiB to {q8_est.gib:.2f} GiB."
                    )
                findings.append(
                    Finding(
                        "warn",
                        "context_pressure",
                        (
                            f"Context {reference} may exceed usable VRAM for {selected}: "
                            f"{reference_est.gib:.2f} GiB estimated KV cache + "
                            f"{weights_bytes / GIB:.2f} GiB weights vs "
                            f"{available_bytes / GIB:.2f} GiB usable."
                        ),
                        advice,
                    )
                )
            else:
                findings.append(
                    Finding(
                        "ok",
                        "context_fits",
                        (
                            f"Estimated memory at context {reference} fits usable VRAM "
                            f"({reference_est.gib:.2f} GiB KV cache + "
                            f"{weights_bytes / GIB:.2f} GiB weights vs "
                            f"{available_bytes / GIB:.2f} GiB usable)."
                        ),
                    )
                )

    return selected, model_info, kv_estimates


def _add_environment_findings(environment: Dict[str, str], findings: List[Finding]) -> None:
    raw_parallel = environment.get("OLLAMA_NUM_PARALLEL")
    if raw_parallel:
        try:
            parallel = int(raw_parallel)
        except ValueError:
            parallel = None
        if parallel is not None and parallel > 1:
            findings.append(
                Finding(
                    "info",
                    "parallel_slots",
                    (
                        f"OLLAMA_NUM_PARALLEL={parallel} reserves KV-cache slots "
                        f"for {parallel} parallel requests."
                    ),
                    [
                        "For single-user local inference set `OLLAMA_NUM_PARALLEL=1` "
                        "to reduce VRAM use."
                    ],
                )
            )
    raw_max_loaded = environment.get("OLLAMA_MAX_LOADED_MODELS")
    if raw_max_loaded:
        try:
            max_loaded = int(raw_max_loaded)
        except ValueError:
            max_loaded = None
        if max_loaded is not None and max_loaded > 1:
            findings.append(
                Finding(
                    "info",
                    "max_loaded_models",
                    (
                        f"OLLAMA_MAX_LOADED_MODELS={max_loaded} can keep up to "
                        f"{max_loaded} models loaded in memory, competing for VRAM."
                    ),
                    [
                        "Set `OLLAMA_MAX_LOADED_MODELS=1` for single-model local setups."
                    ],
                )
            )


def _add_log_findings(
    scan_logs_flag: bool,
    ollama_log_path: Optional[str],
    findings: List[Finding],
) -> None:
    if not scan_logs_flag and not ollama_log_path:
        return
    paths = [Path(ollama_log_path)] if ollama_log_path else default_ollama_log_paths()
    descriptions = {
        "ollama_log_cuda_fallback": (
            "CUDA/GPU initialization problems or CPU fallback",
            [
                "Update the NVIDIA driver and Ollama to the latest versions.",
                "Check that CUDA is available and inspect logs with `OLLAMA_DEBUG=1`.",
            ],
        ),
        "ollama_log_memory_error": (
            "GPU memory allocation errors",
            [
                "Reduce context size, quantization level or the number of loaded models.",
                "Close GPU-heavy applications and rerun `gpu-doctor scan`.",
            ],
        ),
    }
    for log_finding in scan_ollama_logs(paths):
        description, advice = descriptions.get(
            log_finding.code, ("warnings", [])
        )
        findings.append(
            Finding(
                "warn",
                log_finding.code,
                (
                    f"Ollama log {log_finding.log_name} contains {description} "
                    f"({log_finding.matches} matching lines)."
                ),
                advice,
            )
        )


def _add_wddm_findings(
    gpus: List[GpuInfo],
    wddm: Optional[WddmMemoryInfo],
    findings: List[Finding],
) -> None:
    if wddm is None:
        return
    adapter = wddm.primary_adapter
    if adapter is None:
        return
    nvidia_used_gib = gpus[0].memory_used_gib if gpus else 0.0
    if adapter.dedicated_usage_gib >= 0.25 and adapter.dedicated_usage_gib > nvidia_used_gib + 0.1:
        effective_bytes = effective_free_vram_bytes(gpus, wddm)
        effective_gib = effective_bytes / GIB if effective_bytes is not None else 0.0
        severity = "warn" if adapter.dedicated_usage_gib >= 0.75 else "info"
        findings.append(
            Finding(
                severity,
                "wddm_desktop_usage",
                (
                    f"Windows WDDM reports {adapter.dedicated_usage_gib:.2f} GiB dedicated GPU memory in use, "
                    f"while nvidia-smi reports {nvidia_used_gib:.2f} GiB used. "
                    f"Effective free VRAM is closer to {effective_gib:.2f} GiB."
                ),
                [
                    "Close GPU-heavy apps or browser tabs before loading a large model.",
                    "Choose context sizes and quantization that fit the effective VRAM estimate.",
                ],
            )
        )
    if adapter.shared_usage_gib >= 0.5:
        severity = "warn" if adapter.shared_usage_gib >= 1.0 else "info"
        findings.append(
            Finding(
                severity,
                "wddm_shared_memory",
                (
                    f"Windows reports {adapter.shared_usage_gib:.2f} GiB of shared GPU memory "
                    "on the primary adapter (system RAM used by GPU workloads)."
                ),
                [
                    "Shared GPU memory is often used by browsers and desktop apps; "
                    "close unused apps for more VRAM headroom."
                ],
            )
        )


def _add_llama_cpp_findings(
    llama_info: Optional[LlamaCppInfo],
    findings: List[Finding],
    free_bytes: Optional[int] = None,
) -> None:
    if llama_info is None:
        return
    context_part = f"n_ctx={llama_info.n_ctx}" if llama_info.n_ctx is not None else "n_ctx=unknown"
    slots_part = (
        f", slots={llama_info.total_slots}" if llama_info.total_slots is not None else ""
    )
    build_part = f", build {llama_info.build_info}" if llama_info.build_info else ""
    findings.append(
        Finding(
            "ok",
            "llama_cpp_ready",
            (
                f"llama.cpp server at {llama_info.host} is serving {llama_info.display_name} "
                f"({context_part}{slots_part}{build_part})."
            ),
        )
    )
    if llama_info.total_slots is not None and llama_info.total_slots > 1:
        detail = ""
        if llama_info.n_ctx is not None:
            total_ctx = llama_info.n_ctx * llama_info.total_slots
            detail = (
                f"; each slot has n_ctx={llama_info.n_ctx} "
                f"(total KV capacity about {total_ctx} tokens)"
            )
        findings.append(
            Finding(
                "info",
                "llama_cpp_slots",
                f"llama.cpp server runs {llama_info.total_slots} parallel slots{detail}.",
                [
                    "For single-user local inference start llama-server with `--parallel 1` "
                    "to avoid multiplying KV-cache memory."
                ],
            )
        )
    if (
        llama_info.model_size_bytes is not None
        and free_bytes is not None
        and llama_info.model_size_bytes > free_bytes
    ):
        findings.append(
            Finding(
                "warn",
                "llama_cpp_model_larger_than_vram",
                (
                    f"llama.cpp model {llama_info.display_name} "
                    f"({llama_info.model_size_bytes / GIB:.2f} GiB) is larger than estimated free VRAM "
                    f"({free_bytes / GIB:.2f} GiB). It may spill layers to CPU."
                ),
                [
                    "Use a smaller quantization/model or free GPU memory.",
                    "Review `--n-gpu-layers` and `--ctx-size` when starting llama-server.",
                ],
            )
        )


def _add_openai_runtime_findings(
    kind: str,
    runtime_info: Optional[OpenAICompatInfo],
    findings: List[Finding],
) -> None:
    if runtime_info is None:
        return
    label = "LM Studio" if kind == "lmstudio" else "vLLM"
    model_name = runtime_info.display_model()
    details: List[str] = []
    selected = runtime_info.selected_model_details()
    if selected is not None:
        if selected.loaded_context_length is not None:
            details.append(f"loaded_ctx={selected.loaded_context_length}")
        if selected.max_context_length is not None:
            details.append(f"max_ctx={selected.max_context_length}")
        if selected.state:
            details.append(f"state={selected.state}")
    suffix = f" ({', '.join(details)})" if details else ""
    if model_name:
        message = f"{label} server at {runtime_info.host} is serving {model_name}{suffix}."
        severity = "ok"
    else:
        message = f"{label} server at {runtime_info.host} is reachable but has no models loaded."
        severity = "info"
    findings.append(Finding(severity, f"{kind}_ready", message))


def _add_process_attribution_findings(
    wddm: Optional[WddmMemoryInfo],
    findings: List[Finding],
    runtime_detected: bool = True,
) -> None:
    if wddm is None:
        return
    primary_processes = wddm.primary_processes
    if not primary_processes:
        return
    ollama_processes = [proc for proc in primary_processes if is_ollama_related_process(proc)]
    if ollama_processes:
        dedicated = sum(proc.dedicated_usage_gib for proc in ollama_processes)
        shared = sum(proc.shared_usage_gib for proc in ollama_processes)
        labels = sorted({proc.process_name or f"pid {proc.pid}" for proc in ollama_processes})
        findings.append(
            Finding(
                "info",
                "ollama_vram_process",
                (
                    f"Ollama/llama.cpp processes use {dedicated:.2f} GiB dedicated and "
                    f"{shared:.2f} GiB shared GPU memory ({', '.join(labels)})."
                ),
            )
        )
    competitors = [
        proc
        for proc in primary_processes
        if not is_ollama_related_process(proc) and proc.dedicated_usage_gib >= 0.5
    ]
    if competitors:
        top = max(competitors, key=lambda proc: proc.dedicated_usage_bytes)
        label = top.process_name or "unknown"
        findings.append(
            Finding(
                "warn",
                "gpu_process_competition",
                (
                    f"{label} (pid {top.pid}) is using {top.dedicated_usage_gib:.2f} GiB "
                    "dedicated GPU memory, competing with local models for VRAM."
                ),
                [
                    "Close or limit GPU-heavy applications before loading a larger model.",
                    "Rerun `gpu-doctor scan` afterwards to verify the recovered VRAM headroom.",
                ],
            )
        )
    if not runtime_detected:
        generic = [
            proc
            for proc in primary_processes
            if not is_ollama_related_process(proc) and proc.dedicated_usage_gib >= 0.25
        ]
        if generic:
            top = max(generic, key=lambda proc: proc.dedicated_usage_bytes)
            label = top.process_name or "unknown"
            findings.append(
                Finding(
                    "info",
                    "generic_process_vram",
                    (
                        f"{label} (pid {top.pid}) uses {top.dedicated_usage_gib:.2f} GiB "
                        "dedicated VRAM, but no supported runtime API was detected; "
                        "WDDM reports process usage only."
                    ),
                    [
                        "If this is an LLM runtime, start its API server so GPU Doctor can inspect models and context.",
                        "Use the process list above and rerun scan after freeing GPU memory.",
                    ],
                )
            )


def _add_gpu_events_findings(
    gpu_events: Optional[GpuEventInfo], findings: List[Finding]
) -> None:
    if gpu_events is None or not gpu_events.events:
        return
    latest = gpu_events.events[0]
    findings.append(
        Finding(
            "warn",
            "gpu_driver_reset_events",
            (
                f"Windows recorded {len(gpu_events.events)} GPU driver timeout/reset event(s) "
                f"in the last {gpu_events.days} days (latest: {latest.timestamp}, "
                f"event {latest.event_id}, {latest.provider})."
            ),
            [
                "Update or clean-install the NVIDIA driver.",
                "Check GPU temperatures, power supply and remove unstable overclock/undervolt settings.",
            ],
        )
    )


def scan(
    client: OllamaClient,
    nvidia_smi_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    nvidia_smi_executable: str = "nvidia-smi",
    model: Optional[str] = None,
    contexts: Sequence[int] = DEFAULT_CONTEXTS,
    benchmark: bool = False,
    benchmark_tokens: int = 32,
    environment: Optional[Dict[str, str]] = None,
    wddm_memory: Any = AUTO_WDDM,
    llama_host: Optional[str] = None,
    llama_cpp: Any = AUTO_LLAMA,
    scan_logs: bool = False,
    ollama_log_path: Optional[str] = None,
    check_gpu_events: bool = False,
    lmstudio_host: Optional[str] = None,
    lmstudio: Any = AUTO_LMSTUDIO,
    vllm_host: Optional[str] = None,
    vllm: Any = AUTO_VLLM,
) -> ScanReport:
    """Collect GPU and Ollama state and build a diagnostic report."""
    context_list = sorted({int(ctx) for ctx in contexts if int(ctx) > 0})
    env_overrides = inspect_environment() if environment is None else dict(environment)

    def _fetch_gpu() -> tuple:
        gpus_local: List[GpuInfo] = []
        gpu_error_local: Optional[str] = None
        try:
            gpus_local = query_gpus(runner=nvidia_smi_runner, executable=nvidia_smi_executable)
        except NvidiaSmiError as exc:
            gpu_error_local = str(exc)
            fallback = query_fallback_gpus(runner=nvidia_smi_runner)
            if fallback:
                gpus_local = fallback
                gpu_error_local = None
        processes_local = (
            query_processes(runner=nvidia_smi_runner, executable=nvidia_smi_executable)
            if gpus_local
            else []
        )
        cuda_local = (
            query_cuda_version(runner=nvidia_smi_runner, executable=nvidia_smi_executable)
            if gpus_local and any(gpu.vendor == "nvidia" for gpu in gpus_local)
            else None
        )
        return gpus_local, gpu_error_local, processes_local, cuda_local

    def _fetch_wddm() -> Optional[WddmMemoryInfo]:
        return query_wddm_memory() if wddm_memory is AUTO_WDDM else wddm_memory

    def _fetch_llama() -> Optional[LlamaCppInfo]:
        return llama_cpp if llama_cpp is not AUTO_LLAMA else probe_llama_cpp(llama_host)

    def _fetch_lmstudio() -> Optional[OpenAICompatInfo]:
        return (
            lmstudio
            if lmstudio is not AUTO_LMSTUDIO
            else probe_openai_compat("lmstudio", lmstudio_host)
        )

    def _fetch_vllm() -> Optional[OpenAICompatInfo]:
        return (
            vllm
            if vllm is not AUTO_VLLM
            else probe_openai_compat("vllm", vllm_host)
        )

    def _fetch_ollama() -> tuple:
        try:
            return client.version(), client.list_models(), client.running_models(), None
        except OllamaError as exc:
            return None, [], [], str(exc)

    with ThreadPoolExecutor(max_workers=6) as executor:
        gpu_future = executor.submit(_fetch_gpu)
        wddm_future = executor.submit(_fetch_wddm)
        llama_future = executor.submit(_fetch_llama)
        lmstudio_future = executor.submit(_fetch_lmstudio)
        vllm_future = executor.submit(_fetch_vllm)
        ollama_future = executor.submit(_fetch_ollama)
        gpus, gpu_error, processes, cuda_version = gpu_future.result()
        wddm = wddm_future.result()
        llama_info = llama_future.result()
        lmstudio_info = lmstudio_future.result()
        vllm_info = vllm_future.result()
        ollama_version, installed, running, ollama_error = ollama_future.result()

    findings: List[Finding] = []
    if not gpus:
        advice = ["Install or update the NVIDIA driver so that `nvidia-smi` works."]
        if gpu_error:
            advice.append(f"nvidia-smi error: {gpu_error}")
        findings.append(
            Finding(
                "warn",
                "gpu_not_found",
                "No NVIDIA GPU was detected through nvidia-smi.",
                advice,
            )
        )
    else:
        non_nvidia = sorted({gpu.vendor for gpu in gpus if gpu.vendor != "nvidia"})
        if non_nvidia:
            findings.append(
                Finding(
                    "info",
                    "gpu_vendor_fallback",
                    (
                        f"Using non-NVIDIA GPU detection for: {', '.join(non_nvidia)}; "
                        "CUDA/nvidia-smi telemetry is unavailable."
                    ),
                    [
                        "GPU memory estimates come from vendor telemetry (ROCm, macOS sysctl or Intel xpu-smi).",
                        "Verify numbers with vendor tools if results look unexpected.",
                    ],
                )
            )

    if llama_host is not None and llama_info is None:
        findings.append(
            Finding(
                "warn",
                "llama_cpp_unreachable",
                f"llama.cpp server is not reachable at {llama_host}.",
                ["Start llama-server or pass the correct `--llama-host` URL."],
            )
        )

    if lmstudio_host is not None and lmstudio_info is None:
        findings.append(
            Finding(
                "warn",
                "lmstudio_unreachable",
                f"LM Studio server is not reachable at {lmstudio_host}.",
                ["Start the LM Studio local server or pass the correct `--lmstudio-host` URL."],
            )
        )
    if vllm_host is not None and vllm_info is None:
        findings.append(
            Finding(
                "warn",
                "vllm_unreachable",
                f"vLLM server is not reachable at {vllm_host}.",
                ["Start vLLM or pass the correct `--vllm-host` URL."],
            )
        )

    if ollama_error is not None:
        findings.append(
            Finding(
                "warn",
                "ollama_unreachable",
                f"Ollama API is not reachable: {ollama_error}",
                [
                    "Start Ollama (`ollama serve` or the desktop app) and rerun the scan.",
                    "Use `--host` if Ollama listens on a different address.",
                ],
            )
        )

    selected_model: Optional[str] = None
    model_info: Optional[Dict[str, Any]] = None
    kv_estimates: Dict[int, Optional[KvCacheEstimate]] = {}
    free_bytes = effective_free_vram_bytes(gpus, wddm)
    if not ollama_error:
        selected_model, model_info, kv_estimates = _add_model_findings(
            client=client,
            installed=installed,
            running=running,
            gpus=gpus,
            requested_model=model,
            contexts=context_list,
            findings=findings,
            free_bytes=free_bytes,
            environment=env_overrides,
        )

    benchmark_result: Optional[BenchmarkResult] = None
    if benchmark and selected_model and not ollama_error:
        try:
            benchmark_result = run_benchmark(client, selected_model, tokens=benchmark_tokens)
        except OllamaError as exc:
            findings.append(
                Finding(
                    "warn",
                    "benchmark_failed",
                    f"Benchmark failed for {selected_model}: {exc}",
                    ["Verify the model works with `ollama run <model>` and check the Ollama log."],
                )
            )
        if benchmark_result is not None:
            loaded_fully = True
            try:
                refreshed = client.running_models()
            except OllamaError:
                refreshed = running
            for loaded in refreshed:
                if models_match(loaded.name, selected_model) and loaded.offload_ratio is not None:
                    loaded_fully = loaded.fully_on_gpu
                    break
            running = refreshed
            findings.append(
                diagnose_speed(benchmark_result.tokens_per_second, fully_on_gpu=loaded_fully)
            )

    gpu_events: Optional[GpuEventInfo] = None
    if check_gpu_events:
        gpu_events = query_gpu_reset_events()

    runtime_detected = (
        ollama_error is None
        or llama_info is not None
        or lmstudio_info is not None
        or vllm_info is not None
    )
    _add_environment_findings(env_overrides, findings)
    _add_log_findings(scan_logs or bool(ollama_log_path), ollama_log_path, findings)
    _add_wddm_findings(gpus, wddm, findings)
    _add_process_attribution_findings(wddm, findings, runtime_detected)
    _add_llama_cpp_findings(llama_info, findings, free_bytes)
    _add_openai_runtime_findings("lmstudio", lmstudio_info, findings)
    _add_openai_runtime_findings("vllm", vllm_info, findings)
    _add_gpu_events_findings(gpu_events, findings)

    return ScanReport(
        gpus=gpus,
        processes=processes,
        gpu_error=gpu_error,
        ollama_host=client.host,
        ollama_version=ollama_version,
        ollama_error=ollama_error,
        running=running,
        installed=installed,
        selected_model=selected_model,
        model_info=model_info,
        kv_estimates=kv_estimates,
        findings=findings,
        cuda_version=cuda_version,
        environment=env_overrides,
        benchmark=benchmark_result,
        wddm=wddm,
        llama_cpp=llama_info,
        gpu_events=gpu_events,
        lmstudio=lmstudio_info,
        vllm=vllm_info,
    )
