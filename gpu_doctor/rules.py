"""Catalog of diagnostic finding rules emitted by GPU Doctor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Rule:
    code: str
    severity: str
    category: str
    summary: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "category": self.category,
            "summary": self.summary,
        }


RULES: Tuple[Rule, ...] = (
    Rule(
        "gpu_not_found",
        "warn",
        "gpu",
        "nvidia-smi is missing, failed, or returned no GPU information.",
    ),
    Rule(
        "gpu_vendor_fallback",
        "info",
        "gpu",
        "A non-NVIDIA GPU was detected through ROCm, macOS sysctl or Intel xpu-smi telemetry.",
    ),
    Rule(
        "ollama_unreachable",
        "warn",
        "ollama",
        "The Ollama API is not reachable at the configured host.",
    ),
    Rule(
        "no_models",
        "info",
        "ollama",
        "Ollama is running but no local models are installed.",
    ),
    Rule(
        "no_model_loaded",
        "info",
        "ollama",
        "No model is currently loaded in Ollama.",
    ),
    Rule(
        "model_inspection_failed",
        "warn",
        "ollama",
        "Could not read /api/show metadata for the selected model.",
    ),
    Rule(
        "partial_cpu_offload",
        "warn",
        "ollama",
        "A running model is partially offloaded from VRAM to system RAM.",
    ),
    Rule(
        "model_fully_on_gpu",
        "ok",
        "ollama",
        "The running model is fully resident on the GPU.",
    ),
    Rule(
        "context_pressure",
        "warn",
        "ollama",
        "Estimated KV cache plus model weights exceed effective free VRAM at the tested context.",
    ),
    Rule(
        "context_fits",
        "ok",
        "ollama",
        "Estimated KV cache plus model weights fit effective free VRAM at the tested context.",
    ),
    Rule(
        "model_larger_than_free_vram",
        "warn",
        "ollama",
        "Model weights alone exceed effective free VRAM, so the model will spill to RAM.",
    ),
    Rule(
        "benchmark_failed",
        "warn",
        "benchmark",
        "Generation benchmark failed for the selected model.",
    ),
    Rule(
        "speed_unknown",
        "info",
        "speed",
        "Generation speed could not be determined from the benchmark response.",
    ),
    Rule(
        "speed_slow_offload",
        "warn",
        "speed",
        "Generation is slow while part of the model is running on CPU.",
    ),
    Rule(
        "speed_very_slow",
        "warn",
        "speed",
        "A fully GPU-resident model generates below 3 tokens per second.",
    ),
    Rule(
        "speed_low",
        "info",
        "speed",
        "Generation speed is between 3 and 8 tokens per second.",
    ),
    Rule(
        "speed_ok",
        "ok",
        "speed",
        "Generation speed is at least 8 tokens per second.",
    ),
    Rule(
        "parallel_slots",
        "info",
        "ollama",
        "OLLAMA_NUM_PARALLEL is greater than 1 and reserves KV-cache slots for multiple requests.",
    ),
    Rule(
        "max_loaded_models",
        "info",
        "ollama",
        "OLLAMA_MAX_LOADED_MODELS is greater than 1 and allows multiple models to stay loaded.",
    ),
    Rule(
        "multiple_loaded_models",
        "warn",
        "ollama",
        "More than one model is loaded in Ollama at the same time, competing for VRAM.",
    ),
    Rule(
        "context_exceeds_model",
        "warn",
        "ollama",
        "Configured context length exceeds the model's trained context length.",
    ),
    Rule(
        "ollama_log_cuda_fallback",
        "warn",
        "logs",
        "Ollama server log contains CUDA/GPU initialization problems or CPU fallback messages.",
    ),
    Rule(
        "ollama_log_memory_error",
        "warn",
        "logs",
        "Ollama server log contains GPU memory allocation errors.",
    ),
    Rule(
        "wddm_desktop_usage",
        "info|warn",
        "windows",
        "Windows WDDM reports dedicated GPU memory in use while nvidia-smi reports less; effective free VRAM is reduced.",
    ),
    Rule(
        "wddm_shared_memory",
        "info|warn",
        "windows",
        "Windows reports significant shared GPU memory usage on the primary adapter.",
    ),
    Rule(
        "ollama_vram_process",
        "info",
        "windows",
        "Ollama/llama.cpp GPU process memory attribution from WDDM counters.",
    ),
    Rule(
        "gpu_process_competition",
        "warn",
        "windows",
        "Another process holds at least 0.5 GiB of dedicated VRAM, competing with models.",
    ),
    Rule(
        "gpu_driver_reset_events",
        "warn",
        "windows",
        "Windows recorded GPU driver timeout or reset events in the System event log.",
    ),
    Rule(
        "llama_cpp_unreachable",
        "warn",
        "llama-cpp",
        "An explicitly configured llama.cpp server URL could not be reached.",
    ),
    Rule(
        "llama_cpp_ready",
        "ok",
        "llama-cpp",
        "llama.cpp server metadata was collected successfully.",
    ),
    Rule(
        "llama_cpp_slots",
        "info",
        "llama-cpp",
        "llama.cpp server runs multiple parallel slots, multiplying KV-cache memory.",
    ),
    Rule(
        "llama_cpp_model_larger_than_vram",
        "warn",
        "llama-cpp",
        "The llama.cpp model size exceeds estimated free VRAM and may spill layers to CPU.",
    ),
    Rule(
        "lmstudio_ready",
        "ok",
        "runtime",
        "LM Studio local server was reached and its model metadata collected.",
    ),
    Rule(
        "lmstudio_unreachable",
        "warn",
        "runtime",
        "An explicitly configured LM Studio server URL could not be reached.",
    ),
    Rule(
        "vllm_ready",
        "ok",
        "runtime",
        "vLLM server was reached and its model metadata collected.",
    ),
    Rule(
        "vllm_unreachable",
        "warn",
        "runtime",
        "An explicitly configured vLLM server URL could not be reached.",
    ),
    Rule(
        "generic_process_vram",
        "info",
        "runtime",
        "A GPU process uses significant VRAM while no supported runtime API was detected.",
    ),
)

RULES_BY_CODE: Dict[str, Rule] = {rule.code: rule for rule in RULES}


def all_rules() -> List[Rule]:
    return list(RULES)


def rule_codes() -> List[str]:
    return [rule.code for rule in RULES]
