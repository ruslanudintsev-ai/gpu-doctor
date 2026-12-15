# Diagnostic rules

Every finding emitted by `gpu-doctor scan` has a stable machine-readable code.
The same catalog is available from the CLI:

```bash
gpu-doctor rules
gpu-doctor rules --json
```

JSON shape:

```json
{
  "rules": [
    {
      "code": "partial_cpu_offload",
      "severity": "warn",
      "category": "ollama",
      "summary": "A running model is partially offloaded from VRAM to system RAM."
    }
  ]
}
```

Severities are `ok`, `info`, `warn` and (reserved) `error`. Some rules report
`info` or `warn` depending on magnitude; those are marked `info|warn`.

| Code | Severity | Category | Meaning |
|---|---|---|---|
| `gpu_not_found` | warn | gpu | `nvidia-smi` is missing, failed, or returned no GPU information. |
| `gpu_vendor_fallback` | info | gpu | A non-NVIDIA GPU was detected through ROCm, macOS `sysctl` or Intel `xpu-smi` telemetry. |
| `ollama_unreachable` | warn | ollama | The Ollama API is not reachable at the configured host. |
| `no_models` | info | ollama | Ollama is running but no local models are installed. |
| `no_model_loaded` | info | ollama | No model is currently loaded in Ollama. |
| `model_inspection_failed` | warn | ollama | Could not read `/api/show` metadata for the selected model. |
| `partial_cpu_offload` | warn | ollama | A running model is partially offloaded from VRAM to system RAM. |
| `model_fully_on_gpu` | ok | ollama | The running model is fully resident on the GPU. |
| `context_pressure` | warn | ollama | Estimated KV cache plus model weights exceed effective free VRAM at the tested context. |
| `context_fits` | ok | ollama | Estimated KV cache plus model weights fit effective free VRAM at the tested context. |
| `model_larger_than_free_vram` | warn | ollama | Model weights alone exceed effective free VRAM, so the model will spill to RAM. |
| `benchmark_failed` | warn | benchmark | Generation benchmark failed for the selected model. |
| `speed_unknown` | info | speed | Generation speed could not be determined from the benchmark response. |
| `speed_slow_offload` | warn | speed | Generation is slow while part of the model is running on CPU. |
| `speed_very_slow` | warn | speed | A fully GPU-resident model generates below 3 tokens per second. |
| `speed_low` | info | speed | Generation speed is between 3 and 8 tokens per second. |
| `speed_ok` | ok | speed | Generation speed is at least 8 tokens per second. |
| `parallel_slots` | info | ollama | `OLLAMA_NUM_PARALLEL` is greater than 1 and reserves KV-cache slots for multiple requests. |
| `max_loaded_models` | info | ollama | `OLLAMA_MAX_LOADED_MODELS` is greater than 1 and allows multiple models to stay loaded. |
| `multiple_loaded_models` | warn | ollama | More than one model is loaded in Ollama at the same time, competing for VRAM. |
| `context_exceeds_model` | warn | ollama | Configured context length exceeds the model's trained context length. |
| `ollama_log_cuda_fallback` | warn | logs | Ollama server log contains CUDA/GPU initialization problems or CPU fallback messages. |
| `ollama_log_memory_error` | warn | logs | Ollama server log contains GPU memory allocation errors. |
| `wddm_desktop_usage` | info\|warn | windows | Windows WDDM reports dedicated GPU memory in use while `nvidia-smi` reports less; effective free VRAM is reduced. |
| `wddm_shared_memory` | info\|warn | windows | Windows reports significant shared GPU memory usage on the primary adapter. |
| `ollama_vram_process` | info | windows | Ollama/llama.cpp GPU process memory attribution from WDDM counters. |
| `gpu_process_competition` | warn | windows | Another process holds at least 0.5 GiB of dedicated VRAM, competing with models. |
| `gpu_driver_reset_events` | warn | windows | Windows recorded GPU driver timeout or reset events in the System event log. |
| `llama_cpp_unreachable` | warn | llama-cpp | An explicitly configured llama.cpp server URL could not be reached. |
| `llama_cpp_ready` | ok | llama-cpp | llama.cpp server metadata was collected successfully. |
| `llama_cpp_slots` | info | llama-cpp | llama.cpp server runs multiple parallel slots, multiplying KV-cache memory. |
| `llama_cpp_model_larger_than_vram` | warn | llama-cpp | The llama.cpp model size exceeds estimated free VRAM and may spill layers to CPU. |
| `lmstudio_ready` | ok | runtime | LM Studio local server was reached and its model metadata collected. |
| `lmstudio_unreachable` | warn | runtime | An explicitly configured LM Studio server URL could not be reached. |
| `vllm_ready` | ok | runtime | vLLM server was reached and its model metadata collected. |
| `vllm_unreachable` | warn | runtime | An explicitly configured vLLM server URL could not be reached. |
| `generic_process_vram` | info | runtime | A GPU process uses significant VRAM while no supported runtime API was detected. |

## Regression fixtures

`tests/fixtures/*.json` store representative scan scenarios (GPU CSV, Ollama
state, model metadata, optional WDDM and llama.cpp data) together with the
finding codes that must and must not be emitted. `tests/test_regressions.py`
replays every fixture through `scan()` to guard against rule regressions.
