# GPU Doctor

[![CI](https://github.com/ruslanudintsev-ai/gpu-doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/ruslanudintsev-ai/gpu-doctor/actions/workflows/ci.yml)

Diagnose slow local LLM inference and VRAM bottlenecks on Windows (and Linux).

GPU Doctor inspects the GPU through `nvidia-smi`, talks to the local Ollama API, detects partial CPU offload, estimates KV-cache memory from GGUF model metadata and recommends concrete settings such as context size and KV-cache quantization.

## Why

You install Ollama, pull a model, and it generates 2–3 tokens per second instead of the expected 30. It is rarely obvious whether the driver, CUDA, context size, quantization or VRAM shortage is to blame. GPU Doctor collects the facts and points at the most likely cause.

## Install

```bash
git clone https://github.com/ruslanudintsev-ai/gpu-doctor.git
cd gpu-doctor
python -m pip install -e .
```

No third-party Python dependencies; requires Python 3.9+. On tagged releases
`v*`, GitHub Actions builds sdist/wheel, a standalone Windows `gpu-doctor.exe`
and attaches them to the GitHub Release.

Docs: [diagnostic rules](docs/RULES.md) · [JSON schema](docs/JSON_SCHEMA.md) ·
[machine-readable schemas](schema/) · [roadmap](ROADMAP.md) · [contributing](CONTRIBUTING.md) ·
[docs site](https://ruslanudintsev-ai.github.io/gpu-doctor/)

## Usage

```bash
gpu-doctor scan
gpu-doctor scan --benchmark
gpu-doctor scan --html report.html
gpu-doctor scan --html report.html --redact
gpu-doctor scan --save baseline.json
gpu-doctor scan --compare baseline.json
gpu-doctor scan --compare baseline.json --fail-on-regression
gpu-doctor scan --fail-on warn
gpu-doctor scan --export-env powershell --export-path fix-env.ps1
gpu-doctor scan --export-env bash
gpu-doctor scan --json
gpu-doctor scan --csv > scan.csv
gpu-doctor scan --model llama3.2:3b --contexts 2048,4096,8192,16384
gpu-doctor benchmark --model llama3.2:3b --tokens 64
gpu-doctor benchmark --runs 3 --warmup --tokens 64
gpu-doctor benchmark --contexts 2048,4096,8192 --tokens 64
gpu-doctor tune --model llama3.2:3b --contexts 2048,4096,8192,16384
gpu-doctor tune --model llama3.2:3b --apply
gpu-doctor tune --backend llama-cpp --host http://127.0.0.1:8080
gpu-doctor fit path/to/model.gguf
gpu-doctor fit path/to/models-directory
gpu-doctor fit --size 4.5GiB
gpu-doctor scan --llama-host http://127.0.0.1:8080
gpu-doctor scan --lmstudio-host http://127.0.0.1:1234
gpu-doctor scan --vllm-host http://127.0.0.1:8000
gpu-doctor benchmark --backend lmstudio --host http://127.0.0.1:1234 --tokens 64
gpu-doctor benchmark --backend vllm --host http://127.0.0.1:8000 --tokens 64
gpu-doctor benchmark --backend llama-cpp --host http://127.0.0.1:8080 --tokens 64
gpu-doctor rules
gpu-doctor rules --json
gpu-doctor completion --shell bash
```

The [CSV export](schema/scan-report.csv.md) stores one field per row with a JSON-encoded value. Use `--redact` before sharing a report.

`scan` also reports the driver's CUDA version, GPU compute processes and any relevant Ollama environment overrides (`OLLAMA_NUM_PARALLEL`, `OLLAMA_KV_CACHE_TYPE`, `OLLAMA_CONTEXT_LENGTH`, `OLLAMA_FLASH_ATTENTION`, etc.). Add `--benchmark` to generate a few tokens inside the scan and correlate measured tokens/s with model placement. Use `--html report.html` for a self-contained shareable report (attach it to GitHub issues) and `--redact` to hide hosts, model paths, environment values and process names. `--save report.json` stores a JSON scan report; `--compare baseline.json` reports added/resolved finding codes, VRAM deltas and benchmark speed changes.

For automation: `--fail-on info|warn|error` exits with code 1 when findings at or above that severity are present, and `--fail-on-regression` returns 1 when `--compare` detects newly added finding codes. `--export-env powershell|bash` renders an Ollama environment fix script from the current findings; without `--export-path` it is printed as a dry-run preview, with `--export-path FILE` it is saved. Scripts are never executed automatically.

`benchmark` supports `--runs N` and `--warmup` to report median/min/max tokens/s across repeated runs instead of a single noisy sample. JSON output from all commands includes a `schema_version` field; benchmark JSON wraps results in `{"schema_version": 1, "results": [...]}`.

llama.cpp server support: `scan` auto-probes `http://127.0.0.1:8080` (or the URL passed via `--llama-host`) and shows the served model, `n_ctx`, slots and build information. `benchmark --backend llama-cpp` measures tokens/s from llama-server timings; context size is controlled by llama-server `--ctx-size`, so `--contexts`/`--num-ctx` are rejected for this backend. `tune --backend llama-cpp` reads the local GGUF header reported in `model_path`, estimates KV-cache memory per candidate context, checks it against effective free VRAM and recommends `--ctx-size`/`--parallel` for the next llama-server start; it also benchmarks the running server, adds benchmark-driven guidance (healthy current flags vs slow despite fitting) and prints a suggested `llama-server` restart command.

Runtime and log diagnostics: `scan --scan-logs` checks default Ollama log locations (or `--ollama-log PATH`) for CUDA/GPU initialization failures, CPU fallback messages and GPU memory allocation errors. On Windows, `scan --gpu-events` checks the System event log for GPU driver timeout/reset events, and WDDM process attribution includes command lines (redacted by `--redact`). `scan` also warns when multiple models are loaded at once (`multiple_loaded_models`), when `OLLAMA_MAX_LOADED_MODELS > 1`, and when configured/running context exceeds the model's trained context length (`context_exceeds_model`). Windows user registry environment values are merged with the process environment when reading `OLLAMA_*` overrides.

Additional runtimes: `scan` auto-probes LM Studio (`http://127.0.0.1:1234`) and vLLM (`http://127.0.0.1:8000`), or uses `--lmstudio-host`/`--vllm-host`, reporting loaded model, state and context metadata (`lmstudio_ready`, `vllm_ready`). `benchmark --backend lmstudio|vllm` measures tokens/s through the OpenAI-compatible chat API. When no supported runtime API is reachable, WDDM process attribution still reports large GPU consumers (`generic_process_vram`). Context size is controlled by the LM Studio/vLLM server, so `--contexts`/`--num-ctx` are rejected for those backends.

Diagnostic finding codes are documented in [docs/RULES.md](docs/RULES.md) and exported machine-readably via `gpu-doctor rules --json`. Regression fixtures in `tests/fixtures/` replay representative reported-issue scenarios.

`fit` estimates VRAM requirements offline: pass a local `.gguf` file (or a directory of `.gguf` files) to get KV-cache estimates per candidate context and the largest context that fits effective free VRAM; pass `--size 4.5GiB` when only the model size is known. It uses the same GGUF metadata reader as `tune --backend llama-cpp`.

`tune` estimates KV-cache memory for each candidate context, skips candidates that do not fit free VRAM, benchmarks the rest with `/api/generate` and recommends the largest context whose speed stays within 10% of the fastest measured one.

Add `--apply` to create a derived Ollama model with the recommended `num_ctx` via `/api/create` (named `<model>-ctx<N>` by default, override with `--name`). The base model is left untouched; remove the derived model with `ollama rm <applied-model>`.

Example `tune` output:

```text
GPU Doctor Tune
================
Model: llama3.2:3b
Free VRAM: 5.90 GiB
Model weights: 2.00 GiB

 num_ctx      KV f16   est total   fits         speed
    2048    0.25 GiB    2.25 GiB    yes     30.0 tok/s
    4096    0.50 GiB    2.50 GiB    yes     29.4 tok/s
    8192    1.00 GiB    3.00 GiB    yes     24.1 tok/s
   16384    2.00 GiB    4.00 GiB    yes     18.7 tok/s
Recommended: num_ctx=16384
Notes:
  - Recommended num_ctx=16384 (largest context within 10% of the fastest measured speed).
```

Example `scan` output:

```text
GPU Doctor Report
=================
GPU: NVIDIA GeForce RTX 3060 Laptop GPU (6.0 GiB VRAM, 5.9 GiB free, 0.0 GiB used)
Driver: 621.47
Ollama: 0.40.21 at http://127.0.0.1:11434
Running models:
  qwen2.5:9b: 6.00 GiB, 50% on GPU, 50% on CPU, context 16384
Selected model: qwen2.5:9b
KV cache estimates (f16):
  num_ctx=2048: 0.12 GiB
  num_ctx=4096: 0.25 GiB
  num_ctx=8192: 0.50 GiB
  num_ctx=16384: 1.00 GiB
Findings:
[WARN] partial_cpu_offload: Partial CPU offload detected for qwen2.5:9b: 50% of 6.00 GiB is on the GPU (3.00 GiB in system RAM) at context 16384.
    - Reduce context size: `OLLAMA_CONTEXT_LENGTH=4096` (or `options.num_ctx=4096`).
    - Enable KV-cache quantization: `OLLAMA_KV_CACHE_TYPE=q8_0` (about half the KV memory).
    - Keep one request at a time: `OLLAMA_NUM_PARALLEL=1`.
    - Use a smaller quantization/model or close other GPU applications.
```

## Configuration

Optional defaults can be stored in a JSON config file:

- `%APPDATA%\gpu-doctor\config.json` on Windows,
- `$XDG_CONFIG_HOME/gpu-doctor/config.json` (or `~/.config/gpu-doctor/config.json`) on Linux/macOS,
- or any path via the `GPU_DOCTOR_CONFIG` environment variable.

Supported keys: `host`, `llama_host`, `nvidia_smi`, `contexts` (list or comma-separated string), `timeout`, `tokens`, `backend` (`ollama` or `llama-cpp`). Explicit command line flags override config values.

```json
{
  "host": "http://127.0.0.1:11434",
  "llama_host": "http://127.0.0.1:8080",
  "contexts": [2048, 4096, 8192, 16384],
  "tokens": 32,
  "timeout": 5
}
```

## Shell completion

```bash
gpu-doctor completion --shell bash
gpu-doctor completion --shell zsh
gpu-doctor completion --shell fish
gpu-doctor completion --shell powershell
```

With no `--shell`, the shell is detected from the environment (PowerShell on Windows, otherwise `$SHELL`).

## How it works

- **GPU**: `nvidia-smi --query-gpu=...`, `--query-compute-apps=...` and the driver's CUDA version from the `nvidia-smi` header.
- **Windows (WDDM)**: GPU adapter and per-process dedicated/shared memory from Windows performance counters (`Win32_PerfFormattedData_GPUPerformanceCounters_*`). On Windows, `nvidia-smi` often reports 0 used while the desktop, browsers and DWM still occupy VRAM; `scan` and `tune` use the WDDM dedicated usage to estimate effective free VRAM. `scan` also attributes VRAM to Ollama/llama.cpp processes when visible and warns when another app holds at least 0.5 GiB of dedicated VRAM.
- **Ollama**: `/api/version`, `/api/tags`, `/api/ps`, `/api/show` and `/api/generate` for benchmarking.
- **llama.cpp**: `llama-server` `/health`, `/props`, `/v1/models` for scan metadata and `/completion` for `benchmark --backend llama-cpp`.
- **Environment**: relevant `OLLAMA_*` and `CUDA_VISIBLE_DEVICES` overrides from the current environment.
- **KV cache**: estimated from GGUF metadata exposed by `/api/show` (`block_count`, `attention.head_count_kv`, `attention.key_length` / `embedding_length`, `attention.value_length`) for `f16` and `q8_0`. Estimates are approximate: runtime overhead, graph buffers and other GPU processes are not included.

## Limitations

- NVIDIA GPUs use `nvidia-smi`; best-effort AMD ROCm (`rocm-smi`), Apple Silicon unified memory (`sysctl`) and Intel (`xpu-smi`) detection falls back automatically when `nvidia-smi` is unavailable.
- WDDM memory telemetry is Windows-only and depends on the standard GPU performance counter classes.
- Ollama supports scan/benchmark/tune (including `--apply`); llama.cpp server supports scan metadata, benchmarking and context-size guidance via `tune --backend llama-cpp`.
- Recommendations are heuristics, not guarantees. Treat them as a starting point for benchmarking.

## Status

v1.0 is complete: NVIDIA/AMD ROCm/Apple Silicon/Intel telemetry, Ollama/llama.cpp/LM Studio/vLLM runtimes, runtime and log diagnostics, tuning and fit planning, HTML reports, baseline comparison, CI fail modes, environment fix scripts, JSON config, shell completion, rules catalog, JSON Schema files, GitHub Action, docs site and regression fixtures. See [ROADMAP.md](ROADMAP.md) for the full history.

### GitHub Action

```yaml
- uses: ruslanudintsev-ai/gpu-doctor@v1
  with:
    args: scan --fail-on warn --html gpu-report.html --redact
```

Run it on a self-hosted GPU runner with Python 3.9+ available.

## Development

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
