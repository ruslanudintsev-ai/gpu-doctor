# JSON output schema

Every JSON document produced by `gpu-doctor` contains a top-level integer
`schema_version` (currently `1`). Consumers should check this field before
parsing; backwards-incompatible changes bump it.

Machine-readable JSON Schema (draft 2020-12) files live in `schema/`:
`schema/scan-report.schema.json`, `schema/benchmark-output.schema.json`,
`schema/rules-output.schema.json`, `schema/fit-output.schema.json` and
`schema/tune-output.schema.json`. `gpu_doctor/schema_check.py` provides a small
stdlib validator used by the test suite.

## `scan --json`

Top-level keys:

| Key | Description |
|---|---|
| `schema_version` | `1` |
| `effective_free_vram_gib` | effective free VRAM after nvidia-smi/WDDM accounting, or `null` |
| `gpu` | `detected`, `error`, `devices[]`, `processes[]` |
| `ollama` | `host`, `version`, `error` |
| `models` | `selected`, `running[]`, `installed[]`, `metadata_present` |
| `kv_cache_gib_f16` | map of context size -> estimated KV cache in GiB (or `null`) |
| `cuda_version` | driver CUDA version string or `null` |
| `environment` | relevant Ollama/CUDA environment overrides |
| `benchmark` | benchmark result object or `null` |
| `wddm` | Windows GPU memory telemetry or `null` |
| `llama_cpp` | llama.cpp server metadata or `null` |
| `gpu_events` | Windows GPU driver reset/timeout events (with `--gpu-events`) or `null` |
| `findings` | array of `{severity, code, message, advice[]}` |
| `comparison` | present only with `--compare`; see below |
| `env_fix` | present only with `--export-env`; shell, env map, script text, path |

With `--redact`, hosts become `scheme://<redacted>`, model paths/env values/
process names become `<redacted>`.

## `benchmark --json`

```json
{
  "schema_version": 1,
  "results": [
    {
      "model": "llama3.2:3b",
      "num_ctx": 4096,
      "generated_tokens": 32,
      "eval_duration_s": 1.0,
      "wall_time_s": 1.2,
      "tokens_per_second": 32.0,
      "runs": 3,
      "median_tokens_per_second": 32.0,
      "min_tokens_per_second": 31.0,
      "max_tokens_per_second": 33.0,
      "samples_tok_s": [31.0, 32.0, 33.0]
    }
  ]
}
```

`tokens_per_second` equals the median for repeated runs.

## `tune --json`

Common fields: `schema_version`, `model`, `free_vram_gib`, `weights_gib`,
`candidates[]`, `recommended` (Ollama) or `recommended_ctx_size` /
`recommended_parallel` (llama.cpp), `benchmark`, `notes`.

Ollama results also include `applied_model` (or `null`). llama.cpp results also
include `n_ctx_current`, `total_slots`, `kv_per_1k_tokens_gib`,
`current_fits_vram`, `suggested_command`.

## `fit --json`

Top-level: `schema_version`, `free_vram_gib`, `models[]`, `notes`.
Each model has `model_path`, `model_name`, `weights_gib`, `free_vram_gib`,
`kv_per_1k_tokens_gib`, `candidates[]`, `recommended_ctx_size`, `fits_vram`,
`notes`.

## `rules --json`

Top-level: `schema_version`, `rules[]` where each rule is
`{code, severity, category, summary}`.

## Comparison object (`scan --compare`)

```json
{
  "schema_version": 1,
  "findings": {"added": [], "resolved": [], "persisted": []},
  "gpu": {"memory_free_mib_delta": -500.0, "memory_used_mib_delta": 500.0},
  "benchmark": {
    "current_tokens_per_second": 30.0,
    "baseline_tokens_per_second": 20.0,
    "delta_tokens_per_second": 10.0
  },
  "models": {"current": "new", "baseline": "old"}
}
```
