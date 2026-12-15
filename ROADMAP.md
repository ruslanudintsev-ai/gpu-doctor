# GPU Doctor Roadmap

## v0.2 — Product maturity (current)

- [x] Shareable self-contained HTML report (`scan --html`) with `--redact`
- [x] Offline `fit` planner for GGUF files, model directories and `--size`
- [x] Repeated benchmark runs with warmup and median/min/max statistics
- [x] `schema_version` in all JSON outputs
- [x] `scan --save` / `scan --compare` baseline diffs
- [x] JSON config file and shell completion
- [x] Rules catalog, regression fixtures and docs
- [x] Release automation (sdist/wheel, Windows executable, optional PyPI trusted publishing) and docs site

## v0.3 — Deeper Ollama and Windows diagnostics

- Ollama runtime: multiple loaded models pressure, context truncation detection, `keep_alive`/`max_loaded_models`, Windows registry environment overrides, optional log scan for CUDA/CPU fallback messages
- Windows: map WDDM PIDs to process command lines, GPU reset/driver event checks
- Generated fix scripts (`--export-env ps1|bash`) with dry-run
- CI mode (`scan --fail-on warn`) and baseline comparison in automation
- JSON Schema file and validation tests

## v1.0 — Reach and ecosystem

- Additional runtimes: LM Studio, vLLM, generic process-VRAM fallback
- Additional hardware: AMD ROCm, Apple Silicon unified memory, Intel
- GitHub Action for self-hosted GPU runners
- Public docs site with rules reference and recipes
- More regression fixtures from reported issues, `good first issue` set
