# GPU Doctor Roadmap

## v0.2 — Product maturity (done)

- [x] Shareable self-contained HTML report (`scan --html`) with `--redact`
- [x] Offline `fit` planner for GGUF files, model directories and `--size`
- [x] Repeated benchmark runs with warmup and median/min/max statistics
- [x] `schema_version` in all JSON outputs
- [x] `scan --save` / `scan --compare` baseline diffs
- [x] JSON config file and shell completion
- [x] Rules catalog, regression fixtures and docs
- [x] Release automation (sdist/wheel, Windows executable, optional PyPI trusted publishing) and docs site

## v0.3 — Deeper Ollama and Windows diagnostics (done)

- [x] Ollama runtime: multiple loaded models pressure, context exceeding model training length, `max_loaded_models`, Windows registry environment overrides, opt-in log scan for CUDA/CPU fallback and memory errors
- [x] Windows: WDDM PID -> process command lines (redacted with `--redact`), opt-in GPU reset/driver event checks (`--gpu-events`)
- [x] Generated fix scripts (`--export-env powershell|bash`) with dry-run preview and `--export-path`
- [x] CI mode (`scan --fail-on warn`) and `--fail-on-regression` with `--compare`
- [x] JSON Schema files and validation tests (`schema/*.schema.json`)

## v1.0 — Reach and ecosystem (current)

- [x] Additional runtimes: LM Studio, vLLM, generic process-VRAM fallback (`generic_process_vram`)
- [x] Additional hardware: AMD ROCm (`rocm-smi`), Apple Silicon unified memory (`sysctl`), Intel (`xpu-smi`) fallback detection
- [x] GitHub Action (`action.yml`) with self-test workflow for self-hosted GPU runners
- [x] Public docs site with generated rules reference (`docs/rules.html`) and recipes (`docs/recipes.html`)
- [x] More regression fixtures (LM Studio/vLLM, generic fallback, runtime diagnostics) and curated good first issues (`docs/GOOD_FIRST_ISSUES.md`)
