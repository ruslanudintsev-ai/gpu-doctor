# Good first issues

Curated starter tasks for new contributors. Each is self-contained and covered
by the existing test suite.

1. **Add a new runtime adapter** — implement an HTTP client/probe for another
   local runtime (for example KoboldCpp or text-generation-webui), wire it into
   `scan` like `llama_cpp.py` / `openai_compat.py`, add fixtures and rule docs.

2. **Improve AMD ROCm parsing** — capture real `rocm-smi --showmeminfo vram --csv`
   and `--showproductname` outputs from different cards, extend
   `parse_amd_rocm_csv` and add fixtures in `tests/fixtures/`.

3. **More Ollama log patterns** — collect real log lines for common failures
   (GPU driver mismatch, context overflow, keep_alive unload) and extend
   `gpu_doctor/logs.py` plus `ollama_log_*` rules.

4. **CSV/Markdown report export** — add `scan --csv` or `--markdown` output with
   the same fields as the JSON schema; update `schema/` and tests.

5. **Windows WDDM command-line parsing edge cases** — add tests for process
   names with spaces, PowerShell errors and non-ASCII paths; keep `--redact`
   guarantees intact.

6. **Docs recipes** — add a recipe for WSL2 + NVIDIA, Apple Silicon unified
   memory or a multi-GPU workstation to `docs/recipes.html`.

7. **Coverage** — add a coverage report job (stdlib `trace` or coverage.py in CI)
   and identify untested branches without adding runtime dependencies.
