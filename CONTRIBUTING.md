# Contributing to GPU Doctor

Thanks for helping improve GPU Doctor! The project is intentionally
zero-dependency (Python standard library only) and supports Python 3.9+.

## Development setup

```bash
git clone https://github.com/ruslanudintsev-ai/gpu-doctor.git
cd gpu-doctor
python -m pip install -e .
python -m unittest discover -s tests -v
```

The CI matrix runs on Ubuntu 22.04 and Windows with Python 3.9 and 3.12.

## Project layout

- `gpu_doctor/cli.py` — argparse CLI and config/default resolution
- `gpu_doctor/diagnose.py` — scan orchestration and finding rules
- `gpu_doctor/gpu.py`, `windows.py`, `ollama.py`, `llama_cpp.py` — telemetry clients
- `gpu_doctor/gguf.py`, `kv.py` — GGUF metadata reader and KV-cache estimator
- `gpu_doctor/tune.py`, `fit.py`, `benchmark.py`, `compare.py` — planning and benchmarking
- `gpu_doctor/report.py`, `html_report.py` — text/HTML/JSON rendering
- `gpu_doctor/rules.py` — machine-readable finding catalog (`docs/RULES.md`)

## Adding a finding rule

1. Emit `Finding(severity, "code_name", message, advice)` from `diagnose.py`.
2. Register the code in `gpu_doctor/rules.py` and document it in `docs/RULES.md`.
3. Add or extend a JSON fixture in `tests/fixtures/` and list the code in
   `expected_codes` or `absent_codes`.
4. Run `python -m unittest discover -s tests -v`.

`tests/test_rules.py` fails if the emitted codes, catalog and docs drift apart.

## Commit and PR conventions

- Branch names: `<type>/<slug>` (`feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `perf`, `infra`).
- Commit subjects: Conventional Commits, up to 72 characters.
- One logical change per PR; keep `main` green (CI runs tests on Linux and Windows).
- Do not add third-party runtime dependencies to the base package without discussion.

## Release process

- Bump `version` in `pyproject.toml` and `gpu_doctor/__init__.py`.
- Tag `vX.Y.Z` and push the tag; `.github/workflows/release.yml` builds sdist/wheel,
  a standalone Windows executable, creates the GitHub Release, and publishes to
  PyPI when repository variable `ENABLE_PYPI_PUBLISH` is set to `true` (trusted
  publishing must be configured on PyPI first).

## Reporting issues

Run `gpu-doctor scan --html report.html --redact` and attach the report (or JSON
output) to your issue. `--redact` hides hosts, model paths, environment values
and process names.
