"""Command line interface for GPU Doctor."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .benchmark import (
    run_benchmark,
    run_llama_cpp_benchmark,
    run_openai_benchmark,
    summarize_benchmarks,
)
from .compare import compare_reports
from .completion import SHELLS, build_completion, detect_shell
from .config import ConfigError, load_config
from .diagnose import DEFAULT_CONTEXTS, diagnose_speed, scan
from .fit import collect_fit, parse_size
from .fixes import recommend_env, render_env_script
from .html_report import render_html_report
from .llama_cpp import DEFAULT_LLAMA_HOST, LlamaCppClient, LlamaCppError
from .ollama import DEFAULT_HOST, OllamaClient, OllamaError
from .openai_compat import (
    DEFAULT_LMSTUDIO_HOST,
    DEFAULT_VLLM_HOST,
    OpenAICompatClient,
    OpenAICompatError,
)
from .report import (
    format_benchmark,
    format_comparison,
    format_fit_collection,
    format_llama_cpp_tune,
    format_report,
    format_rules,
    format_tune,
)
from .rules import all_rules
from .schema import SCHEMA_VERSION
from .tune import apply_tune, tune, tune_llama_cpp


def parse_contexts(raw: str) -> List[int]:
    contexts: List[int] = []
    for part in raw.split(","):
        chunk = part.strip()
        if not chunk:
            continue
        try:
            value = int(chunk)
        except ValueError as exc:
            raise ValueError(f"Invalid context size: {chunk!r}") from exc
        if value <= 0:
            raise ValueError(f"Context size must be positive: {value}")
        contexts.append(value)
    if not contexts:
        raise ValueError("At least one context size is required")
    return sorted(set(contexts))


def _resolve_contexts(raw: Optional[str], config: Dict[str, Any]) -> List[int]:
    if raw is not None and str(raw).strip():
        return parse_contexts(str(raw))
    configured = config.get("contexts")
    if configured is None:
        return list(DEFAULT_CONTEXTS)
    if isinstance(configured, str):
        return parse_contexts(configured)
    if isinstance(configured, (list, tuple)):
        values: List[int] = []
        for item in configured:
            try:
                value = int(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Config 'contexts' must contain positive integers"
                ) from exc
            if value <= 0:
                raise ValueError("Config 'contexts' must contain positive integers")
            values.append(value)
        if not values:
            raise ValueError("Config 'contexts' must not be empty")
        return sorted(set(values))
    raise ValueError(
        "Config 'contexts' must be a comma-separated string or a list of integers"
    )


def _resolve_timeout(
    raw: Optional[float], config: Dict[str, Any], default: float
) -> float:
    if raw is not None:
        return raw
    value = config.get("timeout")
    if value is None:
        return default
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Config 'timeout' must be a number") from exc
    if timeout <= 0:
        raise ValueError("Config 'timeout' must be positive")
    return timeout


def _resolve_tokens(
    raw: Optional[int], config: Dict[str, Any], default: int
) -> int:
    if raw is not None:
        return raw
    value = config.get("tokens")
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Config 'tokens' must be an integer") from exc


def _resolve_backend(raw: Optional[str], config: Dict[str, Any]) -> str:
    backend = raw or config.get("backend") or "ollama"
    if backend not in ("ollama", "llama-cpp", "lmstudio", "vllm"):
        raise ValueError(
            "Config 'backend' must be 'ollama', 'llama-cpp', 'lmstudio' or 'vllm'"
        )
    return backend


def _config_string(config: Dict[str, Any], key: str) -> Optional[str]:
    value = config.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _resolve_host(raw: Optional[str], config: Dict[str, Any], backend: str) -> str:
    if raw:
        return raw
    if backend == "ollama":
        return _config_string(config, "host") or DEFAULT_HOST
    if backend == "llama-cpp":
        return _config_string(config, "llama_host") or DEFAULT_LLAMA_HOST
    if backend == "lmstudio":
        return _config_string(config, "lmstudio_host") or DEFAULT_LMSTUDIO_HOST
    if backend == "vllm":
        return _config_string(config, "vllm_host") or DEFAULT_VLLM_HOST
    return DEFAULT_HOST


def _resolve_nvidia_smi(raw: Optional[str], config: Dict[str, Any]) -> str:
    if raw:
        return raw
    return _config_string(config, "nvidia_smi") or "nvidia-smi"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-doctor",
        description="Diagnose slow local LLM inference and VRAM bottlenecks.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser(
        "scan",
        help="Inspect GPU, Ollama and model placement and suggest fixes.",
    )
    scan_parser.add_argument(
        "--host", default=None, help="Ollama API base URL (default: config host or local Ollama)"
    )
    scan_parser.add_argument("--model", default=None, help="Model name to inspect")
    scan_parser.add_argument(
        "--nvidia-smi", default=None, help="Path to nvidia-smi (default: config or PATH)"
    )
    scan_parser.add_argument(
        "--contexts",
        default=None,
        help="Comma-separated context sizes to estimate (default: config or 2048,4096,8192,16384)",
    )
    scan_parser.add_argument(
        "--timeout", type=float, default=None, help="Ollama request timeout (default: config or 3s)"
    )
    scan_parser.add_argument(
        "--llama-host",
        default=None,
        help="llama.cpp server URL (default: config llama_host or auto-probe http://127.0.0.1:8080)",
    )
    scan_parser.add_argument(
        "--lmstudio-host",
        default=None,
        help="LM Studio server URL (default: config lmstudio_host or auto-probe http://127.0.0.1:1234)",
    )
    scan_parser.add_argument(
        "--vllm-host",
        default=None,
        help="vLLM server URL (default: config vllm_host or auto-probe http://127.0.0.1:8000)",
    )
    scan_parser.add_argument(
        "--scan-logs",
        action="store_true",
        help="Scan Ollama server logs for CUDA fallback and memory errors",
    )
    scan_parser.add_argument(
        "--ollama-log",
        default=None,
        metavar="PATH",
        help="Scan this Ollama log file (implies --scan-logs)",
    )
    scan_parser.add_argument(
        "--gpu-events",
        action="store_true",
        help="Check Windows System event log for GPU driver timeout/reset events",
    )
    scan_parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a short generation benchmark and include its speed in the report",
    )
    scan_parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Tokens to generate when --benchmark is used (default: config or 32)",
    )
    scan_parser.add_argument(
        "--html",
        default=None,
        metavar="PATH",
        help="Write a self-contained shareable HTML report to PATH",
    )
    scan_parser.add_argument(
        "--redact",
        action="store_true",
        help="Hide hosts, model paths, env values and process names in scan output",
    )
    scan_parser.add_argument(
        "--save",
        default=None,
        metavar="PATH",
        help="Save the JSON report to PATH",
    )
    scan_parser.add_argument(
        "--compare",
        default=None,
        metavar="PATH",
        help="Compare the current scan with a saved JSON report",
    )
    scan_parser.add_argument(
        "--export-env",
        choices=["powershell", "bash"],
        default=None,
        help="Generate an Ollama environment fix script (printed as a dry-run unless --export-path is given)",
    )
    scan_parser.add_argument(
        "--export-path",
        default=None,
        metavar="PATH",
        help="Write the --export-env script to PATH",
    )
    scan_parser.add_argument(
        "--fail-on",
        choices=["never", "info", "warn", "error"],
        default="never",
        help="Exit with code 1 when findings at or above this severity are present",
    )
    scan_parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 when --compare reports newly added finding codes",
    )
    output = scan_parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="Print JSON report")
    output.add_argument("--csv", action="store_true", help="Print CSV with JSON values")

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Measure generation speed (tokens/s) with Ollama or llama.cpp.",
    )
    bench_parser.add_argument(
        "--backend",
        choices=["ollama", "llama-cpp", "lmstudio", "vllm"],
        default=None,
        help="Runtime to benchmark (default: config backend or ollama)",
    )
    bench_parser.add_argument(
        "--host",
        default=None,
        help="Server base URL (default depends on --backend)",
    )
    bench_parser.add_argument("--model", default=None, help="Model name to benchmark")
    bench_parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Tokens to generate (default: config or 64)",
    )
    bench_parser.add_argument("--num-ctx", type=int, default=None, help="Context size")
    bench_parser.add_argument(
        "--contexts",
        default="",
        help="Optional comma-separated contexts to compare (runs each one)",
    )
    bench_parser.add_argument(
        "--timeout", type=float, default=None, help="Request timeout (default: config or 120s)"
    )
    bench_parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of measured runs per context (default: 1)",
    )
    bench_parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run one unmeasured warmup generation before measured runs",
    )
    bench_parser.add_argument("--json", action="store_true", help="Print JSON results")

    tune_parser = subparsers.add_parser(
        "tune",
        help="Benchmark candidate context sizes and recommend one that fits VRAM.",
    )
    tune_parser.add_argument(
        "--backend",
        choices=["ollama", "llama-cpp"],
        default=None,
        help="Runtime to tune (default: config backend or ollama)",
    )
    tune_parser.add_argument(
        "--host",
        default=None,
        help="Server base URL (default depends on --backend)",
    )
    tune_parser.add_argument("--model", default=None, help="Model name to tune")
    tune_parser.add_argument(
        "--nvidia-smi", default=None, help="Path to nvidia-smi (default: config or PATH)"
    )
    tune_parser.add_argument(
        "--contexts",
        default=None,
        help="Comma-separated context sizes to compare (default: config or 2048,4096,8192,16384)",
    )
    tune_parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Tokens to generate per context (default: config or 32)",
    )
    tune_parser.add_argument(
        "--timeout", type=float, default=None, help="Server request timeout (default: config or 300s)"
    )
    tune_parser.add_argument(
        "--apply",
        action="store_true",
        help="Create a derived Ollama model with the recommended num_ctx",
    )
    tune_parser.add_argument(
        "--name",
        default=None,
        help="Name for the derived model when --apply is used (default: <model>-ctx<N>)",
    )
    tune_parser.add_argument("--json", action="store_true", help="Print JSON result")

    rules_parser = subparsers.add_parser(
        "rules",
        help="List diagnostic finding codes, severities and meanings.",
    )
    rules_parser.add_argument("--json", action="store_true", help="Print JSON rules")

    fit_parser = subparsers.add_parser(
        "fit",
        help="Estimate context sizes and VRAM fit for GGUF models.",
    )
    fit_parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Path to a .gguf file or a directory of .gguf files",
    )
    fit_parser.add_argument(
        "--size",
        default=None,
        help="Model size when no GGUF file is available, for example 4.5GiB",
    )
    fit_parser.add_argument(
        "--contexts",
        default=None,
        help="Comma-separated context sizes to evaluate (default: config or 2048,4096,8192,16384)",
    )
    fit_parser.add_argument(
        "--nvidia-smi", default=None, help="Path to nvidia-smi (default: config or PATH)"
    )
    fit_parser.add_argument("--json", action="store_true", help="Print JSON result")

    completion_parser = subparsers.add_parser(
        "completion",
        help="Print a shell completion script.",
    )
    completion_parser.add_argument(
        "--shell",
        choices=list(SHELLS),
        default=None,
        help="Shell to generate completions for (default: auto-detect)",
    )
    return parser


def resolve_model(client: OllamaClient, requested: Optional[str]) -> Optional[str]:
    if requested:
        return requested
    running = client.running_models()
    if running:
        return running[0].name
    installed = client.list_models()
    if installed:
        return installed[0].name
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.command == "scan":
            contexts = _resolve_contexts(args.contexts, config)
            tokens = _resolve_tokens(args.tokens, config, 32)
            if tokens <= 0:
                print("Error: --tokens must be positive.", file=sys.stderr)
                return 2
            if args.fail_on_regression and not args.compare:
                print(
                    "Error: --fail-on-regression requires --compare.",
                    file=sys.stderr,
                )
                return 2
            if args.export_path and not args.export_env:
                print(
                    "Error: --export-path requires --export-env.",
                    file=sys.stderr,
                )
                return 2
            timeout = _resolve_timeout(
                args.timeout, config, 120.0 if args.benchmark else 3.0
            )
            host = _resolve_host(args.host, config, "ollama")
            nvidia_smi = _resolve_nvidia_smi(args.nvidia_smi, config)
            llama_host = (
                args.llama_host
                if args.llama_host is not None
                else _config_string(config, "llama_host")
            )
            lmstudio_host = (
                args.lmstudio_host
                if args.lmstudio_host is not None
                else _config_string(config, "lmstudio_host")
            )
            vllm_host = (
                args.vllm_host
                if args.vllm_host is not None
                else _config_string(config, "vllm_host")
            )
            client = OllamaClient(host, timeout=timeout)
            report = scan(
                client,
                nvidia_smi_executable=nvidia_smi,
                model=args.model,
                contexts=contexts,
                benchmark=args.benchmark,
                benchmark_tokens=tokens,
                llama_host=llama_host,
                lmstudio_host=lmstudio_host,
                vllm_host=vllm_host,
                scan_logs=args.scan_logs,
                ollama_log_path=args.ollama_log,
                check_gpu_events=args.gpu_events,
            )
            data = report.to_dict(redact=args.redact)
            if args.html:
                try:
                    Path(args.html).write_text(
                        render_html_report(report, redact=args.redact), encoding="utf-8"
                    )
                except OSError as exc:
                    print(f"Error: cannot write HTML report: {exc}", file=sys.stderr)
                    return 1
            if args.save:
                try:
                    Path(args.save).write_text(
                        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                except OSError as exc:
                    print(f"Error: cannot save JSON report: {exc}", file=sys.stderr)
                    return 1
            comparison = None
            if args.compare:
                try:
                    baseline = json.loads(Path(args.compare).read_text(encoding="utf-8"))
                    comparison = compare_reports(report.to_dict(redact=args.redact), baseline)
                except (OSError, ValueError) as exc:
                    print(f"Error: cannot compare with baseline: {exc}", file=sys.stderr)
                    return 2
                data["comparison"] = comparison
            env_fix = None
            script = None
            if args.export_env:
                env_fix = recommend_env(report)
                script = render_env_script(env_fix, args.export_env)
                if args.export_path:
                    try:
                        Path(args.export_path).write_text(script, encoding="utf-8")
                    except OSError as exc:
                        print(
                            f"Error: cannot write environment script: {exc}",
                            file=sys.stderr,
                        )
                        return 1
                data["env_fix"] = {
                    "shell": args.export_env,
                    "env": env_fix,
                    "script": script,
                    "path": args.export_path,
                }
            if args.json:
                print(json.dumps(data, ensure_ascii=False, indent=2))
            elif args.csv:
                writer = csv.writer(sys.stdout, lineterminator="\n")
                writer.writerow(("field", "value"))
                for key, value in data.items():
                    writer.writerow((key, json.dumps(value, ensure_ascii=False)))
            else:
                print(format_report(report, redact=args.redact))
                if comparison is not None:
                    print()
                    print(format_comparison(comparison))
                if args.html:
                    print(f"HTML report written to {args.html}")
                if args.save:
                    print(f"JSON report saved to {args.save}")
                if script is not None:
                    if args.export_path:
                        print(f"Environment fix script saved to {args.export_path}")
                    else:
                        print()
                        print(
                            "Recommended environment script "
                            "(dry-run, use --export-path FILE to save):"
                        )
                        print(script, end="")
            exit_code = 0
            if args.fail_on != "never":
                thresholds = {
                    "info": {"info", "warn", "error"},
                    "warn": {"warn", "error"},
                    "error": {"error"},
                }
                if any(
                    finding.severity in thresholds[args.fail_on]
                    for finding in report.findings
                ):
                    exit_code = 1
            if args.fail_on_regression and comparison is not None:
                if comparison.get("findings", {}).get("added"):
                    exit_code = 1
            return exit_code

        if args.command == "benchmark":
            backend = _resolve_backend(args.backend, config)
            tokens = _resolve_tokens(args.tokens, config, 64)
            if tokens <= 0:
                print("Error: --tokens must be positive.", file=sys.stderr)
                return 2
            if args.runs <= 0:
                print("Error: --runs must be positive.", file=sys.stderr)
                return 2
            timeout = _resolve_timeout(args.timeout, config, 120.0)
            if backend in ("lmstudio", "vllm"):
                if args.contexts or args.num_ctx is not None:
                    print(
                        "Error: --contexts/--num-ctx are managed by the "
                        f"{backend} server, not the benchmark client.",
                        file=sys.stderr,
                    )
                    return 2
                host = _resolve_host(args.host, config, backend)
                runtime_client = OpenAICompatClient(host, timeout=timeout)
                runtime_info = runtime_client.info(backend)
                model = (
                    args.model
                    or runtime_info.loaded_model
                    or (runtime_info.models[0].id if runtime_info.models else None)
                )
                if not model:
                    print(
                        f"Error: no model found in {backend} server. Load one first or pass --model.",
                        file=sys.stderr,
                    )
                    return 1
                if args.warmup:
                    run_openai_benchmark(runtime_client, model, tokens=tokens)
                samples = [
                    run_openai_benchmark(runtime_client, model, tokens=tokens)
                    for _ in range(args.runs)
                ]
                runtime_result = summarize_benchmarks(samples, model=model, num_ctx=None)
                if args.json:
                    print(
                        json.dumps(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "results": [runtime_result.to_dict()],
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                    )
                else:
                    print(format_benchmark(runtime_result))
                return 0
            if backend == "llama-cpp":
                if args.contexts or args.num_ctx is not None:
                    print(
                        "Error: --contexts/--num-ctx are managed by llama.cpp server startup (--ctx-size).",
                        file=sys.stderr,
                    )
                    return 2
                host = _resolve_host(args.host, config, backend)
                llama_client = LlamaCppClient(host, timeout=timeout)
                llama_info = llama_client.info()
                if args.warmup:
                    run_llama_cpp_benchmark(
                        llama_client,
                        model=llama_info.display_name,
                        tokens=tokens,
                        num_ctx=llama_info.n_ctx,
                    )
                samples = [
                    run_llama_cpp_benchmark(
                        llama_client,
                        model=llama_info.display_name,
                        tokens=tokens,
                        num_ctx=llama_info.n_ctx,
                    )
                    for _ in range(args.runs)
                ]
                llama_result = summarize_benchmarks(
                    samples, model=llama_info.display_name, num_ctx=llama_info.n_ctx
                )
                if args.json:
                    print(
                        json.dumps(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "results": [llama_result.to_dict()],
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                    )
                else:
                    print(format_benchmark(llama_result))
                return 0
            contexts: List[Optional[int]]
            if args.contexts:
                contexts = list(parse_contexts(args.contexts))
            else:
                contexts = [args.num_ctx]
            host = _resolve_host(args.host, config, backend)
            client = OllamaClient(host, timeout=timeout)
            try:
                model = resolve_model(client, args.model)
            except OllamaError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            if not model:
                print(
                    "Error: no model found in Ollama. Pull one first or pass --model.",
                    file=sys.stderr,
                )
                return 1
            results = []
            for context in contexts:
                if args.warmup:
                    run_benchmark(client, model=model, tokens=tokens, num_ctx=context)
                runs = [
                    run_benchmark(client, model=model, tokens=tokens, num_ctx=context)
                    for _ in range(args.runs)
                ]
                result = summarize_benchmarks(runs, model=model, num_ctx=context)
                results.append(result)
                if not args.json:
                    print(format_benchmark(result))
                    assessment = diagnose_speed(result.tokens_per_second, fully_on_gpu=True)
                    print(f"  [{assessment.severity.upper()}] {assessment.message}")
            if args.json:
                print(
                    json.dumps(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "results": [result.to_dict() for result in results],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            return 0

        if args.command == "tune":
            backend = _resolve_backend(args.backend, config)
            if backend not in ("ollama", "llama-cpp"):
                raise ValueError("tune supports --backend ollama or llama-cpp.")
            tokens = _resolve_tokens(args.tokens, config, 32)
            if tokens <= 0:
                print("Error: --tokens must be positive.", file=sys.stderr)
                return 2
            timeout = _resolve_timeout(args.timeout, config, 300.0)
            contexts = _resolve_contexts(args.contexts, config)
            nvidia_smi = _resolve_nvidia_smi(args.nvidia_smi, config)
            if backend == "llama-cpp":
                if args.apply or args.name:
                    print(
                        "Error: --apply/--name are only supported with --backend ollama.",
                        file=sys.stderr,
                    )
                    return 2
                host = _resolve_host(args.host, config, backend)
                llama_client = LlamaCppClient(host, timeout=timeout)
                llama_result = tune_llama_cpp(
                    llama_client,
                    contexts=contexts,
                    tokens=tokens,
                    nvidia_smi_executable=nvidia_smi,
                )
                if args.json:
                    print(
                        json.dumps(llama_result.to_dict(), ensure_ascii=False, indent=2)
                    )
                else:
                    print(format_llama_cpp_tune(llama_result))
                return 0
            host = _resolve_host(args.host, config, backend)
            client = OllamaClient(host, timeout=timeout)
            result = tune(
                client,
                model=args.model,
                contexts=contexts,
                tokens=tokens,
                nvidia_smi_executable=nvidia_smi,
            )
            if args.apply:
                if result.recommended is None:
                    print("Error: no recommended context to apply.", file=sys.stderr)
                    return 1
                result.applied_model = apply_tune(client, result, name=args.name)
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(format_tune(result))
            return 0 if result.model is not None else 1

        if args.command == "rules":
            rules = all_rules()
            if args.json:
                print(
                    json.dumps(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "rules": [rule.to_dict() for rule in rules],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(format_rules(rules))
            return 0

        if args.command == "fit":
            if (args.model is None) == (args.size is None):
                print(
                    "Error: provide either a model path or --size (not both).",
                    file=sys.stderr,
                )
                return 2
            contexts = _resolve_contexts(args.contexts, config)
            nvidia_smi = _resolve_nvidia_smi(args.nvidia_smi, config)
            size_bytes = parse_size(args.size) if args.size is not None else None
            collection = collect_fit(
                path=args.model,
                size_bytes=size_bytes,
                contexts=contexts,
                nvidia_smi_executable=nvidia_smi,
            )
            if args.json:
                print(json.dumps(collection.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(format_fit_collection(collection))
            return 0 if collection.results else 1

        if args.command == "completion":
            shell = args.shell or detect_shell()
            script = build_completion(shell)
            print(script, end="" if script.endswith("\n") else "\n")
            return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except OllamaError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except LlamaCppError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OpenAICompatError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 2
