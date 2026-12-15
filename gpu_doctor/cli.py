"""Command line interface for GPU Doctor."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

from . import __version__
from .benchmark import run_benchmark, run_llama_cpp_benchmark
from .diagnose import DEFAULT_CONTEXTS, diagnose_speed, scan
from .llama_cpp import DEFAULT_LLAMA_HOST, LlamaCppClient, LlamaCppError
from .ollama import DEFAULT_HOST, OllamaClient, OllamaError
from .report import (
    format_benchmark,
    format_llama_cpp_tune,
    format_report,
    format_rules,
    format_tune,
)
from .rules import all_rules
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
    scan_parser.add_argument("--host", default=DEFAULT_HOST, help="Ollama API base URL")
    scan_parser.add_argument("--model", default=None, help="Model name to inspect")
    scan_parser.add_argument("--nvidia-smi", default="nvidia-smi", help="Path to nvidia-smi")
    scan_parser.add_argument(
        "--contexts",
        default=",".join(str(c) for c in DEFAULT_CONTEXTS),
        help="Comma-separated context sizes to estimate",
    )
    scan_parser.add_argument("--timeout", type=float, default=3.0, help="Ollama request timeout")
    scan_parser.add_argument(
        "--llama-host",
        default=None,
        help="llama.cpp server URL (default: auto-probe http://127.0.0.1:8080)",
    )
    scan_parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a short generation benchmark and include its speed in the report",
    )
    scan_parser.add_argument(
        "--tokens",
        type=int,
        default=32,
        help="Tokens to generate when --benchmark is used",
    )
    scan_parser.add_argument("--json", action="store_true", help="Print JSON report")

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Measure generation speed (tokens/s) with Ollama or llama.cpp.",
    )
    bench_parser.add_argument(
        "--backend",
        choices=["ollama", "llama-cpp"],
        default="ollama",
        help="Runtime to benchmark (default: ollama)",
    )
    bench_parser.add_argument(
        "--host",
        default=None,
        help="Server base URL (default depends on --backend)",
    )
    bench_parser.add_argument("--model", default=None, help="Model name to benchmark")
    bench_parser.add_argument("--tokens", type=int, default=64, help="Tokens to generate")
    bench_parser.add_argument("--num-ctx", type=int, default=None, help="Context size")
    bench_parser.add_argument(
        "--contexts",
        default="",
        help="Optional comma-separated contexts to compare (runs each one)",
    )
    bench_parser.add_argument("--timeout", type=float, default=120.0, help="Request timeout")
    bench_parser.add_argument("--json", action="store_true", help="Print JSON results")

    tune_parser = subparsers.add_parser(
        "tune",
        help="Benchmark candidate context sizes and recommend one that fits VRAM.",
    )
    tune_parser.add_argument(
        "--backend",
        choices=["ollama", "llama-cpp"],
        default="ollama",
        help="Runtime to tune (default: ollama)",
    )
    tune_parser.add_argument(
        "--host",
        default=None,
        help="Server base URL (default depends on --backend)",
    )
    tune_parser.add_argument("--model", default=None, help="Model name to tune")
    tune_parser.add_argument("--nvidia-smi", default="nvidia-smi", help="Path to nvidia-smi")
    tune_parser.add_argument(
        "--contexts",
        default=",".join(str(c) for c in DEFAULT_CONTEXTS),
        help="Comma-separated context sizes to compare",
    )
    tune_parser.add_argument("--tokens", type=int, default=32, help="Tokens to generate per context")
    tune_parser.add_argument("--timeout", type=float, default=300.0, help="Server request timeout")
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
        if args.command == "scan":
            contexts = parse_contexts(args.contexts)
            if args.tokens <= 0:
                print("Error: --tokens must be positive.", file=sys.stderr)
                return 2
            client = OllamaClient(args.host, timeout=args.timeout)
            report = scan(
                client,
                nvidia_smi_executable=args.nvidia_smi,
                model=args.model,
                contexts=contexts,
                benchmark=args.benchmark,
                benchmark_tokens=args.tokens,
                llama_host=args.llama_host,
            )
            if args.json:
                print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(format_report(report))
            return 0

        if args.command == "benchmark":
            if args.tokens <= 0:
                print("Error: --tokens must be positive.", file=sys.stderr)
                return 2
            if args.backend == "llama-cpp":
                if args.contexts or args.num_ctx is not None:
                    print(
                        "Error: --contexts/--num-ctx are managed by llama.cpp server startup (--ctx-size).",
                        file=sys.stderr,
                    )
                    return 2
                host = args.host or DEFAULT_LLAMA_HOST
                llama_client = LlamaCppClient(host, timeout=args.timeout)
                llama_info = llama_client.info()
                llama_result = run_llama_cpp_benchmark(
                    llama_client,
                    model=llama_info.display_name,
                    tokens=args.tokens,
                    num_ctx=llama_info.n_ctx,
                )
                if args.json:
                    print(
                        json.dumps(llama_result.to_dict(), ensure_ascii=False, indent=2)
                    )
                else:
                    print(format_benchmark(llama_result))
                return 0
            contexts: List[Optional[int]]
            if args.contexts:
                contexts = list(parse_contexts(args.contexts))
            else:
                contexts = [args.num_ctx]
            host = args.host or DEFAULT_HOST
            client = OllamaClient(host, timeout=args.timeout)
            try:
                model = resolve_model(client, args.model)
            except OllamaError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            if not model:
                print("Error: no model found in Ollama. Pull one first or pass --model.", file=sys.stderr)
                return 1
            results = []
            for context in contexts:
                result = run_benchmark(client, model=model, tokens=args.tokens, num_ctx=context)
                results.append(result)
                if not args.json:
                    print(format_benchmark(result))
                    assessment = diagnose_speed(result.tokens_per_second, fully_on_gpu=True)
                    print(f"  [{assessment.severity.upper()}] {assessment.message}")
            if args.json:
                print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
            return 0

        if args.command == "tune":
            if args.tokens <= 0:
                print("Error: --tokens must be positive.", file=sys.stderr)
                return 2
            contexts = parse_contexts(args.contexts)
            if args.backend == "llama-cpp":
                if args.apply or args.name:
                    print(
                        "Error: --apply/--name are only supported with --backend ollama.",
                        file=sys.stderr,
                    )
                    return 2
                host = args.host or DEFAULT_LLAMA_HOST
                llama_client = LlamaCppClient(host, timeout=args.timeout)
                llama_result = tune_llama_cpp(
                    llama_client,
                    contexts=contexts,
                    tokens=args.tokens,
                    nvidia_smi_executable=args.nvidia_smi,
                )
                if args.json:
                    print(
                        json.dumps(llama_result.to_dict(), ensure_ascii=False, indent=2)
                    )
                else:
                    print(format_llama_cpp_tune(llama_result))
                return 0
            host = args.host or DEFAULT_HOST
            client = OllamaClient(host, timeout=args.timeout)
            result = tune(
                client,
                model=args.model,
                contexts=contexts,
                tokens=args.tokens,
                nvidia_smi_executable=args.nvidia_smi,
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
                        {"rules": [rule.to_dict() for rule in rules]},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(format_rules(rules))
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

    parser.print_help()
    return 2
