"""Generation speed benchmark against Ollama."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .ollama import OllamaClient

BENCH_PROMPT = "Explain in one short paragraph what a GPU is used for."


@dataclass
class BenchmarkResult:
    model: str
    num_ctx: Optional[int]
    generated_tokens: int
    eval_duration_s: float
    wall_time_s: float
    tokens_per_second: Optional[float]
    runs: int = 1
    median_tokens_per_second: Optional[float] = None
    min_tokens_per_second: Optional[float] = None
    max_tokens_per_second: Optional[float] = None
    samples_tok_s: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "num_ctx": self.num_ctx,
            "generated_tokens": self.generated_tokens,
            "eval_duration_s": round(self.eval_duration_s, 3),
            "wall_time_s": round(self.wall_time_s, 3),
            "tokens_per_second": (
                round(self.tokens_per_second, 2) if self.tokens_per_second is not None else None
            ),
            "runs": self.runs,
            "median_tokens_per_second": (
                round(self.median_tokens_per_second, 2)
                if self.median_tokens_per_second is not None
                else None
            ),
            "min_tokens_per_second": (
                round(self.min_tokens_per_second, 2)
                if self.min_tokens_per_second is not None
                else None
            ),
            "max_tokens_per_second": (
                round(self.max_tokens_per_second, 2)
                if self.max_tokens_per_second is not None
                else None
            ),
            "samples_tok_s": [round(sample, 2) for sample in self.samples_tok_s],
        }


def summarize_benchmarks(
    results: List[BenchmarkResult],
    model: str,
    num_ctx: Optional[int],
) -> BenchmarkResult:
    """Combine repeated benchmark runs into median/min/max statistics."""
    if not results:
        raise ValueError("At least one benchmark result is required.")
    speeds = [
        result.tokens_per_second
        for result in results
        if result.tokens_per_second is not None
    ]
    median = statistics.median(speeds) if speeds else None
    last = results[-1]
    return BenchmarkResult(
        model=model,
        num_ctx=num_ctx,
        generated_tokens=last.generated_tokens,
        eval_duration_s=sum(result.eval_duration_s for result in results),
        wall_time_s=sum(result.wall_time_s for result in results),
        tokens_per_second=median,
        runs=len(results),
        median_tokens_per_second=median,
        min_tokens_per_second=min(speeds) if speeds else None,
        max_tokens_per_second=max(speeds) if speeds else None,
        samples_tok_s=speeds,
    )


def run_benchmark(
    client: OllamaClient,
    model: str,
    tokens: int = 64,
    num_ctx: Optional[int] = None,
    prompt: str = BENCH_PROMPT,
    keep_alive: str = "5m",
) -> BenchmarkResult:
    """Generate a fixed number of tokens and report generation speed."""
    started = time.perf_counter()
    response = client.generate(
        model=model,
        prompt=prompt,
        num_predict=tokens,
        num_ctx=num_ctx,
        keep_alive=keep_alive,
    )
    wall_time = time.perf_counter() - started

    generated = int(response.get("eval_count") or 0)
    eval_duration_ns = int(response.get("eval_duration") or 0)
    if eval_duration_ns > 0:
        eval_duration_s = eval_duration_ns / 1_000_000_000.0
    else:
        eval_duration_s = wall_time
    tokens_per_second: Optional[float] = None
    if generated > 0 and eval_duration_s > 0:
        tokens_per_second = generated / eval_duration_s
    return BenchmarkResult(
        model=model,
        num_ctx=num_ctx,
        generated_tokens=generated,
        eval_duration_s=eval_duration_s,
        wall_time_s=wall_time,
        tokens_per_second=tokens_per_second,
        runs=1,
        median_tokens_per_second=tokens_per_second,
        min_tokens_per_second=tokens_per_second,
        max_tokens_per_second=tokens_per_second,
        samples_tok_s=[tokens_per_second] if tokens_per_second is not None else [],
    )


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def run_openai_benchmark(
    client: Any,
    model: str,
    tokens: int = 32,
    num_ctx: Optional[int] = None,
    prompt: str = BENCH_PROMPT,
) -> BenchmarkResult:
    """Benchmark LM Studio or vLLM through the OpenAI-compatible chat API."""
    started = time.perf_counter()
    response = client.chat_completion(model, prompt, max_tokens=tokens)
    wall_time = time.perf_counter() - started
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        usage = {}
    generated = _as_int(usage.get("completion_tokens"))
    eval_duration_s = wall_time
    tokens_per_second: Optional[float] = None
    if generated > 0 and eval_duration_s > 0:
        tokens_per_second = generated / eval_duration_s
    return BenchmarkResult(
        model=model,
        num_ctx=num_ctx,
        generated_tokens=generated,
        eval_duration_s=eval_duration_s,
        wall_time_s=wall_time,
        tokens_per_second=tokens_per_second,
        runs=1,
        median_tokens_per_second=tokens_per_second,
        min_tokens_per_second=tokens_per_second,
        max_tokens_per_second=tokens_per_second,
        samples_tok_s=[tokens_per_second] if tokens_per_second is not None else [],
    )


def run_llama_cpp_benchmark(
    client: Any,
    model: str = "llama.cpp",
    tokens: int = 32,
    num_ctx: Optional[int] = None,
    prompt: str = BENCH_PROMPT,
) -> BenchmarkResult:
    """Benchmark generation speed against a llama.cpp server."""
    started = time.perf_counter()
    response = client.completion(prompt=prompt, n_predict=tokens)
    wall_time = time.perf_counter() - started

    timings = response.get("timings") if isinstance(response, dict) else None
    if not isinstance(timings, dict):
        timings = {}
    generated = _as_int(timings.get("predicted_n")) or _as_int(
        response.get("tokens_predicted") if isinstance(response, dict) else 0
    )
    predicted_ms = _as_float(timings.get("predicted_ms"))
    if predicted_ms is not None and predicted_ms > 0:
        eval_duration_s = predicted_ms / 1000.0
    else:
        eval_duration_s = wall_time
    tokens_per_second = _as_float(timings.get("predicted_per_second"))
    if tokens_per_second is not None and tokens_per_second <= 0:
        tokens_per_second = None
    if tokens_per_second is None and generated > 0 and eval_duration_s > 0:
        tokens_per_second = generated / eval_duration_s
    return BenchmarkResult(
        model=model,
        num_ctx=num_ctx,
        generated_tokens=generated,
        eval_duration_s=eval_duration_s,
        wall_time_s=wall_time,
        tokens_per_second=tokens_per_second,
        runs=1,
        median_tokens_per_second=tokens_per_second,
        min_tokens_per_second=tokens_per_second,
        max_tokens_per_second=tokens_per_second,
        samples_tok_s=[tokens_per_second] if tokens_per_second is not None else [],
    )
