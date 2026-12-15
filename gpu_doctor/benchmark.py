"""Generation speed benchmark against Ollama."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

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
        }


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
    )
