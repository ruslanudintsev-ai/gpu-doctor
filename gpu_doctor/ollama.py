"""Minimal Ollama HTTP API client and response parsers."""

from __future__ import annotations

import errno
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

DEFAULT_HOST = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    """Raised when the Ollama API cannot be reached or returns invalid data."""


@dataclass
class OllamaModel:
    name: str
    size_bytes: int = 0
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunningModel:
    name: str
    size_bytes: int = 0
    size_vram_bytes: int = 0
    context_length: Optional[int] = None
    details: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def offload_ratio(self) -> Optional[float]:
        if self.size_bytes <= 0:
            return None
        return max(0.0, min(1.0, self.size_vram_bytes / self.size_bytes))

    @property
    def fully_on_gpu(self) -> bool:
        ratio = self.offload_ratio
        return ratio is not None and ratio >= 0.95


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _describe_network_error(exc: BaseException) -> str:
    reason = getattr(exc, "reason", exc)
    code = getattr(reason, "winerror", None) or getattr(reason, "errno", None)
    if code in (errno.ECONNREFUSED, 10061):
        return "connection refused (is Ollama running?)"
    if code in (errno.ETIMEDOUT, 10060) or isinstance(exc, TimeoutError):
        return "connection timed out"
    name = type(reason).__name__
    if code:
        return f"{name} (error {code})"
    return str(reason)


def parse_models(payload: Dict[str, Any]) -> List[OllamaModel]:
    models: List[OllamaModel] = []
    for item in payload.get("models") or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        models.append(
            OllamaModel(
                name=str(item["name"]),
                size_bytes=_as_int(item.get("size")),
                details=item.get("details") if isinstance(item.get("details"), dict) else {},
            )
        )
    return models


def parse_running_model(item: Dict[str, Any]) -> RunningModel:
    context = item.get("context_length", item.get("context"))
    return RunningModel(
        name=str(item.get("name") or item.get("model") or ""),
        size_bytes=_as_int(item.get("size")),
        size_vram_bytes=_as_int(item.get("size_vram")),
        context_length=_as_int(context) or None,
        details=item.get("details") if isinstance(item.get("details"), dict) else {},
        raw=dict(item),
    )


def parse_running_models(payload: Dict[str, Any]) -> List[RunningModel]:
    models: List[RunningModel] = []
    for item in payload.get("models") or []:
        if not isinstance(item, dict):
            continue
        parsed = parse_running_model(item)
        if parsed.name:
            models.append(parsed)
    return models


class OllamaClient:
    """Small read/write client for the local Ollama HTTP API."""

    def __init__(self, host: str = DEFAULT_HOST, timeout: float = 3.0) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.host}{path}"
        data = None
        headers = {"Accept": "application/json"}
        method = "GET"
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            method = "POST"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise OllamaError(f"Ollama returned HTTP {exc.code} for {path}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            description = _describe_network_error(exc)
            raise OllamaError(f"Cannot reach Ollama at {self.host}: {description}") from exc
        if not body:
            return {}
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned invalid JSON for {path}") from exc
        return parsed if isinstance(parsed, dict) else {"data": parsed}

    def version(self) -> str:
        payload = self._request("/api/version")
        version = payload.get("version")
        if not version:
            raise OllamaError("Ollama /api/version response has no version field")
        return str(version)

    def list_models(self) -> List[OllamaModel]:
        return parse_models(self._request("/api/tags"))

    def running_models(self) -> List[RunningModel]:
        return parse_running_models(self._request("/api/ps"))

    def show(self, model: str) -> Dict[str, Any]:
        return self._request("/api/show", {"model": model})

    def create_model(
        self,
        model: str,
        from_model: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Create a derived model (for example with a different num_ctx)."""
        payload: Dict[str, Any] = {
            "model": model,
            "from": from_model,
            "stream": False,
        }
        if parameters:
            payload["parameters"] = dict(parameters)
        response = self._request("/api/create", payload)
        return str(response.get("status") or "success")

    def generate(
        self,
        model: str,
        prompt: str,
        num_predict: int = 64,
        num_ctx: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ) -> Dict[str, Any]:
        options: Dict[str, Any] = {"num_predict": int(num_predict)}
        if num_ctx is not None:
            options["num_ctx"] = int(num_ctx)
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        return self._request("/api/generate", payload)
