"""Client and inspection helpers for the llama.cpp HTTP server."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .ollama import _describe_network_error

DEFAULT_LLAMA_HOST = "http://127.0.0.1:8080"


class LlamaCppError(RuntimeError):
    """Raised when llama.cpp server cannot be reached or returns invalid data."""


@dataclass
class LlamaCppInfo:
    host: str
    healthy: bool = True
    model_alias: str = ""
    model_path: str = ""
    n_ctx: Optional[int] = None
    total_slots: Optional[int] = None
    build_info: str = ""
    n_params: Optional[int] = None
    model_size_bytes: Optional[int] = None

    @property
    def display_name(self) -> str:
        if self.model_alias:
            return self.model_alias
        if self.model_path:
            return self.model_path.replace("\\", "/").rsplit("/", 1)[-1]
        return "llama.cpp"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "host": self.host,
            "healthy": self.healthy,
            "model": self.display_name,
            "model_path": self.model_path,
            "n_ctx": self.n_ctx,
            "total_slots": self.total_slots,
            "build_info": self.build_info,
            "n_params": self.n_params,
            "model_size_bytes": self.model_size_bytes,
        }


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class LlamaCppClient:
    """Small client for llama-server endpoints."""

    def __init__(self, host: str = DEFAULT_LLAMA_HOST, timeout: float = 3.0) -> None:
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
            detail = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    error = parsed.get("error")
                    if isinstance(error, dict):
                        detail = str(error.get("message") or "")
                    elif error:
                        detail = str(error)
                    elif parsed.get("message"):
                        detail = str(parsed["message"])
            except (OSError, ValueError):
                detail = ""
            message = f"llama.cpp server returned HTTP {exc.code} for {path}"
            if detail:
                message = f"{message}: {detail}"
            raise LlamaCppError(message) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            description = _describe_network_error(exc)
            raise LlamaCppError(f"Cannot reach llama.cpp server at {self.host}: {description}") from exc
        if not body:
            return {}
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LlamaCppError(f"llama.cpp server returned invalid JSON for {path}") from exc
        return parsed if isinstance(parsed, dict) else {"data": parsed}

    def health(self) -> bool:
        payload = self._request("/health")
        status = payload.get("status")
        return status in (None, "ok", "no slot available")

    def props(self) -> Dict[str, Any]:
        return self._request("/props")

    def models(self) -> List[Dict[str, Any]]:
        payload = self._request("/v1/models")
        data = payload.get("data")
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    def completion(
        self,
        prompt: str,
        n_predict: int = 32,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        payload = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": float(temperature),
            "stream": False,
        }
        return self._request("/completion", payload)

    def info(self) -> LlamaCppInfo:
        self.health()
        props = self.props()
        defaults = props.get("default_generation_settings")
        if not isinstance(defaults, dict):
            defaults = {}
        n_ctx = _as_int(defaults.get("n_ctx", props.get("n_ctx")))
        total_slots = _as_int(props.get("total_slots"))
        model_alias = str(props.get("model_alias") or "")
        model_path = str(props.get("model_path") or "")
        build_info = str(props.get("build_info") or "")
        n_params: Optional[int] = None
        model_size_bytes: Optional[int] = None
        try:
            models = self.models()
        except LlamaCppError:
            models = []
        if models:
            first = models[0]
            if not model_alias:
                model_alias = str(first.get("id") or "")
            meta = first.get("meta")
            if isinstance(meta, dict):
                n_params = _as_int(meta.get("n_params"))
                model_size_bytes = _as_int(meta.get("size"))
        return LlamaCppInfo(
            host=self.host,
            healthy=True,
            model_alias=model_alias,
            model_path=model_path,
            n_ctx=n_ctx,
            total_slots=total_slots,
            build_info=build_info,
            n_params=n_params,
            model_size_bytes=model_size_bytes,
        )


def probe_llama_cpp(host: Optional[str] = None, timeout: float = 2.0) -> Optional[LlamaCppInfo]:
    """Return llama.cpp server info when reachable, otherwise ``None``."""
    target = host or DEFAULT_LLAMA_HOST
    try:
        return LlamaCppClient(target, timeout=timeout).info()
    except LlamaCppError:
        return None
