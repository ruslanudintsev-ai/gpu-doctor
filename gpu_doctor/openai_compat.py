"""OpenAI-compatible local runtime support: LM Studio and vLLM."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .ollama import _describe_network_error

DEFAULT_LMSTUDIO_HOST = "http://127.0.0.1:1234"
DEFAULT_VLLM_HOST = "http://127.0.0.1:8000"
RUNTIME_FINDING_CODES = (
    "lmstudio_ready",
    "lmstudio_unreachable",
    "vllm_ready",
    "vllm_unreachable",
)


class OpenAICompatError(RuntimeError):
    """Raised when an OpenAI-compatible runtime cannot be reached or returns bad data."""


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass
class OpenAICompatModel:
    id: str
    state: Optional[str] = None
    max_context_length: Optional[int] = None
    loaded_context_length: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "state": self.state,
            "max_context_length": self.max_context_length,
            "loaded_context_length": self.loaded_context_length,
        }


@dataclass
class OpenAICompatInfo:
    kind: str
    host: str
    models: List[OpenAICompatModel] = field(default_factory=list)
    loaded_model: Optional[str] = None

    def display_model(self) -> Optional[str]:
        if self.loaded_model:
            return self.loaded_model
        if self.models:
            return self.models[0].id
        return None

    def selected_model_details(self) -> Optional[OpenAICompatModel]:
        name = self.display_model()
        for model in self.models:
            if model.id == name:
                return model
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "host": self.host,
            "models": [model.to_dict() for model in self.models],
            "loaded_model": self.loaded_model,
        }


class OpenAICompatClient:
    """Small client for LM Studio and vLLM HTTP APIs."""

    def __init__(self, host: str, timeout: float = 3.0) -> None:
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
            raise OpenAICompatError(
                f"Runtime returned HTTP {exc.code} for {path}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            description = _describe_network_error(exc)
            raise OpenAICompatError(
                f"Cannot reach runtime at {self.host}: {description}"
            ) from exc
        if not body:
            return {}
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise OpenAICompatError(f"Runtime returned invalid JSON for {path}") from exc
        return parsed if isinstance(parsed, dict) else {"data": parsed}

    def _lmstudio_models(self) -> List[OpenAICompatModel]:
        payload = self._request("/api/v0/models")
        models: List[OpenAICompatModel] = []
        for item in payload.get("data") or []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            models.append(
                OpenAICompatModel(
                    id=str(item["id"]),
                    state=str(item.get("state")) if item.get("state") is not None else None,
                    max_context_length=_as_int(
                        item.get("max_context_length", item.get("max_context"))
                    ),
                    loaded_context_length=_as_int(
                        item.get("loaded_context_length", item.get("loaded_context"))
                    ),
                )
            )
        return models

    def _v1_models(self) -> List[OpenAICompatModel]:
        payload = self._request("/v1/models")
        models: List[OpenAICompatModel] = []
        for item in payload.get("data") or []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            models.append(
                OpenAICompatModel(
                    id=str(item["id"]),
                    max_context_length=_as_int(
                        item.get("max_model_len", item.get("max_context_length"))
                    ),
                )
            )
        return models

    def list_models(self, kind: str) -> List[OpenAICompatModel]:
        if kind == "lmstudio":
            try:
                return self._lmstudio_models()
            except OpenAICompatError as exc:
                if "returned HTTP" not in str(exc):
                    raise
                return self._v1_models()
        return self._v1_models()

    def info(self, kind: str) -> OpenAICompatInfo:
        models = self.list_models(kind)
        loaded_model: Optional[str] = None
        if kind == "lmstudio":
            for model in models:
                if (model.state or "").lower() == "loaded":
                    loaded_model = model.id
                    break
        elif models:
            loaded_model = models[0].id
        return OpenAICompatInfo(
            kind=kind, host=self.host, models=models, loaded_model=loaded_model
        )

    def chat_completion(
        self, model: str, prompt: str, max_tokens: int = 32, temperature: float = 0.0
    ) -> Dict[str, Any]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        return self._request("/v1/chat/completions", payload)


def probe_openai_compat(
    kind: str, host: Optional[str] = None, timeout: float = 2.0
) -> Optional[OpenAICompatInfo]:
    """Probe LM Studio or vLLM, returning metadata or ``None`` when unreachable."""
    default_host = DEFAULT_LMSTUDIO_HOST if kind == "lmstudio" else DEFAULT_VLLM_HOST
    target = host or default_host
    try:
        return OpenAICompatClient(target, timeout=timeout).info(kind)
    except OpenAICompatError:
        return None
