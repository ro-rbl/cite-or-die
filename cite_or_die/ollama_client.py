from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from .models import ChatResponse


class ChatClient(Protocol):
    def list_models(self) -> list[str]: ...

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.25,
        seed: int | None = None,
        num_ctx: int = 8192,
        num_predict: int = 2048,
        think: bool | None = None,
        repeat_penalty: float | None = None,
        keep_alive: str = "15m",
        timeout_seconds: float = 300.0,
    ) -> ChatResponse: ...


def resolve_ollama_host(host: str | None = None) -> str:
    raw = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


class OllamaClient:
    """Zero-dependency local HTTP client for Ollama /api/chat."""

    def __init__(self, host: str | None = None) -> None:
        self.host = resolve_ollama_host(host)

    def _request_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout_seconds: float = 30.0,
    ) -> dict[str, Any]:
        url = f"{self.host}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body)

    def list_models(self) -> list[str]:
        data = self._request_json("/api/tags", timeout_seconds=15.0)
        return [str(m["name"]) for m in data.get("models", []) if isinstance(m, dict) and "name" in m]

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.25,
        seed: int | None = None,
        num_ctx: int = 8192,
        num_predict: int = 2048,
        think: bool | None = None,
        repeat_penalty: float | None = None,
        keep_alive: str = "15m",
        timeout_seconds: float = 300.0,
    ) -> ChatResponse:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        if seed is not None:
            options["seed"] = seed
        if repeat_penalty is not None:
            options["repeat_penalty"] = repeat_penalty

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": options,
        }
        if think is not None:
            payload["think"] = think

        t0 = time.monotonic()
        try:
            data = self._request_json("/api/chat", payload=payload, timeout_seconds=timeout_seconds)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if exc.code == 400 and "think" in payload and "think" in err_body.lower():
                payload.pop("think", None)
                try:
                    data = self._request_json("/api/chat", payload=payload, timeout_seconds=timeout_seconds)
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError, OSError) as exc2:
                    return ChatResponse("", "", "error", 0, 0, time.monotonic() - t0, f"{type(exc2).__name__}: {exc2}")
            else:
                return ChatResponse("", "", "error", 0, 0, time.monotonic() - t0, f"HTTPError {exc.code}: {err_body[:240]}")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError, OSError) as exc:
            return ChatResponse("", "", "error", 0, 0, time.monotonic() - t0, f"{type(exc).__name__}: {exc}")

        wall = time.monotonic() - t0
        msg = data.get("message") or {}
        content = str(msg.get("content") or "")
        thinking = str(msg.get("thinking") or "").strip()
        # Strip inline <think>...</think> if model emitted it inside content
        if "<think>" in content and "</think>" in content:
            pre, rest = content.split("<think>", 1)
            th, post = rest.split("</think>", 1)
            thinking = thinking or th.strip()
            content = (pre + post).strip()

        return ChatResponse(
            content=content,
            thinking=thinking,
            done_reason=str(data.get("done_reason") or ""),
            prompt_eval_count=int(data.get("prompt_eval_count") or 0),
            eval_count=int(data.get("eval_count") or 0),
            wall_seconds=wall,
            error=None,
        )
