"""Single choke-point for all LLM calls (Groq / OpenAI-compatible).

Features required by the brief:
  * one ``chat(messages, model, json_mode=False)`` entry point so the provider
    can be swapped,
  * client-side throttle (~25 req/min and a tokens/min guard),
  * 429 handling: ``Retry-After`` honoured, else exponential backoff + jitter,
  * disk cache keyed by sha256(model + messages), so reruns are free,
  * per-stage token accounting and a summary printer,
  * startup validation that configured model IDs actually exist.

The API key is never logged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import requests
from groq import Groq

import config

log = logging.getLogger(__name__)

# --- token accounting --------------------------------------------------------
_USAGE: dict[str, dict[str, int]] = defaultdict(
    lambda: {"calls": 0, "prompt": 0, "completion": 0, "cache_hits": 0}
)
_USAGE_LOCK = threading.Lock()


def usage_summary() -> dict[str, dict[str, int]]:
    """Return per-stage token usage accumulated this process."""
    with _USAGE_LOCK:
        return {k: dict(v) for k, v in _USAGE.items()}


def log_usage_summary() -> None:
    """Log a compact per-stage token summary at the end of a make target."""
    summary = usage_summary()
    total = {"calls": 0, "prompt": 0, "completion": 0, "cache_hits": 0}
    for stage, u in summary.items():
        log.info(
            "tokens[%s]: calls=%d prompt=%d completion=%d cache_hits=%d",
            stage, u["calls"], u["prompt"], u["completion"], u["cache_hits"],
        )
        for k in total:
            total[k] += u[k]
    log.info(
        "tokens[TOTAL]: calls=%d prompt=%d completion=%d cache_hits=%d",
        total["calls"], total["prompt"], total["completion"], total["cache_hits"],
    )


class DailyQuotaExhausted(RuntimeError):
    """Raised when the free-tier daily token cap is hit; progress is kept."""


# --- throttle ----------------------------------------------------------------
class _Throttle:
    """Sliding-window limiter for requests/min and tokens/min."""

    def __init__(self, max_req: int, max_tokens: int) -> None:
        self.max_req = max_req
        self.max_tokens = max_tokens
        self._req: deque[float] = deque()
        self._tok: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def acquire(self, estimated_tokens: int) -> None:
        while True:
            with self._lock:
                now = time.time()
                while self._req and now - self._req[0] > 60:
                    self._req.popleft()
                while self._tok and now - self._tok[0][0] > 60:
                    self._tok.popleft()
                tokens_used = sum(t for _, t in self._tok)
                if len(self._req) < self.max_req and tokens_used + estimated_tokens <= self.max_tokens:
                    self._req.append(now)
                    self._tok.append((now, estimated_tokens))
                    return
                wait = 1.0
                if len(self._req) >= self.max_req and self._req:
                    wait = max(wait, 60 - (now - self._req[0]) + 0.05)
                if tokens_used + estimated_tokens > self.max_tokens and self._tok:
                    wait = max(wait, 60 - (now - self._tok[0][0]) + 0.05)
            time.sleep(min(wait, 60))


# Groq applies rate limits per model, so throttling must be per model too.
_THROTTLES: dict[str, _Throttle] = {}
_THROTTLE_LOCK = threading.Lock()


def _throttle_for(model: str) -> _Throttle:
    with _THROTTLE_LOCK:
        if model not in _THROTTLES:
            _THROTTLES[model] = _Throttle(config.MAX_REQUESTS_PER_MIN, config.TOKENS_PER_MIN)
        return _THROTTLES[model]

# --- cache -------------------------------------------------------------------
def _cache_key(model: str, messages: list[dict[str, str]], json_mode: bool) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages, "json_mode": json_mode},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> Path:
    return config.CACHE / f"{key}.json"


def _read_cache(key: str) -> dict[str, Any] | None:
    p = _cache_path(key)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return data if data.get("content") else None


def _write_cache(key: str, data: dict[str, Any]) -> None:
    if not data.get("content"):
        return
    try:
        _cache_path(key).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:  # pragma: no cover - disk issues are environmental
        log.warning("cache write failed: %s", exc)


# --- client ------------------------------------------------------------------
_client: Groq | None = None


def _client_get() -> Groq:
    global _client
    if _client is None:
        api_key = config.require_api_key()
        _client = Groq(api_key=api_key, base_url=config.GROQ_SDK_BASE_URL, max_retries=0)
    return _client


def verify_models() -> dict[str, str]:
    """Confirm configured model IDs exist; substitute if missing.

    Returns a mapping of configured name -> resolved name. Raises if the models
    endpoint is unreachable or none of the fallbacks exist.
    """
    resp = requests.get(
        f"{config.GROQ_BASE_URL}/models",
        headers={"Authorization": f"Bearer {config.require_api_key()}"},
        timeout=30,
    )
    resp.raise_for_status()
    available = {m["id"] for m in resp.json().get("data", [])}
    if not available:
        raise RuntimeError("Groq returned no models.")

    preferred = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
    resolved: dict[str, str] = {}
    for name, wanted in (
        ("EXTRACT_MODEL", config.EXTRACT_MODEL),
        ("ANSWER_MODEL", config.ANSWER_MODEL),
        ("JUDGE_MODEL", config.JUDGE_MODEL),
    ):
        if wanted in available:
            resolved[name] = wanted
            continue
        substitute = next((m for m in preferred if m in available and m != resolved.get("ANSWER_MODEL")), None)
        if substitute is None:
            raise RuntimeError(f"{name}={wanted!r} unavailable and no substitute found")
        log.warning("model substitution: %s %s -> %s", name, wanted, substitute)
        resolved[name] = substitute

    if resolved["JUDGE_MODEL"] == resolved["ANSWER_MODEL"]:
        alt = next((m for m in preferred if m in available and m != resolved["ANSWER_MODEL"]), None)
        if alt:
            log.warning("judge=answer; substituting JUDGE_MODEL -> %s", alt)
            resolved["JUDGE_MODEL"] = alt

    config.EXTRACT_MODEL = resolved["EXTRACT_MODEL"]
    config.ANSWER_MODEL = resolved["ANSWER_MODEL"]
    config.JUDGE_MODEL = resolved["JUDGE_MODEL"]
    return resolved


def _estimate_tokens(messages: list[dict[str, str]]) -> int:
    return sum(len(m.get("content", "")) for m in messages) // 3 + 200


def _is_daily_quota(exc: Exception) -> bool:
    text = str(exc).lower()
    return "per day" in text or "daily" in text or "tokens per day" in text


def _retry_after(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    headers = getattr(resp, "headers", {}) or {}
    for h in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        val = headers.get(h)
        if not val:
            continue
        try:
            return float(str(val).rstrip("s").split("m")[0]) * (60 if "m" in str(val) else 1)
        except ValueError:
            continue
    return None


def chat(
    messages: list[dict[str, str]],
    model: str | None = None,
    json_mode: bool = False,
    stage: str = "default",
    max_tokens: int = 1200,
) -> str:
    """Call the LLM and return the assistant text.

    ``messages`` is an OpenAI-style list of ``{"role", "content"}`` dicts.
    ``json_mode`` requests ``response_format={"type": "json_object"}``.
    ``stage`` labels token accounting (extract / answer / judge / link).
    """
    model = model or config.ANSWER_MODEL
    key = _cache_key(model, messages, json_mode)
    cached = _read_cache(key)
    if cached is not None:
        with _USAGE_LOCK:
            _USAGE[stage]["calls"] += 1
            _USAGE[stage]["cache_hits"] += 1
            _USAGE[stage]["prompt"] += cached.get("prompt_tokens", 0)
            _USAGE[stage]["completion"] += cached.get("completion_tokens", 0)
        return cached["content"]

    _throttle_for(model).acquire(_estimate_tokens(messages))
    client = _client_get()

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "seed": 42,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        # gpt-oss spends hidden reasoning tokens; keep them low so JSON output
        # is not truncated before content is emitted.
        kwargs["reasoning_effort"] = "low"

    last_exc: Exception | None = None
    for attempt in range(config.MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            prompt_tokens = getattr(resp.usage, "prompt_tokens", 0) if resp.usage else 0
            completion_tokens = getattr(resp.usage, "completion_tokens", 0) if resp.usage else 0
            _write_cache(key, {
                "content": content,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "model": model,
            })
            with _USAGE_LOCK:
                _USAGE[stage]["calls"] += 1
                _USAGE[stage]["prompt"] += prompt_tokens
                _USAGE[stage]["completion"] += completion_tokens
            return content
        except Exception as exc:  # noqa: BLE001 - provider errors vary by version
            status = getattr(exc, "status_code", None)
            if status == 429:
                if _is_daily_quota(exc):
                    raise DailyQuotaExhausted(str(exc)) from exc
                if attempt >= config.MAX_RETRIES:
                    last_exc = exc
                    break
                delay = _retry_after(exc)
                if delay is None:
                    backoff = config.RETRY_BACKOFF[min(attempt, len(config.RETRY_BACKOFF) - 1)]
                    delay = backoff + random.uniform(0, 0.5)
                log.warning("429 on %s; sleeping %.1fs (attempt %d)", model, delay, attempt + 1)
                time.sleep(delay)
                continue
            if status and 400 <= status < 500:
                # e.g. JSON mode unsupported: retry once without response_format
                if status == 400 and json_mode and "response_format" in kwargs:
                    log.warning("model %s rejected json mode; retrying plain", model)
                    kwargs.pop("response_format")
                    continue
                raise
            last_exc = exc
            if attempt >= config.MAX_RETRIES:
                break
            time.sleep(config.RETRY_BACKOFF[min(attempt, len(config.RETRY_BACKOFF) - 1)] + random.uniform(0, 0.5))

    raise RuntimeError(f"LLM call failed for {model}: {last_exc}")
