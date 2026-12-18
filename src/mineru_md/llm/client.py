"""Thread-safe OpenAI-compatible HTTP LLM client powered by per-thread httpx.Client.

Features:
- Strict thread safety via `threading.local()` `httpx.Client` instances (no shared
  mutable session across threads).
- Adaptive retry on HTTP 408/429/500/502/503/504 and transient network/timeout errors
  with exponential backoff + jitter and `Retry-After` header support.
- Optional thread-safe token-bucket RPM rate limiter (`--rpm`).
- Clean support for `thinking_level` / `reasoning_effort` (omitted when None).
- Structured `ChatResponse` with token usage and `finish_reason`.
"""

from __future__ import annotations

import email.utils
import math
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import httpx

from mineru_md.logging_utils import log_warn

from .presets import DEFAULT_PROVIDER, resolve_provider_settings

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
AUTH_ERROR_STATUS_CODES = frozenset({401, 403})
_CONTEXT_LEN_ERROR_CODES = frozenset(
    {
        "context_length_exceeded",
        "string_above_max_length",
        "max_tokens_exceeded",
        "prompt_too_long",
    }
)
_CONTEXT_LEN_MSG_RE = re.compile(
    r"context[_\s-]*length|maximum\s+context|max(?:imum)?\s+(?:input\s+|prompt\s+)?tokens?"
    r"|prompt\s+is\s+too\s+long|input\s+(?:is\s+)?too\s+long"
    r"|exceeds?\s+(?:the\s+)?(?:model|context|token|max)\s*(?:length|limit|window)"
    r"|request\s+too\s+large|too\s+many\s+tokens",
    re.IGNORECASE,
)
_AUTH_ERROR_CODES = frozenset(
    {
        "invalid_api_key",
        "authentication_error",
        "unauthorized",
        "permission_denied",
        "invalid_request_auth",
    }
)
_RATE_LIMIT_ERROR_CODES = frozenset(
    {"rate_limit_exceeded", "rate_limit_error", "too_many_requests", "resource_exhausted"}
)


class LLMError(RuntimeError):
    """Base exception raised by LLMClient on unrecoverable API/network failures."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMAuthError(LLMError):
    """Raised on missing/invalid API credentials (HTTP 401/403 or empty API key)."""


class LLMRateLimitError(LLMError):
    """Raised when retries are exhausted due to HTTP 429 rate limiting."""


class LLMContextLengthError(LLMError):
    """Raised when the request exceeds the model's context window (splittable error)."""


class LLMCancelledError(LLMError):
    """Raised when an in-flight or retrying LLM operation is cancelled via cancel_event."""


class LLMBudgetExceededError(LLMError):
    """Raised when a configured max_cost_usd or max_calls circuit breaker is tripped."""


class _NonClosingTransport(httpx.BaseTransport):
    """Proxy wrapping a caller-supplied transport so per-thread Client.close() never closes it."""

    def __init__(self, wrapped: httpx.BaseTransport) -> None:
        self._wrapped = wrapped

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._wrapped.handle_request(request)

    def close(self) -> None:
        # Caller owns the injected transport lifecycle; do not close it N times.
        return None


def _is_context_length_error(message: str, error_code: str = "") -> bool:
    code = (error_code or "").strip().lower()
    if code in _CONTEXT_LEN_ERROR_CODES:
        return True
    return bool(_CONTEXT_LEN_MSG_RE.search(message or ""))


def _parse_error_object(err_obj: Any) -> Tuple[Optional[int], str, str]:
    """Extract (numeric_status, error_code_or_type, message) from OpenAI-compat error JSON."""
    if isinstance(err_obj, Mapping):
        raw_code = err_obj.get("code")
        raw_status = err_obj.get("status")
        raw_type = str(err_obj.get("type") or "").strip()
        msg = str(err_obj.get("message") or err_obj)
        numeric: Optional[int] = None
        for cand in (raw_code, raw_status):
            if isinstance(cand, int):
                numeric = cand
                break
            if isinstance(cand, str) and cand.strip().isdigit():
                numeric = int(cand.strip())
                break
        code_str = str(raw_code or raw_type or "").strip().lower()
        return numeric, code_str, msg
    return None, "", str(err_obj)


@dataclass(frozen=True)
class ChatResponse:
    """Structured result from a single Chat Completions request."""

    text: str
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    raw: Optional[Dict[str, Any]] = field(default=None, repr=False, compare=False)


class TokenBucketRateLimiter:
    """Thread-safe token-bucket rate limiter enforcing a requests-per-minute cap."""

    def __init__(
        self,
        rpm: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.rpm = int(rpm)
        self._rate = self.rpm / 60.0  # tokens per second
        self._capacity = float(max(1, min(self.rpm, 10)))
        self._tokens = self._capacity
        self._clock = clock
        self._sleep = sleep_fn
        self._cancel_event = cancel_event
        self._last = self._clock()
        self._lock = threading.Lock()

    def acquire(self, cancel_event: Optional[threading.Event] = None) -> float:
        """Acquire one request token, sleeping outside the lock if needed.

        Returns the total seconds waited. Raises ``LLMCancelledError`` promptly
        if ``cancel_event`` is set.
        """
        ev = cancel_event or self._cancel_event
        waited = 0.0
        while True:
            if ev is not None and ev.is_set():
                raise LLMCancelledError("Rate limiter wait cancelled.")
            with self._lock:
                now = self._clock()
                elapsed = max(0.0, now - self._last)
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return waited
                deficit = 1.0 - self._tokens
                wait_time = deficit / self._rate
            if ev is not None and self._sleep is time.sleep:
                if ev.wait(timeout=wait_time):
                    raise LLMCancelledError("Rate limiter wait cancelled.")
            else:
                self._sleep(wait_time)
                if ev is not None and ev.is_set():
                    raise LLMCancelledError("Rate limiter wait cancelled.")
            waited += wait_time


def _parse_retry_after(header_value: Optional[str]) -> Optional[float]:
    """Parse HTTP `Retry-After` header (delta seconds or HTTP-date) into seconds."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def _extract_message_text(message: Mapping[str, Any]) -> str:
    """Extract string content from OpenAI-compatible choice.message object."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return ""


class LLMClient:
    """Thread-safe OpenAI-compatible Chat Completions client.

    Each worker thread lazily initializes its own `httpx.Client` stored in
    `threading.local()`, avoiding concurrent mutation of shared sessions.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        *,
        provider: str = "custom",
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        thinking_level: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout: float = 300.0,
        max_retries: int = 5,
        base_backoff: float = 1.5,
        max_backoff: float = 60.0,
        rpm: Optional[int] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        allow_empty_key: bool = False,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        if not api_key and not allow_empty_key:
            raise LLMAuthError(
                f"Missing API key for provider '{provider}'. "
                "Set the provider API key environment variable or pass --api-key."
            )
        if not base_url or not base_url.strip():
            raise LLMError(
                f"Missing base_url for provider '{provider}'. "
                "Set LLM_BASE_URL or pass --base-url."
            )
        if not model or not model.strip():
            raise LLMError(
                f"Missing model for provider '{provider}'. "
                "Set LLM_MODEL or pass --model."
            )

        temp_val = float(temperature)
        if not math.isfinite(temp_val) or temp_val < 0.0 or temp_val > 2.0:
            raise ValueError(
                f"Invalid temperature {temperature!r}: expected a finite float in [0.0, 2.0]."
            )

        if max_tokens is not None:
            mt_val = int(max_tokens)
            if mt_val <= 0:
                raise ValueError(
                    f"Invalid max_tokens {max_tokens!r}: must be a positive integer."
                )
            resolved_max_tokens: Optional[int] = mt_val
        else:
            resolved_max_tokens = None

        self.api_key = api_key
        self.model = model.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.provider = provider
        self.temperature = temp_val
        self.max_tokens = resolved_max_tokens
        self.thinking_level = thinking_level
        self.reasoning_effort = reasoning_effort
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.base_backoff = float(base_backoff)
        self.max_backoff = float(max_backoff)
        self.rpm = rpm if (rpm is not None and rpm > 0) else None
        self._extra_headers: Dict[str, str] = dict(extra_headers) if extra_headers else {}
        self._extra_body: Dict[str, Any] = dict(extra_body) if extra_body else {}
        self._transport = transport
        self._sleep = sleep_fn
        self._cancel_event = cancel_event

        self._rate_limiter: Optional[TokenBucketRateLimiter] = (
            TokenBucketRateLimiter(self.rpm, sleep_fn=self._sleep, cancel_event=cancel_event)
            if self.rpm
            else None
        )

        # Per-thread httpx.Client isolation + tracking list for dead-thread pruning & clean close().
        self._local = threading.local()
        self._clients_lock = threading.Lock()
        self._clients: List[Tuple[threading.Thread, httpx.Client]] = []
        self._closed = False

        # Cross-thread 429 cooldown coordination to prevent thundering-herd retries.
        self._cooldown_lock = threading.Lock()
        self._cooldown_until: float = 0.0
        self._cooldown_owner: int = 0

        # Thread-safe cumulative usage counters.
        self._usage_lock = threading.Lock()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_requests = 0

    @classmethod
    def from_preset(
        cls,
        provider: Optional[str] = DEFAULT_PROVIDER,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        thinking_level: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout: float = 300.0,
        max_retries: int = 5,
        rpm: Optional[int] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        allow_empty_key: bool = False,
        env: Optional[Mapping[str, str]] = None,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        cancel_event: Optional[threading.Event] = None,
    ) -> "LLMClient":
        """Construct an LLMClient using a registered ProviderPreset and env fallbacks."""
        cfg = resolve_provider_settings(
            provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking_level=thinking_level,
            env=env,
        )
        # Gate reasoning_effort via preset.supports_thinking_level so it never leaks to DeepSeek/Qwen/GLM.
        resolved_effort: Optional[str] = None
        if cfg.preset.supports_thinking_level and reasoning_effort is not None:
            resolved_effort = cfg.preset.resolve_thinking_level(override=reasoning_effort)
        return cls(
            api_key=cfg.api_key,
            model=cfg.model,
            base_url=cfg.base_url,
            provider=cfg.provider,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            thinking_level=cfg.thinking_level,
            reasoning_effort=resolved_effort,
            timeout=timeout,
            max_retries=max_retries,
            rpm=rpm,
            extra_headers=extra_headers,
            extra_body=extra_body,
            allow_empty_key=allow_empty_key,
            transport=transport,
            sleep_fn=sleep_fn,
            cancel_event=cancel_event,
        )

    def _get_thread_client(self) -> httpx.Client:
        """Return the `httpx.Client` dedicated to the current thread."""
        if self._closed:
            raise LLMError("LLMClient has been closed.")
        client: Optional[httpx.Client] = getattr(self._local, "client", None)
        if client is not None and not client.is_closed:
            return client

        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self._extra_headers)

        kwargs: Dict[str, Any] = {
            "headers": headers,
            "timeout": httpx.Timeout(self.timeout, connect=min(30.0, self.timeout)),
        }
        if self._transport is not None:
            # Wrap injected shared transport so per-thread Client.close() never closes it N times.
            kwargs["transport"] = _NonClosingTransport(self._transport)

        client = httpx.Client(**kwargs)
        stale_clients: List[httpx.Client] = []
        current_thread = threading.current_thread()
        with self._clients_lock:
            if self._closed:
                client.close()
                raise LLMError("LLMClient has been closed.")
            # Prune clients belonging to exited threads so sockets do not accumulate.
            alive: List[Tuple[threading.Thread, httpx.Client]] = []
            for th, cl in self._clients:
                if th.is_alive():
                    alive.append((th, cl))
                else:
                    stale_clients.append(cl)
            alive.append((current_thread, client))
            self._clients = alive
        for stale in stale_clients:
            try:
                stale.close()
            except Exception:
                pass
        self._local.client = client
        return client

    def close(self) -> None:
        """Close all thread-local httpx.Client instances created by this client."""
        with self._clients_lock:
            self._closed = True
            clients = [cl for _, cl in self._clients]
            self._clients.clear()
        for c in clients:
            try:
                c.close()
            except Exception:
                pass

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def usage_snapshot(self) -> Dict[str, int]:
        """Return a thread-safe snapshot of cumulative token and request usage."""
        with self._usage_lock:
            return {
                "requests": self.total_requests,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
            }

    def _build_payload(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        thinking_level: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build OpenAI-compatible Chat Completions request body."""
        temp = self.temperature if temperature is None else float(temperature)
        tok_limit = self.max_tokens if max_tokens is None else max_tokens

        body: Dict[str, Any] = {
            "model": self.model,
            "temperature": temp,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if tok_limit is not None and tok_limit > 0:
            body["max_tokens"] = int(tok_limit)

        # Cleanly attach thinking_level / reasoning_effort only when configured (never send "none").
        effective_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else (
                thinking_level
                if thinking_level is not None
                else (
                    self.reasoning_effort
                    if self.reasoning_effort is not None
                    else self.thinking_level
                )
            )
        )
        if effective_effort is not None:
            norm_effort = str(effective_effort).strip().lower()
            if norm_effort and norm_effort != "none":
                body["reasoning_effort"] = norm_effort

        if self._extra_body:
            body.update(self._extra_body)
        if extra_body:
            body.update(extra_body)

        return body

    def _sleep_interruptible(
        self,
        seconds: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Sleep for `seconds` while waking promptly if `cancel_event` is signaled."""
        ev = cancel_event or self._cancel_event
        if ev is not None and ev.is_set():
            raise LLMCancelledError("LLM request cancelled.")
        if seconds <= 0.0:
            return
        if ev is not None and self._sleep is time.sleep:
            if ev.wait(timeout=seconds):
                raise LLMCancelledError("LLM request cancelled.")
        else:
            self._sleep(seconds)
            if ev is not None and ev.is_set():
                raise LLMCancelledError("LLM request cancelled.")

    def _compute_retry_delay(
        self,
        attempt: int,
        retry_after: Optional[float] = None,
    ) -> float:
        """Compute backoff delay in seconds, honoring Retry-After when present."""
        if retry_after is not None:
            return min(max(0.0, retry_after), self.max_backoff * 2.0)
        exp = min(self.max_backoff, self.base_backoff * (2 ** (attempt - 1)))
        jitter = random.uniform(0.0, min(1.0, exp * 0.25))
        return exp + jitter

    def _wait_for_cooldown(
        self,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Pause with jitter if another worker recently triggered an HTTP 429 cooldown."""
        tid = threading.get_ident()
        while True:
            ev = cancel_event or self._cancel_event
            if ev is not None and ev.is_set():
                raise LLMCancelledError("LLM request cancelled during cooldown.")
            with self._cooldown_lock:
                if self._cooldown_owner == tid:
                    return
                remaining = self._cooldown_until - time.monotonic()
            if remaining <= 0.0:
                return
            jitter = random.uniform(0.0, min(0.5, remaining * 0.2))
            self._sleep_interruptible(remaining + jitter, cancel_event)

    def _record_cooldown(self, delay: float) -> None:
        if delay <= 0.0:
            return
        tid = threading.get_ident()
        until = time.monotonic() + delay
        with self._cooldown_lock:
            if until > self._cooldown_until:
                self._cooldown_until = until
                self._cooldown_owner = tid

    def _clear_cooldown_if_owner(self) -> None:
        tid = threading.get_ident()
        with self._cooldown_lock:
            if self._cooldown_owner == tid:
                self._cooldown_until = 0.0
                self._cooldown_owner = 0

    def chat_response(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        thinking_level: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        max_retries: Optional[int] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> ChatResponse:
        """Execute a Chat Completions request and return a structured `ChatResponse`."""
        ev = cancel_event or self._cancel_event
        if ev is not None and ev.is_set():
            raise LLMCancelledError("LLM request cancelled.")

        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        payload = self._build_payload(
            system,
            user,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking_level=thinking_level,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
        )
        attempts = max(1, self.max_retries if max_retries is None else int(max_retries))
        last_err: str = "unknown error"
        last_status: Optional[int] = None

        for attempt in range(1, attempts + 1):
            if ev is not None and ev.is_set():
                raise LLMCancelledError("LLM request cancelled.")

            self._wait_for_cooldown(cancel_event=ev)

            if self._rate_limiter is not None:
                self._rate_limiter.acquire(cancel_event=ev)

            client = self._get_thread_client()
            retry_after: Optional[float] = None
            try:
                resp = client.post(url, json=payload)
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                httpx.TransportError,
            ) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                last_status = None
                if attempt < attempts:
                    delay = self._compute_retry_delay(attempt)
                    log_warn(
                        f"LLM network error ({self.provider}/{self.model}, attempt {attempt}/{attempts}): "
                        f"{last_err} — retrying in {delay:.1f}s..."
                    )
                    self._sleep_interruptible(delay, cancel_event=ev)
                    continue
                raise LLMError(f"LLM request failed after {attempts} attempts: {last_err}") from exc

            last_status = resp.status_code

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError as exc:
                    last_err = f"Malformed JSON response: {exc}"
                    if attempt < attempts:
                        delay = self._compute_retry_delay(attempt)
                        log_warn(
                            f"LLM malformed response ({self.provider}/{self.model}, attempt {attempt}/{attempts}): "
                            f"{exc} — retrying in {delay:.1f}s..."
                        )
                        self._sleep_interruptible(delay, cancel_event=ev)
                        continue
                    raise LLMError(last_err, status_code=200) from exc

                # Classify OpenAI-compatible HTTP 200 error payloads immediately (e.g. {"error": {"code": 401}}).
                if isinstance(data, Mapping) and data.get("error") and not data.get("choices"):
                    err_num, err_code, err_msg = _parse_error_object(data["error"])
                    last_err = f"API error payload ({err_code or err_num or 'error'}): {err_msg[:300]}"
                    if err_num in AUTH_ERROR_STATUS_CODES or err_code in _AUTH_ERROR_CODES:
                        raise LLMAuthError(
                            f"Authentication failed for provider '{self.provider}' ({last_err})",
                            status_code=err_num or 401,
                        )
                    if _is_context_length_error(err_msg, err_code):
                        raise LLMContextLengthError(
                            f"Context length exceeded for '{self.provider}/{self.model}': {err_msg[:300]}",
                            status_code=err_num or 400,
                        )
                    if err_num == 429 or err_code in _RATE_LIMIT_ERROR_CODES:
                        delay = self._compute_retry_delay(attempt)
                        self._record_cooldown(delay)
                        if attempt < attempts:
                            log_warn(
                                f"LLM HTTP 200 rate-limit payload ({self.provider}/{self.model}, "
                                f"attempt {attempt}/{attempts}) — retrying in {delay:.1f}s..."
                            )
                            self._sleep_interruptible(delay, cancel_event=ev)
                            self._clear_cooldown_if_owner()
                            continue
                        raise LLMRateLimitError(
                            f"Rate limit exceeded after {attempts} attempts: {last_err}",
                            status_code=429,
                        )
                    if err_num in RETRYABLE_STATUS_CODES or err_code in ("server_error", "overloaded"):
                        if attempt < attempts:
                            delay = self._compute_retry_delay(attempt)
                            log_warn(
                                f"LLM HTTP 200 transient error ({self.provider}/{self.model}, "
                                f"attempt {attempt}/{attempts}): {last_err} — retrying in {delay:.1f}s..."
                            )
                            self._sleep_interruptible(delay, cancel_event=ev)
                            continue
                        raise LLMError(
                            f"LLM request failed after {attempts} attempts: {last_err}",
                            status_code=err_num or 500,
                        )
                    raise LLMError(
                        f"LLM API returned error payload: {last_err}",
                        status_code=err_num or 200,
                    )

                try:
                    if not isinstance(data, Mapping):
                        raise ValueError(f"Expected JSON object, got {type(data).__name__}")
                    choices = data.get("choices") or []
                    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                        raise ValueError("Missing 'choices' in LLM response JSON")
                    choice = choices[0]
                    message = choice.get("message") or {}
                    if not isinstance(message, Mapping):
                        raise ValueError("Invalid 'message' object in LLM response JSON")
                    text = _extract_message_text(message)
                    finish_reason = choice.get("finish_reason")
                    usage = data.get("usage") or {}
                    if not isinstance(usage, Mapping):
                        usage = {}
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or 0)
                    resp_model = str(data.get("model") or self.model)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    last_err = f"Malformed JSON response: {exc}"
                    if attempt < attempts:
                        delay = self._compute_retry_delay(attempt)
                        log_warn(
                            f"LLM malformed response ({self.provider}/{self.model}, attempt {attempt}/{attempts}): "
                            f"{exc} — retrying in {delay:.1f}s..."
                        )
                        self._sleep_interruptible(delay, cancel_event=ev)
                        continue
                    raise LLMError(last_err, status_code=200) from exc

                with self._usage_lock:
                    self.total_requests += 1
                    self.total_prompt_tokens += prompt_tokens
                    self.total_completion_tokens += completion_tokens

                return ChatResponse(
                    text=text,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    model=resp_model,
                    raw=dict(data),
                )

            body_preview = resp.text[:300]
            last_err = f"HTTP {resp.status_code}: {body_preview}"

            if resp.status_code in AUTH_ERROR_STATUS_CODES:
                raise LLMAuthError(
                    f"Authentication failed for provider '{self.provider}' ({last_err})",
                    status_code=resp.status_code,
                )

            if resp.status_code in RETRYABLE_STATUS_CODES:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                delay = self._compute_retry_delay(attempt, retry_after=retry_after)
                if resp.status_code == 429:
                    self._record_cooldown(delay)
                if attempt < attempts:
                    log_warn(
                        f"LLM HTTP {resp.status_code} ({self.provider}/{self.model}, attempt {attempt}/{attempts}) — "
                        f"retrying in {delay:.1f}s..."
                    )
                    self._sleep_interruptible(delay, cancel_event=ev)
                    if resp.status_code == 429:
                        self._clear_cooldown_if_owner()
                    continue
                if resp.status_code == 429:
                    raise LLMRateLimitError(
                        f"Rate limit exceeded after {attempts} attempts: {last_err}",
                        status_code=429,
                    )
                raise LLMError(
                    f"LLM request failed after {attempts} attempts: {last_err}",
                    status_code=resp.status_code,
                )

            # Classify context-length errors on 400/413/422 as splittable LLMContextLengthError.
            if resp.status_code in (400, 413, 422):
                err_code = ""
                err_msg = body_preview
                try:
                    err_json = resp.json()
                    if isinstance(err_json, Mapping) and err_json.get("error"):
                        _, err_code, err_msg = _parse_error_object(err_json["error"])
                except ValueError:
                    pass
                if _is_context_length_error(err_msg, err_code) or _is_context_length_error(body_preview):
                    raise LLMContextLengthError(
                        f"Context length exceeded for '{self.provider}/{self.model}': {last_err}",
                        status_code=resp.status_code,
                    )

            # Non-retryable 4xx error.
            raise LLMError(
                f"LLM API rejected request: {last_err}",
                status_code=resp.status_code,
            )

        raise LLMError(
            f"LLM request failed after {attempts} attempts: {last_err}",
            status_code=last_status,
        )

    def chat(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        thinking_level: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        max_retries: Optional[int] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Convenience wrapper returning only the response text string."""
        return self.chat_response(
            system,
            user,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking_level=thinking_level,
            reasoning_effort=reasoning_effort,
            max_retries=max_retries,
            extra_body=extra_body,
            cancel_event=cancel_event,
        ).text
