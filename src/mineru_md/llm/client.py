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
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional

import httpx

from mineru_md.logging_utils import log_warn

from .presets import DEFAULT_PROVIDER, resolve_provider_settings

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
AUTH_ERROR_STATUS_CODES = frozenset({401, 403})


class LLMError(RuntimeError):
    """Base exception raised by LLMClient on unrecoverable API/network failures."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMAuthError(LLMError):
    """Raised on missing/invalid API credentials (HTTP 401/403 or empty API key)."""


class LLMRateLimitError(LLMError):
    """Raised when retries are exhausted due to HTTP 429 rate limiting."""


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
    ) -> None:
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.rpm = int(rpm)
        self._rate = self.rpm / 60.0  # tokens per second
        self._capacity = float(max(1, min(self.rpm, 10)))
        self._tokens = self._capacity
        self._clock = clock
        self._sleep = sleep_fn
        self._last = self._clock()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Acquire one request token, sleeping outside the lock if needed.

        Returns the total seconds waited.
        """
        waited = 0.0
        while True:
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
            self._sleep(wait_time)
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

        self.api_key = api_key
        self.model = model.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.provider = provider
        self.temperature = float(temperature)
        self.max_tokens = max_tokens if (max_tokens is not None and max_tokens > 0) else None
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

        self._rate_limiter: Optional[TokenBucketRateLimiter] = (
            TokenBucketRateLimiter(self.rpm, sleep_fn=self._sleep) if self.rpm else None
        )

        # Per-thread httpx.Client isolation + tracking list for clean close().
        self._local = threading.local()
        self._clients_lock = threading.Lock()
        self._clients: List[httpx.Client] = []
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
        return cls(
            api_key=cfg.api_key,
            model=cfg.model,
            base_url=cfg.base_url,
            provider=cfg.provider,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            thinking_level=cfg.thinking_level,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
            max_retries=max_retries,
            rpm=rpm,
            extra_headers=extra_headers,
            extra_body=extra_body,
            allow_empty_key=allow_empty_key,
            transport=transport,
            sleep_fn=sleep_fn,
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
            kwargs["transport"] = self._transport

        client = httpx.Client(**kwargs)
        with self._clients_lock:
            if self._closed:
                client.close()
                raise LLMError("LLMClient has been closed.")
            self._clients.append(client)
        self._local.client = client
        return client

    def close(self) -> None:
        """Close all thread-local httpx.Client instances created by this client."""
        with self._clients_lock:
            self._closed = True
            clients = list(self._clients)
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

        # Cleanly attach thinking_level / reasoning_effort only when configured.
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
        if effective_effort:
            body["reasoning_effort"] = str(effective_effort).strip().lower()

        if self._extra_body:
            body.update(self._extra_body)
        if extra_body:
            body.update(extra_body)

        return body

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

    def _wait_for_cooldown(self) -> None:
        """Pause if another worker thread recently triggered an HTTP 429 cooldown."""
        tid = threading.get_ident()
        with self._cooldown_lock:
            if self._cooldown_owner == tid:
                return
            remaining = self._cooldown_until - time.monotonic()
        if remaining > 0.0:
            self._sleep(remaining)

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
    ) -> ChatResponse:
        """Execute a Chat Completions request and return a structured `ChatResponse`."""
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
            self._wait_for_cooldown()

            if self._rate_limiter is not None:
                self._rate_limiter.acquire()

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
                    self._sleep(delay)
                    continue
                raise LLMError(f"LLM request failed after {attempts} attempts: {last_err}") from exc

            last_status = resp.status_code

            if resp.status_code == 200:
                try:
                    data = resp.json()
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
                        self._sleep(delay)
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
                if attempt < attempts:
                    delay = self._compute_retry_delay(attempt, retry_after=retry_after)
                    if resp.status_code == 429:
                        self._record_cooldown(delay)
                    log_warn(
                        f"LLM HTTP {resp.status_code} ({self.provider}/{self.model}, attempt {attempt}/{attempts}) — "
                        f"retrying in {delay:.1f}s..."
                    )
                    self._sleep(delay)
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
        ).text
