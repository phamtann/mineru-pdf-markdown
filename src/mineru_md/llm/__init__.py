"""LLM transport, provider presets, and thread-safe checkpointing."""

from .checkpoint import CheckpointStore, build_salt, compute_chunk_key
from .client import (
    ChatResponse,
    LLMAuthError,
    LLMClient,
    LLMError,
    LLMRateLimitError,
    TokenBucketRateLimiter,
)
from .presets import (
    DEFAULT_PROVIDER,
    PROVIDER_PRESETS,
    VALID_THINKING_LEVELS,
    ProviderPreset,
    ResolvedProviderConfig,
    get_preset,
    list_presets,
    resolve_provider_settings,
)

__all__ = [
    "ChatResponse",
    "CheckpointStore",
    "DEFAULT_PROVIDER",
    "LLMAuthError",
    "LLMClient",
    "LLMError",
    "LLMRateLimitError",
    "PROVIDER_PRESETS",
    "ProviderPreset",
    "ResolvedProviderConfig",
    "TokenBucketRateLimiter",
    "VALID_THINKING_LEVELS",
    "build_salt",
    "compute_chunk_key",
    "get_preset",
    "list_presets",
    "resolve_provider_settings",
]
