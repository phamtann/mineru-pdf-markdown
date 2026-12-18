"""Provider presets and model/cost configuration for LLM backends.

Provides first-class, vendor-neutral presets (DeepSeek default, Gemini, Qwen,
GLM, and generic custom OpenAI-compatible endpoints) without OpenAI/Claude bias.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from mineru_md.logging_utils import log_warn

DEFAULT_PROVIDER = "deepseek"
MAX_WORKERS = 64

VALID_THINKING_LEVELS: Tuple[str, ...] = ("minimal", "low", "medium", "high")


@dataclass(frozen=True)
class ProviderPreset:
    """Static configuration and cost estimates for an LLM provider preset."""

    name: str
    display_name: str
    default_model: str
    base_url: str
    api_key_envs: Tuple[str, ...]
    base_url_envs: Tuple[str, ...] = ()
    model_envs: Tuple[str, ...] = ()
    aliases: Tuple[str, ...] = ()
    model_aliases: Tuple[Tuple[str, str], ...] = ()
    default_temperature: float = 0.2
    default_workers: int = 8
    max_output_tokens: int = 65536
    model_max_output_tokens: Tuple[Tuple[str, int], ...] = ()
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    model_costs_per_1m: Tuple[Tuple[str, float, float], ...] = ()
    supports_thinking_level: bool = False
    default_thinking_level: Optional[str] = None
    thinking_levels: Tuple[str, ...] = ()
    notes: str = ""

    def resolve_api_key(
        self,
        override: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> str:
        """Resolve API key with precedence: explicit override > preset env vars."""
        if override and override.strip():
            return override.strip()
        source = os.environ if env is None else env
        for var in self.api_key_envs:
            val = source.get(var, "").strip()
            if val:
                return val
        return ""

    def resolve_base_url(
        self,
        override: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> str:
        """Resolve API base URL with precedence: override > env vars > preset default."""
        if override and override.strip():
            return override.strip().rstrip("/")
        source = os.environ if env is None else env
        for var in self.base_url_envs:
            val = source.get(var, "").strip()
            if val:
                return val.rstrip("/")
        return self.base_url.rstrip("/")

    def normalize_model(self, model_id: str) -> str:
        """Map legacy/display model aliases to the live API model ID if configured."""
        cleaned = model_id.strip()
        if not cleaned or not self.model_aliases:
            return cleaned
        low = cleaned.lower()
        for alias, target in self.model_aliases:
            if low == alias.lower():
                return target
        return cleaned

    def resolve_model(
        self,
        override: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> str:
        """Resolve model ID with precedence: override > env vars > preset default."""
        if override and override.strip():
            return self.normalize_model(override)
        source = os.environ if env is None else env
        for var in self.model_envs:
            val = source.get(var, "").strip()
            if val:
                return self.normalize_model(val)
        return self.default_model

    def resolve_thinking_level(
        self,
        override: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve thinking_level if supported by this provider."""
        if not self.supports_thinking_level:
            return None
        if override is not None:
            level = override.strip().lower()
            if not level or level == "none":
                return None
            if self.thinking_levels and level not in self.thinking_levels:
                allowed = ", ".join(self.thinking_levels)
                raise ValueError(
                    f"Invalid thinking_level {override!r} for provider {self.name!r}. "
                    f"Expected one of: {allowed}"
                )
            return level
        return self.default_thinking_level

    def default_max_tokens_for(self, model_id: str) -> Optional[int]:
        """Return safe default max_tokens for ``model_id`` based on preset/model caps."""
        if self.max_output_tokens <= 0:
            return None
        low = (model_id or "").strip().lower()
        for prefix, cap in self.model_max_output_tokens:
            if low == prefix.lower():
                return cap
        return self.max_output_tokens

    def estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        model: Optional[str] = None,
    ) -> float:
        """Estimate USD cost for given input and output token counts (model-aware when configured)."""
        in_rate = self.input_cost_per_1m
        out_rate = self.output_cost_per_1m
        if model and self.model_costs_per_1m:
            norm = self.normalize_model(model).lower()
            for m_id, m_in, m_out in self.model_costs_per_1m:
                if norm == m_id.lower():
                    in_rate = m_in
                    out_rate = m_out
                    break
        in_cost = (max(0, input_tokens) / 1_000_000.0) * in_rate
        out_cost = (max(0, output_tokens) / 1_000_000.0) * out_rate
        return in_cost + out_cost


@dataclass(frozen=True)
class ResolvedProviderConfig:
    """Fully resolved runtime settings ready to instantiate an LLMClient."""

    preset: ProviderPreset
    provider: str
    api_key: str
    base_url: str
    model: str
    temperature: float
    workers: int
    max_tokens: Optional[int]
    thinking_level: Optional[str]


PROVIDER_PRESETS: Dict[str, ProviderPreset] = {
    "deepseek": ProviderPreset(
        name="deepseek",
        display_name="DeepSeek",
        default_model="deepseek-flash",
        base_url="https://api.deepseek.com/v1",
        api_key_envs=("DEEPSEEK_API_KEY",),
        base_url_envs=("DEEPSEEK_BASE_URL",),
        model_envs=("DEEPSEEK_MODEL",),
        aliases=("deepseek-chat", "deepseek-v4.1-flash-1214", "deepseek-v4-pro"),
        model_aliases=(("deepseek-v4.1-flash-1214", "deepseek-flash"),),
        default_temperature=0.2,
        default_workers=8,
        max_output_tokens=65536,
        model_max_output_tokens=(("deepseek-chat", 8192),),
        input_cost_per_1m=0.30,
        output_cost_per_1m=1.20,
        model_costs_per_1m=(
            ("deepseek-chat", 0.27, 1.10),
            ("deepseek-v4-pro", 0.55, 2.19),
        ),
        notes=(
            "Default translation provider (DeepSeek-V4.1-Flash live model ID 'deepseek-flash'; "
            "also accepts 'deepseek-chat' and 'deepseek-v4-pro', and normalizes legacy "
            "'deepseek-v4.1-flash-1214' -> 'deepseek-flash')."
        ),
    ),
    "gemini": ProviderPreset(
        name="gemini",
        display_name="Google Gemini",
        default_model="gemini-4-hydrogen",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        base_url_envs=("GEMINI_BASE_URL",),
        model_envs=("GEMINI_MODEL",),
        default_temperature=0.2,
        default_workers=8,
        max_output_tokens=65536,
        input_cost_per_1m=1.50,
        output_cost_per_1m=7.50,
        supports_thinking_level=True,
        default_thinking_level="low",
        thinking_levels=VALID_THINKING_LEVELS,
        notes="OpenAI-compatible Gemini endpoint with thinking_level control (default: low for translation).",
    ),
    "gemini-lite": ProviderPreset(
        name="gemini-lite",
        display_name="Google Gemini Lite",
        default_model="gemini-3.1-flash-lite",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        base_url_envs=("GEMINI_BASE_URL",),
        model_envs=("GEMINI_LITE_MODEL", "GEMINI_MODEL"),
        default_temperature=0.2,
        default_workers=10,
        max_output_tokens=65536,
        input_cost_per_1m=0.20,
        output_cost_per_1m=1.00,
        supports_thinking_level=True,
        default_thinking_level="low",
        thinking_levels=VALID_THINKING_LEVELS,
        notes="High-throughput budget Gemini tier with thinking_level control.",
    ),
    "qwen": ProviderPreset(
        name="qwen",
        display_name="Alibaba Qwen (DashScope)",
        default_model="qwen3.8-flash",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        api_key_envs=("QWEN_API_KEY", "DASHSCOPE_API_KEY"),
        base_url_envs=("QWEN_BASE_URL", "DASHSCOPE_BASE_URL"),
        model_envs=("QWEN_MODEL", "DASHSCOPE_MODEL"),
        default_temperature=0.2,
        default_workers=8,
        max_output_tokens=32768,
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.35,
        notes="Low-cost multilingual technical translation via DashScope OpenAI-compatible API.",
    ),
    "glm": ProviderPreset(
        name="glm",
        display_name="Zhipu GLM (BigModel)",
        default_model="glm-5.3-flash",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        api_key_envs=("GLM_API_KEY", "ZHIPU_API_KEY"),
        base_url_envs=("GLM_BASE_URL", "ZHIPU_BASE_URL"),
        model_envs=("GLM_MODEL", "ZHIPU_MODEL"),
        default_temperature=0.2,
        default_workers=8,
        max_output_tokens=32768,
        input_cost_per_1m=0.11,
        output_cost_per_1m=0.45,
        notes="Fast OpenAI-compatible endpoint via Zhipu BigModel.",
    ),
    "custom": ProviderPreset(
        name="custom",
        display_name="Custom OpenAI-Compatible",
        default_model="",
        base_url="",
        api_key_envs=("LLM_API_KEY", "OPENAI_API_KEY"),
        base_url_envs=("LLM_BASE_URL", "OPENAI_BASE_URL"),
        model_envs=("LLM_MODEL", "OPENAI_MODEL"),
        default_temperature=0.2,
        default_workers=6,
        max_output_tokens=16384,
        input_cost_per_1m=0.0,
        output_cost_per_1m=0.0,
        notes="Generic OpenAI-compatible provider reading LLM_* (with legacy OPENAI_* fallback).",
    ),
}


def register_provider_preset(preset: ProviderPreset) -> ProviderPreset:
    """Register or override a ``ProviderPreset`` dynamically in ``PROVIDER_PRESETS``."""
    if not isinstance(preset, ProviderPreset):
        raise TypeError(f"Expected ProviderPreset, got {type(preset).__name__}")
    key = (preset.name or "").strip().lower()
    if not key:
        raise ValueError("ProviderPreset.name must be a non-empty string.")
    PROVIDER_PRESETS[key] = preset
    return preset


def list_provider_presets() -> List[ProviderPreset]:
    """Return all currently registered ``ProviderPreset`` definitions."""
    return list(PROVIDER_PRESETS.values())


def get_preset(name: Optional[str] = None) -> ProviderPreset:
    """Return a ProviderPreset by name or alias (case-insensitive); defaults to deepseek."""
    key = (name or DEFAULT_PROVIDER).strip().lower()
    if key in PROVIDER_PRESETS:
        return PROVIDER_PRESETS[key]
    for preset in PROVIDER_PRESETS.values():
        if any(key == alias.lower() for alias in preset.aliases):
            return preset
    available = ", ".join(PROVIDER_PRESETS.keys())
    raise ValueError(f"Unknown LLM provider preset {name!r}. Available presets: {available}")


def estimate_provider_cost(
    provider: Optional[str],
    input_tokens: int,
    output_tokens: int,
    *,
    model: Optional[str] = None,
) -> float:
    """Estimate USD cost using the actual provider preset and optional per-model rates."""
    if not provider:
        return 0.0
    try:
        preset = get_preset(provider)
    except ValueError:
        return 0.0
    return preset.estimate_cost(input_tokens, output_tokens, model=model)


def resolve_provider_settings(
    provider: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    workers: Optional[int] = None,
    max_tokens: Optional[int] = None,
    thinking_level: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> ResolvedProviderConfig:
    """Resolve full provider configuration from explicit overrides, env vars, and preset defaults."""
    preset = get_preset(provider)
    resolved_key = preset.resolve_api_key(override=api_key, env=env)
    resolved_url = preset.resolve_base_url(override=base_url, env=env)

    # If the caller selected a provider via a model-named alias (e.g. "deepseek-chat",
    # "deepseek-v4-pro", "deepseek-v4.1-flash-1214") without an explicit model override,
    # resolve that alias as the model ID rather than silently reverting to default_model.
    effective_model_override = model
    if not (effective_model_override and effective_model_override.strip()) and provider:
        prov_key = provider.strip().lower()
        if prov_key != preset.name.lower() and any(
            prov_key == alias.lower() for alias in preset.aliases
        ):
            effective_model_override = provider.strip()

    resolved_model = preset.resolve_model(override=effective_model_override, env=env)

    resolved_temp = preset.default_temperature if temperature is None else float(temperature)
    if not math.isfinite(resolved_temp) or resolved_temp < 0.0 or resolved_temp > 2.0:
        raise ValueError(
            f"Invalid temperature {temperature!r}: expected a finite float in [0.0, 2.0]."
        )

    if workers is None:
        resolved_workers = preset.default_workers
    else:
        raw_workers = int(workers)
        if raw_workers > MAX_WORKERS:
            log_warn(
                f"Clamping workers from {raw_workers} to safety cap {MAX_WORKERS} "
                f"for provider '{preset.name}'."
            )
            resolved_workers = MAX_WORKERS
        else:
            resolved_workers = max(1, raw_workers)

    resolved_thinking = preset.resolve_thinking_level(override=thinking_level)

    model_cap = preset.default_max_tokens_for(resolved_model)
    if max_tokens is None:
        resolved_max_tokens = model_cap
    else:
        requested_max = int(max_tokens)
        if requested_max <= 0:
            raise ValueError(
                f"Invalid max_tokens {max_tokens!r}: must be a positive integer."
            )
        if model_cap is not None and requested_max > model_cap:
            log_warn(
                f"Clamping max_tokens from {requested_max} to model cap {model_cap} "
                f"for '{preset.name}/{resolved_model}'."
            )
            resolved_max_tokens = model_cap
        else:
            resolved_max_tokens = requested_max

    return ResolvedProviderConfig(
        preset=preset,
        provider=preset.name,
        api_key=resolved_key,
        base_url=resolved_url,
        model=resolved_model,
        temperature=resolved_temp,
        workers=resolved_workers,
        max_tokens=resolved_max_tokens,
        thinking_level=resolved_thinking,
    )
