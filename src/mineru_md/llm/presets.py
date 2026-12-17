"""Provider presets and model/cost configuration for LLM backends.

Provides first-class, vendor-neutral presets (DeepSeek default, Gemini, Qwen,
GLM, and generic custom OpenAI-compatible endpoints) without OpenAI/Claude bias.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

DEFAULT_PROVIDER = "deepseek"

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

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate USD cost for given input and output token counts."""
        in_cost = (max(0, input_tokens) / 1_000_000.0) * self.input_cost_per_1m
        out_cost = (max(0, output_tokens) / 1_000_000.0) * self.output_cost_per_1m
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


def list_presets() -> List[ProviderPreset]:
    """Return all registered provider presets in canonical display order."""
    return list(PROVIDER_PRESETS.values())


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
    resolved_model = preset.resolve_model(override=model, env=env)
    resolved_temp = preset.default_temperature if temperature is None else float(temperature)
    resolved_workers = preset.default_workers if workers is None else max(1, int(workers))
    resolved_thinking = preset.resolve_thinking_level(override=thinking_level)
    resolved_max_tokens = (
        int(max_tokens)
        if (max_tokens is not None and max_tokens > 0)
        else preset.default_max_tokens_for(resolved_model)
    )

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
