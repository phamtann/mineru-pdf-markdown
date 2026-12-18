"""Declarative Model Registry for Antigravity built-in models and external API providers.

Centralizes role-based model resolution (``translate``, ``polish``, ``audit``,
and ``api:<provider>``) so future Antigravity models or OpenAI-compatible API
providers can be swapped in ONE declarative place (``mineru-md.toml`` ``[models]``
or environment variables) with zero Python code changes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .presets import (
    DEFAULT_PROVIDER,
    VALID_THINKING_LEVELS,
    ProviderPreset,
    get_preset,
    list_provider_presets,
    register_provider_preset,
)

if TYPE_CHECKING:
    from mineru_md.config import AppConfig

DEFAULT_ANTIGRAVITY_TRANSLATE_MODEL = "gemini-4-hydrogen-medium"
DEFAULT_ANTIGRAVITY_POLISH_MODEL = "gemini-4-neon-high"
DEFAULT_ANTIGRAVITY_CONTEXT_TOKENS = 512_000
DEFAULT_ANTIGRAVITY_MAX_WORKER_CHARS = 60_000
DEFAULT_ANTIGRAVITY_MAX_CHUNK_CHARS = 20_000
DEFAULT_ANTIGRAVITY_MAX_PARALLEL_WORKERS = 4

ANTIGRAVITY_MODEL_ALIASES: Dict[str, str] = {
    "hydrogen": "gemini-4-hydrogen-medium",
    "hydrogen-medium": "gemini-4-hydrogen-medium",
    "hydrogen-high": "gemini-4-hydrogen-high",
    "hydrogen-low": "gemini-4-hydrogen-low",
    "neon": "gemini-4-neon-high",
    "neon-high": "gemini-4-neon-high",
    "carbon": "gemini-4-carbon-high",
    "carbon-high": "gemini-4-carbon-high",
}

ANTIGRAVITY_DISPLAY_NAMES: Dict[str, str] = {
    "gemini-4-hydrogen-medium": "Antigravity Gemini 4 Hydrogen (Medium)",
    "gemini-4-hydrogen-high": "Antigravity Gemini 4 Hydrogen (High)",
    "gemini-4-hydrogen-low": "Antigravity Gemini 4 Hydrogen (Low)",
    "gemini-4-neon-high": "Antigravity Gemini 4 Neon (High)",
    "gemini-4-carbon-high": "Antigravity Gemini 4 Carbon (High)",
}

_API_PROVIDER_CONTEXT_WINDOWS: Dict[str, int] = {
    "deepseek": 128_000,
    "gemini": 1_000_000,
    "gemini-lite": 1_000_000,
    "qwen": 128_000,
    "glm": 128_000,
    "custom": 128_000,
}


@dataclass(frozen=True)
class RoleModelSpec:
    """Resolved model and context-budget specification for a pipeline role."""

    role: str
    backend: str
    model_id: str
    display_name: str
    context_window_tokens: int
    max_chunk_chars: int
    max_worker_chars: int
    max_parallel_workers: int
    zero_api_cost: bool
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_antigravity_model_alias(name: str) -> str:
    """Resolve short Antigravity model aliases to canonical IDs; pass unknown future IDs verbatim."""
    cleaned = (name or "").strip()
    if not cleaned:
        return DEFAULT_ANTIGRAVITY_TRANSLATE_MODEL
    return ANTIGRAVITY_MODEL_ALIASES.get(cleaned.lower(), cleaned)


def _as_env_tuple(raw: Any, fallback: Tuple[str, ...]) -> Tuple[str, ...]:
    if raw is None:
        return fallback
    if isinstance(raw, str):
        s = raw.strip()
        return (s,) if s else fallback
    if isinstance(raw, Sequence):
        items = tuple(str(x).strip() for x in raw if str(x).strip())
        return items or fallback
    return fallback


def _as_pair_tuple(raw: Any) -> Tuple[Tuple[str, str], ...]:
    if not raw:
        return ()
    pairs: List[Tuple[str, str]] = []
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            ks, vs = str(k).strip(), str(v).strip()
            if ks and vs:
                pairs.append((ks, vs))
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
                ks, vs = str(item[0]).strip(), str(item[1]).strip()
                if ks and vs:
                    pairs.append((ks, vs))
    return tuple(pairs)


def register_custom_providers_from_config(cfg: "AppConfig") -> List[ProviderPreset]:
    """Register declarative ``[models.providers.<name>]`` entries from ``AppConfig`` into presets."""
    registered: List[ProviderPreset] = []
    custom_map = getattr(cfg.models, "custom_providers", None)
    if not isinstance(custom_map, Mapping):
        return registered

    for raw_name, raw_spec in custom_map.items():
        if not isinstance(raw_spec, Mapping):
            continue
        prov_name = str(raw_name).strip().lower()
        if not prov_name:
            continue
        env_prefix = "".join(ch if ch.isalnum() else "_" for ch in prov_name.upper()).strip("_") or "CUSTOM"

        api_key_envs = _as_env_tuple(
            raw_spec.get("api_key_envs") if "api_key_envs" in raw_spec else raw_spec.get("api_key_env"),
            (f"{env_prefix}_API_KEY", "LLM_API_KEY"),
        )
        base_url_envs = _as_env_tuple(
            raw_spec.get("base_url_envs") if "base_url_envs" in raw_spec else raw_spec.get("base_url_env"),
            (f"{env_prefix}_BASE_URL",),
        )
        model_envs = _as_env_tuple(
            raw_spec.get("model_envs") if "model_envs" in raw_spec else raw_spec.get("model_env"),
            (f"{env_prefix}_MODEL",),
        )
        aliases = _as_env_tuple(raw_spec.get("aliases"), ())
        model_aliases = _as_pair_tuple(raw_spec.get("model_aliases"))

        supports_thinking = bool(raw_spec.get("supports_thinking_level", False))
        default_thinking = raw_spec.get("default_thinking_level")
        if default_thinking is not None:
            default_thinking = str(default_thinking).strip().lower() or None
        thinking_levels = _as_env_tuple(
            raw_spec.get("thinking_levels"),
            VALID_THINKING_LEVELS if supports_thinking else (),
        )

        preset = ProviderPreset(
            name=prov_name,
            display_name=str(raw_spec.get("display_name") or prov_name),
            default_model=str(raw_spec.get("default_model") or raw_spec.get("model") or "").strip(),
            base_url=str(raw_spec.get("base_url") or "").strip().rstrip("/"),
            api_key_envs=api_key_envs,
            base_url_envs=base_url_envs,
            model_envs=model_envs,
            aliases=aliases,
            model_aliases=model_aliases,
            default_temperature=float(raw_spec.get("default_temperature", raw_spec.get("temperature", 0.2))),
            default_workers=max(1, int(raw_spec.get("default_workers", raw_spec.get("workers", 8)))),
            max_output_tokens=max(1, int(raw_spec.get("max_output_tokens", raw_spec.get("max_tokens", 65536)))),
            input_cost_per_1m=float(raw_spec.get("input_cost_per_1m", 0.0)),
            output_cost_per_1m=float(raw_spec.get("output_cost_per_1m", 0.0)),
            supports_thinking_level=supports_thinking,
            default_thinking_level=default_thinking,
            thinking_levels=thinking_levels,
            notes=str(
                raw_spec.get("notes")
                or f"Declarative custom provider '{prov_name}' loaded from mineru-md.toml [models.providers]."
            ),
        )
        register_provider_preset(preset)
        registered.append(preset)

    return registered


def _default_app_config() -> "AppConfig":
    from mineru_md.config import AppConfig

    return AppConfig()


def _resolve_api_role(
    role: str,
    provider_name: str,
    cfg: "AppConfig",
    override_model: Optional[str] = None,
) -> RoleModelSpec:
    preset = get_preset(provider_name)
    _, _, cfg_model = cfg.resolve_llm_endpoint(preset.name)
    raw_model = override_model or cfg_model or preset.default_model
    model_id = preset.normalize_model(raw_model) if raw_model else preset.default_model

    custom_spec = cfg.models.custom_providers.get(preset.name, {})
    ctx_tokens = int(
        custom_spec.get("context_window_tokens")
        or _API_PROVIDER_CONTEXT_WINDOWS.get(preset.name, 128_000)
    )
    max_chunk = max(1, int(cfg.llm.max_chars))
    workers = cfg.resolve_llm_workers(preset.name)
    return RoleModelSpec(
        role=role,
        backend="api",
        model_id=model_id,
        display_name=f"{preset.display_name} ({model_id or preset.name})",
        context_window_tokens=ctx_tokens,
        max_chunk_chars=max_chunk,
        max_worker_chars=max_chunk,
        max_parallel_workers=workers,
        zero_api_cost=False,
        notes=preset.notes,
    )


class ModelRegistry:
    """Declarative role-based model resolver for Antigravity built-ins and API providers."""

    @staticmethod
    def resolve_antigravity_model_alias(name: str) -> str:
        return resolve_antigravity_model_alias(name)

    @staticmethod
    def register_custom_providers_from_config(cfg: "AppConfig") -> List[ProviderPreset]:
        return register_custom_providers_from_config(cfg)

    @staticmethod
    def resolve_role(
        role: str,
        cfg: Optional["AppConfig"] = None,
        override_model: Optional[str] = None,
        override_backend: Optional[str] = None,
    ) -> RoleModelSpec:
        """Resolve a pipeline role (``translate``, ``polish``, ``audit``, or ``api:<provider>``)."""
        eff_cfg = cfg if cfg is not None else _default_app_config()
        if eff_cfg.models.custom_providers:
            register_custom_providers_from_config(eff_cfg)

        norm_role = (role or "translate").strip().lower()
        if norm_role.startswith("api:"):
            prov_name = norm_role.split(":", 1)[1].strip() or eff_cfg.llm.provider or DEFAULT_PROVIDER
            return _resolve_api_role(norm_role, prov_name, eff_cfg, override_model=override_model)

        if norm_role not in ("translate", "polish", "audit"):
            raise ValueError(
                f"Unknown model role {role!r}. Expected 'translate', 'polish', 'audit', or 'api:<provider>'."
            )

        if norm_role == "translate":
            backend = (override_backend or eff_cfg.models.translate_backend or "antigravity").strip().lower()
            default_ag_model = eff_cfg.models.antigravity_translate_model or DEFAULT_ANTIGRAVITY_TRANSLATE_MODEL
            role_notes = (
                "Zero external API cost inside Antigravity. Enforces 512k context budget via "
                "deterministic chunking and <=max_worker_chars worker slices."
            )
        else:
            backend = (override_backend or "antigravity").strip().lower()
            default_ag_model = eff_cfg.models.antigravity_polish_model or DEFAULT_ANTIGRAVITY_POLISH_MODEL
            role_notes = (
                f"Antigravity built-in model for Stage 3/4 '{norm_role}' with $0 external API cost."
            )

        if backend == "antigravity":
            raw_model = override_model or default_ag_model
            model_id = resolve_antigravity_model_alias(raw_model)
            display = ANTIGRAVITY_DISPLAY_NAMES.get(model_id, f"Antigravity ({model_id})")
            return RoleModelSpec(
                role=norm_role,
                backend="antigravity",
                model_id=model_id,
                display_name=display,
                context_window_tokens=max(1, int(eff_cfg.models.antigravity_context_window_tokens)),
                max_chunk_chars=max(1, int(eff_cfg.models.antigravity_max_chunk_chars)),
                max_worker_chars=max(1, int(eff_cfg.models.antigravity_max_worker_chars)),
                max_parallel_workers=max(1, int(eff_cfg.models.antigravity_max_parallel_workers)),
                zero_api_cost=True,
                notes=role_notes,
            )

        if backend == "api":
            prov_name = eff_cfg.llm.provider or DEFAULT_PROVIDER
            return _resolve_api_role(norm_role, prov_name, eff_cfg, override_model=override_model)

        # Allow specifying an external API provider preset directly as override_backend (e.g. "deepseek")
        try:
            get_preset(backend)
        except ValueError:
            raise ValueError(
                f"Unknown backend {backend!r} for role {norm_role!r}. "
                "Expected 'antigravity', 'api', or a registered provider preset name."
            ) from None
        return _resolve_api_role(norm_role, backend, eff_cfg, override_model=override_model)

    @staticmethod
    def list_available_models(cfg: Optional["AppConfig"] = None) -> Dict[str, Any]:
        """Return a clean JSON-serializable catalog of active roles, Antigravity models, and API providers."""
        eff_cfg = cfg if cfg is not None else _default_app_config()
        if eff_cfg.models.custom_providers:
            register_custom_providers_from_config(eff_cfg)

        active_roles = {
            r: ModelRegistry.resolve_role(r, eff_cfg).to_dict()
            for r in ("translate", "polish", "audit")
        }
        ag_models = [
            {
                "model_id": mid,
                "display_name": disp,
                "aliases": sorted(k for k, v in ANTIGRAVITY_MODEL_ALIASES.items() if v == mid),
                "zero_api_cost": True,
                "context_window_tokens": eff_cfg.models.antigravity_context_window_tokens,
            }
            for mid, disp in ANTIGRAVITY_DISPLAY_NAMES.items()
        ]
        api_providers: Dict[str, Dict[str, Any]] = {}
        for preset in list_provider_presets():
            api_providers[preset.name] = {
                "display_name": preset.display_name,
                "default_model": preset.default_model,
                "base_url": preset.base_url,
                "aliases": list(preset.aliases),
                "api_key_envs": list(preset.api_key_envs),
                "model_envs": list(preset.model_envs),
                "default_workers": preset.default_workers,
                "max_output_tokens": preset.max_output_tokens,
                "input_cost_per_1m": preset.input_cost_per_1m,
                "output_cost_per_1m": preset.output_cost_per_1m,
                "supports_thinking_level": preset.supports_thinking_level,
                "custom": preset.name in eff_cfg.models.custom_providers,
                "notes": preset.notes,
            }
        return {
            "active_roles": active_roles,
            "antigravity": {
                "aliases": dict(ANTIGRAVITY_MODEL_ALIASES),
                "models": ag_models,
                "context_window_tokens": eff_cfg.models.antigravity_context_window_tokens,
                "max_worker_chars": eff_cfg.models.antigravity_max_worker_chars,
                "max_chunk_chars": eff_cfg.models.antigravity_max_chunk_chars,
                "max_parallel_workers": eff_cfg.models.antigravity_max_parallel_workers,
            },
            "api_providers": api_providers,
            "custom_providers": sorted(eff_cfg.models.custom_providers.keys()),
        }


def list_available_models(cfg: Optional["AppConfig"] = None) -> Dict[str, Any]:
    """Module-level shortcut for :meth:`ModelRegistry.list_available_models`."""
    return ModelRegistry.list_available_models(cfg)


__all__ = [
    "ANTIGRAVITY_DISPLAY_NAMES",
    "ANTIGRAVITY_MODEL_ALIASES",
    "DEFAULT_ANTIGRAVITY_CONTEXT_TOKENS",
    "DEFAULT_ANTIGRAVITY_MAX_CHUNK_CHARS",
    "DEFAULT_ANTIGRAVITY_MAX_PARALLEL_WORKERS",
    "DEFAULT_ANTIGRAVITY_MAX_WORKER_CHARS",
    "DEFAULT_ANTIGRAVITY_POLISH_MODEL",
    "DEFAULT_ANTIGRAVITY_TRANSLATE_MODEL",
    "ModelRegistry",
    "RoleModelSpec",
    "list_available_models",
    "register_custom_providers_from_config",
    "resolve_antigravity_model_alias",
]
