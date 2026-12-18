"""Declarative registry and capability metadata for Stage 1 extraction backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from mineru_md.config import AppConfig
from mineru_md.extract.base import ExtractionBackend


@dataclass(frozen=True)
class ExtractBackendSpec:
    """Declarative specification and capability flags for a Stage 1 extraction backend."""

    name: str
    aliases: Tuple[str, ...]
    display_name: str
    supports_batch: bool
    supports_gpu: bool
    requires_api_key: bool
    default_pages_per_split: int
    factory: Callable[..., ExtractionBackend]


def _make_cloud_backend(
    config: Optional[AppConfig] = None,
    **_kwargs: Any,
) -> ExtractionBackend:
    from mineru_md.extract.cloud import CloudExtractionBackend

    return CloudExtractionBackend(config)


def _make_local_backend(
    config: Optional[AppConfig] = None,
    **_kwargs: Any,
) -> ExtractionBackend:
    from mineru_md.extract.local import LocalExtractionBackend

    return LocalExtractionBackend(config)


def _make_colab_backend(
    config: Optional[AppConfig] = None,
    **_kwargs: Any,
) -> ExtractionBackend:
    from mineru_md.extract.colab import ColabExtractionBackend

    return ColabExtractionBackend(config)


def _make_modal_backend(
    config: Optional[AppConfig] = None,
    *,
    modal_opts: Optional[Any] = None,
    **_kwargs: Any,
) -> ExtractionBackend:
    from mineru_md.extract.modal_backend import ModalExtractionBackend

    return ModalExtractionBackend(config, modal_opts=modal_opts)


BACKEND_REGISTRY: Dict[str, ExtractBackendSpec] = {
    "cloud": ExtractBackendSpec(
        name="cloud",
        aliases=("api", "302", "302ai", "mineru.net"),
        display_name="MinerU Cloud API v4",
        supports_batch=False,
        supports_gpu=False,
        requires_api_key=True,
        default_pages_per_split=100,
        factory=_make_cloud_backend,
    ),
    "local": ExtractBackendSpec(
        name="local",
        aliases=("cli", "server"),
        display_name="Local MinerU 4.4+ CLI / HTTP",
        supports_batch=False,
        supports_gpu=True,
        requires_api_key=False,
        default_pages_per_split=100,
        factory=_make_local_backend,
    ),
    "colab": ExtractBackendSpec(
        name="colab",
        aliases=("notebook",),
        display_name="Google Colab GPU",
        supports_batch=True,
        supports_gpu=True,
        requires_api_key=False,
        default_pages_per_split=25,
        factory=_make_colab_backend,
    ),
    "modal": ExtractBackendSpec(
        name="modal",
        aliases=("modal-l4", "serverless"),
        display_name="Modal Serverless L4 GPU",
        supports_batch=True,
        supports_gpu=True,
        requires_api_key=False,
        default_pages_per_split=25,
        factory=_make_modal_backend,
    ),
}

_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for _canonical_name, _spec in BACKEND_REGISTRY.items():
    _ALIAS_TO_CANONICAL[_canonical_name] = _canonical_name
    for _alias in _spec.aliases:
        _ALIAS_TO_CANONICAL[_alias.lower()] = _canonical_name


def get_backend_names() -> Tuple[str, ...]:
    """Return canonical Stage 1 backend names in registration order."""
    return tuple(BACKEND_REGISTRY.keys())


def list_backends() -> List[ExtractBackendSpec]:
    """Return all registered :class:`ExtractBackendSpec` entries."""
    return list(BACKEND_REGISTRY.values())


def resolve_backend_spec(name: str) -> ExtractBackendSpec:
    """Resolve a canonical backend name or alias to its :class:`ExtractBackendSpec`."""
    key = (name or "").strip().lower()
    canonical = _ALIAS_TO_CANONICAL.get(key)
    if canonical is None:
        valid = ", ".join(f"'{n}'" for n in BACKEND_REGISTRY)
        raise ValueError(f"Unknown extraction backend {name!r}. Expected one of: {valid}.")
    return BACKEND_REGISTRY[canonical]


def create_backend(
    name: str,
    config: Optional[AppConfig] = None,
    *,
    modal_opts: Optional[Any] = None,
    **kwargs: Any,
) -> ExtractionBackend:
    """Instantiate a registered extraction backend by canonical name or alias."""
    cfg = config or AppConfig.load()
    key = (name or cfg.mineru.backend or "cloud").strip().lower()
    spec = resolve_backend_spec(key)
    return spec.factory(cfg, modal_opts=modal_opts, **kwargs)


__all__ = [
    "ExtractBackendSpec",
    "BACKEND_REGISTRY",
    "get_backend_names",
    "list_backends",
    "resolve_backend_spec",
    "create_backend",
]
