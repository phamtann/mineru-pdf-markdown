"""Stage 1 Modal Serverless L4 backend for MinerU 4.4+ PDF extraction."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from mineru_md.config import AppConfig, _repo_root, dotenv_values, tomllib
from mineru_md.extract.base import (
    ExtractOptions,
    ExtractionBackend,
    ExtractResult,
    VALID_MINERU_TIERS,
)
from mineru_md.extract.common import (
    build_extract_result,
    compute_item_output_dirs,
    ensure_decrypted_pdfs,
    preflight_resume_items,
    prepare_pdf_for_extraction,
    strip_ansi,
)
from mineru_md.extract.consolidator import (
    ConsolidateOptions,
    ConsolidateResult,
    ingest_colab_output,
)
from mineru_md.extract.resume import write_resume_marker
from mineru_md.logging_utils import log_info, log_warn, nfc_path, nfc_str

DEFAULT_MODAL_APP_NAME = "mineru-pdf-markdown"
DEFAULT_MODAL_FUNCTION_NAME = "parse_pdf_part"
_REPO_ROOT = _repo_root() or Path(__file__).resolve().parents[3]
DEFAULT_MODAL_WORKER_PATH = _REPO_ROOT / "modal_app" / "mineru_worker.py"

_TOML_SECTION_RE = re.compile(r"^\s*\[([^\[\]]+)\]\s*$")
_TOML_ACTIVE_RE = re.compile(r"^\s*active\s*=\s*true\b", re.IGNORECASE | re.MULTILINE)
_TOML_TOKEN_ID_RE = re.compile(r'^\s*token_id\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)
_TOML_TOKEN_SECRET_RE = re.compile(r'^\s*token_secret\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)


class ModalRunnerError(RuntimeError):
    """Raised when remote Modal Serverless L4 execution fails."""

    def __init__(
        self,
        message: str,
        *,
        partial_result: Optional["ModalRemoteResult"] = None,
    ) -> None:
        super().__init__(message)
        self.partial_result = partial_result


@dataclass
class ModalAuthStatus:
    """Modal SDK installation, authentication, and optional deployment status.

    Never stores or serializes raw token values.
    """

    sdk_installed: bool
    sdk_version: Optional[str] = None
    auth_source: str = "none"  # "env" | "modal.toml" | "modal.toml:<profile>" | "none"
    has_token_id: bool = False
    has_token_secret: bool = False
    app_name: str = DEFAULT_MODAL_APP_NAME
    function_name: str = DEFAULT_MODAL_FUNCTION_NAME
    deployed: Optional[bool] = None
    detail: str = ""
    profile: Optional[str] = None
    available_profiles: List[str] = field(default_factory=list)

    @property
    def authenticated(self) -> bool:
        return bool(self.has_token_id and self.has_token_secret)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sdk_installed": self.sdk_installed,
            "sdk_version": self.sdk_version,
            "auth_source": self.auth_source,
            "profile": self.profile,
            "available_profiles": list(self.available_profiles),
            "has_token_id": self.has_token_id,
            "has_token_secret": self.has_token_secret,
            "authenticated": self.authenticated,
            "app_name": self.app_name,
            "function_name": self.function_name,
            "deployed": self.deployed,
            "detail": self.detail,
        }


@dataclass
class ModalRunOptions:
    """Configuration for remote MinerU execution on Modal Serverless L4 GPUs."""

    app_name: str = DEFAULT_MODAL_APP_NAME
    function_name: str = DEFAULT_MODAL_FUNCTION_NAME
    tier: str = "standard"
    language: str = "en"
    pages_per_split: int = 25
    max_parallel: int = 4
    resume: bool = True
    merge: bool = True
    legacy_img_names: bool = False
    dedup_images: bool = True
    flat_output: bool = False
    profile: Optional[str] = None
    password: Optional[str] = field(default=None, repr=False)
    token_id: Optional[str] = field(default=None, repr=False)
    token_secret: Optional[str] = field(default=None, repr=False)


@dataclass
class ModalRemoteResult:
    """Result summary for a ``run_mineru_on_modal()`` batch run."""

    app_name: str
    function_name: str
    tier: str
    items: List[Tuple[Path, ConsolidateResult]] = field(default_factory=list)
    failed_items: List[Tuple[Path, str]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)


def _find_dotenv_files(cwd: Optional[Path] = None) -> List[Path]:
    """Locate ``.env`` candidates using ``config.py`` repo-root discovery (low->high order)."""
    work_cwd = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
    repo = _repo_root()
    candidates: List[Path] = []
    if repo is not None:
        candidates.append(repo / ".env")
    candidates.append(work_cwd / ".env")

    seen: set[Path] = set()
    found: List[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            found.append(resolved)
    return found


def _read_dotenv_modal_tokens(cwd: Optional[Path] = None) -> Tuple[Optional[str], Optional[str]]:
    """Read ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` from ``.env`` without mutating ``os.environ``."""
    found_id: Optional[str] = None
    found_secret: Optional[str] = None
    for env_path in _find_dotenv_files(cwd=cwd):
        try:
            raw = dotenv_values(env_path)
        except OSError:
            continue
        val_id = (raw.get("MODAL_TOKEN_ID") or "").strip()
        val_secret = (raw.get("MODAL_TOKEN_SECRET") or "").strip()
        if val_id:
            found_id = val_id
        if val_secret:
            found_secret = val_secret
    return found_id, found_secret


def _read_dotenv_modal_profile(cwd: Optional[Path] = None) -> Optional[str]:
    """Read ``MODAL_PROFILE`` from ``.env`` without mutating ``os.environ``."""
    found_profile: Optional[str] = None
    for env_path in _find_dotenv_files(cwd=cwd):
        try:
            raw = dotenv_values(env_path)
        except OSError:
            continue
        val = (raw.get("MODAL_PROFILE") or "").strip()
        if val:
            found_profile = val
    return found_profile


def _modal_toml_path() -> Path:
    custom = os.environ.get("MODAL_CONFIG_PATH", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".modal.toml"


def _parse_modal_toml_sections_fallback(raw_text: str) -> Dict[str, Dict[str, bool]]:
    """Fallback section parser when ``tomllib`` is unavailable (returns booleans only, never tokens)."""
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for line in raw_text.splitlines():
        m = _TOML_SECTION_RE.match(line)
        if m:
            current = m.group(1).strip().strip('"').strip("'")
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)

    parsed: Dict[str, Dict[str, bool]] = {}
    for name, lines in sections.items():
        body = "\n".join(lines)
        parsed[name] = {
            "active": bool(_TOML_ACTIVE_RE.search(body)),
            "has_token_id": bool(_TOML_TOKEN_ID_RE.search(body)),
            "has_token_secret": bool(_TOML_TOKEN_SECRET_RE.search(body)),
        }
    return parsed


def list_modal_profiles() -> List[Dict[str, Any]]:
    """List Modal profiles configured in ``~/.modal.toml`` (names and booleans ONLY, zero secrets).

    Returns ``[{"name": str, "active": bool, "configured": bool}]``.
    """
    cfg_path = _modal_toml_path()
    if not cfg_path.is_file():
        return []

    if tomllib is not None:
        try:
            with open(cfg_path, "rb") as fh:
                data = tomllib.load(fh)
        except (OSError, ValueError):
            return []
        if not isinstance(data, dict):
            return []

        profiles: List[Dict[str, Any]] = []
        for name, section in data.items():
            if not isinstance(section, dict):
                continue
            tid = str(section.get("token_id") or "").strip()
            tsec = str(section.get("token_secret") or "").strip()
            profiles.append(
                {
                    "name": str(name),
                    "active": bool(section.get("active")),
                    "configured": bool(tid and tsec),
                }
            )
        return profiles

    try:
        raw_text = cfg_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    fallback = _parse_modal_toml_sections_fallback(raw_text)
    return [
        {
            "name": name,
            "active": bool(info["active"]),
            "configured": bool(info["has_token_id"] and info["has_token_secret"]),
        }
        for name, info in fallback.items()
    ]


def _inspect_modal_toml(profile: Optional[str] = None) -> Tuple[bool, bool, Optional[str]]:
    """Inspect ``~/.modal.toml`` and return ``(has_token_id, has_token_secret, profile_name)``.

    When ``profile`` (or ``MODAL_PROFILE`` env var) is set, ONLY that profile is inspected
    (never silently falling back to another profile). Never returns or stores token strings.
    """
    cfg_path = _modal_toml_path()
    eff_profile = (profile or "").strip() or os.environ.get("MODAL_PROFILE", "").strip() or None
    if not cfg_path.is_file():
        return False, False, eff_profile

    if tomllib is not None:
        try:
            with open(cfg_path, "rb") as fh:
                data = tomllib.load(fh)
        except (OSError, ValueError):
            return False, False, eff_profile
        if not isinstance(data, dict):
            return False, False, eff_profile

        if eff_profile:
            section = data.get(eff_profile)
            if not isinstance(section, dict):
                return False, False, eff_profile
            tid = str(section.get("token_id") or "").strip()
            tsec = str(section.get("token_secret") or "").strip()
            return bool(tid), bool(tsec), eff_profile

        active_items: List[Tuple[str, Dict[str, Any]]] = [
            (str(k), v) for k, v in data.items() if isinstance(v, dict) and bool(v.get("active"))
        ]
        other_items: List[Tuple[str, Dict[str, Any]]] = [
            (str(k), v) for k, v in data.items() if isinstance(v, dict) and not bool(v.get("active"))
        ]
        for name, section in active_items + other_items:
            tid = str(section.get("token_id") or "").strip()
            tsec = str(section.get("token_secret") or "").strip()
            if tid or tsec:
                return bool(tid), bool(tsec), name
        return False, False, None

    try:
        raw_text = cfg_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, False, eff_profile

    fallback = _parse_modal_toml_sections_fallback(raw_text)
    if eff_profile:
        info = fallback.get(eff_profile)
        if not info:
            return False, False, eff_profile
        return bool(info["has_token_id"]), bool(info["has_token_secret"]), eff_profile

    active_fb = [(k, v) for k, v in fallback.items() if v["active"]]
    other_fb = [(k, v) for k, v in fallback.items() if not v["active"]]
    for name, info in active_fb + other_fb:
        if info["has_token_id"] or info["has_token_secret"]:
            return bool(info["has_token_id"]), bool(info["has_token_secret"]), name
    return bool(_TOML_TOKEN_ID_RE.search(raw_text)), bool(_TOML_TOKEN_SECRET_RE.search(raw_text)), None


def _read_modal_toml_auth(profile: Optional[str] = None) -> Tuple[bool, bool]:
    """Check whether ``~/.modal.toml`` contains non-empty ``token_id`` and ``token_secret``.

    When ``profile`` is provided (or ``MODAL_PROFILE`` is set in the environment), ONLY that
    profile is inspected (never silently falling back to another profile).
    Returns booleans only; token strings are never returned or stored.
    """
    has_id, has_secret, _resolved = _inspect_modal_toml(profile=profile)
    return has_id, has_secret


def _format_missing_profile_error(
    requested_profile: str,
    profiles: Sequence[Dict[str, Any]],
    *,
    has_id: bool = False,
    has_secret: bool = False,
) -> str:
    """Build an actionable error message when a requested Modal profile is missing or incomplete."""
    avail_names = [str(p["name"]) for p in profiles if p.get("name")]
    cfg_path = _modal_toml_path()
    if requested_profile in avail_names:
        return (
            f"Modal profile {requested_profile!r} in {cfg_path} has incomplete credentials "
            f"(token_id={'yes' if has_id else 'no'}, token_secret={'yes' if has_secret else 'no'}). "
            f"Configure it with: modal token set --profile {requested_profile}"
        )
    avail_str = ", ".join(avail_names) if avail_names else "(none)"
    return (
        f"Modal profile {requested_profile!r} not found in {cfg_path}. "
        f"Available profiles: {avail_str}. "
        f"Add it with: modal token set --profile {requested_profile}"
    )


def _resolve_modal_auth(
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
    profile: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], str, bool, bool]:
    """Resolve Modal credentials atomically per source without cross-source ID/SECRET mixing.

    Precedence (atomic per tier):
    1. Explicit ``token_id`` / ``token_secret`` arguments -> ``auth_source="env"``
    2. Explicit ``profile`` arg OR ``MODAL_PROFILE`` from env / ``.env`` -> inspect THAT profile
       in ``~/.modal.toml`` ONLY and return ``auth_source=f"modal.toml:{eff_profile}"``.
       (Special value ``profile="env"`` forces env / ``.env`` token mode even if ``MODAL_PROFILE``
       is set in ``.env`` or the environment.)
    3. Process environment ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` -> ``auth_source="env"``
    4. ``.env`` file ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` -> ``auth_source="env"``
    5. ``~/.modal.toml`` active/default profile -> ``auth_source="modal.toml"``

    Returns ``(eff_token_id, eff_token_secret, auth_source, has_token_id, has_token_secret)``.
    """
    exp_id = (token_id or "").strip() or None
    exp_secret = (token_secret or "").strip() or None
    if exp_id or exp_secret:
        return exp_id, exp_secret, "env", bool(exp_id), bool(exp_secret)

    arg_profile = (profile or "").strip() or None
    force_env_mode = False
    eff_profile: Optional[str] = None
    if arg_profile is not None:
        if arg_profile.lower() == "env":
            force_env_mode = True
        else:
            eff_profile = arg_profile
    else:
        env_profile = os.environ.get("MODAL_PROFILE", "").strip() or None
        dotenv_profile = _read_dotenv_modal_profile() if not env_profile else None
        cand_profile = env_profile or dotenv_profile
        if cand_profile is not None:
            if cand_profile.lower() == "env":
                force_env_mode = True
            else:
                eff_profile = cand_profile

    if eff_profile is not None:
        toml_has_id, toml_has_secret = _read_modal_toml_auth(profile=eff_profile)
        return None, None, f"modal.toml:{eff_profile}", toml_has_id, toml_has_secret

    env_id = os.environ.get("MODAL_TOKEN_ID", "").strip() or None
    env_secret = os.environ.get("MODAL_TOKEN_SECRET", "").strip() or None
    if env_id or env_secret:
        return env_id, env_secret, "env", bool(env_id), bool(env_secret)

    dotenv_id, dotenv_secret = _read_dotenv_modal_tokens()
    if dotenv_id or dotenv_secret:
        return dotenv_id, dotenv_secret, "env", bool(dotenv_id), bool(dotenv_secret)

    if force_env_mode:
        return None, None, "none", False, False

    toml_has_id, toml_has_secret = _read_modal_toml_auth()
    if toml_has_id or toml_has_secret:
        return None, None, "modal.toml", toml_has_id, toml_has_secret

    return None, None, "none", False, False


def _prepare_modal_env(
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
    profile: Optional[str] = None,
) -> Dict[str, str]:
    """Prepare a subprocess environment with Modal tokens or ``MODAL_PROFILE`` resolved cleanly.

    When using a ``~/.modal.toml`` profile, sets ``MODAL_PROFILE`` (if named) and pops
    ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` so stale env tokens never shadow the profile.
    Never logs token values.
    """
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    if not env.get("MODAL_IMAGE_BUILDER_VERSION", "").strip():
        env["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"

    eff_id, eff_secret, source, _has_id, _has_secret = _resolve_modal_auth(
        token_id=token_id,
        token_secret=token_secret,
        profile=profile,
    )
    if source.startswith("modal.toml"):
        env.pop("MODAL_TOKEN_ID", None)
        env.pop("MODAL_TOKEN_SECRET", None)
        if ":" in source:
            resolved_profile = source.split(":", 1)[1].strip()
            if resolved_profile:
                env["MODAL_PROFILE"] = resolved_profile
    else:
        if eff_id:
            env["MODAL_TOKEN_ID"] = eff_id
        if eff_secret:
            env["MODAL_TOKEN_SECRET"] = eff_secret
        if source == "env":
            env.pop("MODAL_PROFILE", None)
    return env


def _sanitize_modal_text(text: str, *secrets: Optional[str]) -> str:
    cleaned = strip_ansi(text)
    for secret in secrets:
        if secret and len(secret) >= 3:
            cleaned = cleaned.replace(secret, "***")
    return cleaned.strip()


@contextlib.contextmanager
def _temporary_modal_env(
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
    profile: Optional[str] = None,
) -> Iterator[Tuple[Optional[str], Optional[str]]]:
    """Temporarily expose resolved Modal env tokens or ``MODAL_PROFILE`` for SDK calls, then restore."""
    eff_id, eff_secret, source, _has_id, _has_secret = _resolve_modal_auth(
        token_id=token_id,
        token_secret=token_secret,
        profile=profile,
    )
    prev_id = os.environ.get("MODAL_TOKEN_ID")
    prev_secret = os.environ.get("MODAL_TOKEN_SECRET")
    prev_profile = os.environ.get("MODAL_PROFILE")
    try:
        if source.startswith("modal.toml"):
            os.environ.pop("MODAL_TOKEN_ID", None)
            os.environ.pop("MODAL_TOKEN_SECRET", None)
            if ":" in source:
                resolved_profile = source.split(":", 1)[1].strip()
                if resolved_profile:
                    os.environ["MODAL_PROFILE"] = resolved_profile
        else:
            if eff_id:
                os.environ["MODAL_TOKEN_ID"] = eff_id
            if eff_secret:
                os.environ["MODAL_TOKEN_SECRET"] = eff_secret
            if source == "env":
                os.environ.pop("MODAL_PROFILE", None)
        yield eff_id, eff_secret
    finally:
        if prev_id is None:
            os.environ.pop("MODAL_TOKEN_ID", None)
        else:
            os.environ["MODAL_TOKEN_ID"] = prev_id
        if prev_secret is None:
            os.environ.pop("MODAL_TOKEN_SECRET", None)
        else:
            os.environ["MODAL_TOKEN_SECRET"] = prev_secret
        if prev_profile is None:
            os.environ.pop("MODAL_PROFILE", None)
        else:
            os.environ["MODAL_PROFILE"] = prev_profile


def _detect_modal_sdk() -> Tuple[bool, Optional[str]]:
    """Detect whether the ``modal`` Python SDK is available and return its version."""
    loaded = sys.modules.get("modal")
    if loaded is not None:
        ver = getattr(loaded, "__version__", None)
        if not ver:
            try:
                ver = importlib.metadata.version("modal")
            except importlib.metadata.PackageNotFoundError:
                ver = None
        return True, str(ver) if ver else None

    if importlib.util.find_spec("modal") is None:
        return False, None
    try:
        ver = importlib.metadata.version("modal")
    except importlib.metadata.PackageNotFoundError:
        ver = None
    return True, ver


def _supports_order_outputs(map_fn: Any) -> bool:
    """Return True if ``fn.map`` accepts the ``order_outputs`` keyword argument."""
    try:
        sig = inspect.signature(map_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "order_outputs" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def check_modal_status(
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
    app_name: str = DEFAULT_MODAL_APP_NAME,
    function_name: str = DEFAULT_MODAL_FUNCTION_NAME,
    check_deployed: bool = False,
    profile: Optional[str] = None,
) -> ModalAuthStatus:
    """Inspect Modal SDK installation, credential availability, and optional deployment status.

    Never exposes raw token strings in any field, ``to_dict()``, or ``str()``.
    """
    sdk_installed, sdk_version = _detect_modal_sdk()
    profiles = list_modal_profiles()
    available_profiles = [str(p["name"]) for p in profiles if p.get("name")]
    eff_id, eff_secret, auth_source, has_id, has_secret = _resolve_modal_auth(
        token_id=token_id,
        token_secret=token_secret,
        profile=profile,
    )

    resolved_profile: Optional[str] = None
    if auth_source.startswith("modal.toml:"):
        resolved_profile = auth_source.split(":", 1)[1].strip() or None
    elif auth_source == "modal.toml":
        _, _, resolved_profile = _inspect_modal_toml()

    deployed: Optional[bool] = None
    detail = ""

    if not sdk_installed:
        detail = "Modal SDK ('modal') is not installed. Install with: uv sync --extra modal"
    elif not (has_id and has_secret):
        if auth_source.startswith("modal.toml:") and resolved_profile:
            detail = _format_missing_profile_error(
                resolved_profile,
                profiles,
                has_id=has_id,
                has_secret=has_secret,
            )
        else:
            detail = (
                "Modal credentials incomplete or missing. Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET "
                "in .env or configure ~/.modal.toml via 'modal token new'."
            )
    elif check_deployed:
        try:
            with _temporary_modal_env(
                token_id=token_id,
                token_secret=token_secret,
                profile=profile,
            ):
                import modal  # type: ignore[import-not-found]

                fn = modal.Function.from_name(app_name, function_name)
                if hasattr(fn, "hydrate") and callable(fn.hydrate):
                    fn.hydrate()
            deployed = True
            detail = f"Deployed Modal function {app_name}/{function_name} is reachable."
        except Exception as exc:
            deployed = False
            detail = _sanitize_modal_text(
                f"Modal deployment check failed for {app_name}/{function_name}: {exc}",
                eff_id,
                eff_secret,
            )[:400]
    else:
        detail = f"Modal SDK ready (auth={auth_source})."

    return ModalAuthStatus(
        sdk_installed=sdk_installed,
        sdk_version=sdk_version,
        auth_source=auth_source,
        has_token_id=has_id,
        has_token_secret=has_secret,
        app_name=app_name,
        function_name=function_name,
        deployed=deployed,
        detail=detail,
        profile=resolved_profile,
        available_profiles=available_profiles,
    )


def deploy_modal_worker(
    worker_path: Optional[Path] = None,
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
    timeout: int = 900,
    profile: Optional[str] = None,
) -> Tuple[bool, str]:
    """Deploy ``modal_app/mineru_worker.py`` using ``python -m modal deploy``."""
    target = (
        nfc_path(Path(worker_path)).expanduser().resolve()
        if worker_path is not None
        else DEFAULT_MODAL_WORKER_PATH.resolve()
    )
    if not target.is_file():
        return False, f"Modal worker file not found: {target}"

    eff_id, eff_secret, source, has_id, has_secret = _resolve_modal_auth(
        token_id=token_id,
        token_secret=token_secret,
        profile=profile,
    )
    if not (has_id and has_secret) and source.startswith("modal.toml:"):
        requested_profile = source.split(":", 1)[1].strip()
        return False, _format_missing_profile_error(
            requested_profile,
            list_modal_profiles(),
            has_id=has_id,
            has_secret=has_secret,
        )

    env = _prepare_modal_env(token_id=token_id, token_secret=token_secret, profile=profile)
    cmd = [sys.executable, "-m", "modal", "deploy", str(target)]

    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"modal deploy timed out after {timeout}s ({target.name})"
    except OSError as exc:
        return False, _sanitize_modal_text(
            f"Failed to invoke modal deploy: {exc}", eff_id, eff_secret
        )

    combined = "\n".join(
        part for part in ((proc.stdout or "").strip(), (proc.stderr or "").strip()) if part
    )
    clean_msg = _sanitize_modal_text(combined, eff_id, eff_secret)
    if proc.returncode == 0:
        return True, clean_msg or f"Deployed Modal worker: {target.name}"
    return False, f"modal deploy failed (rc={proc.returncode}): {clean_msg[:600]}"


def run_mineru_on_modal(
    pdf_paths: Sequence[Path],
    out_dir: Path,
    opts: Optional[ModalRunOptions] = None,
    *,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> ModalRemoteResult:
    """Run MinerU 4.4+ in parallel on deployed Modal Serverless L4 functions.

    Workflow:
    1. Pre-flight validates PDFs, tier, and ``.done`` resume markers (with signature &
       non-empty ``.md`` verification) BEFORE importing or invoking Modal.
    2. Skips already-completed chapters with zero Modal SDK calls.
    3. Pre-decrypts any encrypted pending PDFs locally before uploading bytes.
    4. Invokes ``modal.Function.from_name(app_name, function_name)``:
       - Single pending PDF -> ``fn.remote(...)``
       - Multiple pending PDFs -> bounded ``max_parallel``-sized chunks via
         ``fn.map(..., return_exceptions=True, order_outputs=False)`` (falling back cleanly
         if the SDK/mock does not accept ``order_outputs``) so fast chapters salvage ``.done``
         immediately without waiting on stragglers.
    5. Ingests each returned ZIP payload through ``ingest_colab_output()`` (SHA-256 image
       dedup + NFC links) and writes atomic ``.done`` markers with config signatures.
    """
    started = time.monotonic()
    options = opts or ModalRunOptions()

    tier_norm = (options.tier or "standard").strip().lower()
    if tier_norm not in VALID_MINERU_TIERS:
        raise ValueError(
            f"Unsupported MinerU tier {options.tier!r}. "
            f"Choose from: {', '.join(VALID_MINERU_TIERS)}."
        )

    max_parallel = max(1, int(options.max_parallel))
    pages_per_split = max(1, int(options.pages_per_split))
    app_name = (options.app_name or DEFAULT_MODAL_APP_NAME).strip() or DEFAULT_MODAL_APP_NAME
    function_name = (
        (options.function_name or DEFAULT_MODAL_FUNCTION_NAME).strip()
        or DEFAULT_MODAL_FUNCTION_NAME
    )

    normalized_pdfs = [nfc_path(Path(p)).expanduser().resolve() for p in pdf_paths]
    if not normalized_pdfs:
        raise ValueError("pdf_paths must contain at least one PDF file.")
    for pdf in normalized_pdfs:
        if not pdf.is_file():
            raise FileNotFoundError(f"Input PDF not found: {pdf}")

    dest_root = nfc_path(out_dir).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    total = len(normalized_pdfs)
    failed_items: List[Tuple[Path, str]] = []
    warnings: List[str] = []

    item_out_dirs = compute_item_output_dirs(
        normalized_pdfs,
        dest_root,
        flat_output=options.flat_output,
    )
    items_by_index, pending_indices, signatures_by_index = preflight_resume_items(
        normalized_pdfs,
        item_out_dirs,
        resume=options.resume,
        tier=tier_norm,
        pages_per_split=pages_per_split,
        language=options.language,
        merge=options.merge,
        log_prefix="[modal-runner]",
        progress_cb=progress_cb,
    )

    if not pending_indices:
        log_info(
            "[modal-runner] All PDFs already completed (.done markers found); "
            "skipping Modal invocation."
        )
        return ModalRemoteResult(
            app_name=app_name,
            function_name=function_name,
            tier=tier_norm,
            items=[items_by_index[i] for i in range(total)],
            failed_items=[],
            elapsed_seconds=round(time.monotonic() - started, 3),
            warnings=warnings,
        )

    eff_id, eff_secret, auth_source, has_id, has_secret = _resolve_modal_auth(
        token_id=options.token_id,
        token_secret=options.token_secret,
        profile=options.profile,
    )
    if not (has_id and has_secret):
        if auth_source.startswith("modal.toml:"):
            requested_profile = auth_source.split(":", 1)[1].strip()
            raise ModalRunnerError(
                _format_missing_profile_error(
                    requested_profile,
                    list_modal_profiles(),
                    has_id=has_id,
                    has_secret=has_secret,
                )
            )
        raise ModalRunnerError(
            "Modal credentials not found. Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET "
            "in .env or run 'modal token new'."
        )

    try:
        import modal  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModalRunnerError(
            "Modal SDK ('modal') is not installed. Install it with: uv sync --extra modal"
        ) from exc

    work_tmp = Path(tempfile.mkdtemp(prefix="mineru_modal_run_"))

    def _ingest_remote_payload(idx: int, pdf: Path, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise ModalRunnerError(
                f"Unexpected Modal response type for {pdf.name}: {type(payload).__name__}"
            )
        zip_bytes = payload.get("zip_bytes")
        if not isinstance(zip_bytes, (bytes, bytearray)) or len(zip_bytes) == 0:
            raise ModalRunnerError(
                f"Modal worker returned empty zip_bytes for {pdf.name}."
            )

        stem = nfc_str(pdf.stem)
        item_out_dir = item_out_dirs[idx]
        local_zip = work_tmp / f"modal_{idx + 1:04d}.zip"
        try:
            local_zip.write_bytes(bytes(zip_bytes))
            con_res = ingest_colab_output(
                local_zip,
                item_out_dir,
                opts=ConsolidateOptions(
                    merge=options.merge,
                    output_stem=stem,
                    legacy_img_names=options.legacy_img_names,
                    dedup_images=options.dedup_images,
                ),
            )
            write_resume_marker(item_out_dir, con_res, signature=signatures_by_index.get(idx))
        finally:
            local_zip.unlink(missing_ok=True)

        remote_warnings = payload.get("warnings")
        if isinstance(remote_warnings, list):
            for w in remote_warnings:
                if w:
                    warnings.append(str(w))

        items_by_index[idx] = (pdf, con_res)
        if progress_cb:
            progress_cb(idx + 1, total, f"done: {pdf.name}")

    def _record_failure(idx: int, pdf: Path, exc: BaseException) -> None:
        err_msg = _sanitize_modal_text(
            f"{type(exc).__name__}: {exc}",
            eff_id,
            eff_secret,
        )
        failed_items.append((pdf, err_msg))
        warn_msg = f"Modal extraction failed for {pdf.name}: {err_msg}"
        warnings.append(warn_msg)
        log_warn(f"[modal-runner] {warn_msg}")
        if progress_cb:
            progress_cb(idx + 1, total, f"failed: {pdf.name}")

    try:
        # Pre-decrypt any encrypted pending PDFs locally so remote PdfReader never crashes.
        pending_raw_pdfs = [normalized_pdfs[i] for i in pending_indices]
        decrypted_pending = ensure_decrypted_pdfs(
            pending_raw_pdfs,
            work_tmp / "decrypted",
            password=options.password,
        )
        upload_pdf_by_index: Dict[int, Path] = dict(zip(pending_indices, decrypted_pending))

        with _temporary_modal_env(
            token_id=options.token_id,
            token_secret=options.token_secret,
            profile=options.profile,
        ):
            try:
                fn = modal.Function.from_name(app_name, function_name)
            except Exception as exc:
                msg = _sanitize_modal_text(
                    f"Failed to look up Modal function {app_name}/{function_name}: {exc}",
                    eff_id,
                    eff_secret,
                )
                raise ModalRunnerError(msg) from exc

            if len(pending_indices) == 1:
                idx = pending_indices[0]
                pdf = normalized_pdfs[idx]
                upload_pdf = upload_pdf_by_index[idx]
                log_info(
                    f"[modal-runner] Dispatching {pdf.name} to Modal "
                    f"{app_name}/{function_name} (tier={tier_norm})..."
                )
                try:
                    payload = fn.remote(
                        upload_pdf.read_bytes(),
                        pdf.name,
                        tier_norm,
                        options.language,
                        pages_per_split,
                    )
                    _ingest_remote_payload(idx, pdf, payload)
                except Exception as exc:
                    _record_failure(idx, pdf, exc)
            else:
                can_stream_unordered = _supports_order_outputs(getattr(fn, "map", None))
                for batch_start in range(0, len(pending_indices), max_parallel):
                    batch_indices = pending_indices[batch_start : batch_start + max_parallel]
                    batch_pdfs = [normalized_pdfs[i] for i in batch_indices]

                    if len(batch_indices) == 1:
                        idx = batch_indices[0]
                        pdf = batch_pdfs[0]
                        upload_pdf = upload_pdf_by_index[idx]
                        log_info(
                            f"[modal-runner] Dispatching {pdf.name} to Modal "
                            f"{app_name}/{function_name} (tier={tier_norm})..."
                        )
                        try:
                            payload = fn.remote(
                                upload_pdf.read_bytes(),
                                pdf.name,
                                tier_norm,
                                options.language,
                                pages_per_split,
                            )
                            _ingest_remote_payload(idx, pdf, payload)
                        except Exception as exc:
                            _record_failure(idx, pdf, exc)
                        continue

                    names_preview = ", ".join(p.name for p in batch_pdfs)
                    log_info(
                        f"[modal-runner] Dispatching parallel batch of {len(batch_indices)} PDF(s) "
                        f"to Modal {app_name}/{function_name} (tier={tier_norm}): {names_preview}"
                    )
                    pdf_bytes_list = [upload_pdf_by_index[i].read_bytes() for i in batch_indices]
                    filenames = [p.name for p in batch_pdfs]
                    tiers = [tier_norm] * len(batch_indices)
                    languages = [options.language] * len(batch_indices)
                    splits = [pages_per_split] * len(batch_indices)

                    use_unordered = can_stream_unordered and (len(set(filenames)) == len(filenames))
                    seen_in_batch: set[int] = set()
                    try:
                        if use_unordered:
                            mapped = fn.map(
                                pdf_bytes_list,
                                filenames,
                                tiers,
                                languages,
                                splits,
                                return_exceptions=True,
                                order_outputs=False,
                            )
                            idx_by_name: Dict[str, int] = {
                                normalized_pdfs[i].name: i for i in batch_indices
                            }
                            unmatched_errors: List[BaseException] = []
                            for res in mapped:
                                if isinstance(res, BaseException):
                                    unmatched_errors.append(res)
                                    continue
                                target_idx: Optional[int] = None
                                if isinstance(res, dict):
                                    res_name = str(res.get("filename") or "")
                                    cand = idx_by_name.get(res_name)
                                    if cand is not None and cand not in seen_in_batch:
                                        target_idx = cand
                                if target_idx is None:
                                    # Fallback to next unseen index in batch if payload omitted filename
                                    target_idx = next(
                                        (i for i in batch_indices if i not in seen_in_batch),
                                        None,
                                    )
                                if target_idx is None:
                                    continue
                                seen_in_batch.add(target_idx)
                                pdf = normalized_pdfs[target_idx]
                                try:
                                    _ingest_remote_payload(target_idx, pdf, res)
                                except Exception as exc:
                                    _record_failure(target_idx, pdf, exc)

                            remaining_indices = [
                                i for i in batch_indices if i not in seen_in_batch
                            ]
                            for idx, err in zip(remaining_indices, unmatched_errors):
                                seen_in_batch.add(idx)
                                _record_failure(idx, normalized_pdfs[idx], err)
                        else:
                            mapped = fn.map(
                                pdf_bytes_list,
                                filenames,
                                tiers,
                                languages,
                                splits,
                                return_exceptions=True,
                            )
                            for idx, res in zip(batch_indices, mapped):
                                seen_in_batch.add(idx)
                                pdf = normalized_pdfs[idx]
                                if isinstance(res, BaseException):
                                    _record_failure(idx, pdf, res)
                                    continue
                                try:
                                    _ingest_remote_payload(idx, pdf, res)
                                except Exception as exc:
                                    _record_failure(idx, pdf, exc)
                    except Exception as exc:
                        for idx in batch_indices:
                            if idx not in seen_in_batch:
                                _record_failure(idx, normalized_pdfs[idx], exc)
                    finally:
                        pdf_bytes_list.clear()

                    for idx in batch_indices:
                        if idx not in seen_in_batch and idx not in items_by_index:
                            if not any(f_pdf == normalized_pdfs[idx] for f_pdf, _ in failed_items):
                                _record_failure(
                                    idx,
                                    normalized_pdfs[idx],
                                    ModalRunnerError("Modal map returned fewer outputs than inputs."),
                                )
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)

    result = ModalRemoteResult(
        app_name=app_name,
        function_name=function_name,
        tier=tier_norm,
        items=[items_by_index[i] for i in range(total) if i in items_by_index],
        failed_items=failed_items,
        elapsed_seconds=round(time.monotonic() - started, 3),
        warnings=warnings,
    )

    if failed_items:
        failed_names = ", ".join(p.name for p, _ in failed_items)
        raise ModalRunnerError(
            f"Modal extraction failed for {len(failed_items)}/{total} PDF(s) "
            f"({failed_names}); {len(result.items)} succeeded and saved .done markers.",
            partial_result=result,
        )

    return result


class ModalExtractionBackend(ExtractionBackend):
    """Stage 1 Modal Serverless L4 extraction backend."""

    name = "modal"

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        modal_opts: Optional[ModalRunOptions] = None,
        profile: Optional[str] = None,
    ) -> None:
        super().__init__(config=config)
        self.modal_opts = modal_opts
        self.profile = (profile or "").strip() or None

    def extract(
        self,
        pdf_path: Path,
        out_dir: Path,
        opts: Optional[ExtractOptions] = None,
    ) -> ExtractResult:
        options = opts or ExtractOptions(pages_per_split=25)
        dest_dir = nfc_path(out_dir).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        in_path = nfc_path(pdf_path).expanduser().resolve()

        prepared = prepare_pdf_for_extraction(
            in_path,
            options,
            temp_prefix="mineru_modal_prep_",
        )
        try:
            modal_cfg = getattr(self.config, "modal", None)
            base_opts = self.modal_opts

            app_name = str(
                options.extra.get("modal_app")
                or options.extra.get("app_name")
                or (base_opts.app_name if base_opts else None)
                or getattr(modal_cfg, "app_name", None)
                or DEFAULT_MODAL_APP_NAME
            )
            function_name = str(
                options.extra.get("modal_function")
                or options.extra.get("function_name")
                or (base_opts.function_name if base_opts else None)
                or getattr(modal_cfg, "function_name", None)
                or DEFAULT_MODAL_FUNCTION_NAME
            )

            explicit_tier = options.extra.get("tier")
            if explicit_tier:
                tier = str(explicit_tier)
            elif opts is not None and options.local_mode and options.local_mode != "standard":
                tier = str(options.local_mode)
            elif base_opts is not None and base_opts.tier:
                tier = str(base_opts.tier)
            elif modal_cfg is not None and getattr(modal_cfg, "tier", None):
                tier = str(modal_cfg.tier)
            else:
                tier = str(options.local_mode or "standard")

            max_parallel = int(
                options.extra.get("modal_max_parallel")
                or options.extra.get("max_parallel")
                or (base_opts.max_parallel if base_opts else None)
                or getattr(modal_cfg, "max_parallel", 4)
                or 4
            )
            pages_per_split = int(
                options.extra.get("pages_per_split")
                or (
                    options.pages_per_split
                    if opts is not None
                    else (
                        base_opts.pages_per_split
                        if base_opts
                        else getattr(modal_cfg, "pages_per_split", 25)
                    )
                )
                or 25
            )
            raw_profile = (
                options.extra.get("modal_profile")
                or options.extra.get("profile")
                or self.profile
                or (base_opts.profile if base_opts else None)
                or (getattr(modal_cfg, "profile", None) or None)
            )
            eff_profile = str(raw_profile).strip() or None if raw_profile is not None else None
            use_toml_profile = bool(eff_profile and eff_profile.lower() != "env")

            if use_toml_profile:
                token_id = None
                token_secret = None
            else:
                token_id = (
                    options.extra.get("token_id")
                    or (base_opts.token_id if base_opts else None)
                    or (getattr(modal_cfg, "token_id", "") or None)
                )
                token_secret = (
                    options.extra.get("token_secret")
                    or (base_opts.token_secret if base_opts else None)
                    or (getattr(modal_cfg, "token_secret", "") or None)
                )

            run_opts = ModalRunOptions(
                app_name=app_name,
                function_name=function_name,
                tier=tier,
                language=options.language,
                pages_per_split=pages_per_split,
                max_parallel=max_parallel,
                resume=options.resume,
                merge=options.merge,
                legacy_img_names=options.legacy_img_names,
                dedup_images=options.dedup_images,
                flat_output=(len(prepared.upload_pdfs) == 1),
                profile=eff_profile,
                password=options.password,
                token_id=token_id,
                token_secret=token_secret,
            )
            remote_res = run_mineru_on_modal(prepared.upload_pdfs, dest_dir, opts=run_opts)
        finally:
            prepared.cleanup()

        if not remote_res.items:
            raise ModalRunnerError(f"Modal run returned no outputs for {in_path.name}")

        return build_extract_result(
            self.name,
            in_path,
            dest_dir,
            remote_res.items,
            total_pages=prepared.selected_pages,
            warnings=remote_res.warnings,
            metadata={
                "app_name": remote_res.app_name,
                "function_name": remote_res.function_name,
                "tier": remote_res.tier,
                "profile": eff_profile,
                "elapsed_seconds": remote_res.elapsed_seconds,
            },
        )


__all__ = [
    "DEFAULT_MODAL_APP_NAME",
    "DEFAULT_MODAL_FUNCTION_NAME",
    "DEFAULT_MODAL_WORKER_PATH",
    "ModalRunnerError",
    "ModalAuthStatus",
    "ModalRunOptions",
    "ModalRemoteResult",
    "list_modal_profiles",
    "check_modal_status",
    "deploy_modal_worker",
    "run_mineru_on_modal",
    "ModalExtractionBackend",
]
