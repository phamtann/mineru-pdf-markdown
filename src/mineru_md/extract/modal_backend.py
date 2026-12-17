"""Stage 1 Modal Serverless L4 backend for MinerU 4.4+ PDF extraction."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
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

from dotenv import dotenv_values
from pypdf import PdfWriter

from mineru_md.config import AppConfig
from mineru_md.extract.base import (
    ExtractOptions,
    ExtractionBackend,
    ExtractResult,
    PartResult,
    VALID_MINERU_TIERS,
)
from mineru_md.extract.colab import (
    _DONE_MARKER_NAME,
    _load_resume_result,
    _write_resume_marker,
    ingest_colab_output,
)
from mineru_md.extract.consolidator import ConsolidateOptions, ConsolidateResult
from mineru_md.extract.pdf_ops import open_pdf, slice_pdf, split_pdf
from mineru_md.logging_utils import log_info, log_warn, nfc_path, nfc_str

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

DEFAULT_MODAL_APP_NAME = "mineru-pdf-markdown"
DEFAULT_MODAL_FUNCTION_NAME = "parse_pdf_part"
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODAL_WORKER_PATH = _REPO_ROOT / "modal_app" / "mineru_worker.py"

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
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
    auth_source: str = "none"  # "env" | "modal.toml" | "none"
    has_token_id: bool = False
    has_token_secret: bool = False
    app_name: str = DEFAULT_MODAL_APP_NAME
    function_name: str = DEFAULT_MODAL_FUNCTION_NAME
    deployed: Optional[bool] = None
    detail: str = ""

    @property
    def authenticated(self) -> bool:
        return bool(self.has_token_id and self.has_token_secret)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sdk_installed": self.sdk_installed,
            "sdk_version": self.sdk_version,
            "auth_source": self.auth_source,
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
    """Locate ``.env`` candidates in low->high precedence order (repo root, then cwd)."""
    work_cwd = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
    candidates: List[Path] = []
    if (_REPO_ROOT / "pyproject.toml").is_file():
        candidates.append(_REPO_ROOT / ".env")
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


def _modal_toml_path() -> Path:
    custom = os.environ.get("MODAL_CONFIG_PATH", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".modal.toml"


def _read_modal_toml_auth() -> Tuple[bool, bool]:
    """Check whether ``~/.modal.toml`` contains non-empty ``token_id`` and ``token_secret``.

    Returns booleans only; token strings are never returned or stored.
    """
    cfg_path = _modal_toml_path()
    if not cfg_path.is_file():
        return False, False

    if tomllib is not None:
        try:
            with open(cfg_path, "rb") as fh:
                data = tomllib.load(fh)
        except (OSError, ValueError):
            return False, False
        if not isinstance(data, dict):
            return False, False

        profile_env = os.environ.get("MODAL_PROFILE", "").strip()
        sections: List[Dict[str, Any]] = []
        if profile_env and isinstance(data.get(profile_env), dict):
            sections.append(data[profile_env])
        active_sections = [
            v for v in data.values() if isinstance(v, dict) and bool(v.get("active"))
        ]
        sections.extend(active_sections)
        other_sections = [
            v for v in data.values() if isinstance(v, dict) and v not in sections
        ]
        sections.extend(other_sections)

        for section in sections:
            tid = str(section.get("token_id") or "").strip()
            tsec = str(section.get("token_secret") or "").strip()
            if tid or tsec:
                return bool(tid), bool(tsec)
        return False, False

    try:
        raw_text = cfg_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, False
    return bool(_TOML_TOKEN_ID_RE.search(raw_text)), bool(_TOML_TOKEN_SECRET_RE.search(raw_text))


def _resolve_modal_auth(
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], str, bool, bool]:
    """Resolve Modal credentials and auth source without logging secrets.

    Returns ``(eff_token_id, eff_token_secret, auth_source, has_token_id, has_token_secret)``.
    """
    exp_id = (token_id or "").strip() or None
    exp_secret = (token_secret or "").strip() or None
    env_id = os.environ.get("MODAL_TOKEN_ID", "").strip() or None
    env_secret = os.environ.get("MODAL_TOKEN_SECRET", "").strip() or None

    dotenv_id: Optional[str] = None
    dotenv_secret: Optional[str] = None
    if not (exp_id or env_id) or not (exp_secret or env_secret):
        dotenv_id, dotenv_secret = _read_dotenv_modal_tokens()

    eff_id = exp_id or env_id or dotenv_id
    eff_secret = exp_secret or env_secret or dotenv_secret

    if eff_id or eff_secret:
        return eff_id, eff_secret, "env", bool(eff_id), bool(eff_secret)

    toml_has_id, toml_has_secret = _read_modal_toml_auth()
    if toml_has_id or toml_has_secret:
        return None, None, "modal.toml", toml_has_id, toml_has_secret

    return None, None, "none", False, False


def _prepare_modal_env(
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
) -> Dict[str, str]:
    """Prepare a subprocess environment with Modal tokens loaded from args, env, or ``.env``.

    Sets ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` only when resolved and never logs tokens.
    """
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    if not env.get("MODAL_IMAGE_BUILDER_VERSION", "").strip():
        env["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"

    eff_id, eff_secret, _source, _has_id, _has_secret = _resolve_modal_auth(
        token_id=token_id,
        token_secret=token_secret,
    )
    if eff_id:
        env["MODAL_TOKEN_ID"] = eff_id
    if eff_secret:
        env["MODAL_TOKEN_SECRET"] = eff_secret
    return env


def _sanitize_modal_text(text: str, *secrets: Optional[str]) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub("", text or "")
    for secret in secrets:
        if secret and len(secret) >= 3:
            cleaned = cleaned.replace(secret, "***")
    return cleaned.strip()


@contextlib.contextmanager
def _temporary_modal_env(
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
) -> Iterator[Tuple[Optional[str], Optional[str]]]:
    """Temporarily expose resolved Modal env tokens for in-process SDK calls, then restore."""
    eff_id, eff_secret, _source, _has_id, _has_secret = _resolve_modal_auth(
        token_id=token_id,
        token_secret=token_secret,
    )
    prev_id = os.environ.get("MODAL_TOKEN_ID")
    prev_secret = os.environ.get("MODAL_TOKEN_SECRET")
    try:
        if eff_id:
            os.environ["MODAL_TOKEN_ID"] = eff_id
        if eff_secret:
            os.environ["MODAL_TOKEN_SECRET"] = eff_secret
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


def check_modal_status(
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
    app_name: str = DEFAULT_MODAL_APP_NAME,
    function_name: str = DEFAULT_MODAL_FUNCTION_NAME,
    check_deployed: bool = False,
) -> ModalAuthStatus:
    """Inspect Modal SDK installation, credential availability, and optional deployment status.

    Never exposes raw token strings in any field, ``to_dict()``, or ``str()``.
    """
    sdk_installed, sdk_version = _detect_modal_sdk()
    eff_id, eff_secret, auth_source, has_id, has_secret = _resolve_modal_auth(
        token_id=token_id,
        token_secret=token_secret,
    )

    deployed: Optional[bool] = None
    detail = ""

    if not sdk_installed:
        detail = "Modal SDK ('modal') is not installed. Install with: uv sync --extra modal"
    elif not (has_id and has_secret):
        detail = (
            "Modal credentials incomplete or missing. Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET "
            "in .env or configure ~/.modal.toml via 'modal token new'."
        )
    elif check_deployed:
        try:
            with _temporary_modal_env(token_id=token_id, token_secret=token_secret):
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
    )


def deploy_modal_worker(
    worker_path: Optional[Path] = None,
    token_id: Optional[str] = None,
    token_secret: Optional[str] = None,
    timeout: int = 900,
) -> Tuple[bool, str]:
    """Deploy ``modal_app/mineru_worker.py`` using ``python -m modal deploy``."""
    target = (
        nfc_path(Path(worker_path)).expanduser().resolve()
        if worker_path is not None
        else DEFAULT_MODAL_WORKER_PATH.resolve()
    )
    if not target.is_file():
        return False, f"Modal worker file not found: {target}"

    eff_id, eff_secret, _source, _has_id, _has_secret = _resolve_modal_auth(
        token_id=token_id,
        token_secret=token_secret,
    )
    env = _prepare_modal_env(token_id=token_id, token_secret=token_secret)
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
    1. Pre-flight validates PDFs, tier, and ``.done`` resume markers (100% compatible with
       Colab runs) BEFORE importing or invoking Modal.
    2. Skips already-completed chapters with zero Modal SDK calls.
    3. Invokes ``modal.Function.from_name(app_name, function_name)``:
       - Single pending PDF -> ``fn.remote(...)``
       - Multiple pending PDFs -> bounded ``max_parallel``-sized chunks via
         ``fn.map(..., return_exceptions=True)`` so RAM stays bounded, healthy chapters
         write ``.done`` immediately, and partial failures never discard healthy outputs.
    4. Ingests each returned ZIP payload through ``ingest_colab_output()`` (SHA-256 image
       dedup + NFC links) and writes ``.done`` immediately.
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
    items_by_index: Dict[int, Tuple[Path, ConsolidateResult]] = {}
    failed_items: List[Tuple[Path, str]] = []
    pending_indices: List[int] = []
    warnings: List[str] = []

    # Compute collision-free per-item output directories before touching Modal.
    item_out_dirs: Dict[int, Path] = {}
    used_out_stems: set[str] = set()
    use_flat = bool(options.flat_output and total == 1)
    for idx, pdf in enumerate(normalized_pdfs):
        stem = nfc_str(pdf.stem)
        if use_flat:
            item_out_dirs[idx] = dest_root
        else:
            dir_stem = stem
            suffix_n = 2
            while dir_stem.lower() in used_out_stems:
                dir_stem = f"{stem}_{suffix_n:02d}"
                suffix_n += 1
            used_out_stems.add(dir_stem.lower())
            item_out_dirs[idx] = dest_root / dir_stem

    # Check .done resume markers BEFORE importing or calling Modal.
    for idx, pdf in enumerate(normalized_pdfs):
        stem = nfc_str(pdf.stem)
        item_out_dir = item_out_dirs[idx]
        if options.resume and (item_out_dir / _DONE_MARKER_NAME).is_file():
            res = _load_resume_result(item_out_dir, stem)
            items_by_index[idx] = (pdf, res)
            log_info(
                f"[modal-runner] Skipping already completed item ({idx + 1}/{total}): {pdf.name}"
            )
            if progress_cb:
                progress_cb(idx + 1, total, f"skipped (resume): {pdf.name}")
        else:
            pending_indices.append(idx)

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

    eff_id, eff_secret, _auth_source, has_id, has_secret = _resolve_modal_auth(
        token_id=options.token_id,
        token_secret=options.token_secret,
    )
    if not (has_id and has_secret):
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
            _write_resume_marker(item_out_dir, con_res)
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
        with _temporary_modal_env(token_id=options.token_id, token_secret=options.token_secret):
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
                log_info(
                    f"[modal-runner] Dispatching {pdf.name} to Modal "
                    f"{app_name}/{function_name} (tier={tier_norm})..."
                )
                try:
                    payload = fn.remote(
                        pdf.read_bytes(),
                        pdf.name,
                        tier_norm,
                        options.language,
                        pages_per_split,
                    )
                    _ingest_remote_payload(idx, pdf, payload)
                except Exception as exc:
                    _record_failure(idx, pdf, exc)
            else:
                for batch_start in range(0, len(pending_indices), max_parallel):
                    batch_indices = pending_indices[batch_start : batch_start + max_parallel]
                    batch_pdfs = [normalized_pdfs[i] for i in batch_indices]

                    if len(batch_indices) == 1:
                        idx = batch_indices[0]
                        pdf = batch_pdfs[0]
                        log_info(
                            f"[modal-runner] Dispatching {pdf.name} to Modal "
                            f"{app_name}/{function_name} (tier={tier_norm})..."
                        )
                        try:
                            payload = fn.remote(
                                pdf.read_bytes(),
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
                    pdf_bytes_list = [p.read_bytes() for p in batch_pdfs]
                    filenames = [p.name for p in batch_pdfs]
                    tiers = [tier_norm] * len(batch_indices)
                    languages = [options.language] * len(batch_indices)
                    splits = [pages_per_split] * len(batch_indices)

                    seen_in_batch: set[int] = set()
                    try:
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
                        # Record failure for any items in the current batch not yet processed.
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
    ) -> None:
        super().__init__(config=config)
        self.modal_opts = modal_opts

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

        reader = open_pdf(in_path, password=options.password)
        total_pages = len(reader.pages)
        prep_tmp: Optional[Path] = None
        upload_pdfs: List[Path] = [in_path]
        selected_pages = total_pages

        try:
            if options.pages:
                prep_tmp = Path(tempfile.mkdtemp(prefix="mineru_modal_prep_"))
                sliced_pdf, selected_pages = slice_pdf(
                    in_path,
                    options.pages,
                    prep_tmp / in_path.name,
                    password=options.password,
                )
                upload_pdfs = [sliced_pdf]
            elif options.by_chapters:
                prep_tmp = Path(tempfile.mkdtemp(prefix="mineru_modal_prep_"))
                upload_pdfs, selected_pages = split_pdf(
                    in_path,
                    pages_per_split=options.pages_per_split,
                    out_dir=prep_tmp,
                    by_chapters=True,
                    password=options.password,
                )
            elif reader.is_encrypted:
                # Decrypt locally before sending bytes so remote PdfReader succeeds cleanly.
                prep_tmp = Path(tempfile.mkdtemp(prefix="mineru_modal_prep_"))
                decrypted_pdf = prep_tmp / in_path.name
                writer = PdfWriter()
                for page in reader.pages:
                    writer.add_page(page)
                with open(decrypted_pdf, "wb") as fh:
                    writer.write(fh)
                upload_pdfs = [decrypted_pdf]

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
            tier = str(
                options.extra.get("tier")
                or options.local_mode
                or (base_opts.tier if base_opts else None)
                or getattr(modal_cfg, "tier", None)
                or "standard"
            )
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
                flat_output=(len(upload_pdfs) == 1),
                token_id=token_id,
                token_secret=token_secret,
            )
            remote_res = run_mineru_on_modal(upload_pdfs, dest_dir, opts=run_opts)
        finally:
            if prep_tmp is not None:
                shutil.rmtree(prep_tmp, ignore_errors=True)

        if not remote_res.items:
            raise ModalRunnerError(f"Modal run returned no outputs for {in_path.name}")

        if len(remote_res.items) == 1:
            _, con_res = remote_res.items[0]
            return ExtractResult(
                backend=self.name,
                input_path=in_path,
                output_dir=con_res.output_dir,
                markdown_files=con_res.markdown_files,
                merged_markdown=con_res.merged_markdown,
                images_dir=con_res.images_dir,
                total_pages=selected_pages,
                parts=[
                    PartResult(index=i, name=p.name, md_path=p, status="done")
                    for i, p in enumerate(con_res.markdown_files, start=1)
                ],
                images_total=con_res.images_total,
                images_deduplicated=con_res.images_deduplicated,
                warnings=list(remote_res.warnings),
                metadata={
                    "app_name": remote_res.app_name,
                    "function_name": remote_res.function_name,
                    "tier": remote_res.tier,
                    "elapsed_seconds": remote_res.elapsed_seconds,
                },
            )

        all_mds = [p for _, cr in remote_res.items for p in cr.markdown_files]
        return ExtractResult(
            backend=self.name,
            input_path=in_path,
            output_dir=dest_dir,
            markdown_files=all_mds,
            merged_markdown=all_mds[0] if all_mds else None,
            images_dir=dest_dir / "images",
            total_pages=selected_pages,
            parts=[
                PartResult(index=i, name=p.name, md_path=p, status="done")
                for i, p in enumerate(all_mds, start=1)
            ],
            images_total=sum(cr.images_total for _, cr in remote_res.items),
            images_deduplicated=sum(cr.images_deduplicated for _, cr in remote_res.items),
            warnings=list(remote_res.warnings),
            metadata={
                "app_name": remote_res.app_name,
                "function_name": remote_res.function_name,
                "tier": remote_res.tier,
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
    "check_modal_status",
    "deploy_modal_worker",
    "run_mineru_on_modal",
    "ModalExtractionBackend",
]
