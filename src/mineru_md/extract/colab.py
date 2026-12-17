"""Stage 1 Colab Backend: MinerU 4.4+ .ipynb generator, ZIP/dir ingest, and automated google-colab-cli GPU runner."""

from __future__ import annotations

import atexit
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pypdf import PdfWriter

from mineru_md.config import AppConfig
from mineru_md.extract.base import (
    ExtractOptions,
    ExtractionBackend,
    ExtractResult,
    PartResult,
    VALID_MINERU_TIERS,
    build_mineru_cli_command,
)
from mineru_md.extract.consolidator import (
    ConsolidateOptions,
    ConsolidateResult,
    consolidate_directory,
    extract_zip_safe,
)
from mineru_md.extract.pdf_ops import open_pdf, slice_pdf, split_pdf
from mineru_md.logging_utils import log_info, log_warn, nfc_path, nfc_str

VALID_COLAB_GPUS = ("T4", "L4", "A100", "V100", "G4", "H100")
VALID_REMOTE_COLAB_GPUS = ("T4", "L4", "G4", "H100", "A100")
VALID_COLAB_TIERS = VALID_MINERU_TIERS

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_BALANCE_RE = re.compile(r"Current\s+balance\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_USAGE_RATE_RE = re.compile(r"Usage\s+rate\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_ACTIVE_ASSIGNMENTS_RE = re.compile(r"Active\s+assignments\s*:\s*(\d+)", re.IGNORECASE)
_UNSAFE_REMOTE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DONE_MARKER_NAME = ".done"
_TRANSIENT_EXEC_ERR_TOKENS = (
    "timed out",
    "timeout",
    "websocket",
    "connection",
    "disconnected",
    "broken pipe",
    "reset by peer",
    "eof",
    "kernel died",
    "kernel is not ready",
    "no output for",
)
_CAPACITY_ERR_TOKENS = (
    "503",
    "service unavailable",
    "unavailable",
    "no gpu",
    "cannot assign",
    "unable to assign",
    "capacity",
    "try again",
    "rate limit",
    "too many requests",
    "429",
    "resource exhausted",
    "exhausted",
    "no backend",
    "timeout",
)
_FATAL_PROVISION_ERR_TOKENS = (
    "unauthenticated",
    "unauthorized",
    "401",
    "403",
    "forbidden",
    "login",
    "not logged in",
    "sign in",
    "not found",
    "invalid gpu",
    "unknown gpu",
    "invalid argument",
    "unrecognized arguments",
)


class ColabRunnerError(RuntimeError):
    """Raised when automated remote Google Colab CLI execution fails."""


class ColabWallTimeoutError(ColabRunnerError):
    """Raised when a local wall-clock timeout kills a remote Colab command."""


@dataclass
class ColabAuthStatus:
    """Authentication and compute-unit status reported by ``colab usage``."""

    installed: bool
    binary_path: Optional[Path] = None
    logged_in: bool = False
    balance_cu: Optional[float] = None
    usage_rate: Optional[float] = None
    active_assignments: Optional[int] = None
    raw_message: str = ""


@dataclass
class ColabRunOptions:
    """Configuration for automated remote MinerU execution via ``google-colab-cli``."""

    gpu: str = "L4"
    tier: str = "standard"
    language: str = "en"
    session_name: Optional[str] = None
    keep_session: bool = False
    stop_reused_session: bool = False
    resume: bool = True
    flat_output: bool = False
    mineru_version: str = ">=4.4"
    pages_per_split: int = 25
    merge: bool = True
    legacy_img_names: bool = False
    dedup_images: bool = True
    timeout_per_part: int = 600
    install_timeout: int = 900
    exec_idle_timeout: int = 180
    provision_retry_interval: int = 60
    provision_max_wait: int = 0
    fallback_gpu: Optional[str] = None


@dataclass
class ColabRemoteResult:
    """Result summary for an automated ``run_mineru_on_colab()`` batch run."""

    session_name: str
    gpu: str
    tier: str
    session_stopped: bool
    items: List[Tuple[Path, ConsolidateResult]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)


def _colab_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def find_colab_cli() -> Optional[Path]:
    """Locate the ``colab`` CLI binary, checking the active Python env Scripts/bin dir first."""
    exe_dir = Path(sys.executable).resolve().parent
    names = ("colab.exe", "colab") if os.name == "nt" else ("colab", "colab.exe")
    for name in names:
        candidate = exe_dir / name
        if candidate.is_file():
            return candidate

    for name in ("colab", "colab-cli"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def check_colab_auth(
    colab_bin: Optional[Path] = None,
    *,
    timeout: int = 15,
) -> ColabAuthStatus:
    """Inspect ``google-colab-cli`` install, login status, and compute-unit balance via ``colab usage``."""
    binary = Path(colab_bin) if colab_bin is not None else find_colab_cli()
    if binary is None or not str(binary):
        return ColabAuthStatus(
            installed=False,
            binary_path=None,
            logged_in=False,
            raw_message="google-colab-cli ('colab') is not installed.",
        )

    try:
        proc = subprocess.run(
            [str(binary), "usage"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_colab_env(),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ColabAuthStatus(
            installed=True,
            binary_path=binary,
            logged_in=False,
            raw_message="colab usage timed out (likely waiting for OAuth login).",
        )
    except OSError as exc:
        return ColabAuthStatus(
            installed=False,
            binary_path=binary,
            logged_in=False,
            raw_message=f"Failed to invoke colab CLI: {exc}",
        )

    stdout_clean = _ANSI_ESCAPE_RE.sub("", proc.stdout or "").strip()
    stderr_clean = _ANSI_ESCAPE_RE.sub("", proc.stderr or "").strip()
    combined = "\n".join(part for part in (stdout_clean, stderr_clean) if part).strip()

    if proc.returncode != 0:
        return ColabAuthStatus(
            installed=True,
            binary_path=binary,
            logged_in=False,
            raw_message=(stderr_clean or stdout_clean or f"colab usage exited with rc={proc.returncode}")[:400],
        )

    bal_match = _BALANCE_RE.search(combined)
    rate_match = _USAGE_RATE_RE.search(combined)
    active_match = _ACTIVE_ASSIGNMENTS_RE.search(combined)

    balance_cu = float(bal_match.group(1)) if bal_match else None
    usage_rate = float(rate_match.group(1)) if rate_match else None
    active_assignments = int(active_match.group(1)) if active_match else None

    low = combined.lower()
    auth_error = any(tok in low for tok in ("401", "403", "unauthorized", "not logged in", "sign in"))
    logged_in = (not auth_error) and (
        balance_cu is not None or active_assignments is not None or usage_rate is not None
    )

    return ColabAuthStatus(
        installed=True,
        binary_path=binary,
        logged_in=logged_in,
        balance_cu=balance_cu,
        usage_rate=usage_rate,
        active_assignments=active_assignments,
        raw_message=combined[:400],
    )


def _md_cell(source_lines: List[str]) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source_lines[:-1]] + ([source_lines[-1]] if source_lines else []),
    }


def _code_cell(source_lines: List[str]) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source_lines[:-1]] + ([source_lines[-1]] if source_lines else []),
    }


def generate_colab_notebook(
    output_path: Path,
    gpu: str = "L4",
    tier: str = "standard",
    drive_input_dir: str = "/content/drive/MyDrive/mineru_in",
    drive_output_dir: str = "/content/drive/MyDrive/mineru_out",
    language: str = "ch",
    pages_per_split: int = 25,
    mineru_version: str = ">=4.4",
) -> Path:
    """Generate a valid, ready-to-run Google Colab ``.ipynb`` for MinerU 4.4+ batch extraction."""
    gpu_norm = (gpu or "L4").strip().upper()
    if gpu_norm not in VALID_COLAB_GPUS:
        raise ValueError(
            f"Unsupported Colab GPU {gpu!r}. Choose from: {', '.join(VALID_COLAB_GPUS)}."
        )
    tier_norm = (tier or "standard").strip().lower()
    if tier_norm not in VALID_COLAB_TIERS:
        raise ValueError(
            f"Unsupported MinerU tier/mode {tier!r}. Choose from: {', '.join(VALID_COLAB_TIERS)}."
        )

    notebook: Dict[str, Any] = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": gpu_norm,
                "name": nfc_path(output_path).name,
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": [
            _md_cell(
                [
                    f"# MinerU 4.4+ Batch PDF -> Markdown ({gpu_norm} / `{tier_norm}`)",
                    "",
                    "Generated by `mineru-pdf-markdown`.",
                    "",
                    "### Workflow",
                    f"1. Upload your PDF (or split PDFs) into `{drive_input_dir}` on Google Drive.",
                    "2. Select a GPU runtime (`Runtime -> Change runtime type -> "
                    f"{gpu_norm} GPU`) and run all cells.",
                    "3. Download the exported `mineru_output.zip` (or copy it from Drive).",
                    "4. Ingest locally with:",
                    "   ```bash",
                    "   mineru-md colab ingest mineru_output.zip -o ./book_mineru",
                    "   ```",
                ]
            ),
            _code_cell(
                [
                    "# 1. Check GPU & Python environment",
                    "!nvidia-smi",
                    "import sys",
                    "print('Python:', sys.version)",
                ]
            ),
            _code_cell(
                [
                    "# 2. Mount Google Drive",
                    "from google.colab import drive",
                    "drive.mount('/content/drive')",
                ]
            ),
            _code_cell(
                [
                    "# 3. Install MinerU 4.4+ and pypdf",
                    f"!pip install -U 'mineru[all]{mineru_version}' pypdf",
                ]
            ),
            _code_cell(
                [
                    "# 4. Configuration",
                    "from pathlib import Path",
                    "",
                    f"INPUT_DIR = Path({drive_input_dir!r})",
                    f"OUTPUT_DIR = Path({drive_output_dir!r})",
                    f"MODE = {tier_norm!r}          # standard | advanced | basic | flash",
                    f"LANGUAGE = {language!r}",
                    f"PAGES_PER_SPLIT = {int(pages_per_split)}",
                    "ZIP_EXPORT_PATH = OUTPUT_DIR.parent / 'mineru_output.zip'",
                    "",
                    "INPUT_DIR.mkdir(parents=True, exist_ok=True)",
                    "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)",
                    "print('Input PDFs:', sorted(p.name for p in INPUT_DIR.glob('*.pdf')))",
                ]
            ),
            _code_cell(
                [
                    "# 5. Batch parse folder with automatic splitting & resume (.done sentinel)",
                    "import shutil",
                    "import subprocess",
                    "from pypdf import PdfReader, PdfWriter",
                    "",
                    "SPLIT_DIR = Path('/content/mineru_splits')",
                    "SPLIT_DIR.mkdir(parents=True, exist_ok=True)",
                    "",
                    "def prepare_parts(pdf_path: Path, max_pages: int):",
                    "    reader = PdfReader(str(pdf_path))",
                    "    total = len(reader.pages)",
                    "    if total <= max_pages:",
                    "        return [pdf_path]",
                    "    parts = []",
                    "    for idx, start in enumerate(range(0, total, max_pages), start=1):",
                    "        writer = PdfWriter()",
                    "        for p in range(start, min(start + max_pages, total)):",
                    "            writer.add_page(reader.pages[p])",
                    "        out_p = SPLIT_DIR / f'{pdf_path.stem}_part_{idx:03d}.pdf'",
                    "        with open(out_p, 'wb') as f:",
                    "            writer.write(f)",
                    "        parts.append(out_p)",
                    "    return parts",
                    "",
                    "cli_bin = shutil.which('mineru-kit') or shutil.which('mineru')",
                    "assert cli_bin, 'mineru / mineru-kit CLI not found after install!'",
                    "",
                    "pdfs = sorted(INPUT_DIR.glob('*.pdf'))",
                    "assert pdfs, f'No PDF files found in {INPUT_DIR}'",
                    "",
                    "for pdf in pdfs:",
                    "    for part in prepare_parts(pdf, PAGES_PER_SPLIT):",
                    "        part_out = OUTPUT_DIR / part.stem",
                    "        done_flag = part_out / '.done'",
                    "        if done_flag.exists():",
                    "            print(f'[SKIP/RESUME] {part.name}')",
                    "            continue",
                    "        part_out.mkdir(parents=True, exist_ok=True)",
                    "        if 'mineru-kit' in Path(cli_bin).name:",
                    "            cmd = [cli_bin, 'parse', str(part), '-o', str(part_out), '--tier', MODE]",
                    "        else:",
                    "            cmd = [cli_bin, '-p', str(part), '-o', str(part_out), '-l', LANGUAGE]",
                    "        print('Running:', ' '.join(cmd))",
                    "        subprocess.run(cmd, check=True)",
                    "        done_flag.write_text('ok\\n', encoding='utf-8')",
                    "print('Batch extraction complete!')",
                ]
            ),
            _code_cell(
                [
                    "# 6. Export consolidated ZIP archive (and trigger optional browser download)",
                    "import zipfile",
                    "",
                    "with zipfile.ZipFile(ZIP_EXPORT_PATH, 'w', compression=zipfile.ZIP_DEFLATED) as zf:",
                    "    for file_path in sorted(OUTPUT_DIR.rglob('*')):",
                    "        if file_path.is_file() and file_path.name != '.done':",
                    "            zf.write(file_path, arcname=file_path.relative_to(OUTPUT_DIR))",
                    "",
                    "print('Exported ZIP:', ZIP_EXPORT_PATH, f'({ZIP_EXPORT_PATH.stat().st_size / 1e6:.2f} MB)')",
                    "# Uncomment below to download directly from browser:",
                    "# from google.colab import files",
                    "# files.download(str(ZIP_EXPORT_PATH))",
                ]
            ),
        ],
    }

    dest = nfc_path(output_path).expanduser()
    if dest.suffix.lower() != ".ipynb":
        dest = dest.with_suffix(".ipynb")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def ingest_colab_output(
    source_zip_or_dir: Path,
    out_dir: Path,
    opts: Optional[ConsolidateOptions] = None,
) -> ConsolidateResult:
    """Ingest a Colab-exported ZIP archive or extracted directory directly into the consolidator."""
    src = nfc_path(source_zip_or_dir).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Colab output source not found: {src}")

    if src.is_file() and src.suffix.lower() == ".zip":
        temp_dir = Path(tempfile.mkdtemp(prefix="mineru_colab_ingest_"))
        try:
            extract_zip_safe(src, temp_dir)
            con_opts = opts or ConsolidateOptions(output_stem=nfc_str(src.stem))
            if not con_opts.output_stem:
                con_opts = ConsolidateOptions(
                    merge=con_opts.merge,
                    output_stem=nfc_str(src.stem),
                    legacy_img_names=con_opts.legacy_img_names,
                    dedup_images=con_opts.dedup_images,
                    images_subdir=con_opts.images_subdir,
                    include_part_markers=con_opts.include_part_markers,
                )
            return consolidate_directory(temp_dir, out_dir, opts=con_opts)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    if src.is_dir():
        return consolidate_directory(src, out_dir, opts=opts)

    raise ValueError(f"Expected a .zip archive or directory for Colab ingest, got: {src}")


def run_colab_cli_hook(
    notebook_path: Path,
    extra_args: Optional[List[str]] = None,
) -> Tuple[bool, str]:
    """Optional hook invoking ``colab-cli`` if installed on PATH."""
    cli = shutil.which("colab-cli") or shutil.which("colab")
    if not cli:
        return (
            False,
            "colab-cli is not installed; upload the generated .ipynb to Google Colab manually.",
        )
    cmd = [cli, "open-nb", str(notebook_path)] + list(extra_args or [])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode == 0:
        return True, (proc.stdout or "Opened notebook via colab-cli.").strip()
    return False, f"colab-cli failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:300]}"


def _sanitize_remote_stem(stem: str, index: int) -> str:
    cleaned = _UNSAFE_REMOTE_RE.sub("_", stem).strip("._-")
    if not cleaned:
        cleaned = f"doc_{index:03d}"
    return cleaned[:72]


def _run_colab_cmd(
    cmd: List[str],
    *,
    timeout: Optional[int] = None,
    step_label: str = "colab",
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    if stream_output:
        return _run_colab_cmd_streaming(cmd, timeout=timeout, step_label=step_label)

    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_colab_env(),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ColabWallTimeoutError(
            f"{step_label} wall-clock timed out after {timeout}s: {' '.join(cmd)}"
        ) from exc
    except OSError as exc:
        raise ColabRunnerError(f"{step_label} failed to launch: {exc}") from exc

    if proc.returncode != 0:
        detail = _ANSI_ESCAPE_RE.sub("", (proc.stderr or proc.stdout or "").strip())
        raise ColabRunnerError(
            f"{step_label} failed (rc={proc.returncode}): {detail[:600]}"
        )
    return proc


def _run_colab_cmd_streaming(
    cmd: List[str],
    *,
    timeout: Optional[int] = None,
    step_label: str = "colab",
) -> subprocess.CompletedProcess[str]:
    """Run a ``colab`` subprocess while streaming combined stdout/stderr live to logs."""
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=_colab_env(),
        )
    except OSError as exc:
        raise ColabRunnerError(f"{step_label} failed to launch: {exc}") from exc

    lines: List[str] = []

    def _drain() -> None:
        if proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                clean = _ANSI_ESCAPE_RE.sub("", raw_line).rstrip("\r\n")
                lines.append(clean)
                if clean.strip():
                    log_info(f"[colab-remote] {clean}")
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()

    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.SubprocessError:
            pass
        reader.join(timeout=2.0)
        tail = "\n".join(lines[-20:]).strip()
        suffix = f" Last output:\n{tail[:400]}" if tail else ""
        raise ColabWallTimeoutError(
            f"{step_label} wall-clock timed out after {timeout}s: {' '.join(cmd)}{suffix}"
        ) from exc
    except BaseException:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.SubprocessError:
            pass
        reader.join(timeout=2.0)
        raise

    reader.join(timeout=5.0)
    combined = "\n".join(lines).strip()
    if returncode != 0:
        tail = "\n".join(lines[-30:]).strip()
        raise ColabRunnerError(
            f"{step_label} failed (rc={returncode}): {tail[:600]}"
        )
    return subprocess.CompletedProcess(cmd, returncode, stdout=combined, stderr="")


def _restart_colab_kernel(colab_bin: Path, session_name: str) -> Tuple[bool, str]:
    """Restart the remote Jupyter kernel cleanly via ``colab restart-kernel -s <session>``."""
    try:
        proc = subprocess.run(
            [str(colab_bin), "restart-kernel", "-s", session_name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_colab_env(),
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    msg = _ANSI_ESCAPE_RE.sub("", (proc.stdout or proc.stderr or "").strip())
    if proc.returncode == 0:
        return True, msg or f"Restarted kernel on session {session_name}"
    return False, f"rc={proc.returncode}: {msg[:300]}"


def _is_transient_exec_error(exc: ColabRunnerError) -> bool:
    if isinstance(exc, ColabWallTimeoutError):
        return False
    low = str(exc).lower()
    if "wall-clock timed out" in low or "wall_timeout" in low:
        return False
    return any(tok in low for tok in _TRANSIENT_EXEC_ERR_TOKENS)


def _is_transient_provision_error(exc: ColabRunnerError) -> bool:
    """Return True if a ``colab new`` failure is a transient 503/capacity error worth retrying."""
    if isinstance(exc, ColabWallTimeoutError):
        return False
    low = str(exc).lower()
    if any(tok in low for tok in _FATAL_PROVISION_ERR_TOKENS):
        return False
    return any(tok in low for tok in _CAPACITY_ERR_TOKENS)


def _run_colab_cmd_with_retry(
    cmd: List[str],
    *,
    timeout: Optional[int] = None,
    step_label: str = "colab",
    max_retries: int = 2,
    retry_delay: float = 2.0,
) -> subprocess.CompletedProcess[str]:
    """Run a non-streaming ``colab`` command (upload/download) with transient retry/backoff."""
    attempt = 0
    while True:
        try:
            return _run_colab_cmd(cmd, timeout=timeout, step_label=step_label, stream_output=False)
        except ColabRunnerError as exc:
            if attempt >= max_retries or not _is_transient_exec_error(exc):
                raise
            attempt += 1
            delay = retry_delay * attempt
            log_warn(
                f"[colab-runner] {step_label} hit transient error ({exc}); "
                f"retrying ({attempt}/{max_retries}) in {delay:.1f}s..."
            )
            time.sleep(delay)


def _exec_colab_script_with_retry(
    colab_bin: Path,
    session_name: str,
    script_path: Path,
    *,
    idle_timeout: int,
    wall_timeout: int,
    step_label: str,
    max_retries: int = 1,
) -> subprocess.CompletedProcess[str]:
    """Execute a local Python script on Colab with finite idle timeout, live streaming, and 1x kernel-restart retry."""
    effective_idle = max(30, int(idle_timeout))
    cmd = [
        str(colab_bin),
        "exec",
        "-s",
        session_name,
        "-f",
        str(script_path),
        "--timeout",
        str(effective_idle),
    ]
    attempt = 0
    while True:
        try:
            return _run_colab_cmd(
                cmd,
                timeout=wall_timeout,
                step_label=step_label,
                stream_output=True,
            )
        except ColabWallTimeoutError:
            # Wall-clock timeout is NOT a transient websocket/idle glitch; do not blindly restart and re-run.
            raise
        except ColabRunnerError as exc:
            if attempt >= max_retries or not _is_transient_exec_error(exc):
                raise
            attempt += 1
            log_warn(
                f"[colab-runner] {step_label} hit transient idle/connection error ({exc}); "
                f"restarting kernel on '{session_name}' and retrying ({attempt}/{max_retries})..."
            )
            ok, msg = _restart_colab_kernel(colab_bin, session_name)
            if not ok:
                log_warn(f"[colab-runner] Kernel restart warning on '{session_name}': {msg}")


def _session_exists(colab_bin: Path, session_name: str) -> bool:
    try:
        proc = subprocess.run(
            [str(colab_bin), "sessions"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_colab_env(),
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    out = _ANSI_ESCAPE_RE.sub("", proc.stdout or "")
    if "no active sessions" in out.lower():
        return False
    pattern = re.compile(rf"(?:^|\s){re.escape(session_name)}(?:\s|$)", re.MULTILINE)
    return bool(pattern.search(out))


def _stop_colab_session(
    colab_bin: Path,
    session_name: str,
    *,
    max_attempts: int = 3,
    retry_delays: Sequence[float] = (0.5, 1.5),
) -> Tuple[bool, str]:
    """Stop a Colab session with retry/backoff while deferring KeyboardInterrupt during teardown."""
    attempts = max(1, int(max_attempts))
    interrupted = False
    last_msg = ""

    for attempt in range(1, attempts + 1):
        try:
            proc = subprocess.run(
                [str(colab_bin), "stop", "-s", session_name],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_colab_env(),
                timeout=60,
                check=False,
            )
        except KeyboardInterrupt:
            interrupted = True
            last_msg = "interrupted during colab stop"
            # Retry once more to complete teardown even if user hit Ctrl+C twice.
            if attempt < attempts:
                continue
            break
        except (OSError, subprocess.SubprocessError) as exc:
            last_msg = str(exc)
        else:
            msg = _ANSI_ESCAPE_RE.sub("", (proc.stdout or proc.stderr or "").strip())
            if proc.returncode == 0:
                if interrupted:
                    raise KeyboardInterrupt("Interrupted during Colab teardown (session stopped).")
                return True, msg or f"Stopped session {session_name}"
            if "not found" in msg.lower() or "no active" in msg.lower():
                if interrupted:
                    raise KeyboardInterrupt("Interrupted during Colab teardown (session stopped).")
                return True, msg
            last_msg = f"rc={proc.returncode}: {msg[:300]}"

        if attempt < attempts:
            delay = retry_delays[min(attempt - 1, len(retry_delays) - 1)] if retry_delays else 0.5
            try:
                time.sleep(delay)
            except KeyboardInterrupt:
                interrupted = True

    if interrupted:
        raise KeyboardInterrupt(
            f"Interrupted during Colab teardown (last stop status: {last_msg})"
        )
    return False, last_msg


def _load_resume_result(item_out_dir: Path, expected_stem: str) -> ConsolidateResult:
    done_file = item_out_dir / _DONE_MARKER_NAME
    if done_file.is_file():
        try:
            data = json.loads(done_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "output_dir" in data:
                md_files = [Path(p) for p in data.get("markdown_files", [])]
                merged = Path(data["merged_markdown"]) if data.get("merged_markdown") else None
                images_dir = Path(data.get("images_dir", item_out_dir / "images"))
                return ConsolidateResult(
                    output_dir=Path(data["output_dir"]),
                    markdown_files=md_files,
                    merged_markdown=merged,
                    images_dir=images_dir,
                    parts_count=int(data.get("parts_count", max(1, len(md_files)))),
                    images_total=int(data.get("images_total", 0)),
                    images_unique=int(data.get("images_unique", 0)),
                    images_deduplicated=int(data.get("images_deduplicated", 0)),
                    missing_images=list(data.get("missing_images", [])),
                )
        except (OSError, ValueError, TypeError):
            pass

    md_files = sorted(item_out_dir.glob("*.md"))
    preferred = item_out_dir / f"{expected_stem}.md"
    merged = preferred if preferred.is_file() else (md_files[0] if md_files else None)
    images_dir = item_out_dir / "images"
    img_count = sum(1 for p in images_dir.iterdir() if p.is_file()) if images_dir.is_dir() else 0
    return ConsolidateResult(
        output_dir=item_out_dir,
        markdown_files=md_files,
        merged_markdown=merged,
        images_dir=images_dir,
        parts_count=max(1, len(md_files)),
        images_total=img_count,
        images_unique=img_count,
        images_deduplicated=0,
    )


def _write_resume_marker(item_out_dir: Path, con_res: ConsolidateResult) -> None:
    payload = {
        "output_dir": str(con_res.output_dir),
        "markdown_files": [str(p) for p in con_res.markdown_files],
        "merged_markdown": str(con_res.merged_markdown) if con_res.merged_markdown else None,
        "images_dir": str(con_res.images_dir),
        "parts_count": con_res.parts_count,
        "images_total": con_res.images_total,
        "images_unique": con_res.images_unique,
        "images_deduplicated": con_res.images_deduplicated,
        "missing_images": list(con_res.missing_images),
    }
    (item_out_dir / _DONE_MARKER_NAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _build_bootstrap_script(mineru_version: str) -> str:
    pkg_spec = f"mineru{mineru_version}" if mineru_version else "mineru"
    return f"""import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ["MINERU_UPDATE_CHECK_ENABLED"] = "false"

def _run_with_heartbeat(cmd, label, interval=30.0, check=True):
    stop_ev = threading.Event()
    t0 = time.monotonic()

    def _beat():
        while not stop_ev.wait(interval):
            elapsed = int(time.monotonic() - t0)
            print(f"[colab-runner] heartbeat: {{label}} still running ({{elapsed}}s)...", flush=True)

    thr = threading.Thread(target=_beat, daemon=True)
    thr.start()
    try:
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, check=check)
    finally:
        stop_ev.set()
        thr.join(timeout=1.0)

def _version_satisfies(installed_ver, spec_str):
    if not installed_ver:
        return False
    spec = (spec_str or "").strip()
    if not spec:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        return Version(installed_ver) in SpecifierSet(spec)
    except Exception:
        pass
    def _vtuple(v):
        nums = [int(x) for x in re.findall(r"\\d+", v)]
        return tuple(nums[:4]) if nums else (0,)
    inst = _vtuple(installed_ver)
    for clause in spec.split(","):
        c = clause.strip()
        if not c:
            continue
        m = re.match(r"^(>=|<=|==|!=|>|<)\\s*([0-9][0-9A-Za-z._-]*)$", c)
        if not m:
            continue
        op, target = m.group(1), _vtuple(m.group(2))
        n = max(len(inst), len(target))
        a = inst + (0,) * (n - len(inst))
        b = target + (0,) * (n - len(target))
        if op == ">=" and not (a >= b): return False
        if op == "<=" and not (a <= b): return False
        if op == "==" and not (a == b): return False
        if op == "!=" and not (a != b): return False
        if op == ">" and not (a > b): return False
        if op == "<" and not (a < b): return False
    return True

for d in ("/content/mineru_in", "/content/mineru_out", "/content/mineru_splits"):
    Path(d).mkdir(parents=True, exist_ok=True)

smi = shutil.which("nvidia-smi")
if smi:
    res = subprocess.run(
        [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        print("[colab-runner] GPU:", res.stdout.strip().splitlines()[0], flush=True)
    else:
        print("[colab-runner] nvidia-smi unavailable or no GPU attached.", flush=True)
else:
    print("[colab-runner] nvidia-smi not found (CPU runtime).", flush=True)

def _find_mineru_bin():
    for name in ("mineru-kit", "mineru"):
        found = shutil.which(name)
        if found:
            return found
        sib = Path(sys.executable).resolve().parent / name
        if sib.is_file():
            return str(sib)
    return None

REQ_SPEC = {json.dumps(mineru_version or "")}
has_bin = _find_mineru_bin() is not None
has_pypdf = importlib.util.find_spec("pypdf") is not None
installed_ver = None
try:
    installed_ver = importlib.metadata.version("mineru")
except importlib.metadata.PackageNotFoundError:
    installed_ver = None

if has_bin and has_pypdf and _version_satisfies(installed_ver, REQ_SPEC):
    print(f"[colab-runner] Reusing installed mineru {{installed_ver}} (matches {{REQ_SPEC or 'any'}}) and pypdf.", flush=True)
else:
    pkgs = [{json.dumps(pkg_spec)}, "pypdf"]
    print(f"[colab-runner] Installing {{pkgs}} (existing mineru={{installed_ver}})...", flush=True)
    uv_bin = shutil.which("uv")
    installed = False
    if uv_bin:
        rc = _run_with_heartbeat(
            [uv_bin, "pip", "install", "--system", "-U", *pkgs],
            "uv pip install mineru",
            check=False,
        ).returncode
        installed = rc == 0
    if not installed:
        _run_with_heartbeat(
            [sys.executable, "-m", "pip", "install", "-U", *pkgs],
            "pip install mineru",
            check=True,
        )

cli_bin = _find_mineru_bin()
if not cli_bin:
    raise RuntimeError("mineru-kit / mineru CLI not found on Colab VM after installation!")

try:
    ver = importlib.metadata.version("mineru")
except importlib.metadata.PackageNotFoundError:
    ver = "unknown"
print(f"[colab-runner] Ready: mineru={{ver}} cli={{cli_bin}}", flush=True)
"""


def _build_parse_script(
    *,
    remote_pdf: str,
    safe_stem: str,
    tier: str,
    language: str,
    pages_per_split: int,
    remote_out_dir: str,
    remote_zip: str,
    cleanup_paths: Sequence[str] = (),
    remote_split_dir: Optional[str] = None,
) -> str:
    split_dir_str = remote_split_dir or f"/content/mineru_splits/{safe_stem}"
    return f"""import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from pypdf import PdfReader, PdfWriter

os.environ["MINERU_UPDATE_CHECK_ENABLED"] = "false"

_TIMEOUT_BASE = float(os.environ.get("MINERU_COLAB_TIMEOUT_BASE", "60"))
_TIMEOUT_PER_PAGE = float(os.environ.get("MINERU_COLAB_TIMEOUT_PER_PAGE", "8"))
_TIMEOUT_MAX = float(os.environ.get("MINERU_COLAB_TIMEOUT_MAX", "300"))
_BASIC_TIMEOUT_BASE = float(os.environ.get("MINERU_COLAB_BASIC_TIMEOUT_BASE", "45"))
_BASIC_TIMEOUT_PER_PAGE = float(os.environ.get("MINERU_COLAB_BASIC_TIMEOUT_PER_PAGE", "6"))
_BASIC_TIMEOUT_MAX = float(os.environ.get("MINERU_COLAB_BASIC_TIMEOUT_MAX", "240"))
_FALLBACK_BASIC_TIMEOUT = float(os.environ.get("MINERU_COLAB_FALLBACK_BASIC_TIMEOUT", "90"))
_FALLBACK_FLASH_TIMEOUT = float(os.environ.get("MINERU_COLAB_FALLBACK_FLASH_TIMEOUT", "60"))
_VLM_HANG_THRESHOLD = int(os.environ.get("MINERU_COLAB_VLM_HANG_THRESHOLD", "2"))
_HEARTBEAT_INTERVAL = float(os.environ.get("MINERU_COLAB_HEARTBEAT_INTERVAL", "30"))
_PART_DIR_RE = re.compile(r"^p(\\d{{4}})_(\\d{{4}})$")

def _heartbeat_scope(label, interval=None):
    eff_interval = _HEARTBEAT_INTERVAL if interval is None else interval
    stop_ev = threading.Event()
    t0 = time.monotonic()

    def _beat():
        while not stop_ev.wait(eff_interval):
            elapsed = int(time.monotonic() - t0)
            print(f"[colab-runner] heartbeat: {{label}} still running ({{elapsed}}s)...", flush=True)

    thr = threading.Thread(target=_beat, daemon=True)
    thr.start()
    return stop_ev, thr

def _attach_win_job(proc):
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        if not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
            k32.CloseHandle(job)
            return None
        return (k32, job)
    except Exception:
        return None

def _close_win_job(job_ctx):
    if job_ctx is None:
        return
    k32, job = job_ctx
    try:
        k32.CloseHandle(job)
    except Exception:
        pass

def _win_kill_descendants(root_pid):
    try:
        import ctypes
        from ctypes import wintypes

        TH32CS_SNAPPROCESS = 0x00000002
        PROCESS_TERMINATE = 0x0001
        INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.POINTER(wintypes.ULONG)),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        k32 = ctypes.windll.kernel32
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
        k32.Process32FirstW.restype = wintypes.BOOL
        k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
        k32.Process32NextW.restype = wintypes.BOOL
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == INVALID_HANDLE_VALUE:
            return
        children_by_parent = {{}}
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                children_by_parent.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)

        to_kill = []
        queue = [root_pid]
        seen = {{root_pid}}
        while queue:
            cur = queue.pop(0)
            for child_pid in children_by_parent.get(cur, ()):
                if child_pid not in seen:
                    seen.add(child_pid)
                    to_kill.append(child_pid)
                    queue.append(child_pid)

        # Terminate deepest descendants first, then parent
        for pid in reversed(to_kill):
            h = k32.OpenProcess(PROCESS_TERMINATE, False, pid)
            if h:
                try:
                    k32.TerminateProcess(h, 1)
                finally:
                    k32.CloseHandle(h)
    except Exception:
        pass

def _kill_process_group(proc, job_ctx=None):
    if os.name != "nt":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    else:
        _win_kill_descendants(proc.pid)
        if job_ctx is not None:
            k32, job = job_ctx
            try:
                k32.TerminateJobObject(job, 1)
            except Exception:
                pass
    try:
        proc.kill()
    except OSError:
        pass

def _run_with_heartbeat(cmd, label, interval=None, timeout=None, check=True):
    stop_ev, thr = _heartbeat_scope(label, interval=interval)
    popen_kwargs = {{"stdin": subprocess.DEVNULL}}
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    else:
        create_pg = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if create_pg:
            popen_kwargs["creationflags"] = create_pg
    proc = subprocess.Popen(cmd, **popen_kwargs)
    job_ctx = _attach_win_job(proc)
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc, job_ctx)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        raise
    except BaseException:
        _kill_process_group(proc, job_ctx)
        try:
            proc.wait(timeout=10)
        except subprocess.SubprocessError:
            pass
        raise
    finally:
        _close_win_job(job_ctx)
        stop_ev.set()
        thr.join(timeout=1.0)
    if check and returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)
    return subprocess.CompletedProcess(cmd, returncode)

# Clean up previously downloaded remote artifacts to keep VM disk bounded across chapters.
for _old_path in {json.dumps(list(cleanup_paths))}:
    try:
        p_old = Path(_old_path)
        if p_old.is_file():
            p_old.unlink(missing_ok=True)
        elif p_old.is_dir():
            shutil.rmtree(p_old, ignore_errors=True)
    except OSError:
        pass

REMOTE_PDF = Path({json.dumps(remote_pdf)})
SAFE_STEM = {json.dumps(safe_stem)}
TIER = {json.dumps(tier)}
LANGUAGE = {json.dumps(language)}
PAGES_PER_SPLIT = max(1, {int(pages_per_split)})
OUT_DIR = Path({json.dumps(remote_out_dir)})
ZIP_PATH = Path({json.dumps(remote_zip)})
SPLIT_DIR = Path({json.dumps(split_dir_str)})

# If a prior attempt already finished creating a valid ZIP before websocket drop, reuse it!
if ZIP_PATH.is_file() and ZIP_PATH.stat().st_size > 0:
    try:
        with zipfile.ZipFile(ZIP_PATH, "r") as _zf_chk:
            if any(name.lower().endswith(".md") for name in _zf_chk.namelist()):
                size_mb = ZIP_PATH.stat().st_size / 1e6
                print(f"[colab-runner] Reusing completed archive {{ZIP_PATH}} ({{size_mb:.2f}} MB)", flush=True)
                sys.exit(0)
    except zipfile.BadZipFile:
        ZIP_PATH.unlink(missing_ok=True)

if not REMOTE_PDF.is_file():
    raise FileNotFoundError(f"Uploaded PDF missing on Colab VM: {{REMOTE_PDF}}")

# Preserve existing completed parts in OUT_DIR for per-part resume across websocket drops.
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

def _find_cli():
    for name in ("mineru-kit", "mineru"):
        found = shutil.which(name)
        if found:
            return name, found
        sib = Path(sys.executable).resolve().parent / name
        if sib.is_file():
            return name, str(sib)
    raise RuntimeError("mineru-kit / mineru CLI not found on Colab VM")

cli_kind, cli_bin = _find_cli()
active_tier = TIER
vlm_hang_count = 0

reader = PdfReader(str(REMOTE_PDF))
total_pages = len(reader.pages)
print(
    f"[colab-runner] Parsing {{REMOTE_PDF.name}} ({{total_pages}} pages) via {{cli_kind}} tier={{TIER}} split={{PAGES_PER_SPLIT}}",
    flush=True,
)

def _calc_part_timeout(n, tier_name):
    if cli_kind == "mineru-kit" and tier_name == "basic":
        return min(_BASIC_TIMEOUT_MAX, _BASIC_TIMEOUT_BASE + n * _BASIC_TIMEOUT_PER_PAGE)
    return min(_TIMEOUT_MAX, _TIMEOUT_BASE + n * _TIMEOUT_PER_PAGE)

def _is_part_done(part_dir):
    return (part_dir / ".part_done").is_file() and any(part_dir.rglob("*.md"))

def _completed_subranges(start, end):
    found = []
    if not OUT_DIR.is_dir():
        return found
    for child in sorted(OUT_DIR.iterdir()):
        if not child.is_dir():
            continue
        m = _PART_DIR_RE.match(child.name)
        if not m:
            continue
        s = int(m.group(1)) - 1
        e = int(m.group(2))
        if start <= s < e <= end and _is_part_done(child):
            found.append((s, e))
    found.sort()
    return found

def _materialize_range_pdf(start, end):
    if start == 0 and end == total_pages:
        return REMOTE_PDF
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    part_pdf = SPLIT_DIR / f"{{SAFE_STEM}}_p{{start + 1:04d}}_{{end:04d}}.pdf"
    writer = PdfWriter()
    for p in range(start, end):
        writer.add_page(reader.pages[p])
    with open(part_pdf, "wb") as fh:
        writer.write(fh)
    return part_pdf

def _run_parse_attempt(part_pdf, part_dir, tier_to_use, label, part_timeout):
    if part_dir.exists():
        shutil.rmtree(part_dir, ignore_errors=True)
    part_dir.mkdir(parents=True, exist_ok=True)
    if cli_kind == "mineru-kit":
        part_zip = OUT_DIR / f"{{part_dir.name}}.zip"
        part_zip.unlink(missing_ok=True)
        cmd = [cli_bin, "parse", str(part_pdf), "-o", str(part_zip), "--tier", tier_to_use, "--format", "zip"]
        print("[colab-runner] Exec:", " ".join(cmd), flush=True)
        try:
            proc = _run_with_heartbeat(cmd, label, timeout=part_timeout, check=False)
            if proc.returncode != 0:
                part_zip.unlink(missing_ok=True)
                return False, f"exit code {{proc.returncode}}", False
            if not part_zip.is_file() or part_zip.stat().st_size == 0:
                part_zip.unlink(missing_ok=True)
                return False, "missing output zip", False
            try:
                with zipfile.ZipFile(part_zip, "r") as zf:
                    zf.extractall(part_dir)
            except zipfile.BadZipFile as exc:
                return False, f"corrupt output zip: {{exc}}", False
            finally:
                part_zip.unlink(missing_ok=True)
            if not any(part_dir.rglob("*.md")):
                return False, "no markdown produced", False
            return True, "ok", False
        except subprocess.TimeoutExpired:
            part_zip.unlink(missing_ok=True)
            return False, f"timed out after {{part_timeout:g}}s", True
    else:
        cmd = [cli_bin, "-p", str(part_pdf), "-o", str(part_dir), "-l", LANGUAGE]
        print("[colab-runner] Exec:", " ".join(cmd), flush=True)
        try:
            proc = _run_with_heartbeat(cmd, label, timeout=part_timeout, check=False)
            if proc.returncode != 0:
                return False, f"exit code {{proc.returncode}}", False
            if not any(part_dir.rglob("*.md")):
                return False, "no markdown produced", False
            return True, "ok", False
        except subprocess.TimeoutExpired:
            return False, f"timed out after {{part_timeout:g}}s", True

def _parse_range(start, end):
    global active_tier, vlm_hang_count
    n = end - start
    if n <= 0:
        return
    part_dir = OUT_DIR / f"p{{start + 1:04d}}_{{end:04d}}"
    if _is_part_done(part_dir):
        print(f"[colab-runner] Skipping completed pages {{start + 1}}-{{end}} (resume)", flush=True)
        return

    done_subs = _completed_subranges(start, end)
    if done_subs:
        cursor = start
        gaps = []
        for s, e in done_subs:
            if s > cursor:
                gaps.append((cursor, s))
            cursor = max(cursor, e)
        if cursor < end:
            gaps.append((cursor, end))
        if not gaps:
            print(
                f"[colab-runner] Skipping completed pages {{start + 1}}-{{end}} (covered by {{len(done_subs)}} sub-parts)",
                flush=True,
            )
            return
        print(
            f"[colab-runner] Resuming pages {{start + 1}}-{{end}}: {{len(done_subs)}} sub-part(s) done, {{len(gaps)}} gap(s) remaining",
            flush=True,
        )
        for gs, ge in gaps:
            _parse_range(gs, ge)
        return

    tier_used = active_tier
    part_timeout = _calc_part_timeout(n, tier_used)
    part_pdf = _materialize_range_pdf(start, end)
    t_start = time.monotonic()
    print(
        f"[colab-runner] Parsing pages {{start + 1}}-{{end}} ({{n}}p, tier={{tier_used}}, timeout={{part_timeout:g}}s)...",
        flush=True,
    )
    ok, reason, timed_out = _run_parse_attempt(
        part_pdf,
        part_dir,
        tier_used,
        f"{{cli_kind}} pages {{start + 1}}-{{end}}",
        part_timeout,
    )
    if ok:
        (part_dir / ".part_done").write_text("ok\\n", encoding="utf-8")
        elapsed = int(time.monotonic() - t_start)
        print(f"[colab-runner] Finished pages {{start + 1}}-{{end}} in {{elapsed}}s (tier={{tier_used}})", flush=True)
        if part_pdf != REMOTE_PDF:
            part_pdf.unlink(missing_ok=True)
        return

    shutil.rmtree(part_dir, ignore_errors=True)
    if n > 1:
        if part_pdf != REMOTE_PDF:
            part_pdf.unlink(missing_ok=True)
        mid = start + n // 2
        print(
            f"[WARN] [colab-runner] Pages {{start + 1}}-{{end}} timed out/failed ({{reason}}) -> "
            f"bisecting into {{start + 1}}-{{mid}} and {{mid + 1}}-{{end}}",
            flush=True,
        )
        _parse_range(start, mid)
        _parse_range(mid, end)
        return

    # Track isolated VLM timeouts and demote remaining chapter ranges to --tier basic once threshold hit
    if timed_out and cli_kind == "mineru-kit" and tier_used in ("standard", "advanced"):
        vlm_hang_count += 1
        if (
            vlm_hang_count >= _VLM_HANG_THRESHOLD
            and TIER in ("standard", "advanced")
            and active_tier != "basic"
        ):
            active_tier = "basic"
            print(
                f"[WARN] [colab-runner] Repeated VLM timeouts ({{_VLM_HANG_THRESHOLD}}+) in {{REMOTE_PDF.name}} -> "
                f"switching remaining ranges to --tier basic",
                flush=True,
            )

    # Single pathological page fallback chain: --tier basic (90s) -> --tier flash (60s) -> pypdf
    if cli_kind == "mineru-kit" and tier_used not in ("basic", "flash"):
        print(
            f"[WARN] [colab-runner] Page {{start + 1}} timed out/failed ({{reason}}) -> "
            f"retrying with --tier basic (timeout={{_FALLBACK_BASIC_TIMEOUT:g}}s)",
            flush=True,
        )
        t_basic = time.monotonic()
        ok_basic, reason_basic, _ = _run_parse_attempt(
            part_pdf,
            part_dir,
            "basic",
            f"{{cli_kind}} page {{start + 1}} (--tier basic)",
            _FALLBACK_BASIC_TIMEOUT,
        )
        if ok_basic:
            (part_dir / ".part_done").write_text("ok-basic\\n", encoding="utf-8")
            elapsed = int(time.monotonic() - t_basic)
            print(f"[colab-runner] Finished pages {{start + 1}}-{{end}} in {{elapsed}}s (tier=basic)", flush=True)
            if part_pdf != REMOTE_PDF:
                part_pdf.unlink(missing_ok=True)
            return
        shutil.rmtree(part_dir, ignore_errors=True)
        reason = f"{{reason}}; --tier basic: {{reason_basic}}"

    if cli_kind == "mineru-kit" and tier_used != "flash":
        print(
            f"[WARN] [colab-runner] Page {{start + 1}} timed out/failed ({{reason}}) -> "
            f"retrying with --tier flash (timeout={{_FALLBACK_FLASH_TIMEOUT:g}}s)",
            flush=True,
        )
        t_flash = time.monotonic()
        ok_flash, reason_flash, _ = _run_parse_attempt(
            part_pdf,
            part_dir,
            "flash",
            f"{{cli_kind}} page {{start + 1}} (--tier flash)",
            _FALLBACK_FLASH_TIMEOUT,
        )
        if ok_flash:
            (part_dir / ".part_done").write_text("ok-flash\\n", encoding="utf-8")
            elapsed = int(time.monotonic() - t_flash)
            print(f"[colab-runner] Finished pages {{start + 1}}-{{end}} in {{elapsed}}s (tier=flash)", flush=True)
            if part_pdf != REMOTE_PDF:
                part_pdf.unlink(missing_ok=True)
            return
        shutil.rmtree(part_dir, ignore_errors=True)
        reason = f"{{reason}}; --tier flash: {{reason_flash}}"

    # Final fallback: extract page text cleanly via pypdf
    if part_pdf != REMOTE_PDF:
        part_pdf.unlink(missing_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)
    extracted_text = reader.pages[start].extract_text() or ""
    body = extracted_text.strip()
    fallback_md = (
        f"<!-- MINERU_FALLBACK_PAGE {{start + 1}}: MinerU timed out on this page; extracted via pypdf -->\\n\\n"
        + (body + "\\n" if body else "")
    )
    (part_dir / f"page_{{start + 1:04d}}.md").write_text(fallback_md, encoding="utf-8")
    (part_dir / ".part_done").write_text("fallback-pypdf\\n", encoding="utf-8")
    print(f"[WARN] [colab-runner] Fallback pypdf used for page {{start + 1}} ({{reason}})", flush=True)

for _start in range(0, total_pages, PAGES_PER_SPLIT):
    _end = min(_start + PAGES_PER_SPLIT, total_pages)
    _parse_range(_start, _end)

# Remove any incomplete/unmarked stray subdirectories before zipping
for _child in list(OUT_DIR.iterdir()):
    if _child.is_dir() and not _is_part_done(_child):
        shutil.rmtree(_child, ignore_errors=True)

md_files = list(OUT_DIR.rglob("*.md"))
if not md_files:
    raise RuntimeError(f"MinerU produced no Markdown output under {{OUT_DIR}}")

ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
tmp_zip = ZIP_PATH.with_suffix(".zip.tmp")
if tmp_zip.exists():
    tmp_zip.unlink()
if ZIP_PATH.exists():
    ZIP_PATH.unlink()

file_count = 0
stop_ev, thr = _heartbeat_scope(f"zipping {{ZIP_PATH.name}}")
try:
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for child in sorted(OUT_DIR.rglob("*")):
            if (
                child.is_file()
                and child.name not in (".done", ".part_done")
                and child.suffix.lower() != ".zip"
            ):
                zf.write(child, arcname=child.relative_to(OUT_DIR).as_posix())
                file_count += 1
    os.replace(tmp_zip, ZIP_PATH)
finally:
    stop_ev.set()
    thr.join(timeout=1.0)

shutil.rmtree(OUT_DIR, ignore_errors=True)
shutil.rmtree(SPLIT_DIR, ignore_errors=True)

size_mb = ZIP_PATH.stat().st_size / 1e6
print(
    f"[colab-runner] Exported {{ZIP_PATH}} ({{size_mb:.2f}} MB, {{file_count}} files, {{len(md_files)}} md)",
    flush=True,
)
"""


def run_mineru_on_colab(
    pdf_paths: Sequence[Path],
    out_dir: Path,
    opts: Optional[ColabRunOptions] = None,
    *,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> ColabRemoteResult:
    """Run MinerU 4.4+ remotely on a Google Colab GPU VM via ``google-colab-cli 0.8.1``.

    Workflow:
    1. Pre-flight validates inputs, options, and local ``.done`` resume markers before
       provisioning any billable GPU VM.
    2. Provisions a Colab GPU session (``colab new -s <session> --gpu <GPU>``) or reuses
       an explicitly named active session.
    3. Verifies GPU via ``nvidia-smi`` and installs ``mineru`` + ``pypdf`` once per session.
    4. For each pending PDF: uploads via ``colab upload``, runs MinerU + zips output via
       ``colab exec -f <script.py> --timeout 0``, downloads ZIP via ``colab download``,
       ingests locally via ``ingest_colab_output()`` into ``out_dir/<stem>``, and writes
       a ``.done`` resume marker.
    5. ALWAYS runs ``colab stop -s <session>`` in a ``finally`` block when
       ``not opts.keep_session`` so compute units never leak on errors or interrupts.
    """
    started = time.monotonic()
    options = opts or ColabRunOptions()

    gpu_norm = (options.gpu or "L4").strip().upper()
    if gpu_norm not in VALID_REMOTE_COLAB_GPUS:
        raise ValueError(
            f"Unsupported remote Colab GPU {options.gpu!r}. "
            f"Choose from: {', '.join(VALID_REMOTE_COLAB_GPUS)}."
        )
    fallback_gpu_norm: Optional[str] = None
    if options.fallback_gpu is not None and str(options.fallback_gpu).strip():
        fallback_gpu_norm = str(options.fallback_gpu).strip().upper()
        if fallback_gpu_norm not in VALID_REMOTE_COLAB_GPUS:
            raise ValueError(
                f"Unsupported fallback Colab GPU {options.fallback_gpu!r}. "
                f"Choose from: {', '.join(VALID_REMOTE_COLAB_GPUS)}."
            )
    candidate_gpus: List[str] = [gpu_norm]
    if fallback_gpu_norm and fallback_gpu_norm not in candidate_gpus:
        candidate_gpus.append(fallback_gpu_norm)

    retry_interval = max(1, int(options.provision_retry_interval))
    provision_max_wait = max(0, int(options.provision_max_wait))

    tier_norm = (options.tier or "standard").strip().lower()
    if tier_norm not in VALID_COLAB_TIERS:
        raise ValueError(
            f"Unsupported MinerU tier {options.tier!r}. "
            f"Choose from: {', '.join(VALID_COLAB_TIERS)}."
        )

    normalized_pdfs = [nfc_path(Path(p)).expanduser().resolve() for p in pdf_paths]
    if not normalized_pdfs:
        raise ValueError("pdf_paths must contain at least one PDF file.")
    for pdf in normalized_pdfs:
        if not pdf.is_file():
            raise FileNotFoundError(f"Input PDF not found: {pdf}")

    colab_bin = find_colab_cli()
    if colab_bin is None:
        raise ColabRunnerError(
            "google-colab-cli ('colab') not found. Install it with: uv sync --extra colab"
        )

    dest_root = nfc_path(out_dir).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    total = len(normalized_pdfs)
    items_by_index: Dict[int, Tuple[Path, ConsolidateResult]] = {}
    pending_indices: List[int] = []
    warnings: List[str] = []

    # Compute collision-free per-item output directories before allocating any billable GPU VM.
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

    # Check resume markers BEFORE allocating any billable GPU VM (honoring options.resume).
    for idx, pdf in enumerate(normalized_pdfs):
        stem = nfc_str(pdf.stem)
        item_out_dir = item_out_dirs[idx]
        if options.resume and (item_out_dir / _DONE_MARKER_NAME).is_file():
            res = _load_resume_result(item_out_dir, stem)
            items_by_index[idx] = (pdf, res)
            log_info(f"[colab-runner] Skipping already completed item ({idx + 1}/{total}): {pdf.name}")
            if progress_cb:
                progress_cb(idx + 1, total, f"skipped (resume): {pdf.name}")
        else:
            pending_indices.append(idx)

    explicit_session = (options.session_name or "").strip() or None
    session_name = explicit_session or f"mineru-{uuid.uuid4().hex[:8]}"

    if not pending_indices:
        log_info("[colab-runner] All PDFs already completed (.done markers found); skipping Colab VM allocation.")
        return ColabRemoteResult(
            session_name=session_name,
            gpu=gpu_norm,
            tier=tier_norm,
            session_stopped=True,
            items=[items_by_index[i] for i in range(total)],
            elapsed_seconds=round(time.monotonic() - started, 3),
            warnings=warnings,
        )

    session_allocated = False
    should_stop = False
    session_stopped = False
    stop_completed = False
    capacity_rejected = False
    work_tmp = Path(tempfile.mkdtemp(prefix="mineru_colab_run_"))

    def _teardown_session(max_attempts: int = 3) -> None:
        nonlocal session_stopped, stop_completed
        if stop_completed:
            return
        if not (session_allocated and should_stop):
            return
        stop_completed = True
        stop_ok, stop_msg = _stop_colab_session(
            colab_bin, session_name, max_attempts=max_attempts
        )
        session_stopped = stop_ok
        if stop_ok:
            log_info(f"[colab-runner] Stopped Colab session '{session_name}'.")
        else:
            warn_msg = f"Failed to stop Colab session '{session_name}': {stop_msg}"
            log_warn(warn_msg)
            warnings.append(warn_msg)

    def _atexit_teardown() -> None:
        try:
            _teardown_session(max_attempts=2)
        except BaseException:
            pass

    atexit.register(_atexit_teardown)

    prev_sig_handlers: Dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        def _signal_teardown(signum: int, _frame: Any) -> None:
            _teardown_session(max_attempts=2)
            raise SystemExit(128 + signum)

        for sig_name in ("SIGTERM", "SIGBREAK"):
            sig_num = getattr(signal, sig_name, None)
            if sig_num is None:
                continue
            try:
                prev_sig_handlers[sig_num] = signal.getsignal(sig_num)
                signal.signal(sig_num, _signal_teardown)
            except (OSError, ValueError):
                pass

    try:
        provisioned_gpu = gpu_norm
        reusing_session = bool(explicit_session and _session_exists(colab_bin, session_name))
        if reusing_session:
            session_allocated = True
            should_stop = bool(options.stop_reused_session) and not options.keep_session
            log_info(f"[colab-runner] Reusing existing Colab session '{session_name}'.")
        else:
            should_stop = not options.keep_session
            provision_started = time.monotonic()
            slept_total = 0.0
            attempt = 0
            first_try = True
            candidates_str = ", ".join(candidate_gpus)
            provisioned = False

            while not provisioned:
                attempt += 1
                last_capacity_exc: Optional[ColabRunnerError] = None

                for gpu_idx, cand_gpu in enumerate(candidate_gpus):
                    if not first_try:
                        if explicit_session is None:
                            session_name = f"mineru-{uuid.uuid4().hex[:8]}"
                        else:
                            # Clean up any stale partial named session before retrying.
                            _stop_colab_session(colab_bin, session_name, max_attempts=1)
                    first_try = False

                    # Mark allocated BEFORE invoking `colab new` so wall-clock timeouts or
                    # Ctrl+C interrupts during provisioning always run `colab stop`.
                    session_allocated = True
                    log_info(
                        f"[colab-runner] Provisioning Colab GPU session '{session_name}' "
                        f"(--gpu {cand_gpu}, attempt #{attempt})..."
                    )
                    try:
                        _run_colab_cmd(
                            [str(colab_bin), "new", "-s", session_name, "--gpu", cand_gpu],
                            timeout=300,
                            step_label=f"colab new ({session_name})",
                        )
                    except ColabWallTimeoutError:
                        # Local wall-clock timeout: VM may be partially allocated, so keep
                        # session_allocated=True for guaranteed teardown in finally.
                        raise
                    except ColabRunnerError as exc:
                        # `colab new` exited non-zero cleanly (no VM assigned).
                        session_allocated = False
                        if not _is_transient_provision_error(exc):
                            raise
                        last_capacity_exc = exc
                        if gpu_idx + 1 < len(candidate_gpus):
                            next_gpu = candidate_gpus[gpu_idx + 1]
                            log_warn(
                                f"[colab-runner] GPU {cand_gpu} hit HTTP 503 / capacity unavailable "
                                f"(attempt #{attempt}); trying fallback GPU {next_gpu}..."
                            )
                        continue
                    else:
                        provisioned_gpu = cand_gpu
                        provisioned = True
                        break

                if provisioned:
                    break

                assert last_capacity_exc is not None
                effective_elapsed = max(time.monotonic() - provision_started, slept_total)
                if provision_max_wait > 0 and effective_elapsed >= provision_max_wait:
                    capacity_rejected = True
                    hint = (
                        f" Exceeded provision_max_wait={provision_max_wait}s after {attempt} attempt(s) "
                        f"across GPU(s) [{candidates_str}]. "
                        "Use provision_max_wait=0 to keep retrying, or pass '--fallback-gpu A100'."
                    )
                    raise ColabRunnerError(f"{last_capacity_exc}{hint}") from last_capacity_exc

                sleep_secs = (
                    retry_interval
                    if provision_max_wait == 0
                    else min(retry_interval, max(1, int(math.ceil(provision_max_wait - effective_elapsed))))
                )
                log_warn(
                    f"[colab-runner] GPU(s) {candidates_str} hit HTTP 503 / capacity unavailable "
                    f"(attempt #{attempt}); retrying in {sleep_secs}s..."
                )
                time.sleep(sleep_secs)
                slept_total += sleep_secs

        # Step 2: Check nvidia-smi & install mineru + pypdf once per session
        bootstrap_script = work_tmp / "bootstrap_mineru.py"
        bootstrap_script.write_text(
            _build_bootstrap_script(options.mineru_version),
            encoding="utf-8",
        )
        log_info(
            f"[colab-runner] Bootstrapping MinerU ({options.mineru_version}) on session '{session_name}'..."
        )
        _exec_colab_script_with_retry(
            colab_bin,
            session_name,
            bootstrap_script,
            idle_timeout=options.exec_idle_timeout,
            wall_timeout=options.install_timeout,
            step_label=f"colab exec bootstrap ({session_name})",
            max_retries=1,
        )

        # Restart kernel once after bootstrap so newly installed packages and fresh websocket state are clean
        log_info(f"[colab-runner] Restarting remote kernel cleanly on session '{session_name}'...")
        rk_ok, rk_msg = _restart_colab_kernel(colab_bin, session_name)
        if not rk_ok:
            log_warn(f"[colab-runner] Post-bootstrap kernel restart warning: {rk_msg}")

        used_remote_stems: set[str] = set()
        prev_remote_cleanup: List[str] = []
        for pos, idx in enumerate(pending_indices, start=1):
            pdf = normalized_pdfs[idx]
            stem = nfc_str(pdf.stem)
            safe_stem = _sanitize_remote_stem(stem, idx + 1)
            suffix_n = 2
            while safe_stem in used_remote_stems:
                safe_stem = f"{_sanitize_remote_stem(stem, idx + 1)}_{suffix_n:03d}"
                suffix_n += 1
            used_remote_stems.add(safe_stem)

            remote_pdf = f"/content/mineru_in/{safe_stem}.pdf"
            remote_out_dir = f"/content/mineru_out/{safe_stem}"
            remote_zip = f"/content/mineru_out/{safe_stem}.zip"
            local_zip = work_tmp / f"{safe_stem}.zip"

            # Scale wall_timeout generously to allow internal per-part timeouts & adaptive bisecting.
            est_parts = 1
            try:
                est_pages = len(open_pdf(pdf).pages)
                est_parts = max(1, math.ceil(est_pages / max(1, int(options.pages_per_split))))
            except Exception:
                est_parts = 1
            pdf_wall_timeout = max(900, int(options.timeout_per_part) * est_parts + 600)

            log_info(
                f"[colab-runner] ({pos}/{len(pending_indices)}) Uploading {pdf.name} -> {remote_pdf}"
            )
            _run_colab_cmd_with_retry(
                [str(colab_bin), "upload", "-s", session_name, str(pdf), remote_pdf],
                timeout=600,
                step_label=f"colab upload ({pdf.name})",
                max_retries=2,
            )

            parse_script = work_tmp / f"parse_{idx + 1:03d}_{safe_stem}.py"
            parse_script.write_text(
                _build_parse_script(
                    remote_pdf=remote_pdf,
                    safe_stem=safe_stem,
                    tier=tier_norm,
                    language=options.language,
                    pages_per_split=options.pages_per_split,
                    remote_out_dir=remote_out_dir,
                    remote_zip=remote_zip,
                    cleanup_paths=prev_remote_cleanup,
                ),
                encoding="utf-8",
            )
            log_info(
                f"[colab-runner] ({pos}/{len(pending_indices)}) Running MinerU ({tier_norm}) on {pdf.name}..."
            )
            _exec_colab_script_with_retry(
                colab_bin,
                session_name,
                parse_script,
                idle_timeout=options.exec_idle_timeout,
                wall_timeout=pdf_wall_timeout,
                step_label=f"colab exec parse ({pdf.name})",
                max_retries=1,
            )

            log_info(
                f"[colab-runner] ({pos}/{len(pending_indices)}) Downloading {remote_zip}..."
            )
            _run_colab_cmd_with_retry(
                [str(colab_bin), "download", "-s", session_name, remote_zip, str(local_zip)],
                timeout=600,
                step_label=f"colab download ({pdf.name})",
                max_retries=2,
            )
            # Schedule remote PDF + ZIP cleanup on the next chapter's parse script.
            prev_remote_cleanup = [remote_pdf, remote_zip]

            item_out_dir = item_out_dirs[idx]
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
            local_zip.unlink(missing_ok=True)
            items_by_index[idx] = (pdf, con_res)

            if progress_cb:
                progress_cb(idx + 1, total, f"done: {pdf.name}")

    finally:
        for sig_num, prev_h in prev_sig_handlers.items():
            try:
                signal.signal(sig_num, prev_h)
            except (OSError, ValueError):
                pass
        atexit.unregister(_atexit_teardown)
        shutil.rmtree(work_tmp, ignore_errors=True)
        # If Colab explicitly rejected capacity (503) before assignment, use a single fast stop check.
        _teardown_session(max_attempts=1 if capacity_rejected else 3)

    return ColabRemoteResult(
        session_name=session_name,
        gpu=provisioned_gpu,
        tier=tier_norm,
        session_stopped=session_stopped,
        items=[items_by_index[i] for i in range(total) if i in items_by_index],
        elapsed_seconds=round(time.monotonic() - started, 3),
        warnings=warnings,
    )


class ColabExtractionBackend(ExtractionBackend):
    """Stage 1 Colab backend: generates a ready-to-run .ipynb, ingests ZIP/dir, or runs remotely via colab CLI."""

    name = "colab"

    def extract(
        self,
        pdf_path: Path,
        out_dir: Path,
        opts: Optional[ExtractOptions] = None,
    ) -> ExtractResult:
        options = opts or ExtractOptions()
        dest_dir = nfc_path(out_dir).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        in_path = nfc_path(pdf_path).expanduser().resolve()

        ingest_src = options.extra.get("ingest_source")
        if ingest_src:
            con_res = ingest_colab_output(
                Path(ingest_src),
                dest_dir,
                opts=ConsolidateOptions(
                    merge=options.merge,
                    output_stem=nfc_str(in_path.stem),
                    legacy_img_names=options.legacy_img_names,
                    dedup_images=options.dedup_images,
                ),
            )
            return ExtractResult(
                backend=self.name,
                input_path=in_path,
                output_dir=dest_dir,
                markdown_files=con_res.markdown_files,
                merged_markdown=con_res.merged_markdown,
                images_dir=con_res.images_dir,
                total_pages=0,
                parts=[
                    PartResult(index=i, name=p.name, md_path=p, status="done")
                    for i, p in enumerate(con_res.markdown_files, start=1)
                ],
                images_total=con_res.images_total,
                images_deduplicated=con_res.images_deduplicated,
                metadata={"ingested_from": str(ingest_src)},
            )

        if options.extra.get("remote"):
            reader = open_pdf(in_path, password=options.password)
            total_pages = len(reader.pages)
            prep_tmp: Optional[Path] = None
            upload_pdfs: List[Path] = [in_path]
            selected_pages = total_pages
            try:
                if options.pages:
                    prep_tmp = Path(tempfile.mkdtemp(prefix="mineru_colab_prep_"))
                    sliced_pdf, selected_pages = slice_pdf(
                        in_path,
                        options.pages,
                        prep_tmp / in_path.name,
                        password=options.password,
                    )
                    upload_pdfs = [sliced_pdf]
                elif options.by_chapters:
                    prep_tmp = Path(tempfile.mkdtemp(prefix="mineru_colab_prep_"))
                    upload_pdfs, selected_pages = split_pdf(
                        in_path,
                        pages_per_split=options.pages_per_split,
                        out_dir=prep_tmp,
                        by_chapters=True,
                        password=options.password,
                    )
                elif reader.is_encrypted:
                    # Decrypt locally before uploading so remote PdfReader never hits FileNotDecryptedError.
                    prep_tmp = Path(tempfile.mkdtemp(prefix="mineru_colab_prep_"))
                    decrypted_pdf = prep_tmp / in_path.name
                    writer = PdfWriter()
                    for page in reader.pages:
                        writer.add_page(page)
                    with open(decrypted_pdf, "wb") as fh:
                        writer.write(fh)
                    upload_pdfs = [decrypted_pdf]

                colab_opts = ColabRunOptions(
                    gpu=str(options.extra.get("gpu", "L4")),
                    fallback_gpu=options.extra.get("fallback_gpu"),
                    provision_retry_interval=int(options.extra.get("provision_retry_interval", 60)),
                    provision_max_wait=int(options.extra.get("provision_max_wait", 0)),
                    tier=str(options.extra.get("tier") or options.local_mode or "standard"),
                    language=options.language,
                    session_name=options.extra.get("session_name"),
                    keep_session=bool(options.extra.get("keep_session", False)),
                    resume=options.resume,
                    flat_output=(len(upload_pdfs) == 1),
                    mineru_version=str(options.extra.get("mineru_version", ">=4.4")),
                    pages_per_split=options.pages_per_split,
                    merge=options.merge,
                    legacy_img_names=options.legacy_img_names,
                    dedup_images=options.dedup_images,
                    timeout_per_part=options.timeout,
                    install_timeout=int(options.extra.get("install_timeout", 900)),
                )
                remote_res = run_mineru_on_colab(upload_pdfs, dest_dir, opts=colab_opts)
            finally:
                if prep_tmp is not None:
                    shutil.rmtree(prep_tmp, ignore_errors=True)
            if not remote_res.items:
                raise ColabRunnerError(f"Colab remote run returned no outputs for {in_path.name}")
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
                        "remote": True,
                        "session_name": remote_res.session_name,
                        "gpu": remote_res.gpu,
                        "tier": remote_res.tier,
                        "session_stopped": remote_res.session_stopped,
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
                    "remote": True,
                    "session_name": remote_res.session_name,
                    "gpu": remote_res.gpu,
                    "tier": remote_res.tier,
                    "session_stopped": remote_res.session_stopped,
                    "elapsed_seconds": remote_res.elapsed_seconds,
                },
            )

        reader = open_pdf(in_path, password=options.password)
        total_pages = len(reader.pages)
        prepared_parts: List[Path] = []
        if total_pages > options.pages_per_split or options.pages or options.by_chapters:
            prepared_parts, selected_pages = split_pdf(
                in_path,
                pages_per_split=options.pages_per_split,
                out_dir=dest_dir / "colab_upload_splits",
                pages=options.pages,
                by_chapters=options.by_chapters,
                password=options.password,
            )
        else:
            prepared_parts = [in_path]
            selected_pages = total_pages

        nb_path = generate_colab_notebook(
            output_path=dest_dir / f"{nfc_str(in_path.stem)}_mineru_colab.ipynb",
            gpu=str(options.extra.get("gpu", "L4")),
            tier=str(options.local_mode or "standard"),
            language=options.language,
            pages_per_split=options.pages_per_split,
        )

        return ExtractResult(
            backend=self.name,
            input_path=in_path,
            output_dir=dest_dir,
            markdown_files=[],
            merged_markdown=None,
            images_dir=dest_dir / "images",
            total_pages=selected_pages,
            parts=[
                PartResult(index=i, name=p.name, status="pending")
                for i, p in enumerate(prepared_parts, start=1)
            ],
            warnings=[
                f"Generated Colab notebook: {nb_path}. Upload PDFs to Drive, run notebook, "
                f"then run 'mineru-md colab ingest <exported.zip> -o {dest_dir}'."
            ],
            metadata={
                "notebook_path": str(nb_path),
                "prepared_parts": [str(p) for p in prepared_parts],
            },
        )


__all__ = [
    "VALID_COLAB_GPUS",
    "VALID_REMOTE_COLAB_GPUS",
    "VALID_COLAB_TIERS",
    "ColabRunnerError",
    "ColabWallTimeoutError",
    "ColabAuthStatus",
    "ColabRunOptions",
    "ColabRemoteResult",
    "find_colab_cli",
    "check_colab_auth",
    "generate_colab_notebook",
    "ingest_colab_output",
    "run_colab_cli_hook",
    "run_mineru_on_colab",
    "ColabExtractionBackend",
]
