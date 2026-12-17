"""Modal Serverless L4 worker for Stage 1 MinerU 4.4+ PDF-to-Markdown extraction.

Deploy once with:
    mineru-md modal deploy
or:
    python -m modal deploy modal_app/mineru_worker.py

Design constraints (Starter plan cost-safe):
- Uses ``@app.function(...)`` with ``gpu="L4"``, ``scaledown_window=90``, ``max_containers=4``.
- Does NOT pass ``region=`` (avoids multi-region routing surcharges).
- Persists HuggingFace / ModelScope model weights on a dedicated ``modal.Volume``
  (``mineru-model-cache``) so warm & cold containers reuse downloaded weights.
- Reuses 25-page chunking, POSIX process-group termination, adaptive bisecting,
  repeated-hang tier demotion (``--tier basic``), and 1-page fallback chain
  (``--tier basic`` -> ``--tier flash`` -> ``pypdf``).
"""

from __future__ import annotations

import io
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "mineru-pdf-markdown"
VOLUME_NAME = "mineru-model-cache"
CACHE_MOUNT_PATH = "/cache/mineru"
VALID_TIERS = ("standard", "advanced", "basic", "flash")

_TIMEOUT_BASE = 60.0
_TIMEOUT_PER_PAGE = 8.0
_TIMEOUT_MAX = 300.0
_BASIC_TIMEOUT_BASE = 45.0
_BASIC_TIMEOUT_PER_PAGE = 6.0
_BASIC_TIMEOUT_MAX = 240.0
_FALLBACK_BASIC_TIMEOUT = 90.0
_FALLBACK_FLASH_TIMEOUT = 60.0
_VLM_HANG_THRESHOLD = 2
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

app = modal.App(APP_NAME)

MODEL_VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1", "libnuma1", "poppler-utils")
    .uv_pip_install("mineru[full]>=4.4", "pypdf")
    .apt_install("gcc", "libc6-dev")
    .env(
        {
            "HF_HOME": "/cache/mineru/huggingface",
            "HUGGINGFACE_HUB_CACHE": "/cache/mineru/huggingface/hub",
            "MODELSCOPE_CACHE": "/cache/mineru/modelscope",
            "MINERU_MODEL_SOURCE": "huggingface",
            "MINERU_UPDATE_CHECK_ENABLED": "false",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_CACHE_ROOT": "/cache/mineru/vllm",
        }
    )
)


def _ensure_model_cache_links() -> None:
    """Ensure cache subdirectories exist and /root/.cache/huggingface + /root/.mineru point to the volume."""
    hf_cache = Path("/cache/mineru/huggingface")
    hub_cache = hf_cache / "hub"
    ms_cache = Path("/cache/mineru/modelscope")
    mineru_cache = Path("/cache/mineru/mineru_home")
    vllm_cache = Path("/cache/mineru/vllm")
    for directory in (hf_cache, hub_cache, ms_cache, mineru_cache, vllm_cache):
        directory.mkdir(parents=True, exist_ok=True)

    for link_path, target_path in (
        (Path("/root/.cache/huggingface"), hf_cache),
        (Path("/root/.mineru"), mineru_cache),
    ):
        try:
            link_path.parent.mkdir(parents=True, exist_ok=True)
            if link_path.is_symlink():
                if link_path.resolve() != target_path.resolve():
                    link_path.unlink()
                    link_path.symlink_to(target_path)
            elif not link_path.exists():
                link_path.symlink_to(target_path)
            elif link_path.is_dir() and not any(link_path.iterdir()):
                link_path.rmdir()
                link_path.symlink_to(target_path)
        except OSError:
            pass


def _snapshot_cache_state(cache_root: Path) -> Tuple[int, int]:
    """Return ``(file_count, total_bytes)`` under ``cache_root`` to detect new cached models."""
    if not cache_root.is_dir():
        return (0, 0)
    count = 0
    total_bytes = 0
    for root, _dirs, files in os.walk(cache_root):
        for fname in files:
            fpath = Path(root) / fname
            try:
                st = fpath.stat()
                count += 1
                total_bytes += st.st_size
            except OSError:
                continue
    return (count, total_bytes)


def _find_mineru_cli() -> Tuple[str, str]:
    """Locate ``mineru-kit`` (preferred) or legacy ``mineru`` binary."""
    for name in ("mineru-kit", "mineru"):
        found = shutil.which(name)
        if found:
            return name, found
        sib = Path(sys.executable).resolve().parent / name
        if sib.is_file():
            return name, str(sib)
    raise RuntimeError("mineru-kit / mineru CLI not found in Modal container image.")


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate an entire POSIX process group to guarantee no orphaned GPU workers remain."""
    if os.name != "nt":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_subprocess_bounded(
    cmd: List[str],
    *,
    timeout: float,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``cmd`` with ``stdin=subprocess.DEVNULL`` and POSIX process-group kill on timeout."""
    popen_kwargs: Dict[str, object] = {
        "stdin": subprocess.DEVNULL,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[arg-type]
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        raise
    except BaseException:
        _kill_process_group(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.SubprocessError:
            pass
        raise
    return subprocess.CompletedProcess(cmd, returncode)


def _calc_part_timeout(num_pages: int, cli_kind: str, tier_name: str) -> float:
    if cli_kind == "mineru-kit" and tier_name == "basic":
        return min(_BASIC_TIMEOUT_MAX, _BASIC_TIMEOUT_BASE + num_pages * _BASIC_TIMEOUT_PER_PAGE)
    return min(_TIMEOUT_MAX, _TIMEOUT_BASE + num_pages * _TIMEOUT_PER_PAGE)


@app.function(
    image=IMAGE,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    scaledown_window=90,
    timeout=1800,
    max_containers=4,
    volumes={CACHE_MOUNT_PATH: MODEL_VOLUME},
)
def parse_pdf_part(
    pdf_bytes: bytes,
    filename: str,
    tier: str = "standard",
    language: str = "en",
    pages_per_split: int = 25,
) -> dict:
    """Parse a PDF payload on a Modal L4 GPU and return consolidated ZIP bytes + metadata."""
    from pypdf import PdfReader, PdfWriter

    started = time.monotonic()
    tier_norm = (tier or "standard").strip().lower()
    if tier_norm not in VALID_TIERS:
        raise ValueError(
            f"Unsupported MinerU tier {tier!r}. Choose from: {', '.join(VALID_TIERS)}."
        )
    split_size = max(1, int(pages_per_split))
    lang_norm = (language or "en").strip() or "en"

    if not pdf_bytes:
        raise ValueError(f"Empty PDF bytes provided for {filename!r}.")

    os.environ["MINERU_UPDATE_CHECK_ENABLED"] = "false"
    _ensure_model_cache_links()

    cache_root = Path(CACHE_MOUNT_PATH)
    cache_before = _snapshot_cache_state(cache_root)
    cli_kind, cli_bin = _find_mineru_cli()

    safe_name = _UNSAFE_FILENAME_RE.sub("_", Path(filename or "document.pdf").name).strip("._-")
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name or 'document'}.pdf"
    safe_stem = Path(safe_name).stem or "document"

    warnings: List[str] = []
    active_tier = tier_norm
    vlm_hang_count = 0

    with tempfile.TemporaryDirectory(prefix="mineru_modal_") as tmp_str:
        work_dir = Path(tmp_str)
        input_pdf = work_dir / safe_name
        split_dir = work_dir / "splits"
        out_dir = work_dir / "out"
        split_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        input_pdf.write_bytes(pdf_bytes)

        reader = PdfReader(str(input_pdf))
        total_pages = len(reader.pages)
        if total_pages <= 0:
            raise ValueError(f"PDF {filename!r} contains 0 pages.")

        print(
            f"[modal-worker] Parsing {filename} ({total_pages} pages) "
            f"via {cli_kind} tier={tier_norm} split={split_size}",
            flush=True,
        )

        def _materialize_range_pdf(start: int, end: int) -> Path:
            if start == 0 and end == total_pages:
                return input_pdf
            part_pdf = split_dir / f"{safe_stem}_p{start + 1:04d}_{end:04d}.pdf"
            writer = PdfWriter()
            for page_idx in range(start, end):
                writer.add_page(reader.pages[page_idx])
            with open(part_pdf, "wb") as fh:
                writer.write(fh)
            return part_pdf

        def _run_parse_attempt(
            part_pdf: Path,
            part_dir: Path,
            tier_to_use: str,
            part_timeout: float,
        ) -> Tuple[bool, str, bool]:
            if part_dir.exists():
                shutil.rmtree(part_dir, ignore_errors=True)
            part_dir.mkdir(parents=True, exist_ok=True)

            if cli_kind == "mineru-kit":
                part_zip = out_dir / f"{part_dir.name}.zip"
                part_zip.unlink(missing_ok=True)
                cmd = [
                    cli_bin,
                    "parse",
                    str(part_pdf),
                    "-o",
                    str(part_zip),
                    "--format",
                    "zip",
                    "--tier",
                    tier_to_use,
                ]
                try:
                    proc = _run_subprocess_bounded(cmd, timeout=part_timeout)
                    if proc.returncode != 0:
                        part_zip.unlink(missing_ok=True)
                        return False, f"exit code {proc.returncode}", False
                    if not part_zip.is_file() or part_zip.stat().st_size == 0:
                        part_zip.unlink(missing_ok=True)
                        return False, "missing output zip", False
                    try:
                        with zipfile.ZipFile(part_zip, "r") as zf:
                            zf.extractall(part_dir)
                    except zipfile.BadZipFile as exc:
                        return False, f"corrupt output zip: {exc}", False
                    finally:
                        part_zip.unlink(missing_ok=True)
                    if not any(part_dir.rglob("*.md")):
                        return False, "no markdown produced", False
                    return True, "ok", False
                except subprocess.TimeoutExpired:
                    part_zip.unlink(missing_ok=True)
                    return False, f"timed out after {part_timeout:g}s", True
            else:
                cmd = [
                    cli_bin,
                    "-p",
                    str(part_pdf),
                    "-o",
                    str(part_dir),
                    "-l",
                    lang_norm,
                ]
                try:
                    proc = _run_subprocess_bounded(cmd, timeout=part_timeout)
                    if proc.returncode != 0:
                        return False, f"exit code {proc.returncode}", False
                    if not any(part_dir.rglob("*.md")):
                        return False, "no markdown produced", False
                    return True, "ok", False
                except subprocess.TimeoutExpired:
                    return False, f"timed out after {part_timeout:g}s", True

        def _parse_range(start: int, end: int) -> None:
            nonlocal active_tier, vlm_hang_count
            n = end - start
            if n <= 0:
                return

            part_dir = out_dir / f"p{start + 1:04d}_{end:04d}"
            tier_used = active_tier
            part_timeout = _calc_part_timeout(n, cli_kind, tier_used)
            part_pdf = _materialize_range_pdf(start, end)
            t_part = time.monotonic()

            print(
                f"[modal-worker] Parsing {filename} pages {start + 1}-{end} "
                f"({n}p, tier={tier_used}, timeout={part_timeout:g}s)...",
                flush=True,
            )
            ok, reason, timed_out = _run_parse_attempt(
                part_pdf,
                part_dir,
                tier_used,
                part_timeout,
            )
            if ok:
                (part_dir / ".part_done").write_text("ok\n", encoding="utf-8")
                elapsed_part = int(time.monotonic() - t_part)
                print(
                    f"[modal-worker] Finished {filename} pages {start + 1}-{end} "
                    f"in {elapsed_part}s (tier={tier_used})",
                    flush=True,
                )
                if part_pdf != input_pdf:
                    part_pdf.unlink(missing_ok=True)
                return

            shutil.rmtree(part_dir, ignore_errors=True)
            if n > 1:
                if part_pdf != input_pdf:
                    part_pdf.unlink(missing_ok=True)
                mid = start + n // 2
                warn_msg = (
                    f"{filename} pages {start + 1}-{end} failed ({reason}) -> "
                    f"bisecting into {start + 1}-{mid} and {mid + 1}-{end}"
                )
                warnings.append(warn_msg)
                print(f"[WARN] [modal-worker] {warn_msg}", flush=True)
                _parse_range(start, mid)
                _parse_range(mid, end)
                return

            # Track isolated VLM timeouts and demote remaining chapter ranges to --tier basic
            if timed_out and cli_kind == "mineru-kit" and tier_used in ("standard", "advanced"):
                vlm_hang_count += 1
                if (
                    vlm_hang_count >= _VLM_HANG_THRESHOLD
                    and tier_norm in ("standard", "advanced")
                    and active_tier != "basic"
                ):
                    active_tier = "basic"
                    demote_msg = (
                        f"Repeated VLM timeouts ({_VLM_HANG_THRESHOLD}+) in {filename} -> "
                        "switching remaining ranges to --tier basic"
                    )
                    warnings.append(demote_msg)
                    print(f"[WARN] [modal-worker] {demote_msg}", flush=True)

            # Single pathological page fallback chain: --tier basic (90s) -> --tier flash (60s) -> pypdf
            if cli_kind == "mineru-kit" and tier_used not in ("basic", "flash"):
                print(
                    f"[WARN] [modal-worker] {filename} page {start + 1} failed ({reason}) -> "
                    f"retrying with --tier basic (timeout={_FALLBACK_BASIC_TIMEOUT:g}s)",
                    flush=True,
                )
                ok_basic, reason_basic, _ = _run_parse_attempt(
                    part_pdf,
                    part_dir,
                    "basic",
                    _FALLBACK_BASIC_TIMEOUT,
                )
                if ok_basic:
                    (part_dir / ".part_done").write_text("ok-basic\n", encoding="utf-8")
                    warnings.append(f"{filename} page {start + 1} recovered with --tier basic")
                    if part_pdf != input_pdf:
                        part_pdf.unlink(missing_ok=True)
                    return
                shutil.rmtree(part_dir, ignore_errors=True)
                reason = f"{reason}; --tier basic: {reason_basic}"

            if cli_kind == "mineru-kit" and tier_used != "flash":
                print(
                    f"[WARN] [modal-worker] {filename} page {start + 1} failed ({reason}) -> "
                    f"retrying with --tier flash (timeout={_FALLBACK_FLASH_TIMEOUT:g}s)",
                    flush=True,
                )
                ok_flash, reason_flash, _ = _run_parse_attempt(
                    part_pdf,
                    part_dir,
                    "flash",
                    _FALLBACK_FLASH_TIMEOUT,
                )
                if ok_flash:
                    (part_dir / ".part_done").write_text("ok-flash\n", encoding="utf-8")
                    warnings.append(f"{filename} page {start + 1} recovered with --tier flash")
                    if part_pdf != input_pdf:
                        part_pdf.unlink(missing_ok=True)
                    return
                shutil.rmtree(part_dir, ignore_errors=True)
                reason = f"{reason}; --tier flash: {reason_flash}"

            # Final fallback: extract page text cleanly via pypdf
            if part_pdf != input_pdf:
                part_pdf.unlink(missing_ok=True)
            part_dir.mkdir(parents=True, exist_ok=True)
            extracted_text = reader.pages[start].extract_text() or ""
            body = extracted_text.strip()
            fallback_md = (
                f"<!-- MINERU_FALLBACK_PAGE {start + 1}: MinerU timed out on this page; "
                "extracted via pypdf -->\n\n" + (body + "\n" if body else "")
            )
            (part_dir / f"page_{start + 1:04d}.md").write_text(fallback_md, encoding="utf-8")
            (part_dir / ".part_done").write_text("fallback-pypdf\n", encoding="utf-8")
            fb_msg = f"Fallback pypdf used for {filename} page {start + 1} ({reason})"
            warnings.append(fb_msg)
            print(f"[WARN] [modal-worker] {fb_msg}", flush=True)

        for chunk_start in range(0, total_pages, split_size):
            chunk_end = min(chunk_start + split_size, total_pages)
            _parse_range(chunk_start, chunk_end)

        # Remove any incomplete/unmarked stray subdirectories before zipping
        for child in list(out_dir.iterdir()):
            if child.is_dir() and not (
                (child / ".part_done").is_file() and any(child.rglob("*.md"))
            ):
                shutil.rmtree(child, ignore_errors=True)

        md_files = sorted(out_dir.rglob("*.md"))
        if not md_files:
            raise RuntimeError(f"MinerU produced no Markdown output for {filename!r}.")

        zip_buf = io.BytesIO()
        file_count = 0
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for child in sorted(out_dir.rglob("*")):
                if (
                    child.is_file()
                    and child.name not in (".done", ".part_done")
                    and child.suffix.lower() != ".zip"
                ):
                    zf.write(child, arcname=child.relative_to(out_dir).as_posix())
                    file_count += 1
        zip_bytes = zip_buf.getvalue()

    cache_after = _snapshot_cache_state(cache_root)
    if cache_after != cache_before:
        try:
            MODEL_VOLUME.commit()
            print(
                f"[modal-worker] Committed updated model cache volume ({cache_after[0]} files).",
                flush=True,
            )
        except Exception as exc:
            commit_warn = f"MODEL_VOLUME.commit() warning: {exc}"
            warnings.append(commit_warn)
            print(f"[WARN] [modal-worker] {commit_warn}", flush=True)

    elapsed = round(time.monotonic() - started, 3)
    print(
        f"[modal-worker] Completed {filename} ({total_pages}p) in {elapsed}s "
        f"({file_count} files, {len(md_files)} md, tier={active_tier})",
        flush=True,
    )

    return {
        "filename": filename,
        "zip_bytes": zip_bytes,
        "pages": total_pages,
        "elapsed_seconds": elapsed,
        "tier_used": active_tier,
        "warnings": warnings,
        "file_count": file_count,
        "md_count": len(md_files),
    }
