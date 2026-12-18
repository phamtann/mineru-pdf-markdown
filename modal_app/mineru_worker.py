"""Modal Serverless L4 worker for Stage 1 MinerU 4.4+ PDF-to-Markdown extraction.

Deploy once with:
    mineru-md modal deploy
or:
    python -m modal deploy modal_app/mineru_worker.py

Design constraints (Starter plan cost-safe):
- Uses ``@app.function(...)`` with ``gpu="L4"``, ``scaledown_window=90``, ``max_containers=4``.
- Does NOT pass ``region=`` (avoids multi-region routing surcharges).
- Persists HuggingFace / ModelScope model weights on a dedicated ``modal.Volume``
  (``mineru-model-cache``) so warm & cold containers reuse downloaded weights, while
  keeping ephemeral vLLM JIT caches container-local in ``/tmp/vllm_cache``.
- Reuses 64-page chunking (matching ``mineru-kit`` ``window_size=64``), POSIX process-group
  termination, adaptive bisecting, repeated-failure tier demotion (``--tier basic``), 1-page
  fallback chain (``--tier basic`` -> ``--tier flash`` -> ``pypdf``), and a pypdf-fallback circuit breaker.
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
from typing import Dict, List, Tuple

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

APP_NAME = "mineru-pdf-markdown"
VOLUME_NAME = "mineru-model-cache"
CACHE_MOUNT_PATH = "/cache/mineru"
LOCAL_VLLM_CACHE_PATH = "/tmp/vllm_cache"
VALID_TIERS = ("standard", "advanced", "basic", "flash")

# Tuned for Modal L4 with 64-page mineru-kit windows and cold vLLM startup
_TIMEOUT_BASE = 60.0
_TIMEOUT_PER_PAGE = 8.0
_TIMEOUT_MAX = 600.0
_BASIC_TIMEOUT_BASE = 45.0
_BASIC_TIMEOUT_PER_PAGE = 6.0
_BASIC_TIMEOUT_MAX = 420.0
_COLD_INIT_ALLOWANCE = 180.0
_FALLBACK_BASIC_TIMEOUT = 90.0
_FALLBACK_FLASH_TIMEOUT = 60.0
_VLM_HANG_THRESHOLD = 4
_PYPDF_FALLBACK_MAX_RATIO = 0.5
_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".onnx")
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

app = modal.App(APP_NAME)

MODEL_VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "libgl1",
        "libglib2.0-0",
        "libgomp1",
        "libnuma1",
        "poppler-utils",
        "gcc",
        "g++",
        "libc6-dev",
    )
    .uv_pip_install("mineru[full]>=4.4,<5", "pypdf>=4,<7")
    .env(
        {
            "HF_HOME": "/cache/mineru/huggingface",
            "HUGGINGFACE_HUB_CACHE": "/cache/mineru/huggingface/hub",
            "MODELSCOPE_CACHE": "/cache/mineru/modelscope",
            "MINERU_MODEL_SOURCE": "huggingface",
            "MINERU_UPDATE_CHECK_ENABLED": "false",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_CACHE_ROOT": LOCAL_VLLM_CACHE_PATH,
        }
    )
)


def _ensure_model_cache_links() -> None:
    """Ensure shared weight dirs exist on the Volume and vLLM JIT cache stays container-local."""
    hf_cache = Path("/cache/mineru/huggingface")
    hub_cache = hf_cache / "hub"
    ms_cache = Path("/cache/mineru/modelscope")
    mineru_cache = Path("/cache/mineru/mineru_home")
    vllm_local_cache = Path(LOCAL_VLLM_CACHE_PATH)
    for directory in (hf_cache, hub_cache, ms_cache, mineru_cache, vllm_local_cache):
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


def _has_cached_model_weights(cache_root: Path) -> bool:
    """Return True if HuggingFace / ModelScope weight artifacts already exist on the Volume."""
    if not cache_root.is_dir():
        return False
    for root, dirs, files in os.walk(cache_root):
        for dname in dirs:
            if dname.startswith("models--"):
                return True
        for fname in files:
            if fname.lower().endswith(_WEIGHT_FILE_SUFFIXES):
                return True
    return False


def _reload_model_volume() -> None:
    """Reload the shared modal.Volume so warm/cold containers see peer-committed weights."""
    reload_fn = getattr(MODEL_VOLUME, "reload", None)
    if callable(reload_fn):
        try:
            reload_fn()
        except Exception as exc:
            print(f"[WARN] [modal-worker] MODEL_VOLUME.reload() warning: {exc}", flush=True)


def _commit_model_volume_if_changed(
    cache_root: Path,
    cache_before: Tuple[int, int],
    warnings: List[str],
) -> None:
    """Commit updated weight files on the shared Volume (safe to call inside ``finally``)."""
    cache_after = _snapshot_cache_state(cache_root)
    if cache_after == cache_before:
        return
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
    """Terminate an entire POSIX process group directly by leader PID (even if leader exited)."""
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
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
    """Run ``cmd`` with ``stdin=subprocess.DEVNULL``, POSIX session, and unconditional group reap."""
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
    finally:
        # Unconditionally reap any detached GPU/vLLM child workers left in the process group.
        _kill_process_group(proc)
    return subprocess.CompletedProcess(cmd, returncode)


def _calc_part_timeout(
    num_pages: int,
    cli_kind: str,
    tier_name: str,
    *,
    first_chunk: bool = False,
) -> float:
    if cli_kind == "mineru-kit" and tier_name == "basic":
        timeout = min(
            _BASIC_TIMEOUT_MAX,
            _BASIC_TIMEOUT_BASE + num_pages * _BASIC_TIMEOUT_PER_PAGE,
        )
    else:
        timeout = min(_TIMEOUT_MAX, _TIMEOUT_BASE + num_pages * _TIMEOUT_PER_PAGE)
    if first_chunk and cli_kind == "mineru-kit":
        timeout += _COLD_INIT_ALLOWANCE
    return timeout


def _should_trip_fallback_circuit_breaker(fallback_pages: int, total_pages: int) -> bool:
    if total_pages <= 0 or fallback_pages <= 0:
        return False
    if fallback_pages >= total_pages:
        return True
    return (fallback_pages / float(total_pages)) > _PYPDF_FALLBACK_MAX_RATIO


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
    pages_per_split: int = 64,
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
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_CACHE_ROOT"] = LOCAL_VLLM_CACHE_PATH

    _reload_model_volume()
    _ensure_model_cache_links()

    cache_root = Path(CACHE_MOUNT_PATH)
    has_weights = _has_cached_model_weights(cache_root)
    if not has_weights:
        # Check once more after a volume reload in case a peer container just committed weights.
        _reload_model_volume()
        has_weights = _has_cached_model_weights(cache_root)
        if not has_weights:
            print(
                "[modal-worker] Cold model cache detected (no weights yet on Volume); "
                "weights will be committed automatically in finally.",
                flush=True,
            )

    cache_before = _snapshot_cache_state(cache_root)
    cli_kind, cli_bin = _find_mineru_cli()

    safe_name = _UNSAFE_FILENAME_RE.sub("_", Path(filename or "document.pdf").name).strip("._-")
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name or 'document'}.pdf"
    safe_stem = Path(safe_name).stem or "document"

    warnings: List[str] = []
    active_tier = tier_norm
    vlm_hang_count = 0
    pypdf_fallback_pages = 0
    first_mineru_call = True

    try:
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

            def _check_circuit_breaker() -> None:
                if _should_trip_fallback_circuit_breaker(pypdf_fallback_pages, total_pages):
                    raise RuntimeError(
                        f"pypdf fallback circuit breaker tripped for {filename!r}: "
                        f"{pypdf_fallback_pages}/{total_pages} pages fell back to plain pypdf text "
                        f"(limit={int(_PYPDF_FALLBACK_MAX_RATIO * 100)}%)."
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
                nonlocal first_mineru_call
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
                        try:
                            proc = _run_subprocess_bounded(cmd, timeout=part_timeout)
                        finally:
                            first_mineru_call = False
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
                nonlocal active_tier, vlm_hang_count, pypdf_fallback_pages
                n = end - start
                if n <= 0:
                    return

                part_dir = out_dir / f"p{start + 1:04d}_{end:04d}"
                tier_used = active_tier
                part_timeout = _calc_part_timeout(
                    n,
                    cli_kind,
                    tier_used,
                    first_chunk=first_mineru_call,
                )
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

                # Track isolated interior VLM timeouts AND OOM/exit-code crashes;
                # skip single boundary cover/end pages so they recover via --tier basic
                # without downgrading an entire chapter.
                is_boundary_page = (start == 0) or (start == total_pages - 1)
                if (
                    cli_kind == "mineru-kit"
                    and tier_used in ("standard", "advanced")
                    and not is_boundary_page
                ):
                    vlm_hang_count += 1
                    if (
                        vlm_hang_count >= _VLM_HANG_THRESHOLD
                        and tier_norm in ("standard", "advanced")
                        and active_tier != "basic"
                    ):
                        active_tier = "basic"
                        fail_kind = "VLM timeouts" if timed_out else "VLM failures"
                        demote_msg = (
                            f"Repeated {fail_kind} ({_VLM_HANG_THRESHOLD}+) in {filename} -> "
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

                # Final fallback: extract page text cleanly via pypdf (guarded by circuit breaker)
                if part_pdf != input_pdf:
                    part_pdf.unlink(missing_ok=True)
                pypdf_fallback_pages += 1
                _check_circuit_breaker()

                part_dir.mkdir(parents=True, exist_ok=True)
                extracted_text = reader.pages[start].extract_text() or ""
                body = extracted_text.strip()
                if timed_out:
                    fb_header = (
                        f"<!-- MINERU_FALLBACK_PAGE {start + 1}: MinerU timed out on this page; "
                        "extracted via pypdf -->"
                    )
                else:
                    fb_header = (
                        f"<!-- MINERU_FALLBACK_PAGE {start + 1}: MinerU failed on this page ({reason}); "
                        "extracted via pypdf -->"
                    )
                fallback_md = fb_header + "\n\n" + (body + "\n" if body else "")
                (part_dir / f"page_{start + 1:04d}.md").write_text(fallback_md, encoding="utf-8")
                (part_dir / ".part_done").write_text("fallback-pypdf\n", encoding="utf-8")
                fb_msg = f"Fallback pypdf used for {filename} page {start + 1} ({reason})"
                warnings.append(fb_msg)
                print(f"[WARN] [modal-worker] {fb_msg}", flush=True)

            for chunk_start in range(0, total_pages, split_size):
                chunk_end = min(chunk_start + split_size, total_pages)
                _parse_range(chunk_start, chunk_end)

            _check_circuit_breaker()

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
    finally:
        _commit_model_volume_if_changed(cache_root, cache_before, warnings)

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
        "pypdf_fallback_pages": pypdf_fallback_pages,
    }
