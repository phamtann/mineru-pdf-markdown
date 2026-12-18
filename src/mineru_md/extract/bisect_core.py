"""Shared Adaptive Bisect constants, process-group kill, circuit breaker, and remote script builder."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from typing import Dict, List, Mapping, Optional, Sequence

# Canonical Adaptive Bisect & Fallback Constants (shared by Colab, Modal worker, and Local CLI)
TIMEOUT_BASE = 60.0
TIMEOUT_PER_PAGE = 8.0
TIMEOUT_MAX = 300.0
BASIC_TIMEOUT_BASE = 45.0
BASIC_TIMEOUT_PER_PAGE = 6.0
BASIC_TIMEOUT_MAX = 240.0
FALLBACK_BASIC_TIMEOUT = 90.0
FALLBACK_FLASH_TIMEOUT = 60.0
VLM_HANG_THRESHOLD = 2
PYPDF_FALLBACK_MAX_RATIO = 0.5

MINERU_INSTALL_SPEC = "mineru[full]>=4.4,<5"
PYPDF_INSTALL_SPEC = "pypdf>=4,<7"

VLLM_ENV_DEFAULTS: Dict[str, str] = {
    "MINERU_UPDATE_CHECK_ENABLED": "false",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}


def calc_part_timeout(
    num_pages: int,
    cli_kind: str,
    tier_name: str,
    *,
    timeout_base: float = TIMEOUT_BASE,
    timeout_per_page: float = TIMEOUT_PER_PAGE,
    timeout_max: float = TIMEOUT_MAX,
    basic_timeout_base: float = BASIC_TIMEOUT_BASE,
    basic_timeout_per_page: float = BASIC_TIMEOUT_PER_PAGE,
    basic_timeout_max: float = BASIC_TIMEOUT_MAX,
) -> float:
    """Compute per-part MinerU subprocess timeout scaled by page count and tier."""
    if cli_kind == "mineru-kit" and tier_name == "basic":
        return min(basic_timeout_max, basic_timeout_base + num_pages * basic_timeout_per_page)
    return min(timeout_max, timeout_base + num_pages * timeout_per_page)


def should_trip_fallback_circuit_breaker(
    fallback_pages: int,
    total_pages: int,
    max_ratio: float = PYPDF_FALLBACK_MAX_RATIO,
) -> bool:
    """Return True if too many pages fell back to plain ``pypdf`` text (total/majority MinerU failure)."""
    if total_pages <= 0 or fallback_pages <= 0:
        return False
    if fallback_pages >= total_pages:
        return True
    return (fallback_pages / float(total_pages)) > float(max_ratio)


def _win_kill_descendants(root_pid: int) -> None:
    """Terminate descendant processes on Windows using Toolhelp32 (used locally, never shipped to Linux Colab)."""
    if os.name != "nt":
        return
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
        children_by_parent: Dict[int, List[int]] = {}
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                children_by_parent.setdefault(entry.th32ParentProcessID, []).append(
                    entry.th32ProcessID
                )
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)

        to_kill: List[int] = []
        queue = [root_pid]
        seen = {root_pid}
        while queue:
            cur = queue.pop(0)
            for child_pid in children_by_parent.get(cur, ()):
                if child_pid not in seen:
                    seen.add(child_pid)
                    to_kill.append(child_pid)
                    queue.append(child_pid)

        for pid in reversed(to_kill):
            h = k32.OpenProcess(PROCESS_TERMINATE, False, pid)
            if h:
                try:
                    k32.TerminateProcess(h, 1)
                finally:
                    k32.CloseHandle(h)
    except Exception:
        pass


def kill_process_group(proc: subprocess.Popen) -> None:  # type: ignore[type-arg]
    """Kill an entire process group (POSIX ``killpg(proc.pid, SIGKILL)``) or Windows descendant tree."""
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            pass
    else:
        _win_kill_descendants(proc.pid)

    try:
        proc.kill()
    except OSError:
        pass


def run_subprocess_bounded(
    cmd: Sequence[str],
    *,
    timeout: float,
    env: Optional[Mapping[str, str]] = None,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` with ``stdin=DEVNULL``, isolated session/group, and unconditional group reap on exit."""
    popen_kwargs: Dict[str, object] = {
        "stdin": subprocess.DEVNULL,
    }
    if env is not None:
        popen_kwargs["env"] = dict(env)
    if capture_output:
        popen_kwargs["stdout"] = subprocess.PIPE
        popen_kwargs["stderr"] = subprocess.PIPE
        popen_kwargs["text"] = True
        popen_kwargs["encoding"] = "utf-8"
        popen_kwargs["errors"] = "replace"

    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    else:
        create_pg = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if create_pg:
            popen_kwargs["creationflags"] = create_pg

    proc = subprocess.Popen(list(cmd), **popen_kwargs)  # type: ignore[arg-type]
    try:
        if capture_output:
            stdout, stderr = proc.communicate(timeout=timeout)
            returncode = proc.returncode
        else:
            returncode = proc.wait(timeout=timeout)
            stdout, stderr = "", ""
    except subprocess.TimeoutExpired:
        kill_process_group(proc)
        try:
            proc.communicate(timeout=10) if capture_output else proc.wait(timeout=15)
        except subprocess.SubprocessError:
            pass
        raise
    except BaseException:
        kill_process_group(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.SubprocessError:
            pass
        raise
    finally:
        # Unconditionally reap any detached GPU/vLLM child workers remaining in the process group.
        kill_process_group(proc)

    return subprocess.CompletedProcess(list(cmd), returncode, stdout=stdout, stderr=stderr)


def build_remote_parse_script(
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
    timeout_per_part: Optional[int] = None,
) -> str:
    """Build the lean Linux Colab remote parsing script with Adaptive Bisect, OOM demotion, and circuit breaker."""
    split_dir_str = remote_split_dir or f"/content/mineru_splits/{safe_stem}"
    default_timeout_max = (
        float(max(60, int(timeout_per_part))) if timeout_per_part is not None else TIMEOUT_MAX
    )
    default_basic_timeout_max = (
        min(default_timeout_max, max(BASIC_TIMEOUT_MAX, round(default_timeout_max * 0.8, 1)))
        if timeout_per_part is not None
        else BASIC_TIMEOUT_MAX
    )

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
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

_TIMEOUT_BASE = float(os.environ.get("MINERU_COLAB_TIMEOUT_BASE", {json.dumps(str(int(TIMEOUT_BASE)))}))
_TIMEOUT_PER_PAGE = float(os.environ.get("MINERU_COLAB_TIMEOUT_PER_PAGE", {json.dumps(str(int(TIMEOUT_PER_PAGE)))}))
_TIMEOUT_MAX = float(os.environ.get("MINERU_COLAB_TIMEOUT_MAX", {json.dumps(str(default_timeout_max))}))
_BASIC_TIMEOUT_BASE = float(os.environ.get("MINERU_COLAB_BASIC_TIMEOUT_BASE", {json.dumps(str(int(BASIC_TIMEOUT_BASE)))}))
_BASIC_TIMEOUT_PER_PAGE = float(os.environ.get("MINERU_COLAB_BASIC_TIMEOUT_PER_PAGE", {json.dumps(str(int(BASIC_TIMEOUT_PER_PAGE)))}))
_BASIC_TIMEOUT_MAX = float(os.environ.get("MINERU_COLAB_BASIC_TIMEOUT_MAX", {json.dumps(str(default_basic_timeout_max))}))
_FALLBACK_BASIC_TIMEOUT = float(os.environ.get("MINERU_COLAB_FALLBACK_BASIC_TIMEOUT", {json.dumps(str(int(FALLBACK_BASIC_TIMEOUT)))}))
_FALLBACK_FLASH_TIMEOUT = float(os.environ.get("MINERU_COLAB_FALLBACK_FLASH_TIMEOUT", {json.dumps(str(int(FALLBACK_FLASH_TIMEOUT)))}))
_VLM_HANG_THRESHOLD = int(os.environ.get("MINERU_COLAB_VLM_HANG_THRESHOLD", {json.dumps(str(VLM_HANG_THRESHOLD))}))
_PYPDF_FALLBACK_MAX_RATIO = float(os.environ.get("MINERU_COLAB_FALLBACK_MAX_RATIO", {json.dumps(str(PYPDF_FALLBACK_MAX_RATIO))}))
_HEARTBEAT_INTERVAL = float(os.environ.get("MINERU_COLAB_HEARTBEAT_INTERVAL", "30"))
_PART_DIR_RE = re.compile(r"^p(\\d+)_(\\d+)$")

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

def _kill_process_group(proc):
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            pass
    else:
        try:
            from mineru_md.extract.bisect_core import kill_process_group as _local_kill
            _local_kill(proc)
            return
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
        # Unconditionally reap any detached GPU/vLLM worker children in the process group.
        _kill_process_group(proc)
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
pypdf_fallback_pages = 0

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
        if s < end and e > start and _is_part_done(child):
            found.append((max(s, start), min(e, end)))
    found.sort()
    return found

def _check_fallback_circuit_breaker():
    if total_pages <= 0 or pypdf_fallback_pages <= 0:
        return
    if pypdf_fallback_pages >= total_pages or (pypdf_fallback_pages / float(total_pages)) > _PYPDF_FALLBACK_MAX_RATIO:
        raise RuntimeError(
            f"pypdf fallback circuit breaker tripped for {{REMOTE_PDF.name}}: "
            f"{{pypdf_fallback_pages}}/{{total_pages}} pages fell back to plain pypdf text "
            f"(limit={{int(_PYPDF_FALLBACK_MAX_RATIO * 100)}}%). Aborting to prevent degraded output."
        )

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
    global active_tier, vlm_hang_count, pypdf_fallback_pages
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

    # Track isolated VLM timeouts AND OOM/exit-code crashes; demote remaining chapter ranges to --tier basic
    if cli_kind == "mineru-kit" and tier_used in ("standard", "advanced"):
        vlm_hang_count += 1
        if (
            vlm_hang_count >= _VLM_HANG_THRESHOLD
            and TIER in ("standard", "advanced")
            and active_tier != "basic"
        ):
            active_tier = "basic"
            fail_kind = "VLM timeouts" if timed_out else "VLM failures"
            print(
                f"[WARN] [colab-runner] Repeated {{fail_kind}} ({{_VLM_HANG_THRESHOLD}}+) in {{REMOTE_PDF.name}} -> "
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

    # Final fallback: extract page text cleanly via pypdf (subject to circuit breaker)
    if part_pdf != REMOTE_PDF:
        part_pdf.unlink(missing_ok=True)
    pypdf_fallback_pages += 1
    _check_fallback_circuit_breaker()
    part_dir.mkdir(parents=True, exist_ok=True)
    extracted_text = reader.pages[start].extract_text() or ""
    body = extracted_text.strip()
    if timed_out:
        fb_header = f"<!-- MINERU_FALLBACK_PAGE {{start + 1}}: MinerU timed out on this page; extracted via pypdf -->"
    else:
        fb_header = f"<!-- MINERU_FALLBACK_PAGE {{start + 1}}: MinerU failed on this page ({{reason}}); extracted via pypdf -->"
    fallback_md = fb_header + "\\n\\n" + (body + "\\n" if body else "")
    (part_dir / f"page_{{start + 1:04d}}.md").write_text(fallback_md, encoding="utf-8")
    (part_dir / ".part_done").write_text("fallback-pypdf\\n", encoding="utf-8")
    print(f"[WARN] [colab-runner] Fallback pypdf used for page {{start + 1}} ({{reason}})", flush=True)

for _start in range(0, total_pages, PAGES_PER_SPLIT):
    _end = min(_start + PAGES_PER_SPLIT, total_pages)
    _parse_range(_start, _end)

_check_fallback_circuit_breaker()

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


__all__ = [
    "TIMEOUT_BASE",
    "TIMEOUT_PER_PAGE",
    "TIMEOUT_MAX",
    "BASIC_TIMEOUT_BASE",
    "BASIC_TIMEOUT_PER_PAGE",
    "BASIC_TIMEOUT_MAX",
    "FALLBACK_BASIC_TIMEOUT",
    "FALLBACK_FLASH_TIMEOUT",
    "VLM_HANG_THRESHOLD",
    "PYPDF_FALLBACK_MAX_RATIO",
    "MINERU_INSTALL_SPEC",
    "PYPDF_INSTALL_SPEC",
    "VLLM_ENV_DEFAULTS",
    "calc_part_timeout",
    "should_trip_fallback_circuit_breaker",
    "kill_process_group",
    "run_subprocess_bounded",
    "build_remote_parse_script",
]
