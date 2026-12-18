"""Unit tests for automated Google Colab CLI runner, doctor Colab auth, and DeepSeek preset."""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import pytest

from mineru_md.config import AppConfig
from mineru_md.doctor import run_doctor
from mineru_md.extract.base import ExtractOptions, VALID_MINERU_TIERS
from mineru_md.extract.colab import (
    VALID_COLAB_TIERS,
    ColabAuthStatus,
    ColabExtractionBackend,
    ColabRemoteResult,
    ColabRunnerError,
    ColabRunOptions,
    ColabWallTimeoutError,
    _build_parse_script,
    _exec_colab_script_with_retry,
    check_colab_auth,
    find_colab_cli,
    ingest_colab_output,
    run_mineru_on_colab,
)
from mineru_md.llm.presets import get_preset, resolve_provider_settings


class _FakePopen:
    """Minimal subprocess.Popen stub for testing live-streaming colab exec."""

    def __init__(
        self,
        cmd: List[str],
        *,
        returncode: int = 0,
        output: str = "ok\n",
        raise_on_wait: Optional[BaseException] = None,
    ) -> None:
        self.cmd = list(cmd)
        self.returncode = returncode
        self.stdout = io.StringIO(output)
        self._raise_on_wait = raise_on_wait
        self.killed = False

    def wait(self, timeout=None) -> int:
        if self._raise_on_wait is not None:
            raise self._raise_on_wait
        return self.returncode

    def kill(self) -> None:
        self.killed = True


def _install_fake_colab_subprocesses(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[List[str]], subprocess.CompletedProcess[str]],
) -> None:
    """Patch both subprocess.run and subprocess.Popen in mineru_md.extract.colab."""

    def fake_run(cmd: List[str], **kwargs):
        return handler(list(cmd))

    def fake_popen(cmd: List[str], **kwargs):
        res = handler(list(cmd))
        combined = "\n".join(p for p in (res.stdout, res.stderr) if p)
        return _FakePopen(cmd, returncode=res.returncode, output=(combined + "\n") if combined else "")

    monkeypatch.setattr("mineru_md.extract.colab.subprocess.run", fake_run)
    monkeypatch.setattr("mineru_md.extract.colab.subprocess.Popen", fake_popen)


# --------------------------------------------------------------------------- #
# 1. find_colab_cli & check_colab_auth
# --------------------------------------------------------------------------- #
def test_find_colab_cli_prefers_venv_sibling_then_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv_scripts = tmp_path / ".venv" / "Scripts"
    venv_scripts.mkdir(parents=True)
    fake_py = venv_scripts / ("python.exe" if os.name == "nt" else "python")
    fake_py.write_text("", encoding="utf-8")
    fake_colab = venv_scripts / ("colab.exe" if os.name == "nt" else "colab")
    fake_colab.write_text("", encoding="utf-8")

    monkeypatch.setattr("mineru_md.extract.colab.sys.executable", str(fake_py))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/colab")

    found = find_colab_cli()
    assert found == fake_colab

    # Remove venv sibling -> falls back to PATH
    fake_colab.unlink()
    assert find_colab_cli() == Path("/usr/local/bin/colab")

    # Neither sibling nor PATH -> None
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert find_colab_cli() is None


def test_check_colab_auth_parses_usage_and_handles_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")

    # 1) Logged-in output from google-colab-cli 0.8.1
    def ok_usage(cmd, **kwargs):
        assert cmd == [str(fake_bin), "usage"]
        assert kwargs.get("stdin") == subprocess.DEVNULL
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=(
                "Current balance: 534.64 compute units\n"
                "Usage rate: 0.00/hr\n"
                "Active assignments: 0\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("mineru_md.extract.colab.subprocess.run", ok_usage)
    st = check_colab_auth(fake_bin)
    assert st.installed is True
    assert st.binary_path == fake_bin
    assert st.logged_in is True
    assert st.balance_cu == pytest.approx(534.64)
    assert st.usage_rate == pytest.approx(0.0)
    assert st.active_assignments == 0

    # 2) Non-zero return code (unauthenticated)
    monkeypatch.setattr(
        "mineru_md.extract.colab.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="401 Unauthorized"),
    )
    st_err = check_colab_auth(fake_bin)
    assert st_err.installed is True
    assert st_err.logged_in is False
    assert "401" in st_err.raw_message

    # 3) Timeout (e.g. blocked waiting for OAuth browser flow)
    def raise_timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 15)

    monkeypatch.setattr("mineru_md.extract.colab.subprocess.run", raise_timeout)
    st_to = check_colab_auth(fake_bin)
    assert st_to.installed is True
    assert st_to.logged_in is False
    assert "timed out" in st_to.raw_message.lower()

    # 4) Not installed
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: None)
    st_none = check_colab_auth(None)
    assert st_none.installed is False
    assert st_none.logged_in is False


# --------------------------------------------------------------------------- #
# 2. run_mineru_on_colab full flow, resume skip, retry, capacity hint, stop
# --------------------------------------------------------------------------- #
def test_run_mineru_on_colab_full_flow_multiple_pdfs(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf1 = make_pdf("ch01_intro.pdf", num_pages=2)
    pdf2 = make_pdf("ch02_cmos.pdf", num_pages=3)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")

    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    seen_cmds: List[List[str]] = []
    seen_scripts: List[str] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        sub = cmd[1]
        if sub == "exec":
            f_idx = cmd.index("-f") + 1
            seen_scripts.append(Path(cmd[f_idx]).read_text(encoding="utf-8"))
        elif sub == "download":
            remote_zip = cmd[4]
            local_zip = Path(cmd[5])
            stem = Path(remote_zip).stem
            zbytes = make_mineru_zip(
                f"# Extracted {stem}\n\n![Figure](images/fig.png)\n",
                images={"images/fig.png": f"IMG_{stem}".encode("utf-8")},
            )
            local_zip.parent.mkdir(parents=True, exist_ok=True)
            local_zip.write_bytes(zbytes)
        return subprocess.CompletedProcess(cmd, 0, stdout="[colab-runner] ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)

    events: List[tuple[int, int, str]] = []
    out_dir = tmp_path / "colab_out"
    res = run_mineru_on_colab(
        [pdf1, pdf2],
        out_dir,
        opts=ColabRunOptions(gpu="L4", tier="standard", language="en"),
        progress_cb=lambda i, n, msg: events.append((i, n, msg)),
    )

    assert isinstance(res, ColabRemoteResult)
    assert res.gpu == "L4"
    assert res.tier == "standard"
    assert res.session_stopped is True
    assert len(res.items) == 2
    assert len(events) == 2

    # Verify exact google-colab-cli 0.8.1 command sequence (including post-bootstrap restart-kernel)
    subcommands = [c[1] for c in seen_cmds]
    assert subcommands == [
        "new",
        "exec",  # bootstrap
        "restart-kernel",  # clean kernel + websocket after pip install
        "upload",
        "exec",  # parse ch01
        "download",
        "upload",
        "exec",  # parse ch02
        "download",
        "stop",
    ]
    assert seen_cmds[0][2:] == ["-s", res.session_name, "--gpu", "L4"]
    # Finite idle timeout (NEVER --timeout 0)
    t_idx = seen_cmds[1].index("--timeout")
    assert int(seen_cmds[1][t_idx + 1]) == 180
    assert seen_cmds[2] == [str(fake_bin), "restart-kernel", "-s", res.session_name]
    assert seen_cmds[-1] == [str(fake_bin), "stop", "-s", res.session_name]

    # Bootstrap script checks nvidia-smi, installs mineru[full]>=4.4 + pypdf, sets VLLM_USE_FLASHINFER_SAMPLER=0
    assert "nvidia-smi" in seen_scripts[0]
    assert "mineru[full]>=4.4" in seen_scripts[0]
    assert "VLLM_USE_FLASHINFER_SAMPLER" in seen_scripts[0]
    assert "pypdf" in seen_scripts[0]
    assert "_run_with_heartbeat" in seen_scripts[0]
    assert "subprocess.DEVNULL" in seen_scripts[0]
    # Parse scripts use mineru-kit parse --format zip --tier standard + heartbeat + DEVNULL, without Windows ctypes bloat
    assert "--format" in seen_scripts[1] and "--tier" in seen_scripts[1]
    assert "_run_with_heartbeat" in seen_scripts[1]
    assert "subprocess.DEVNULL" in seen_scripts[1]
    assert "CreateJobObjectW" not in seen_scripts[1]
    assert "CreateToolhelp32Snapshot" not in seen_scripts[1]
    assert "os.killpg(proc.pid, signal.SIGKILL)" in seen_scripts[1]
    assert "os.getpgid" not in seen_scripts[1]

    # Verify consolidated outputs & .done markers
    for pdf, con in res.items:
        assert con.merged_markdown is not None and con.merged_markdown.is_file()
        assert f"Extracted {pdf.stem}" in con.merged_markdown.read_text(encoding="utf-8")
        assert (out_dir / pdf.stem / ".done").is_file()
        assert con.images_unique == 1


def test_run_mineru_on_colab_retries_once_with_kernel_restart_on_timeout(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("flaky_ws.pdf", num_pages=2)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    seen_cmds: List[List[str]] = []
    parse_attempts = {"n": 0}

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        sub = cmd[1]
        if sub == "exec":
            script_name = Path(cmd[cmd.index("-f") + 1]).name
            if script_name.startswith("parse_"):
                parse_attempts["n"] += 1
                if parse_attempts["n"] == 1:
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="", stderr="Error: No output for 180s (timed out)"
                    )
        elif sub == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Recovered After Restart\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)

    res = run_mineru_on_colab([pdf], tmp_path / "retry_out", opts=ColabRunOptions(gpu="T4"))
    assert parse_attempts["n"] == 2
    assert res.session_stopped is True
    assert "Recovered After Restart" in res.items[0][1].merged_markdown.read_text(encoding="utf-8")
    # Post-bootstrap restart-kernel + retry restart-kernel = 2 restarts
    restarts = [c for c in seen_cmds if c[1] == "restart-kernel"]
    assert len(restarts) == 2


def test_run_mineru_on_colab_503_retries_until_l4_provisioned(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("cap_retry.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    sleeps: List[float] = []
    monkeypatch.setattr("mineru_md.extract.colab.time.sleep", lambda secs: sleeps.append(secs))

    new_cmds: List[List[str]] = []
    stop_cmds: List[List[str]] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        sub = cmd[1]
        if sub == "new":
            new_cmds.append(list(cmd))
            if len(new_cmds) <= 2:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="HTTP 503 Service Unavailable: backend capacity exhausted"
                )
        elif sub == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Provisioned After 503 Retry\n"))
        elif sub == "stop":
            stop_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)

    res = run_mineru_on_colab([pdf], tmp_path / "cap_retry_out", opts=ColabRunOptions(gpu="L4"))
    assert res.gpu == "L4"
    assert res.session_stopped is True
    assert len(new_cmds) == 3
    assert all(c[c.index("--gpu") + 1] == "L4" for c in new_cmds)
    # Each retry without explicit session_name generates a fresh unique session name
    session_names = [c[c.index("-s") + 1] for c in new_cmds]
    assert len(set(session_names)) == 3
    assert res.session_name == session_names[-1]
    assert sleeps == [60, 60]
    assert stop_cmds and stop_cmds[-1] == [str(fake_bin), "stop", "-s", res.session_name]
    assert "Provisioned After 503 Retry" in res.items[0][1].merged_markdown.read_text(encoding="utf-8")


def test_run_mineru_on_colab_503_fallback_to_a100(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("cap_fallback.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    sleeps: List[float] = []
    monkeypatch.setattr("mineru_md.extract.colab.time.sleep", lambda secs: sleeps.append(secs))

    # Case 1: L4 hits 503 -> immediately falls back to A100 with 0 sleeps
    new_gpus: List[str] = []

    def handler_immediate_a100(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "new":
            gpu = cmd[cmd.index("--gpu") + 1]
            new_gpus.append(gpu)
            if gpu == "L4":
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="HTTP 503 Service Unavailable: cannot assign L4"
                )
        elif cmd[1] == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Fallback A100 OK\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler_immediate_a100)
    res = run_mineru_on_colab(
        [pdf],
        tmp_path / "cap_a100_out",
        opts=ColabRunOptions(gpu="L4", fallback_gpu="A100"),
    )
    assert res.gpu == "A100"
    assert res.session_stopped is True
    assert new_gpus == ["L4", "A100"]
    assert sleeps == []

    # Case 2: Both L4 and A100 hit 503 in round 1 -> sleeps 60s -> succeeds on A100 in round 2
    new_gpus.clear()
    sleeps.clear()
    attempts = {"n": 0}

    def handler_round2_a100(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "new":
            attempts["n"] += 1
            gpu = cmd[cmd.index("--gpu") + 1]
            new_gpus.append(gpu)
            if attempts["n"] <= 3:  # round 1: L4, A100; round 2: L4 -> all 503
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503 capacity unavailable")
        elif cmd[1] == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Round 2 A100 OK\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler_round2_a100)
    res2 = run_mineru_on_colab(
        [pdf],
        tmp_path / "cap_a100_r2_out",
        opts=ColabRunOptions(gpu="L4", fallback_gpu="a100"),
    )
    assert res2.gpu == "A100"
    assert new_gpus == ["L4", "A100", "L4", "A100"]
    assert sleeps == [60]


def test_run_mineru_on_colab_401_fatal_fails_fast_without_retry(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("auth_fail.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    sleeps: List[float] = []
    monkeypatch.setattr("mineru_md.extract.colab.time.sleep", lambda secs: sleeps.append(secs))

    seen_cmds: List[List[str]] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="HTTP 401 Unauthorized: please login")

    _install_fake_colab_subprocesses(monkeypatch, handler)
    with pytest.raises(ColabRunnerError, match="401 Unauthorized"):
        run_mineru_on_colab(
            [pdf],
            tmp_path / "auth_fail_out",
            opts=ColabRunOptions(gpu="L4", fallback_gpu="A100"),
        )

    assert len(seen_cmds) == 1
    assert seen_cmds[0][1] == "new"
    assert sleeps == []


def test_run_mineru_on_colab_provision_max_wait_stops_when_exceeded(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("max_wait.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    sleeps: List[float] = []
    monkeypatch.setattr("mineru_md.extract.colab.time.sleep", lambda secs: sleeps.append(secs))

    new_calls = {"n": 0}

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "new":
            new_calls["n"] += 1
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="HTTP 503 Service Unavailable: no GPU available"
        )

    _install_fake_colab_subprocesses(monkeypatch, handler)

    with pytest.raises(ColabRunnerError, match="provision_max_wait=120s") as exc_info:
        run_mineru_on_colab(
            [pdf],
            tmp_path / "max_wait_out",
            opts=ColabRunOptions(
                gpu="L4",
                provision_retry_interval=60,
                provision_max_wait=120,
            ),
        )

    assert "--gpu T4" not in str(exc_info.value)
    assert new_calls["n"] == 3
    assert sleeps == [60, 60]


def test_run_mineru_on_colab_resume_skips_completed_and_avoids_vm(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf1 = make_pdf("ch01.pdf", num_pages=1)
    pdf2 = make_pdf("ch02.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    out_dir = tmp_path / "resume_out"
    ch1_dir = out_dir / "ch01"
    ch1_dir.mkdir(parents=True)
    (ch1_dir / "ch01.md").write_text("# Already Done Chapter 1\n", encoding="utf-8")
    (ch1_dir / ".done").write_text("ok\n", encoding="utf-8")

    seen_cmds: List[List[str]] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if cmd[1] == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Chapter 2 Fresh\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)

    # First run: ch01 skipped via .done, ONLY ch02 uploaded/parsed/downloaded
    res1 = run_mineru_on_colab([pdf1, pdf2], out_dir)
    assert len(res1.items) == 2
    assert res1.items[0][1].merged_markdown == ch1_dir / "ch01.md"
    uploads = [c for c in seen_cmds if c[1] == "upload"]
    assert len(uploads) == 1
    assert "ch02.pdf" in uploads[0][4]
    assert seen_cmds[-1][1] == "stop"

    # Second run: BOTH ch01 and ch02 have .done -> ZERO colab CLI calls (no GPU VM allocated!)
    seen_cmds.clear()
    res2 = run_mineru_on_colab([pdf1, pdf2], out_dir)
    assert seen_cmds == []
    assert res2.session_stopped is True
    assert len(res2.items) == 2


def test_run_mineru_on_colab_guaranteed_stop_on_error_and_interrupt(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("fail_case.pdf", num_pages=2)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    # Case A: Non-transient exception during remote parse -> colab stop MUST run in finally
    cmds_a: List[List[str]] = []

    def fail_on_parse(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        cmds_a.append(list(cmd))
        if cmd[1] == "exec" and Path(cmd[cmd.index("-f") + 1]).name.startswith("parse_"):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="CUDA OOM")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, fail_on_parse)
    with pytest.raises(ColabRunnerError, match="CUDA OOM"):
        run_mineru_on_colab([pdf], tmp_path / "out_a", opts=ColabRunOptions(session_name="err-sess"))

    assert any(c[1] == "stop" and "-s" in c and "err-sess" in c for c in cmds_a)

    # Case B: KeyboardInterrupt during upload -> colab stop MUST still run in finally
    cmds_b: List[List[str]] = []

    def interrupt_on_upload(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        cmds_b.append(list(cmd))
        if cmd[1] == "upload":
            raise KeyboardInterrupt("user cancelled")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, interrupt_on_upload)
    with pytest.raises(KeyboardInterrupt):
        run_mineru_on_colab([pdf], tmp_path / "out_b", opts=ColabRunOptions(session_name="int-sess"))

    assert any(c[1] == "stop" and "-s" in c and "int-sess" in c for c in cmds_b)


def test_run_mineru_on_colab_reuses_named_session_and_respects_keep_session(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("reuse.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    seen_cmds: List[List[str]] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout="NAME      GPU\nshared-l4 L4\n", stderr="")
        if cmd[1] == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Reused Session Output\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)

    res = run_mineru_on_colab(
        [pdf],
        tmp_path / "out_reuse",
        opts=ColabRunOptions(gpu="L4", session_name="shared-l4", keep_session=True),
    )
    subs = [c[1] for c in seen_cmds]
    assert "sessions" in subs
    assert "new" not in subs
    assert "stop" not in subs
    assert res.session_stopped is False
    assert res.session_name == "shared-l4"


def test_colab_extraction_backend_remote_dispatch_and_default_notebook(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("chapter1.pdf", num_pages=2)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Remote Chapter 1\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)

    backend = ColabExtractionBackend()

    # Remote dispatch when options.extra["remote"] is True
    remote_res = backend.extract(
        pdf,
        tmp_path / "remote_out",
        opts=ExtractOptions(
            local_mode="standard",
            language="en",
            extra={"remote": True, "gpu": "T4"},
        ),
    )
    assert remote_res.backend == "colab"
    assert remote_res.metadata["remote"] is True
    assert remote_res.metadata["gpu"] == "T4"
    assert remote_res.metadata["session_stopped"] is True
    assert remote_res.merged_markdown is not None
    assert "Remote Chapter 1" in remote_res.merged_markdown.read_text(encoding="utf-8")

    # Default (remote=False) still generates .ipynb notebook
    nb_res = backend.extract(pdf, tmp_path / "nb_out", opts=ExtractOptions())
    assert nb_res.merged_markdown is None
    assert Path(nb_res.metadata["notebook_path"]).is_file()


# --------------------------------------------------------------------------- #
# 3. Doctor Colab Auth Check & DeepSeek Live Model Preset
# --------------------------------------------------------------------------- #
def test_doctor_reports_colab_authed_balance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig.load(
        env={
            "DEEPSEEK_API_KEY": "sk-test-only",
            "MINERU_KATEX_DIR": str(tmp_path / "katex"),
        },
        load_dotenv_files=False,
    )
    monkeypatch.setattr(
        "mineru_md.extract.colab.find_colab_cli",
        lambda: tmp_path / ".venv" / "Scripts" / "colab.exe",
    )
    monkeypatch.setattr(
        "mineru_md.extract.colab.check_colab_auth",
        lambda bin_path=None, **kw: ColabAuthStatus(
            installed=True,
            binary_path=bin_path,
            logged_in=True,
            balance_cu=534.64,
            usage_rate=0.0,
            active_assignments=0,
            raw_message="Current balance: 534.64 compute units",
        ),
    )
    monkeypatch.setattr("mineru_md.doctor.discover_js_runtime", lambda: None)
    monkeypatch.setattr("mineru_md.doctor.probe_gpu_vram", lambda: None)

    report = run_doctor(check_network=False, install_katex=False, config=cfg)
    by_name = {c.name: c for c in report.checks}
    chk = by_name["cloud-clis"]
    assert chk.status == "ok"
    assert "colab=authed (534.64 CU)" in chk.summary
    assert chk.details["colab_authed"] is True
    assert chk.details["colab_balance_cu"] == pytest.approx(534.64)


def test_deepseek_preset_live_model_and_aliases() -> None:
    ds = get_preset("deepseek")
    assert ds.default_model == "deepseek-flash"
    assert "deepseek-chat" in ds.aliases
    assert "deepseek-v4.1-flash-1214" in ds.aliases
    assert "deepseek-v4-pro" in ds.aliases

    # Legacy alias normalizes cleanly to live working API model ID
    assert resolve_provider_settings("deepseek", model="deepseek-v4.1-flash-1214").model == "deepseek-flash"
    assert (
        resolve_provider_settings("deepseek", env={"DEEPSEEK_MODEL": "deepseek-v4.1-flash-1214"}).model
        == "deepseek-flash"
    )
    # Valid live IDs pass through untouched
    assert resolve_provider_settings("deepseek", model="deepseek-chat").model == "deepseek-chat"
    assert resolve_provider_settings("deepseek", model="deepseek-v4-pro").model == "deepseek-v4-pro"


# --------------------------------------------------------------------------- #
# 4. P0/P1 Regression Tests (Leak Prevention, Retries, Resume, Encryption)
# --------------------------------------------------------------------------- #
def test_colab_new_timeout_still_attempts_stop(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("timeout_new.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)
    monkeypatch.setattr("mineru_md.extract.colab.time.sleep", lambda _: None)

    seen_cmds: List[List[str]] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if cmd[1] == "new":
            raise subprocess.TimeoutExpired(cmd, 300)
        return subprocess.CompletedProcess(cmd, 0, stdout="stopped\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)
    with pytest.raises(ColabRunnerError, match="timed out"):
        run_mineru_on_colab([pdf], tmp_path / "out", opts=ColabRunOptions(session_name="to-sess"))

    assert any(c[1] == "stop" and "to-sess" in c for c in seen_cmds)


def test_stop_colab_session_retries_and_defers_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mineru_md.extract.colab import _stop_colab_session

    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.time.sleep", lambda _: None)

    # Case 1: Transient failures succeed on 3rd attempt
    attempts = {"n": 0}

    def flaky_stop(cmd, **kw):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="network glitch")
        return subprocess.CompletedProcess(cmd, 0, stdout="stopped", stderr="")

    monkeypatch.setattr("mineru_md.extract.colab.subprocess.run", flaky_stop)
    ok, _ = _stop_colab_session(fake_bin, "s1", max_attempts=3)
    assert ok is True
    assert attempts["n"] == 3

    # Case 2: Second Ctrl+C during stop still finishes stop before re-raising KeyboardInterrupt
    attempts["n"] = 0

    def interrupt_then_stop(cmd, **kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise KeyboardInterrupt("second ctrl+c")
        return subprocess.CompletedProcess(cmd, 0, stdout="stopped", stderr="")

    monkeypatch.setattr("mineru_md.extract.colab.subprocess.run", interrupt_then_stop)
    with pytest.raises(KeyboardInterrupt):
        _stop_colab_session(fake_bin, "s2", max_attempts=3)
    assert attempts["n"] == 2


def test_reused_session_not_stopped_by_default(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("reuse_default.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    seen_cmds: List[List[str]] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout="NAME GPU\nmy-vm L4\n", stderr="")
        if cmd[1] == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Reused\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)
    res = run_mineru_on_colab(
        [pdf],
        tmp_path / "out_reuse_def",
        opts=ColabRunOptions(session_name="my-vm", keep_session=False),
    )
    assert not any(c[1] == "stop" for c in seen_cmds)
    assert res.session_stopped is False


def test_colab_resume_false_forces_reextract_and_retries_download(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("reextract.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)
    monkeypatch.setattr("mineru_md.extract.colab.time.sleep", lambda _: None)

    out_dir = tmp_path / "out_no_resume"
    done_dir = out_dir / "reextract"
    done_dir.mkdir(parents=True)
    (done_dir / "reextract.md").write_text("# Stale\n", encoding="utf-8")
    (done_dir / ".done").write_text("ok\n", encoding="utf-8")

    dl_attempts = {"n": 0}
    seen_scripts: List[str] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "exec":
            seen_scripts.append(Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8"))
        elif cmd[1] == "download":
            dl_attempts["n"] += 1
            if dl_attempts["n"] == 1:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="connection reset by peer")
            Path(cmd[5]).write_bytes(make_mineru_zip("# Fresh Output\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)
    res = run_mineru_on_colab([pdf], out_dir, opts=ColabRunOptions(resume=False))
    assert dl_attempts["n"] == 2
    assert "Fresh Output" in res.items[0][1].merged_markdown.read_text(encoding="utf-8")
    # Bootstrap validates version spec and parse script preserves REMOTE_PDF + reuses ZIP_PATH
    assert "_version_satisfies" in seen_scripts[0]
    assert "Reusing completed archive" in seen_scripts[1]
    assert "REMOTE_PDF.unlink" not in seen_scripts[1]


def test_colab_backend_remote_decrypts_encrypted_pdf_and_flat_output(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    locked = make_pdf("secret_ch.pdf", num_pages=4, password="pw")
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    uploaded_encrypted_flags: List[bool] = []
    uploaded_page_counts: List[int] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "upload":
            from pypdf import PdfReader

            r = PdfReader(cmd[4])
            uploaded_encrypted_flags.append(r.is_encrypted)
            uploaded_page_counts.append(len(r.pages))
        elif cmd[1] == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Decrypted & Sliced\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)
    backend = ColabExtractionBackend()
    out_dir = tmp_path / "flat_out"
    res = backend.extract(
        locked,
        out_dir,
        opts=ExtractOptions(
            pages="2-3",
            password="pw",
            extra={"remote": True, "gpu": "T4"},
        ),
    )
    assert uploaded_encrypted_flags == [False]
    assert uploaded_page_counts == [2]
    assert res.total_pages == 2
    # Flat output directly in out_dir (matching Cloud/Local backends)
    assert res.output_dir == out_dir.resolve()
    assert res.merged_markdown == out_dir.resolve() / "secret_ch.md"


# --------------------------------------------------------------------------- #
# 5. Adaptive Bisect, Process-Group Timeout Kill, Resume, & Wall-Timeout Tests
# --------------------------------------------------------------------------- #
def _make_text_pdf(path: Path, page_texts: List[str]) -> Path:
    """Create a multi-page PDF with real extractable text on each page."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        writer.write(fh)
    return path


def _pid_is_alive(pid: int) -> bool:
    """Cross-platform check whether a process ID is still running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _create_fake_mineru_kit_shim(
    shim_dir: Path,
    *,
    calls_log: Path,
    hung_pids_log: Path,
    hang_markers: Sequence[str] = ("PAGE_3_CONTENT",),
    hang_tiers: Sequence[str] = ("standard", "advanced"),
    fail_markers_by_tier: Optional[dict[str, List[str]]] = None,
) -> Path:
    """Create a cross-platform fake MinerU 4.4 ``mineru-kit`` CLI shim for bisect/tier tests."""
    import sys

    shim_dir.mkdir(parents=True, exist_ok=True)
    helper_py = shim_dir / "_fake_mineru_kit_impl.py"
    helper_py.write_text(
        f"""import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from pypdf import PdfReader

VALID_TIERS = ("flash", "basic", "standard", "advanced")
args = sys.argv[1:]
assert args[0] == "parse", f"unexpected args: {{args}}"
pdf_path = Path(args[1])
out_zip = Path(args[args.index("-o") + 1])
tier = args[args.index("--tier") + 1] if "--tier" in args else "standard"

reader = PdfReader(str(pdf_path))
page_texts = [(p.extract_text() or "").strip() for p in reader.pages]

calls_log = Path({str(calls_log)!r})
with open(calls_log, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tier": tier, "pages": page_texts}}) + "\\n")
    fh.flush()

if tier not in VALID_TIERS:
    print(f"Error: invalid --tier {{tier!r}} (expected one of {{VALID_TIERS}})", file=sys.stderr)
    sys.exit(1)

fail_markers_by_tier = {dict(fail_markers_by_tier or {})!r}
for marker in fail_markers_by_tier.get(tier, []):
    if any(marker in t for t in page_texts):
        print(f"Error: simulated {{tier}} failure on {{marker}}", file=sys.stderr)
        sys.exit(1)

hang_markers = {list(hang_markers)!r}
hang_tiers = {list(hang_tiers)!r}
should_hang = tier in hang_tiers and any(m in t for t in page_texts for m in hang_markers)
if should_hang:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pids_log = Path({str(hung_pids_log)!r})
    with open(pids_log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"shim_pid": os.getpid(), "child_pid": child.pid}}) + "\\n")
        fh.flush()
    time.sleep(60)
    sys.exit(0)

out_zip.parent.mkdir(parents=True, exist_ok=True)
md_body = "\\n\\n".join(f"## Extracted ({{tier}})\\n\\n{{t}}" for t in page_texts) + "\\n"
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("full.md", md_body.encode("utf-8"))
""",
        encoding="utf-8",
    )

    if os.name == "nt":
        shim = shim_dir / "mineru-kit.cmd"
        shim.write_text(
            f'@echo off\r\n"{sys.executable}" "{helper_py}" %*\r\n',
            encoding="utf-8",
        )
    else:
        shim = shim_dir / "mineru-kit"
        shim.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{helper_py}" "$@"\n',
            encoding="utf-8",
        )
        shim.chmod(0o755)
    return shim


def test_colab_defaults_and_cli_alignment() -> None:
    from mineru_md.cli import build_parser
    from mineru_md.config import MinerUConfig

    opts = ColabRunOptions()
    assert opts.gpu == "L4"
    assert opts.fallback_gpu is None
    assert opts.provision_retry_interval == 60
    assert opts.provision_max_wait == 0
    assert opts.pages_per_split == 25
    assert opts.timeout_per_part == 600

    # Cloud API / general defaults must stay at 100 pages / 1800s untouched
    assert ExtractOptions().pages_per_split == 100
    assert MinerUConfig().pages_per_split == 100

    parser = build_parser()
    ns_default = parser.parse_args(["colab", "run", "ch04.pdf", "-o", "out"])
    assert ns_default.pages_per_split == 25
    assert ns_default.timeout == 600
    assert ns_default.gpu == "L4"
    assert ns_default.fallback_gpu is None
    assert ns_default.provision_retry_interval == 60

    ns_alias = parser.parse_args(
        [
            "colab",
            "run",
            "ch04.pdf",
            "-o",
            "out",
            "--pages-per-split",
            "15",
            "--timeout-per-part",
            "420",
            "--fallback-gpu",
            "a100",
            "--provision-retry-interval",
            "30",
        ]
    )
    assert ns_alias.pages_per_split == 15
    assert ns_alias.timeout == 420
    assert ns_alias.fallback_gpu == "A100"
    assert ns_alias.provision_retry_interval == 30

    # Verify --fallback-gpu (case-insensitive) and --provision-retry-interval on convert, pipeline, book run
    ns_conv = parser.parse_args(
        [
            "convert",
            "ch04.pdf",
            "--backend",
            "colab",
            "--remote",
            "--fallback-gpu",
            "a100",
            "--provision-retry-interval",
            "45",
        ]
    )
    assert ns_conv.fallback_gpu == "A100"
    assert ns_conv.provision_retry_interval == 45

    ns_pipe = parser.parse_args(
        [
            "pipeline",
            "ch04.pdf",
            "--backend",
            "colab",
            "--colab-remote",
            "--fallback-gpu",
            "h100",
            "--provision-retry-interval",
            "90",
        ]
    )
    assert ns_pipe.fallback_gpu == "H100"
    assert ns_pipe.provision_retry_interval == 90

    ns_book = parser.parse_args(
        [
            "book",
            "run",
            "book.pdf",
            "-o",
            "out",
            "--backend",
            "colab",
            "--colab-remote",
            "--fallback-gpu",
            "A100",
            "--provision-retry-interval",
            "75",
        ]
    )
    assert ns_book.fallback_gpu == "A100"
    assert ns_book.provision_retry_interval == 75


def test_colab_tiers_and_timeout_formula(tmp_path: Path) -> None:
    import sys

    for expected in ("flash", "basic", "standard", "advanced"):
        assert expected in VALID_MINERU_TIERS
        assert expected in VALID_COLAB_TIERS
    assert "fast" not in VALID_MINERU_TIERS
    assert "fast" not in VALID_COLAB_TIERS

    # Run generated script with DEFAULT env vars on a 3p PDF -> verifies exact 60 + 3*8 = 84s timeout
    # and on a 1p PDF with --tier basic -> verifies exact 45 + 1*6 = 51s timeout
    shim_dir = tmp_path / "bin"
    calls_log = tmp_path / "calls.jsonl"
    hung_pids_log = tmp_path / "hung_pids.jsonl"
    _create_fake_mineru_kit_shim(
        shim_dir,
        calls_log=calls_log,
        hung_pids_log=hung_pids_log,
        hang_markers=(),
    )

    pdf_3p = _make_text_pdf(tmp_path / "three.pdf", ["P1", "P2", "P3"])
    script_std = tmp_path / "parse_std.py"
    script_src = _build_parse_script(
        remote_pdf=str(pdf_3p),
        safe_stem="three",
        tier="standard",
        language="en",
        pages_per_split=25,
        remote_out_dir=str(tmp_path / "out_std"),
        remote_zip=str(tmp_path / "three_std.zip"),
        remote_split_dir=str(tmp_path / "splits_std"),
    )
    assert "--tier fast" not in script_src
    script_std.write_text(script_src, encoding="utf-8")

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("MINERU_COLAB_")
    }
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")

    proc_std = subprocess.run(
        [sys.executable, str(script_std)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert proc_std.returncode == 0, f"STDOUT:\n{proc_std.stdout}\nSTDERR:\n{proc_std.stderr}"
    assert "Parsing pages 1-3 (3p, tier=standard, timeout=84s)" in proc_std.stdout

    # Also verify exact timeout curve for 1p, 6p, 12p, 25p, 40p on standard and basic
    ns = {"cli_kind": "mineru-kit"}
    exec(
        "\n".join(
            line
            for line in script_src.splitlines()
            if line.startswith(
                (
                    "import os",
                    "_TIMEOUT_",
                    "_BASIC_TIMEOUT_",
                    "_FALLBACK_",
                    "def _calc_part_timeout",
                    "    if cli_kind == \"mineru-kit\" and tier_name == \"basic\":",
                    "        return min(_BASIC_TIMEOUT_MAX",
                    "    return min(_TIMEOUT_MAX",
                )
            )
        ),
        ns,
    )
    calc = ns["_calc_part_timeout"]
    assert calc(1, "standard") == 68
    assert calc(3, "standard") == 84
    assert calc(6, "standard") == 108
    assert calc(12, "standard") == 156
    assert calc(25, "standard") == 260
    assert calc(40, "standard") == 300
    assert calc(1, "basic") == 51
    assert calc(6, "basic") == 81
    assert calc(12, "basic") == 117
    assert calc(25, "basic") == 195
    assert calc(40, "basic") == 240
    assert ns["_FALLBACK_BASIC_TIMEOUT"] == 90
    assert ns["_FALLBACK_FLASH_TIMEOUT"] == 60


def test_build_parse_script_bisect_basic_tier_and_process_group_kill(tmp_path: Path) -> None:
    import json
    import sys
    import zipfile

    page_markers = [f"PAGE_{i}_CONTENT" for i in range(1, 6)]
    pdf_path = _make_text_pdf(tmp_path / "ch04_hang.pdf", page_markers)
    shim_dir = tmp_path / "bin"
    calls_log = tmp_path / "calls.jsonl"
    hung_pids_log = tmp_path / "hung_pids.jsonl"
    _create_fake_mineru_kit_shim(
        shim_dir,
        calls_log=calls_log,
        hung_pids_log=hung_pids_log,
        hang_markers=("PAGE_3_CONTENT",),
        hang_tiers=("standard", "advanced"),
    )

    out_dir = tmp_path / "remote_out"
    split_dir = tmp_path / "remote_splits"
    zip_path = tmp_path / "ch04_hang.zip"
    script_path = tmp_path / "parse_ch04.py"
    script_path.write_text(
        _build_parse_script(
            remote_pdf=str(pdf_path),
            safe_stem="ch04_hang",
            tier="standard",
            language="en",
            pages_per_split=25,
            remote_out_dir=str(out_dir),
            remote_zip=str(zip_path),
            remote_split_dir=str(split_dir),
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
    env["MINERU_COLAB_TIMEOUT_BASE"] = "1.0"
    env["MINERU_COLAB_TIMEOUT_PER_PAGE"] = "0.2"
    env["MINERU_COLAB_TIMEOUT_MAX"] = "2.5"
    env["MINERU_COLAB_FALLBACK_BASIC_TIMEOUT"] = "2.0"
    env["MINERU_COLAB_FALLBACK_FLASH_TIMEOUT"] = "2.0"
    env["MINERU_COLAB_HEARTBEAT_INTERVAL"] = "0.5"

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "bisecting into 1-2 and 3-5" in proc.stdout
    assert "bisecting into 3-3 and 4-5" in proc.stdout
    assert "retrying with --tier basic" in proc.stdout
    assert "--tier fast" not in proc.stdout
    assert "Fallback pypdf used" not in proc.stdout

    # Process-group kill: every hanging shim + spawned child process MUST be dead!
    pid_records = [
        json.loads(line)
        for line in hung_pids_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(pid_records) >= 3  # 1-5, 3-5, and 3-3 (standard)
    for rec in pid_records:
        assert not _pid_is_alive(rec["shim_pid"]), f"Leaked shim PID {rec['shim_pid']}"
        assert not _pid_is_alive(rec["child_pid"]), f"Leaked child PID {rec['child_pid']}"

    # Verify --tier basic ran on isolated page 3 (and --tier fast was never invoked)
    calls = [
        json.loads(line)
        for line in calls_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(c["tier"] == "basic" and c["pages"] == ["PAGE_3_CONTENT"] for c in calls)
    assert all(c["tier"] != "fast" for c in calls)

    # ZIP written atomically; OUT_DIR & SPLIT_DIR cleaned up AFTER ZIP succeeded
    assert zip_path.is_file() and zip_path.stat().st_size > 0
    assert not out_dir.exists()
    assert not split_dir.exists()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert not any(n.endswith(".part_done") for n in names)

    # Ingest must merge pages 1..5 in exact page order 1, 2, 3, 4, 5!
    con = ingest_colab_output(zip_path, tmp_path / "ingested")
    assert con.merged_markdown is not None and con.merged_markdown.is_file()
    merged = con.merged_markdown.read_text(encoding="utf-8")
    positions = [merged.index(m) for m in page_markers]
    assert positions == sorted(positions)
    assert "(basic)" in merged


def test_build_parse_script_pypdf_fallback_and_per_part_resume(tmp_path: Path) -> None:
    import json
    import sys

    page_markers = [f"PAGE_{i}_CONTENT" for i in range(1, 6)]
    pdf_path = _make_text_pdf(tmp_path / "ch04_pypdf.pdf", page_markers)
    shim_dir = tmp_path / "bin"
    calls_log = tmp_path / "calls.jsonl"
    hung_pids_log = tmp_path / "hung_pids.jsonl"
    _create_fake_mineru_kit_shim(
        shim_dir,
        calls_log=calls_log,
        hung_pids_log=hung_pids_log,
        hang_markers=("PAGE_3_CONTENT",),
        hang_tiers=("standard", "basic", "flash"),  # Even basic & flash hang -> triggers pypdf fallback!
    )

    # Pre-seed completed part p0001_0002 to verify per-part resume does NOT wipe OUT_DIR
    out_dir = tmp_path / "remote_out"
    resumed_part = out_dir / "p0001_0002"
    resumed_part.mkdir(parents=True)
    (resumed_part / "full.md").write_text(
        "## Resumed\n\nPAGE_1_CONTENT\n\nPAGE_2_CONTENT\n",
        encoding="utf-8",
    )
    (resumed_part / ".part_done").write_text("ok\n", encoding="utf-8")

    split_dir = tmp_path / "remote_splits"
    zip_path = tmp_path / "ch04_pypdf.zip"
    script_path = tmp_path / "parse_ch04_pypdf.py"
    script_path.write_text(
        _build_parse_script(
            remote_pdf=str(pdf_path),
            safe_stem="ch04_pypdf",
            tier="standard",
            language="en",
            pages_per_split=25,
            remote_out_dir=str(out_dir),
            remote_zip=str(zip_path),
            remote_split_dir=str(split_dir),
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
    env["MINERU_COLAB_TIMEOUT_BASE"] = "1.2"
    env["MINERU_COLAB_TIMEOUT_PER_PAGE"] = "0.2"
    env["MINERU_COLAB_TIMEOUT_MAX"] = "2.5"
    env["MINERU_COLAB_FALLBACK_BASIC_TIMEOUT"] = "1.5"
    env["MINERU_COLAB_FALLBACK_FLASH_TIMEOUT"] = "1.5"
    env["MINERU_COLAB_HEARTBEAT_INTERVAL"] = "0.5"

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Resuming pages 1-5" in proc.stdout
    assert "retrying with --tier basic" in proc.stdout
    assert "retrying with --tier flash" in proc.stdout
    assert "[WARN] [colab-runner] Fallback pypdf used for page 3" in proc.stdout

    # Pages 1-2 must NOT have been re-parsed by mineru-kit (resumed from .part_done!)
    calls = [
        json.loads(line)
        for line in calls_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all("PAGE_1_CONTENT" not in c["pages"] and "PAGE_2_CONTENT" not in c["pages"] for c in calls)
    # Page 3 must have been attempted with standard -> basic -> flash before pypdf fallback
    p3_tiers = [c["tier"] for c in calls if c["pages"] == ["PAGE_3_CONTENT"]]
    assert p3_tiers == ["standard", "basic", "flash"]

    # All hung child processes must be dead
    for line in hung_pids_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        assert not _pid_is_alive(rec["shim_pid"])
        assert not _pid_is_alive(rec["child_pid"])

    # Ingest merges resumed p0001_0002 + fallback p0003_0003 + p0004_0005 in exact order 1..5!
    con = ingest_colab_output(zip_path, tmp_path / "ingested")
    assert con.merged_markdown is not None and con.merged_markdown.is_file()
    merged = con.merged_markdown.read_text(encoding="utf-8")
    assert "<!-- MINERU_FALLBACK_PAGE 3: MinerU timed out on this page; extracted via pypdf -->" in merged
    positions = [merged.index(m) for m in page_markers]
    assert positions == sorted(positions)


def test_build_parse_script_vlm_hang_demotes_remaining_ranges_to_basic(tmp_path: Path) -> None:
    import json
    import sys

    page_markers = [f"PAGE_{i}_CONTENT" for i in range(1, 9)]
    pdf_path = _make_text_pdf(tmp_path / "ch04_demote.pdf", page_markers)
    shim_dir = tmp_path / "bin"
    calls_log = tmp_path / "calls.jsonl"
    hung_pids_log = tmp_path / "hung_pids.jsonl"
    _create_fake_mineru_kit_shim(
        shim_dir,
        calls_log=calls_log,
        hung_pids_log=hung_pids_log,
        hang_markers=("PAGE_2_CONTENT", "PAGE_4_CONTENT", "PAGE_6_CONTENT"),
        hang_tiers=("standard", "advanced"),
        # Also simulate page 7 failing on --tier basic to verify basic bisect -> --tier flash fallback!
        fail_markers_by_tier={"basic": ["PAGE_7_CONTENT"]},
    )

    out_dir = tmp_path / "remote_out"
    split_dir = tmp_path / "remote_splits"
    zip_path = tmp_path / "ch04_demote.zip"
    script_path = tmp_path / "parse_ch04_demote.py"
    script_path.write_text(
        _build_parse_script(
            remote_pdf=str(pdf_path),
            safe_stem="ch04_demote",
            tier="standard",
            language="en",
            pages_per_split=4,
            remote_out_dir=str(out_dir),
            remote_zip=str(zip_path),
            remote_split_dir=str(split_dir),
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
    env["MINERU_COLAB_TIMEOUT_BASE"] = "1.2"
    env["MINERU_COLAB_TIMEOUT_PER_PAGE"] = "0.2"
    env["MINERU_COLAB_TIMEOUT_MAX"] = "2.5"
    env["MINERU_COLAB_BASIC_TIMEOUT_BASE"] = "1.2"
    env["MINERU_COLAB_BASIC_TIMEOUT_PER_PAGE"] = "0.2"
    env["MINERU_COLAB_BASIC_TIMEOUT_MAX"] = "2.0"
    env["MINERU_COLAB_FALLBACK_BASIC_TIMEOUT"] = "2.0"
    env["MINERU_COLAB_FALLBACK_FLASH_TIMEOUT"] = "2.0"
    env["MINERU_COLAB_HEARTBEAT_INTERVAL"] = "0.5"

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (
        "[WARN] [colab-runner] Repeated VLM timeouts (2+) in ch04_demote.pdf -> "
        "switching remaining ranges to --tier basic"
    ) in proc.stdout
    # Remaining chunk 5-8 runs with demoted --tier basic and basic timeout (1.2 + 4*0.2 = 2s)
    assert "Parsing pages 5-8 (4p, tier=basic, timeout=2s)" in proc.stdout

    calls = [
        json.loads(line)
        for line in calls_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Pages 5-8 must NEVER be called with --tier standard after demotion!
    pages_5_8 = {f"PAGE_{i}_CONTENT" for i in range(5, 9)}
    assert not any(
        c["tier"] == "standard" and any(p in pages_5_8 for p in c["pages"])
        for c in calls
    )
    # Page 4 itself (which triggered the 2nd VLM hang) still gets --tier basic fallback
    assert any(c["tier"] == "basic" and c["pages"] == ["PAGE_4_CONTENT"] for c in calls)
    # Page 6 succeeds cleanly under demoted --tier basic without hanging
    assert any(c["tier"] == "basic" and "PAGE_6_CONTENT" in c["pages"] for c in calls)
    # Page 7 fails under --tier basic -> bisects to 1p -> skips redundant basic -> succeeds on --tier flash
    p7_single_tiers = [c["tier"] for c in calls if c["pages"] == ["PAGE_7_CONTENT"]]
    assert p7_single_tiers == ["basic", "flash"]

    # All hung child processes must be dead
    for line in hung_pids_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        assert not _pid_is_alive(rec["shim_pid"])
        assert not _pid_is_alive(rec["child_pid"])

    # Ingest must merge all 8 pages in exact page order 1..8!
    con = ingest_colab_output(zip_path, tmp_path / "ingested")
    assert con.merged_markdown is not None and con.merged_markdown.is_file()
    merged = con.merged_markdown.read_text(encoding="utf-8")
    positions = [merged.index(m) for m in page_markers]
    assert positions == sorted(positions)
    assert "(standard)" in merged
    assert "(basic)" in merged
    assert "(flash)" in merged


def test_exec_colab_script_with_retry_distinguishes_idle_vs_wall_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    script = tmp_path / "parse_test.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    # Case 1: Idle timeout / websocket disconnect -> retries ONCE with kernel restart
    restarts: List[List[str]] = []
    exec_calls = {"n": 0}

    def fake_popen_idle(cmd: List[str], **kwargs):
        exec_calls["n"] += 1
        if exec_calls["n"] == 1:
            return _FakePopen(cmd, returncode=1, output="Error: websocket disconnected (No output for 180s)\n")
        return _FakePopen(cmd, returncode=0, output="[colab-runner] ok\n")

    def fake_run_restart(cmd: List[str], **kwargs):
        restarts.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="restarted", stderr="")

    monkeypatch.setattr("mineru_md.extract.colab.subprocess.Popen", fake_popen_idle)
    monkeypatch.setattr("mineru_md.extract.colab.subprocess.run", fake_run_restart)

    res = _exec_colab_script_with_retry(
        fake_bin,
        "sess-1",
        script,
        idle_timeout=180,
        wall_timeout=900,
        step_label="parse idle test",
        max_retries=1,
    )
    assert res.returncode == 0
    assert exec_calls["n"] == 2
    assert len(restarts) == 1 and restarts[0][1] == "restart-kernel"

    # Case 2: Wall-clock timeout (subprocess.TimeoutExpired) -> NEVER blindly retries or restarts kernel!
    restarts.clear()
    wall_calls = {"n": 0}
    killed_procs: List[_FakePopen] = []

    def fake_popen_wall(cmd: List[str], **kwargs):
        wall_calls["n"] += 1
        p = _FakePopen(cmd, raise_on_wait=subprocess.TimeoutExpired(cmd, 900))
        killed_procs.append(p)
        return p

    monkeypatch.setattr("mineru_md.extract.colab.subprocess.Popen", fake_popen_wall)

    with pytest.raises(ColabWallTimeoutError, match="wall-clock timed out"):
        _exec_colab_script_with_retry(
            fake_bin,
            "sess-1",
            script,
            idle_timeout=180,
            wall_timeout=900,
            step_label="parse wall test",
            max_retries=2,
        )

    assert wall_calls["n"] == 1
    assert restarts == []
    assert killed_procs and killed_procs[0].killed is True


# --------------------------------------------------------------------------- #
# 6. Wave 1 Stage 1 Regression Tests (Colab CU/503, Teardown, Circuit Breaker, Decrypt)
# --------------------------------------------------------------------------- #
def test_colab_provision_error_cu_exhausted_fatal_and_503_backend_not_found_transient() -> None:
    from mineru_md.extract.colab import _is_transient_provision_error

    # Exhausted Compute Units / quota MUST fail fast (never loop forever every 60s!)
    assert _is_transient_provision_error(
        ColabRunnerError("Resource exhausted: you have 0 compute units remaining")
    ) is False
    assert _is_transient_provision_error(
        ColabRunnerError("Colab usage limit exceeded for your account")
    ) is False
    assert _is_transient_provision_error(
        ColabRunnerError("Quota exceeded: insufficient compute units")
    ) is False

    # HTTP 503 "GPU backend not found" MUST be treated as transient capacity retry!
    assert _is_transient_provision_error(
        ColabRunnerError("503 Service Unavailable: GPU backend not found")
    ) is True


def test_colab_teardown_mid_handshake_and_notebook_unified_spec(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mineru_md.extract.colab import generate_colab_notebook

    # 1) Notebook uses mineru[full]>=4.4, VLLM_USE_FLASHINFER_SAMPLER=0, and --format zip
    nb_path = generate_colab_notebook(tmp_path / "unified.ipynb", gpu="L4", tier="standard")
    nb_src = nb_path.read_text(encoding="utf-8")
    assert "mineru[full]>=4.4" in nb_src
    assert "VLLM_USE_FLASHINFER_SAMPLER" in nb_src
    assert "--format" in nb_src

    # 2) Mid-handshake failure on `colab new` MUST trigger `colab stop` to avoid orphaning a VM
    pdf = make_pdf("handshake.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)
    monkeypatch.setattr("mineru_md.extract.colab.time.sleep", lambda _: None)

    seen_cmds: List[List[str]] = []

    def handshake_fail(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if cmd[1] == "new":
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="Error: websocket handshake failed after assignment"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="stopped", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handshake_fail)
    with pytest.raises(ColabRunnerError, match="websocket handshake"):
        run_mineru_on_colab([pdf], tmp_path / "hs_out", opts=ColabRunOptions(session_name="hs-sess"))

    assert any(c[1] == "stop" and "hs-sess" in c for c in seen_cmds)


def test_colab_run_predecrypts_encrypted_pdf_with_password(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pypdf import PdfReader

    enc_pdf = make_pdf("locked_direct.pdf", num_pages=2, password="secret")
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    uploaded_encrypted: List[bool] = []
    seen_scripts: List[str] = []

    def handler(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "upload":
            uploaded_encrypted.append(PdfReader(cmd[4]).is_encrypted)
        elif cmd[1] == "exec":
            seen_scripts.append(Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8"))
        elif cmd[1] == "download":
            Path(cmd[5]).write_bytes(make_mineru_zip("# Decrypted Direct Colab\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    _install_fake_colab_subprocesses(monkeypatch, handler)
    res = run_mineru_on_colab(
        [enc_pdf],
        tmp_path / "dec_direct_out",
        opts=ColabRunOptions(password="secret", timeout_per_part=480),
    )
    assert uploaded_encrypted == [False]
    assert len(res.items) == 1
    # Verify timeout_per_part propagated into remote parse script
    assert "480.0" in seen_scripts[1]


def test_build_parse_script_circuit_breaker_oom_demotion_and_overlap_resume(tmp_path: Path) -> None:
    import json
    import sys

    # 1) Total MinerU exit-1 failure trips circuit breaker (non-zero exit, no degraded ZIP)
    page_markers = [f"PAGE_{i}_CONTENT" for i in range(1, 5)]
    pdf_path = _make_text_pdf(tmp_path / "oom_all.pdf", page_markers)
    shim_dir = tmp_path / "bin_oom"
    calls_log = tmp_path / "oom_calls.jsonl"
    hung_pids_log = tmp_path / "oom_pids.jsonl"
    _create_fake_mineru_kit_shim(
        shim_dir,
        calls_log=calls_log,
        hung_pids_log=hung_pids_log,
        hang_markers=(),
        fail_markers_by_tier={
            "standard": page_markers,
            "basic": page_markers,
            "flash": page_markers,
        },
    )

    out_dir = tmp_path / "oom_out"
    zip_path = tmp_path / "oom_all.zip"
    script_path = tmp_path / "parse_oom.py"
    script_path.write_text(
        _build_parse_script(
            remote_pdf=str(pdf_path),
            safe_stem="oom_all",
            tier="standard",
            language="en",
            pages_per_split=2,
            remote_out_dir=str(out_dir),
            remote_zip=str(zip_path),
            remote_split_dir=str(tmp_path / "oom_splits"),
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
    env["MINERU_COLAB_HEARTBEAT_INTERVAL"] = "5"
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc.returncode != 0
    assert "pypdf fallback circuit breaker tripped" in (proc.stderr + proc.stdout)
    assert not zip_path.exists()

    # 2) Overlapping completed subrange across changed pages_per_split avoids duplicate parsing!
    pdf5 = _make_text_pdf(tmp_path / "overlap.pdf", [f"P{i}" for i in range(1, 6)])
    shim_ok = tmp_path / "bin_ok"
    calls_ok = tmp_path / "ok_calls.jsonl"
    _create_fake_mineru_kit_shim(
        shim_ok,
        calls_log=calls_ok,
        hung_pids_log=tmp_path / "ok_pids.jsonl",
        hang_markers=(),
    )
    ov_out = tmp_path / "ov_out"
    pre_done = ov_out / "p0001_0003"
    pre_done.mkdir(parents=True)
    (pre_done / "full.md").write_text("## Pre\n\nP1\nP2\nP3\n", encoding="utf-8")
    (pre_done / ".part_done").write_text("ok\n", encoding="utf-8")

    ov_zip = tmp_path / "overlap.zip"
    ov_script = tmp_path / "parse_overlap.py"
    ov_script.write_text(
        _build_parse_script(
            remote_pdf=str(pdf5),
            safe_stem="overlap",
            tier="standard",
            language="en",
            pages_per_split=2,  # chunks (1-2), (3-4), (5-5) overlap pre-done p0001_0003!
            remote_out_dir=str(ov_out),
            remote_zip=str(ov_zip),
            remote_split_dir=str(tmp_path / "ov_splits"),
        ),
        encoding="utf-8",
    )
    env2 = os.environ.copy()
    env2["PATH"] = str(shim_ok) + os.pathsep + env2.get("PATH", "")
    proc2 = subprocess.run(
        [sys.executable, str(ov_script)],
        env=env2,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc2.returncode == 0, f"STDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
    parsed_pages = [
        p
        for line in calls_ok.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for p in json.loads(line)["pages"]
    ]
    assert parsed_pages == ["P4", "P5"]

