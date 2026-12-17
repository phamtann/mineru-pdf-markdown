"""Unit tests for automated Google Colab CLI runner, doctor Colab auth, and DeepSeek preset."""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path
from typing import Callable, List, Optional

import pytest

from mineru_md.config import AppConfig
from mineru_md.doctor import run_doctor
from mineru_md.extract.base import ExtractOptions
from mineru_md.extract.colab import (
    ColabAuthStatus,
    ColabExtractionBackend,
    ColabRemoteResult,
    ColabRunnerError,
    ColabRunOptions,
    check_colab_auth,
    find_colab_cli,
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

    # Bootstrap script checks nvidia-smi, installs mineru>=4.4 + pypdf, uses heartbeat & DEVNULL
    assert "nvidia-smi" in seen_scripts[0]
    assert "mineru>=4.4" in seen_scripts[0]
    assert "pypdf" in seen_scripts[0]
    assert "_run_with_heartbeat" in seen_scripts[0]
    assert "subprocess.DEVNULL" in seen_scripts[0]
    # Parse scripts use mineru-kit parse --format zip --tier standard + heartbeat + DEVNULL
    assert "--format" in seen_scripts[1] and "--tier" in seen_scripts[1]
    assert "_run_with_heartbeat" in seen_scripts[1]
    assert "subprocess.DEVNULL" in seen_scripts[1]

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


def test_run_mineru_on_colab_503_capacity_hint(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("cap.pdf", num_pages=1)
    fake_bin = tmp_path / "colab.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: fake_bin)

    _install_fake_colab_subprocesses(
        monkeypatch,
        lambda cmd: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="HTTP 503 Service Unavailable: backend capacity exhausted"
        ),
    )

    with pytest.raises(ColabRunnerError, match="--gpu T4"):
        run_mineru_on_colab([pdf], tmp_path / "cap_out", opts=ColabRunOptions(gpu="L4"))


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
