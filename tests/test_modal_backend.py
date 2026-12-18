"""Offline unit tests for Modal Serverless L4 worker contract and extraction backend."""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
import types
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from pypdf import PdfReader

from mineru_md.config import AppConfig
from mineru_md.extract import (
    DEFAULT_MODAL_APP_NAME,
    DEFAULT_MODAL_FUNCTION_NAME,
    DEFAULT_MODAL_WORKER_PATH,
    ExtractOptions,
    ModalAuthStatus,
    ModalExtractionBackend,
    ModalRemoteResult,
    ModalRunOptions,
    ModalRunnerError,
    check_modal_status,
    deploy_modal_worker,
    get_backend,
    list_modal_profiles,
    run_mineru_on_modal,
)
from mineru_md.extract import modal_backend as mb


def _make_fake_modal_module(fn_obj: Any, version: str = "0.73.1") -> types.ModuleType:
    mod = types.ModuleType("modal")
    mod.__version__ = version  # type: ignore[attr-defined]

    class _FakeFunction:
        @staticmethod
        def from_name(app_name: str, function_name: str) -> Any:
            fn_obj.last_lookup = (app_name, function_name)
            return fn_obj

    mod.Function = _FakeFunction  # type: ignore[attr-defined]
    return mod


def _make_multiparts_zip(parts: Dict[str, Tuple[str, Dict[str, bytes]]]) -> bytes:
    """Create a ZIP structured as ``p0001_0002/full.md`` + ``p0001_0002/images/...``."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for part_dir, (md_text, images) in parts.items():
            zf.writestr(f"{part_dir}/full.md", md_text.encode("utf-8"))
            for rel, raw in images.items():
                zf.writestr(f"{part_dir}/{rel}", raw)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# 1. Modal Worker AST / Source Contract
# --------------------------------------------------------------------------- #
def test_modal_worker_ast_and_source_contract() -> None:
    worker_path = DEFAULT_MODAL_WORKER_PATH
    assert worker_path.is_file(), f"Worker file missing at {worker_path}"
    source = worker_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(worker_path))

    # Must NEVER use Modal Sandbox or region= anywhere.
    assert "Sandbox" not in source
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                assert kw.arg != "region", "modal_app/mineru_worker.py must NEVER pass region="

    # Inspect @app.function(...) decorator on parse_pdf_part
    parse_fn: Optional[ast.FunctionDef] = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "parse_pdf_part":
            parse_fn = node
            break
    assert parse_fn is not None, "parse_pdf_part function not found"

    arg_names = [a.arg for a in parse_fn.args.args]
    assert arg_names == ["pdf_bytes", "filename", "tier", "language", "pages_per_split"]
    default_vals = [ast.literal_eval(d) for d in parse_fn.args.defaults]
    assert default_vals == ["standard", "en", 64]
    assert ModalRunOptions().pages_per_split == 64

    fn_decorator: Optional[ast.Call] = None
    for dec in parse_fn.decorator_list:
        if (
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and dec.func.attr == "function"
        ):
            fn_decorator = dec
            break
    assert fn_decorator is not None, "parse_pdf_part must be decorated with @app.function(...)"

    dec_kwargs = {kw.arg: kw.value for kw in fn_decorator.keywords if kw.arg}
    assert ast.literal_eval(dec_kwargs["gpu"]) == "L4"
    assert ast.literal_eval(dec_kwargs["cpu"]) == 4.0
    assert ast.literal_eval(dec_kwargs["memory"]) == 16384
    scaledown = ast.literal_eval(dec_kwargs["scaledown_window"])
    assert 60 <= scaledown <= 120
    assert ast.literal_eval(dec_kwargs["timeout"]) == 1800
    assert ast.literal_eval(dec_kwargs["max_containers"]) == 4
    assert "volumes" in dec_kwargs

    # Check baked image, volume, subprocess safety, and fallback chain tokens
    assert 'APP_NAME = "mineru-pdf-markdown"' in source
    assert 'python_version="3.12"' in source
    for pkg in ("libgl1", "libglib2.0-0", "libgomp1", "poppler-utils", "gcc", "g++", "libc6-dev"):
        assert pkg in source
    assert source.index(".apt_install(") < source.index(".uv_pip_install(")
    assert '"mineru[full]>=4.4,<5"' in source
    assert '"pypdf>=4,<7"' in source
    assert "modal.Volume.from_name" in source
    assert "MODEL_VOLUME.commit()" in source
    assert "reload" in source
    assert "HF_HOME" in source
    assert "HUGGINGFACE_HUB_CACHE" in source
    assert "MODELSCOPE_CACHE" in source
    assert "MINERU_MODEL_SOURCE" in source
    assert "MINERU_UPDATE_CHECK_ENABLED" in source
    assert "VLLM_USE_FLASHINFER_SAMPLER" in source
    assert 'LOCAL_VLLM_CACHE_PATH = "/tmp/vllm_cache"' in source
    assert "subprocess.DEVNULL" in source
    assert "start_new_session" in source
    assert "os.killpg(proc.pid, signal.SIGKILL)" in source
    assert "os.getpgid" not in source
    assert '"mineru-kit"' in source
    assert '"parse"' in source
    assert '"--tier"' in source
    assert '"basic"' in source
    assert '"flash"' in source
    assert "MINERU_FALLBACK_PAGE" in source
    assert "_PYPDF_FALLBACK_MAX_RATIO" in source

    # Verify Modal worker timeout & demotion constants (tuned for 64-page windows + cold vLLM startup)
    from mineru_md.extract import bisect_core

    assert f"_TIMEOUT_BASE = {bisect_core.TIMEOUT_BASE}" in source
    assert f"_TIMEOUT_PER_PAGE = {bisect_core.TIMEOUT_PER_PAGE}" in source
    assert "_TIMEOUT_MAX = 600.0" in source
    assert f"_BASIC_TIMEOUT_BASE = {bisect_core.BASIC_TIMEOUT_BASE}" in source
    assert f"_BASIC_TIMEOUT_PER_PAGE = {bisect_core.BASIC_TIMEOUT_PER_PAGE}" in source
    assert "_BASIC_TIMEOUT_MAX = 420.0" in source
    assert "_COLD_INIT_ALLOWANCE = 180.0" in source
    assert f"_FALLBACK_BASIC_TIMEOUT = {bisect_core.FALLBACK_BASIC_TIMEOUT}" in source
    assert f"_FALLBACK_FLASH_TIMEOUT = {bisect_core.FALLBACK_FLASH_TIMEOUT}" in source
    assert "_VLM_HANG_THRESHOLD = 4" in source
    assert f"_PYPDF_FALLBACK_MAX_RATIO = {bisect_core.PYPDF_FALLBACK_MAX_RATIO}" in source


# --------------------------------------------------------------------------- #
# 2. Auth Status & Secret Redaction
# --------------------------------------------------------------------------- #
def test_check_modal_status_env_toml_missing_and_no_secret_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.delenv("MODAL_PROFILE", raising=False)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "nonexistent.modal.toml"))

    fake_fn = types.SimpleNamespace(hydrate=lambda: None, last_lookup=None)
    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module(fake_fn, version="0.73.5"))

    # Case 1: Missing auth
    st_none = check_modal_status()
    assert isinstance(st_none, ModalAuthStatus)
    assert st_none.sdk_installed is True
    assert st_none.sdk_version == "0.73.5"
    assert st_none.auth_source == "none"
    assert st_none.has_token_id is False
    assert st_none.has_token_secret is False
    assert st_none.authenticated is False

    # Case 2: Environment variables (verify ZERO secret leakage)
    secret_id = "ak-test-super-secret-id-99999"
    secret_val = "as-test-super-secret-val-88888"
    monkeypatch.setenv("MODAL_TOKEN_ID", secret_id)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", secret_val)

    st_env = check_modal_status(check_deployed=True)
    assert st_env.auth_source == "env"
    assert st_env.has_token_id is True
    assert st_env.has_token_secret is True
    assert st_env.authenticated is True
    assert st_env.deployed is True
    assert fake_fn.last_lookup == (DEFAULT_MODAL_APP_NAME, DEFAULT_MODAL_FUNCTION_NAME)

    serialized = json.dumps(st_env.to_dict()) + "\n" + str(st_env) + "\n" + repr(st_env)
    assert secret_id not in serialized
    assert secret_val not in serialized

    # Verify failed deployment check scrubs token strings if leaked in exception message
    def _boom_hydrate() -> None:
        raise RuntimeError(f"auth error with {secret_id} / {secret_val}")

    fake_fn_err = types.SimpleNamespace(hydrate=_boom_hydrate, last_lookup=None)
    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module(fake_fn_err))
    st_err = check_modal_status(check_deployed=True)
    assert st_err.deployed is False
    assert secret_id not in st_err.detail
    assert secret_val not in st_err.detail

    # Case 3: ~/.modal.toml fallback
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    modal_toml = tmp_path / ".modal.toml"
    toml_id = "ak-toml-only-id-77777"
    toml_secret = "as-toml-only-secret-66666"
    modal_toml.write_text(
        f'[default]\ntoken_id = "{toml_id}"\ntoken_secret = "{toml_secret}"\nactive = true\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(modal_toml))

    st_toml = check_modal_status()
    assert st_toml.auth_source == "modal.toml"
    assert st_toml.has_token_id is True
    assert st_toml.has_token_secret is True
    assert st_toml.authenticated is True
    toml_serialized = json.dumps(st_toml.to_dict()) + "\n" + str(st_toml)
    assert toml_id not in toml_serialized
    assert toml_secret not in toml_serialized

    # Case 4: .env file via _prepare_modal_env
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "MODAL_TOKEN_ID=ak-dotenv-id-123\nMODAL_TOKEN_SECRET=as-dotenv-secret-456\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [dotenv_file])
    env_map = mb._prepare_modal_env()
    assert env_map["MODAL_TOKEN_ID"] == "ak-dotenv-id-123"
    assert env_map["MODAL_TOKEN_SECRET"] == "as-dotenv-secret-456"

    # ModalRunOptions repr must not expose tokens
    ropts = ModalRunOptions(token_id="ak-repr-hide", token_secret="as-repr-hide")
    assert "ak-repr-hide" not in repr(ropts)
    assert "as-repr-hide" not in repr(ropts)


def test_deploy_modal_worker_invokes_cli_and_scrubs_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])
    recorded: Dict[str, Any] = {}

    def _fake_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded["cmd"] = cmd
        recorded["kwargs"] = kwargs
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="Deployed mineru-pdf-markdown (token=as-deploy-secret-999)",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    ok, msg = deploy_modal_worker(
        token_id="ak-deploy-id-111",
        token_secret="as-deploy-secret-999",
        timeout=120,
    )
    assert ok is True
    assert recorded["cmd"] == [
        sys.executable,
        "-m",
        "modal",
        "deploy",
        str(DEFAULT_MODAL_WORKER_PATH.resolve()),
    ]
    assert recorded["kwargs"]["stdin"] == subprocess.DEVNULL
    assert recorded["kwargs"]["env"]["MODAL_TOKEN_ID"] == "ak-deploy-id-111"
    assert recorded["kwargs"]["env"]["MODAL_TOKEN_SECRET"] == "as-deploy-secret-999"
    assert "as-deploy-secret-999" not in msg

    ok_missing, msg_missing = deploy_modal_worker(worker_path=tmp_path / "missing_worker.py")
    assert ok_missing is False
    assert "not found" in msg_missing.lower()


# --------------------------------------------------------------------------- #
# 3. Resume Skip (Zero Modal SDK Calls)
# --------------------------------------------------------------------------- #
def test_run_mineru_on_modal_resume_skips_without_modal_sdk(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf1 = make_pdf("ch01.pdf", num_pages=2)
    pdf2 = make_pdf("ch02.pdf", num_pages=2)
    out_dir = tmp_path / "chapters"

    for stem in ("ch01", "ch02"):
        ch_dir = out_dir / stem
        ch_dir.mkdir(parents=True)
        md_file = ch_dir / f"{stem}.md"
        md_file.write_text(f"# {stem}\n", encoding="utf-8")
        (ch_dir / ".done").write_text(
            json.dumps(
                {
                    "output_dir": str(ch_dir),
                    "markdown_files": [str(md_file)],
                    "merged_markdown": str(md_file),
                    "images_dir": str(ch_dir / "images"),
                    "parts_count": 1,
                    "images_total": 0,
                    "images_unique": 0,
                    "images_deduplicated": 0,
                    "missing_images": [],
                }
            ),
            encoding="utf-8",
        )

    # Even with modal completely absent and no credentials, resume skips cleanly!
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "missing.toml"))
    monkeypatch.setitem(sys.modules, "modal", None)  # type: ignore[arg-type]

    progress_events: List[Tuple[int, int, str]] = []
    res = run_mineru_on_modal(
        [pdf1, pdf2],
        out_dir,
        opts=ModalRunOptions(resume=True),
        progress_cb=lambda cur, tot, msg: progress_events.append((cur, tot, msg)),
    )
    assert isinstance(res, ModalRemoteResult)
    assert len(res.items) == 2
    assert res.failed_items == []
    assert [p.name for p, _ in res.items] == ["ch01.pdf", "ch02.pdf"]
    assert all("skipped (resume)" in ev[2] for ev in progress_events)


# --------------------------------------------------------------------------- #
# 4. Parallel .map() Batching + Partial Failure Salvage
# --------------------------------------------------------------------------- #
def test_run_mineru_on_modal_parallel_map_batching_and_partial_failure_salvage(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdfs = [make_pdf(f"ch{i:02d}.pdf", num_pages=2) for i in range(1, 6)]
    out_dir = tmp_path / "chapters"

    map_calls: List[List[str]] = []
    remote_calls: List[str] = []
    fail_targets = {"ch03.pdf"}

    class _FakeModalFn:
        last_lookup: Optional[Tuple[str, str]] = None

        def remote(
            self,
            pdf_bytes: bytes,
            filename: str,
            tier: str,
            language: str,
            pages_per_split: int,
        ) -> Dict[str, Any]:
            remote_calls.append(filename)
            assert len(pdf_bytes) > 0
            if filename in fail_targets:
                raise RuntimeError(f"simulated GPU OOM on {filename}")
            zbytes = make_mineru_zip(f"# {filename}\n\nParsed via remote.\n")
            return {
                "filename": filename,
                "zip_bytes": zbytes,
                "pages": 2,
                "elapsed_seconds": 1.2,
                "tier_used": tier,
                "warnings": [],
                "file_count": 1,
                "md_count": 1,
            }

        def map(
            self,
            pdf_bytes_list: List[bytes],
            filenames: List[str],
            tiers: List[str],
            languages: List[str],
            splits: List[int],
            return_exceptions: bool = False,
        ) -> List[Any]:
            assert return_exceptions is True
            assert len(filenames) <= 2, "Batch size must respect max_parallel=2"
            map_calls.append(list(filenames))
            results: List[Any] = []
            for raw, fname, tier in zip(pdf_bytes_list, filenames, tiers):
                assert len(raw) > 0
                if fname in fail_targets:
                    results.append(RuntimeError(f"simulated error on {fname}"))
                else:
                    results.append(
                        {
                            "filename": fname,
                            "zip_bytes": make_mineru_zip(f"# {fname}\n\nParsed via map.\n"),
                            "pages": 2,
                            "elapsed_seconds": 1.0,
                            "tier_used": tier,
                            "warnings": [f"note-{fname}"],
                            "file_count": 1,
                            "md_count": 1,
                        }
                    )
            return results

    fake_fn = _FakeModalFn()
    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module(fake_fn))
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])

    opts = ModalRunOptions(
        max_parallel=2,
        pages_per_split=25,
        tier="standard",
        token_id="ak-unit-test",
        token_secret="as-unit-test",
    )

    with pytest.raises(ModalRunnerError) as exc_info:
        run_mineru_on_modal(pdfs, out_dir, opts=opts)

    # Batching: [ch01, ch02] via map, [ch03, ch04] via map, [ch05] via remote
    assert map_calls == [["ch01.pdf", "ch02.pdf"], ["ch03.pdf", "ch04.pdf"]]
    assert remote_calls == ["ch05.pdf"]

    # Partial failure salvage: all 4 healthy chapters MUST have .done & .md on disk!
    partial = exc_info.value.partial_result
    assert partial is not None
    assert [p.name for p, _ in partial.items] == [
        "ch01.pdf",
        "ch02.pdf",
        "ch04.pdf",
        "ch05.pdf",
    ]
    assert [p.name for p, _ in partial.failed_items] == ["ch03.pdf"]

    for ok_stem in ("ch01", "ch02", "ch04", "ch05"):
        assert (out_dir / ok_stem / ".done").is_file()
        assert (out_dir / ok_stem / f"{ok_stem}.md").is_file()
    assert not (out_dir / "ch03" / ".done").exists()

    # Resume re-run: only ch03.pdf should be dispatched now!
    fail_targets.clear()
    map_calls.clear()
    remote_calls.clear()

    resumed = run_mineru_on_modal(pdfs, out_dir, opts=opts)
    assert map_calls == []
    assert remote_calls == ["ch03.pdf"]
    assert len(resumed.items) == 5
    assert resumed.failed_items == []
    assert (out_dir / "ch03" / ".done").is_file()


# --------------------------------------------------------------------------- #
# 5. ModalExtractionBackend + get_backend("modal") + SHA-256 Consolidator
# --------------------------------------------------------------------------- #
def test_get_backend_modal_and_flat_output_sha256_consolidator(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig.load(env={}, load_dotenv_files=False)
    backend = get_backend("modal", config=cfg)
    assert isinstance(backend, ModalExtractionBackend)
    assert backend.name == "modal"

    # Encrypted 5-page PDF sliced to pages 2-4 (3 pages)
    pdf = make_pdf("textbook_ch1.pdf", num_pages=5, password="secret")
    out_dir = tmp_path / "flat_out"

    dup_png = b"\x89PNG\r\n\x1a\nSHARED_LOGO_BYTES"
    uniq_png = b"\x89PNG\r\n\x1a\nUNIQUE_FIG_BYTES"
    received_info: Dict[str, Any] = {}

    class _FakeSingleFn:
        last_lookup: Optional[Tuple[str, str]] = None

        def remote(
            self,
            pdf_bytes: bytes,
            filename: str,
            tier: str,
            language: str,
            pages_per_split: int,
        ) -> Dict[str, Any]:
            reader = PdfReader(io.BytesIO(pdf_bytes))
            assert not reader.is_encrypted, "Backend must decrypt PDF locally before upload"
            received_info["pages"] = len(reader.pages)
            received_info["filename"] = filename
            received_info["tier"] = tier
            received_info["pages_per_split"] = pages_per_split

            zbytes = _make_multiparts_zip(
                {
                    "p0001_0002": (
                        "# Section 1\n\n![Logo](images/logo.png)\n",
                        {"images/logo.png": dup_png},
                    ),
                    "p0003_0003": (
                        "# Section 2\n\n![Logo Again](images/logo2.png)\n\n![Diag](images/diag.png)\n",
                        {"images/logo2.png": dup_png, "images/diag.png": uniq_png},
                    ),
                }
            )
            return {
                "filename": filename,
                "zip_bytes": zbytes,
                "pages": len(reader.pages),
                "elapsed_seconds": 2.5,
                "tier_used": tier,
                "warnings": [],
                "file_count": 5,
                "md_count": 2,
            }

    fake_fn = _FakeSingleFn()
    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module(fake_fn))
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])

    res = backend.extract(
        pdf,
        out_dir,
        opts=ExtractOptions(
            pages="2-4",
            password="secret",
            pages_per_split=2,
            local_mode="standard",
            language="en",
            extra={
                "token_id": "ak-backend-test",
                "token_secret": "as-backend-test",
                "modal_app": "custom-modal-app",
            },
        ),
    )

    assert fake_fn.last_lookup == ("custom-modal-app", DEFAULT_MODAL_FUNCTION_NAME)
    assert received_info == {
        "pages": 3,
        "filename": "textbook_ch1.pdf",
        "tier": "standard",
        "pages_per_split": 2,
    }
    assert res.backend == "modal"
    assert res.total_pages == 3
    assert res.output_dir == out_dir.resolve()
    assert res.merged_markdown == out_dir.resolve() / "textbook_ch1.md"
    assert res.merged_markdown.is_file()
    assert (out_dir / ".done").is_file()

    # SHA-256 deduplication across p0001_0002 and p0003_0003
    assert res.images_total == 3
    assert res.images_deduplicated == 1
    img_files = list(res.images_dir.iterdir())
    assert len(img_files) == 2

    merged_md = res.merged_markdown.read_text(encoding="utf-8")
    assert "<!-- ===== Phần 001 ===== -->" in merged_md
    assert "<!-- ===== Phần 002 ===== -->" in merged_md
    assert "images/p001_" in merged_md
    assert "images/p002_" in merged_md


def test_modal_worker_bisect_demotion_fallback_and_volume_commit(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise modal_app/mineru_worker.py end-to-end offline with mocked modal & subprocess."""
    import importlib.util

    commit_calls: List[int] = []

    class _FakeImage:
        def apt_install(self, *_args: Any) -> "_FakeImage":
            return self

        def pip_install(self, *_args: Any) -> "_FakeImage":
            return self

        def uv_pip_install(self, *_args: Any) -> "_FakeImage":
            return self

        def env(self, *_args: Any) -> "_FakeImage":
            return self

        @staticmethod
        def debian_slim(**_kwargs: Any) -> "_FakeImage":
            return _FakeImage()

    class _FakeVolume:
        def commit(self) -> None:
            commit_calls.append(1)

        @staticmethod
        def from_name(_name: str, create_if_missing: bool = True) -> "_FakeVolume":
            return _FakeVolume()

    class _FakeApp:
        def __init__(self, _name: str) -> None:
            pass

        def function(self, **_kwargs: Any) -> Any:
            def _decorator(fn: Any) -> Any:
                return fn

            return _decorator

    fake_modal = types.ModuleType("modal")
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.Image = _FakeImage  # type: ignore[attr-defined]
    fake_modal.Volume = _FakeVolume  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    spec = importlib.util.spec_from_file_location("test_mineru_worker_mod", DEFAULT_MODAL_WORKER_PATH)
    assert spec is not None and spec.loader is not None
    worker_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_mod)

    cache_dir = tmp_path / "cache_mineru"
    cache_dir.mkdir()
    monkeypatch.setattr(worker_mod, "CACHE_MOUNT_PATH", str(cache_dir))
    monkeypatch.setattr(worker_mod, "_ensure_model_cache_links", lambda: None)
    monkeypatch.setattr(worker_mod, "_find_mineru_cli", lambda: ("mineru-kit", "/usr/bin/mineru-kit"))

    calls: List[Tuple[str, str, float]] = []

    def _fake_bounded(cmd: List[str], *, timeout: float) -> subprocess.CompletedProcess[bytes]:
        # cmd: [cli_bin, "parse", part_pdf, "-o", part_zip, "--format", "zip", "--tier", tier]
        part_zip = Path(cmd[4])
        tier_arg = cmd[8]
        part_name = part_zip.stem  # e.g. p0001_0002, p0001_0001, ...
        calls.append((part_name, tier_arg, timeout))

        # Simulate caching a new model file during first call
        (cache_dir / "model.safetensors").write_bytes(b"weights")

        # 2-page chunks p0001_0002, p0003_0004, p0005_0006 time out on standard -> bisect into single pages
        if part_name in ("p0001_0002", "p0003_0004", "p0005_0006") and tier_arg == "standard":
            raise subprocess.TimeoutExpired(cmd, timeout)
        # Boundary cover page 1 (start == 0) times out on all tiers -> pypdf fallback, MUST NOT increment vlm_hang_count!
        if part_name == "p0001_0001":
            raise subprocess.TimeoutExpired(cmd, timeout)
        # 4 interior pages (2, 3, 4, 5) fail on standard -> hits _VLM_HANG_THRESHOLD=4, recovers on basic!
        if part_name in ("p0002_0002", "p0003_0003", "p0004_0004", "p0005_0005") and tier_arg == "standard":
            raise subprocess.TimeoutExpired(cmd, timeout)

        # All remaining ranges succeed
        with zipfile.ZipFile(part_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("full.md", f"# Parsed {part_name} ({tier_arg})\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(worker_mod, "_run_subprocess_bounded", _fake_bounded)

    pdf = make_pdf("tricky.pdf", num_pages=8)
    res = worker_mod.parse_pdf_part(
        pdf.read_bytes(),
        "tricky.pdf",
        tier="standard",
        language="en",
        pages_per_split=2,
    )

    assert res["filename"] == "tricky.pdf"
    assert res["pages"] == 8
    assert res["tier_used"] == "basic"  # Demoted only after 4 interior VLM hangs!
    assert res["md_count"] == 7  # p1(pypdf), p2..p6(single pages), p7-8(basic)
    assert res["file_count"] == 7
    assert len(commit_calls) == 1  # Volume committed because cache changed!
    # First mineru-kit call received cold vLLM init allowance (+180s), subsequent calls did not!
    assert calls[0] == ("p0001_0002", "standard", 256.0)
    assert ("p0003_0004", "standard", 76.0) in calls
    # Page 6 ran right after 4th interior hang (page 5) so page 6 and p0007_0008 used demoted basic tier!
    assert ("p0006_0006", "basic", 51.0) in calls
    assert ("p0007_0008", "basic", 57.0) in calls

    with zipfile.ZipFile(io.BytesIO(res["zip_bytes"]), "r") as zf:
        names = sorted(zf.namelist())
        assert "p0001_0001/page_0001.md" in names
        assert "p0002_0002/full.md" in names
        assert "p0007_0008/full.md" in names
        fb_text = zf.read("p0001_0001/page_0001.md").decode("utf-8")
        assert "MINERU_FALLBACK_PAGE 1" in fb_text


def test_modal_worker_cold_init_timeout_and_boundary_pages_do_not_demote(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cold-init timeout math and that boundary cover/end pages never trigger tier demotion."""
    import importlib.util

    class _FakeImage:
        def apt_install(self, *_args: Any) -> "_FakeImage":
            return self

        def uv_pip_install(self, *_args: Any) -> "_FakeImage":
            return self

        def env(self, *_args: Any) -> "_FakeImage":
            return self

        @staticmethod
        def debian_slim(**_kwargs: Any) -> "_FakeImage":
            return _FakeImage()

    class _FakeVolume:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

        @staticmethod
        def from_name(_name: str, create_if_missing: bool = True) -> "_FakeVolume":
            return _FakeVolume()

    class _FakeApp:
        def __init__(self, _name: str) -> None:
            pass

        def function(self, **_kwargs: Any) -> Any:
            return lambda fn: fn

    fake_modal = types.ModuleType("modal")
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.Image = _FakeImage  # type: ignore[attr-defined]
    fake_modal.Volume = _FakeVolume  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    spec = importlib.util.spec_from_file_location("test_worker_cold_mod", DEFAULT_MODAL_WORKER_PATH)
    assert spec is not None and spec.loader is not None
    worker_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_mod)

    # 1) Timeout formula with and without cold vLLM init allowance
    assert worker_mod._calc_part_timeout(64, "mineru-kit", "standard", first_chunk=False) == 572.0
    assert worker_mod._calc_part_timeout(64, "mineru-kit", "standard", first_chunk=True) == 752.0
    assert worker_mod._calc_part_timeout(100, "mineru-kit", "standard", first_chunk=False) == 600.0
    assert worker_mod._calc_part_timeout(100, "mineru-kit", "standard", first_chunk=True) == 780.0
    assert worker_mod._calc_part_timeout(64, "mineru-kit", "basic", first_chunk=False) == 420.0
    assert worker_mod._calc_part_timeout(64, "mineru-kit", "basic", first_chunk=True) == 600.0
    # Legacy mineru CLI does not get vLLM cold init allowance
    assert worker_mod._calc_part_timeout(10, "mineru", "standard", first_chunk=True) == 140.0

    # 2) Isolated cover (page 1) and end (last page) failures recover via --tier basic without demoting chapter
    cache_dir = tmp_path / "cache_boundary"
    cache_dir.mkdir()
    monkeypatch.setattr(worker_mod, "CACHE_MOUNT_PATH", str(cache_dir))
    monkeypatch.setattr(worker_mod, "_ensure_model_cache_links", lambda: None)
    monkeypatch.setattr(worker_mod, "_find_mineru_cli", lambda: ("mineru-kit", "/usr/bin/mineru-kit"))
    monkeypatch.setattr(worker_mod, "_VLM_HANG_THRESHOLD", 1)  # Even threshold=1 must NOT trigger on boundary pages!

    seen: List[Tuple[str, str]] = []

    def _fake_boundary(cmd: List[str], *, timeout: float) -> subprocess.CompletedProcess[bytes]:
        part_zip = Path(cmd[4])
        tier_arg = cmd[8]
        part_name = part_zip.stem
        seen.append((part_name, tier_arg))
        if part_name in ("p0001_0001", "p0004_0004") and tier_arg == "standard":
            raise subprocess.TimeoutExpired(cmd, timeout)
        with zipfile.ZipFile(part_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("full.md", f"# {part_name} ({tier_arg})\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(worker_mod, "_run_subprocess_bounded", _fake_boundary)
    pdf = make_pdf("boundary.pdf", num_pages=4)
    res = worker_mod.parse_pdf_part(
        pdf.read_bytes(),
        "boundary.pdf",
        tier="standard",
        pages_per_split=1,
    )
    assert res["tier_used"] == "standard"
    assert ("p0001_0001", "basic") in seen
    assert ("p0002_0002", "standard") in seen
    assert ("p0003_0003", "standard") in seen
    assert ("p0004_0004", "basic") in seen


# --------------------------------------------------------------------------- #
# 6. Wave 1 Stage 1 Regression Tests (Modal, Resume, Registry, Consolidator, Cloud, Local)
# --------------------------------------------------------------------------- #
def test_modal_worker_circuit_breaker_oom_demotion_and_finally_commit(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Total MinerU exit-1 crash demotes tier, trips pypdf circuit breaker, and STILL commits Volume."""
    import importlib.util

    commit_calls: List[int] = []
    reload_calls: List[int] = []

    class _FakeImage:
        def apt_install(self, *_args: Any) -> "_FakeImage":
            return self

        def uv_pip_install(self, *_args: Any) -> "_FakeImage":
            return self

        def env(self, *_args: Any) -> "_FakeImage":
            return self

        @staticmethod
        def debian_slim(**_kwargs: Any) -> "_FakeImage":
            return _FakeImage()

    class _FakeVolume:
        def reload(self) -> None:
            reload_calls.append(1)

        def commit(self) -> None:
            commit_calls.append(1)

        @staticmethod
        def from_name(_name: str, create_if_missing: bool = True) -> "_FakeVolume":
            return _FakeVolume()

    class _FakeApp:
        def __init__(self, _name: str) -> None:
            pass

        def function(self, **_kwargs: Any) -> Any:
            return lambda fn: fn

    fake_modal = types.ModuleType("modal")
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.Image = _FakeImage  # type: ignore[attr-defined]
    fake_modal.Volume = _FakeVolume  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    spec = importlib.util.spec_from_file_location("test_worker_cb_mod", DEFAULT_MODAL_WORKER_PATH)
    assert spec is not None and spec.loader is not None
    worker_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_mod)

    cache_dir = tmp_path / "cache_cb"
    cache_dir.mkdir()
    monkeypatch.setattr(worker_mod, "CACHE_MOUNT_PATH", str(cache_dir))
    monkeypatch.setattr(worker_mod, "_ensure_model_cache_links", lambda: None)
    monkeypatch.setattr(worker_mod, "_find_mineru_cli", lambda: ("mineru-kit", "/usr/bin/mineru-kit"))

    seen_tiers: List[str] = []

    def _always_oom(cmd: List[str], *, timeout: float) -> subprocess.CompletedProcess[bytes]:
        # Simulate downloading weights before crashing with exit code 1 (CUDA OOM)
        (cache_dir / "weights.safetensors").write_bytes(b"downloaded-weights")
        seen_tiers.append(cmd[8])
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(worker_mod, "_run_subprocess_bounded", _always_oom)
    pdf = make_pdf("oom_fail.pdf", num_pages=4)

    with pytest.raises(RuntimeError, match="pypdf fallback circuit breaker tripped"):
        worker_mod.parse_pdf_part(pdf.read_bytes(), "oom_fail.pdf", tier="standard", pages_per_split=2)

    assert len(reload_calls) >= 1
    assert len(commit_calls) == 1, "MODEL_VOLUME.commit() must run in finally even when parsing fails!"
    assert "basic" in seen_tiers, "Non-timeout exit-1 crashes must also demote/fallback to basic"


def test_modal_auth_strict_profile_and_no_cross_source_mixing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Partial os.environ token MUST NOT mix with .env secret
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "MODAL_TOKEN_ID=ak-dotenv\nMODAL_TOKEN_SECRET=as-dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [dotenv_file])
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-env-only")
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "missing.toml"))

    eff_id, eff_sec, src, has_id, has_sec = mb._resolve_modal_auth()
    assert eff_id == "ak-env-only"
    assert eff_sec is None
    assert src == "env"
    assert has_id is True and has_sec is False

    # 2) Explicit MODAL_PROFILE missing from .modal.toml MUST NOT fall back to active profile
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])
    modal_toml = tmp_path / ".modal.toml"
    modal_toml.write_text(
        '[default]\ntoken_id = "ak-def"\ntoken_secret = "as-def"\nactive = true\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(modal_toml))
    monkeypatch.setenv("MODAL_PROFILE", "nonexistent-profile")
    assert mb._read_modal_toml_auth() == (False, False)

    monkeypatch.setenv("MODAL_PROFILE", "default")
    assert mb._read_modal_toml_auth() == (True, True)


def test_modal_run_unordered_map_salvages_fast_chapters_and_predecrypts(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf1 = make_pdf("ch01.pdf", num_pages=2, password="pw")
    pdf2 = make_pdf("ch02.pdf", num_pages=2, password="pw")
    pdf3 = make_pdf("ch03.pdf", num_pages=2, password="pw")
    out_dir = tmp_path / "chapters"

    observed_order_outputs: List[bool] = []
    encrypted_flags: List[bool] = []

    class _FakeStreamingFn:
        last_lookup: Optional[Tuple[str, str]] = None

        def map(
            self,
            pdf_bytes_list: List[bytes],
            filenames: List[str],
            tiers: List[str],
            languages: List[str],
            splits: List[int],
            *,
            return_exceptions: bool = False,
            order_outputs: bool = True,
        ) -> List[Any]:
            assert return_exceptions is True
            observed_order_outputs.append(order_outputs)
            for raw in pdf_bytes_list:
                encrypted_flags.append(PdfReader(io.BytesIO(raw)).is_encrypted)
            # Yield out of order: ch02 finishes first, ch01 second, ch03 raises exception
            return [
                {
                    "filename": "ch02.pdf",
                    "zip_bytes": make_mineru_zip("# Chapter 2 Fast\n"),
                    "warnings": [],
                },
                {
                    "filename": "ch01.pdf",
                    "zip_bytes": make_mineru_zip("# Chapter 1 Slower\n"),
                    "warnings": [],
                },
                RuntimeError("ch03 failed"),
            ]

    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module(_FakeStreamingFn()))
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])

    with pytest.raises(ModalRunnerError) as exc_info:
        run_mineru_on_modal(
            [pdf1, pdf2, pdf3],
            out_dir,
            opts=ModalRunOptions(
                max_parallel=4,
                password="pw",
                token_id="ak-t",
                token_secret="as-t",
            ),
        )

    assert observed_order_outputs == [False]
    assert encrypted_flags == [False, False, False]
    partial = exc_info.value.partial_result
    assert partial is not None
    assert [p.name for p, _ in partial.items] == ["ch01.pdf", "ch02.pdf"]
    assert [p.name for p, _ in partial.failed_items] == ["ch03.pdf"]
    assert "Chapter 1 Slower" in (out_dir / "ch01" / "ch01.md").read_text(encoding="utf-8")
    assert "Chapter 2 Fast" in (out_dir / "ch02" / "ch02.md").read_text(encoding="utf-8")


def test_modal_backend_tier_precedence_and_multi_chapter_extract_result(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) cfg.modal.tier & base_opts.tier are reachable when ExtractOptions uses default local_mode
    cfg = AppConfig.load(env={"MODAL_TIER": "advanced"}, load_dotenv_files=False)
    pdf = make_pdf(
        "book.pdf",
        num_pages=6,
        outlines=[("Chapter 1: Intro", 0), ("Chapter 2: Logic", 3)],
    )
    seen_tiers: List[str] = []

    class _FakeFn:
        last_lookup: Optional[Tuple[str, str]] = None

        def remote(self, pdf_bytes, filename, tier, language, pages_per_split):
            seen_tiers.append(tier)
            return {"filename": filename, "zip_bytes": make_mineru_zip(f"# {filename}\n")}

        def map(self, pdf_bytes_list, filenames, tiers, languages, splits, return_exceptions=False, order_outputs=True):
            seen_tiers.extend(tiers)
            return [
                {"filename": fn, "zip_bytes": make_mineru_zip(f"# {fn}\n")}
                for fn in filenames
            ]

    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module(_FakeFn()))
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])

    backend_cfg = ModalExtractionBackend(config=cfg)
    res_single = backend_cfg.extract(
        pdf,
        tmp_path / "single_out",
        opts=ExtractOptions(extra={"token_id": "ak", "token_secret": "as"}),
    )
    assert seen_tiers == ["advanced"]
    assert res_single.merged_markdown is not None and res_single.merged_markdown.is_file()

    # 2) base_opts.tier overrides cfg.modal.tier; by_chapters=True returns truthful multi-chapter ExtractResult
    seen_tiers.clear()
    backend_opts = ModalExtractionBackend(
        config=cfg,
        modal_opts=ModalRunOptions(tier="basic", token_id="ak", token_secret="as"),
    )
    out_multi = tmp_path / "multi_out"
    res_multi = backend_opts.extract(pdf, out_multi, opts=ExtractOptions(by_chapters=True))
    assert seen_tiers == ["basic", "basic"]
    assert res_multi.merged_markdown is None
    assert res_multi.images_dir == out_multi.resolve()
    assert len(res_multi.markdown_files) == 2
    assert len(res_multi.metadata["chapter_outputs"]) == 2


def test_resume_marker_signature_validation_and_invalidation(
    tmp_path: Path, make_pdf
) -> None:
    from mineru_md.extract.consolidator import ConsolidateResult
    from mineru_md.extract.resume import (
        compute_resume_signature,
        load_resume_result,
        write_resume_marker,
    )

    pdf = make_pdf("chapter.pdf", num_pages=2)
    out_dir = tmp_path / "chapter_out"
    out_dir.mkdir()
    md_path = out_dir / "chapter.md"
    md_path.write_text("# Chapter 1\n\nContent.\n", encoding="utf-8")

    con_res = ConsolidateResult(
        output_dir=out_dir,
        markdown_files=[md_path],
        merged_markdown=md_path,
        images_dir=out_dir / "images",
        parts_count=1,
        images_total=0,
        images_unique=0,
        images_deduplicated=0,
    )
    sig_flash = compute_resume_signature(pdf, tier="flash", pages_per_split=25)
    marker = write_resume_marker(out_dir, con_res, signature=sig_flash)
    assert marker.is_file()
    assert not list(out_dir.glob(".done.*.tmp"))

    # Matching signature succeeds
    assert load_resume_result(out_dir, "chapter", expected_signature=sig_flash) is not None

    # Tier change invalidates cache (--tier advanced never reuses --tier flash!)
    sig_adv = compute_resume_signature(pdf, tier="advanced", pages_per_split=25)
    assert load_resume_result(out_dir, "chapter", expected_signature=sig_adv) is None

    # Split size change invalidates cache
    sig_split = compute_resume_signature(pdf, tier="flash", pages_per_split=10)
    assert load_resume_result(out_dir, "chapter", expected_signature=sig_split) is None

    # Empty or deleted .md invalidates cache
    md_path.write_text("   \n", encoding="utf-8")
    assert load_resume_result(out_dir, "chapter", expected_signature=sig_flash) is None
    md_path.unlink()
    assert load_resume_result(out_dir, "chapter", expected_signature=sig_flash) is None


def test_extract_backend_registry_capabilities_and_factory() -> None:
    from mineru_md.extract import (
        BACKEND_REGISTRY,
        ExtractBackendSpec,
        create_backend,
        get_backend_names,
        list_backends,
        resolve_backend_spec,
    )

    assert get_backend_names() == ("cloud", "local", "colab", "modal")
    assert len(list_backends()) == 4
    assert all(isinstance(spec, ExtractBackendSpec) for spec in BACKEND_REGISTRY.values())
    assert BACKEND_REGISTRY["modal"].supports_batch is True
    assert BACKEND_REGISTRY["modal"].supports_gpu is True
    assert BACKEND_REGISTRY["modal"].requires_api_key is False
    assert BACKEND_REGISTRY["cloud"].requires_api_key is True
    assert BACKEND_REGISTRY["cloud"].supports_batch is False
    assert resolve_backend_spec("serverless").name == "modal"
    assert resolve_backend_spec("302ai").name == "cloud"
    cfg = AppConfig.load(env={}, load_dotenv_files=False)
    assert create_backend("modal-l4", config=cfg).name == "modal"


def test_consolidator_unwraps_single_wrapper_skips_code_nfc_and_case_insensitive(
    tmp_path: Path,
) -> None:
    import unicodedata
    from mineru_md.extract.consolidator import (
        ConsolidateOptions,
        consolidate_directory,
        consolidate_parts,
    )

    # 1) Single top-level wrapper folder MUST unwrap and consolidate ALL 3 parts (not drop 2..3!)
    wrapped = tmp_path / "wrapped_src"
    for i in (1, 2, 3):
        pdir = wrapped / "mineru_out" / f"part_{i:03d}"
        pdir.mkdir(parents=True)
        (pdir / "full.md").write_text(f"# Part {i}\n\nBody {i}.\n", encoding="utf-8")

    res_wrap = consolidate_directory(wrapped, tmp_path / "wrapped_out")
    assert res_wrap.parts_count == 3
    merged_wrap = res_wrap.merged_markdown.read_text(encoding="utf-8")
    assert "# Part 1" in merged_wrap and "# Part 2" in merged_wrap and "# Part 3" in merged_wrap

    # 2) Code fences & inline code skipped, NFC/NFD + %20 resolved, case-insensitive legacy collision avoided
    p1 = tmp_path / "code_and_nfc"
    (p1 / "images").mkdir(parents=True)
    viet_nfd = unicodedata.normalize("NFD", "hình ảnh 1.png")
    (p1 / "images" / viet_nfd).write_bytes(b"VIET_IMG")
    (p1 / "images" / "Fig1.png").write_bytes(b"UPPER_FIG")
    (p1 / "images" / "fig1_alt.png").write_bytes(b"LOWER_FIG")
    sub_b = p1 / "sub"
    sub_b.mkdir()
    (sub_b / "fig1.png").write_bytes(b"LOWER_COLLISION_FIG")

    viet_nfc = unicodedata.normalize("NFC", "hình ảnh 1.png")
    encoded_viet = "images/h%C3%ACnh%20%E1%BA%A3nh%201.png"
    nfd_body = unicodedata.normalize("NFD", "Tiếng Việt")
    (p1 / "full.md").write_text(
        f"# {nfd_body}\n\n"
        f"![Viet]({encoded_viet})\n\n"
        "![Upper](images/Fig1.png)\n\n"
        "![Lower](sub/fig1.png)\n\n"
        "Inline code `![fake](images/not_real.png)` and `<img src=\"nope.png\">`.\n\n"
        "```html\n"
        '<img src="logo.png">\n'
        "![fake_in_fence](images/missing_in_code.png)\n"
        "```\n",
        encoding="utf-8",
    )

    res_nfc = consolidate_parts(
        [(1, p1)],
        tmp_path / "nfc_out",
        opts=ConsolidateOptions(output_stem="doc", legacy_img_names=True),
    )
    assert res_nfc.missing_images == []
    assert res_nfc.images_unique == 3
    out_md = res_nfc.merged_markdown.read_text(encoding="utf-8")
    assert unicodedata.normalize("NFC", "Tiếng Việt") in out_md
    assert '<img src="logo.png">' in out_md
    assert "![fake_in_fence](images/missing_in_code.png)" in out_md
    assert "`![fake](images/not_real.png)`" in out_md
    # Both Fig1.png and sub/fig1.png preserved with distinct case-insensitive names!
    out_imgs = sorted(p.name.lower() for p in res_nfc.images_dir.iterdir())
    assert len(out_imgs) == 3
    assert len(set(out_imgs)) == 3
    assert unicodedata.is_normalized("NFC", viet_nfc)


def test_cloud_and_local_fixes_decrypt_batch_resume_401_and_local_checkpoint(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from mineru_md.extract.cloud import (
        CloudExtractionBackend,
        MinerUApiError,
        MinerUCloudClient,
        STATE_FILENAME,
    )
    from mineru_md.extract.local import LocalExtractionBackend, LocalMinerUError

    # 1) Cloud: poll_batch fails fast on 401/403 (only 1 poll, zero retries!)
    poll_count = {"n": 0}

    def auth_err_handler(req: httpx.Request) -> httpx.Response:
        poll_count["n"] += 1
        return httpx.Response(401, text="Unauthorized")

    with MinerUCloudClient(
        api_key="bad-key",
        transport=httpx.MockTransport(auth_err_handler),
        sleep_fn=lambda _: None,
    ) as bad_client:
        with pytest.raises(MinerUApiError, match="HTTP 401"):
            bad_client.poll_batch("b_unauth", expected=1, timeout=30, interval=1)
    assert poll_count["n"] == 1

    # 2) Cloud: decrypt when not need_split + reuse saved batch_id on resume without re-uploading!
    enc_pdf = make_pdf("enc_single.pdf", num_pages=1, password="pw")
    uploaded_encrypted: List[bool] = []
    request_batch_calls = {"n": 0}
    poll_ids: List[str] = []

    def cloud_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if req.method == "POST" and url.endswith("/file-urls/batch"):
            request_batch_calls["n"] += 1
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "batch_id": "batch_saved_42",
                        "file_urls": ["https://oss.test/up/part_001"],
                    },
                },
            )
        if req.method == "PUT":
            uploaded_encrypted.append(PdfReader(io.BytesIO(req.content)).is_encrypted)
            return httpx.Response(200)
        if req.method == "GET" and "/extract-results/batch/" in url:
            bid = url.rsplit("/", 1)[-1]
            poll_ids.append(bid)
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "extract_result": [
                            {
                                "data_id": "part_001",
                                "state": "done",
                                "full_zip_url": "https://cdn.test/part_001.zip",
                            }
                        ]
                    },
                },
            )
        if req.method == "GET" and "part_001.zip" in url:
            return httpx.Response(200, content=make_mineru_zip("# Cloud Decrypted\n"))
        return httpx.Response(404)

    with MinerUCloudClient(
        api_key="k",
        transport=httpx.MockTransport(cloud_handler),
        sleep_fn=lambda _: None,
    ) as client:
        backend = CloudExtractionBackend(client=client)
        out1 = tmp_path / "cloud_dec"
        res1 = backend.extract(
            enc_pdf,
            out1,
            opts=ExtractOptions(pages_per_split=100, password="pw", poll_interval=0),
        )
        assert uploaded_encrypted == [False]
        assert "Cloud Decrypted" in res1.merged_markdown.read_text(encoding="utf-8")

        # Now pre-seed .convert_state.json with status="uploaded" & batch_id="batch_preexisting_99"
        out2 = tmp_path / "cloud_resume_bid"
        out2.mkdir()
        st = enc_pdf.stat()
        (out2 / STATE_FILENAME).write_text(
            json.dumps(
                {
                    "version": 2,
                    "signature": {
                        "input_name": enc_pdf.name,
                        "input_size": st.st_size,
                        "input_mtime_ns": st.st_mtime_ns,
                        "model_version": "vlm",
                        "language": "ch",
                        "ocr": False,
                        "enable_formula": True,
                        "enable_table": True,
                        "pages_per_split": 100,
                        "pages": None,
                        "by_chapters": False,
                        "parts_count": 1,
                    },
                    "parts": {
                        "part_001": {
                            "index": 1,
                            "pdf_name": enc_pdf.name,
                            "batch_id": "batch_preexisting_99",
                            "status": "uploaded",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        request_batch_calls["n"] = 0
        poll_ids.clear()
        res2 = backend.extract(
            enc_pdf,
            out2,
            opts=ExtractOptions(pages_per_split=100, password="pw", poll_interval=0, resume=True),
        )
        assert request_batch_calls["n"] == 0, "Resume must reuse saved batch_id without re-uploading!"
        assert poll_ids == ["batch_preexisting_99"]
        assert res2.metadata["all_succeeded"] is True

    # 3) Local: decrypt when not need_split, stdin=DEVNULL, --backend modal hint, and per-part checkpoint resume!
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("mineru_md.extract.local.probe_gpu_vram", lambda: None)
    with pytest.raises(LocalMinerUError, match="--backend modal"):
        LocalExtractionBackend().extract(enc_pdf, tmp_path / "local_missing_cli")

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mineru-kit" if name == "mineru-kit" else None)
    two_page = make_pdf("local_resume.pdf", num_pages=2)
    cli_calls: List[str] = []
    fail_part2 = {"active": True}

    def fake_local_run(cmd: List[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        assert kw.get("stdin") == subprocess.DEVNULL
        in_pdf = Path(cmd[2])
        assert not PdfReader(str(in_pdf)).is_encrypted
        out_p = Path(cmd[cmd.index("-o") + 1])
        cli_calls.append(in_pdf.name)
        if fail_part2["active"] and len(cli_calls) == 2:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="simulated crash")
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "full.md").write_text(f"# Local {in_pdf.name}\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("subprocess.run", fake_local_run)

    # Single encrypted PDF (not need_split) must be decrypted locally before CLI
    local_backend = LocalExtractionBackend()
    local_backend.extract(
        enc_pdf,
        tmp_path / "local_dec_out",
        opts=ExtractOptions(pages_per_split=100, password="pw"),
    )

    # Multi-part checkpoint resume: run 1 fails on part 2, run 2 skips part 1!
    cli_calls.clear()
    local_out = tmp_path / "local_ckpt_out"
    with pytest.raises(LocalMinerUError, match="simulated crash"):
        local_backend.extract(two_page, local_out, opts=ExtractOptions(pages_per_split=1, resume=True))
    assert len(cli_calls) == 2

    cli_calls.clear()
    fail_part2["active"] = False
    res_loc = local_backend.extract(two_page, local_out, opts=ExtractOptions(pages_per_split=1, resume=True))
    assert len(cli_calls) == 1, "Resumed local run should skip already completed part 1!"
    assert not (local_out / ".mineru_local_work").exists()
    assert res_loc.merged_markdown is not None and res_loc.merged_markdown.is_file()


# --------------------------------------------------------------------------- #
# 7. Multi-Profile Account Rotation (--profile / MODAL_PROFILE / ~/.modal.toml)
# --------------------------------------------------------------------------- #
def test_modal_multi_profile_listing_precedence_env_pop_and_errors(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    tok_def_id = "ak-def-secret-id-1111"
    tok_def_sec = "as-def-secret-val-1111"
    tok_alt_id = "ak-alt-secret-id-2222"
    tok_alt_sec = "as-alt-secret-val-2222"
    tok_dotenv_id = "ak-dotenv-acct1-id-3333"
    tok_dotenv_sec = "as-dotenv-acct1-sec-3333"
    tok_env_id = "ak-proc-env-id-4444"
    tok_env_sec = "as-proc-env-sec-4444"

    modal_toml = tmp_path / ".modal.toml"
    modal_toml.write_text(
        f'[default]\ntoken_id = "{tok_def_id}"\ntoken_secret = "{tok_def_sec}"\nactive = true\n\n'
        f'[hackgv-pt]\ntoken_id = "{tok_alt_id}"\ntoken_secret = "{tok_alt_sec}"\n\n'
        f'[incomplete]\ntoken_id = "ak-only-no-secret"\n',
        encoding="utf-8",
    )
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        f"MODAL_TOKEN_ID={tok_dotenv_id}\nMODAL_TOKEN_SECRET={tok_dotenv_sec}\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("MODAL_CONFIG_PATH", str(modal_toml))
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [dotenv_file])
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.delenv("MODAL_PROFILE", raising=False)

    fake_fn = types.SimpleNamespace(hydrate=lambda: None, last_lookup=None)
    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module(fake_fn, version="0.74.0"))

    # 1. list_modal_profiles returns names & booleans ONLY, zero secrets
    profiles = list_modal_profiles()
    assert profiles == [
        {"name": "default", "active": True, "configured": True},
        {"name": "hackgv-pt", "active": False, "configured": True},
        {"name": "incomplete", "active": False, "configured": False},
    ]
    dumped_profiles = json.dumps(profiles)
    for secret in (tok_def_id, tok_def_sec, tok_alt_id, tok_alt_sec, "ak-only-no-secret"):
        assert secret not in dumped_profiles

    # 2. Explicit profile="hackgv-pt" overrides BOTH process env AND .env tokens
    #    AND pops MODAL_TOKEN_ID/MODAL_TOKEN_SECRET while setting MODAL_PROFILE="hackgv-pt"
    monkeypatch.setenv("MODAL_TOKEN_ID", tok_env_id)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", tok_env_sec)

    eff_id, eff_sec, src, has_id, has_sec = mb._resolve_modal_auth(profile="hackgv-pt")
    assert (eff_id, eff_sec, src, has_id, has_sec) == (None, None, "modal.toml:hackgv-pt", True, True)

    sub_env = mb._prepare_modal_env(profile="hackgv-pt")
    assert sub_env["MODAL_PROFILE"] == "hackgv-pt"
    assert "MODAL_TOKEN_ID" not in sub_env
    assert "MODAL_TOKEN_SECRET" not in sub_env

    # _temporary_modal_env pops env tokens, sets MODAL_PROFILE, and restores ALL 3 on exit
    monkeypatch.setenv("MODAL_PROFILE", "orig-profile")
    with mb._temporary_modal_env(profile="hackgv-pt"):
        assert os.environ.get("MODAL_PROFILE") == "hackgv-pt"
        assert "MODAL_TOKEN_ID" not in os.environ
        assert "MODAL_TOKEN_SECRET" not in os.environ
    assert os.environ.get("MODAL_TOKEN_ID") == tok_env_id
    assert os.environ.get("MODAL_TOKEN_SECRET") == tok_env_sec
    assert os.environ.get("MODAL_PROFILE") == "orig-profile"

    # 3. MODAL_PROFILE in .env overrides .env tokens; profile="env" forces .env token mode
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.delenv("MODAL_PROFILE", raising=False)
    dotenv_file.write_text(
        f"MODAL_TOKEN_ID={tok_dotenv_id}\n"
        f"MODAL_TOKEN_SECRET={tok_dotenv_sec}\n"
        "MODAL_PROFILE=hackgv-pt\n",
        encoding="utf-8",
    )
    eff_id2, eff_sec2, src2, has_id2, has_sec2 = mb._resolve_modal_auth()
    assert (eff_id2, eff_sec2, src2, has_id2, has_sec2) == (
        None,
        None,
        "modal.toml:hackgv-pt",
        True,
        True,
    )
    st_from_dotenv_prof = check_modal_status()
    assert st_from_dotenv_prof.auth_source == "modal.toml:hackgv-pt"
    assert st_from_dotenv_prof.profile == "hackgv-pt"
    assert st_from_dotenv_prof.available_profiles == ["default", "hackgv-pt", "incomplete"]
    assert st_from_dotenv_prof.authenticated is True
    assert st_from_dotenv_prof.to_dict()["profile"] == "hackgv-pt"
    assert st_from_dotenv_prof.to_dict()["available_profiles"] == ["default", "hackgv-pt", "incomplete"]
    st_dump = json.dumps(st_from_dotenv_prof.to_dict()) + "\n" + repr(st_from_dotenv_prof)
    for secret in (tok_def_id, tok_def_sec, tok_alt_id, tok_alt_sec, tok_dotenv_id, tok_dotenv_sec):
        assert secret not in st_dump

    # Explicit profile="env" bypasses MODAL_PROFILE in .env AND forces .env token mode
    eff_id3, eff_sec3, src3, has_id3, has_sec3 = mb._resolve_modal_auth(profile="env")
    assert (eff_id3, eff_sec3, src3, has_id3, has_sec3) == (
        tok_dotenv_id,
        tok_dotenv_sec,
        "env",
        True,
        True,
    )
    monkeypatch.setenv("MODAL_PROFILE", "hackgv-pt")
    env_forced = mb._prepare_modal_env(profile="env")
    assert env_forced["MODAL_TOKEN_ID"] == tok_dotenv_id
    assert env_forced["MODAL_TOKEN_SECRET"] == tok_dotenv_sec
    assert "MODAL_PROFILE" not in env_forced

    # 4. Missing profile produces clear actionable error listing available profiles + modal token set
    monkeypatch.delenv("MODAL_PROFILE", raising=False)
    st_missing = check_modal_status(profile="ghost-acct")
    assert st_missing.authenticated is False
    assert st_missing.auth_source == "modal.toml:ghost-acct"
    assert st_missing.profile == "ghost-acct"
    assert "ghost-acct" in st_missing.detail
    assert "default" in st_missing.detail and "hackgv-pt" in st_missing.detail
    assert "modal token set --profile ghost-acct" in st_missing.detail

    # deploy_modal_worker fails fast without invoking subprocess on missing profile
    called_subproc = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: called_subproc.append(a))
    ok_dep, msg_dep = deploy_modal_worker(profile="ghost-acct")
    assert ok_dep is False
    assert called_subproc == []
    assert "ghost-acct" in msg_dep
    assert "hackgv-pt" in msg_dep
    assert "modal token set --profile ghost-acct" in msg_dep

    # deploy_modal_worker with valid profile pops MODAL_TOKEN_ID/SECRET and sets MODAL_PROFILE
    dep_env_captured: Dict[str, str] = {}

    def _fake_dep_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        dep_env_captured.update(kwargs.get("env") or {})
        return subprocess.CompletedProcess(cmd, 0, stdout="Deployed ok", stderr="")

    monkeypatch.setenv("MODAL_TOKEN_ID", tok_env_id)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", tok_env_sec)
    monkeypatch.setattr(subprocess, "run", _fake_dep_run)
    ok_dep2, _ = deploy_modal_worker(profile="hackgv-pt")
    assert ok_dep2 is True
    assert dep_env_captured["MODAL_PROFILE"] == "hackgv-pt"
    assert "MODAL_TOKEN_ID" not in dep_env_captured
    assert "MODAL_TOKEN_SECRET" not in dep_env_captured

    # run_mineru_on_modal raises ModalRunnerError with actionable message on missing profile
    pdf = make_pdf("prof_test.pdf", num_pages=1)
    with pytest.raises(ModalRunnerError) as exc_info:
        run_mineru_on_modal(
            [pdf],
            tmp_path / "prof_out",
            opts=ModalRunOptions(profile="ghost-acct", resume=False),
        )
    err_txt = str(exc_info.value)
    assert "ghost-acct" in err_txt
    assert "hackgv-pt" in err_txt
    assert "modal token set --profile ghost-acct" in err_txt


def test_modal_extraction_backend_profile_overrides_cfg_env_tokens(
    tmp_path: Path, make_pdf, make_mineru_zip, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    modal_toml = tmp_path / ".modal.toml"
    modal_toml.write_text(
        '[hackgv-pt]\ntoken_id = "ak-toml-2"\ntoken_secret = "as-toml-2"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(modal_toml))
    monkeypatch.setattr(mb, "_find_dotenv_files", lambda cwd=None: [])
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-old-env")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-old-env")

    observed_env: Dict[str, Optional[str]] = {}

    class _FakeFn:
        last_lookup: Optional[Tuple[str, str]] = None

        def remote(self, pdf_bytes, filename, tier, language, pages_per_split):
            observed_env["MODAL_PROFILE"] = os.environ.get("MODAL_PROFILE")
            observed_env["MODAL_TOKEN_ID"] = os.environ.get("MODAL_TOKEN_ID")
            observed_env["MODAL_TOKEN_SECRET"] = os.environ.get("MODAL_TOKEN_SECRET")
            return {"filename": filename, "zip_bytes": make_mineru_zip("# Parsed\n")}

    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module(_FakeFn()))
    cfg = AppConfig.load(
        env={
            "MODAL_TOKEN_ID": "ak-cfg-acct1",
            "MODAL_TOKEN_SECRET": "as-cfg-acct1",
        },
        load_dotenv_files=False,
    )
    backend = ModalExtractionBackend(config=cfg)
    pdf = make_pdf("chap.pdf", num_pages=1)
    res = backend.extract(
        pdf,
        tmp_path / "backend_prof_out",
        opts=ExtractOptions(extra={"modal_profile": "hackgv-pt"}),
    )
    assert res.merged_markdown is not None and res.merged_markdown.is_file()
    assert observed_env == {
        "MODAL_PROFILE": "hackgv-pt",
        "MODAL_TOKEN_ID": None,
        "MODAL_TOKEN_SECRET": None,
    }
    # Process env restored after extract()
    assert os.environ.get("MODAL_TOKEN_ID") == "ak-old-env"
    assert os.environ.get("MODAL_TOKEN_SECRET") == "as-old-env"



