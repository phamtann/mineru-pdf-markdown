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
    assert default_vals == ["standard", "en", 25]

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
    for pkg in ("libgl1", "libglib2.0-0", "libgomp1", "poppler-utils"):
        assert pkg in source
    assert '"mineru[full]>=4.4"' in source
    assert '"pypdf"' in source
    assert "modal.Volume.from_name" in source
    assert "MODEL_VOLUME.commit()" in source
    assert "HF_HOME" in source
    assert "HUGGINGFACE_HUB_CACHE" in source
    assert "MODELSCOPE_CACHE" in source
    assert "MINERU_MODEL_SOURCE" in source
    assert "MINERU_UPDATE_CHECK_ENABLED" in source
    assert "subprocess.DEVNULL" in source
    assert "start_new_session" in source
    assert "os.killpg" in source
    assert '"mineru-kit"' in source
    assert '"parse"' in source
    assert '"--tier"' in source
    assert '"basic"' in source
    assert '"flash"' in source
    assert "MINERU_FALLBACK_PAGE" in source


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

    calls: List[Tuple[str, str]] = []

    def _fake_bounded(cmd: List[str], *, timeout: float) -> subprocess.CompletedProcess[bytes]:
        # cmd: [cli_bin, "parse", part_pdf, "-o", part_zip, "--format", "zip", "--tier", tier]
        part_zip = Path(cmd[4])
        tier_arg = cmd[8]
        part_name = part_zip.stem  # e.g. p0001_0002, p0001_0001, ...
        calls.append((part_name, tier_arg))

        # Simulate caching a new model file during first call
        (cache_dir / "model.safetensors").write_bytes(b"weights")

        # 2-page chunk p0001_0002 times out -> triggers bisect into p0001_0001 & p0002_0002
        if part_name == "p0001_0002":
            raise subprocess.TimeoutExpired(cmd, timeout)
        # Page 1 times out on standard, basic, AND flash -> triggers pypdf fallback + hang #1
        if part_name == "p0001_0001":
            raise subprocess.TimeoutExpired(cmd, timeout)
        # Page 2 times out on standard -> hang #2 (demotes active_tier to basic!), succeeds on basic
        if part_name == "p0002_0002" and tier_arg == "standard":
            raise subprocess.TimeoutExpired(cmd, timeout)

        # All remaining ranges succeed
        with zipfile.ZipFile(part_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("full.md", f"# Parsed {part_name} ({tier_arg})\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(worker_mod, "_run_subprocess_bounded", _fake_bounded)

    pdf = make_pdf("tricky.pdf", num_pages=4)
    res = worker_mod.parse_pdf_part(
        pdf.read_bytes(),
        "tricky.pdf",
        tier="standard",
        language="en",
        pages_per_split=2,
    )

    assert res["filename"] == "tricky.pdf"
    assert res["pages"] == 4
    assert res["tier_used"] == "basic"  # Demoted after 2 VLM hangs!
    assert res["md_count"] == 3  # p0001_0001 (pypdf), p0002_0002 (basic), p0003_0004 (basic)
    assert res["file_count"] == 3
    assert len(commit_calls) == 1  # Volume committed because cache changed!
    assert ("p0003_0004", "basic") in calls  # Remaining chunk used demoted tier!

    with zipfile.ZipFile(io.BytesIO(res["zip_bytes"]), "r") as zf:
        names = sorted(zf.namelist())
        assert "p0001_0001/page_0001.md" in names
        assert "p0002_0002/full.md" in names
        assert "p0003_0004/full.md" in names
        fb_text = zf.read("p0001_0001/page_0001.md").decode("utf-8")
        assert "MINERU_FALLBACK_PAGE 1" in fb_text

