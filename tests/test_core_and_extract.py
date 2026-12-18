"""Unit tests for core config, logging, doctor, and Stage 1 PDF extraction."""

from __future__ import annotations

import base64
import json
import subprocess
import unicodedata
import zipfile
from pathlib import Path
from typing import Dict, List

import httpx
import pytest

from mineru_md import __version__
from mineru_md.config import AppConfig, DEFAULT_MINERU_BASE_URL
from mineru_md.doctor import (
    DoctorReport,
    get_default_katex_dir,
    run_doctor,
)
from mineru_md.extract import (
    CloudExtractionBackend,
    ColabExtractionBackend,
    ConsolidateOptions,
    EncryptedPdfError,
    ExtractOptions,
    InvalidPageRangeError,
    LocalExtractionBackend,
    MinerUCloudClient,
    STATE_FILENAME,
    consolidate_directory,
    consolidate_parts,
    extract_zip_safe,
    generate_colab_notebook,
    get_backend,
    get_pdf_chapters,
    get_pdf_page_count,
    ingest_colab_output,
    merge_pdf,
    parse_page_ranges,
    slice_pdf,
    split_pdf,
)
from mineru_md.logging_utils import (
    log_error,
    log_info,
    log_success,
    log_warn,
    nfc_path,
    nfc_str,
    setup_console,
    write_json_report,
)


# --------------------------------------------------------------------------- #
# Version, Config, Logging
# --------------------------------------------------------------------------- #
def test_package_version() -> None:
    assert __version__ == "2.0.0"


def test_config_precedence_cli_over_env_over_toml_over_defaults(tmp_path: Path) -> None:
    toml_path = tmp_path / "mineru-md.toml"
    toml_path.write_text(
        """
[mineru]
backend = "local"
pages_per_split = 40
base_url = "https://mineru.net/api/v4"

[llm]
provider = "qwen"
workers = 4
temperature = 0.4

[html]
offline_strict = true
""".strip(),
        encoding="utf-8",
    )

    env_map = {
        "MINERU_API_KEY": "env-mineru-secret",
        "MINERU_BACKEND": "cloud",  # overrides toml "local"
        "LLM_PROVIDER": "gemini",  # overrides toml "qwen"
        "GEMINI_API_KEY": "env-gemini-secret",
        "LLM_WORKERS": "8",  # overrides toml 4
        "OPENAI_API_KEY": "legacy-openai-key",
    }

    cli_overrides = {
        "provider": "deepseek",  # overrides env "gemini"
        "pages_per_split": 25,  # overrides toml 40
        "llm": {"temperature": 0.1},  # overrides toml 0.4
    }

    cfg = AppConfig.load(
        config_file=toml_path,
        cli_overrides=cli_overrides,
        env=env_map,
        load_dotenv_files=False,
    )

    assert cfg.mineru.backend == "cloud"
    assert cfg.mineru.pages_per_split == 25
    assert cfg.mineru.base_url == "https://mineru.net/api/v4"
    assert cfg.mineru.api_key == "env-mineru-secret"
    assert cfg.llm.provider == "deepseek"
    assert cfg.llm.workers == 8
    assert cfg.llm.temperature == pytest.approx(0.1)
    assert cfg.html.offline_strict is True
    # DeepSeek does NOT fall back to OPENAI_API_KEY; only custom does
    assert cfg.resolve_llm_api_key("deepseek") == ""
    assert cfg.resolve_llm_api_key("custom") == "legacy-openai-key"
    assert cfg.resolve_llm_api_key("gemini") == "env-gemini-secret"

    # Secrets must be redacted in to_dict()
    redacted = cfg.to_dict(redact_secrets=True)
    assert "env-mineru-secret" not in json.dumps(redacted)
    assert "env-gemini-secret" not in json.dumps(redacted)


def test_config_loads_cwd_dotenv(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "MINERU_API_KEY=from-dotenv\nDEEPSEEK_API_KEY=ds-dotenv\n",
        encoding="utf-8",
    )
    cfg = AppConfig.load(env={}, load_dotenv_files=True, cwd=tmp_path)
    assert cfg.mineru.api_key == "from-dotenv"
    assert cfg.llm.deepseek_api_key == "ds-dotenv"
    assert (tmp_path / ".env").resolve() in cfg.env_files


def test_logging_nfc_and_json_report(tmp_path: Path) -> None:
    console = setup_console(no_color=True, quiet=True)
    assert console is not None

    nfd_name = unicodedata.normalize("NFD", "Chương 08 - Mô phỏng mạch.md")
    nfc_name = unicodedata.normalize("NFC", "Chương 08 - Mô phỏng mạch.md")
    assert nfd_name != nfc_name
    assert nfc_str(nfd_name) == nfc_name
    assert nfc_path(tmp_path / nfd_name).name == nfc_name

    report_path = write_json_report(
        tmp_path / "reports" / "out.json",
        {"path": tmp_path / nfc_name, "tags": {"b", "a"}},
    )
    parsed = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed["tags"] == ["a", "b"]
    assert nfc_name in parsed["path"]


def test_logging_preserves_bracketed_text_without_rich_swallowing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from rich.console import Console
    import mineru_md.logging_utils as lu

    buf = io.StringIO()
    test_console = Console(file=buf, no_color=True, highlight=False, force_terminal=False)
    monkeypatch.setattr(lu, "_CONSOLE", test_console)
    monkeypatch.setattr(lu, "_QUIET", False)

    bracketed = "[headings=44, math=461+8, figs=36, tables=8] ['textbook']"
    log_info(f"info {bracketed}")
    log_success(f"ok {bracketed}")
    log_warn(f"warn {bracketed}")
    log_error(f"err {bracketed}")

    out = buf.getvalue()
    assert out.count(bracketed) == 4


# --------------------------------------------------------------------------- #
# Doctor Diagnostics
# --------------------------------------------------------------------------- #
def test_doctor_warns_low_vram_and_hides_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_key = "sk-super-secret-value-999999"
    cfg = AppConfig.load(
        env={
            "MINERU_API_KEY": secret_key,
            "DEEPSEEK_API_KEY": "sk-ds-secret-888888",
            "MINERU_KATEX_DIR": str(tmp_path / "katex_cache"),
        },
        load_dotenv_files=False,
    )

    monkeypatch.setattr(
        "mineru_md.doctor.discover_js_runtime",
        lambda: {"kind": "fnm-node", "path": "C:/fnm/node.exe", "version": "v24.21.0", "npm_path": None},
    )
    monkeypatch.setattr(
        "mineru_md.doctor.probe_gpu_vram",
        lambda: {"name": "NVIDIA GeForce GTX 1660 SUPER", "vram_mib": 6144, "vram_gb": 6.0, "driver_version": "610.88"},
    )

    report = run_doctor(check_network=False, install_katex=False, config=cfg)
    assert isinstance(report, DoctorReport)

    by_name = {c.name: c for c in report.checks}
    assert by_name["gpu-vram"].status == "warn"
    assert "6144" in by_name["gpu-vram"].summary
    assert by_name["js-runtime"].status == "ok"
    assert by_name["katex-cache"].status == "warn"
    assert by_name["api-keys"].status == "ok"

    serialized = json.dumps(report.to_dict())
    assert secret_key not in serialized
    assert "sk-ds-secret-888888" not in serialized
    assert get_default_katex_dir(cfg) == tmp_path / "katex_cache"


# --------------------------------------------------------------------------- #
# PDF Operations
# --------------------------------------------------------------------------- #
def test_pdf_split_range_merge_and_encryption(tmp_path: Path, make_pdf) -> None:
    pdf = make_pdf("book.pdf", num_pages=7)
    assert get_pdf_page_count(pdf) == 7

    # Fixed page split
    parts, total = split_pdf(pdf, pages_per_split=3, out_dir=tmp_path / "splits")
    assert total == 7
    assert len(parts) == 3
    assert [get_pdf_page_count(p) for p in parts] == [3, 3, 1]

    # Merge back
    merged = tmp_path / "merged.pdf"
    merged_pages = merge_pdf(parts, merged)
    assert merged_pages == 7
    assert get_pdf_page_count(merged) == 7

    # Page range slicing
    assert parse_page_ranges("1-2,5,7-", 7) == [0, 1, 4, 6]
    sliced, count = slice_pdf(pdf, "2-4", tmp_path / "sliced.pdf")
    assert count == 3
    assert get_pdf_page_count(sliced) == 3

    range_parts, range_total = split_pdf(
        pdf, pages_per_split=2, out_dir=tmp_path / "range_splits", pages="2-6"
    )
    assert range_total == 5
    assert [get_pdf_page_count(p) for p in range_parts] == [2, 2, 1]

    with pytest.raises(InvalidPageRangeError):
        parse_page_ranges("1-99", 7)

    # Encrypted PDF detection
    locked = make_pdf("locked.pdf", num_pages=2, password="secret")
    with pytest.raises(EncryptedPdfError):
        split_pdf(locked, pages_per_split=2, out_dir=tmp_path / "locked_out")

    unlocked_parts, unlocked_total = split_pdf(
        locked, pages_per_split=2, out_dir=tmp_path / "unlocked_out", password="secret"
    )
    assert unlocked_total == 2
    assert len(unlocked_parts) == 1


def test_pdf_split_by_chapters(tmp_path: Path, make_pdf) -> None:
    pdf = make_pdf(
        "textbook.pdf",
        num_pages=9,
        outlines=[
            ("Chapter 1: Intro", 1),
            ("Chapter 2: CMOS", 4),
            ("Chapter 3: Timing", 7),
        ],
    )
    chapters = get_pdf_chapters(pdf)
    assert chapters == [
        ("Front_Matter", 0, 1),
        ("Chapter 1: Intro", 1, 4),
        ("Chapter 2: CMOS", 4, 7),
        ("Chapter 3: Timing", 7, 9),
    ]

    parts, total = split_pdf(pdf, out_dir=tmp_path / "ch_splits", by_chapters=True)
    assert total == 9
    assert len(parts) == 4
    assert [get_pdf_page_count(p) for p in parts] == [1, 3, 3, 2]
    # Colon forbidden on Windows must be sanitized
    assert all(":" not in p.name for p in parts)


# --------------------------------------------------------------------------- #
# Consolidator
# --------------------------------------------------------------------------- #
def test_consolidator_sha256_dedup_html_and_md_links(tmp_path: Path) -> None:
    img_a = b"\x89PNG\r\n\x1a\nIDENTICAL_BYTES_FOR_LOGO"
    img_b = b"\x89PNG\r\n\x1a\nUNIQUE_DIAGRAM_PART2"

    p1 = tmp_path / "raw" / "part_001"
    (p1 / "images").mkdir(parents=True)
    (p1 / "images" / "fig1.png").write_bytes(img_a)
    (p1 / "full.md").write_text(
        "# Part 1\n\n![Logo](images/fig1.png)\n\n"
        '<img src="images/fig1.png" width="200">\n\n'
        "![Remote](https://example.com/ext.png)\n",
        encoding="utf-8",
    )

    p2 = tmp_path / "raw" / "part_002"
    (p2 / "images").mkdir(parents=True)
    (p2 / "images" / "dup_logo.png").write_bytes(img_a)  # exact same SHA-256!
    (p2 / "images" / "circuit.png").write_bytes(img_b)
    (p2 / "full.md").write_text(
        "# Part 2\n\n![](images/dup_logo.png)\n\n![Circuit|480](images/circuit.png)\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "consolidated"
    res = consolidate_parts(
        [(1, p1), (2, p2)],
        out_dir,
        opts=ConsolidateOptions(merge=True, output_stem="book", dedup_images=True),
    )

    assert res.merged_markdown == out_dir / "book.md"
    assert res.images_unique == 2  # img_a deduplicated across part 1 & part 2!
    assert res.images_deduplicated >= 2
    assert len(list(res.images_dir.iterdir())) == 2

    merged_text = res.merged_markdown.read_text(encoding="utf-8")
    assert "https://example.com/ext.png" in merged_text
    assert "<!-- ===== Phần 001 ===== -->" in merged_text
    assert "<!-- ===== Phần 002 ===== -->" in merged_text
    assert "![Circuit|480](images/p002_" in merged_text
    # Part 2's duplicate logo points to part 1's canonical p001_<hash>.png
    assert "![](images/p001_" in merged_text


def test_extract_zip_safe_rejects_zip_slip(tmp_path: Path) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        extract_zip_safe(evil_zip, tmp_path / "dest")


# --------------------------------------------------------------------------- #
# Cloud Backend (Mocked HTTP, Auto-Batching, Retry-After, Checkpoint/Resume)
# --------------------------------------------------------------------------- #
def test_cloud_backend_autobatch_retry_and_headers(
    tmp_path: Path, make_pdf, make_mineru_zip
) -> None:
    pdf = make_pdf("big.pdf", num_pages=5)
    batch_requests: List[List[str]] = []
    put_headers_seen: List[Dict[str, str]] = []
    poll_attempts: Dict[str, int] = {}
    upload_fail_once = {"done": False}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/file-urls/batch"):
            body = json.loads(request.content.decode("utf-8"))
            data_ids = [f["data_id"] for f in body["files"]]
            batch_num = len(batch_requests) + 1
            batch_requests.append(data_ids)
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "batch_id": f"batch_{batch_num}",
                        "file_urls": [f"https://oss.example.test/upload/{did}" for did in data_ids],
                    },
                },
            )

        if request.method == "PUT" and "oss.example.test/upload/" in url:
            put_headers_seen.append({k.lower(): v for k, v in request.headers.items()})
            if not upload_fail_once["done"]:
                upload_fail_once["done"] = True
                return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
            return httpx.Response(200)

        if request.method == "GET" and "/extract-results/batch/" in url:
            bid = url.rsplit("/", 1)[-1]
            idx = int(bid.split("_")[1]) - 1
            poll_attempts[bid] = poll_attempts.get(bid, 0) + 1
            if poll_attempts[bid] == 1:
                # Transient 503 should be retried cleanly
                return httpx.Response(503, headers={"Retry-After": "0"}, text="busy")
            data_ids = batch_requests[idx]
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "extract_result": [
                            {
                                "data_id": did,
                                "state": "done",
                                "full_zip_url": f"https://cdn.example.test/zips/{did}.zip",
                            }
                            for did in data_ids
                        ]
                    },
                },
            )

        if request.method == "GET" and "cdn.example.test/zips/" in url:
            did = url.rsplit("/", 1)[-1].replace(".zip", "")
            zbytes = make_mineru_zip(
                f"# Heading {did}\n\n![img](images/a.png)\n",
                images={"images/a.png": b"SHARED_PNG_BYTES"},
            )
            return httpx.Response(200, content=zbytes)

        return httpx.Response(404, text=f"Unhandled {request.method} {url}")

    transport = httpx.MockTransport(handler)
    client = MinerUCloudClient(
        api_key="test-key",
        base_url=DEFAULT_MINERU_BASE_URL,
        transport=transport,
        sleep_fn=lambda _: None,
    )
    backend = CloudExtractionBackend(client=client, max_files_per_batch=2)

    out_dir = tmp_path / "cloud_out"
    res = backend.extract(
        pdf,
        out_dir,
        opts=ExtractOptions(
            pages_per_split=1,  # 5 parts -> 3 batches (2 + 2 + 1)
            merge=True,
            max_workers=2,
            poll_interval=0,
        ),
    )

    assert len(batch_requests) == 3
    assert [len(b) for b in batch_requests] == [2, 2, 1]
    assert res.merged_markdown == out_dir / "big.md"
    assert res.images_total == 5
    assert res.images_deduplicated == 4  # 5 references to 1 unique SHA-256 image!
    assert len(list(res.images_dir.iterdir())) == 1
    assert not (out_dir / STATE_FILENAME).exists()  # cleaned up after full success

    # Verify OSS PUT never sent Authorization or Content-Type
    assert put_headers_seen
    for hdrs in put_headers_seen:
        assert "authorization" not in hdrs
        assert "content-type" not in hdrs


def test_cloud_backend_checkpoint_resume_skips_completed_parts(
    tmp_path: Path, make_pdf, make_mineru_zip
) -> None:
    pdf = make_pdf("resume_book.pdf", num_pages=2)
    uploaded_ids: List[str] = []
    fail_part_2 = {"active": True}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/file-urls/batch"):
            body = json.loads(request.content.decode("utf-8"))
            dids = [f["data_id"] for f in body["files"]]
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "batch_id": "b1",
                        "file_urls": [f"https://oss.test/up/{did}" for did in dids],
                    },
                },
            )
        if request.method == "PUT" and "oss.test/up/" in url:
            uploaded_ids.append(url.rsplit("/", 1)[-1])
            return httpx.Response(200)
        if request.method == "GET" and "/extract-results/batch/" in url:
            entries = []
            for did in ("part_001", "part_002"):
                if did not in uploaded_ids:
                    continue
                if did == "part_002" and fail_part_2["active"]:
                    entries.append({"data_id": did, "state": "failed", "err_msg": "server glitch"})
                else:
                    entries.append(
                        {
                            "data_id": did,
                            "state": "done",
                            "full_zip_url": f"https://cdn.test/{did}.zip",
                        }
                    )
            return httpx.Response(200, json={"code": 0, "data": {"extract_result": entries}})
        if request.method == "GET" and "cdn.test/" in url:
            did = url.rsplit("/", 1)[-1].replace(".zip", "")
            return httpx.Response(200, content=make_mineru_zip(f"Content of {did}\n"))
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = MinerUCloudClient(
        api_key="test-key", transport=transport, sleep_fn=lambda _: None
    )
    backend = CloudExtractionBackend(client=client)
    out_dir = tmp_path / "resume_out"

    # Run 1: part_001 succeeds, part_002 fails -> state file retained
    res1 = backend.extract(
        pdf,
        out_dir,
        opts=ExtractOptions(pages_per_split=1, resume=True, max_workers=1, poll_interval=0),
    )
    assert res1.metadata["all_succeeded"] is False
    assert (out_dir / STATE_FILENAME).is_file()
    assert uploaded_ids == ["part_001", "part_002"]

    # Run 2: fix part_002; resume must ONLY upload part_002 (NOT part_001!)
    uploaded_ids.clear()
    fail_part_2["active"] = False
    res2 = backend.extract(
        pdf,
        out_dir,
        opts=ExtractOptions(pages_per_split=1, resume=True, max_workers=1, poll_interval=0),
    )
    assert uploaded_ids == ["part_002"]
    assert res2.metadata["all_succeeded"] is True
    assert not (out_dir / STATE_FILENAME).exists()
    merged = res2.merged_markdown.read_text(encoding="utf-8")
    assert "Content of part_001" in merged
    assert "Content of part_002" in merged


# --------------------------------------------------------------------------- #
# Local Backend (HTTP Server & CLI)
# --------------------------------------------------------------------------- #
def test_local_backend_http_server(tmp_path: Path, make_pdf) -> None:
    pdf = make_pdf("local_doc.pdf", num_pages=2)
    b64_img = base64.b64encode(b"LOCAL_IMG_BYTES").decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url).endswith("/file_parse")
        return httpx.Response(
            200,
            json={
                "md_content": "# Local Output\n\n![Fig](images/f1.png)\n",
                "images": {"f1.png": b64_img},
            },
        )

    backend = LocalExtractionBackend(transport=httpx.MockTransport(handler))
    res = backend.extract(
        pdf,
        tmp_path / "local_out",
        opts=ExtractOptions(local_url="http://127.0.0.1:8000", local_mode="flash"),
    )
    assert res.backend == "local"
    assert res.merged_markdown is not None
    assert "Local Output" in res.merged_markdown.read_text(encoding="utf-8")
    assert res.images_total == 1


def test_local_backend_cli_and_vram_warning(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("cli_doc.pdf", num_pages=2)
    captured_cmds: List[List[str]] = []

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mineru-kit" if name == "mineru-kit" else None)
    monkeypatch.setattr(
        "mineru_md.extract.local.probe_gpu_vram",
        lambda: {"name": "GTX 1660 SUPER", "vram_mib": 6144, "vram_gb": 6.0, "driver_version": "610"},
    )

    def fake_run(cmd: List[str], **kwargs):
        captured_cmds.append(cmd)
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx])
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "full.md").write_text("# Parsed by mineru-kit\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)

    backend = LocalExtractionBackend()
    res = backend.extract(
        pdf,
        tmp_path / "cli_out",
        opts=ExtractOptions(local_mode="advanced"),
    )
    assert captured_cmds and "parse" in captured_cmds[0] and "--tier" in captured_cmds[0]
    assert "advanced" in captured_cmds[0]
    assert any("below the 8 GB" in w for w in res.warnings)
    assert "Parsed by mineru-kit" in res.merged_markdown.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Colab Backend & Factory
# --------------------------------------------------------------------------- #
def test_colab_notebook_generate_and_ingest(tmp_path: Path, make_mineru_zip) -> None:
    nb_path = generate_colab_notebook(
        tmp_path / "run_mineru.ipynb",
        gpu="L4",
        tier="standard",
        pages_per_split=80,
    )
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    full_source = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "drive.mount" in full_source
    assert "mineru[full]>=4.4" in full_source
    assert ".done" in full_source

    # Ingest Colab ZIP export directly into consolidator
    colab_zip = tmp_path / "colab_export.zip"
    with zipfile.ZipFile(colab_zip, "w") as zf:
        zf.writestr("part_001/full.md", "# Chapter 1\n\n![A](images/a.png)\n")
        zf.writestr("part_001/images/a.png", b"COLAB_IMAGE_1")
        zf.writestr("part_002/full.md", "# Chapter 2\n\n![A2](images/a_dup.png)\n")
        zf.writestr("part_002/images/a_dup.png", b"COLAB_IMAGE_1")

    con = ingest_colab_output(colab_zip, tmp_path / "ingested")
    assert con.merged_markdown is not None
    assert con.parts_count == 2
    assert con.images_unique == 1
    assert con.images_deduplicated == 1

    # Also test consolidate_directory on extracted folder
    raw_dir = tmp_path / "extracted_colab"
    extract_zip_safe(colab_zip, raw_dir)
    con2 = consolidate_directory(raw_dir, tmp_path / "ingested_dir")
    assert con2.parts_count == 2
    assert con2.images_unique == 1


def test_backend_factory_and_registry() -> None:
    from mineru_md.extract import (
        BACKEND_REGISTRY,
        ModalExtractionBackend,
        get_backend_names,
        resolve_backend_spec,
    )

    assert set(get_backend_names()) == {"cloud", "local", "colab", "modal"}
    assert BACKEND_REGISTRY["modal"].supports_batch is True
    assert BACKEND_REGISTRY["colab"].supports_batch is True
    assert BACKEND_REGISTRY["cloud"].supports_batch is False
    assert resolve_backend_spec("serverless").name == "modal"

    assert isinstance(get_backend("cloud"), CloudExtractionBackend)
    assert isinstance(get_backend("local"), LocalExtractionBackend)
    assert isinstance(get_backend("colab"), ColabExtractionBackend)
    assert isinstance(get_backend("modal"), ModalExtractionBackend)
    with pytest.raises(ValueError, match="Unknown extraction backend"):
        get_backend("nonexistent")


# --------------------------------------------------------------------------- #
# Stage 1 P1/P2 Regression Tests (CLI Helper, Consolidator, Cloud, Local)
# --------------------------------------------------------------------------- #
def test_build_mineru_cli_command_unified() -> None:
    from mineru_md.extract import build_mineru_cli_command

    kit_cmd = build_mineru_cli_command(
        "mineru-kit", "/bin/mineru-kit", "a.pdf", "out.zip", tier="advanced", output_format="zip"
    )
    assert kit_cmd == ["/bin/mineru-kit", "parse", "a.pdf", "-o", "out.zip", "--tier", "advanced", "--format", "zip"]

    legacy_cmd = build_mineru_cli_command(
        "mineru", "/bin/mineru", "a.pdf", "out_dir", language="en", ocr=True, enable_formula=False
    )
    assert legacy_cmd == ["/bin/mineru", "-p", "a.pdf", "-o", "out_dir", "-l", "en", "-m", "ocr", "--formula", "false"]


def test_consolidator_handles_spaces_parens_brackets_and_stale_overwrite(tmp_path: Path) -> None:
    p1 = tmp_path / "p1"
    (p1 / "images").mkdir(parents=True)
    (p1 / "images" / "fig 1 (a).png").write_bytes(b"IMG_SPACES_V1")
    (p1 / "images" / "plot[1].png").write_bytes(b"IMG_BRACKETS_V1")
    (p1 / "full.md").write_text(
        "![Spaced](<images/fig 1 (a).png>)\n\n![Bracket](missing_sub/plot[1].png)\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    res1 = consolidate_parts(
        [(1, p1)],
        out_dir,
        opts=ConsolidateOptions(output_stem="doc", legacy_img_names=True),
    )
    assert res1.missing_images == []
    assert res1.images_unique == 2
    assert (res1.images_dir / "p001_fig 1 (a).png").read_bytes() == b"IMG_SPACES_V1"
    assert (res1.images_dir / "p001_plot[1].png").read_bytes() == b"IMG_BRACKETS_V1"

    # Re-run with updated image bytes into same out_dir: stale image MUST be overwritten!
    (p1 / "images" / "plot[1].png").write_bytes(b"IMG_BRACKETS_V2_NEW")
    consolidate_parts(
        [(1, p1)],
        out_dir,
        opts=ConsolidateOptions(output_stem="doc", legacy_img_names=True),
    )
    assert (res1.images_dir / "p001_plot[1].png").read_bytes() == b"IMG_BRACKETS_V2_NEW"


def test_extract_zip_safe_rejects_windows_drive_relative(tmp_path: Path) -> None:
    evil_zip = tmp_path / "drive.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("C:escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        extract_zip_safe(evil_zip, tmp_path / "dest")


def test_cloud_partial_download_failure_still_consolidates_healthy_parts_and_poll_clock(
    tmp_path: Path, make_pdf, make_mineru_zip
) -> None:
    pdf = make_pdf("partial_dl.pdf", num_pages=2)
    now = {"t": 0.0}

    def fake_clock() -> float:
        return now["t"]

    def fake_sleep(dt: float) -> None:
        now["t"] += dt

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/file-urls/batch"):
            body = json.loads(request.content.decode("utf-8"))
            dids = [f["data_id"] for f in body["files"]]
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "batch_id": "b_dl",
                        "file_urls": [f"https://oss.test/up/{d}" for d in dids],
                    },
                },
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if request.method == "GET" and "/extract-results/batch/" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "extract_result": [
                            {"data_id": "part_001", "state": "done", "full_zip_url": "https://cdn.test/part_001.zip"},
                            {"data_id": "part_002", "state": "done", "full_zip_url": "https://cdn.test/part_002.zip"},
                        ]
                    },
                },
            )
        if request.method == "GET" and "part_001.zip" in url:
            return httpx.Response(200, content=make_mineru_zip("# Healthy Part 1\n"))
        if request.method == "GET" and "part_002.zip" in url:
            return httpx.Response(200, content=b"NOT_A_VALID_ZIP_CORRUPT")
        return httpx.Response(404)

    with MinerUCloudClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
        clock=fake_clock,
    ) as client:
        backend = CloudExtractionBackend(client=client)
        out_dir = tmp_path / "partial_out"
        res = backend.extract(
            pdf,
            out_dir,
            opts=ExtractOptions(pages_per_split=1, max_workers=2, poll_interval=1),
        )
        assert res.metadata["all_succeeded"] is False
        assert res.merged_markdown is not None
        assert "Healthy Part 1" in res.merged_markdown.read_text(encoding="utf-8")
        assert (out_dir / STATE_FILENAME).is_file()
        assert any("part_002" in w for w in res.warnings)


def test_local_backend_wraps_http_and_cli_timeout_errors(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mineru_md.extract import LocalMinerUError

    pdf = make_pdf("err_local.pdf", num_pages=1)

    def raise_connect(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    backend_http = LocalExtractionBackend(transport=httpx.MockTransport(raise_connect))
    with pytest.raises(LocalMinerUError, match="HTTP server request failed"):
        backend_http.extract(
            pdf,
            tmp_path / "http_err",
            opts=ExtractOptions(local_url="http://127.0.0.1:8000"),
        )

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mineru-kit" if name == "mineru-kit" else None)
    monkeypatch.setattr("mineru_md.extract.local.probe_gpu_vram", lambda: None)
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd, 10)),
    )
    backend_cli = LocalExtractionBackend()
    with pytest.raises(LocalMinerUError, match="timed out"):
        backend_cli.extract(pdf, tmp_path / "cli_err", opts=ExtractOptions(timeout=10))


# --------------------------------------------------------------------------- #
# Wave 2 Core Config Precedence, Data-Driven .env, Doctor & Logging Tests
# --------------------------------------------------------------------------- #
def test_config_loads_all_provider_preset_env_vars_from_dotenv(tmp_path: Path) -> None:
    """Verify data-driven PROVIDER_PRESETS env loading from `.env` (GOOGLE_API_KEY, *_MODEL, *_BASE_URL)."""
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "GOOGLE_API_KEY=google-secret-from-dotenv",
                "DEEPSEEK_API_KEY=ds-secret-from-dotenv",
                "DEEPSEEK_MODEL=deepseek-chat",
                "DEEPSEEK_BASE_URL=https://custom.deepseek.test/v1/",
                "GEMINI_MODEL=gemini-4-custom",
                "GEMINI_LITE_MODEL=gemini-3.1-flash-lite-custom",
                "GEMINI_BASE_URL=https://gemini.proxy.test/v1beta/openai/",
                "QWEN_MODEL=qwen3.8-custom",
                "DASHSCOPE_BASE_URL=https://dash.proxy.test/v1",
                "GLM_MODEL=glm-5.3-custom",
                "ZHIPU_BASE_URL=https://zhipu.proxy.test/v4",
                "MODAL_TIER=advanced",
                "MODAL_PAGES_PER_SPLIT=15",
                "MODAL_MAX_PARALLEL=2",
                "MODAL_FUNCTION_NAME=custom_fn",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    toml_path = tmp_path / "mineru-md.toml"
    toml_path.write_text(
        '[llm]\nmodel = "toml-fallback-model"\n[modal]\ntier = "basic"\npages_per_split = 50\n',
        encoding="utf-8",
    )

    cfg = AppConfig.load(config_file=toml_path, env={}, load_dotenv_files=True, cwd=tmp_path)

    # GOOGLE_API_KEY resolves for both gemini and gemini-lite
    assert cfg.resolve_llm_api_key("gemini") == "google-secret-from-dotenv"
    assert cfg.resolve_llm_api_key("gemini-lite") == "google-secret-from-dotenv"
    assert cfg.llm.gemini_api_key == "google-secret-from-dotenv"

    # Provider-specific *_MODEL and *_BASE_URL override TOML defaults
    ds_key, ds_url, ds_model = cfg.resolve_llm_endpoint("deepseek")
    assert ds_key == "ds-secret-from-dotenv"
    assert ds_url == "https://custom.deepseek.test/v1"
    assert ds_model == "deepseek-chat"

    _, gem_url, gem_model = cfg.resolve_llm_endpoint("gemini")
    assert gem_url == "https://gemini.proxy.test/v1beta/openai"
    assert gem_model == "gemini-4-custom"

    _, lite_url, lite_model = cfg.resolve_llm_endpoint("gemini-lite")
    assert lite_url == "https://gemini.proxy.test/v1beta/openai"
    assert lite_model == "gemini-3.1-flash-lite-custom"

    _, qwen_url, qwen_model = cfg.resolve_llm_endpoint("qwen")
    assert qwen_url == "https://dash.proxy.test/v1"
    assert qwen_model == "qwen3.8-custom"

    _, glm_url, glm_model = cfg.resolve_llm_endpoint("glm")
    assert glm_url == "https://zhipu.proxy.test/v4"
    assert glm_model == "glm-5.3-custom"

    # Modal env > toml
    assert cfg.modal.tier == "advanced"
    assert cfg.modal.pages_per_split == 15
    assert cfg.modal.max_parallel == 2
    assert cfg.modal.function_name == "custom_fn"

    # CLI override > provider-specific env
    cfg_cli = AppConfig.load(
        config_file=toml_path,
        cli_overrides={"model": "cli-forced-model", "llm_base_url": "https://cli.test/v1"},
        env={},
        load_dotenv_files=True,
        cwd=tmp_path,
    )
    _, cli_url, cli_model = cfg_cli.resolve_llm_endpoint("deepseek")
    assert cli_url == "https://cli.test/v1"
    assert cli_model == "cli-forced-model"

    # Secret redaction covers provider_api_keys dict too
    dumped = json.dumps(cfg.to_dict(redact_secrets=True))
    assert "google-secret-from-dotenv" not in dumped
    assert "ds-secret-from-dotenv" not in dumped


def test_host_dotenv_isolated_by_conftest(tmp_path: Path) -> None:
    """Autouse fixture in conftest.py must prevent loading repo-root `.env`."""
    cfg = AppConfig.load(env={}, load_dotenv_files=True, cwd=tmp_path)
    assert cfg.env_files == []


def test_doctor_metadata_deps_modal_hints_network_and_katex_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mineru_md import doctor as doc_mod

    # CORE_DEPENDENCIES populated dynamically from metadata / fallback
    dep_names = {pkg.lower() for pkg, _ in doc_mod.CORE_DEPENDENCIES}
    assert {"httpx", "pypdf", "pillow", "rich"}.issubset(dep_names)

    monkeypatch.setattr(
        "mineru_md.doctor.probe_gpu_vram",
        lambda: {"name": "GTX 1660 SUPER", "vram_mib": 6144, "vram_gb": 6.0, "driver_version": "550.0"},
    )
    monkeypatch.setattr("mineru_md.doctor.discover_js_runtime", lambda preferred=None: {"kind": "bun", "version": "1.2.0", "path": "/bin/bun"})
    monkeypatch.setattr("mineru_md.doctor.is_katex_installed", lambda cache_dir=None: False)

    install_calls = []

    def _fake_install(katex_dir=None, js_runtime=None, preferred_runtime=None):
        install_calls.append(katex_dir)
        monkeypatch.setattr("mineru_md.doctor.is_katex_installed", lambda cache_dir=None: True)
        return True, "installed"

    monkeypatch.setattr("mineru_md.doctor.install_katex_cache", _fake_install)
    monkeypatch.setattr("mineru_md.doctor.shutil.which", lambda name: None)

    probed_urls: List[str] = []

    class _FakeHttpClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def head(self, url: str):
            probed_urls.append(url)
            return httpx.Response(200)

    monkeypatch.setattr("mineru_md.doctor.httpx.Client", _FakeHttpClient)

    cfg = AppConfig.load(
        env={"DEEPSEEK_API_KEY": "ds-k", "MINERU_API_KEY": "mn-k", "LLM_PROVIDER": "gemini"},
        load_dotenv_files=False,
        cwd=tmp_path,
    )
    rep = run_doctor(check_network=True, install_katex=True, config=cfg)
    assert rep.ok is True
    assert len(install_calls) == 1
    by_name = {c.name: c for c in rep.checks}
    assert "--backend modal" in (by_name["gpu-vram"].suggestion or "")
    assert "Modal L4" in by_name["local-mineru"].summary
    assert by_name["katex-cache"].status == "ok"
    assert by_name["network"].status == "ok"
    assert any("generativelanguage.googleapis.com" in u for u in probed_urls)


def test_dead_make_progress_removed() -> None:
    import mineru_md.logging_utils as lu

    assert not hasattr(lu, "make_progress")


# --------------------------------------------------------------------------- #
# Layout JSON Preservation & Deterministic PDF Crop Helper
# --------------------------------------------------------------------------- #
def test_consolidator_preserves_layout_json_and_skips_malformed(tmp_path: Path) -> None:
    # 1) Directory consolidation with natural part order, content_list + middle JSON, and malformed JSON
    src_dir = tmp_path / "layout_src"
    p1 = src_dir / "part_1"
    p2 = src_dir / "part_2"
    p10 = src_dir / "part_10"
    for p in (p1, p2, p10):
        p.mkdir(parents=True)

    (p1 / "full.md").write_text("# Part 1\n", encoding="utf-8")
    (p1 / "doc_content_list.json").write_text(
        json.dumps([{"type": "image", "bbox": [100, 200, 500, 600], "page_idx": 0}]),
        encoding="utf-8",
    )
    (p1 / "doc_middle.json").write_text(
        json.dumps({"pdf_info": [{"page_idx": 0}]}),
        encoding="utf-8",
    )

    (p2 / "full.md").write_text("# Part 2\n", encoding="utf-8")
    (p2 / "broken_content_list.json").write_text("{not valid json", encoding="utf-8")

    (p10 / "full.md").write_text("# Part 10\n", encoding="utf-8")
    (p10 / "nested").mkdir()
    (p10 / "nested" / "ch_content_list_v2.json").write_text(
        json.dumps([{"type": "table", "bbox": [50, 100, 950, 800], "page_idx": 1}]),
        encoding="utf-8",
    )

    out_dir = tmp_path / "layout_out"
    res = consolidate_directory(
        src_dir,
        out_dir,
        opts=ConsolidateOptions(merge=True, output_stem="chapter_01"),
    )
    assert res.parts_count == 3
    assert res.layout_json == out_dir / "chapter_01.layout.json"
    assert res.layout_json.is_file()

    payload = json.loads(res.layout_json.read_text(encoding="utf-8"))
    assert "parts" in payload
    assert len(payload["parts"]) == 3
    assert [(e["part_index"], e["source_file"]) for e in payload["parts"]] == [
        (1, "doc_content_list.json"),
        (1, "doc_middle.json"),
        (3, "nested/ch_content_list_v2.json"),
    ]
    assert payload["parts"][0]["items"] == [
        {"type": "image", "bbox": [100, 200, 500, 600], "page_idx": 0}
    ]
    assert payload["parts"][1]["items"] == [{"pdf_info": [{"page_idx": 0}]}]
    assert payload["parts"][2]["items"] == [
        {"type": "table", "bbox": [50, 100, 950, 800], "page_idx": 1}
    ]

    # 2) ZIP ingestion (ingest_colab_output) preserves layout JSON too
    zpath = tmp_path / "chapter_02.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("p0001_0064/full.md", "# Chapter 2\n")
        zf.writestr(
            "p0001_0064/content_list.json",
            json.dumps([{"type": "text", "text": "hello", "bbox": [10, 20, 300, 400]}]),
        )
    zip_out = tmp_path / "zip_layout_out"
    res_zip = ingest_colab_output(zpath, zip_out)
    assert res_zip.layout_json == zip_out / "chapter_02.layout.json"
    assert res_zip.layout_json.is_file()
    zip_payload = json.loads(res_zip.layout_json.read_text(encoding="utf-8"))
    assert len(zip_payload["parts"]) == 1
    assert zip_payload["parts"][0]["source_file"] == "content_list.json"

    # 3) Missing layout JSON leaves layout_json=None and does not create a file
    plain_dir = tmp_path / "plain_src"
    (plain_dir / "part_1").mkdir(parents=True)
    (plain_dir / "part_1" / "full.md").write_text("# Plain\n", encoding="utf-8")
    plain_out = tmp_path / "plain_out"
    res_plain = consolidate_directory(plain_dir, plain_out, opts=ConsolidateOptions(output_stem="plain"))
    assert res_plain.layout_json is None
    assert not (plain_out / "plain.layout.json").exists()


def test_crop_pdf_region_missing_pypdfium2_and_crop_modes(
    tmp_path: Path, make_pdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    import sys
    import types
    from PIL import Image
    from mineru_md.cli.extract_cmds import cmd_crop_pdf
    from mineru_md.extract.pdf_ops import crop_pdf_region

    pdf = make_pdf("figures.pdf", num_pages=2)

    # 1) Missing pypdfium2 raises exact actionable RuntimeError
    monkeypatch.setitem(sys.modules, "pypdfium2", None)  # type: ignore[arg-type]
    with pytest.raises(
        RuntimeError,
        match=r"pypdfium2 is required for crop-pdf\. Install with: uv sync --extra crop",
    ):
        crop_pdf_region(pdf, 1, (0.0, 0.0, 1.0, 1.0), tmp_path / "missing.png")

    # 2) Mock pypdfium2 returning a 400x200 image with 4 distinct colored quadrants
    quad_img = Image.new("RGB", (400, 200), color=(0, 0, 0))
    for x in range(400):
        for y in range(200):
            if x < 200 and y < 100:
                quad_img.putpixel((x, y), (255, 0, 0))  # Top-Left: Red
            elif x >= 200 and y < 100:
                quad_img.putpixel((x, y), (0, 255, 0))  # Top-Right: Green
            elif x < 200 and y >= 100:
                quad_img.putpixel((x, y), (0, 0, 255))  # Bottom-Left: Blue
            else:
                quad_img.putpixel((x, y), (255, 255, 0))  # Bottom-Right: Yellow

    seen_scales: List[float] = []

    class _FakeBitmap:
        def to_pil(self) -> Image.Image:
            return quad_img.copy()

        def close(self) -> None:
            pass

    class _FakePage:
        def render(self, *, scale: float = 1.0) -> _FakeBitmap:
            seen_scales.append(scale)
            return _FakeBitmap()

        def close(self) -> None:
            pass

    class _FakeDoc:
        def __init__(self, _path: str) -> None:
            self._pages = [_FakePage(), _FakePage()]

        def __len__(self) -> int:
            return len(self._pages)

        def __getitem__(self, idx: int) -> _FakePage:
            return self._pages[idx]

        def close(self) -> None:
            pass

    fake_pdfium = types.ModuleType("pypdfium2")
    fake_pdfium.PdfDocument = _FakeDoc  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pypdfium2", fake_pdfium)

    # Auto-detected [0..1] normalized bbox -> Top-Right quadrant (Green) as PNG
    out_png = crop_pdf_region(pdf, 1, (0.5, 0.0, 1.0, 0.5), tmp_path / "tr.png", dpi=250)
    assert out_png.is_file()
    with Image.open(out_png) as im:
        assert im.size == (200, 100)
        assert im.getpixel((50, 50)) == (0, 255, 0)
    assert seen_scales[-1] == pytest.approx(250.0 / 72.0)

    # Explicit normalized=True MinerU [0..1000] bbox -> Bottom-Left quadrant (Blue) as WebP
    out_webp = crop_pdf_region(
        pdf, 2, (0, 500, 500, 1000), tmp_path / "bl.webp", dpi=144, normalized=True
    )
    assert out_webp.is_file()
    with Image.open(out_webp) as im:
        assert im.size == (200, 100)
        r, g, b = im.convert("RGB").getpixel((50, 50))
        assert b > 200 and r < 40 and g < 40
    assert seen_scales[-1] == pytest.approx(2.0)

    # Pixel coordinates (normalized=False, > 1.0) -> Bottom-Right quadrant (Yellow)
    out_px = crop_pdf_region(pdf, 1, (200, 100, 400, 200), tmp_path / "br.png")
    with Image.open(out_px) as im:
        assert im.size == (200, 100)
        assert im.getpixel((50, 50)) == (255, 255, 0)

    # CLI handler cmd_crop_pdf with comma-separated MinerU bbox & json_report
    cli_out = tmp_path / "cli_crop.png"
    cli_report = tmp_path / "cli_crop_report.json"
    rc = cmd_crop_pdf(
        argparse.Namespace(
            pdf=str(pdf),
            page=1,
            bbox="0,0,500,500",
            output=str(cli_out),
            dpi=250,
            normalized=True,
            json_report=str(cli_report),
        )
    )
    assert rc == 0
    assert cli_out.is_file()
    with Image.open(cli_out) as im:
        assert im.size == (200, 100)
        assert im.getpixel((50, 50)) == (255, 0, 0)
    rep = json.loads(cli_report.read_text(encoding="utf-8"))
    assert rep["page"] == 1
    assert rep["bbox"] == [0.0, 0.0, 500.0, 500.0]
    assert rep["normalized"] is True

    # Invalid page & inverted bbox raise cleanly
    with pytest.raises(InvalidPageRangeError):
        crop_pdf_region(pdf, 5, (0.0, 0.0, 1.0, 1.0), tmp_path / "oob.png")
    with pytest.raises(ValueError, match="Invalid bbox"):
        crop_pdf_region(pdf, 1, (0.8, 0.0, 0.2, 1.0), tmp_path / "inv.png")

