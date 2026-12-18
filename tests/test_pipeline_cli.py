"""Integration and unit tests for the unified CLI, legacy mineru_tool.py wrapper, and end-to-end pipeline."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path
from typing import Tuple

import pytest
from PIL import Image

from pypdf import PdfWriter

from mineru_md.cli import build_parser, main
from mineru_md.config import VALID_BACKENDS, AppConfig
from mineru_md.extract import (
    BookManifest,
    ChapterSpec,
    ColabAuthStatus,
    ColabRemoteResult,
    ConsolidateResult,
    ModalAuthStatus,
    ModalRemoteResult,
    ModalRunnerError,
)
from mineru_md.html import (
    KaTeXBatchRenderer,
    check_js_syntax,
    get_katex_cache_dir,
    is_katex_installed,
    resolve_js_runtime,
)
from mineru_md.pipeline import (
    PIPELINE_STAGES,
    BookPipelineOptions,
    ChapterPipelineOutcome,
    PipelineOptions,
    _find_existing_chapter_input,
    build_book_index_html,
    run_book_pipeline,
    run_pipeline,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_legacy_mineru_tool():
    spec = importlib.util.spec_from_file_location("mineru_tool", _REPO_ROOT / "mineru_tool.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_png(path: Path, size: Tuple[int, int] = (480, 320), color: Tuple[int, int, int] = (40, 110, 190)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    # Draw high-contrast stripe so grayscale_std > blank threshold
    for x in range(0, size[0], 4):
        for y in range(0, size[1], 4):
            img.putpixel((x, y), (235, 240, 245))
    img.save(path, format="PNG")
    return path


def _create_synthetic_textbook_fixture(root: Path) -> Tuple[Path, Path]:
    """Create a synthetic raw Vietnamese textbook chapter with image, math, HTML table, example & exercise."""
    img_path = _make_png(root / "images" / "fig_1_1.png", size=(520, 320))
    md_path = root / "chapter_01_raw.vi.md"
    md_content = (
        "# Chương 1: Giới thiệu thiết kế mạch CMOS\n\n"
        "Mạch tích hợp CMOS sử dụng cả transistor NMOS và PMOS để đạt công suất tĩnh cực thấp. "
        "Điện áp nguồn chuẩn là $V_{DD} = 1.2\\text{ V}$ với dòng rò nhỏ hơn $10\\text{ nA}$.\n\n"
        "# 1.1 Cổng đảo CMOS\n\n"
        "Cổng đảo (inverter) là phần tử cơ bản nhất trong thiết kế VLSI. "
        "Phương trình dòng bão hòa được viết như sau:\n\n"
        "$$\n"
        "\\begin{aligned}\n"
        "I_{ds} &= \\frac{\\beta}{2} (V_{gs} - V_t)^2 \\tag{1.1}\n"
        "\\end{aligned}\n"
        "$$\n\n"
        "![](images/fig_1_1.png)\n\n"
        "Hình 1.1: Sơ đồ nguyên lý cổng đảo CMOS cơ bản.\n\n"
        "Bảng 1.1: So sánh đặc tính NMOS và PMOS\n\n"
        "<table>\n"
        "  <tr><th>Tham số</th><th>NMOS</th><th>PMOS</th></tr>\n"
        "  <tr><td>Hạt dẫn</td><td>Electron</td><td>Lỗ trống</td></tr>\n"
        "  <tr><td>Độ linh động</td><td>Cao ($\\mu_n$)</td><td>Thấp hơn ($\\mu_p$)</td></tr>\n"
        "</table>\n\n"
        "Ví dụ 1.1: Tính hệ số $\\beta$ khi $W/L = 4$. Thay số ta thu được $\\beta = 4 k'$.\n\n"
        "```systemverilog\n"
        "module inv (input logic a, output logic y);\n"
        "  assign y = ~a;\n"
        "endmodule\n"
        "```\n\n"
        "# 1.2 Bài tập\n\n"
        "1.1 Vẽ đặc tuyến truyền đạt DC của cổng đảo CMOS.\n\n"
        "1.2 Tính công suất động $P = \\alpha C V_{DD}^2 f$ khi $f = 1\\text{ GHz}$.\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    return md_path, img_path


def _has_js_and_katex() -> bool:
    try:
        resolve_js_runtime()
    except Exception:
        return False
    if not is_katex_installed():
        return False
    katex_root = get_katex_cache_dir() / "node_modules" / "katex"
    for rel in ("dist/katex.mjs", "dist/katex.min.js", "dist/katex.js"):
        cand = katex_root / rel
        if cand.is_file():
            try:
                with open(cand, "rb") as f:
                    f.read(16)
                return True
            except OSError:
                return False
    return False


# ---------------------------------------------------------------------------
# 1. Parser & Legacy CLI tests
# ---------------------------------------------------------------------------

def test_build_parser_all_subcommands_and_flags():
    parser = build_parser()

    # doctor
    ns = parser.parse_args(["doctor", "--check-network", "--install-katex", "--json-report", "doc.json"])
    assert ns.command == "doctor"
    assert ns.check_network is True
    assert ns.install_katex is True
    assert ns.json_report == "doc.json"

    # convert
    ns = parser.parse_args([
        "convert", "book.pdf", "--backend", "local", "--pages-per-split", "50",
        "--pages", "1-20", "--by-chapters", "--no-merge", "--model", "vlm",
        "--lang", "en", "--ocr", "--no-formula", "--no-table",
        "--local-mode", "flash", "--local-url", "http://127.0.0.1:8000",
        "--timeout", "900", "--poll-interval", "3", "--workers", "2",
        "--no-resume", "--keep-temp", "--legacy-img-names",
        "--api-key", "k1", "--base-url", "https://mineru.net/api/v4",
    ])
    assert ns.command == "convert"
    assert ns.backend == "local"
    assert ns.merge is False
    assert ns.ocr is True
    assert ns.no_formula is True
    assert ns.no_table is True
    assert ns.legacy_img_names is True

    # split & merge
    ns = parser.parse_args(["split", "a.pdf", "--pages", "1-5", "--by-chapters", "-o", "out"])
    assert ns.command == "split" and ns.by_chapters is True
    ns = parser.parse_args(["merge", "a.pdf", "b.pdf", "-o", "ab.pdf"])
    assert ns.command == "merge" and ns.inputs == ["a.pdf", "b.pdf"]

    # colab generate & ingest
    ns = parser.parse_args(["colab", "generate", "-o", "c.ipynb", "--gpu", "T4", "--tier", "advanced", "--lang", "en"])
    assert ns.command == "colab" and ns.colab_command == "generate" and ns.gpu == "T4" and ns.tier == "advanced"
    ns = parser.parse_args(["colab", "ingest", "out.zip", "-o", "dest", "--no-merge", "--legacy-img-names"])
    assert ns.command == "colab" and ns.colab_command == "ingest" and ns.merge is False

    # translate + legacy aliases
    ns = parser.parse_args([
        "translate", "ch.md", "--provider", "gemini", "--thinking-level", "medium",
        "--domain", "vlsi", "--dry-run", "--openai-key", "sk-old", "--openai-base-url", "https://old.example/v1",
    ])
    assert ns.command == "translate"
    assert ns.provider == "gemini"
    assert ns.thinking_level == "medium"
    assert ns.domain == "vlsi"
    assert ns.dry_run is True
    assert ns.openai_key == "sk-old"
    assert ns.openai_base_url == "https://old.example/v1"

    # clean / fix / polish / audit-images / rename / verify-md / build-html / verify-html / process
    ns = parser.parse_args(["clean", "ch.md", "--wrap-callout", "--head-chars", "8000", "--openai-key", "sk"])
    assert ns.command == "clean" and ns.wrap_callout is True and ns.head_chars == 8000
    ns = parser.parse_args(["fix", "ch.md", "--provider", "qwen", "--no-resume"])
    assert ns.command == "fix" and ns.provider == "qwen"
    ns = parser.parse_args([
        "polish", "ch.md", "--title", "T", "--book", "B", "--authors", "A, B",
        "--chapter", "1", "--source-pages", "1-10", "--tags", "vlsi,cmos",
        "--grid-4", "1x4", "--llm", "--no-frontmatter",
    ])
    assert ns.command == "polish" and ns.grid_4 == "1x4" and ns.llm is True and ns.no_frontmatter is True
    ns = parser.parse_args(["audit-images", "ch.md", "--vault-root", "v", "--apply", "--delete-junk"])
    assert ns.command == "audit-images" and ns.apply is True and ns.delete_junk is True
    ns = parser.parse_args(["rename", "old.md", "new.md", "--vault-root", "v"])
    assert ns.command == "rename" and ns.apply is False
    ns = parser.parse_args(["verify-md", "ch.md", "--source", "raw.md"])
    assert ns.command == "verify-md" and ns.source == "raw.md"
    ns = parser.parse_args(["build-html", "ch.md", "-o", "ch.html", "--theme", "light", "--offline-strict", "--no-auto-katex"])
    assert ns.command == "build-html" and ns.theme == "light" and ns.offline_strict is True
    ns = parser.parse_args(["verify-html", "ch.html", "--md", "ch.md"])
    assert ns.command == "verify-html" and ns.md == "ch.md"
    ns = parser.parse_args(["process", "ch.md", "--no-clean", "--no-fix", "--polish", "--build-html"])
    assert ns.command == "process" and ns.polish is True and ns.build_html is True

    # pipeline
    ns = parser.parse_args([
        "pipeline", "book.pdf", "--from", "convert", "--to", "verify-html",
        "--skip", "translate", "--skip", "audit-images",
        "--from-colab-zip", "colab.zip", "--fail-fast", "--dry-run", "--offline-strict",
    ])
    assert ns.command == "pipeline"
    assert ns.from_stage == "convert"
    assert ns.to_stage == "verify-html"
    assert ns.skip_stages == ["translate", "audit-images"]
    assert ns.from_colab_zip == "colab.zip"
    assert ns.fail_fast is True
    assert ns.dry_run is True


def test_legacy_mineru_tool_wrapper_dry_run_translate(tmp_path: Path):
    mineru_tool = _load_legacy_mineru_tool()
    md_path = tmp_path / "legacy.md"
    md_path.write_text("# Heading\n\nCMOS inverter switches cleanly.\n", encoding="utf-8")
    report = tmp_path / "est.json"

    rc = mineru_tool.main([
        "--no-color",
        "translate",
        str(md_path),
        "--dry-run",
        "--openai-key",
        "sk-legacy-test",
        "--openai-base-url",
        "https://legacy.example.test/v1",
        "--model",
        "gpt-4o-mini",
        "--json-report",
        str(report),
    ])
    assert rc == 0
    assert report.is_file()
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["provider"] == "custom"
    assert data["model"] == "gpt-4o-mini"
    assert data["chunk_count"] >= 1


# ---------------------------------------------------------------------------
# 2. Subcommand integration tests
# ---------------------------------------------------------------------------

def test_cli_doctor_json_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    isolated_cfg = AppConfig.load(
        env={
            "DEEPSEEK_API_KEY": "sk-isolated-test",
            "MINERU_API_KEY": "sk-mineru-isolated",
            "MINERU_KATEX_DIR": str(tmp_path / "katex"),
        },
        load_dotenv_files=False,
    )
    monkeypatch.setattr("mineru_md.cli._load_cfg", lambda args, overrides=None: isolated_cfg)
    monkeypatch.setattr(
        "mineru_md.doctor.discover_js_runtime",
        lambda preferred=None: {"kind": "node", "path": "node", "version": "v22.0.0", "npm_path": None},
    )
    monkeypatch.setattr("mineru_md.doctor.probe_gpu_vram", lambda: None)
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: None)
    monkeypatch.setattr(
        "mineru_md.extract.colab.check_colab_auth",
        lambda bin_path=None, **kw: ColabAuthStatus(installed=False, logged_in=False),
    )
    monkeypatch.setattr("mineru_md.doctor.shutil.which", lambda name: None)

    report_path = tmp_path / "doctor.json"
    rc = main(["--no-color", "doctor", "--json-report", str(report_path)])
    assert rc == 0
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert isinstance(data["checks"], list) and len(data["checks"]) >= 5
    raw_txt = report_path.read_text(encoding="utf-8")
    assert "sk-isolated-test" not in raw_txt
    assert "sk-mineru-isolated" not in raw_txt


def test_cli_colab_generate_and_ingest(tmp_path: Path):
    nb_path = tmp_path / "mineru_t4.ipynb"
    rc = main([
        "--no-color",
        "colab",
        "generate",
        "-o",
        str(nb_path),
        "--gpu",
        "T4",
        "--tier",
        "flash",
        "--lang",
        "en",
    ])
    assert rc == 0
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "T4"

    # Build a synthetic Colab ZIP and test colab ingest
    img_src = _make_png(tmp_path / "src_img.png")
    zip_path = tmp_path / "colab_out.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("part_001/part_001.md", "# Chapter 1\n\n![](images/a.png)\n")
        zf.write(img_src, "part_001/images/a.png")

    ingest_dir = tmp_path / "ingested"
    rc2 = main(["--no-color", "colab", "ingest", str(zip_path), "-o", str(ingest_dir)])
    assert rc2 == 0
    md_files = list(ingest_dir.glob("*.md"))
    assert len(md_files) == 1
    assert (ingest_dir / "images").is_dir()
    assert len(list((ingest_dir / "images").iterdir())) == 1


def test_cli_translate_dry_run_vlsi(tmp_path: Path):
    md_path, _ = _create_synthetic_textbook_fixture(tmp_path)
    report = tmp_path / "translate_dry.json"
    rc = main([
        "--no-color",
        "translate",
        str(md_path),
        "--provider",
        "deepseek",
        "--domain",
        "vlsi",
        "--dry-run",
        "--json-report",
        str(report),
    ])
    assert rc == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["provider"] == "deepseek"
    assert data["chunk_count"] >= 1
    assert data["estimated_cost_usd"] >= 0.0
    # Dry-run must NOT create output .vi.md
    assert not (tmp_path / "chapter_01_raw.vi.vi.md").exists()


def test_cli_polish_audit_rename_and_verify_md(tmp_path: Path):
    md_path, _ = _create_synthetic_textbook_fixture(tmp_path)
    polished_path = tmp_path / "chapter_01.polished.md"
    polish_json = tmp_path / "polish.json"

    rc = main([
        "--no-color",
        "polish",
        str(md_path),
        "-o",
        str(polished_path),
        "--title",
        "Chương 1 - Giới thiệu thiết kế mạch CMOS",
        "--book",
        "CMOS VLSI Design",
        "--authors",
        "Neil Weste, David Harris",
        "--chapter",
        "1",
        "--source-pages",
        "1-42",
        "--tags",
        "vlsi,cmos",
        "--json-report",
        str(polish_json),
    ])
    assert rc == 0
    assert polished_path.is_file()
    text = polished_path.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "cssclasses:" in text
    assert "<table>" not in text
    assert "| Tham số |" in text

    # audit-images (dry-run safe)
    audit_json = tmp_path / "audit.json"
    rc_aud = main(["--no-color", "audit-images", str(polished_path), "--json-report", str(audit_json)])
    assert rc_aud == 0
    aud_data = json.loads(audit_json.read_text(encoding="utf-8"))
    assert aud_data["total_refs"] == 1
    assert aud_data["missing_count"] == 0

    # verify-md must PASS (exit code 0) on polished fixture
    vmd_json = tmp_path / "verify_md.json"
    rc_vmd = main(["--no-color", "verify-md", str(polished_path), "--json-report", str(vmd_json)])
    assert rc_vmd == 0
    assert json.loads(vmd_json.read_text(encoding="utf-8"))["passed"] is True

    # verify-md must FAIL (exit code 1) on broken fixture with missing image & no YAML
    broken_md = tmp_path / "broken.md"
    broken_md.write_text("# H1 One\n\n# H1 Two\n\n![](images/does_not_exist.png)\n", encoding="utf-8")
    rc_bad = main(["--no-color", "verify-md", str(broken_md)])
    assert rc_bad == 1

    # rename: dry-run by default does NOT rename, --apply renames and updates wikilink
    sibling = tmp_path / "index.md"
    sibling.write_text(f"Xem [[{polished_path.stem}]] để biết thêm.\n", encoding="utf-8")
    rc_ren_dry = main([
        "--no-color",
        "rename",
        str(polished_path),
        "Chương 01 - Giới thiệu CMOS.md",
        "--vault-root",
        str(tmp_path),
    ])
    assert rc_ren_dry == 0
    assert polished_path.is_file()

    rc_ren_apply = main([
        "--no-color",
        "rename",
        str(polished_path),
        "Chương 01 - Giới thiệu CMOS.md",
        "--vault-root",
        str(tmp_path),
        "--apply",
    ])
    assert rc_ren_apply == 0
    assert not polished_path.exists()
    assert (tmp_path / "Chương 01 - Giới thiệu CMOS.md").is_file()
    assert "[[Chương 01 - Giới thiệu CMOS]]" in sibling.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Stage 4 & End-to-end pipeline tests
# ---------------------------------------------------------------------------

def test_cli_build_html_and_verify_html(tmp_path: Path):
    if not _has_js_and_katex():
        pytest.skip("JS runtime or external KaTeX cache not installed in this environment")

    md_path, _ = _create_synthetic_textbook_fixture(tmp_path)
    polished_path = tmp_path / "ch01_clean.md"
    assert main([
        "--no-color",
        "polish",
        str(md_path),
        "-o",
        str(polished_path),
        "--title",
        "Chương 1 - CMOS",
        "--chapter",
        "1",
    ]) == 0

    html_path = tmp_path / "ch01_clean.html"
    build_json = tmp_path / "build_html.json"
    rc_b = main([
        "--no-color",
        "build-html",
        str(polished_path),
        "-o",
        str(html_path),
        "--theme",
        "dark",
        "--offline-strict",
        "--no-auto-katex",
        "--json-report",
        str(build_json),
    ])
    assert rc_b == 0
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "<math" in html_text
    assert "fonts.googleapis.com" not in html_text

    vhtml_json = tmp_path / "verify_html.json"
    rc_v = main([
        "--no-color",
        "verify-html",
        str(html_path),
        "--md",
        str(polished_path),
        "--json-report",
        str(vhtml_json),
    ])
    assert rc_v == 0
    assert json.loads(vhtml_json.read_text(encoding="utf-8"))["passed"] is True

    # verify-html must fail (exit code 1) on HTML containing unrendered $$
    bad_html = tmp_path / "bad.html"
    bad_html.write_text("<!DOCTYPE html><html><body><p>Unrendered $$x^2$$</p></body></html>", encoding="utf-8")
    assert main(["--no-color", "verify-html", str(bad_html)]) == 1


def test_pipeline_end_to_end_polish_to_verify_html_and_resume(tmp_path: Path):
    if not _has_js_and_katex():
        pytest.skip("JS runtime or external KaTeX cache not installed in this environment")

    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    md_path, _ = _create_synthetic_textbook_fixture(src_dir)
    report_path = out_dir / "pipeline_report.json"

    rc = main([
        "--no-color",
        "pipeline",
        str(md_path),
        "-o",
        str(out_dir),
        "--from",
        "polish",
        "--to",
        "verify-html",
        "--title",
        "Chương 1 - Giới thiệu CMOS",
        "--book",
        "CMOS VLSI Design",
        "--chapter",
        "1",
        "--offline-strict",
        "--no-auto-katex",
        "--fail-fast",
        "--json-report",
        str(report_path),
    ])
    assert rc == 0
    assert report_path.is_file()
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["ok"] is True
    by_stage = {s["stage"]: s for s in rep["stages"]}
    assert by_stage["convert"]["status"] == "skipped"
    assert by_stage["translate"]["status"] == "skipped"
    assert by_stage["polish"]["status"] == "done"
    assert by_stage["audit-images"]["status"] == "done"
    assert by_stage["verify-md"]["status"] == "done"
    assert by_stage["build-html"]["status"] == "done"
    assert by_stage["verify-html"]["status"] == "done"

    polished_out = Path(rep["artifacts"]["polished_md"])
    html_out = Path(rep["artifacts"]["html"])
    assert polished_out.is_file()
    assert html_out.is_file()
    assert (out_dir / "images" / "fig_1_1.png").is_file()

    # Re-run without --no-resume -> polish and build-html should resume from checkpoint ("cached")
    res2 = run_pipeline(
        PipelineOptions(
            input_path=md_path,
            output_dir=out_dir,
            from_stage="polish",
            to_stage="verify-html",
            offline_strict=True,
            auto_install_katex=False,
        )
    )
    assert res2.ok is True
    smap2 = res2.stage_map()
    assert smap2["polish"].status == "cached"
    assert smap2["build-html"].status == "cached"
    assert smap2["verify-html"].status == "done"


def test_pipeline_dry_run_and_fail_fast(tmp_path: Path):
    md_path, _ = _create_synthetic_textbook_fixture(tmp_path / "src")
    dry_out = tmp_path / "dry_out"
    res = run_pipeline(
        PipelineOptions(
            input_path=md_path,
            output_dir=dry_out,
            from_stage="translate",
            to_stage="verify-html",
            skip_stages=["audit-images"],
            dry_run=True,
        )
    )
    assert res.ok is True
    assert res.dry_run is True
    assert not dry_out.exists()
    smap = res.stage_map()
    assert smap["convert"].status == "skipped"
    assert smap["translate"].status == "dry-run"
    assert smap["audit-images"].status == "skipped"
    assert smap["verify-html"].status == "dry-run"

    # Fail-fast stops before build-html when verify-md fails
    broken_md = tmp_path / "broken_only.md"
    broken_md.write_text("# Title A\n\n# Title B\n\n![](images/missing.png)\n", encoding="utf-8")
    res_ff = run_pipeline(
        PipelineOptions(
            input_path=broken_md,
            output_dir=tmp_path / "ff_out",
            from_stage="verify-md",
            to_stage="verify-html",
            fail_fast=True,
        )
    )
    assert res_ff.ok is False
    assert res_ff.stopped_early is True
    assert res_ff.stage_map()["verify-md"].status == "failed"
    assert res_ff.stage_map()["build-html"].status == "skipped"
    assert res_ff.stage_map()["verify-html"].status == "skipped"


def test_pipeline_stage_validation():
    with pytest.raises(ValueError, match="comes after"):
        run_pipeline(
            PipelineOptions(
                input_path=Path("dummy.md"),
                from_stage="verify-html",
                to_stage="polish",
                dry_run=True,
            )
        )
    assert PIPELINE_STAGES == (
        "convert",
        "translate",
        "polish",
        "audit-images",
        "verify-md",
        "build-html",
        "verify-html",
    )


def test_rich_table_escaping_preserves_bracketed_messages(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from rich.console import Console

    from mineru_md.cli import _render_gate_report
    from mineru_md.pipeline import PipelineResult, StageOutcome, render_pipeline_summary
    from mineru_md.verify import CheckItem, GateReport

    buf = Console(record=True, width=160, no_color=True)
    monkeypatch.setattr("mineru_md.cli.get_console", lambda: buf)

    report = GateReport.from_checks(
        [
            CheckItem(
                name="yaml_frontmatter",
                passed=True,
                severity="error",
                message="Valid YAML frontmatter with `title` and `cssclasses: ['textbook']`.",
            )
        ]
    )
    _render_gate_report("Gate [Ch08]", report)
    rendered_gate = buf.export_text()
    assert "['textbook']" in rendered_gate
    assert "[Ch08]" in rendered_gate

    buf2 = Console(record=True, width=160, no_color=True)
    pres = PipelineResult(
        ok=True,
        dry_run=False,
        output_dir=tmp_path / "[out]",
        stages=[
            StageOutcome(
                stage="build-html",
                status="done",
                message="Built [headings=44, math=461+8]",
            )
        ],
    )
    render_pipeline_summary(pres, console=buf2)
    rendered_pipe = buf2.export_text()
    assert "[headings=44, math=461+8]" in rendered_pipe
    assert "[out]" in rendered_pipe


# ---------------------------------------------------------------------------
# 4. Book planner/splitter/runner, Colab CLI run/status & index.html tests
# ---------------------------------------------------------------------------

def _make_outlined_book_pdf(path: Path) -> Path:
    """Create a synthetic 12-page PDF with Front Matter, 3 Chapters, and Appendix A."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    for _ in range(12):
        writer.add_blank_page(width=612, height=792)
    writer.add_outline_item(title="Front Matter", page_number=0)
    writer.add_outline_item(title="Chapter 1: Digital Abstraction", page_number=1)
    writer.add_outline_item(title="Chapter 2: Combinational Logic", page_number=4)
    writer.add_outline_item(title="Chapter 3: Sequential Logic", page_number=7)
    writer.add_outline_item(title="Appendix A: RISC-V Reference", page_number=10)
    writer.add_metadata({"/Title": "RISC-V Architecture", "/Author": "Sarah Harris & David Harris"})
    with open(path, "wb") as f:
        writer.write(f)
    return path


def test_parser_book_colab_and_convert_remote_flags():
    parser = build_parser()

    ns = parser.parse_args([
        "book", "plan", "book.pdf", "-o", "manifest.json",
        "--book-title", "My Book", "--authors", "Alice, Bob",
        "--chapters", "1-3", "--include-front-matter", "--no-appendix", "--llm-toc",
        "--provider", "deepseek", "--json-report", "plan.json",
    ])
    assert ns.command == "book" and ns.book_command == "plan"
    assert ns.chapters == "1-3" and ns.include_front_matter is True and ns.no_appendix is True and ns.llm_toc is True

    ns = parser.parse_args([
        "book", "split", "book.pdf", "-o", "splits",
        "--manifest", "manifest.json", "--chapters", "1,3", "--no-appendix",
    ])
    assert ns.command == "book" and ns.book_command == "split"
    assert ns.manifest == "manifest.json" and ns.chapters == "1,3" and ns.no_appendix is True

    ns = parser.parse_args([
        "book", "run", "book.pdf", "-o", "out",
        "--chapters", "1-9", "--backend", "colab", "--colab-remote",
        "--gpu", "L4", "--tier", "standard", "--keep-session",
        "--provider", "deepseek", "--workers", "8", "--domain", "vlsi",
        "--from", "convert", "--to", "verify-html", "--skip", "audit-images",
        "--offline-strict", "--dry-run", "--build-index",
    ])
    assert ns.command == "book" and ns.book_command == "run"
    assert ns.backend == "colab" and ns.colab_remote is True and ns.gpu == "L4"
    assert ns.keep_session is True and ns.workers == 8 and ns.build_index is True and ns.dry_run is True

    ns = parser.parse_args([
        "colab", "run", "ch1.pdf", "ch2.pdf", "-o", "out",
        "--gpu", "A100", "--tier", "advanced", "--lang", "en",
        "--session", "book-vm", "--keep-session", "--pages-per-split", "80",
    ])
    assert ns.command == "colab" and ns.colab_command == "run"
    assert ns.inputs == ["ch1.pdf", "ch2.pdf"] and ns.gpu == "A100" and ns.session_name == "book-vm"

    ns = parser.parse_args(["colab", "status", "--json-report", "st.json"])
    assert ns.command == "colab" and ns.colab_command == "status" and ns.json_report == "st.json"

    ns = parser.parse_args([
        "convert", "ch1.pdf", "--backend", "colab", "--remote", "--gpu", "L4", "--tier", "flash",
    ])
    assert ns.command == "convert" and ns.backend == "colab" and ns.remote is True and ns.gpu == "L4"


def test_cli_book_plan_split_and_dry_run(tmp_path: Path):
    book_pdf = _make_outlined_book_pdf(tmp_path / "riscv_book.pdf")
    manifest_path = tmp_path / "book_manifest.json"
    plan_json = tmp_path / "plan_report.json"

    # 1. book plan
    rc_plan = main([
        "--no-color",
        "book",
        "plan",
        str(book_pdf),
        "-o",
        str(manifest_path),
        "--chapters",
        "1-2",
        "--no-appendix",
        "--json-report",
        str(plan_json),
    ])
    assert rc_plan == 0
    assert manifest_path.is_file()
    plan_data = json.loads(plan_json.read_text(encoding="utf-8"))
    assert plan_data["detection_method"] == "outline"
    assert len(plan_data["selected_chapters"]) == 2
    assert [c["number"] for c in plan_data["selected_chapters"]] == ["1", "2"]

    # 2. book split using saved manifest
    split_dir = tmp_path / "splits"
    split_json = tmp_path / "split_report.json"
    rc_split = main([
        "--no-color",
        "book",
        "split",
        str(book_pdf),
        "-o",
        str(split_dir),
        "--manifest",
        str(manifest_path),
        "--chapters",
        "1-2",
        "--no-appendix",
        "--json-report",
        str(split_json),
    ])
    assert rc_split == 0
    split_data = json.loads(split_json.read_text(encoding="utf-8"))
    assert len(split_data["chapters"]) == 2
    for item in split_data["chapters"]:
        assert Path(item["pdf_path"]).is_file()

    # 3. book run --dry-run (must NOT create out_dir)
    dry_out = tmp_path / "dry_book_out"
    dry_json = tmp_path / "book_dry.json"
    rc_dry = main([
        "--no-color",
        "book",
        "run",
        str(book_pdf),
        "-o",
        str(dry_out),
        "--chapters",
        "1-3",
        "--no-appendix",
        "--backend",
        "colab",
        "--colab-remote",
        "--gpu",
        "L4",
        "--tier",
        "standard",
        "--provider",
        "deepseek",
        "--workers",
        "8",
        "--domain",
        "vlsi",
        "--offline-strict",
        "--build-index",
        "--dry-run",
        "--json-report",
        str(dry_json),
    ])
    assert rc_dry == 0
    assert not dry_out.exists()
    dry_data = json.loads(dry_json.read_text(encoding="utf-8"))
    assert dry_data["dry_run"] is True
    assert dry_data["selected_chapters"] == 3
    assert dry_data["index_html_path"] == str(dry_out / "index.html")
    assert all(ch["status"] == "dry-run" for ch in dry_data["chapters"])


def test_cli_colab_status_and_run_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # 1. colab status -> authed (rc=0)
    monkeypatch.setattr(
        "mineru_md.cli.check_colab_auth",
        lambda: ColabAuthStatus(
            installed=True,
            binary_path=Path("C:/venv/Scripts/colab.exe"),
            logged_in=True,
            balance_cu=534.64,
            usage_rate=0.0,
            active_assignments=0,
            raw_message="Current balance: 534.64 compute units",
        ),
    )
    st_json = tmp_path / "colab_status.json"
    assert main(["--no-color", "colab", "status", "--json-report", str(st_json)]) == 0
    st_data = json.loads(st_json.read_text(encoding="utf-8"))
    assert st_data["logged_in"] is True
    assert st_data["balance_cu"] == 534.64

    # 2. colab status -> not logged in (rc=1)
    monkeypatch.setattr(
        "mineru_md.cli.check_colab_auth",
        lambda: ColabAuthStatus(installed=True, logged_in=False, raw_message="401 unauthorized"),
    )
    assert main(["--no-color", "colab", "status"]) == 1

    # 3. colab run (mocked) accepting a directory of PDFs
    pdf_dir = tmp_path / "in_pdfs"
    p1 = _make_outlined_book_pdf(pdf_dir / "ch01.pdf")
    p2 = _make_outlined_book_pdf(pdf_dir / "ch02.pdf")
    out_dir = tmp_path / "colab_out"
    captured = {}

    def _fake_colab_run(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        captured["pdf_paths"] = list(pdf_paths)
        captured["opts"] = opts
        if progress_cb:
            progress_cb(1, len(pdf_paths), "mocked")
        items = []
        for p in pdf_paths:
            d = dest_dir / p.stem
            d.mkdir(parents=True, exist_ok=True)
            md = d / f"{p.stem}.md"
            md.write_text(f"# {p.stem}\n", encoding="utf-8")
            items.append((
                p,
                ConsolidateResult(
                    output_dir=d,
                    markdown_files=[md],
                    merged_markdown=md,
                    images_dir=d / "images",
                    parts_count=1,
                    images_total=2,
                    images_unique=2,
                    images_deduplicated=0,
                ),
            ))
        return ColabRemoteResult(
            session_name=opts.session_name or "mineru-mock",
            gpu=opts.gpu,
            tier=opts.tier,
            session_stopped=not opts.keep_session,
            items=items,
            elapsed_seconds=1.25,
        )

    monkeypatch.setattr("mineru_md.cli.run_mineru_on_colab", _fake_colab_run)
    run_json = tmp_path / "colab_run.json"
    rc_run = main([
        "--no-color",
        "colab",
        "run",
        str(pdf_dir),
        "-o",
        str(out_dir),
        "--gpu",
        "L4",
        "--tier",
        "standard",
        "--lang",
        "en",
        "--session",
        "my-sess",
        "--json-report",
        str(run_json),
    ])
    assert rc_run == 0
    assert captured["pdf_paths"] == [p1.resolve(), p2.resolve()]
    assert captured["opts"].gpu == "L4"
    assert captured["opts"].session_name == "my-sess"
    run_data = json.loads(run_json.read_text(encoding="utf-8"))
    assert run_data["session_stopped"] is True
    assert len(run_data["items"]) == 2


def test_cli_convert_colab_remote_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pdf_path = _make_outlined_book_pdf(tmp_path / "single.pdf")
    out_dir = tmp_path / "conv_out"
    called = {}

    def _fake_remote(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        called["pdfs"] = list(pdf_paths)
        called["gpu"] = opts.gpu
        called["tier"] = opts.tier
        d = dest_dir / pdf_paths[0].stem
        d.mkdir(parents=True, exist_ok=True)
        md = d / f"{pdf_paths[0].stem}.md"
        md.write_text("# Remote Colab Output\n", encoding="utf-8")
        return ColabRemoteResult(
            session_name="conv-sess",
            gpu=opts.gpu,
            tier=opts.tier,
            session_stopped=True,
            items=[(
                pdf_paths[0],
                ConsolidateResult(
                    output_dir=d,
                    markdown_files=[md],
                    merged_markdown=md,
                    images_dir=d / "images",
                    parts_count=1,
                    images_total=0,
                    images_unique=0,
                    images_deduplicated=0,
                ),
            )],
            elapsed_seconds=0.5,
        )

    monkeypatch.setattr("mineru_md.extract.colab.run_mineru_on_colab", _fake_remote)
    rc = main([
        "--no-color",
        "convert",
        str(pdf_path),
        "-o",
        str(out_dir),
        "--backend",
        "colab",
        "--remote",
        "--gpu",
        "T4",
        "--tier",
        "flash",
    ])
    assert rc == 0
    assert called["pdfs"] == [pdf_path.resolve()]
    assert called["gpu"] == "T4"
    assert called["tier"] == "flash"


def test_book_index_html_and_shared_colab_book_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    book_pdf = _make_outlined_book_pdf(tmp_path / "ddca.pdf")
    out_dir = tmp_path / "book_out"
    colab_calls = []

    def _fake_shared_colab(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        colab_calls.append((list(pdf_paths), opts.gpu, opts.tier))
        items = []
        for p in pdf_paths:
            d = dest_dir / p.stem
            d.mkdir(parents=True, exist_ok=True)
            _make_png(d / "images" / "fig_1_1.png", size=(480, 300))
            md = d / f"{p.stem}.md"
            md.write_text(
                f"# {p.stem}\n\n"
                "Giới thiệu ngắn về mạch logic CMOS với $V_{DD} = 1.2\\text{ V}$.\n\n"
                "![](images/fig_1_1.png)\n\n"
                "Hình 1.1: Sơ đồ minh họa.\n",
                encoding="utf-8",
            )
            items.append((
                p,
                ConsolidateResult(
                    output_dir=d,
                    markdown_files=[md],
                    merged_markdown=md,
                    images_dir=d / "images",
                    parts_count=1,
                    images_total=1,
                    images_unique=1,
                    images_deduplicated=0,
                ),
            ))
        return ColabRemoteResult(
            session_name="shared-book-vm",
            gpu=opts.gpu,
            tier=opts.tier,
            session_stopped=True,
            items=items,
            elapsed_seconds=2.0,
        )

    monkeypatch.setattr("mineru_md.pipeline.run_mineru_on_colab", _fake_shared_colab)

    # Run convert -> polish (skipping translate) with shared Colab GPU + --build-index
    res = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=out_dir,
            chapters_spec="1-2",
            include_appendix=False,
            backend="colab",
            colab_remote=True,
            gpu="L4",
            tier="standard",
            from_stage="convert",
            to_stage="polish",
            skip_stages=["translate"],
            offline_strict=True,
            build_index=True,
        )
    )
    assert res.ok is True
    # Shared Colab GPU called ONCE for both chapters
    assert len(colab_calls) == 1
    assert len(colab_calls[0][0]) == 2
    assert res.colab_session_name == "shared-book-vm"
    assert res.colab_session_stopped is True
    assert res.index_html_path is not None and res.index_html_path.is_file()
    assert (out_dir / "book_manifest.json").is_file()

    # Now test standalone build_book_index_html with real HTML links
    ch1 = res.chapters[0].chapter
    ch2 = res.chapters[1].chapter
    h1 = out_dir / "chapters" / ch1.slug / ch1.html_filename
    h2 = out_dir / "chapters" / ch2.slug / ch2.html_filename
    h1.parent.mkdir(parents=True, exist_ok=True)
    h2.parent.mkdir(parents=True, exist_ok=True)
    h1.write_text("<!DOCTYPE html><html><body>Ch1</body></html>", encoding="utf-8")
    h2.write_text("<!DOCTYPE html><html><body>Ch2</body></html>", encoding="utf-8")

    idx = build_book_index_html(
        res.manifest,
        [
            ChapterPipelineOutcome(chapter=ch1, status="done", output_dir=h1.parent, html_path=h1),
            ChapterPipelineOutcome(chapter=ch2, status="done", output_dir=h2.parent, html_path=h2),
        ],
        out_dir,
        theme="dark",
        offline_strict=True,
    )
    idx_text = idx.read_text(encoding="utf-8")
    assert 'data-theme="dark"' in idx_text
    assert "fonts.googleapis.com" not in idx_text
    assert f"chapters/{ch1.slug}/{ch1.html_filename}" in idx_text
    assert f"chapters/{ch2.slug}/{ch2.html_filename}" in idx_text
    assert "RISC-V Architecture" in idx_text


def test_polish_inserts_h1_for_h2_only_chapter_and_passes_md_html_gates(tmp_path: Path):
    """Regression test (#45): H2-only chapter (graphical chapter opener) with --title must get
    `# <title>` after frontmatter so verify-md (single_h1) and verify-html --md (parity_headings) PASS."""
    _make_png(tmp_path / "images" / "fig_1_1.png", size=(480, 300))
    raw_md = tmp_path / "ch01_h2_only.vi.md"
    raw_md.write_text(
        "## 1.1 Kế hoạch tổng thể\n\n"
        "Mạch số biểu diễn thông tin nhị phân với $V_{DD} = 1.0\\text{ V}$.\n\n"
        "```python\n"
        "# This is a code comment, NOT an H1 heading\n"
        "x = 1\n"
        "```\n\n"
        "![](images/fig_1_1.png)\n\n"
        "Hình 1.1: Sơ đồ khối kiến trúc RISC-V.\n\n"
        "## 1.2 Nghệ thuật quản lý độ phức tạp\n\n"
        "Trừu tượng hóa giúp che giấu chi tiết cấp thấp.\n",
        encoding="utf-8",
    )

    polished_md = tmp_path / "ch01_h2_only.polished.md"
    polish_json = tmp_path / "polish_h2.json"
    title = "Chapter 1: From Zero to One (Pages 29-32)"
    rc_pol = main([
        "--no-color",
        "polish",
        str(raw_md),
        "-o",
        str(polished_md),
        "--title",
        title,
        "--book",
        "Digital Design and Computer Architecture: RISC-V Edition",
        "--chapter",
        "1",
        "--source-pages",
        "29-32",
        "--json-report",
        str(polish_json),
    ])
    assert rc_pol == 0
    pol_text = polished_md.read_text(encoding="utf-8")
    assert pol_text.startswith("---\n")
    assert f"\n---\n\n# {title}\n\n## 1.1 " in pol_text
    pol_report = json.loads(polish_json.read_text(encoding="utf-8"))
    assert pol_report["stats"]["headings_normalized"] >= 1

    # Also verify --no-frontmatter with --title inserts `# <title>` at top of body
    polished_nofm = tmp_path / "ch01_nofm.polished.md"
    assert main([
        "--no-color",
        "polish",
        str(raw_md),
        "-o",
        str(polished_nofm),
        "--title",
        title,
        "--no-frontmatter",
    ]) == 0
    assert polished_nofm.read_text(encoding="utf-8").startswith(f"# {title}\n\n## 1.1 ")

    # Gate 1: verify-md must PASS (single_h1 = 1)
    assert main(["--no-color", "verify-md", str(polished_md)]) == 0

    # Stage 4 + Gate 2: build-html -> verify-html --md must PASS (100% heading parity)
    if not _has_js_and_katex():
        pytest.skip("JS runtime or external KaTeX cache not readable in this environment")
    html_out = tmp_path / "ch01_h2_only.html"
    assert main([
        "--no-color",
        "build-html",
        str(polished_md),
        "-o",
        str(html_out),
        "--offline-strict",
        "--no-auto-katex",
    ]) == 0
    assert main(["--no-color", "verify-html", str(html_out), "--md", str(polished_md)]) == 0


# ---------------------------------------------------------------------------
# 5. Regression tests for Wave 1-3 Architecture, Config, Handoff & CLI Fixes
# ---------------------------------------------------------------------------

class _StubKaTeXRenderer(KaTeXBatchRenderer):
    """Deterministic in-memory MathML renderer for offline pipeline tests."""

    def __init__(self) -> None:
        super().__init__(auto_install=False)
        self.calls: int = 0

    def render_batch(self, items):
        self.calls += 1
        out = {}
        for latex, display in items:
            disp = ' display="block"' if display else ""
            out[(latex, bool(display))] = (
                f'<math xmlns="http://www.w3.org/1998/Math/MathML"{disp}>'
                f"<semantics><mrow><mi>x</mi></mrow></semantics></math>"
            )
        return out


def test_config_no_os_environ_mutation_and_key_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "MINERU_TEST_SENTINEL_VAR"
    monkeypatch.delenv(sentinel, raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    (tmp_path / ".env").write_text(
        f"{sentinel}=from-dotenv\n"
        "DEEPSEEK_API_KEY=ds-specific\n"
        "GEMINI_API_KEY=gem-specific\n"
        "LLM_API_KEY=generic-llm-key\n"
        "OPENAI_API_KEY=openai-legacy\n"
        "GEMINI_THINKING_LEVEL=high\n",
        encoding="utf-8",
    )

    import os

    cfg = AppConfig.load(load_dotenv_files=True, cwd=tmp_path)
    # Must NOT mutate global os.environ!
    assert sentinel not in os.environ
    assert "DEEPSEEK_API_KEY" not in os.environ

    # Provider-specific keys win over generic LLM_API_KEY
    assert cfg.resolve_llm_api_key("deepseek") == "ds-specific"
    assert cfg.resolve_llm_api_key("gemini") == "gem-specific"
    assert cfg.resolve_llm_api_key("custom") == "generic-llm-key"

    # DeepSeek NEVER falls back to OPENAI_API_KEY when DEEPSEEK_API_KEY & LLM_API_KEY are unset
    cfg_openai_only = AppConfig.load(
        env={"OPENAI_API_KEY": "sk-openai-only"},
        load_dotenv_files=False,
    )
    assert cfg_openai_only.resolve_llm_api_key("deepseek") == ""
    assert cfg_openai_only.resolve_llm_api_key("custom") == "sk-openai-only"

    # Explicit CLI --api-key overrides provider-specific env keys
    cfg_cli = AppConfig.load(
        env={"GEMINI_API_KEY": "gem-env", "LLM_API_KEY": "generic-env"},
        cli_overrides={"llm_api_key": "cli-override"},
        load_dotenv_files=False,
    )
    assert cfg_cli.resolve_llm_api_key("gemini") == "cli-override"

    # GEMINI_THINKING_LEVEL is scoped strictly to Gemini (never leaks onto DeepSeek)
    assert cfg.resolve_thinking_level("gemini") == "high"
    assert cfg.resolve_thinking_level("gemini-lite") == "high"
    assert cfg.resolve_thinking_level("deepseek") is None
    assert cfg.resolve_thinking_level("qwen") is None

    # Default workers defers to ProviderPreset.default_workers (deepseek=8) when unset
    assert cfg.llm.workers is None
    assert cfg.resolve_llm_workers("deepseek") == 8


def test_appendix_chapter_polish_and_book_run(tmp_path: Path) -> None:
    """Appendix chapters ('A') must not crash Stage 3 polish/frontmatter."""
    book_pdf = _make_outlined_book_pdf(tmp_path / "riscv_app.pdf")
    out_dir = tmp_path / "book_app_out"
    manifest = BookManifest(
        pdf_path=book_pdf,
        book_title="RISC-V Architecture",
        authors=["Sarah Harris", "David Harris"],
        total_pages=12,
        detection_method="outline",
        chapters=[
            ChapterSpec(
                index=1,
                kind="appendix",
                number="A",
                title="RISC-V Reference",
                start_page_1based=11,
                end_page_1based=12,
                page_count=2,
                slug="appA_riscv_reference",
                pdf_filename="appA_riscv_reference.pdf",
                md_filename="appA_riscv_reference.md",
                html_filename="appA_riscv_reference.html",
            )
        ],
    )
    manifest_path = manifest.save(out_dir / "book_manifest.json")
    ch_dir = out_dir / "chapters" / "appA_riscv_reference"
    ch_dir.mkdir(parents=True)
    (ch_dir / "appA_riscv_reference.vi.md").write_text(
        "# Phụ lục A: Tham chiếu RISC-V\n\nNội dung phụ lục về tập lệnh RISC-V.\n",
        encoding="utf-8",
    )

    res = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=None,
            manifest_path=manifest_path,
            output_dir=out_dir,
            from_stage="polish",
            to_stage="verify-md",
            include_appendix=True,
        )
    )
    assert res.ok is True
    assert len(res.chapters) == 1
    assert res.chapters[0].status == "done"
    pol = res.chapters[0].polished_md
    assert pol is not None and pol.is_file()
    pol_txt = pol.read_text(encoding="utf-8")
    assert "phu-luc-a" in pol_txt


def test_renamed_neon_chapter_handoff_and_staleness_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Layer 2 -> Layer 3 handoff: renamed `Chương N - ...md` beats stale `*.vi.md`,
    and manual edits invalidate `.pipeline_state.json` cache automatically."""
    stub_katex = _StubKaTeXRenderer()
    monkeypatch.setattr("mineru_md.pipeline._build_katex_renderer", lambda cfg, kdir, auto: stub_katex)

    ch_dir = tmp_path / "chapters" / "ch01_intro"
    ch_dir.mkdir(parents=True)
    _make_png(ch_dir / "images" / "fig1.png", size=(420, 280))

    raw_md = ch_dir / "ch01_intro.md"
    raw_md.write_text("# Chapter 1: Intro\n\nOriginal English.\n", encoding="utf-8")
    vi_md = ch_dir / "ch01_intro.vi.md"
    vi_md.write_text("# Chương 1: Mở đầu\n\nBản dịch thô chưa polish.\n", encoding="utf-8")
    renamed_md = ch_dir / "Chương 01 - Giới thiệu hệ thống số.md"
    renamed_md.write_text(
        "---\n"
        'title: "Chương 1: Giới thiệu hệ thống số"\n'
        "cssclasses:\n"
        "  - textbook\n"
        "---\n\n"
        "# Chương 1: Giới thiệu hệ thống số\n\n"
        "Phiên bản đã được Neon biên tập với $V_{DD} = 1.0\\ \\mathrm{V}$.\n\n"
        "![Hình 1.1 Sơ đồ|420](images/fig1.png)\n\n"
        "*Hình 1.1: Sơ đồ minh họa*\n",
        encoding="utf-8",
    )

    picked = _find_existing_chapter_input(ch_dir, "ch01_intro", "build-html")
    assert picked == renamed_md

    # First run builds HTML
    res1 = run_pipeline(
        PipelineOptions(
            input_path=renamed_md,
            output_dir=ch_dir,
            from_stage="build-html",
            to_stage="build-html",
            offline_strict=True,
            auto_install_katex=False,
        )
    )
    assert res1.ok is True
    assert res1.stage_map()["build-html"].status == "done"
    assert stub_katex.calls == 1

    # Second run without edits -> cached
    res2 = run_pipeline(
        PipelineOptions(
            input_path=renamed_md,
            output_dir=ch_dir,
            from_stage="build-html",
            to_stage="build-html",
            offline_strict=True,
            auto_install_katex=False,
        )
    )
    assert res2.stage_map()["build-html"].status == "cached"
    assert stub_katex.calls == 1

    # Manual Neon edit -> SHA-256 changes -> cache automatically invalidated & rebuilt!
    renamed_md.write_text(
        renamed_md.read_text(encoding="utf-8") + "\nĐoạn văn mới sau khi biên tập thủ công.\n",
        encoding="utf-8",
    )
    res3 = run_pipeline(
        PipelineOptions(
            input_path=renamed_md,
            output_dir=ch_dir,
            from_stage="build-html",
            to_stage="build-html",
            offline_strict=True,
            auto_install_katex=False,
        )
    )
    assert res3.stage_map()["build-html"].status == "done"
    assert stub_katex.calls == 2
    built_html = Path(res3.artifacts["html"]).read_text(encoding="utf-8")
    assert "biên tập thủ công" in built_html


def test_pipeline_does_not_pollute_obsidian_vault_with_state_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ext_cache = tmp_path / "ext_local_appdata"
    monkeypatch.setenv("LOCALAPPDATA", str(ext_cache))
    monkeypatch.setenv("XDG_CACHE_HOME", str(ext_cache))

    vault = tmp_path / "MyVault"
    (vault / ".obsidian").mkdir(parents=True)
    book_dir = vault / "VLSI"
    md_path, _ = _create_synthetic_textbook_fixture(book_dir)

    res = run_pipeline(
        PipelineOptions(
            input_path=md_path,
            from_stage="polish",
            to_stage="verify-md",
            title="Chương 1: Thiết kế CMOS",
            chapter="1",
        )
    )
    assert res.ok is True
    assert not (book_dir / ".pipeline_state.json").exists()
    assert not (vault / ".pipeline_state.json").exists()
    assert res.state_path is not None and res.state_path.is_file()
    assert ext_cache in res.state_path.parents


def test_book_incremental_build_index_preserves_earlier_chapters_and_js_syntax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_katex = _StubKaTeXRenderer()
    monkeypatch.setattr("mineru_md.pipeline._build_katex_renderer", lambda cfg, kdir, auto: stub_katex)

    book_pdf = _make_outlined_book_pdf(tmp_path / "book.pdf")
    out_dir = tmp_path / "book_inc"
    # Pre-create Chapter 1 already built HTML with Vietnamese H1 title
    ch1_dir = out_dir / "chapters" / "ch01_digital_abstraction"
    ch1_dir.mkdir(parents=True)
    (ch1_dir / "Chương 01 - Trừu tượng hóa số.html").write_text(
        "<!DOCTYPE html><html><head><title>Ch1</title></head>"
        "<body><h1>Chương 1: Trừu tượng hóa số</h1></body></html>",
        encoding="utf-8",
    )
    # Create Chapter 2 polished markdown ready for build-html
    ch2_dir = out_dir / "chapters" / "ch02_combinational_logic"
    ch2_dir.mkdir(parents=True)
    (ch2_dir / "Chương 02 - Mạch tổ hợp.md").write_text(
        "---\ntitle: \"Chương 2: Mạch tổ hợp\"\ncssclasses: [textbook]\n---\n\n"
        "# Chương 2: Mạch tổ hợp\n\nNội dung với $Y = A \\cdot B$.\n",
        encoding="utf-8",
    )

    res = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=out_dir,
            book_title="O'Reilly's \"RISC-V\" Book \\ Vol. 2",
            chapters_spec="2",
            include_appendix=False,
            from_stage="build-html",
            to_stage="build-html",
            offline_strict=True,
            auto_install_katex=False,
            build_index=True,
        )
    )
    assert res.ok is True
    assert res.index_html_path is not None and res.index_html_path.is_file()
    idx_html = res.index_html_path.read_text(encoding="utf-8")
    from urllib.parse import quote

    # Both Chapter 1 (previously built) and Chapter 2 (current run) are preserved with Vietnamese titles!
    assert "Chương 1: Trừu tượng hóa số" in idx_html
    assert "Chương 2: Mạch tổ hợp" in idx_html
    assert f"ch01_digital_abstraction/{quote('Chương 01 - Trừu tượng hóa số.html', safe='')}" in idx_html
    assert f"ch02_combinational_logic/{quote('Chương 02 - Mạch tổ hợp.html', safe='')}" in idx_html

    # Validate inline JS syntax in index.html if a JS runtime is installed
    try:
        rt = resolve_js_runtime()
    except RuntimeError:
        rt = None
    if rt is not None:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(idx_html, "html.parser")
        for script in soup.find_all("script"):
            ok, err = check_js_syntax(script.get_text(), runtime=rt)
            assert ok, f"index.html inline JS syntax error: {err}"


def test_cli_verify_html_offline_strict_and_new_flags(tmp_path: Path) -> None:
    parser = build_parser()
    ns_conv = parser.parse_args(["convert", "a.pdf", "--backend", "colab", "--colab-remote"])
    assert ns_conv.remote is True
    ns_crun = parser.parse_args(["colab", "run", "a.pdf", "-o", "out", "--no-resume"])
    assert ns_crun.no_resume is True
    ns_pipe = parser.parse_args([
        "pipeline", "a.pdf", "--timeout", "900", "--poll-interval", "3",
        "--convert-workers", "2", "--state-dir", "st",
    ])
    assert ns_pipe.timeout == 900 and ns_pipe.poll_interval == 3 and ns_pipe.convert_workers == 2
    assert ns_pipe.state_dir == "st"

    # book split --dry-run using --manifest without positional pdf
    book_pdf = _make_outlined_book_pdf(tmp_path / "b.pdf")
    m_path = tmp_path / "book_manifest.json"
    assert main(["--no-color", "book", "plan", str(book_pdf), "-o", str(m_path)]) == 0
    split_dry_out = tmp_path / "would_split"
    assert main([
        "--no-color", "book", "split", "--manifest", str(m_path),
        "-o", str(split_dry_out), "--chapters", "1-2", "--no-appendix", "--dry-run",
    ]) == 0
    assert not split_dry_out.exists()

    # verify-html --offline-strict rejects external Google Fonts link
    html_with_font = tmp_path / "with_font.html"
    html_with_font.write_text(
        '<!DOCTYPE html><html><head>'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">'
        '</head><body><article><h1 id="t">Title</h1><p>Hello</p></article></body></html>',
        encoding="utf-8",
    )
    assert main(["--no-color", "verify-html", str(html_with_font)]) == 0
    assert main(["--no-color", "verify-html", str(html_with_font), "--offline-strict"]) == 1


def test_book_run_mid_batch_colab_failure_writes_json_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book_pdf = _make_outlined_book_pdf(tmp_path / "fail_book.pdf")
    out_dir = tmp_path / "book_fail_out"
    report_json = tmp_path / "fail_report.json"

    def _boom(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        raise RuntimeError("Simulated Colab GPU crash on chapter 2")

    monkeypatch.setattr("mineru_md.pipeline.run_mineru_on_colab", _boom)

    res = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=out_dir,
            chapters_spec="1-2",
            include_appendix=False,
            backend="colab",
            colab_remote=True,
            from_stage="convert",
            to_stage="polish",
            json_report=report_json,
        )
    )
    assert res.ok is False
    assert report_json.is_file()
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["ok"] is False
    assert len(rep["chapters"]) == 2
    assert all(ch["status"] == "failed" for ch in rep["chapters"])


# ---------------------------------------------------------------------------
# 6. Modal Serverless L4 CLI, Config, Doctor & Book Pipeline wiring tests
# ---------------------------------------------------------------------------

def test_parser_modal_subcommands_and_backend_flags() -> None:
    parser = build_parser()

    assert "modal" in VALID_BACKENDS

    # modal status / deploy / run
    ns_st = parser.parse_args(["modal", "status", "--check-deployed", "--json", "--modal-app", "custom-app"])
    assert ns_st.command == "modal" and ns_st.modal_command == "status"
    assert ns_st.check_deployed is True and ns_st.json_stdout is True and ns_st.modal_app == "custom-app"

    ns_dep = parser.parse_args(["modal", "deploy", "--worker", "modal_app/mineru_worker.py", "--timeout", "600"])
    assert ns_dep.command == "modal" and ns_dep.modal_command == "deploy"
    assert ns_dep.worker == "modal_app/mineru_worker.py" and ns_dep.timeout == 600

    ns_run = parser.parse_args([
        "modal", "run", "ch1.pdf", "ch2.pdf", "-o", "out",
        "--tier", "standard", "--lang", "en", "--pages-per-split", "25",
        "--max-parallel", "3", "--no-resume", "--modal-app", "my-modal-app",
    ])
    assert ns_run.command == "modal" and ns_run.modal_command == "run"
    assert ns_run.inputs == ["ch1.pdf", "ch2.pdf"] and ns_run.max_parallel == 3
    assert ns_run.pages_per_split == 25 and ns_run.no_resume is True and ns_run.modal_app == "my-modal-app"

    # convert / pipeline / book run with --backend modal
    ns_conv = parser.parse_args([
        "convert", "ch1.pdf", "--backend", "modal", "--tier", "standard",
        "--modal-app", "app-x", "--modal-max-parallel", "2",
    ])
    assert ns_conv.backend == "modal" and ns_conv.modal_app == "app-x" and ns_conv.modal_max_parallel == 2

    ns_pipe = parser.parse_args([
        "pipeline", "ch1.pdf", "--backend", "modal", "--tier", "flash",
        "--modal-app", "app-y", "--modal-max-parallel", "4", "--dry-run",
    ])
    assert ns_pipe.backend == "modal" and ns_pipe.modal_app == "app-y" and ns_pipe.modal_max_parallel == 4

    ns_book = parser.parse_args([
        "book", "run", "book.pdf", "-o", "out", "--backend", "modal",
        "--tier", "standard", "--modal-app", "app-z", "--modal-max-parallel", "4", "--dry-run",
    ])
    assert ns_book.backend == "modal" and ns_book.modal_app == "app-z" and ns_book.modal_max_parallel == 4


def test_config_modal_env_loading_no_mutation_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    token_id = "ak-test-modal-id-987654321"
    token_secret = "as-test-modal-secret-123456789"
    for var in (
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "MODAL_APP_NAME",
        "MODAL_FUNCTION_NAME",
        "MODAL_MAX_PARALLEL",
    ):
        monkeypatch.delenv(var, raising=False)

    (tmp_path / ".env").write_text(
        f"MODAL_TOKEN_ID={token_id}\n"
        f"MODAL_TOKEN_SECRET={token_secret}\n"
        "MODAL_APP_NAME=custom-modal-app\n"
        "MODAL_FUNCTION_NAME=custom_parse_fn\n"
        "MODAL_MAX_PARALLEL=3\n"
        "MINERU_BACKEND=modal\n",
        encoding="utf-8",
    )

    cfg = AppConfig.load(load_dotenv_files=True, cwd=tmp_path)
    # Must NOT mutate global os.environ
    assert "MODAL_TOKEN_ID" not in os.environ
    assert "MODAL_TOKEN_SECRET" not in os.environ

    assert cfg.mineru.backend == "modal"
    assert cfg.modal.token_id == token_id
    assert cfg.modal.token_secret == token_secret
    assert cfg.modal.app_name == "custom-modal-app"
    assert cfg.modal.function_name == "custom_parse_fn"
    assert cfg.modal.max_parallel == 3

    # Neither repr() nor redacted to_dict() may leak raw tokens
    assert token_id not in repr(cfg)
    assert token_secret not in repr(cfg)
    dumped = json.dumps(cfg.to_dict(redact_secrets=True))
    assert token_id not in dumped
    assert token_secret not in dumped
    assert cfg.to_dict(redact_secrets=True)["modal"]["app_name"] == "custom-modal-app"


def test_doctor_modal_check_redacts_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mineru_md.doctor import run_doctor

    tok_id = "ak-doctor-secret-id-99999"
    tok_sec = "as-doctor-secret-val-88888"
    cfg = AppConfig.load(
        env={
            "MINERU_BACKEND": "modal",
            "MODAL_TOKEN_ID": tok_id,
            "MODAL_TOKEN_SECRET": tok_sec,
            "DEEPSEEK_API_KEY": "sk-ds-doctor-test",
            "MINERU_KATEX_DIR": str(tmp_path / "katex"),
        },
        load_dotenv_files=False,
    )

    monkeypatch.setattr(
        "mineru_md.doctor.discover_js_runtime",
        lambda preferred=None: {"kind": "node", "path": "node", "version": "v22.0.0", "npm_path": None},
    )
    monkeypatch.setattr("mineru_md.doctor.probe_gpu_vram", lambda: None)
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: None)
    monkeypatch.setattr(
        "mineru_md.extract.colab.check_colab_auth",
        lambda bin_path=None, **kw: ColabAuthStatus(installed=False, logged_in=False),
    )
    monkeypatch.setattr(
        "mineru_md.extract.modal_backend.check_modal_status",
        lambda **kw: ModalAuthStatus(
            sdk_installed=True,
            sdk_version="0.73.1",
            auth_source="env",
            has_token_id=True,
            has_token_secret=True,
            app_name="mineru-pdf-markdown",
            function_name="parse_pdf_part",
        ),
    )

    report = run_doctor(check_network=False, install_katex=False, config=cfg)
    by_name = {c.name: c for c in report.checks}
    assert "modal" in by_name
    assert by_name["modal"].status == "ok"
    assert by_name["modal"].details["sdk_installed"] is True
    assert by_name["modal"].details["auth_source"] == "env"
    assert by_name["api-keys"].details["configured"]["MODAL_TOKEN_ID"] is True
    assert by_name["api-keys"].details["configured"]["MODAL_TOKEN_SECRET"] is True

    serialized = json.dumps(report.to_dict())
    assert tok_id not in serialized
    assert tok_sec not in serialized
    assert "sk-ds-doctor-test" not in serialized


def test_cli_modal_status_deploy_run_and_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tok_id = "ak-cli-no-leak-11111"
    tok_sec = "as-cli-no-leak-22222"
    isolated_cfg = AppConfig.load(
        env={"MODAL_TOKEN_ID": tok_id, "MODAL_TOKEN_SECRET": tok_sec},
        load_dotenv_files=False,
    )
    monkeypatch.setattr("mineru_md.cli._load_cfg", lambda args, overrides=None: isolated_cfg)

    # 1. modal status --check-deployed --json (rc=0, tokens never printed)
    monkeypatch.setattr(
        "mineru_md.cli.check_modal_status",
        lambda **kw: ModalAuthStatus(
            sdk_installed=True,
            sdk_version="0.73.5",
            auth_source="env",
            has_token_id=True,
            has_token_secret=True,
            app_name=kw.get("app_name", "mineru-pdf-markdown"),
            function_name="parse_pdf_part",
            deployed=True if kw.get("check_deployed") else None,
            detail="Deployed Modal function mineru-pdf-markdown/parse_pdf_part is reachable.",
        ),
    )
    rc_st = main(["--no-color", "modal", "status", "--check-deployed", "--json"])
    assert rc_st == 0
    out_txt = capsys.readouterr().out
    assert tok_id not in out_txt and tok_sec not in out_txt
    st_json = json.loads(out_txt)
    assert st_json["sdk_installed"] is True
    assert st_json["authenticated"] is True
    assert st_json["deployed"] is True

    # 2. modal deploy (mocked -> rc=0)
    dep_calls = {}

    def _fake_deploy(worker_path=None, token_id=None, token_secret=None, timeout=900, profile=None):
        dep_calls["worker_path"] = worker_path
        dep_calls["timeout"] = timeout
        dep_calls["profile"] = profile
        return True, "App mineru-pdf-markdown deployed."

    monkeypatch.setattr("mineru_md.cli.deploy_modal_worker", _fake_deploy)
    fake_worker = tmp_path / "worker.py"
    fake_worker.write_text("# dummy", encoding="utf-8")
    assert main(["--no-color", "modal", "deploy", "--worker", str(fake_worker)]) == 0
    assert dep_calls["worker_path"] == fake_worker.resolve()

    # 3. modal run (mocked -> rc=0 + JSON report)
    pdf_dir = tmp_path / "modal_pdfs"
    p1 = _make_outlined_book_pdf(pdf_dir / "ch01.pdf")
    p2 = _make_outlined_book_pdf(pdf_dir / "ch02.pdf")
    out_dir = tmp_path / "modal_out"
    captured = {}

    def _fake_modal_run(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        captured["pdf_paths"] = list(pdf_paths)
        captured["opts"] = opts
        items = []
        for p in pdf_paths:
            d = dest_dir / p.stem
            d.mkdir(parents=True, exist_ok=True)
            md = d / f"{p.stem}.md"
            md.write_text(f"# {p.stem}\n", encoding="utf-8")
            items.append((
                p,
                ConsolidateResult(
                    output_dir=d,
                    markdown_files=[md],
                    merged_markdown=md,
                    images_dir=d / "images",
                    parts_count=1,
                    images_total=1,
                    images_unique=1,
                    images_deduplicated=0,
                ),
            ))
        return ModalRemoteResult(
            app_name=opts.app_name,
            function_name=opts.function_name,
            tier=opts.tier,
            items=items,
            elapsed_seconds=1.1,
        )

    monkeypatch.setattr("mineru_md.cli.run_mineru_on_modal", _fake_modal_run)
    run_report = tmp_path / "modal_run.json"
    rc_run = main([
        "--no-color", "modal", "run", str(pdf_dir), "-o", str(out_dir),
        "--tier", "standard", "--lang", "en", "--pages-per-split", "25",
        "--max-parallel", "3", "--modal-app", "custom-modal", "--json-report", str(run_report),
    ])
    assert rc_run == 0
    assert captured["pdf_paths"] == [p1.resolve(), p2.resolve()]
    assert captured["opts"].max_parallel == 3
    assert captured["opts"].app_name == "custom-modal"
    assert len(json.loads(run_report.read_text(encoding="utf-8"))["items"]) == 2

    # 4. ModalRunnerError caught cleanly by main() -> exit code 1
    def _boom_modal(*args, **kwargs):
        raise ModalRunnerError("Simulated Modal auth failure")

    monkeypatch.setattr("mineru_md.cli.run_mineru_on_modal", _boom_modal)
    assert main(["--no-color", "modal", "run", str(p1), "-o", str(out_dir)]) == 1


def test_book_run_modal_dry_run_parallel_and_partial_salvage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book_pdf = _make_outlined_book_pdf(tmp_path / "ddca_modal.pdf")

    # 1. Dry-run must NOT create output dir or call Modal
    dry_out = tmp_path / "dry_modal_book"
    dry_json = tmp_path / "dry_modal.json"
    rc_dry = main([
        "--no-color", "book", "run", str(book_pdf), "-o", str(dry_out),
        "--chapters", "1-2", "--no-appendix",
        "--backend", "modal", "--tier", "standard",
        "--modal-app", "my-l4-app", "--modal-max-parallel", "4",
        "--dry-run", "--json-report", str(dry_json),
    ])
    assert rc_dry == 0
    assert not dry_out.exists()
    dry_data = json.loads(dry_json.read_text(encoding="utf-8"))
    assert dry_data["dry_run"] is True
    assert "modal (L4/standard, app=my-l4-app, max_parallel=4)" in dry_data["chapters"][0]["message"]

    # 2. Live mocked parallel Modal run across 2 chapters
    live_out = tmp_path / "live_modal_book"
    modal_calls = []

    def _fake_batch_modal(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        modal_calls.append((list(pdf_paths), opts.app_name, opts.max_parallel, opts.tier))
        items = []
        for p in pdf_paths:
            d = dest_dir / p.stem
            d.mkdir(parents=True, exist_ok=True)
            _make_png(d / "images" / "fig_1_1.png", size=(480, 300))
            md = d / f"{p.stem}.md"
            md.write_text(
                f"# {p.stem}\n\n"
                "Giới thiệu mạch logic CMOS với $V_{DD} = 1.2\\text{ V}$.\n\n"
                "![](images/fig_1_1.png)\n\n"
                "Hình 1.1: Sơ đồ minh họa.\n",
                encoding="utf-8",
            )
            items.append((
                p,
                ConsolidateResult(
                    output_dir=d,
                    markdown_files=[md],
                    merged_markdown=md,
                    images_dir=d / "images",
                    parts_count=1,
                    images_total=1,
                    images_unique=1,
                    images_deduplicated=0,
                ),
            ))
        return ModalRemoteResult(
            app_name=opts.app_name,
            function_name=opts.function_name,
            tier=opts.tier,
            items=items,
            elapsed_seconds=1.5,
        )

    monkeypatch.setattr("mineru_md.pipeline.run_mineru_on_modal", _fake_batch_modal)

    res = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=live_out,
            chapters_spec="1-2",
            include_appendix=False,
            backend="modal",
            modal_app="my-l4-app",
            modal_max_parallel=4,
            tier="standard",
            from_stage="convert",
            to_stage="polish",
            skip_stages=["translate"],
        )
    )
    assert res.ok is True
    assert len(modal_calls) == 1
    assert len(modal_calls[0][0]) == 2
    assert modal_calls[0][1] == "my-l4-app"
    assert modal_calls[0][2] == 4
    assert res.modal_app_name == "my-l4-app"
    assert all(ch.status == "done" for ch in res.chapters)

    # 3. Partial mid-batch ModalRunnerError salvages chapter 1 (.done) and writes JSON report
    salvage_out = tmp_path / "salvage_modal_book"
    salvage_report = tmp_path / "salvage_modal.json"

    def _partial_fail_modal(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        p_ok = pdf_paths[0]
        p_bad = pdf_paths[1]
        d_ok = dest_dir / p_ok.stem
        d_ok.mkdir(parents=True, exist_ok=True)
        md_ok = d_ok / f"{p_ok.stem}.md"
        md_ok.write_text("# Chapter 1 Salvaged\n\nNội dung đã lưu.\n", encoding="utf-8")
        (d_ok / ".done").write_text("{}", encoding="utf-8")
        con_ok = ConsolidateResult(
            output_dir=d_ok,
            markdown_files=[md_ok],
            merged_markdown=md_ok,
            images_dir=d_ok / "images",
            parts_count=1,
            images_total=0,
            images_unique=0,
            images_deduplicated=0,
        )
        partial = ModalRemoteResult(
            app_name=opts.app_name,
            function_name=opts.function_name,
            tier=opts.tier,
            items=[(p_ok, con_ok)],
            failed_items=[(p_bad, "RuntimeError: L4 container timeout")],
            elapsed_seconds=2.0,
        )
        raise ModalRunnerError("1/2 failed", partial_result=partial)

    monkeypatch.setattr("mineru_md.pipeline.run_mineru_on_modal", _partial_fail_modal)
    res_partial = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=salvage_out,
            chapters_spec="1-2",
            include_appendix=False,
            backend="modal",
            from_stage="convert",
            to_stage="convert",
            json_report=salvage_report,
        )
    )
    assert res_partial.ok is False
    assert salvage_report.is_file()
    assert res_partial.chapters[0].status == "done"
    assert res_partial.chapters[1].status == "failed"
    assert "L4 container timeout" in res_partial.chapters[1].errors[0]


# ---------------------------------------------------------------------------
# 6. Wave 2 Regression Tests: Config Precedence, verify-html Parity, Vault
#    Checkpoints, book publish, audit-images Contact Sheet, Unified CLI & Full Coverage
# ---------------------------------------------------------------------------


def test_cli_config_precedence_modal_book_convert_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CLI > env > toml > defaults on modal run, book run, convert, and pipeline."""
    toml_path = tmp_path / "mineru-md.toml"
    toml_path.write_text(
        """
[mineru]
ocr = true
enable_formula = false
enable_table = false

[modal]
tier = "advanced"
pages_per_split = 15
max_parallel = 2
function_name = "toml_fn"
""".strip(),
        encoding="utf-8",
    )
    pdf = _make_outlined_book_pdf(tmp_path / "prec.pdf")

    # 1) modal run without --tier/--pages-per-split/--max-parallel inherits toml/env!
    captured_modal = {}

    def _fake_modal_run(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        captured_modal["opts"] = opts
        d = dest_dir / pdf_paths[0].stem
        d.mkdir(parents=True, exist_ok=True)
        md = d / f"{pdf_paths[0].stem}.md"
        md.write_text("# OK\n", encoding="utf-8")
        return ModalRemoteResult(
            app_name=opts.app_name,
            function_name=opts.function_name,
            tier=opts.tier,
            items=[(
                pdf_paths[0],
                ConsolidateResult(
                    output_dir=d,
                    markdown_files=[md],
                    merged_markdown=md,
                    images_dir=d / "images",
                    parts_count=1,
                    images_total=0,
                    images_unique=0,
                    images_deduplicated=0,
                ),
            )],
            elapsed_seconds=0.5,
        )

    monkeypatch.setattr("mineru_md.cli.run_mineru_on_modal", _fake_modal_run)
    rc = main([
        "--no-color", "--config", str(toml_path),
        "modal", "run", str(pdf), "-o", str(tmp_path / "m_out"),
        "--password", "secret123",
    ])
    assert rc == 0
    assert captured_modal["opts"].tier == "advanced"
    assert captured_modal["opts"].pages_per_split == 15
    assert captured_modal["opts"].max_parallel == 2
    assert captured_modal["opts"].function_name == "toml_fn"
    assert captured_modal["opts"].password == "secret123"

    # Explicit CLI overrides win over toml
    rc2 = main([
        "--no-color", "--config", str(toml_path),
        "modal", "run", str(pdf), "-o", str(tmp_path / "m_out2"),
        "--tier", "basic", "--pages-per-split", "10", "--max-parallel", "3",
        "--modal-function", "cli_fn",
    ])
    assert rc2 == 0
    assert captured_modal["opts"].tier == "basic"
    assert captured_modal["opts"].pages_per_split == 10
    assert captured_modal["opts"].max_parallel == 3
    assert captured_modal["opts"].function_name == "cli_fn"

    # 2) book run --dry-run without --tier inherits cfg.modal.tier ("advanced")
    dry_json = tmp_path / "book_prec.json"
    rc_book = main([
        "--no-color", "--config", str(toml_path),
        "book", "run", str(pdf), "-o", str(tmp_path / "b_out"),
        "--chapters", "1", "--no-appendix", "--backend", "modal",
        "--dry-run", "--json-report", str(dry_json),
    ])
    assert rc_book == 0
    bdata = json.loads(dry_json.read_text(encoding="utf-8"))
    assert "L4/advanced" in bdata["chapters"][0]["message"]

    # 3) convert & pipeline respect toml ocr=true, enable_formula=false, enable_table=false
    seen_ex_opts = []

    class _FakeBackend:
        name = "cloud"

        def extract(self, pdf_p, out_d, opts):
            seen_ex_opts.append(opts)
            out_d.mkdir(parents=True, exist_ok=True)
            md = out_d / f"{pdf_p.stem}.md"
            md.write_text("# Converted\n", encoding="utf-8")
            from mineru_md.extract import ExtractResult

            return ExtractResult(
                backend="cloud",
                input_path=pdf_p,
                output_dir=out_d,
                markdown_files=[md],
                merged_markdown=md,
                images_dir=out_d / "images",
                total_pages=1,
            )

    monkeypatch.setattr("mineru_md.cli.extract_cmds.create_backend", lambda name, cfg: _FakeBackend())
    monkeypatch.setattr("mineru_md.pipeline.single.create_backend", lambda name, cfg: _FakeBackend())

    assert main([
        "--no-color", "--config", str(toml_path),
        "convert", str(pdf), "-o", str(tmp_path / "c_out"), "--backend", "cloud",
    ]) == 0
    assert seen_ex_opts[-1].ocr is True
    assert seen_ex_opts[-1].enable_formula is False
    assert seen_ex_opts[-1].enable_table is False

    assert main([
        "--no-color", "--config", str(toml_path),
        "pipeline", str(pdf), "-o", str(tmp_path / "p_out"),
        "--backend", "cloud", "--to", "convert",
    ]) == 0
    assert seen_ex_opts[-1].ocr is True
    assert seen_ex_opts[-1].enable_formula is False
    assert seen_ex_opts[-1].enable_table is False


def test_book_run_from_verify_html_auto_pairs_md_and_preserves_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0: `book run --from verify-html` must pair sibling .md (all 10 parity checks) & preserve .pipeline_state.json."""
    stub_katex = _StubKaTeXRenderer()
    monkeypatch.setattr("mineru_md.pipeline._build_katex_renderer", lambda cfg, kdir, auto: stub_katex)

    book_pdf = _make_outlined_book_pdf(tmp_path / "verify_html_book.pdf")
    out_dir = tmp_path / "vh_work"
    ch_dir = out_dir / "chapters" / "ch01_digital_abstraction"
    ch_dir.mkdir(parents=True)

    raw_md = ch_dir / "ch01_digital_abstraction.md"
    raw_md.write_text("# Chapter 1\n\n## 1.1 Intro\n\nContent.\n", encoding="utf-8")
    tr_md = ch_dir / "ch01_digital_abstraction.vi.md"
    tr_md.write_text("# Chương 1: Trừu tượng hóa\n\n## 1.1 Giới thiệu\n\nNội dung.\n", encoding="utf-8")
    pol_md = ch_dir / "Chương 01 - Trừu tượng hóa.md"
    pol_md.write_text(
        "---\ntitle: \"Chương 1: Trừu tượng hóa\"\ncssclasses: [textbook]\n---\n\n"
        "# Chương 1: Trừu tượng hóa\n\n## 1.1 Giới thiệu\n\nNội dung với $V = IR$.\n",
        encoding="utf-8",
    )

    # First build-html so HTML & .pipeline_state.json exist
    res_build = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=out_dir,
            chapters_spec="1",
            include_appendix=False,
            from_stage="build-html",
            to_stage="build-html",
            offline_strict=True,
            auto_install_katex=False,
        )
    )
    assert res_build.ok is True
    from mineru_md.pipeline import PIPELINE_STATE_FILENAME

    # Seed full prior artifacts into .pipeline_state.json
    state_path = ch_dir / PIPELINE_STATE_FILENAME
    state_data = json.loads(state_path.read_text(encoding="utf-8"))
    state_data["artifacts"]["raw_md"] = str(raw_md)
    state_data["artifacts"]["translated_md"] = str(tr_md)
    state_data["artifacts"]["polished_md"] = str(pol_md)
    state_data["artifacts"]["active_md"] = str(pol_md)
    state_path.write_text(json.dumps(state_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. Run `--from verify-html` on healthy HTML: must PASS, run MD parity checks, and NOT wipe state!
    res_vh = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=out_dir,
            chapters_spec="1",
            include_appendix=False,
            from_stage="verify-html",
            to_stage="verify-html",
            offline_strict=True,
        )
    )
    assert res_vh.ok is True
    vh_stage = res_vh.chapters[0].pipeline_result.stage_map()["verify-html"]
    check_names = {c["name"] for c in vh_stage.details["checks"]}
    # All 10 MD<->HTML parity checks only execute when md_path is paired!
    parity_checks = {n for n in check_names if n.startswith("parity_")}
    assert len(parity_checks) >= 10
    assert "parity_headings" in parity_checks

    # Prior artifacts in .pipeline_state.json MUST be preserved (not wiped to null!)
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted["artifacts"]["raw_md"] == str(raw_md)
    assert persisted["artifacts"]["translated_md"] == str(tr_md)
    assert persisted["artifacts"]["polished_md"] == str(pol_md)
    assert persisted["artifacts"]["active_md"] == str(pol_md)

    # 2. Mutate polished .md to break heading parity -> `--from verify-html` MUST catch it and FAIL!
    pol_md.write_text(
        pol_md.read_text(encoding="utf-8") + "\n## 1.2 Mục mới chưa build HTML\n\nThêm đoạn.\n",
        encoding="utf-8",
    )
    res_fail = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=out_dir,
            chapters_spec="1",
            include_appendix=False,
            from_stage="verify-html",
            to_stage="verify-html",
            offline_strict=True,
        )
    )
    assert res_fail.ok is False


def test_vault_safe_jsonl_checkpoints_redirected_outside_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1: `.translate.jsonl`, `.fix.jsonl`, `.llm_polish.jsonl` must NEVER be created inside an Obsidian vault."""
    from mineru_md.llm.client import ChatResponse
    from mineru_md.pipeline import resolve_checkpoint_path

    vault = tmp_path / "MyObsidianVault"
    (vault / ".obsidian").mkdir(parents=True)
    book_dir = vault / "Books" / "DDCA"
    book_dir.mkdir(parents=True)
    ext_cache = tmp_path / "ext_cache"
    monkeypatch.setattr("mineru_md.pipeline.models.external_pipeline_state_dir", lambda: ext_cache)

    out_md = book_dir / "ch01.vi.md"
    for kind in ("translate", "fix", "llm_polish"):
        ckpt = resolve_checkpoint_path(out_md, kind)
        assert not str(ckpt.resolve()).startswith(str(vault.resolve()))
        assert str(ckpt.resolve()).startswith(str(ext_cache.resolve()))

    # Non-vault path stays local
    work_md = tmp_path / "work" / "ch01.vi.md"
    assert resolve_checkpoint_path(work_md, "translate").parent == work_md.parent.resolve()

    # End-to-end CLI `fix --keep-checkpoint` inside vault writes zero .jsonl in vault
    src_md = book_dir / "ch01.md"
    src_md.write_text("# Chapter 1\n\nSimple paragraph for fixing.\n", encoding="utf-8")
    fixed_md = book_dir / "ch01.fixed.md"

    class _FakeClient:
        provider = "deepseek"
        model = "deepseek-flash"

        def chat_response(self, system, user, **kw):
            return ChatResponse(
                text=user,
                model="deepseek-flash",
                finish_reason="stop",
                prompt_tokens=20,
                completion_tokens=20,
            )

        def close(self):
            pass

    monkeypatch.setattr("mineru_md.cli.stage_cmds.build_llm_client_from_args", lambda args, cfg: _FakeClient())
    rc = main([
        "--no-color", "fix", str(src_md), "-o", str(fixed_md),
        "--keep-checkpoint", "--workers", "2", "--max-cost-usd", "5.0",
    ])
    assert rc == 0
    assert fixed_md.is_file()
    assert list(vault.rglob("*.jsonl")) == []
    assert any(ext_cache.rglob("*.fix.jsonl"))


def test_book_publish_flat_layout_collision_resolution_dry_run_and_snippet_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1: `mineru-md book publish` handles flat layout, SHA-256 image collisions, dry-run, snippet/stale checks, and gates."""
    from urllib.parse import quote

    stub_katex = _StubKaTeXRenderer()
    monkeypatch.setattr("mineru_md.pipeline._build_katex_renderer", lambda cfg, kdir, auto: stub_katex)

    book_pdf = _make_outlined_book_pdf(tmp_path / "pub_book.pdf")
    work_dir = tmp_path / "work_pub"
    ch1_dir = work_dir / "chapters" / "ch01_digital_abstraction"
    ch2_dir = work_dir / "chapters" / "ch02_combinational_logic"
    ch1_dir.mkdir(parents=True)
    ch2_dir.mkdir(parents=True)

    # Identical shared image across ch1 & ch2 -> deduplicated cleanly
    _make_png(ch1_dir / "images" / "shared.png", size=(320, 200), color=(30, 120, 200))
    _make_png(ch2_dir / "images" / "shared.png", size=(320, 200), color=(30, 120, 200))

    # Colliding filename `fig_1.png` with DIFFERENT content bytes!
    _make_png(ch1_dir / "images" / "fig_1.png", size=(320, 200), color=(200, 40, 40))
    _make_png(ch2_dir / "images" / "fig_1.png", size=(320, 200), color=(40, 200, 40))

    ch1_md = ch1_dir / "Chương 01 - Trừu tượng hóa.md"
    ch1_md.write_text(
        "---\ntitle: \"Chương 1: Trừu tượng hóa\"\ncssclasses: [textbook]\n---\n\n"
        "# Chương 1: Trừu tượng hóa\n\n"
        "Giới thiệu với $V_{DD} = 1.2$.\n\n"
        "![Hình 1.1](images/fig_1.png)\n\n"
        "*Hình 1.1: Sơ đồ mạch chương 1.*\n\n"
        "![Chung](images/shared.png)\n",
        encoding="utf-8",
    )
    ch2_md = ch2_dir / "Chương 02 - Mạch tổ hợp.md"
    ch2_md.write_text(
        "---\ntitle: \"Chương 2: Mạch tổ hợp\"\ncssclasses: [textbook]\n---\n\n"
        "# Chương 2: Mạch tổ hợp\n\n"
        "Phân tích cổng logic với $Y = A + B$.\n\n"
        "![Hình 2.1](images/fig_1.png)\n\n"
        "*Hình 2.1: Sơ đồ mạch chương 2.*\n\n"
        "![Chung](images/shared.png)\n",
        encoding="utf-8",
    )

    # Build HTMLs & manifest in work_dir
    res_build = run_book_pipeline(
        BookPipelineOptions(
            pdf_path=book_pdf,
            output_dir=work_dir,
            book_title="Digital Design RISC-V",
            chapters_spec="1-2",
            include_appendix=False,
            from_stage="build-html",
            to_stage="build-html",
            offline_strict=True,
            auto_install_katex=False,
        )
    )
    assert res_build.ok is True

    # Create mock Obsidian vault with missing CSS snippet and one stale file
    vault = tmp_path / "ObsidianVault"
    (vault / ".obsidian" / "snippets").mkdir(parents=True)
    vault_book = vault / "Books" / "DDCA"
    vault_book.mkdir(parents=True)
    stale_file = vault_book / "Old_Stale_Chapter.md"
    stale_file.write_text("# Old\n", encoding="utf-8")

    # 1. --dry-run must NOT write any published files or images/
    dry_report = tmp_path / "pub_dry.json"
    rc_dry = main([
        "--no-color", "book", "publish", str(work_dir), str(vault_book),
        "--theme", "dark", "--offline-strict", "--dry-run", "--json-report", str(dry_report),
    ])
    assert rc_dry == 0
    assert not (vault_book / "index.html").exists()
    assert not (vault_book / "images").exists()
    dry_data = json.loads(dry_report.read_text(encoding="utf-8"))
    assert dry_data["dry_run"] is True
    assert dry_data["image_collisions_resolved"] == 1
    assert dry_data["snippet_status"] == "missing"
    assert len(dry_data["stale_files"]) == 1

    # 2. Live publish: copies flat .md/.html/images/, renames ch2 collision, rebuilds ch2 HTML, builds flat index.html, passes gates!
    pub_report = tmp_path / "pub_live.json"
    rc_pub = main([
        "--no-color", "book", "publish", str(work_dir), str(vault_book),
        "--theme", "dark", "--offline-strict", "--no-auto-katex",
        "--json-report", str(pub_report),
    ])
    assert rc_pub == 0
    pub_data = json.loads(pub_report.read_text(encoding="utf-8"))
    assert pub_data["ok"] is True
    assert pub_data["image_collisions_resolved"] == 1
    assert pub_data["images_deduplicated_total"] == 1
    assert (vault_book / "images" / "fig_1.png").is_file()
    assert (vault_book / "images" / "ch02_combinational_logic_fig_1.png").is_file()
    assert (vault_book / "images" / "shared.png").is_file()

    # Ch2 published MD and rebuilt HTML must point to renamed image
    pub_ch2_md = (vault_book / ch2_md.name).read_text(encoding="utf-8")
    assert "images/ch02_combinational_logic_fig_1.png" in pub_ch2_md
    assert "images/fig_1.png" not in pub_ch2_md
    pub_ch2_html = (vault_book / f"{ch2_md.stem}.html").read_text(encoding="utf-8")
    assert "images/ch02_combinational_logic_fig_1.png" in pub_ch2_html

    # Flat index.html uses `./<encoded>.html` links
    idx_html = (vault_book / "index.html").read_text(encoding="utf-8")
    assert f"./{quote(f'{ch1_md.stem}.html', safe='')}" in idx_html
    assert f"./{quote(f'{ch2_md.stem}.html', safe='')}" in idx_html
    assert "chapters/" not in idx_html

    # 3. Post-publish verify-html --offline-strict catches external URLs when not skipped
    bad_html_src = ch1_dir / f"{ch1_md.stem}.html"
    bad_html_src.write_text(
        bad_html_src.read_text(encoding="utf-8").replace(
            "</head>",
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter"></head>',
        ),
        encoding="utf-8",
    )
    rc_fail_gate = main([
        "--no-color", "book", "publish", str(work_dir), str(vault_book),
        "--theme", "dark", "--offline-strict", "--no-auto-katex",
    ])
    assert rc_fail_gate == 1
    rc_skip = main([
        "--no-color", "book", "publish", str(work_dir), str(vault_book),
        "--theme", "dark", "--offline-strict", "--skip-verify", "--no-auto-katex",
    ])
    assert rc_skip == 0


def test_cli_audit_images_contact_sheet_and_flagged_only(tmp_path: Path) -> None:
    """P1: `audit-images --flagged-only --contact-sheet <path>` filters JSON and renders Pillow sheet."""
    md_path = tmp_path / "chapter.md"
    _make_png(tmp_path / "images" / "diagram.png", size=(480, 320), color=(40, 120, 210))
    _make_png(tmp_path / "images" / "tiny.png", size=(20, 20), color=(255, 255, 255))
    md_path.write_text(
        "# Chương 1\n\n![Diagram](images/diagram.png)\n\n![Tiny](images/tiny.png)\n",
        encoding="utf-8",
    )
    sheet_path = tmp_path / "review" / "sheet.jpg"
    rep_path = tmp_path / "audit_flagged.json"

    rc = main([
        "--no-color", "audit-images", str(md_path),
        "--flagged-only", "--contact-sheet", str(sheet_path),
        "--json-report", str(rep_path),
    ])
    assert rc == 0
    assert sheet_path.is_file() and sheet_path.stat().st_size > 100
    data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert data["flagged_only"] is True
    assert len(data["items"]) == 1
    assert data["items"][0]["rel_path"] == "images/tiny.png"
    assert data["contact_sheet_path"] == str(sheet_path.resolve())


def test_modal_run_partial_failure_writes_json_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1: `modal run` catching ModalRunnerError with partial_result must still write --json-report and exit 1."""
    p1 = _make_outlined_book_pdf(tmp_path / "m1.pdf")
    p2 = _make_outlined_book_pdf(tmp_path / "m2.pdf")
    out_dir = tmp_path / "modal_partial_out"
    rep_path = tmp_path / "modal_partial_report.json"

    def _partial_boom(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        d1 = dest_dir / pdf_paths[0].stem
        d1.mkdir(parents=True, exist_ok=True)
        md1 = d1 / f"{pdf_paths[0].stem}.md"
        md1.write_text("# Salvaged\n", encoding="utf-8")
        con1 = ConsolidateResult(
            output_dir=d1,
            markdown_files=[md1],
            merged_markdown=md1,
            images_dir=d1 / "images",
            parts_count=1,
            images_total=0,
            images_unique=0,
            images_deduplicated=0,
        )
        partial = ModalRemoteResult(
            app_name=opts.app_name,
            function_name=opts.function_name,
            tier=opts.tier,
            items=[(pdf_paths[0], con1)],
            failed_items=[(pdf_paths[1], "TimeoutError: container OOM")],
            elapsed_seconds=3.2,
        )
        raise ModalRunnerError("1/2 PDFs failed", partial_result=partial)

    monkeypatch.setattr("mineru_md.cli.run_mineru_on_modal", _partial_boom)
    rc = main([
        "--no-color", "modal", "run", str(p1), str(p2), "-o", str(out_dir),
        "--json-report", str(rep_path),
    ])
    assert rc == 1
    assert rep_path.is_file()
    data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert data["ok"] is False
    assert len(data["items"]) == 1
    assert len(data["failed_items"]) == 1
    assert "container OOM" in data["failed_items"][0]["error"]


def test_cli_untested_subcommands_and_unified_flags_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover split, merge, clean, fix (reject->exit 1), polish --llm (reject->exit 1), process, convert, and unified flags."""
    from mineru_md.llm.client import ChatResponse

    # 1. Unified parser flags check
    parser = build_parser()
    ns_crun = parser.parse_args([
        "colab", "run", "a.pdf", "-o", "out",
        "--password", "pw", "--provision-max-wait", "300",
    ])
    assert ns_crun.password == "pw"
    assert ns_crun.provision_max_wait == 300

    ns_pipe = parser.parse_args([
        "pipeline", "a.pdf", "--backend", "colab", "--remote",
        "--provision-max-wait", "120", "--modal-function", "fn_x",
        "--max-cost-usd", "2.5",
    ])
    assert ns_pipe.colab_remote is True
    assert ns_pipe.provision_max_wait == 120
    assert ns_pipe.modal_function == "fn_x"
    assert ns_pipe.max_cost_usd == pytest.approx(2.5)

    ns_book = parser.parse_args([
        "book", "run", "a.pdf", "-o", "out", "--backend", "colab", "--remote",
        "--provision-max-wait", "180", "--modal-function", "fn_b",
        "--max-cost-usd", "4.0",
    ])
    assert ns_book.colab_remote is True
    assert ns_book.provision_max_wait == 180
    assert ns_book.modal_function == "fn_b"
    assert ns_book.max_cost_usd == pytest.approx(4.0)

    ns_pol = parser.parse_args([
        "polish", "ch.md", "--llm",
        "--thinking-level", "low", "--rpm", "30", "--workers", "3",
        "--max-cost-usd", "1.5", "--keep-checkpoint",
    ])
    assert ns_pol.thinking_level == "low"
    assert ns_pol.rpm == 30
    assert ns_pol.workers == 3
    assert ns_pol.max_cost_usd == pytest.approx(1.5)
    assert ns_pol.keep_checkpoint is True

    # 2. Top-level `split` and `merge`
    pdf = _make_outlined_book_pdf(tmp_path / "src.pdf")
    split_dir = tmp_path / "split_out"
    assert main(["--no-color", "split", str(pdf), "--pages-per-split", "4", "-o", str(split_dir)]) == 0
    split_parts = sorted(split_dir.glob("*.pdf"))
    assert len(split_parts) >= 2

    merged_pdf = tmp_path / "merged.pdf"
    assert main(["--no-color", "merge", str(split_parts[0]), str(split_parts[1]), "-o", str(merged_pdf)]) == 0
    assert merged_pdf.is_file()

    # 3. `clean --no-llm`
    dirty_md = tmp_path / "dirty.md"
    dirty_md.write_text(
        "Copyright 2025 Publisher\n\nAll rights reserved.\n\n"
        "# Table of Contents\n\n1. Chapter One\n\n# Chapter 1\n\nBody.\n",
        encoding="utf-8",
    )
    cleaned_md = tmp_path / "cleaned.md"
    assert main(["--no-color", "clean", str(dirty_md), "-o", str(cleaned_md), "--no-llm"]) == 0
    assert cleaned_md.read_text(encoding="utf-8").startswith("# Table of Contents")

    # 4. `fix` and `polish --llm` return exit code 1 when a chunk is rejected by no-loss guard!
    rich_md = tmp_path / "rich.md"
    rich_md.write_text(
        "# Chương 1: Mạch số\n\n"
        "Đoạn văn dài giải thích nguyên lý hoạt động của mạch tổ hợp và cổng NAND CMOS trong thiết kế VLSI hiện đại.\n\n"
        "![Hình 1.1](images/fig.png)\n",
        encoding="utf-8",
    )

    class _DroppingClient:
        provider = "deepseek"
        model = "deepseek-flash"

        def chat_response(self, system, user, **kw):
            # Drops the image & most text -> guaranteed rejection by preservation guard
            return ChatResponse(
                text="# Chương 1\n\nRút gọn.\n",
                model="deepseek-flash",
                finish_reason="stop",
                prompt_tokens=30,
                completion_tokens=10,
            )

        def close(self):
            pass

    monkeypatch.setattr("mineru_md.cli.stage_cmds.build_llm_client_from_args", lambda args, cfg: _DroppingClient())
    fix_rep = tmp_path / "fix_rep.json"
    rc_fix = main([
        "--no-color", "fix", str(rich_md), "-o", str(tmp_path / "rich.fixed.md"),
        "--thinking-level", "low", "--rpm", "20", "--workers", "1", "--max-cost-usd", "1.0",
        "--json-report", str(fix_rep),
    ])
    assert rc_fix == 1
    assert json.loads(fix_rep.read_text(encoding="utf-8"))["chunks_rejected"] >= 1

    pol_rep = tmp_path / "pol_llm_rep.json"
    rc_pol = main([
        "--no-color", "polish", str(rich_md), "-o", str(tmp_path / "rich.pol.md"),
        "--llm", "--workers", "1", "--max-cost-usd", "1.0",
        "--json-report", str(pol_rep),
    ])
    assert rc_pol == 1
    assert json.loads(pol_rep.read_text(encoding="utf-8"))["llm_polish"]["chunks_rejected"] >= 1

    # 5. `process` (deterministic path without LLM + --polish)
    proc_out = tmp_path / "processed.md"
    proc_rep = tmp_path / "proc_rep.json"
    rc_proc = main([
        "--no-color", "process", str(rich_md), "-o", str(proc_out),
        "--no-clean", "--no-fix", "--no-translate", "--polish",
        "--json-report", str(proc_rep),
    ])
    assert rc_proc == 0
    assert proc_out.is_file()
    assert "polish" in json.loads(proc_rep.read_text(encoding="utf-8"))["steps"]

    # 6. `convert --backend local` and `--backend modal` via CLI (mocked backend)
    dispatched_backends = []

    class _MockConvertBackend:
        def __init__(self, name: str):
            self.name = name

        def extract(self, pdf_p, out_d, opts):
            dispatched_backends.append(self.name)
            out_d.mkdir(parents=True, exist_ok=True)
            md = out_d / f"{pdf_p.stem}.md"
            md.write_text(f"# {self.name}\n", encoding="utf-8")
            from mineru_md.extract import ExtractResult

            return ExtractResult(
                backend=self.name,
                input_path=pdf_p,
                output_dir=out_d,
                markdown_files=[md],
                merged_markdown=md,
                images_dir=out_d / "images",
                total_pages=1,
            )

    monkeypatch.setattr(
        "mineru_md.cli.extract_cmds.create_backend",
        lambda name, cfg: _MockConvertBackend(name),
    )
    for b_name in ("cloud", "local", "modal"):
        assert main([
            "--no-color", "convert", str(pdf), "-o", str(tmp_path / f"conv_{b_name}"),
            "--backend", b_name,
        ]) == 0
    assert dispatched_backends == ["cloud", "local", "modal"]

    # 7. `--debug` re-raises instead of swallowing errors
    with pytest.raises(FileNotFoundError):
        main(["--no-color", "--debug", "clean", str(tmp_path / "nonexistent.md"), "--no-llm"])


def test_modal_profile_config_cli_doctor_and_pipeline_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mineru_md.doctor import run_doctor

    # 1. Parser accepts --profile / --modal-profile on modal status|deploy|run
    #    and --modal-profile on convert|pipeline|book run
    parser = build_parser()
    assert parser.parse_args(["modal", "status", "--profile", "hackgv-pt"]).modal_profile == "hackgv-pt"
    assert parser.parse_args(["modal", "status", "--modal-profile", "hackgv-pt"]).modal_profile == "hackgv-pt"
    assert parser.parse_args(["modal", "deploy", "--profile", "hackgv-pt"]).modal_profile == "hackgv-pt"
    assert parser.parse_args(["modal", "deploy", "--modal-profile", "acct2"]).modal_profile == "acct2"
    assert (
        parser.parse_args(["modal", "run", "a.pdf", "-o", "out", "--profile", "hackgv-pt"]).modal_profile
        == "hackgv-pt"
    )
    assert (
        parser.parse_args(["modal", "run", "a.pdf", "-o", "out", "--modal-profile", "acct2"]).modal_profile
        == "acct2"
    )
    assert (
        parser.parse_args(["convert", "a.pdf", "--backend", "modal", "--modal-profile", "hackgv-pt"]).modal_profile
        == "hackgv-pt"
    )
    assert (
        parser.parse_args(["pipeline", "a.pdf", "--backend", "modal", "--modal-profile", "hackgv-pt"]).modal_profile
        == "hackgv-pt"
    )
    assert (
        parser.parse_args(
            ["book", "run", "b.pdf", "-o", "out", "--backend", "modal", "--modal-profile", "hackgv-pt"]
        ).modal_profile
        == "hackgv-pt"
    )

    # 2. AppConfig precedence: CLI > env/.env > mineru-md.toml
    toml_file = tmp_path / "mineru-md.toml"
    toml_file.write_text('[modal]\nprofile = "from-toml"\n', encoding="utf-8")
    cfg_toml = AppConfig.load(config_file=toml_file, env={}, load_dotenv_files=False)
    assert cfg_toml.modal.profile == "from-toml"

    cfg_env = AppConfig.load(
        config_file=toml_file,
        env={"MODAL_PROFILE": "from-env"},
        load_dotenv_files=False,
    )
    assert cfg_env.modal.profile == "from-env"

    cfg_cli = AppConfig.load(
        config_file=toml_file,
        env={"MODAL_PROFILE": "from-env"},
        cli_overrides={"modal_profile": "from-cli"},
        load_dotenv_files=False,
    )
    assert cfg_cli.modal.profile == "from-cli"

    # 3. CLI modal status / deploy / run propagate --profile AND suppress .env cfg tokens
    monkeypatch.setattr(
        "mineru_md.cli._load_cfg",
        lambda args, overrides=None: AppConfig.load(
            env={"MODAL_TOKEN_ID": "ak-acct1", "MODAL_TOKEN_SECRET": "as-acct1"},
            cli_overrides=overrides,
            load_dotenv_files=False,
        ),
    )

    status_seen: Dict[str, Any] = {}

    def _fake_status(**kw: Any) -> ModalAuthStatus:
        status_seen.update(kw)
        return ModalAuthStatus(
            sdk_installed=True,
            sdk_version="0.74.0",
            auth_source=f"modal.toml:{kw['profile']}",
            has_token_id=True,
            has_token_secret=True,
            profile=kw["profile"],
            available_profiles=["default", "hackgv-pt"],
        )

    monkeypatch.setattr("mineru_md.cli.check_modal_status", _fake_status)
    assert main(["--no-color", "modal", "status", "--profile", "hackgv-pt", "--json"]) == 0
    assert status_seen["profile"] == "hackgv-pt"
    assert status_seen["token_id"] is None
    assert status_seen["token_secret"] is None
    st_payload = json.loads(capsys.readouterr().out)
    assert st_payload["profile"] == "hackgv-pt"
    assert st_payload["available_profiles"] == ["default", "hackgv-pt"]
    assert "ak-acct1" not in json.dumps(st_payload)

    # Also verify non-JSON table output renders profile names without secrets
    assert main(["--no-color", "modal", "status", "--profile", "hackgv-pt"]) == 0
    table_out = capsys.readouterr().out
    assert "hackgv-pt" in table_out
    assert "default" in table_out
    assert "ak-acct1" not in table_out

    deploy_seen: Dict[str, Any] = {}

    def _fake_deploy_prof(worker_path=None, token_id=None, token_secret=None, timeout=900, profile=None):
        deploy_seen.update(
            {"token_id": token_id, "token_secret": token_secret, "profile": profile}
        )
        return True, "ok"

    monkeypatch.setattr("mineru_md.cli.deploy_modal_worker", _fake_deploy_prof)
    fake_worker = tmp_path / "w.py"
    fake_worker.write_text("# w", encoding="utf-8")
    assert main(["--no-color", "modal", "deploy", "--worker", str(fake_worker), "--profile", "hackgv-pt"]) == 0
    assert deploy_seen == {"token_id": None, "token_secret": None, "profile": "hackgv-pt"}

    pdf = _make_outlined_book_pdf(tmp_path / "chap.pdf")
    run_seen: Dict[str, Any] = {}

    def _fake_modal_run(pdf_paths, dest_dir, opts=None, *, progress_cb=None):
        run_seen["opts"] = opts
        items = []
        for p in pdf_paths:
            d = dest_dir / p.stem
            d.mkdir(parents=True, exist_ok=True)
            md = d / f"{p.stem}.md"
            md.write_text("# ok\n", encoding="utf-8")
            items.append((
                p,
                ConsolidateResult(
                    output_dir=d,
                    markdown_files=[md],
                    merged_markdown=md,
                    images_dir=d / "images",
                    parts_count=1,
                    images_total=0,
                    images_unique=0,
                    images_deduplicated=0,
                ),
            ))
        return ModalRemoteResult(
            app_name=opts.app_name,
            function_name=opts.function_name,
            tier=opts.tier,
            items=items,
        )

    monkeypatch.setattr("mineru_md.cli.run_mineru_on_modal", _fake_modal_run)
    assert main([
        "--no-color", "modal", "run", str(pdf), "-o", str(tmp_path / "mrun_out"),
        "--profile", "hackgv-pt",
    ]) == 0
    assert run_seen["opts"].profile == "hackgv-pt"
    assert run_seen["opts"].token_id is None
    assert run_seen["opts"].token_secret is None

    # 4. convert / pipeline / book run propagate --modal-profile cleanly
    conv_extra_seen: Dict[str, Any] = {}

    class _MockModalBackend:
        name = "modal"

        def extract(self, pdf_p, out_d, opts):
            conv_extra_seen.update(opts.extra)
            out_d.mkdir(parents=True, exist_ok=True)
            md = out_d / f"{pdf_p.stem}.md"
            md.write_text("# ok\n", encoding="utf-8")
            from mineru_md.extract import ExtractResult

            return ExtractResult(
                backend="modal",
                input_path=pdf_p,
                output_dir=out_d,
                markdown_files=[md],
                merged_markdown=md,
                images_dir=out_d / "images",
                total_pages=1,
            )

    monkeypatch.setattr("mineru_md.cli.extract_cmds.create_backend", lambda name, cfg: _MockModalBackend())
    assert main([
        "--no-color", "convert", str(pdf), "-o", str(tmp_path / "conv_prof"),
        "--backend", "modal", "--modal-profile", "hackgv-pt",
    ]) == 0
    assert conv_extra_seen["modal_profile"] == "hackgv-pt"
    assert conv_extra_seen["token_id"] is None
    assert conv_extra_seen["token_secret"] is None

    pipe_opts_seen: Dict[str, Any] = {}

    def _fake_run_pipeline(opts: PipelineOptions):
        pipe_opts_seen["modal_profile"] = opts.modal_profile
        from mineru_md.pipeline import PipelineResult

        return PipelineResult(ok=True, dry_run=True, output_dir=tmp_path)

    monkeypatch.setattr("mineru_md.cli.stage_cmds.run_pipeline", _fake_run_pipeline)
    assert main([
        "--no-color", "pipeline", str(pdf), "--backend", "modal",
        "--modal-profile", "hackgv-pt", "--dry-run",
    ]) == 0
    assert pipe_opts_seen["modal_profile"] == "hackgv-pt"

    book_opts_seen: Dict[str, Any] = {}
    monkeypatch.setattr("mineru_md.pipeline.run_mineru_on_modal", _fake_modal_run)
    run_seen.clear()
    assert main([
        "--no-color", "book", "run", str(pdf), "-o", str(tmp_path / "book_prof"),
        "--backend", "modal", "--modal-profile", "hackgv-pt", "--to", "convert",
    ]) == 0
    book_opts_seen["profile"] = run_seen["opts"].profile
    assert book_opts_seen["profile"] == "hackgv-pt"
    assert run_seen["opts"].token_id is None
    assert run_seen["opts"].token_secret is None

    # 5. doctor shows available ~/.modal.toml profiles (names only) in Modal check
    monkeypatch.setattr(
        "mineru_md.doctor.discover_js_runtime",
        lambda preferred=None: {"kind": "node", "path": "node", "version": "v22.0.0", "npm_path": None},
    )
    monkeypatch.setattr("mineru_md.doctor.probe_gpu_vram", lambda: None)
    monkeypatch.setattr("mineru_md.extract.colab.find_colab_cli", lambda: None)
    monkeypatch.setattr(
        "mineru_md.extract.colab.check_colab_auth",
        lambda bin_path=None, **kw: ColabAuthStatus(installed=False, logged_in=False),
    )
    monkeypatch.setattr(
        "mineru_md.extract.modal_backend.check_modal_status",
        lambda **kw: ModalAuthStatus(
            sdk_installed=True,
            sdk_version="0.74.0",
            auth_source="modal.toml:hackgv-pt",
            has_token_id=True,
            has_token_secret=True,
            profile="hackgv-pt",
            available_profiles=["default", "hackgv-pt"],
        ),
    )
    doc_cfg = AppConfig.load(
        env={"MINERU_BACKEND": "modal", "MODAL_PROFILE": "hackgv-pt", "DEEPSEEK_API_KEY": "sk-test"},
        load_dotenv_files=False,
    )
    doc_rep = run_doctor(check_network=False, install_katex=False, config=doc_cfg)
    modal_chk = {c.name: c for c in doc_rep.checks}["modal"]
    assert modal_chk.status == "ok"
    assert "default, hackgv-pt" in modal_chk.summary
    assert modal_chk.details["profile"] == "hackgv-pt"
    assert modal_chk.details["available_profiles"] == ["default", "hackgv-pt"]




