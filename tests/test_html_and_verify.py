"""Comprehensive unit tests for Stage 4 (HTML builder + KaTeX runner) and Verification Gates."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import pytest
from bs4 import BeautifulSoup

from mineru_md.html import (
    HtmlBuildOptions,
    JsRuntime,
    KaTeXBatchRenderer,
    KaTeXRenderError,
    build_book_index_html,
    build_html,
    check_js_syntax,
    discover_js_runtime,
    ensure_katex,
    extract_chapter_display_title,
    extract_latex_tag,
    get_katex_cache_dir,
    install_katex_cache,
    is_katex_installed,
    resolve_js_runtime,
)
from mineru_md.verify import GateReport, verify_html, verify_markdown


# ---------------------------------------------------------------------------
# Mock KaTeX Renderer (deterministic, verifies single batched call)
# ---------------------------------------------------------------------------


class _FakeKaTeXRenderer(KaTeXBatchRenderer):
    """In-memory static MathML renderer for fast deterministic tests."""

    def __init__(self) -> None:
        super().__init__(auto_install=False)
        self.batch_calls: list[list[tuple[str, bool]]] = []

    def render_batch(self, items: Sequence[tuple[str, bool]]) -> dict[tuple[str, bool], str]:
        unique = list(dict.fromkeys((latex, bool(display)) for latex, display in items))
        self.batch_calls.append(unique)
        out: dict[tuple[str, bool], str] = {}
        for latex, display in unique:
            disp_attr = ' display="block"' if display else ""
            safe_ann = latex.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            out[(latex, display)] = (
                f'<math xmlns="http://www.w3.org/1998/Math/MathML"{disp_attr}>'
                f"<semantics><mrow><mi>x</mi></mrow>"
                f'<annotation encoding="application/x-tex">{safe_ann}</annotation>'
                f"</semantics></math>"
            )
        return out


# ---------------------------------------------------------------------------
# 1. JS Runtime & KaTeX Cache Tests
# ---------------------------------------------------------------------------


def test_extract_latex_tag() -> None:
    cleaned, tag = extract_latex_tag(r"C_{sb} = A + B \tag{8.3}")
    assert cleaned == "C_{sb} = A + B"
    assert tag == "8.3"

    cleaned2, tag2 = extract_latex_tag(r"E = mc^2 \tag {10.1}")
    assert cleaned2 == "E = mc^2"
    assert tag2 == "10.1"

    cleaned3, tag3 = extract_latex_tag(r"x = y \tag{(4.2)}")
    assert cleaned3 == "x = y"
    assert tag3 == "4.2"

    cleaned4, tag4 = extract_latex_tag(r"x = y + z")
    assert cleaned4 == "x = y + z"
    assert tag4 is None


def test_resolve_js_runtime_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import mineru_md.html.katex_runner as kr

    fake_fnm_node = tmp_path / "fnm" / "aliases" / "default" / ("node.exe" if os.name == "nt" else "bin/node")
    fake_fnm_node.parent.mkdir(parents=True, exist_ok=True)
    fake_fnm_node.write_text("", encoding="utf-8")

    fake_bun = tmp_path / ("bun.exe" if os.name == "nt" else "bun")
    fake_bun.write_text("", encoding="utf-8")

    fake_path_node = tmp_path / "path" / ("node.exe" if os.name == "nt" else "node")
    fake_path_node.parent.mkdir(parents=True, exist_ok=True)
    fake_path_node.write_text("", encoding="utf-8")

    monkeypatch.setattr(kr, "_probe_version", lambda exe: "v24.21.0" if "node" in exe.name else "1.4.5")
    monkeypatch.setattr(kr, "_fnm_candidate_roots", lambda: [tmp_path / "fnm"])

    # Case 1: node in PATH wins
    monkeypatch.setattr(
        kr.shutil,
        "which",
        lambda name: str(fake_path_node) if name == "node" else (str(fake_bun) if name == "bun" else None),
    )
    rt1 = resolve_js_runtime()
    assert rt1.kind == "node"
    assert rt1.source == "PATH"
    assert rt1.executable == fake_path_node

    # Case 2: node NOT in PATH -> fnm wins over bun
    monkeypatch.setattr(
        kr.shutil,
        "which",
        lambda name: str(fake_bun) if name == "bun" else None,
    )
    rt2 = resolve_js_runtime()
    assert rt2.kind == "node"
    assert rt2.source == "fnm"
    assert rt2.executable == fake_fnm_node

    # Case 3: neither PATH node nor fnm -> bun wins
    monkeypatch.setattr(kr, "_fnm_candidate_roots", lambda: [tmp_path / "nonexistent"])
    rt3 = resolve_js_runtime()
    assert rt3.kind == "bun"
    assert rt3.source == "PATH"
    assert rt3.executable == fake_bun

    # Case 4: nothing available -> RuntimeError
    monkeypatch.setattr(kr.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError):
        resolve_js_runtime()


def test_katex_cache_dir_override_and_ensure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "external_katex_cache"
    monkeypatch.setenv("MINERU_KATEX_DIR", str(custom))
    assert get_katex_cache_dir() == custom.resolve()
    assert not is_katex_installed(custom)

    with pytest.raises(FileNotFoundError):
        ensure_katex(auto_install=False, cache_dir=custom)

    # Simulate installed katex package.json
    pkg = custom / "node_modules" / "katex" / "package.json"
    pkg.parent.mkdir(parents=True, exist_ok=True)
    pkg.write_text('{"name":"katex","version":"0.16.0"}', encoding="utf-8")

    assert is_katex_installed(custom)
    assert ensure_katex(auto_install=False, cache_dir=custom) == custom


# ---------------------------------------------------------------------------
# 2. HTML Builder Tests (Mocked & Full Golden Feature Matrix)
# ---------------------------------------------------------------------------


_SAMPLE_GOLDEN_MD = """---
title: "Chương 8: Mô phỏng mạch"
book: "CMOS VLSI Design: A Circuits and Systems Perspective (4th Ed.)"
authors:
  - Neil H. E. Weste
  - David Money Harris
chapter: 8
source_pages: "314–353 (PDF) / 287–326 (Book)"
tags:
  - cmos-vlsi
  - chuong-08
cssclasses:
  - textbook
---

> [!info]- Thông tin xuất bản
> Tài liệu tham khảo mở rộng giá \\$3 triệu cho quy trình $65\\ \\mathrm{nm}$.

> [!abstract]- Mục lục tóm tắt
> - Mục 8.1
>   - Chi tiết A

# Chương 8: Mô phỏng mạch

## 8.1 Giới thiệu về $V_{DD}$

Chi phí khoảng \\$100 khi n < 0 và lệnh `add $1, $2, $3` chạy ở $1.0\\ \\mathrm{V}$[^1].

> "Mô phỏng được dẫn dắt bởi sự hiểu biết sâu sắc."

$$
C_{\\mathrm{eff}} = \\frac{\\int i(t)\\,dt}{V_{DD}} \\tag{8.5}
$$

![Hình 8.3 Dạng sóng nguồn xung|680](images/fig8_3.jpg)

*Hình 8.3: Dạng sóng xung tại $V_{DD}$*

| ![Hình 8.1(a) Sơ đồ RC\\|300](images/fig8_1a.jpg) | ![Hình 8.1(b) Đáp ứng\\|360](images/fig8_1b.jpg) |
| :---: | :---: |
| (a) | (b) |

*Hình 8.1: Đáp ứng mạch RC*

| ![Hình 8.16(a) A\\|330](images/f16a.jpg) | ![Hình 8.16(b) B\\|330](images/f16b.jpg) |
| :---: | :---: |
| (a) | (b) |
| ![Hình 8.16(c) C\\|330](images/f16c.jpg) | ![Hình 8.16(d) D\\|330](images/f16d.jpg) |
| (c) | (d) |

*Hình 8.16: Đặc tính I-V 2x2*

| ![Hình 8.28(a) Tĩnh\\|150](images/f28a.jpg) | ![Hình 8.28(b) Động\\|280](images/f28b.jpg) |
| :---: | :---: |
| (a) | (b) |

![Hình 8.28(c) Đặc tính truyền đạt|420](images/f28c.jpg)

*(c) Đặc tính truyền đạt DC*

*Hình 8.28: Các mạch và đặc tính truyền đạt DC*

<table>
  <tr><td class="pitch-cell pitch-a">A</td><td class="pitch-cell pitch-b">B</td></tr>
  <tr><td colspan="2" class="pitch-cell pitch-c">C</td></tr>
</table>

*Hình 8.99: Khớp khoảng cách pitch-matching*

```spice
* rc.sp
Vin in gnd 1.0
.end
```

*Hình 8.2: SPICE deck cho mạch RC*

> [!example] Ví dụ 8.1
> Tính độ trễ khi $C = 100\\ \\mathrm{fF}$.
>
> ```asm
> # Register usage: $3: n   $4: f1   $5: f2
> add $4, $4, $5
> ```
>
> **Lời giải:** Kết quả là $200\\ \\mathrm{ps}$.

**Bảng 8.6:** Bảng rộng 9 cột

| Tham số | Đơn vị | C1 | C2 | C3 | C4 | C5 | C6 | C7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **nMOS** | | | | | | | | |
| $I_{\\mathrm{off}}$<br>dòng rò | $\\mathrm{nA}$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |

### 8.1.1 Lỗi khi không thiết lập `.option scale`

Nội dung mục con.

## Bài tập

> [!note] Lưu ý
> Sử dụng mô hình `mosistsmc180`.

**8.1.** Tìm độ trễ lan truyền của mạch cho các trường hợp:

- **a)** Khi $V_{DD} = 1.0\\ \\mathrm{V}$

  $$
  \\begin{aligned}
  Y_0 &= A_0 + A_1 \\\\
  Y_1 &= A_0 \\cdot A_1
  \\end{aligned}
  $$

- **b)** Khi $V_{DD} = 1.2\\ \\mathrm{V}$

[^1]: Chú thích thử nghiệm với $V_{DD} = 1.0\\ \\mathrm{V}$.
"""


def _materialize_images(base_dir: Path) -> None:
    img_dir = base_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "fig8_3.jpg",
        "fig8_1a.jpg",
        "fig8_1b.jpg",
        "f16a.jpg",
        "f16b.jpg",
        "f16c.jpg",
        "f16d.jpg",
        "f28a.jpg",
        "f28b.jpg",
        "f28c.jpg",
    ):
        (img_dir / name).write_bytes(b"\xff\xd8\xff\xd9")


def test_build_html_full_features_and_verify_gates(tmp_path: Path) -> None:
    _materialize_images(tmp_path)
    md_path = tmp_path / "Chương 08 - Mô phỏng mạch.md"
    md_path.write_text(_SAMPLE_GOLDEN_MD, encoding="utf-8")

    # Independent MD gate must pass
    md_report = verify_markdown(md_path)
    assert md_report.passed, f"verify_markdown failed: {md_report.errors}"

    fake_renderer = _FakeKaTeXRenderer()
    out_path = tmp_path / "Chương 08 - Mô phỏng mạch.html"
    res = build_html(
        md_path,
        out_path,
        opts=HtmlBuildOptions(renderer=fake_renderer, offline_strict=False),
    )

    assert out_path.is_file()
    # Strictly ONE batched subprocess call for all math expressions in the doc
    assert len(fake_renderer.batch_calls) == 1
    assert res.math_inline_count > 0
    assert res.math_display_count == 2
    assert res.footnotes_count == 1
    assert res.exercises_count == 1

    html_text = out_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    # Google Fonts URL properly &amp;-escaped
    assert "&amp;family=JetBrains+Mono" in html_text

    # Collapsible callouts rendered as closed <details class="callout ...">
    details_info = soup.select_one("details.callout.callout-info")
    assert details_info is not None and not details_info.has_attr("open")
    details_abs = soup.select_one("details.callout.callout-abstract")
    assert details_abs is not None and not details_abs.has_attr("open")

    # Example callout has semantic ID #vi-du-8-1
    ex_aside = soup.select_one("aside.callout.callout-example#vi-du-8-1")
    assert ex_aside is not None

    # Escaped currency -> <span class="no-math">$</span>
    assert len(soup.select("span.no-math")) == 2

    # Inline code with $ preserved verbatim inside <code>
    code_texts = [c.get_text() for c in soup.find_all("code")]
    assert "add $1, $2, $3" in code_texts

    # Stray '<' escaped to &lt; in prose, while <br> inside table cell preserved
    assert "n &lt; 0" in html_text
    assert soup.select_one("table.data-table br") is not None

    # Numbered display equation uses 3-col CSS Grid classes + semantic ID
    eq = soup.select_one("#eq-8-5.math-display.eq-row.has-eq-num")
    assert eq is not None
    assert eq.select_one(".eq-num").get_text(strip=True) == "(8.5)"

    # Single figure: |680 stripped from alt, width="680" emitted
    fig3 = soup.select_one("figure.fig-single#hinh-8-3 img")
    assert fig3 is not None
    assert fig3["width"] == "680"
    assert "|" not in fig3["alt"]

    # Multi-part figure layouts
    assert soup.select_one("figure.fig-group#hinh-8-1 .fig-row") is not None
    assert soup.select_one("figure.fig-group#hinh-8-16 .fig-group-grid") is not None
    assert soup.select_one("figure.fig-group#hinh-8-28 .fig-group-rows") is not None
    assert soup.select_one("figure.fig-pitch#hinh-8-99 table.pitch-table") is not None

    # Wide table (>= 8 cols) + bold section divider row
    tbl6 = soup.select_one("figure.table-block#bang-8-6 .table-scroll table.data-table.data-table-wide")
    assert tbl6 is not None
    assert tbl6.select_one("tr.table-section-row") is not None

    # Heading with inline <code> renders <code> in both heading & TOC, stripped in aria-label
    h3 = soup.find("h3", id="8-1-1-loi-khi-khong-thiet-lap-option-scale")
    assert h3 is not None and h3.find("code") is not None
    anchor = h3.select_one("a.heading-anchor")
    assert anchor is not None and "<code>" not in anchor["aria-label"]
    toc_h3 = soup.select_one('.toc-link[data-target="8-1-1-loi-khi-khong-thiet-lap-option-scale"]')
    assert toc_h3 is not None and toc_h3.find("code") is not None

    # Exercise prompt + sublist
    assert soup.select_one("p.exercise-prompt#bai-tap-8-1") is not None
    assert soup.select_one("ul.exercise-sublist") is not None

    # Independent HTML gate with MD parity must PASS 100%!
    html_report = verify_html(out_path, md_path=md_path)
    assert html_report.passed, f"verify_html failed: {html_report.errors}"
    assert html_report.to_dict()["passed"] is True


def test_build_html_offline_strict_omits_google_fonts(tmp_path: Path) -> None:
    md_path = tmp_path / "doc.md"
    md_path.write_text(
        "---\ntitle: Test\ncssclasses: [textbook]\n---\n\n# Test\n\nHello $x$.\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "doc.html"
    build_html(
        md_path,
        out_path,
        opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True),
    )
    html_text = out_path.read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in html_text
    assert "fonts.gstatic.com" not in html_text


# ---------------------------------------------------------------------------
# 3. Verification Gate Negative / Edge-Case Tests
# ---------------------------------------------------------------------------


def test_verify_markdown_detects_defects(tmp_path: Path) -> None:
    bad_md = tmp_path / "bad.md"
    bad_md.write_text(
        """# Title One

# Title Two

## 10.1 Intro

## 10.4 Skipped Subsections

### 10.4.6 Jumped directly from nothing to 10.4.6

Text with <font color="red">color</font> and ==highlight== and unbalanced $V_{DD}.

$$
\\begin{aligned}
a &= b \\tag{10.1}
\\end{aligned}
$$

| Col1 | Col2 |
| --- | --- |
| $|V_{tp}|$ | ok |

![Broken](images/does_not_exist.png)
""",
        encoding="utf-8",
    )

    report = verify_markdown(bad_md)
    assert not report.passed
    failed_names = {c.name for c in report.checks if not c.passed}
    assert "yaml_frontmatter" in failed_names
    assert "single_h1" in failed_names
    assert "section_continuity" in failed_names
    assert "no_html_color_or_highlight" in failed_names
    assert "balanced_math_delimiters" in failed_names
    assert "no_tag_inside_env" in failed_names
    assert "image_links_exist" in failed_names
    assert "no_unescaped_pipe_in_table_math" in failed_names

    # Verify section continuity specifically mentions 10.4.1–10.4.5
    sec_check = next(c for c in report.checks if c.name == "section_continuity")
    assert any("10.4.1" in d and "10.4.5" in d for d in sec_check.details)


def test_verify_markdown_source_parity_catches_drops(tmp_path: Path) -> None:
    src = tmp_path / "raw.md"
    src.write_text(
        """# Chapter 10

## 10.1 First

Some long technical text about flip-flops and latches. """ + ("word " * 200) + """

HÌNH 10.1 First figure

HÌNH 10.2 Second figure

BẢNG 10.1 First table

## Ví dụ 10.1

Example body.

## Bài tập

10.1 First exercise.
10.2 Second exercise.
""",
        encoding="utf-8",
    )

    truncated = tmp_path / "truncated.md"
    truncated.write_text(
        """---
title: "Chương 10: Test"
cssclasses: [textbook]
---

# Chương 10: Test

## 10.1 First

Short text.

*Hình 10.1: Only one figure*
""",
        encoding="utf-8",
    )

    report = verify_markdown(truncated, source_path=src)
    assert not report.passed
    failed = {c.name for c in report.checks if not c.passed}
    assert "parity_figures" in failed
    assert "parity_tables" in failed
    assert "parity_examples" in failed
    assert "parity_exercises" in failed
    assert "parity_content_length" in failed


def test_verify_html_detects_defects(tmp_path: Path) -> None:
    bad_html = tmp_path / "bad.html"
    bad_html.write_text(
        """<!DOCTYPE html>
<html>
<head>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
  <style>
    body { color: red;
  </style>
</head>
<body>
  <aside>
    <a class="toc-link" href="#missing-id" data-target="missing-id">Broken TOC</a>
  </aside>
  <article>
    <h1 id="dup">One</h1>
    <h2 id="dup">Two</h2>
    <p>Leaked raw LaTeX \\frac{1}{2} and $V_{DD}$!</p>
    <math><merror><mtext>Error</mtext></merror></math>
  </article>
  <script>
    function broken( { return 1; }
  </script>
</body>
</html>
""",
        encoding="utf-8",
    )

    report = verify_html(bad_html)
    assert not report.passed
    failed = {c.name for c in report.checks if not c.passed and c.severity == "error"}
    assert "zero_raw_latex" in failed
    assert "zero_merror" in failed
    assert "zero_math_cdn" in failed
    assert "unique_ids" in failed
    assert "toc_anchors_valid" in failed
    assert "css_brace_balance" in failed
    # JS syntax error caught if node or bun is available
    try:
        resolve_js_runtime()
    except RuntimeError:
        pass
    else:
        assert "js_syntax_valid" in failed


def test_build_html_plain_unitalicized_sublabels_attach_figcaption(tmp_path: Path) -> None:
    """Regression test: plain `(a)` / `(d)` / `(c) Label` sub-labels attach following figcaption,
    while full prose sentences starting with `(a) ...` are NOT swallowed as sub-labels."""
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in ("h18.jpg", "h22.jpg", "h28a.jpg", "h28b.jpg", "h28c.jpg", "h30.jpg"):
        (img_dir / name).write_bytes(b"\xff\xd8\xff\xd9")

    md_path = tmp_path / "plain_sublabels.md"
    md_path.write_text(
        """---
title: "Chương 10: Sublabel Regression"
cssclasses: [textbook]
---

# Chương 10: Sublabel Regression

![Hình 10.18 Latch|309](images/h18.jpg)

(a)  
*Hình 10.18: Latch C2MOS*

![Hình 10.22 Pulse|680](images/h22.jpg)
(d)  
*Hình 10.22: Pulse generators*

| ![Hình 10.28(a) A\\|200](images/h28a.jpg) | ![Hình 10.28(b) B\\|200](images/h28b.jpg) |
| :---: | :---: |
| (a) | (b) |

![Hình 10.28(c) C|350](images/h28c.jpg)

(c) Short plain label

*Hình 10.28: Asymmetric figure with plain sublabel*

![Hình 10.30 Standalone|300](images/h30.jpg)

(a) Đây là một câu văn đầy đủ giải thích hình vẽ và kết thúc bằng dấu chấm.
""",
        encoding="utf-8",
    )

    out_path = tmp_path / "plain_sublabels.html"
    build_html(md_path, out_path, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer()))

    soup = BeautifulSoup(out_path.read_text(encoding="utf-8"), "html.parser")

    fig18 = soup.select_one("figure#hinh-10-18")
    assert fig18 is not None
    assert fig18.select_one(".fig-sublabel").get_text(strip=True) == "(a)"
    assert "Hình 10.18:" in fig18.select_one("figcaption").get_text()

    fig22 = soup.select_one("figure#hinh-10-22")
    assert fig22 is not None
    assert fig22.select_one(".fig-sublabel").get_text(strip=True) == "(d)"
    assert "Hình 10.22:" in fig22.select_one("figcaption").get_text()

    fig28 = soup.select_one("figure#hinh-10-28 .fig-group-rows")
    assert fig28 is not None
    subs28 = [s.get_text(strip=True) for s in soup.select("figure#hinh-10-28 .fig-sublabel")]
    assert subs28 == ["(a)", "(b)", "(c) Short plain label"]
    assert "Hình 10.28:" in soup.select_one("figure#hinh-10-28 figcaption").get_text()

    # Prose sentence starting with (a) must remain a <p>, not a .fig-sublabel
    fig30 = soup.select_one("figure#hinh-10-30")
    assert fig30 is not None
    assert fig30.select_one(".fig-sublabel") is None
    assert any("Đây là một câu văn đầy đủ" in p.get_text() for p in soup.find_all("p"))

    report = verify_html(out_path, md_path=md_path)
    assert report.passed, f"verify_html failed: {report.errors}"


def test_real_katex_build_if_installed(tmp_path: Path) -> None:
    """Run real KaTeX -> MathML build when offline KaTeX is cached and readable."""
    cache_dir = get_katex_cache_dir()
    if not is_katex_installed(cache_dir):
        pytest.skip("Offline KaTeX not pre-installed in cache dir")
    katex_entry = cache_dir / "node_modules" / "katex" / "dist" / "katex.mjs"
    try:
        if not katex_entry.is_file():
            pytest.skip("Offline KaTeX dist/katex.mjs not accessible in this environment")
        katex_entry.read_bytes()[:16]
    except OSError:
        pytest.skip("Offline KaTeX cache is not readable inside sandbox")

    md_path = tmp_path / "real_math.md"
    md_path.write_text(
        """---
title: "Real KaTeX Test"
cssclasses: [textbook]
---

# Real KaTeX Test

Inline $V_{DD} = 1.0\\ \\mathrm{V}$ and currency \\$5.

$$
E = mc^2 \\tag{1.1}
$$
""",
        encoding="utf-8",
    )
    out_path = tmp_path / "real_math.html"
    build_html(md_path, out_path, opts=HtmlBuildOptions(auto_install_katex=False))
    report = verify_html(out_path, md_path=md_path)
    assert report.passed, f"Real KaTeX verify_html failed: {report.errors}"
    assert report.stats["math_elements"] >= 2


# ---------------------------------------------------------------------------
# 4. Regression & Unit Tests for P0 / P1 / P2 Hardening
# ---------------------------------------------------------------------------


def test_extract_latex_tag_even_backslash_guard() -> None:
    # Odd preceding backslash (\\tag{x}) is LaTeX newline + literal "tag{x}", NOT \tag
    cleaned_esc, tag_esc = extract_latex_tag(r"a = b \\tag{not-a-tag}")
    assert tag_esc is None
    assert r"\\tag{not-a-tag}" in cleaned_esc

    # Even preceding backslashes (\\\tag{8.1}) IS newline \\ followed by real \tag{8.1}
    cleaned_real, tag_real = extract_latex_tag(r"a = b \\\tag{8.1}")
    assert tag_real == "8.1"
    assert cleaned_real == r"a = b \\"


def test_discover_js_runtime_preferred_and_fnm_exec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import mineru_md.html.katex_runner as kr

    fake_node = tmp_path / ("node.exe" if os.name == "nt" else "node")
    fake_bun = tmp_path / ("bun.exe" if os.name == "nt" else "bun")
    fake_fnm = tmp_path / ("fnm.exe" if os.name == "nt" else "fnm")
    for p in (fake_node, fake_bun, fake_fnm):
        p.write_text("", encoding="utf-8")

    monkeypatch.setattr(kr, "_probe_version", lambda exe: "1.4.5" if "bun" in exe.name else "v22.0.0")
    monkeypatch.setattr(kr, "_probe_fnm_exec_version", lambda exe: "v20.11.0")
    monkeypatch.setattr(kr, "_fnm_candidate_roots", lambda: [tmp_path / "empty_fnm"])

    # Prefer bun via MINERU_JS_RUNTIME env var
    monkeypatch.setenv("MINERU_JS_RUNTIME", "bun")
    monkeypatch.setattr(
        kr.shutil,
        "which",
        lambda name: str(fake_node) if name == "node" else (str(fake_bun) if name == "bun" else None),
    )
    rt_bun = discover_js_runtime()
    assert rt_bun is not None and rt_bun.kind == "bun"

    # Fallback to fnm-exec when PATH node and fnm installed binaries are absent
    monkeypatch.delenv("MINERU_JS_RUNTIME", raising=False)
    monkeypatch.setattr(
        kr.shutil,
        "which",
        lambda name: str(fake_fnm) if name == "fnm" else (str(fake_bun) if name == "bun" else None),
    )
    rt_fnm = discover_js_runtime()
    assert rt_fnm is not None
    assert rt_fnm.kind == "fnm-exec"
    assert rt_fnm.version == "v20.11.0"
    assert rt_fnm.run_script_cmd(Path("x.mjs"), "arg1")[:5] == [
        str(fake_fnm),
        "exec",
        "--using=default",
        "--",
        "node",
    ]


def test_katex_batch_renderer_error_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess
    import mineru_md.html.katex_runner as kr

    cache = tmp_path / "katex_cache"
    pkg = cache / "node_modules" / "katex" / "package.json"
    pkg.parent.mkdir(parents=True, exist_ok=True)
    pkg.write_text('{"name":"katex"}', encoding="utf-8")

    rt = JsRuntime(kind="node", executable=Path("node"), version="v22.0.0", source="mock")
    renderer = KaTeXBatchRenderer(runtime=rt, cache_dir=cache, auto_install=False, timeout=5)

    # 1. TimeoutExpired wrapped cleanly in RuntimeError
    def _raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["node"], timeout=5)

    monkeypatch.setattr(kr.subprocess, "run", _raise_timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        renderer.render_batch([("x", False)])

    # 2. Non-zero exit code
    monkeypatch.setattr(
        kr.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(["node"], 1, stdout="", stderr="boom"),
    )
    with pytest.raises(RuntimeError, match="boom"):
        renderer.render_batch([("x", False)])

    # 3. Malformed JSON stdout
    monkeypatch.setattr(
        kr.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(["node"], 0, stdout="{not-json", stderr=""),
    )
    with pytest.raises(RuntimeError, match="invalid JSON"):
        renderer.render_batch([("x", False)])

    # 4. Length mismatch
    monkeypatch.setattr(
        kr.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(["node"], 0, stdout="[]", stderr=""),
    )
    with pytest.raises(RuntimeError, match="length mismatch"):
        renderer.render_batch([("x", False)])

    # 5. Per-expression KaTeXRenderError
    monkeypatch.setattr(
        kr.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            ["node"], 0, stdout='[{"ok": false, "error": "Undefined control sequence"}]', stderr=""
        ),
    )
    with pytest.raises(KaTeXRenderError) as exc_info:
        renderer.render_batch([(r"\badcmd", False)])
    assert len(exc_info.value.failures) == 1


def test_ensure_katex_and_install_katex_cache_external_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess
    import mineru_md.html.katex_runner as kr

    target = tmp_path / "ext_cache"
    node_dir = tmp_path / "node_bin"
    node_dir.mkdir()
    node_exe = node_dir / ("node.exe" if os.name == "nt" else "node")
    npm_exe = node_dir / ("npm.cmd" if os.name == "nt" else "npm")
    node_exe.write_text("", encoding="utf-8")
    npm_exe.write_text("", encoding="utf-8")

    captured: dict[str, object] = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["cwd"] = kwargs.get("cwd")
        captured["env_path"] = kwargs.get("env", {}).get("PATH", "")
        pkg = target / "node_modules" / "katex" / "package.json"
        pkg.parent.mkdir(parents=True, exist_ok=True)
        pkg.write_text('{"name":"katex"}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(kr.subprocess, "run", _fake_run)
    rt = JsRuntime(kind="node", executable=node_exe, version="v22.0.0", npm_executable=npm_exe, source="fnm")
    ok, msg = install_katex_cache(katex_dir=target, js_runtime=rt)
    assert ok, msg
    assert (target / "package.json").is_file()
    assert captured["cwd"] == str(target)
    assert str(node_dir) in str(captured["env_path"]).split(os.pathsep)[0]
    assert "--prefix" in captured["cmd"]


def test_check_js_syntax_valid_and_invalid() -> None:
    try:
        rt = resolve_js_runtime()
    except RuntimeError:
        pytest.skip("No Node/Bun runtime available")

    ok1, err1 = check_js_syntax("const x = 1 + 2; function f(a) { return a * x; }", runtime=rt)
    assert ok1, err1

    ok2, err2 = check_js_syntax("function broken( { return 1; }", runtime=rt)
    assert not ok2
    assert err2


def test_builder_escaped_dollar_and_backticks_inside_inline_math(tmp_path: Path) -> None:
    md_path = tmp_path / "math_dollar.md"
    md_path.write_text(
        """---
title: "Math Escapes"
cssclasses: [textbook]
---

# Math Escapes

Cost $\\text{\\$100}$ and quote $\\text{``hi''}$ and prose \\$50 and code `add $1, $2`.
""",
        encoding="utf-8",
    )
    fake = _FakeKaTeXRenderer()
    out_path = tmp_path / "math_dollar.html"
    build_html(md_path, out_path, opts=HtmlBuildOptions(renderer=fake))

    compiled_exprs = [expr for expr, _ in fake.batch_calls[0]]
    assert r"\text{\$100}" in compiled_exprs
    assert r"\text{``hi''}" in compiled_exprs
    assert not any("MINERU_" in e for e in compiled_exprs)

    html_text = out_path.read_text(encoding="utf-8")
    assert "@@MINERU_" not in html_text
    assert '<span class="no-math">$</span>50' in html_text
    report = verify_html(out_path, md_path=md_path)
    assert report.passed, f"verify_html failed: {report.errors}"


def test_builder_list_no_double_parse_and_nested_blocks(tmp_path: Path) -> None:
    md_path = tmp_path / "lists.md"
    md_path.write_text(
        """---
title: "List Regression"
cssclasses: [textbook]
---

# List Regression

1. Configure `_var_`, `a*b*c`, `~~del~~`, and escaped 2\\*3\\*4 with $V_{DD}$.

    $$
    I_D = k (V_{GS} - V_t)^2 \\tag{2.1}
    $$

    ```spice
    Vdd vdd gnd 1.0
    ```

2. Second item.
""",
        encoding="utf-8",
    )
    out_path = tmp_path / "lists.html"
    build_html(md_path, out_path, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer()))
    html_text = out_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    # Inline code must NOT have <em> or <s> injected by second Markdown pass
    codes = {c.get_text(): str(c) for c in soup.find_all("code")}
    assert codes["_var_"] == "<code>_var_</code>"
    assert codes["a*b*c"] == "<code>a*b*c</code>"
    assert codes["~~del~~"] == "<code>~~del~~</code>"
    assert "2*3*4" in soup.get_text()
    assert "<em>3</em>" not in html_text

    # 4-space indented $$ must render as .math-display.eq-row, NOT <pre><code>
    eq = soup.select_one("#eq-2-1.math-display.eq-row.has-eq-num")
    assert eq is not None
    assert eq.find_parent("pre") is None

    # Fenced code block inside list item rendered as .code-block
    assert len(soup.select(".code-block")) == 1

    report = verify_html(out_path, md_path=md_path)
    assert report.passed, f"verify_html failed: {report.errors}"


def test_builder_table_norms_and_separators(tmp_path: Path) -> None:
    md_path = tmp_path / "tables.md"
    md_path.write_text(
        """---
title: "Table Norms"
cssclasses: [textbook]
---

# Table Norms

**Bảng 1.1:** Ma trận chuẩn

| Ký hiệu | Mã | Ghi chú |
| - | :-: | -: |
| $\\|x\\|_2$ | ``a | b`` | prose \\| pipe |
| $$a + b$$ | `c \\| d` | ok |
""",
        encoding="utf-8",
    )
    fake = _FakeKaTeXRenderer()
    out_path = tmp_path / "tables.html"
    build_html(md_path, out_path, opts=HtmlBuildOptions(renderer=fake))

    compiled_exprs = [expr for expr, _ in fake.batch_calls[0]]
    assert r"\|x\|_2" in compiled_exprs
    assert "a + b" in compiled_exprs

    soup = BeautifulSoup(out_path.read_text(encoding="utf-8"), "html.parser")
    tbl = soup.select_one("table.data-table")
    assert tbl is not None
    assert "prose | pipe" in tbl.get_text()
    code_texts = [c.get_text() for c in tbl.find_all("code")]
    assert "a | b" in code_texts
    assert "c | d" in code_texts

    report = verify_html(out_path, md_path=md_path)
    assert report.passed, f"verify_html failed: {report.errors}"


def test_builder_display_math_trailing_text_headings_tables_images_footnotes(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    (img_dir / "fig 1#a.png").write_bytes(b"\xff\xd8\xff\xd9")
    (img_dir / "sym.png").write_bytes(b"\xff\xd8\xff\xd9")

    md_path = tmp_path / "edge_cases.md"
    md_path.write_text(
        """---
title: "Edge Cases"
chapter: "8"
cssclasses: [textbook]
---

# Edge Cases

## 8.1 Tín hiệu RESET#

$$x = 1 \\tag{8.1}$$ là công thức nội dòng và đoạn sau vẫn còn nguyên.

$$$$

Văn bản sau dòng đô la rỗng.

##### Chi tiết cấp 5

###### Chi tiết cấp 6

**Bảng 8.1** cho thấy một đoạn văn bản thông thường (không phải chú thích bảng).

![Hình 8.1 Sơ đồ|300](<images/fig 1#a.png>)

*Hình 8.1: Ảnh có khoảng trắng và dấu thăng*

Biểu tượng nội dòng ![ký hiệu|32](images/sym.png) trong câu.

**Bảng 8.2:** Bảng HTML có colspan

<table>
  <tr><td colspan="2"><b>$V_{DD}$</b> và *nghiêng*</td></tr>
</table>

*Hình 8.2: Bảng pitch*

<table>
  <tr><td>Unclosed table must not swallow rest of doc

Đoạn văn vẫn còn sau bảng lỗi.

[^1]: Chú thích mồ côi chưa được tham chiếu.
""",
        encoding="utf-8",
    )
    out_path = tmp_path / "edge_cases.html"
    build_html(
        md_path,
        out_path,
        opts=HtmlBuildOptions(
            renderer=_FakeKaTeXRenderer(),
            storage_key="bad'</script>\nkey",
        ),
    )
    html_text = out_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    # Heading keeps active-low '#'
    h2 = soup.find("h2")
    assert h2 is not None and "RESET#" in h2.get_text()
    # H5 & H6 rendered properly (not literal #####)
    assert soup.find("h5") is not None and "Chi tiết cấp 5" in soup.find("h5").get_text()
    assert soup.find("h6") is not None and "Chi tiết cấp 6" in soup.find("h6").get_text()
    # Trailing text after inline $$...$$ preserved, and inline \tag rendered as .eq-num
    assert "là công thức nội dòng" in html_text
    assert "Văn bản sau dòng đô la rỗng" in html_text
    assert soup.select_one("#eq-8-1 .eq-num") is not None
    # Spaced + '#' image URL percent-encoded, and inline image parsed width="32" + data-zoomable
    imgs = soup.select("article img")
    assert any(img.get("src") == "images/fig%201%23a.png" for img in imgs)
    inline_img = next(img for img in imgs if img.get("src") == "images/sym.png")
    assert inline_img.get("width") == "32"
    assert inline_img.has_attr("data-zoomable")
    assert "|" not in inline_img.get("alt", "")
    # Raw HTML table preserved <b>, rendered $V_{DD}$ & *nghiêng*, and kept BOTH captions
    assert soup.select_one("figure.fig-pitch .table-caption") is not None
    assert soup.select_one("figure.fig-pitch figcaption") is not None
    assert soup.select_one("figure.fig-pitch td b math") is not None
    assert soup.select_one("figure.fig-pitch td em") is not None
    # Unclosed <table> did not swallow final paragraph
    assert "Đoạn văn vẫn còn sau bảng lỗi" in html_text
    # Orphan footnote has NO broken .fn-backref
    assert soup.select_one("a.fn-backref") is None
    # storage_key safely escaped (no raw </script> breakout)
    assert "bad'</script>" not in html_text

    # Also verify string chapter="8" produces mineru-ch08-theme when storage_key is None
    out2 = tmp_path / "edge_cases_key.html"
    build_html(md_path, out2, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer()))
    assert 'data-storage-key="mineru-ch08-theme"' in out2.read_text(encoding="utf-8")


def test_verify_markdown_p0_p1_loopholes_and_fps(tmp_path: Path) -> None:
    # 1. Unclosed code fence MUST fail balanced_code_fences
    unclosed = tmp_path / "unclosed.md"
    unclosed.write_text(
        """---
title: "Unclosed Fence"
cssclasses: [textbook]
---

# Unclosed Fence

```spice
Vdd vdd gnd 1.0
Unbalanced $math and ![missing](images/nope.png)
""",
        encoding="utf-8",
    )
    rep_unclosed = verify_markdown(unclosed)
    assert not rep_unclosed.passed
    assert "balanced_code_fences" in {c.name for c in rep_unclosed.checks if not c.passed}

    # 2. Plain raw HTML <table> fails no_raw_html_tables, while colspan <table> passes
    raw_tbl = tmp_path / "raw_tbl.md"
    raw_tbl.write_text(
        """---
title: "Raw Table"
cssclasses: [textbook]
---

# Raw Table

<table><tr><td>Plain</td></tr></table>
""",
        encoding="utf-8",
    )
    rep_tbl = verify_markdown(raw_tbl)
    assert not rep_tbl.passed
    assert "no_raw_html_tables" in {c.name for c in rep_tbl.checks if not c.passed}
    assert verify_markdown(raw_tbl, check_html_tables=False).passed

    colspan_tbl = tmp_path / "colspan_tbl.md"
    colspan_tbl.write_text(
        """---
title: "Colspan Table"
cssclasses: [textbook]
---

# Colspan Table

<table><tr><td colspan="2">Merged</td></tr></table>
""",
        encoding="utf-8",
    )
    assert verify_markdown(colspan_tbl).passed

    # 3. Source parity catches dropped images
    src_img = tmp_path / "src_img.md"
    src_img.write_text(
        "# Ch 1\n\n![A](images/a.png)\n\n![B](images/b.png)\n\nLong text " + ("word " * 50),
        encoding="utf-8",
    )
    (tmp_path / "images").mkdir(exist_ok=True)
    (tmp_path / "images" / "a.png").write_bytes(b"\xff\xd8\xff\xd9")
    out_img = tmp_path / "out_img.md"
    out_img.write_text(
        "---\ntitle: Ch 1\ncssclasses: [textbook]\n---\n\n# Ch 1\n\n![A](images/a.png)\n\nLong text "
        + ("word " * 50),
        encoding="utf-8",
    )
    rep_img_parity = verify_markdown(out_img, source_path=src_img)
    assert not rep_img_parity.passed
    assert "parity_images" in {c.name for c in rep_img_parity.checks if not c.passed}

    # 4. Edge-case checks: false-positive guards + tightened loopholes
    vault = tmp_path / "vault"
    ch_dir = vault / "chapters"
    ch_dir.mkdir(parents=True)
    (vault / "images").mkdir()
    (vault / "images" / "vault_only.png").write_bytes(b"\xff\xd8\xff\xd9")

    good_edge = ch_dir / "good_edge.md"
    good_edge.write_text(
        """---
title: "Good Edge"
cssclasses: [textbook]
---

# Good Edge

## 1.0 Overview

## 1.1 Main

### 3.3 V Power Supply

Prose with a == 1 and b == 2 and math $a \\\\$ ok.

![Vault Only](images/vault_only.png)
""",
        encoding="utf-8",
    )
    rep_good = verify_markdown(good_edge, vault_root=vault)
    assert rep_good.passed, f"Unexpected errors: {rep_good.errors}"
    assert any("image_links_relative_to_md" in w for w in rep_good.warnings)

    bad_edge = ch_dir / "bad_edge.md"
    bad_edge.write_text(
        """---
title: "Bad Edge"
cssclasses: [textbook]
---

# Bad Edge

## 1.1.1 Mis-leveled

Text with $unclosed $$
a = $b$
$$

$$
\\begin{split}
x &= 1 \\tag{1.1}
\\end{split}
$$

> | Col1 | Col2 |
> | - | - |
> | $|x|$ | ok |

<div style="color:red">bad</div>

![[missing_wiki.png]]

![Spaced](<images/missing spaced.png>)
""",
        encoding="utf-8",
    )
    rep_bad = verify_markdown(bad_edge, vault_root=vault)
    assert not rep_bad.passed
    failed = {c.name for c in rep_bad.checks if not c.passed}
    assert "section_continuity" in failed
    assert "balanced_math_delimiters" in failed
    assert "no_tag_inside_env" in failed
    assert "no_unescaped_pipe_in_table_math" in failed
    assert "no_html_color_or_highlight" in failed
    assert "image_links_exist" in failed


def test_verify_html_p0_p1_checks_and_negative_parity(tmp_path: Path) -> None:
    # 1. Missing images, leaked placeholders, --offline-strict, empty TOC, expanded raw LaTeX
    bad_html = tmp_path / "bad_gate2.html"
    bad_html.write_text(
        """<!DOCTYPE html>
<html>
<head>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro">
  <style>
    @import url("https://cdn.example.com/extra.css");
    body { color: black; }
  </style>
</head>
<body>
  <aside><ul id="toc-list"></ul></aside>
  <article>
    <h1 id="title">Title<a class="heading-anchor" href="#broken-anchor">#</a></h1>
    <p>Leaked @@MINERU_DOL_0@@ and \\infty and \\rightarrow</p>
    <math><mtext>$100</mtext></math>
    <img src="images/does_not_exist.png" alt="missing">
    <img src="" alt="empty">
  </article>
</body>
</html>
""",
        encoding="utf-8",
    )
    rep_strict = verify_html(bad_html, offline_strict=True)
    assert not rep_strict.passed
    failed = {c.name for c in rep_strict.checks if not c.passed and c.severity == "error"}
    assert "html_images_exist" in failed
    assert "zero_leaked_placeholders" in failed
    assert "offline_strict_no_external" in failed
    assert "zero_raw_latex" in failed
    assert "toc_anchors_valid" in failed

    # Confirm valid <math><mtext>$100</mtext></math> alone does NOT trigger zero_raw_latex
    clean_mtext = tmp_path / "clean_mtext.html"
    clean_mtext.write_text(
        """<!DOCTYPE html><html><head><style>body{}</style></head><body>
        <article><h1 id="t">T</h1><p><span class="math-inline"><math><mtext>$100</mtext></math></span></p></article>
        </body></html>""",
        encoding="utf-8",
    )
    rep_mtext = verify_html(clean_mtext, offline_strict=True)
    assert rep_mtext.passed, f"Unexpected FP on <mtext>$100</mtext>: {rep_mtext.errors}"

    # 2. Negative parity test with md_path (dropped elements caught!)
    (tmp_path / "images").mkdir(exist_ok=True)
    (tmp_path / "images" / "a.png").write_bytes(b"\xff\xd8\xff\xd9")
    src_md = tmp_path / "parity_src.md"
    src_md.write_text(
        """---
title: "Parity Test"
cssclasses: [textbook]
---

# Parity Test

## 1.1 Section

Inline $x = 1$.

> [!info] Note
> Info callout.

> [!vi-du] Ví dụ 1.1
> Example body.

![Hình 1.1|300](images/a.png)

*Hình 1.1: Caption*

**Bảng 1.1:** Table caption

| A | B |
| - | - |
| 1 | 2 |

```spice
.end
```

## Bài tập

**1.1.** Do it[^1].

[^1]: Footnote.
""",
        encoding="utf-8",
    )
    # Build full HTML -> must PASS parity 100% (including [!vi-du], [!info], and math parity!)
    full_html = tmp_path / "parity_full.html"
    build_html(
        src_md,
        full_html,
        opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True),
    )
    rep_full = verify_html(full_html, md_path=src_md, offline_strict=True)
    assert rep_full.passed, f"Full parity failed: {rep_full.errors}"

    # Empty HTML against src_md -> MUST fail EVERY parity check
    empty_html = tmp_path / "parity_empty.html"
    empty_html.write_text(
        "<!DOCTYPE html><html><head><style>body{}</style></head><body><article></article></body></html>",
        encoding="utf-8",
    )
    rep_empty = verify_html(empty_html, md_path=src_md)
    assert not rep_empty.passed
    failed_parity = {c.name for c in rep_empty.checks if not c.passed}
    for expected_fail in (
        "parity_images",
        "parity_captions",
        "parity_tables",
        "parity_headings",
        "parity_callouts",
        "parity_examples",
        "parity_footnotes",
        "parity_code_blocks",
        "parity_exercises",
        "parity_math",
    ):
        assert expected_fail in failed_parity, f"Missing negative parity detection: {expected_fail}"


# ---------------------------------------------------------------------------
# 5. Live-discovered Verification & HTML Builder Regression Tests (Ch 1-3)
# ---------------------------------------------------------------------------


def test_verify_markdown_spaced_dot_headings_no_false_gap(tmp_path: Path) -> None:
    # Spaced-dot heading at right level must NOT trigger false missing-section gap
    ok_spaced = tmp_path / "ok_spaced.md"
    ok_spaced.write_text(
        """---
title: "Spaced Dot Heading"
cssclasses: [textbook]
---

# Chương 3: Logic tuần tự

## 3.1 Mở đầu

## 3.2 Chốt và Flip-Flop

### 3 . 2 . 1 Chốt SR

### 3.2.2 Chốt D
""",
        encoding="utf-8",
    )
    rep_ok = verify_markdown(ok_spaced)
    assert rep_ok.passed, f"Unexpected false-positive on spaced-dot heading: {rep_ok.errors}"

    # Mis-leveled spaced-dot heading flags mis-leveling ONLY, NOT a missing-section gap
    mis_spaced = tmp_path / "mis_spaced.md"
    mis_spaced.write_text(
        """---
title: "Mis-leveled Spaced Dot"
cssclasses: [textbook]
---

# Chương 3: Logic tuần tự

## 3.1 Mở đầu

## 3.2 Chốt và Flip-Flop

## 3 . 2 . 1 Chốt SR

### 3.2.2 Chốt D
""",
        encoding="utf-8",
    )
    rep_mis = verify_markdown(mis_spaced)
    assert not rep_mis.passed
    sec_check = next(c for c in rep_mis.checks if c.name == "section_continuity")
    assert any("mis-leveled" in d and "### 3.2.1" in d for d in sec_check.details)
    assert not any("missing section" in d for d in sec_check.details)


def test_vietnamese_exercise_prompts_md_html_and_verify_parity(tmp_path: Path) -> None:
    src_md = tmp_path / "ch01_raw.md"
    src_md.write_text(
        """# Chapter 1

## 1.1 Intro

Text body """ + ("word " * 80) + """

## Exercises

Exercise 1.1 First.
Exercise 1.2 Second.
Exercise 1.3 Third.
Exercise 1.4 Fourth.
Problem 1.5 Fifth.
Exercise 1.6 Sixth.
Problem 1.7 Seventh.
1.8 Eighth.
Exercise 1.9 Ninth.
""",
        encoding="utf-8",
    )

    pol_md = tmp_path / "ch01_polished.md"
    pol_md.write_text(
        """---
title: "Chương 1: Từ số 0 đến số 1"
cssclasses: [textbook]
---

# Chương 1: Từ số 0 đến số 1

## 1.1 Giới thiệu

Text body """ + ("word " * 80) + """

## Bài tập

**Bài tập 1.1** Đổi các số thập phân sau sang nhị phân:

- **a)** 42
- **b)** 63

**Bài tập 1.2.** Tính giá trị thập phân của số bù 2.

**Bài tập 1.3:** Giải thích ý nghĩa bit dấu.

**Bài tập 1.4**: Tìm giá trị lớn nhất của số 8 bit.

**Câu hỏi 1.5** Tại sao hệ thập lục phân hữu ích?

**Exercise 1.6** Compute the propagation delay.

**Problem 1.7.** Prove De Morgan's theorem.

**1.8.** Classic numeric exercise prompt.

**Bài tập 1.9**

Mô tả chi tiết nằm ở đoạn riêng.
""",
        encoding="utf-8",
    )

    # Gate 1: verify-md counts all 9 exercises and passes source parity
    md_rep = verify_markdown(pol_md, source_path=src_md)
    assert md_rep.passed, f"verify_markdown failed: {md_rep.errors}"
    assert md_rep.stats["exercises"] == 9

    # Stage 4: build-html styles all 9 as .exercise-prompt and marks following sublist
    out_html = tmp_path / "ch01_polished.html"
    build_res = build_html(
        pol_md,
        out_html,
        opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True),
    )
    assert build_res.exercises_count == 9
    soup = BeautifulSoup(out_html.read_text(encoding="utf-8"), "html.parser")
    prompts = soup.select("p.exercise-prompt")
    assert len(prompts) == 9
    assert soup.select_one("ul.exercise-sublist") is not None

    # Gate 2: verify-html parity_exercises matches 9 == 9
    html_rep = verify_html(out_html, md_path=pol_md, offline_strict=True)
    assert html_rep.passed, f"verify_html failed: {html_rep.errors}"
    assert html_rep.stats["exercises"] == 9
    assert html_rep.stats["md_counts"]["exercises"] == 9


def test_verify_html_orphan_hinh_captions_parity(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in ("f1.png", "f2.png", "g1.png", "g2.png", "ex1.png"):
        (img_dir / name).write_bytes(b"\xff\xd8\xff\xd9")

    md_path = tmp_path / "orphan_captions.md"
    md_path.write_text(
        """---
title: "Chương 2: Orphan Captions"
cssclasses: [textbook]
---

# Chương 2: Orphan Captions

## 2.1 Các hình hợp lệ và chú thích mồ côi

*Figure 2.0: Chú thích mồ côi đứng sau tiêu đề trước đoạn văn*

Đoạn văn bản xen giữa làm ngắt liên kết.

![Hình 2.1|300](images/f1.png)

*Hình 2.1: Chú thích gắn với ảnh đơn*

![Hình 2.2|300](images/f2.png)

(a)

*Hình 2.2: Chú thích gắn với ảnh có nhãn con*

| ![A\\|200](images/g1.png) | ![B\\|200](images/g2.png) |
| :---: | :---: |
| (a) | (b) |

*Hình 2.3: Chú thích gắn với lưới hình*

| Đầu vào | Đầu ra |
| :---: | :---: |
| 0 | 1 |

*Hình 2.4: Chú thích gắn với bảng dữ liệu*

```verilog
module inv(input logic a, output logic y);
  assign y = ~a;
endmodule
```

*Hình 2.5: Chú thích gắn với khối mã*

> [!example] Ví dụ 2.1
> ![Hình 2.6|300](images/ex1.png)
>
> *Hình 2.6: Chú thích gắn với ảnh trong callout*

$$
Y = \\overline{A}
$$

*Hình 2.7: Chú thích gắn với công thức display math*

Đoạn văn bản thông thường khi ảnh gốc bị thiếu trong Stage 1.

*Hình 2.8: Chú thích mồ côi sau đoạn văn bản*

> | X | Y |
> | - | - |
> | 0 | 1 |

*Hình 2.9: Chú thích mồ côi nằm ngoài blockquote sau bảng trong blockquote*
""",
        encoding="utf-8",
    )

    out_html = tmp_path / "orphan_captions.html"
    build_html(
        md_path,
        out_html,
        opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True),
    )

    soup = BeautifulSoup(out_html.read_text(encoding="utf-8"), "html.parser")
    # 7 attached <figcaption> elements (2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7 on display math)
    assert len(soup.find_all("figcaption")) == 7
    assert soup.select_one("figure.fig-math#hinh-2-7 figcaption") is not None

    report = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert report.passed, f"verify_html failed on orphan captions: {report.errors}"
    assert report.stats["captions"] == 7
    assert report.stats["md_counts"]["captions"] == 7

    # Independent orphan <p> caption warning MUST catch the 3 true orphan captions (2.0, 2.8, 2.9)
    orphan_chk = next(c for c in report.checks if c.name == "no_orphan_p_captions")
    assert not orphan_chk.passed
    assert orphan_chk.severity == "warning"
    assert len(orphan_chk.details) == 3


# ---------------------------------------------------------------------------
# 6. Audit #8 P0 / P1 / P2 Fixes & Book Index Regression Tests
# ---------------------------------------------------------------------------


def test_p0_gfm_table_inline_code_pipe_unescape_and_html_gate(tmp_path: Path) -> None:
    md_path = tmp_path / "c_operators.md"
    md_path.write_text(
        """---
title: "Toán tử C và Verilog"
cssclasses: [textbook]
---

# Toán tử C và Verilog

| Toán tử | Ví dụ mã | Ghi chú |
| :--- | :--- | :--- |
| `\\|` | `y = a \\| b;` | Bitwise OR, norm $\\|x\\|_2$ |
| `\\|\\|` | `x \\|\\| y` | Logical OR |
| `\\|=` | `x \\|= y; // x = x \\| y` | Compound OR, path `C:\\temp\\log` |
| Verilog | `assign y = (state == S0 \\| state == S1);` | FSM output |
""",
        encoding="utf-8",
    )
    fake = _FakeKaTeXRenderer()
    out_html = tmp_path / "c_operators.html"
    build_html(md_path, out_html, opts=HtmlBuildOptions(renderer=fake, offline_strict=True))

    # Math norm \|x\|_2 must remain untouched
    compiled = [expr for expr, _ in fake.batch_calls[0]]
    assert r"\|x\|_2" in compiled

    soup = BeautifulSoup(out_html.read_text(encoding="utf-8"), "html.parser")
    code_texts = [c.get_text() for c in soup.select("table.data-table td code")]
    assert "|" in code_texts
    assert "y = a | b;" in code_texts
    assert "||" in code_texts
    assert "x || y" in code_texts
    assert "|=" in code_texts
    assert "x |= y; // x = x | y" in code_texts
    assert "assign y = (state == S0 | state == S1);" in code_texts
    assert r"C:\temp\log" in code_texts
    assert not any(r"\|" in t for t in code_texts)

    rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert rep.passed, f"verify_html failed: {rep.errors}"

    # Gate 2 must explicitly catch literal \| inside <td><code>...</code></td>
    broken_html = tmp_path / "broken_pipe.html"
    broken_html.write_text(
        "<!DOCTYPE html><html><head><style>body{}</style></head><body>"
        "<article><h1 id='t'>T</h1><table><tr><td><code>y = a \\| b;</code></td></tr></table></article>"
        "</body></html>",
        encoding="utf-8",
    )
    rep_bad = verify_html(broken_html, offline_strict=True)
    assert not rep_bad.passed
    assert "no_escaped_pipe_in_table_code" in {c.name for c in rep_bad.checks if not c.passed}


def test_p0_raw_html_table_math_xss_and_pitch_table_restriction(tmp_path: Path) -> None:
    md_path = tmp_path / "raw_table_fixes.md"
    md_path.write_text(
        """---
title: "Raw Table Fixes"
cssclasses: [textbook]
---

# Raw Table Fixes

<table>
  <tr><td colspan="2">Condition $a < b$ and $c > d$ with `x < y`</td></tr>
  <tr><td onclick="alert(1)"><script>alert('xss')</script><iframe src="https://evil.test"></iframe><a href="javascript:alert(1)">Link</a></td><td style="background:url(https://evil.test/bg.png)">Safe</td></tr>
</table>

*Hình 8.10: Two-way set associative cache contents*

<table class="pitch-table">
  <tr><td colspan="2">Pitch A</td></tr>
</table>

*Hình 8.11: VLSI pitch matching*
""",
        encoding="utf-8",
    )
    fake = _FakeKaTeXRenderer()
    out_html = tmp_path / "raw_table_fixes.html"
    build_html(md_path, out_html, opts=HtmlBuildOptions(renderer=fake, offline_strict=True))

    compiled = [expr for expr, _ in fake.batch_calls[0]]
    assert "a < b" in compiled
    assert "c > d" in compiled

    html_text = out_html.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    # XSS tags/attrs stripped completely
    assert soup.find("iframe") is None
    assert "alert('xss')" not in html_text
    assert "onclick=" not in html_text
    assert "javascript:" not in html_text
    assert "https://evil.test" not in html_text

    # Inline code with `<` preserved safely
    assert any(c.get_text() == "x < y" for c in soup.find_all("code"))

    # Non-pitch colspan table (Memory Systems cache) must NOT be hijacked into .pitch-table
    fig_cache = soup.select_one("#hinh-8-10")
    assert fig_cache is not None
    assert "table-block" in (fig_cache.get("class") or [])
    assert "fig-pitch" not in (fig_cache.get("class") or [])
    assert fig_cache.select_one("table.data-table") is not None
    assert fig_cache.select_one("table.pitch-table") is None

    # Explicit pitch-table retains .fig-pitch and .pitch-table
    fig_pitch = soup.select_one("#hinh-8-11")
    assert fig_pitch is not None
    assert "fig-pitch" in (fig_pitch.get("class") or [])
    assert fig_pitch.select_one("table.pitch-table") is not None

    rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert rep.passed, f"verify_html failed: {rep.errors}"


def test_p0_eprefix_appendix_captions_and_exercise_alignment(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in ("e9_1.png", "eA_1.png", "eC_1.png"):
        (img_dir / name).write_bytes(b"\xff\xd8\xff\xd9")

    md_path = tmp_path / "eprefix_app.md"
    md_path.write_text(
        """---
title: "Chương 9: Hệ thống I/O nhúng"
cssclasses: [textbook]
---

# Chương 9: Hệ thống I/O nhúng

## C.1 Giới thiệu

Hình e9.1 trình bày phần cứng hỗ trợ cho I/O ánh xạ bộ nhớ.

![p1|600](images/e9_1.png)

Hình e9.1 Phần cứng hỗ trợ cho I/O ánh xạ bộ nhớ

![p2|600](images/eA_1.png)

**Hình eA.1:** Khối phần cứng phụ lục

![p3|600](images/eC_1.png)

*Hình eC.1: Bản đồ bộ nhớ C*

Bảng eC.1 Độ lệch thanh ghi

| Thanh ghi | Địa chỉ |
| :--- | :--- |
| input_val | 0x00 |

## C.2 Chi tiết

### C.2.1 Mục con

## C.3 Bài tập

**4.1.** Bài tập số chuẩn.

**eC.1.** Bài tập phụ lục e-prefix.

**1.1*.** Bài tập gắn sao in đậm.

1.2* Bài tập gắn sao không in đậm.

Bài tập 2.28 Bài tập có tiền tố không in đậm.
""",
        encoding="utf-8",
    )

    md_rep = verify_markdown(md_path)
    assert md_rep.passed, f"verify_markdown failed: {md_rep.errors}"
    assert md_rep.stats["figures"] == 3
    assert md_rep.stats["tables"] == 1
    assert md_rep.stats["exercises"] == 5

    out_html = tmp_path / "eprefix_app.html"
    build_res = build_html(
        md_path,
        out_html,
        opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True),
    )
    assert build_res.exercises_count == 5

    soup = BeautifulSoup(out_html.read_text(encoding="utf-8"), "html.parser")
    figcaps = [fc.get_text(" ", strip=True) for fc in soup.find_all("figcaption")]
    assert len(figcaps) == 3
    assert any("Hình e9.1:" in c for c in figcaps)
    assert any("Hình eA.1:" in c for c in figcaps)
    assert any("Hình eC.1:" in c for c in figcaps)
    assert soup.select_one("p.table-caption") is not None
    assert "Bảng eC.1:" in soup.select_one("p.table-caption").get_text()
    # Prose `Hình e9.1 trình bày ...` remains a normal paragraph
    assert any("Hình e9.1 trình bày phần cứng" in p.get_text() for p in soup.find_all("p"))

    html_rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert html_rep.passed, f"verify_html failed: {html_rep.errors}"
    assert html_rep.stats["exercises"] == 5
    assert html_rep.stats["md_counts"]["exercises"] == 5
    assert html_rep.stats["captions"] == 4
    assert html_rep.stats["md_counts"]["captions"] == 4

    # Numbered numeric exercise heading `## 4.9 Bài tập` also triggers exercise parsing
    num_ex_md = tmp_path / "num_ex.md"
    num_ex_md.write_text(
        "---\ntitle: Ch4\ncssclasses: [textbook]\n---\n\n# Ch4\n\n## 4.9 Bài tập\n\n**4.1.** Solve.\n",
        encoding="utf-8",
    )
    num_ex_html = tmp_path / "num_ex.html"
    num_res = build_html(num_ex_md, num_ex_html, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True))
    assert num_res.exercises_count == 1
    num_rep = verify_html(num_ex_html, md_path=num_ex_md, offline_strict=True)
    assert num_rep.passed, f"verify_html failed on 4.9 Bài tập: {num_rep.errors}"
    assert num_rep.stats["exercises"] == 1

    # Appendix section gap (C.1 -> C.3 skipping C.2) must fail section_continuity
    gap_md = tmp_path / "app_gap.md"
    gap_md.write_text(
        "---\ntitle: App C\ncssclasses: [textbook]\n---\n\n# Phụ lục C\n\n## C.1 Intro\n\n## C.3 Skipped\n",
        encoding="utf-8",
    )
    rep_gap = verify_markdown(gap_md)
    assert not rep_gap.passed
    sec_check = next(c for c in rep_gap.checks if c.name == "section_continuity")
    assert not sec_check.passed
    assert any("C.2" in d for d in sec_check.details)


def test_p1_book_index_html_nested_flat_large_css_and_search(tmp_path: Path) -> None:
    from types import SimpleNamespace

    # Simulate a realistic chapter HTML with >55 KB <style> before <h1>
    big_css = "/* padding */ body { color: inherit; }\n" * 1600
    assert len(big_css) > 55_000

    ch1_dir = tmp_path / "chapters" / "ch01_intro"
    ch1_dir.mkdir(parents=True)
    ch1_html = ch1_dir / "Chương 01 - Từ số #0 đến số 1.html"
    ch1_html.write_text(
        f"<!DOCTYPE html><html><head><title>Chương 1: Từ số 0 đến số 1 — Book A</title>"
        f"<style>{big_css}</style></head><body><article>"
        f'<h1 id="c1">Chương 1: Từ số 0 đến số 1<a class="heading-anchor" href="#c1">#</a></h1>'
        f"</article></body></html>",
        encoding="utf-8",
    )

    ch2_dir = tmp_path / "chapters" / "appC_c"
    ch2_dir.mkdir(parents=True)
    ch2_html = ch2_dir / "Phụ lục C - Lập trình C?.html".replace("?", "_q")
    ch2_html.write_text(
        "<!DOCTYPE html><html><head><title>Phụ lục C — Book A</title><style>body{}</style></head>"
        "<body><article><h1>Phụ lục C: Lập trình C</h1></article></body></html>",
        encoding="utf-8",
    )

    manifest_riscv = SimpleNamespace(
        book_title="Digital Design and Computer Architecture: RISC-V Edition",
        authors=["Sarah L. Harris", "David Money Harris"],
        total_pages=600,
        detection_method="outline",
    )
    manifest_arm = SimpleNamespace(
        book_title="Digital Design and Computer Architecture: ARM Edition",
        authors=["Sarah L. Harris", "David Money Harris"],
        total_pages=600,
        detection_method="outline",
    )
    outcomes = [
        SimpleNamespace(
            chapter=SimpleNamespace(
                kind="chapter",
                number="1",
                title="From Zero to One",
                start_page_1based=1,
                end_page_1based=50,
                page_count=50,
            ),
            status="done",
            html_path=ch1_html,
            polished_md=None,
            translated_md=None,
        ),
        SimpleNamespace(
            chapter=SimpleNamespace(
                kind="appendix",
                number="C",
                title="C Programming",
                start_page_1based=550,
                end_page_1based=600,
                page_count=51,
            ),
            status="done",
            html_path=ch2_html,
            polished_md=None,
            translated_md=None,
        ),
    ]

    # 1. extract_chapter_display_title must scan past >55 KB CSS and return pure <h1>
    assert extract_chapter_display_title(outcomes[0]) == "Chương 1: Từ số 0 đến số 1"
    assert extract_chapter_display_title(outcomes[1]) == "Phụ lục C: Lập trình C"

    # 2. Nested layout (flat_layout=False) with offline_strict=True
    idx_nested = build_book_index_html(
        manifest_riscv,
        outcomes,
        tmp_path,
        offline_strict=True,
        flat_layout=False,
    )
    nested_html = idx_nested.read_text(encoding="utf-8")
    soup_nested = BeautifulSoup(nested_html, "html.parser")
    cards_nested = soup_nested.select("a.chapter-card")
    assert len(cards_nested) == 2
    assert cards_nested[0].select_one(".card-title").get_text(strip=True) == "Chương 1: Từ số 0 đến số 1"
    # '#' and spaces must be percent-encoded; '/' preserved
    href0 = cards_nested[0]["href"]
    assert href0.startswith("chapters/ch01_intro/")
    assert "%23" in href0 and " " not in href0
    assert "fonts.googleapis.com" not in nested_html
    assert "normalizeVi" in nested_html
    # Passes verify_html (CSS balance, JS syntax, offline-strict)
    rep_idx = verify_html(idx_nested, offline_strict=True)
    assert rep_idx.passed, f"index.html verify_html failed: {rep_idx.errors}"

    # 3. Flat Obsidian Vault layout (flat_layout=True) generates `./<percent_encoded_filename>.html`
    vault_dir = tmp_path / "vault_out"
    idx_flat = build_book_index_html(
        manifest_arm,
        outcomes,
        vault_dir,
        offline_strict=True,
        flat_layout=True,
    )
    soup_flat = BeautifulSoup(idx_flat.read_text(encoding="utf-8"), "html.parser")
    flat_hrefs = [a["href"] for a in soup_flat.select("a.chapter-card")]
    assert flat_hrefs[0].startswith("./") and "chapters/" not in flat_hrefs[0]
    assert "%23" in flat_hrefs[0] and " " not in flat_hrefs[0]
    assert flat_hrefs[1].startswith("./") and "chapters/" not in flat_hrefs[1]

    # 4. Storage key hashes FULL book_title (no collision on shared 40-char prefix!)
    key_riscv = soup_nested.find("html")["data-storage-key"]
    key_arm = soup_flat.find("html")["data-storage-key"]
    assert key_riscv != key_arm


def test_p1_p2_katex_runner_inline_ddollar_css_js_and_nfc_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import unicodedata
    import warnings
    import mineru_md.html.katex_runner as kr

    # 1. extract_latex_tag: multiple \tag{} in align preserved without double-numbering
    align_multi = r"\begin{align} a &= 1 \tag{1.1} \\ b &= 2 \tag{1.2} \end{align}"
    cleaned_multi, tag_multi = extract_latex_tag(align_multi)
    assert tag_multi is None
    assert r"\tag{1.1}" in cleaned_multi and r"\tag{1.2}" in cleaned_multi

    # 2. extract_latex_tag: LaTeX formatting inside \tag{\text{A}.1} stripped cleanly
    cleaned_a1, tag_a1 = extract_latex_tag(r"x = y \tag{\text{A}.1}")
    assert cleaned_a1 == "x = y"
    assert tag_a1 == "A.1"

    cleaned_c2, tag_c2 = extract_latex_tag(r"z = w \tag{(\mathrm{C}.2\text{a})}")
    assert cleaned_c2 == "z = w"
    assert tag_c2 == "C.2a"

    # 3. MINERU_KATEX_DIR inside .obsidian emits warning and ensure_katex refuses
    obs_cache = tmp_path / "MyVault" / ".obsidian" / "katex"
    monkeypatch.setenv("MINERU_KATEX_DIR", str(obs_cache))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = get_katex_cache_dir()
    assert got == obs_cache.resolve()
    assert any(".obsidian" in str(w.message) for w in caught)
    with pytest.raises(ValueError, match=r"\.obsidian"):
        ensure_katex(auto_install=False, cache_dir=obs_cache)

    # 4. Windows npm.cmd quoting helper safely quotes & and ^ metacharacters
    if os.name == "nt":
        rt = JsRuntime(
            kind="node",
            executable=tmp_path / "node.exe",
            version="v22.0.0",
            npm_executable=tmp_path / "npm.cmd",
            source="mock",
        )
        cmd_meta = kr._build_npm_install_cmd(rt, tmp_path / "R&D^Cache" / "katex")
        assert isinstance(cmd_meta, str)
        assert "cmd.exe /d /s /c" in cmd_meta
        assert '"--prefix"' not in cmd_meta and "--prefix" in cmd_meta
        assert "R&D^Cache" in cmd_meta

    # 5. Inline $$...$$ inside paragraph uses <span> (valid HTML5, no <div> inside <p>),
    #    \tag{\text{A}.1} renders clean (A.1) passing zero_raw_latex, and NFD path works.
    nfc_name = "Chương 01 - Ký hiệu.md"
    nfd_name = unicodedata.normalize("NFD", nfc_name)
    md_path = tmp_path / nfc_name
    md_path.write_text(
        """---
title: "Inline Display & Tag"
cssclasses: [textbook]
---

# Inline Display & Tag

Công thức $$x = 1$$ nằm giữa câu và phương trình sau có nhãn LaTeX:

$$
y = 2 \\tag{\\text{A}.1}
$$
""",
        encoding="utf-8",
    )
    out_html = tmp_path / "inline_disp.html"
    build_html(
        tmp_path / nfd_name,
        out_html,
        opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True),
    )
    html_text = out_html.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    # No invalid <div> inside <p>
    for p_el in soup.find_all("p"):
        assert p_el.find("div") is None, f"Invalid <div> inside <p>: {p_el}"
    assert soup.select_one("p span.math-display.math-display-inline") is not None

    # \tag{\text{A}.1} -> clean (A.1) with zero raw LaTeX
    eq_a1 = soup.select_one("#eq-a-1 .eq-num")
    assert eq_a1 is not None and eq_a1.get_text(strip=True) == "(A.1)"

    # Print CSS does NOT force break-inside: avoid on .callout-example/.code-block/.table-block
    assert "figure:not(.table-block)" in html_text
    assert ".callout-info, .callout-example, .code-block, .table-block {" in html_text

    # reader.js has normalizeVi, cloneWithoutIds, and beforeprint/afterprint handlers
    assert "normalizeVi" in html_text
    assert "cloneWithoutIds" in html_text
    assert "beforeprint" in html_text and "afterprint" in html_text

    rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert rep.passed, f"verify_html failed: {rep.errors}"


def test_p1_verify_gates_hardening(tmp_path: Path) -> None:
    # 1. verify-html offline_strict catches iframe, video, audio, source, srcset, svg image, inline style
    ext_html = tmp_path / "ext_leak.html"
    ext_html.write_text(
        """<!DOCTYPE html><html><head><style>body{}</style></head><body><article>
        <h1 id="t">T</h1>
        <iframe src="https://evil.test/embed"></iframe>
        <video src="https://evil.test/v.mp4" poster="https://evil.test/p.jpg"></video>
        <audio src="https://evil.test/a.mp3"></audio>
        <picture><source srcset="https://evil.test/s1.png 1x, https://evil.test/s2.png 2x"></picture>
        <img src="data:image/png;base64,AA==" srcset="https://evil.test/i.png 2x">
        <svg><image href="https://evil.test/svg.png" xlink:href="https://evil.test/svg2.png"></image></svg>
        <div style="background-image: url(https://evil.test/bg.png)">bg</div>
        </article></body></html>""",
        encoding="utf-8",
    )
    rep_ext = verify_html(ext_html, offline_strict=True)
    assert not rep_ext.passed
    off_chk = next(c for c in rep_ext.checks if c.name == "offline_strict_no_external")
    assert not off_chk.passed
    assert len(off_chk.details) >= 8

    # 2. verify-html zero_raw_latex catches expanded commands & excludes Windows paths
    win_ok_html = tmp_path / "win_paths.html"
    win_ok_html.write_text(
        """<!DOCTYPE html><html><head><style>body{}</style></head><body><article>
        <h1 id="t">T</h1>
        <p>Logs live at C:\\temp\\log, C:\\beta\\test, D:\\max\\val, and \\\\server\\share\\text.</p>
        </article></body></html>""",
        encoding="utf-8",
    )
    rep_win = verify_html(win_ok_html, offline_strict=True)
    assert rep_win.passed, f"False positive on Windows paths: {rep_win.errors}"

    for cmd in (
        r"\binom{n}{k}",
        r"\boxed{x}",
        r"\textbf{A}",
        r"\texttt{clk}",
        r"\xrightarrow{f}",
        r"\overset{?}{=}",
        r"\implies",
        r"\iff",
        r"\le",
        r"\ge",
        r"\ne",
        r"\cancel{x}",
        r"\boldsymbol{v}",
    ):
        bad_latex_html = tmp_path / "bad_latex.html"
        bad_latex_html.write_text(
            f"<!DOCTYPE html><html><head><style>body{{}}</style></head><body><article>"
            f"<h1 id='t'>T</h1><p>Leaked {cmd} here</p></article></body></html>",
            encoding="utf-8",
        )
        rep_l = verify_html(bad_latex_html, offline_strict=True)
        assert not rep_l.passed, f"zero_raw_latex missed {cmd}"
        assert "zero_raw_latex" in {c.name for c in rep_l.checks if not c.passed}

    # 3. verify-md false-positive fixes (C a==b and c==d, \\begin{aligned})
    fp_ok_md = tmp_path / "md_fp_ok.md"
    fp_ok_md.write_text(
        """---
title: "FP Guards"
cssclasses: [textbook]
---

# FP Guards

In C, a==b and c==d are equal.

$$
x = 1 \\\\begin{aligned}
y = 2 \\tag{1.1}
$$
""",
        encoding="utf-8",
    )
    rep_fp = verify_markdown(fp_ok_md)
    assert rep_fp.passed, f"Unexpected FP in verify_markdown: {rep_fp.errors}"

    # 4. verify-md new error & warning checks
    hard_bad_md = tmp_path / "md_hardening_bad.md"
    hard_bad_md.write_text(
        """---
title: "Hardening Defects"
cssclasses: [textbook]
---

# Hardening Defects

The board costs $40 and $80 depending on version[^99].

Trong trường hợp này, **process(**a, b, cin) leaks literal stars.

| A | B |
| --- | --- |
| 1 | 2 | 3 |

```javascript
y <= d1 when (s = '1') else d0;
```

```lisp
#include "EasyREDVIO.h"
int main(void) { return 0; }
```

```ini
addi sp, sp, -16
sw ra, 12(sp)
```
""",
        encoding="utf-8",
    )
    rep_hb = verify_markdown(hard_bad_md)
    assert not rep_hb.passed
    failed_errors = {c.name for c in rep_hb.checks if not c.passed and c.severity == "error"}
    failed_warns = {c.name for c in rep_hb.checks if not c.passed and c.severity == "warning"}
    assert "balanced_math_delimiters" in failed_errors
    assert "gfm_table_columns" in failed_errors
    assert "dangling_footnotes" in failed_errors
    assert "no_raw_bold_leaks" in failed_warns
    assert "suspicious_code_fence_langs" in failed_warns


# ---------------------------------------------------------------------------
# 7. Wave-1 Upgrades: Centered Tables, All Caption Positions, Safe Inline HTML,
#    Offline Syntax Highlighting, Dual-Language .code-pair & Verify Hardening
# ---------------------------------------------------------------------------


def test_wave1_centered_default_tables_and_vertical_borders(tmp_path: Path) -> None:
    from mineru_md.html._md_parse import is_gfm_separator

    assert is_gfm_separator("| --- | :--- | :---: | ---: |") == [
        "default",
        "left",
        "center",
        "right",
    ]

    md_path = tmp_path / "tables_align.md"
    md_path.write_text(
        """---
title: "Centered Truth Tables"
cssclasses: [textbook]
---

# Centered Truth Tables

| $A$ | $B$ | Minterm | Mô tả chi tiết |
| --- | --- | --- | --- |
| 0 | 0 | $\\overline{A}\\overline{B}$ | Đầu vào đều bằng không nên chọn minterm đầu tiên |
| 0 | 1 | $\\overline{A}B$ | Ngõ vào B bằng một |
| 1 | 0 | $A\\overline{B}$ | Ngõ vào A bằng một |
| 1 | 1 | $AB$ | Cả hai đầu vào đều bằng một |

*Hình 2.9: Minterm hai biến*

| Thanh ghi | Địa chỉ | Ghi chú |
| :--- | :---: | ---: |
| x0 | 0x00 | 0 |
""",
        encoding="utf-8",
    )

    out_html = tmp_path / "tables_align.html"
    build_html(md_path, out_html, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True))
    html_text = out_html.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    tables = soup.select("table.data-table")
    assert len(tables) == 2

    # Table 1 (bare `---`): cols 0, 1, 2 auto-centered on BOTH <th> and <td>; col 3 (prose > 24 chars) left-aligned
    t1_ths = tables[0].select("thead th")
    assert t1_ths[0]["style"] == "text-align: center;"
    assert t1_ths[1]["style"] == "text-align: center;"
    assert t1_ths[2]["style"] == "text-align: center;"
    assert t1_ths[3]["style"] == "text-align: left;"

    t1_first_row_tds = tables[0].select("tbody tr")[0].select("td")
    assert t1_first_row_tds[0]["style"] == "text-align: center;"
    assert t1_first_row_tds[1]["style"] == "text-align: center;"
    assert t1_first_row_tds[2]["style"] == "text-align: center;"
    assert t1_first_row_tds[3]["style"] == "text-align: left;"

    # Table 2 (explicit :--- / :---: / ---:): honored verbatim even when cells are short
    t2_ths = tables[1].select("thead th")
    assert t2_ths[0]["style"] == "text-align: left;"
    assert t2_ths[1]["style"] == "text-align: center;"
    assert t2_ths[2]["style"] == "text-align: right;"

    # CSS checks: no forced 520px min-width, crisp vertical column borders, centered tables & captions
    assert "min-width: min(520px, 100%)" not in html_text
    assert "border-right: 1px solid var(--border);" in html_text
    assert ".raw-html-table th:not(:last-child)" in html_text

    rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert rep.passed, f"verify_html failed: {rep.errors}"
    assert not rep.warnings


def test_wave1_all_four_caption_positions_and_prose_ref_guards(tmp_path: Path) -> None:
    from mineru_md.html._md_parse import parse_figure_caption, parse_table_caption

    # Prose-reference false-positive guards
    assert parse_figure_caption("Hình e9.13 (b) minh họa giao tiếp SPI nối tiếp.") is None
    assert parse_figure_caption("Hình e9.13(b) minh họa giao tiếp SPI nối tiếp.") is None
    assert parse_table_caption("Bảng 6.3 tóm tắt các lệnh nhảy có điều kiện của RISC-V.") is None
    assert parse_figure_caption("Hình 7.58 thêm khối phát hiện hazard vào datapath.") is None
    assert parse_table_caption("Bảng 8.2 sửa đổi sơ đồ ánh xạ bộ nhớ.") is None
    assert parse_figure_caption("Hình 3.47 xem xét thời gian thiết lập và giữ.") is None
    # Explicit colon captions remain valid even if starting with a verb
    assert parse_figure_caption("Hình 2.1: Minh họa mạch cổng đảo") == ("Hình", "2.1", "Minh họa mạch cổng đảo")

    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in ("above_img.png", "tbl_img.png", "merged.png", "adj1.png", "adj2.png"):
        (img_dir / name).write_bytes(b"\xff\xd8\xff\xd9")

    md_path = tmp_path / "all_captions.md"
    md_path.write_text(
        """---
title: "All Caption Positions"
cssclasses: [textbook]
---

# All Caption Positions

Hình e9.13 (b) minh họa giao tiếp SPI và Bảng 6.3 tóm tắt các lệnh.

Bảng 6.3 tóm tắt các lệnh nhảy có điều kiện.

Hình 6.7 Tập thanh ghi RISC-V

| Tên | Số |
| --- | --- |
| zero | x0 |

Hình 2.48 Chú thích hình nằm phía trên ảnh

![f248|400](images/above_img.png)

Bảng e9.6 Thanh ghi UART dưới dạng ảnh

![te96|500](images/tbl_img.png)

$$
1011_2 = 1 \\times 2^3 + 0 \\times 2^2 + 1 \\times 2^1 + 1 \\times 2^0 = 11_{10}
$$

Hình 1.4 Chuyển đổi số nhị phân sang thập phân

Hình 2.27 Ảnh ghép ba hình phần trên

![merged|680](images/merged.png)

*Hình 2.28: Ảnh ghép ba hình phần giữa*

Hình 2.29 Ảnh ghép ba hình phần dưới

Đoạn văn bản tiếp theo giải thích mạch ưu tiên.

![adj1|300](images/adj1.png)

*Hình 3.1: Chú thích dưới ảnh thứ nhất*

Hình 3.2 Chú thích trên ảnh thứ hai

![adj2|300](images/adj2.png)
""",
        encoding="utf-8",
    )

    out_html = tmp_path / "all_captions.html"
    build_html(md_path, out_html, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True))
    soup = BeautifulSoup(out_html.read_text(encoding="utf-8"), "html.parser")

    # 1. Pending Hình above table
    fig67 = soup.select_one("figure.table-block#hinh-6-7 p.table-caption")
    assert fig67 is not None and "Hình 6.7:" in fig67.get_text()

    # 2. Pending Hình above image (no trailing caption -> <figcaption>)
    fig248 = soup.select_one("figure.fig-single#hinh-2-48 figcaption")
    assert fig248 is not None and "Hình 2.48:" in fig248.get_text()

    # 3. Pending Bảng above image -> <p class="table-caption"> inside <figure>
    tbl_e96 = soup.select_one("figure.fig-single#bang-e9-6 p.table-caption")
    assert tbl_e96 is not None and "Bảng e9.6:" in tbl_e96.get_text()

    # 4. Trailing Hình after $$...$$ display math -> <figure class="fig-math">
    fig14 = soup.select_one("figure.fig-math#hinh-1-4")
    assert fig14 is not None
    assert fig14.select_one(".math-display") is not None
    assert fig14.select_one("figcaption") is not None and "Hình 1.4:" in fig14.select_one("figcaption").get_text()

    # 5. Merged 3-caption image: Hình 2.27 top .table-caption + Hình 2.28<br>Hình 2.29 bottom <figcaption>
    fig227 = soup.select_one("figure.fig-single#hinh-2-27")
    assert fig227 is not None
    assert "Hình 2.27:" in fig227.select_one("p.table-caption").get_text()
    fc228 = fig227.select_one("figcaption")
    assert fc228 is not None and fc228.find("br") is not None
    assert "Hình 2.28:" in fc228.get_text() and "Hình 2.29:" in fc228.get_text()

    # 6. Adjacent figures guard: Hình 3.2 above adj2 is NOT stolen by adj1!
    fig31 = soup.select_one("figure.fig-single#hinh-3-1 figcaption")
    fig32 = soup.select_one("figure.fig-single#hinh-3-2 figcaption")
    assert fig31 is not None and "Hình 3.2" not in fig31.get_text()
    assert fig32 is not None and "Hình 3.2:" in fig32.get_text()

    # Gate 2: 100% caption parity AND 0 orphan <p> captions!
    rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert rep.passed, f"verify_html failed: {rep.errors}"
    orphan_chk = next(c for c in rep.checks if c.name == "no_orphan_p_captions")
    assert orphan_chk.passed, f"Unexpected orphan captions: {orphan_chk.details}"
    assert rep.stats["captions"] == rep.stats["md_counts"]["captions"] == 8


def test_wave1_safe_inline_html_tags_defense_in_depth(tmp_path: Path) -> None:
    md_path = tmp_path / "inline_html_safety.md"
    md_path.write_text(
        """---
title: "Inline HTML Safety"
cssclasses: [textbook]
---

# Inline HTML Safety

<small><sup>1</sup>Đèn đen, bánh Twinkie và bia.</small>

Độ trễ <em>t_pd</em> và <strong>quan trọng</strong> với <b>đậm</b>, <i>nghiêng</i>, <u>gạch chân</u>.

Thử XSS: <small onclick="alert(1)">không an toàn</small> và thẻ chưa đóng <b>chưa đóng.
""",
        encoding="utf-8",
    )

    out_html = tmp_path / "inline_html_safety.html"
    build_html(md_path, out_html, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True))
    html_text = out_html.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    # Closed bare safe tags render as real DOM elements (never literal &lt;small&gt;)
    small_el = soup.select_one("article small")
    assert small_el is not None and small_el.find("sup") is not None
    assert "Đèn đen" in small_el.get_text()
    assert soup.select_one("article em") is not None
    assert soup.select_one("article strong") is not None
    assert soup.select_one("article b") is not None
    assert soup.select_one("article i") is not None
    assert soup.select_one("article u") is not None

    # Unsafe attribute & unclosed tag must NOT execute / open real DOM elements
    assert 'onclick="alert(1)"' not in str(soup.select("article small"))
    assert "&lt;small onclick=" in html_text
    assert "&lt;b&gt;chưa đóng" in html_text

    # Clean document with ONLY closed bare safe tags passes verify_html (including no_escaped_html_tags)
    clean_md = tmp_path / "inline_html_clean.md"
    clean_md.write_text(
        """---
title: "Clean Inline HTML"
cssclasses: [textbook]
---

# Clean Inline HTML

<small><sup>1</sup>Chú thích chân trang.</small>

Ký hiệu <em>t_pd</em> và <strong>tín hiệu</strong>.
""",
        encoding="utf-8",
    )
    clean_html = tmp_path / "inline_html_clean.html"
    build_html(clean_md, clean_html, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True))
    rep_clean = verify_html(clean_html, md_path=clean_md, offline_strict=True)
    assert rep_clean.passed, f"verify_html failed: {rep_clean.errors}"


def test_wave1_code_pair_syntax_highlighting_and_xss_escaping(tmp_path: Path) -> None:
    md_path = tmp_path / "dual_code.md"
    md_path.write_text(
        """---
title: "HDL & RISC-V Code Blocks"
cssclasses: [textbook]
---

# HDL & RISC-V Code Blocks

```systemverilog
// 2:1 mux in SystemVerilog
module mux2(input  logic [3:0] d0, d1,
            input  logic       s,
            output logic [3:0] y);
  assign y = s ? d1 : d0; // width = 4'b1111
endmodule
```

```vhdl
-- 2:1 mux in VHDL with <= and < operators
library IEEE; use IEEE.STD_LOGIC_1164.all;
entity mux2 is
  port(d0, d1: in  STD_LOGIC_VECTOR(3 downto 0);
       s:      in  STD_LOGIC;
       y:      out STD_LOGIC_VECTOR(3 downto 0));
end;
architecture synth of mux2 is
begin
  y <= d1 when (s = '1') else d0; -- check a < b & <script>alert(1)</script>
end;
```

*Hình 4.1: Bộ dồn kênh 2:1 viết bằng SystemVerilog và VHDL*

```c
#include <stdio.h>
int main(void) {
  int sum = 0;
  if (sum < 10 && sum >= 0) printf("ok\\n");
  return 0;
}
```

```riscv
# RISC-V Assembly loop
main:
  addi sp, sp, -16
  sw   ra, 12(sp)
  li   t0, 0x10
  ret
```

```python
@decorator
def add(x: int) -> int:
    # sum
    return x + 1
```

```bash
# Compile C to RISC-V
gcc -O2 "$SRC" -o out
```
""",
        encoding="utf-8",
    )

    out_html = tmp_path / "dual_code.html"
    res = build_html(md_path, out_html, opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True))
    assert res.code_blocks_count == 6

    html_text = out_html.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    # 2 dual-language .code-pair containers (hdl + isa); python + bash remain standalone
    hdl_pair = soup.select_one('figure.fig-code#hinh-4-1 .code-pair[data-pair="hdl"]')
    assert hdl_pair is not None
    hdl_blocks = hdl_pair.select(".code-block")
    assert len(hdl_blocks) == 2
    assert hdl_blocks[0]["data-lang"] == "systemverilog"
    assert hdl_blocks[0].select_one(".code-lang").get_text(strip=True) == "SystemVerilog"
    assert hdl_blocks[1]["data-lang"] == "vhdl"
    assert hdl_blocks[1].select_one(".code-lang").get_text(strip=True) == "VHDL"

    isa_pair = soup.select_one('.code-pair[data-pair="isa"]')
    assert isa_pair is not None
    isa_blocks = isa_pair.select(".code-block")
    assert len(isa_blocks) == 2
    assert isa_blocks[0]["data-lang"] == "c"
    assert isa_blocks[0].select_one(".code-lang").get_text(strip=True) == "C"
    assert isa_blocks[1]["data-lang"] == "riscv"
    assert isa_blocks[1].select_one(".code-lang").get_text(strip=True) == "RISC-V Assembly"

    assert len(soup.select(".code-pair")) == 2
    assert len(soup.select(".code-block")) == 6

    # Offline syntax highlighting tokens generated across languages (zero external JS!)
    assert hdl_blocks[0].select_one("span.tok-kw") is not None
    assert hdl_blocks[0].select_one("span.tok-type") is not None
    assert hdl_blocks[0].select_one("span.tok-num") is not None
    assert hdl_blocks[0].select_one("span.tok-cmt") is not None

    assert hdl_blocks[1].select_one("span.tok-kw") is not None
    assert hdl_blocks[1].select_one("span.tok-type") is not None
    assert hdl_blocks[1].select_one("span.tok-str") is not None
    assert hdl_blocks[1].select_one("span.tok-pp") is not None

    assert isa_blocks[0].select_one("span.tok-pp") is not None
    assert isa_blocks[1].select_one("span.tok-kw") is not None
    assert isa_blocks[1].select_one("span.tok-type") is not None

    # XSS & operator escaping safety: NO injected <script>alert(1)</script>, exact textContent preserved
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    vhdl_code_text = hdl_blocks[1].select_one("pre code").get_text()
    assert "y <= d1 when (s = '1') else d0;" in vhdl_code_text
    assert "<script>alert(1)</script>" in vhdl_code_text
    c_code_text = isa_blocks[0].select_one("pre code").get_text()
    assert "#include <stdio.h>" in c_code_text
    assert "if (sum < 10 && sum >= 0)" in c_code_text

    # Upgraded CSS tokens for dark/light code blocks & 2-col grid
    assert "--code-bg: #1b2030;" in html_text
    assert "--code-bg: #eef4fb;" in html_text
    assert "grid-template-columns: repeat(2, minmax(0, 1fr));" in html_text

    # Gate 2 parity_code_blocks counts 6 == 6 cleanly (including inside .code-pair!)
    rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert rep.passed, f"verify_html failed: {rep.errors}"
    assert rep.stats["code_blocks"] == 6
    assert rep.stats["md_counts"]["code_blocks"] == 6


def test_wave1_verify_md_and_html_gates_hardening(tmp_path: Path) -> None:
    # 1. verify-md: raw HTML inline tags, broken Boolean tables, mashed dual-lang fences,
    #    duplicate language headers, OCR code artifacts, punctuation-flanked bold, terminology calques & drift
    bad_md = tmp_path / "wave1_bad.md"
    bad_md.write_text(
        """---
title: "Wave 1 Gate Tests"
cssclasses: [textbook]
---

# Wave 1 Gate Tests

<small><sup>1</sup>Chú thích rò thẻ HTML.</small>

Dòng có <em>nghiêng</em> và <strong>đậm</strong> thô.

Trong mạch số, tín hiệu được khẳng định gây ra hiểm họa và đẩy bong bóng trong đường ống hóa.
Mỗi tiểu hạng và đại hạng trong bảng chân lý không khớp với bảng chân trị; bộ nhớ đệm khác với cache.
Tệp thanh ghi và bàn kiểm thử có bit bẩn, phạt trượt, mã hóa một-nóng, đầu nhỏ và cộng nhớ gợn sóng.

Khối **process(**$a, b$) bị rò dấu sao.

| Số | Tiên đề | Đối ngẫu | Tên |
| --- | --- | --- | --- |
| A2 | $0 = 1$ | $1 = 0$ | NOT |

| $A$ | $B$ | Minterm | Maxterm |
| --- | --- | --- | --- |
| 0 | 0 | $A B$ | $A + B$ |
| 0 | 1 | $A B$ | $A + B$ |
| 1 | 0 | $A B$ | $A + B$ |
| 1 | 1 | $A B$ | $A + B$ |

```txt
SystemVerilog                   VHDL
module inv(input logic a);      library IEEE;
endmodule                       entity inv is end;
```

```txt
High-Level Code
int f(int a) { return a + 1; }
RISC-V Assembly Code
addi a0, a0, 1
ret
```

```verilog
SystemVerilog
always_ff @(posedge clk)
  if (state = = S1) q <= d\u2009; // width\u20131
```
""",
        encoding="utf-8",
    )

    rep_md = verify_markdown(bad_md)
    assert not rep_md.passed
    failed_err = {c.name: c for c in rep_md.checks if not c.passed and c.severity == "error"}
    failed_warn = {c.name: c for c in rep_md.checks if not c.passed and c.severity == "warning"}

    assert "no_raw_html_inline_tags" in failed_err
    assert len(failed_err["no_raw_html_inline_tags"].details) >= 2

    assert "no_broken_boolean_tables" in failed_err
    bool_details = " ".join(failed_err["no_broken_boolean_tables"].details)
    assert "0 = 1" in bool_details
    assert "A B" in bool_details
    assert "A + B" in bool_details

    assert "no_raw_bold_leaks" in failed_warn
    assert "suspicious_code_fence_langs" in failed_warn
    fence_details = " ".join(failed_warn["suspicious_code_fence_langs"].details)
    assert "SystemVerilog + VHDL" in fence_details
    assert "High-Level C + RISC-V Assembly" in fence_details
    assert "duplicate language header" in fence_details
    assert "U+2009" in fence_details
    assert "U+2013" in fence_details
    assert "= =" in fence_details
    assert "SystemVerilog constructs" in fence_details

    assert "terminology_calques" in failed_warn
    term_details = " ".join(failed_warn["terminology_calques"].details)
    assert "tiểu hạng" in term_details
    assert "đại hạng" in term_details
    assert "được khẳng định" in term_details
    assert "hiểm họa" in term_details
    assert "bảng chân lý" in term_details and "bảng chân trị" in term_details
    assert "bộ nhớ đệm" in term_details and "cache" in term_details

    # 2. verify-md: valid overbarred Boolean tables & raw HTML table inner tags do NOT false-positive
    good_md = tmp_path / "wave1_good.md"
    good_md.write_text(
        """---
title: "Wave 1 Good"
cssclasses: [textbook]
---

# Wave 1 Good

**Bảng 1.1:** Tiên đề logic

| Số | Tiên đề | Đối ngẫu |
| :---: | :---: | :---: |
| A2 | $\\overline{0} = 1$ | $\\overline{1} = 0$ |

**Bảng 1.2:** Minterm hai biến

| $A$ | $B$ | Minterm |
| :---: | :---: | :---: |
| 0 | 0 | $\\overline{A}\\overline{B}$ |
| 0 | 1 | $\\overline{A}B$ |
| 1 | 0 | $A\\overline{B}$ |
| 1 | 1 | $AB$ |

**Bảng 1.3:** Bảng HTML gộp ô

<table>
  <tr><td colspan="2"><b>Cho phép trong bảng HTML</b><sup>1</sup> và H<sub>2</sub>O</td></tr>
</table>

Văn bản có `<em>inline code</em>` và `V<sub>0</sub>` cùng dấu<br>xuống dòng hợp lệ.
""",
        encoding="utf-8",
    )
    rep_good = verify_markdown(good_md)
    assert rep_good.passed, f"Unexpected verify_markdown failure: {rep_good.errors}"
    assert not rep_good.warnings, f"Unexpected warnings: {rep_good.warnings}"

    # 3. verify-html: no_escaped_html_tags (error) & no_orphan_p_captions (warning)
    bad_html = tmp_path / "wave1_bad.html"
    bad_html.write_text(
        """<!DOCTYPE html><html><head><style>body{}</style></head><body><article>
        <h1 id="t">T</h1>
        <p>&lt;small&gt;<sup>1</sup>Leaked small tag&lt;/small&gt;</p>
        <p>Leaked &lt;em&gt;italic&lt;/em&gt; and &lt;strong&gt;bold&lt;/strong&gt;</p>
        <p>Hình 2.14: Chú thích mồ côi không gắn vào figure</p>
        <p>Bảng 6.3 tóm tắt các lệnh (câu văn tham chiếu hợp lệ, không phải chú thích mồ côi).</p>
        <p><code>&lt;small&gt;allowed inside code&lt;/small&gt;</code> and &lt;main&gt; label</p>
        </article></body></html>""",
        encoding="utf-8",
    )
    rep_html = verify_html(bad_html, offline_strict=True)
    assert not rep_html.passed
    esc_chk = next(c for c in rep_html.checks if c.name == "no_escaped_html_tags")
    assert not esc_chk.passed and esc_chk.severity == "error"
    assert len(esc_chk.details) >= 4
    assert not any("<main>" in d for d in esc_chk.details)

    orph_chk = next(c for c in rep_html.checks if c.name == "no_orphan_p_captions")
    assert not orph_chk.passed and orph_chk.severity == "warning"
    assert len(orph_chk.details) == 1
    assert "Hình 2.14" in orph_chk.details[0]


# ---------------------------------------------------------------------------
# 8. Layer 1 (`layout_anomalies` Warning Radar) & Layer 2 (No-Swallow Guard)
# ---------------------------------------------------------------------------


def test_layer2_no_swallow_second_caption_on_math_tables_code_while_keeping_merged_image(
    tmp_path: Path,
) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in ("merged.png", "next.png", "g1.png", "g2.png"):
        (img_dir / name).write_bytes(b"\xff\xd8\xff\xd9")

    md_path = tmp_path / "no_swallow.md"
    md_path.write_text(
        """---
title: "Layer 2 No-Swallow Guard"
cssclasses: [textbook]
---

# Layer 2 No-Swallow Guard

![Hình 5.25-26 Ảnh ghép|500](images/merged.png)

*Hình 5.25: Ảnh ghép phần trên*

*Hình 5.26: Ảnh ghép phần dưới*

Đoạn văn bản sau ảnh ghép.

$$
\\pm M \\times B^E
$$

*Hình 5.27: Ký hiệu khoa học*

*Hình 5.28: Số dấu phẩy động 32-bit phiên bản 1*

Đoạn văn bản tiếp theo sau công thức.

| Bit | Giá trị |
| :---: | :---: |
| 31 | Dấu |

*Hình 5.30: Bảng định dạng 1*

*Hình 5.31: Chú thích bị đặt nhầm sau bảng GFM*

Đoạn văn bản sau bảng GFM.

<table>
  <tr><td colspan="2">Hàng gộp ô</td></tr>
</table>

*Hình 5.32: Bảng HTML hợp lệ*

*Hình 5.33: Chú thích bị đặt nhầm sau bảng HTML*

Đoạn văn bản sau bảng HTML.

```systemverilog
module dummy(input logic a, output logic y);
  assign y = a;
endmodule
```

*Hình 5.34: Mã SystemVerilog*

*Hình 5.35: Chú thích bị đặt nhầm sau khối mã*

Đoạn văn bản sau khối mã.

$$
Y = A + B
$$

*Hình 5.36: Công thức tổng*

*Hình 5.37: Chú thích trên ảnh kế tiếp*

![Hình 5.37|400](images/next.png)

| ![A\\|200](images/g1.png) | ![B\\|200](images/g2.png) |
| :---: | :---: |
| (a) | (b) |

*Hình 5.38: Lưới hình phần 1*

*Hình 5.39: Lưới hình phần 2*

Đoạn kết.
""",
        encoding="utf-8",
    )

    out_html = tmp_path / "no_swallow.html"
    build_html(
        md_path,
        out_html,
        opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True),
    )
    soup = BeautifulSoup(out_html.read_text(encoding="utf-8"), "html.parser")

    # 1. Merged standalone image STILL pairs 2nd consecutive caption with <br>
    fc_525 = soup.select_one("figure.fig-single#hinh-5-25 figcaption")
    assert fc_525 is not None
    assert "Hình 5.25:" in fc_525.get_text() and "Hình 5.26:" in fc_525.get_text()

    # 2. Multi-part image grid STILL pairs 2nd consecutive caption with <br>
    fc_538 = soup.select_one("figure.fig-group#hinh-5-38 figcaption")
    assert fc_538 is not None
    assert "Hình 5.38:" in fc_538.get_text() and "Hình 5.39:" in fc_538.get_text()

    # 3. Display math $$...$$ MUST NOT swallow 2nd caption (Hình 5.28 remains orphan <p>)
    fc_527 = soup.select_one("figure.fig-math#hinh-5-27 figcaption")
    assert fc_527 is not None
    assert "Hình 5.27:" in fc_527.get_text()
    assert "Hình 5.28" not in fc_527.get_text()

    # 4. GFM data table MUST NOT swallow 2nd caption (Hình 5.31 remains orphan <p>)
    fc_530 = soup.select_one("figure.table-block#hinh-5-30 figcaption")
    assert fc_530 is not None
    assert "Hình 5.30:" in fc_530.get_text()
    assert "Hình 5.31" not in fc_530.get_text()

    # 5. Raw HTML table MUST NOT swallow 2nd caption (Hình 5.33 remains orphan <p>)
    fc_532 = soup.select_one("figure.table-block#hinh-5-32 figcaption")
    assert fc_532 is not None
    assert "Hình 5.32:" in fc_532.get_text()
    assert "Hình 5.33" not in fc_532.get_text()

    # 6. Fenced code block MUST NOT swallow 2nd caption (Hình 5.35 remains orphan <p>)
    fc_534 = soup.select_one("figure.fig-code#hinh-5-34 figcaption")
    assert fc_534 is not None
    assert "Hình 5.34:" in fc_534.get_text()
    assert "Hình 5.35" not in fc_534.get_text()

    # 7. Display math followed by caption + top caption of next image attaches cleanly to each
    fc_536 = soup.select_one("figure.fig-math#hinh-5-36 figcaption")
    fc_537 = soup.select_one("figure.fig-single#hinh-5-37 figcaption")
    assert fc_536 is not None and "Hình 5.36:" in fc_536.get_text() and "Hình 5.37" not in fc_536.get_text()
    assert fc_537 is not None and "Hình 5.37:" in fc_537.get_text()

    # 8. Gate 2: parity_captions is 100% synced (0 errors!) AND no_orphan_p_captions catches all 4 unswallowed captions
    rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert rep.passed, f"verify_html failed (parity mismatch?): {rep.errors}"
    pcap = next(c for c in rep.checks if c.name == "parity_captions")
    assert pcap.passed, pcap.message
    orph = next(c for c in rep.checks if c.name == "no_orphan_p_captions")
    assert not orph.passed and orph.severity == "warning"
    assert len(orph.details) == 4
    orph_joined = "\n".join(orph.details)
    for expected_num in ("Hình 5.28", "Hình 5.31", "Hình 5.33", "Hình 5.35"):
        assert expected_num in orph_joined


def test_layer1_layout_anomalies_all_five_detectors_and_false_positive_guards(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "m1.png",
        "f214.png",
        "f224.png",
        "g1.png",
        "g2.png",
        "g3.png",
        "g4.png",
        "ok1.png",
        "ok2.png",
        "ok3.png",
        "ok4.png",
        "ok5.png",
        "ok6.png",
    ):
        (img_dir / name).write_bytes(b"\xff\xd8\xff\xd9")

    # --- Positive case: triggers all 5 universal MinerU layout-anomaly detectors ---
    bad_layout_md = tmp_path / "layout_bad.md"
    bad_layout_md.write_text(
        """---
title: "Layout Anomalies Positive"
cssclasses: [textbook]
---

# Layout Anomalies Positive

$$
\\pm M \\times B^E
$$

*Hình 5.27: Ký hiệu khoa học*

*Hình 5.28: Số dấu phẩy động 32-bit*

Đoạn văn sau công thức.

| Bit | Ý nghĩa |
| :---: | :---: |
| 31 | Dấu |

| Trường | Độ rộng |
| :---: | :---: |
| E | 8 |

<table>
  <tr><td colspan="2">Bảng HTML gộp ô kế tiếp không chú thích</td></tr>
</table>

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

Đoạn văn cách giữa.

0 1 2 3 4 5 6 7

| Bit | Tên |
| :---: | :---: |
| 0 | LSB |

*Hình 7.65: Đường ống bị đảo thứ tự trước 7.64*

![f764|300](images/m1.png)

*Hình 7.64: Hình đứng sau nhưng số nhỏ hơn*

**Bảng 5.4:** Bảng đảo thứ tự trước 5.3

| X | Y |
| :---: | :---: |
| 0 | 1 |

**Bảng 5.3:** Bảng đứng sau nhưng số nhỏ hơn

| X | Y |
| :---: | :---: |
| 1 | 0 |

*Hình e9.23: Ngoại vi e9 bị đảo*

*Hình e9.22: Ngoại vi e9 nhỏ hơn*

Đoạn văn chuyển mục trước Hình 2.14.

![f214|300](images/f214.png)

Đoạn văn bị MinerU chèn lọt vào giữa ảnh và chú thích Hình 2.14.

*Hình 2.14: Định lý đồng nhất trong phần cứng*

Đoạn văn chuyển mục trước Hình 2.24.

![f224|300](images/f224.png)

Đoạn văn thứ nhất chen giữa ảnh và chú thích.

Đoạn văn thứ hai chen giữa ảnh và chú thích.

*Hình 2.24: Kết nối dây dẫn*

Đoạn kết thúc bài kiểm thử.
""",
        encoding="utf-8",
    )

    rep_bad = verify_markdown(bad_layout_md)
    # CRITICAL: layout_anomalies MUST be severity="warning", NEVER blocking pass/fail!
    assert rep_bad.passed, f"layout_anomalies must not fail verify_markdown: {rep_bad.errors}"
    la_chk = next(c for c in rep_bad.checks if c.name == "layout_anomalies")
    assert not la_chk.passed
    assert la_chk.severity == "warning"
    joined_details = "\n".join(la_chk.details)

    # All 5 anomaly types present with exact L### line numbers
    assert "[consecutive_captions]" in joined_details
    assert "Hình 5.27" in joined_details and "Hình 5.28" in joined_details
    assert "[consecutive_data_tables]" in joined_details
    assert "[out_of_order_caption]" in joined_details
    assert "Hình 7.65" in joined_details and "Hình 7.64" in joined_details
    assert "Bảng 5.4" in joined_details and "Bảng 5.3" in joined_details
    assert "Hình e9.23" in joined_details and "Hình e9.22" in joined_details
    assert "[detached_bit_ruler]" in joined_details
    assert "31 30 29 28" in joined_details
    assert "0 1 2 3 4 5 6 7" in joined_details
    assert "[prose_wedged_image_caption]" in joined_details
    assert "Hình 2.14" in joined_details
    assert "Hình 2.24" in joined_details
    assert all(d.startswith("L") for d in la_chk.details)

    # --- Negative case: clean multi-chapter, figure grids, prose refs, code fences -> 0 warnings ---
    clean_layout_md = tmp_path / "layout_clean.md"
    clean_layout_md.write_text(
        """---
title: "Layout Anomalies Clean"
cssclasses: [textbook]
---

# Layout Anomalies Clean

Hình 1.9 trình bày tổng quan trước khi đi vào Hình 1.1 và Bảng 1.5 tóm tắt toàn chương.

![Hình 1.1|300](images/ok1.png)

*Hình 1.1: Sơ đồ đầu tiên*

**Bảng 1.1:** Bảng ngay sau hình có chú thích hợp lệ

| A | B |
| :---: | :---: |
| 0 | 1 |

![Hình 1.2|300](images/ok2.png)

*Hình 1.2: Hình có chú thích dưới*

Hình 1.3 Chú thích nằm trên ảnh kế tiếp

![Hình 1.3|300](images/ok3.png)

| ![A\\|200](images/g1.png) | ![B\\|200](images/g2.png) |
| :---: | :---: |
| (a) | (b) |

| ![C\\|200](images/g3.png) | ![D\\|200](images/g4.png) |
| :---: | :---: |
| (c) | (d) |

*Hình 1.4: Hai lưới hình ghép liên tiếp không phải bảng dữ liệu*

```text
*Hình 9.9: Fake caption inside code block*

*Hình 9.1: Reversed fake caption inside code block*

| A | B |
| --- | --- |
| 1 | 2 |

| C | D |
| --- | --- |
| 3 | 4 |

31 30 29 28 27 26 25 24 23 22 21 20
```

*Hình 1.5: Chú thích trước khối mã*

```systemverilog
module inv(input logic a, output logic y);
  assign y = ~a;
endmodule
```

*Hình 1.6: Chú thích sau khối mã (có khối mã ngăn cách nên hợp lệ)*

![icon|100](images/ok4.png)

Đoạn văn thứ nhất sau ảnh minh họa nhỏ.

Hình 1.7 Chú thích nằm trên ảnh kế tiếp không phải mồ côi

![Hình 1.7|300](images/ok5.png)

Đoạn văn ngắn có vài số 3 2 1 0 trước bảng.

**Bảng 2.1:** Chuyển sang tiền tố chương khác không gây đảo thứ tự

| X | Y |
| :---: | :---: |
| 1 | 0 |

![Hình 2.1|300](images/ok6.png)

*Hình 2.1: Hình chương 2 độc lập tiền tố với chương 1*
""",
        encoding="utf-8",
    )

    rep_clean = verify_markdown(clean_layout_md)
    assert rep_clean.passed, f"Clean markdown failed verify_markdown: {rep_clean.errors}"
    la_clean = next(c for c in rep_clean.checks if c.name == "layout_anomalies")
    assert la_clean.passed, f"Unexpected false-positive layout_anomalies: {la_clean.details}"


# ---------------------------------------------------------------------------
# 8. P0 / P1 Hardening Tests (Bold Scanner, Code Fence Hygiene, sub/sup,
#    Ví dụ mã C, Calque Hint, Consecutive Table Exemption, HTML & Publish)
# ---------------------------------------------------------------------------


def test_p0_verify_md_bold_leaks_code_hygiene_sub_sup_calque_and_consecutive_tables(
    tmp_path: Path,
) -> None:
    from mineru_md.verify.md_gate import _check_code_fence_hygiene, _count_doc_metrics

    # 1. Clean document: valid adjacent bold, escaped asterisk bold, clean C/SV fences,
    #    and top-Bảng table 1 followed by bottom-Hình table 2 -> 0 errors & 0 warnings!
    clean_md = tmp_path / "p0_clean.md"
    clean_md.write_text(
        """---
title: "Chương 6: Kiểm thử sạch"
cssclasses: [textbook]
---

# Chương 6: Kiểm thử sạch

Các trường **funct7**, **rs2** và **rd** nằm trong lệnh R-type.
Xem thêm **Tóm tắt**, **Bài tập** và **Transistor CMOS\\*** trong chương này.

#### Ví dụ mã C 6.1: Hàm cộng đơn giản

```c
int add(int a, int b) {
    // comment with stray { and }
    /* block comment with {{{ */
    char c = '{';
    const char *s = "unbalanced } inside string";
    return a + b;
}
```

```systemverilog
module mux2(input logic [3:0] d0, d1, input logic s, output logic [3:0] y);
  logic [3:0] zero = 4'b0000;
  assign y = s ? d1 : d0;
endmodule
```

**Bảng 6.1:** Bảng thông số đầu vào

| Tín hiệu | Độ rộng |
| :---: | :---: |
| `funct7` | 7 |

| Trạng thái | Ngõ ra |
| :---: | :---: |
| S0 | 0 |

*Hình 6.1: Bảng trạng thái dạng hình*

<table>
  <tr><td colspan="2">V<sub>DD</sub> = 10<sup>0</sup> V trong bảng HTML hợp lệ</td></tr>
</table>
""",
        encoding="utf-8",
    )
    rep_clean = verify_markdown(clean_md)
    assert rep_clean.passed, f"Clean P0 doc failed: {rep_clean.errors}"
    assert not rep_clean.warnings, f"Unexpected warnings on clean P0 doc: {rep_clean.warnings}"
    assert rep_clean.stats["examples"] == 1

    # Direct metric check for `Ví dụ mã C`
    m_c = _count_doc_metrics("#### Ví dụ mã C 6.2: Kiểm tra con trỏ\n\n#### Ví dụ mã 6.3: Vòng lặp\n")
    assert m_c["examples"] == 2

    # 2. Bad document: real bold traps, unclosed bold, raw `<sub>`/`<sup>`, unbalanced C/SV braces,
    #    U+2212 Unicode minus in code fence, `đẩy bong bóng` calque hint, uncaptioned consecutive tables
    bad_md = tmp_path / "p0_bad.md"
    bad_md.write_text(
        """---
title: "Chương 6: Kiểm thử lỗi"
cssclasses: [textbook]
---

# Chương 6: Kiểm thử lỗi

Biểu thức **process(**a bị rò dấu sao.

Đoạn văn có **nhấn đậm chưa đóng ở cuối đoạn.

Điện áp V<sub>DD</sub> và tần số 10<sup>6</sup> Hz rò thẻ HTML.

Kỹ thuật đẩy bong bóng giúp đơn giản hóa mạch cổng.

```c
void broken_fn(int x) {
    if (x > 0) {
        x = x \u2212 1;
    // missing closing braces!
```

```systemverilog
module bad_concat(input logic a, b, output logic [1:0] y);
  assign y = {a, b;
endmodule
```

| A | B |
| :---: | :---: |
| 1 | 2 |

| C | D |
| :---: | :---: |
| 3 | 4 |
""",
        encoding="utf-8",
    )
    rep_bad = verify_markdown(bad_md)
    assert not rep_bad.passed
    err_map = {c.name: c for c in rep_bad.checks if not c.passed and c.severity == "error"}
    warn_map = {c.name: c for c in rep_bad.checks if not c.passed and c.severity == "warning"}

    assert "no_raw_html_inline_tags" in err_map
    assert any("<sub>" in d or "<sup>" in d for d in err_map["no_raw_html_inline_tags"].details)

    assert "no_raw_bold_leaks" in warn_map
    assert len(warn_map["no_raw_bold_leaks"].details) >= 2

    assert "code_fence_hygiene" in warn_map
    hygiene_details = " ".join(warn_map["code_fence_hygiene"].details)
    assert "U+2212" in hygiene_details
    assert "unbalanced braces" in hygiene_details
    assert "`c`" in hygiene_details and "`systemverilog`" in hygiene_details

    assert "terminology_calques" in warn_map
    calque_details = " ".join(warn_map["terminology_calques"].details)
    assert "bubble pushing (mạch tổ hợp) / chèn bubble (pipeline)" in calque_details

    assert "layout_anomalies" in warn_map
    assert any("consecutive_data_tables" in d for d in warn_map["layout_anomalies"].details)

    # Direct `_check_code_fence_hygiene(lines)` invocation with plain list[str]
    direct_res = _check_code_fence_hygiene(
        ["```cpp", "int main() {", "  int x = 5 \u2212 3;", "```"]
    )
    assert not direct_res.passed and direct_res.severity == "warning"
    assert len(direct_res.details) == 2


def test_p0_html_prose_ref_verbs_image_table_figcaption_appendix_labels_css_and_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mineru_md.pipeline.publish as pub_mod
    from mineru_md.html._md_parse import parse_table_caption
    from mineru_md.html.katex_runner import ASSETS_DIR

    # 1. `_md_parse`: `đã ` and `và \d` prose ref verbs prevent false-positive orphan captions
    assert parse_table_caption("Bảng e9.2 đã liệt kê các thanh ghi điều khiển.") is None
    assert parse_table_caption("Bảng 2.2 và 2.3 liệt kê các cổng logic cơ bản.") is None
    assert parse_table_caption("Bảng A.1 và A.2 tóm tắt các quy tắc.") is None
    assert parse_table_caption("**Bảng 2.2:** Các cổng logic cơ bản") == (
        "Bảng",
        "2.2",
        "Các cổng logic cơ bản",
    )

    # 2. `builder.py`: trailing `*Bảng X.Y:*` / `**Bảng X.Y:**` below image-rendered table
    #    attaches as `<figcaption>`, does NOT steal top caption of a following real GFM table,
    #    AND appendix metadata (`chapter: B`) labels sidebar & pill as `Mục lục Phụ lục B` / `Phụ lục B`!
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for nm in ("tbl4_1.png", "tbl4_2.png", "diag.png"):
        (img_dir / nm).write_bytes(b"\x89PNG\r\n\x1a\n")

    md_path = tmp_path / "Phụ lục B - Bảng mã lệnh.md"
    md_path.write_text(
        """---
title: "Phụ lục B: Bảng mã lệnh"
book: "Digital Design and Computer Architecture"
chapter: B
cssclasses: [textbook]
---

# Phụ lục B: Bảng mã lệnh

Bảng e9.2 đã liệt kê các thanh ghi cấu hình và Bảng 2.2 và 2.3 liệt kê các cổng cơ bản.

![Bảng B.1 Mã lệnh|500](images/tbl4_1.png)

*Bảng B.1: Bảng mã lệnh xuất dạng ảnh (nghiêng)*

![Bảng B.2 Thanh ghi|500](images/tbl4_2.png)

**Bảng B.2:** Bảng thanh ghi xuất dạng ảnh (đậm)

![Sơ đồ|400](images/diag.png)

**Bảng B.3:** Bảng GFM thật ngay dưới ảnh không bị đánh cắp chú thích

| Mã | Tên |
| :---: | :--- |
| 0 | R-type |
""",
        encoding="utf-8",
    )

    out_html = tmp_path / "Phụ lục B - Bảng mã lệnh.html"
    build_html(
        md_path,
        out_html,
        opts=HtmlBuildOptions(renderer=_FakeKaTeXRenderer(), offline_strict=True),
    )
    html_text = out_html.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_text, "html.parser")

    # Appendix labels in sidebar & meta-pill
    sidebar_hdr = soup.select_one(".sidebar-heading")
    assert sidebar_hdr is not None and "Mục lục Phụ lục B" in sidebar_hdr.get_text()
    meta_pills_txt = " ".join(p.get_text(" ", strip=True) for p in soup.select(".meta-pill"))
    assert "Phụ lục B" in meta_pills_txt
    assert "Chương B" not in html_text
    assert "Mục lục Chương B" not in html_text

    # Image-rendered tables attach trailing `*Bảng*` & `**Bảng**` as `<figcaption>`
    fig_b1 = soup.select_one("figure.fig-single#bang-b-1 figcaption")
    assert fig_b1 is not None and "Bảng B.1:" in fig_b1.get_text()
    fig_b2 = soup.select_one("figure.fig-single#bang-b-2 figcaption")
    assert fig_b2 is not None and "Bảng B.2:" in fig_b2.get_text()
    # Real GFM table B.3 kept its top `.table-caption` (NOT stolen by `diag.png`)
    tbl_b3 = soup.select_one("figure.table-block#bang-b-3 p.table-caption")
    assert tbl_b3 is not None and "Bảng B.3:" in tbl_b3.get_text()

    # HTML gate must pass with 0 orphan caption warnings!
    html_rep = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert html_rep.passed, f"verify_html failed: {html_rep.errors}"
    orphan_chk = next(c for c in html_rep.checks if c.name == "no_orphan_p_captions")
    assert orphan_chk.passed, f"Unexpected orphan captions: {orphan_chk.details}"

    # 3. `styles.css`: Light-mode `--tok-cmt` darkened to `#526075`
    css_text = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    light_block = css_text.split('[data-theme="light"]', 1)[1].split("}", 1)[0]
    assert "--tok-cmt: #526075;" in light_block

    # 4. `publish.py`: `_check_obsidian_snippet` returns ("unreadable", ...) when `file_fingerprint` is None
    vault = tmp_path / "vault"
    snippet = vault / ".obsidian" / "snippets" / "textbook-layout.css"
    snippet.parent.mkdir(parents=True, exist_ok=True)
    snippet.write_text("/* css */", encoding="utf-8")
    monkeypatch.setattr(pub_mod, "file_fingerprint", lambda p: None)
    status, warn_msg = pub_mod._check_obsidian_snippet(vault)
    assert status == "unreadable"
    assert warn_msg is not None and "Unable to read Obsidian CSS snippet" in warn_msg






