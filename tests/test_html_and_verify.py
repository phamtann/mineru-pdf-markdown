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
    build_html,
    check_js_syntax,
    discover_js_runtime,
    ensure_katex,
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
    assert r"c \| d" in code_texts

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

*Figure 2.0: Orphan caption right after heading (no figure)*

![Hình 2.1|300](images/f1.png)

*Hình 2.1: Chú thích gắn với ảnh đơn*

*Hình 2.99: Chú thích mồ côi đứng ngay sau chú thích trước*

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

*Hình 2.7: Chú thích mồ côi sau công thức display math*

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
    # Exactly 6 real attached <figcaption> elements (2.1, 2.2, 2.3, 2.4, 2.5, 2.6)
    assert len(soup.find_all("figcaption")) == 6

    report = verify_html(out_html, md_path=md_path, offline_strict=True)
    assert report.passed, f"verify_html failed on orphan captions: {report.errors}"
    assert report.stats["captions"] == 6
    assert report.stats["md_counts"]["captions"] == 6


