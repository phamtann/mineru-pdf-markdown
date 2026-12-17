"""Deterministic Obsidian textbook polish rule engine.

Orchestrates all deterministic cleaning, structural normalization, callout
conversion, code fence repair, footnote normalization, exercise formatting,
table conversion, image/grid normalization, OCR math fixes, YAML frontmatter
injection, and floating-figure / section-continuity diagnostics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .frontmatter import (
    FrontmatterOptions,
    _parse_frontmatter_raw,
    ensure_frontmatter,
    parse_frontmatter,
)
from .images import build_multipart_figure_grids, normalize_images_and_captions
from .math_fix import escape_currency_dollars, fix_math_and_ocr
from .spans import SpanMasker
from .tables import convert_tables_in_markdown


@dataclass
class FloatingFigureWarning:
    """Structured diagnostic when a figure interrupts an incomplete sentence."""

    line_number: int
    before_excerpt: str
    figure_line: str
    after_excerpt: str
    message: str


@dataclass
class PolishOptions:
    """Configuration flags for deterministic `polish_markdown`."""

    base_dir: Optional[Path] = None
    frontmatter: Optional[FrontmatterOptions] = None
    inject_frontmatter: bool = True
    fix_code_fences: bool = True
    strip_html_colors: bool = True
    strip_page_artifacts: bool = True
    fix_headings: bool = True
    fix_callouts: bool = True
    fix_tables: bool = True
    build_figure_grids: bool = True
    fix_images: bool = True
    fix_math: bool = True
    fix_footnotes: bool = True
    fix_exercises: bool = True
    detect_floating_figures: bool = True
    detect_section_gaps: bool = True
    grid_4_layout: str = "2x2"


@dataclass
class PolishResult:
    """Output of `polish_markdown` containing cleaned text, changelog stats, and warnings."""

    text: str
    stats: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    floating_figures: List[FloatingFigureWarning] = field(default_factory=list)
    frontmatter: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stats": dict(self.stats),
            "warnings": list(self.warnings),
            "floating_figures": [
                {
                    "line_number": f.line_number,
                    "before_excerpt": f.before_excerpt,
                    "figure_line": f.figure_line,
                    "after_excerpt": f.after_excerpt,
                    "message": f.message,
                }
                for f in self.floating_figures
            ],
            "frontmatter": dict(self.frontmatter),
        }


# --------------------------------------------------------------------------- #
# 1. Fenced code block repair
# --------------------------------------------------------------------------- #
_SPICE_DIRECTIVE_RE = re.compile(
    r"(?im)^\s*\.(?:option|tran|dc|ac|end|model|subckt|ends|param|include|plot|meas|ic|temp|global|lib)\b"
)
_SPICE_ELEMENT_RE = re.compile(
    r"(?im)^\s*(?!(?:int|import|if|in|is|include|inline|interface|return|raise|register|class|const|case|char|continue|let|local|localparam|lambda|long|mov|module|match|my|var|void|val|vector|volatile|xor|xnor)\b)"
    r"[VvIiRrCcLlMmXx][A-Za-z0-9_]*[ \t]+[A-Za-z0-9_.$]+[ \t]+[A-Za-z0-9_.$]+[ \t]+"
    r"(?:[-+]?\d|dc\b|ac\b|pulse\b|pwl\b|sin\b|exp\b|nmos|pmos|w=|l=)"
)
_VERILOG_HINT_RE = re.compile(
    r"(?m)^\s*(?:module\s+\w+|endmodule\b|always\s*@|always_ff\b|always_comb\b|"
    r"assign\s+\w+|input\s+(?:logic|wire|reg)?|output\s+(?:logic|wire|reg)?)"
)


def _infer_code_language(code_lines: List[str]) -> str:
    sample = "\n".join(code_lines)
    spice_dirs = len(_SPICE_DIRECTIVE_RE.findall(sample))
    spice_elems = len(_SPICE_ELEMENT_RE.findall(sample))
    spice_hits = spice_dirs + spice_elems
    verilog_hits = len(_VERILOG_HINT_RE.findall(sample))
    # Require at least one SPICE dot-directive OR >= 2 strict SPICE netlist elements
    if (spice_dirs >= 1 and spice_hits >= 2 or spice_elems >= 2) and spice_hits >= verilog_hits:
        return "spice"
    if verilog_hits >= 2:
        return "verilog"
    return ""


def repair_code_fences(text: str) -> Tuple[str, int, List[str]]:
    """Repair unclosed code fences, normalize spaced info strings, and infer missing SPICE/Verilog hints."""
    lines = text.split("\n")
    out: List[str] = []
    repaired = 0
    warnings: List[str] = []

    open_re = re.compile(r"^([ \t>]*)(`{3,}|~{3,})[ \t]*([^\n]*)$")
    md_heading_re = re.compile(r"^#{1,3}[ \t]+\S")
    i = 0
    n = len(lines)

    while i < n:
        m = open_re.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue

        prefix, fence, info_raw = m.group(1), m.group(2), m.group(3).strip()
        ch = fence[0]
        flen = len(fence)
        bq_count = prefix.count(">")
        # In CommonMark, 4+ leading spaces at top level is indented code, not a fence
        if bq_count == 0 and len(prefix.expandtabs(4)) >= 4:
            out.append(lines[i])
            i += 1
            continue
        # Skip inline triple-backtick code on a single line (e.g. ```foo```)
        if ch == "`" and "`" in info_raw:
            out.append(lines[i])
            i += 1
            continue

        # Normalize malformed spaced language info (` ``` spice ` -> ` ```spice`)
        info = re.sub(r"\s+", " ", info_raw).strip()
        if lines[i] != f"{prefix}{fence}{info}":
            repaired += 1

        if bq_count == 0:
            close_re = re.compile(rf"^[ ]{{0,3}}{re.escape(ch)}{{{flen},}}[ \t]*$")
        else:
            close_re = re.compile(rf"^[ \t>]*{re.escape(ch)}{{{flen},}}[ \t]*$")

        body: List[str] = []
        closed = False
        j = i + 1
        while j < n:
            if bq_count > 0:
                lead_m = re.match(r"^[ \t>]*", lines[j])
                cur_bq = lead_m.group(0).count(">") if lead_m else 0
                if cur_bq < bq_count:
                    break
            if close_re.match(lines[j]):
                closed = True
                break
            body.append(lines[j])
            j += 1

        if closed:
            # Infer missing language hint for SPICE / Verilog blocks
            if not info and body:
                inferred = _infer_code_language(body)
                if inferred:
                    info = inferred
                    repaired += 1
            out.append(f"{prefix}{fence}{info}")
            out.extend(body)
            out.append(lines[j])
            i = j + 1
            continue

        # Unclosed fence: do NOT swallow the entire rest of a chapter if a Markdown heading follows!
        # Look for the first top-level Markdown heading (`# ` / `## ` / `### `) preceded by a blank line.
        split_at = len(body)
        if bq_count == 0:
            for b_idx, b_line in enumerate(body):
                if b_idx > 0 and md_heading_re.match(b_line) and not body[b_idx - 1].strip():
                    # Close fence right before the blank line preceding this heading
                    k = b_idx - 1
                    while k > 0 and not body[k - 1].strip():
                        k -= 1
                    split_at = k
                    break

        kept_body = body[:split_at]
        if not info and kept_body:
            inferred = _infer_code_language(kept_body)
            if inferred:
                info = inferred
                repaired += 1

        out.append(f"{prefix}{fence}{info}")
        out.extend(kept_body)
        out.append(f"{prefix}{fence}")
        repaired += 1
        warnings.append(f"Closed unclosed fenced code block opened at line {i + 1}.")
        # Resume scanning right after `kept_body` so remaining headings/prose are NOT swallowed!
        i = i + 1 + split_at

    return "\n".join(out), repaired, warnings


# --------------------------------------------------------------------------- #
# 2. HTML color / highlight stripping
# --------------------------------------------------------------------------- #
_FONT_TAG_RE = re.compile(r"<font\b[^>]*>(.*?)</font>", re.IGNORECASE | re.DOTALL)
_SPAN_STYLE_RE = re.compile(
    r'<span\b[^>]*\bstyle\s*=\s*["\'][^"\']*(?:color|background|highlight)[^"\']*["\'][^>]*>(.*?)</span>',
    re.IGNORECASE | re.DOTALL,
)
_MARK_TAG_RE = re.compile(r"<mark\b[^>]*>(.*?)</mark>", re.IGNORECASE | re.DOTALL)
_DOCVORTEX_DIV_OPEN_RE = re.compile(
    r'<div\b[^>]*\bclass\s*=\s*["\'][^"\']*\bdocvortex-algorithm\b[^"\']*["\'][^>]*>',
    re.IGNORECASE,
)
_DIV_TOKEN_RE = re.compile(r"<(/?)div\b[^>]*>", re.IGNORECASE)
_STYLED_HTML_TAG_RE = re.compile(
    r"(<(?:div|span|p|b|strong|i|em|td|th)\b)([^>]*?)(/?>)",
    re.IGNORECASE,
)
_STYLE_ATTR_RE = re.compile(
    r"""\s+\bstyle\s*=\s*(?:"[^"]*"|'[^']*')""",
    re.IGNORECASE,
)
# Obsidian `==highlight==` (not `===` and not crossing blank lines)
_OBSIDIAN_HIGHLIGHT_RE = re.compile(r"(?<!=)==(?!=)([^\n=](?:[^\n]*?[^\n=])?)(?<!=)==(?!=)")


def _unwrap_docvortex_algorithm_divs(text: str) -> Tuple[str, int]:
    """Unwrap MinerU `<div class="docvortex-algorithm" ...>...</div>` wrappers cleanly."""
    count = 0
    work = text
    while True:
        m_open = _DOCVORTEX_DIV_OPEN_RE.search(work)
        if not m_open:
            break
        depth = 1
        close_match: Optional[re.Match[str]] = None
        for tok in _DIV_TOKEN_RE.finditer(work, m_open.end()):
            if tok.group(1) == "/":
                depth -= 1
                if depth == 0:
                    close_match = tok
                    break
            else:
                depth += 1
        if close_match is None:
            # Unclosed wrapper: fall back to stripping inline style attribute below
            break
        inner = work[m_open.end() : close_match.start()]
        if inner.startswith("\n"):
            inner = inner[1:]
        if inner.endswith("\n"):
            inner = inner[:-1]
        work = work[: m_open.start()] + inner + work[close_match.end() :]
        count += 1
    return work, count


def strip_html_colors_and_highlights(text: str) -> Tuple[str, int]:
    """Strip `<font>`, styled `<span>`, `<mark>`, MinerU `docvortex-algorithm` wrappers,
    inline `style="..."` attributes, and `==...==` tags while preserving inner text."""
    count = 0

    def _sub_loop(pattern: re.Pattern[str], s: str) -> str:
        nonlocal count
        while True:
            new_s, n = pattern.subn(r"\1", s)
            if n == 0:
                return new_s
            count += n
            s = new_s

    work = text
    work = _sub_loop(_FONT_TAG_RE, work)
    work = _sub_loop(_SPAN_STYLE_RE, work)
    work = _sub_loop(_MARK_TAG_RE, work)

    work, n_algo = _unwrap_docvortex_algorithm_divs(work)
    count += n_algo

    # Strip any remaining inline `style="..."` from HTML tags disallowed by verify-md
    def _strip_style_attr(m: re.Match[str]) -> str:
        nonlocal count
        attrs, n_st = _STYLE_ATTR_RE.subn("", m.group(2))
        if n_st:
            count += n_st
        return f"{m.group(1)}{attrs}{m.group(3)}"

    work = _STYLED_HTML_TAG_RE.sub(_strip_style_attr, work)

    # Mask math before stripping `==...==` so equations are never touched
    math_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_display_math=True,
        mask_inline_math=True,
    )
    masked = math_masker.mask(work)
    masked, n_hl = _OBSIDIAN_HIGHLIGHT_RE.subn(r"\1", masked)
    count += n_hl
    work = math_masker.unmask(masked)
    return work, count


# --------------------------------------------------------------------------- #
# 3. Blank-page notices, running headers/footers, standalone page numbers
# --------------------------------------------------------------------------- #
_BLANK_PAGE_RE = re.compile(
    r"^[ \t]*(?:\*|_|\(|\[)*"
    r"(?:trang này được cố ý để trống|trang này cố tình để trống|"
    r"this page (?:is )?intentionally left blank|intentionally left blank)"
    r"[.\s\*_\)\]]*$",
    re.IGNORECASE,
)

_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^[ \t]*(?:(?:page|trang)\s+\d{1,4}|[-–—]\s*\d{1,4}\s*[-–—]|\d{2,4})[ \t]*$",
    re.IGNORECASE,
)

_RUNNING_HEADER_RE = re.compile(
    r"^[ \t]*(?:\d{1,4}[ \t]{2,}(?:Chương|Chapter)\s+\d+[^\n]{0,80}|"
    r"(?:Chương|Chapter)\s+\d+[^\n]{0,80}[ \t]{2,}\d{1,4}|"
    r"<!--\s*={3,}\s*Phần\s+\d+\s*={3,}\s*-->)[ \t]*$",
    re.IGNORECASE,
)


def strip_page_artifacts(text: str) -> Tuple[str, int]:
    """Remove blank-page notices, running headers/footers, and isolated standalone page numbers."""
    # Protect display math blocks so standalone numbers inside `$$...$$` are never deleted
    math_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
    )
    masked = math_masker.mask(text)

    lines = masked.split("\n")
    n = len(lines)
    keep: List[str] = []
    removed = 0

    for i, line in enumerate(lines):
        if _BLANK_PAGE_RE.match(line):
            removed += 1
            continue
        if _RUNNING_HEADER_RE.match(line):
            removed += 1
            continue
        if _STANDALONE_PAGE_NUM_RE.match(line):
            prev_blank = (i == 0) or (not lines[i - 1].strip())
            next_blank = (i == n - 1) or (not lines[i + 1].strip())
            if prev_blank and next_blank:
                removed += 1
                continue
        keep.append(line)

    out = "\n".join(keep)
    # Collapse excessive blank lines left behind by removed artifacts
    out = re.sub(r"\n{3,}", "\n\n", out)
    return math_masker.unmask(out), removed


# --------------------------------------------------------------------------- #
# 4. Heading hierarchy normalization
# --------------------------------------------------------------------------- #
_HEADING_LINE_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_SPACED_SECTION_PREFIX_RE = re.compile(
    r"^(\d+(?:[ \t]*\.[ \t]*\d+)+)(?:[ \t]*\.)?([ \t]+.+)$"
)
_NUM_SECTION_RE = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+(.+)$")
_HEADING_UNIT_FALSE_POS_RE = re.compile(
    r"^(?:V|mV|kV|A|mA|uA|µA|nA|pA|W|mW|uW|µW|Hz|kHz|MHz|GHz|THz|"
    r"nm|um|µm|mm|cm|m|ps|ns|us|µs|ms|s|fF|pF|nF|uF|µF|Ohm|kOhm|MOhm|Ω|kΩ|MΩ|%)\b"
)


def _normalize_spaced_section_prefix(title: str) -> str:
    """Collapse OCR spaces around dots in leading numbered heading prefixes (`2 . 3 . 1 Title` -> `2.3.1 Title`)."""
    m = _SPACED_SECTION_PREFIX_RE.match(title)
    if not m:
        return title
    sec_num = re.sub(r"[ \t]*\.[ \t]*", ".", m.group(1))
    rest = m.group(2)
    return f"{sec_num}{rest}"
_PITFALLS_TITLE_RE = re.compile(
    r"(?:cạm bẫy\s+và\s+sai lầm|pitfalls\s+and\s+fallacies)", re.IGNORECASE
)
_SUMMARY_OR_EXERCISE_RE = re.compile(
    r"^(?:tóm tắt(?:\s+và\s+.*)?|summary(?:\s+and\s+.*)?|bài tập|exercises?)$",
    re.IGNORECASE,
)
_PITFALL_EXIT_HEADING_RE = re.compile(
    r"^(?:tài liệu tham khảo|references?|ghi chú lịch sử|historical perspective|"
    r"nghiên cứu điển hình|case stud(?:y|ies)|đọc thêm|further reading|"
    r"phụ lục|appendix)\b",
    re.IGNORECASE,
)
_EXAMPLE_HEADING_RE = re.compile(
    r"^(?:ví dụ|example)\s+\d+(?:\.\d+)*\b", re.IGNORECASE
)


def normalize_headings(text: str) -> Tuple[str, int]:
    """Normalize chapter heading hierarchy:
    - Merge split `# Title` + `# N` (or `# N` + `# Title`) -> `# Chương N: Title`
    - Assign `## X.y`, `### X.y.z`, `#### X.y.z.w` by section depth
    - Demote unnumbered Pitfall subitems under `Cạm bẫy và Sai lầm` to `###`
    - Normalize `## Tóm tắt` and `## Bài tập`
    """
    lines = text.split("\n")
    n = len(lines)
    changes = 0

    # Pass A: Merge split chapter H1s near the top of the document
    merged_lines: List[str] = []
    i = 0
    merged_chapter_h1 = False
    while i < n:
        if not merged_chapter_h1 and i < 25:
            m1 = _HEADING_LINE_RE.match(lines[i])
            if m1 and m1.group(1) == "#":
                # Look ahead over blank lines for a second H1
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                m2 = _HEADING_LINE_RE.match(lines[j]) if j < n else None
                if m2 and m2.group(1) == "#":
                    t1 = m1.group(2).strip()
                    t2 = m2.group(2).strip()
                    # Pattern 1: `# Title` + `# 10`
                    if t2.isdigit() and not t1.isdigit():
                        clean_t1 = re.sub(
                            r"^(?:Chương|Chapter)\s+\d+\s*[:\-–—]?\s*", "", t1, flags=re.I
                        )
                        merged_lines.append(f"# Chương {int(t2)}: {clean_t1}")
                        merged_chapter_h1 = True
                        changes += 1
                        i = j + 1
                        continue
                    # Pattern 2: `# 10` + `# Title` or `# Chương 10` + `# Title`
                    ch_m = re.fullmatch(r"(?:(?:Chương|Chapter)\s+)?(\d+)", t1, re.I)
                    if ch_m and not t2.isdigit():
                        merged_lines.append(f"# Chương {int(ch_m.group(1))}: {t2}")
                        merged_chapter_h1 = True
                        changes += 1
                        i = j + 1
                        continue
        merged_lines.append(lines[i])
        i += 1

    # Pass B: Normalize numeric levels, Pitfalls subitems, Tóm tắt / Bài tập
    out_lines: List[str] = []
    in_pitfalls = False

    for line in merged_lines:
        m = _HEADING_LINE_RE.match(line)
        if not m:
            out_lines.append(line)
            continue

        hashes, raw_title = m.group(1), m.group(2).strip()
        title = _normalize_spaced_section_prefix(raw_title)
        num_m = _NUM_SECTION_RE.match(title)

        if num_m and not _HEADING_UNIT_FALSE_POS_RE.match(num_m.group(2).strip()):
            sec_num = num_m.group(1)
            sec_title = num_m.group(2).strip()
            parts = sec_num.split(".")
            # Depth 2 (e.g. `10.2`) -> `##`, depth 3 (`10.2.1`) -> `###`, depth 4 (`10.2.1.1`) -> `####`
            target_level = min(len(parts), 6)
            new_line = f"{'#' * target_level} {sec_num} {sec_title}"
            if new_line != line:
                changes += 1
            out_lines.append(new_line)
            # Track Pitfalls section state
            if target_level == 2:
                in_pitfalls = bool(_PITFALLS_TITLE_RE.search(sec_title))
            continue

        # Summary / Exercises headings -> always `##` and exit pitfalls
        if _SUMMARY_OR_EXERCISE_RE.match(title):
            in_pitfalls = False
            new_line = f"## {title}"
            if new_line != line:
                changes += 1
            out_lines.append(new_line)
            continue

        # Standard chapter-end unnumbered sections exit pitfalls without being demoted to `###`
        if in_pitfalls and len(hashes) <= 2 and _PITFALL_EXIT_HEADING_RE.match(title):
            in_pitfalls = False
            new_line = f"## {title}"
            if new_line != line:
                changes += 1
            out_lines.append(new_line)
            continue

        # Pitfalls subitems (`## Báo cáo không đầy đủ...`) -> demote to `###`
        if in_pitfalls and len(hashes) <= 2 and not _EXAMPLE_HEADING_RE.match(title):
            new_line = f"### {title}"
            if new_line != line:
                changes += 1
            out_lines.append(new_line)
            continue

        out_lines.append(line)

    return "\n".join(out_lines), changes


# --------------------------------------------------------------------------- #
# 5. Example -> Obsidian Callout conversion
# --------------------------------------------------------------------------- #
_EXAMPLE_H_RE = re.compile(
    r"^#{2,4}[ \t]+((?:Ví dụ|Example)\s+\d+(?:\.\d+)*(?:[^\n]*))[ \t]*$",
    re.IGNORECASE,
)
_SOLUTION_START_RE = re.compile(
    r"^(?:(?:\*{1,2})?(?:LỜI GIẢI|Lời giải|SOLUTION|Solution)(?:\*{1,2})?\s*:(?:\*{1,2})?|"
    r"#{3,4}[ \t]+(?:LỜI GIẢI|Lời giải|SOLUTION|Solution)\s*:?)[ \t]*(.*)$"
)
_SOLUTION_CONT_RE = re.compile(
    r"^(?:do đó|vì vậy|suy ra|vậy|trong đó|từ đó|kết quả là|kết quả|ta có|ta\s+|như vậy|"
    r"bước\s+\d|tiếp theo|thay\s+|với\s+|khi\s+|giả sử|tương tự|cuối cùng|lưu ý|"
    r"therefore|thus|hence|where\b|step\s+\d|next,|substituting|similarly|finally|note that|"
    r"[-*+]\s|\d+\.\s|\$\$|\|)",
    re.IGNORECASE,
)


def convert_examples_to_callouts(text: str) -> Tuple[str, int]:
    """Convert `## Ví dụ X.y` + `LỜI GIẢI:` / `**Lời giải**:` blocks into `> [!example] Ví dụ X.y` callouts."""
    lines = text.split("\n")
    n = len(lines)
    out: List[str] = []
    converted = 0

    i = 0
    while i < n:
        m_ex = _EXAMPLE_H_RE.match(lines[i])
        if not m_ex:
            out.append(lines[i])
            i += 1
            continue

        ex_title = m_ex.group(1).strip()
        # Scan forward to collect problem statement + solution (`LỜI GIẢI:`)
        j = i + 1
        found_solution = False
        sol_line_idx = -1

        # First look ahead (bounded by next heading or 80 lines) to confirm a solution exists
        scan = j
        while scan < n and scan - i <= 80:
            if _SOLUTION_START_RE.match(lines[scan].strip()):
                found_solution = True
                sol_line_idx = scan
                break
            if _HEADING_LINE_RE.match(lines[scan]):
                break
            scan += 1

        if not found_solution:
            out.append(lines[i])
            i += 1
            continue

        # Collect body from j through end of solution block
        # Solution starts at `sol_line_idx`; consume its paragraph + any attached `$$...$$`,
        # GFM tables, lists, or continuation paragraphs.
        end_idx = sol_line_idx + 1
        # Consume rest of solution paragraph (non-blank lines)
        while end_idx < n and lines[end_idx].strip():
            if _HEADING_LINE_RE.match(lines[end_idx]):
                break
            end_idx += 1

        # Check for attached display math, tables, or continuation blocks right after solution paragraph
        while end_idx < n:
            k = end_idx
            while k < n and not lines[k].strip():
                k += 1
            if k >= n or _HEADING_LINE_RE.match(lines[k]):
                break
            nxt = lines[k].strip()
            # Attached `$$...$$` display math block
            if nxt.startswith("$$"):
                if nxt == "$$" or not nxt.endswith("$$") or len(nxt) == 2:
                    m_end = k + 1
                    while m_end < n and not lines[m_end].strip().endswith("$$"):
                        m_end += 1
                    end_idx = min(m_end + 1, n)
                else:
                    end_idx = k + 1
                continue
            # Continuation sentence, GFM table, or bullet list belonging to the solution
            if _SOLUTION_CONT_RE.match(nxt) and not nxt.startswith(("HÌNH ", "Hình ", "BẢNG ", "Bảng ", "![")):
                end_idx = k + 1
                while end_idx < n and lines[end_idx].strip():
                    if _HEADING_LINE_RE.match(lines[end_idx]):
                        break
                    end_idx += 1
                continue
            break

        # Build callout lines with `> ` prefix on every line
        raw_body = lines[j:end_idx]
        while raw_body and not raw_body[0].strip():
            raw_body.pop(0)
        while raw_body and not raw_body[-1].strip():
            raw_body.pop()

        callout_lines = [f"> [!example] {ex_title}"]
        for b_line in raw_body:
            ms = _SOLUTION_START_RE.match(b_line.strip())
            if ms:
                rest = ms.group(1).strip()
                formatted = f"**Lời giải:** {rest}" if rest else "**Lời giải:**"
                callout_lines.append(f"> {formatted}")
            elif not b_line.strip():
                callout_lines.append(">")
            else:
                callout_lines.append(f"> {b_line}")

        out.extend(callout_lines)
        converted += 1
        i = end_idx

    return "\n".join(out), converted


# --------------------------------------------------------------------------- #
# 6. Footnotes normalization & scientific exponent protection
# --------------------------------------------------------------------------- #
_SUP_FOOTNOTE_RE = re.compile(r"<sup>\s*(\d{1,2})\s*</sup>", re.IGNORECASE)
_DEF_FOOTNOTE_RE = re.compile(r"^\[\^(\d{1,3})\]:\s+")
_LOOSE_DEF_RE = re.compile(r"^(?:\^(\d{1,2})|\[(\d{1,2})\])\s+(.+)$")
# Preceding token indicating `<sup>n</sup>` is a mathematical/scientific exponent (NEVER a footnote!)
_SCIENTIFIC_EXP_BEFORE_RE = re.compile(
    r"(?:\d|[\)\]\}]|(?:^|[^A-Za-zÀ-ỹ])(?:cm|mm|nm|um|μm|km|dm|m|s|Hz|kHz|MHz|GHz|C|x|y|z|n|k|e|i|j))$",
)


def normalize_footnotes(text: str) -> Tuple[str, int]:
    """Preserve valid `[^n]` footnotes and convert `<sup>n</sup>` to `[^n]` ONLY when
    `n` has a matching footnote definition AND is not a scientific/math exponent
    (such as `10<sup>6</sup>`, `m<sup>2</sup>`, or `C<sup>2</sup>MOS`).

    Never silently deletes unmatched `<sup>` superscripts.
    """
    math_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
        mask_inline_math=True,
    )
    masked = math_masker.mask(text)
    lines = masked.split("\n")
    changes = 0

    # Collect existing `[^n]: ...` definition numbers
    defined_nums: set[str] = set()
    for line in lines:
        m = _DEF_FOOTNOTE_RE.match(line)
        if m:
            defined_nums.add(m.group(1))

    # Also detect loose footnote definitions near EOF (last 25 lines) like `^1 ...`
    tail_start = max(0, len(lines) - 25)
    for idx in range(tail_start, len(lines)):
        m = _LOOSE_DEF_RE.match(lines[idx])
        if m:
            num = m.group(1) or m.group(2)
            body = m.group(3).strip()
            # Only treat as footnote def if referenced via `<sup>num</sup>` or `[^num]` earlier
            # AND not already in a numbered references section
            if re.search(rf"(?:<sup>\s*{num}\s*</sup>|\[\^{num}\])", masked, re.IGNORECASE):
                lines[idx] = f"[^{num}]: {body}"
                defined_nums.add(num)
                changes += 1

    work = "\n".join(lines)

    # Convert `<sup>n</sup>` -> `[^n]` ONLY when defined AND NOT a scientific/math exponent!
    # NEVER delete undefined `<sup>n</sup>` (prevents silent loss of `10<sup>6</sup>`, `C<sup>2</sup>MOS`, etc.).
    def _repl_sup(m: re.Match[str]) -> str:
        nonlocal changes
        num = m.group(1)
        if num not in defined_nums:
            return m.group(0)
        before = work[max(0, m.start() - 12) : m.start()]
        if _SCIENTIFIC_EXP_BEFORE_RE.search(before):
            return m.group(0)
        changes += 1
        return f"[^{num}]"

    work = _SUP_FOOTNOTE_RE.sub(_repl_sup, work)
    return math_masker.unmask(work), changes


# --------------------------------------------------------------------------- #
# 7. Summary & Exercises formatting
# --------------------------------------------------------------------------- #
_EXERCISE_SECTION_RE = re.compile(
    r"^##[ \t]+(?:Bài tập|Exercises?|Problems?)\b", re.IGNORECASE
)
_EXERCISE_PREFIX_WORDS = r"(?:Bài\s+tập|Câu\s+hỏi|Exercise|Problem)"
_EXERCISE_PREFIXED_ITEM_RE = re.compile(
    rf"^({_EXERCISE_PREFIX_WORDS})[ \t]+((?:[A-Z]|\d+)\.\d+)([.:])?(?:[ \t]+(.+))?$",
    re.IGNORECASE,
)
_EXERCISE_PREFIXED_BOLD_RE = re.compile(
    rf"^\*\*({_EXERCISE_PREFIX_WORDS})[ \t]+((?:[A-Z]|\d+)\.\d+)([.:])?\*\*([.:])?(?:[ \t]+(.+))?$",
    re.IGNORECASE,
)
_EXERCISE_ITEM_RE = re.compile(r"^((?:[A-Z]|\d+)\.\d+)\.?[ \t]+(.+)$")
_EXERCISE_BOLD_ITEM_RE = re.compile(r"^\*\*((?:[A-Z]|\d+)\.\d+)\.?\*\*[ \t]+(.+)$")
_SUBITEM_RE = re.compile(r"^([a-zA-Z])\)[ \t]+(.+)$")
# Guard against continuation lines starting with a physical measurement like `3.3 V là ...`
_EXERCISE_UNIT_FALSE_POS_RE = re.compile(
    r"^(?:V|mV|uV|A|mA|uA|nA|Hz|kHz|MHz|GHz|ps|ns|us|ms|s|nm|um|mm|cm|m|W|mW|uW|Ω|kΩ|MΩ|F|fF|pF|nF|uF|%)\b"
)


def format_exercises_section(text: str) -> Tuple[str, int]:
    """Format `## Bài tập` section(s):
    - Unmerge hard-break glued exercises (`  \\n10.3 ...` -> blank-line separated)
    - Bold exercise numbers (`10.1 ...` -> `**10.1.** ...`) without misclassifying unit values (`3.3 V ...`)
    - Convert `a) ...` / `b) ...` sub-items to `- **a)** ...`
    """
    lines = text.split("\n")
    n = len(lines)
    changes = 0

    # Locate ALL `## Bài tập` section ranges
    ranges: List[Tuple[int, int]] = []
    idx = 0
    while idx < n:
        if _EXERCISE_SECTION_RE.match(lines[idx]):
            ex_start = idx
            ex_end = n
            for j in range(ex_start + 1, n):
                if re.match(r"^#{1,2}[ \t]+", lines[j]) or _DEF_FOOTNOTE_RE.match(lines[j]):
                    ex_end = j
                    break
            ranges.append((ex_start, ex_end))
            idx = ex_end
        else:
            idx += 1

    if not ranges:
        return text, 0

    # Rebuild from back to front so slice indices stay valid across multiple sections
    rebuilt = list(lines)
    for ex_start, ex_end in reversed(ranges):
        section = rebuilt[ex_start + 1 : ex_end]
        formatted: List[str] = []

        for raw_line in section:
            # Strip trailing two-space hard breaks on exercise/subitem lines
            line = re.sub(r"[ \t]{2,}$", "", raw_line)
            stripped = line.strip()

            if not stripped:
                formatted.append("")
                continue

            # Prefixed already-bolded exercise item: `**Bài tập 1.1** ...`, `**Bài tập 2.3.** ...`,
            # `**Bài tập 1.1:** ...`, `**Câu hỏi 1.2** ...`, `**Exercise 1.1** ...`, `**Problem 1.1** ...`
            m_pbex = _EXERCISE_PREFIXED_BOLD_RE.match(stripped)
            if m_pbex:
                label = re.sub(r"\s+", " ", m_pbex.group(1).strip())
                num = m_pbex.group(2)
                punct = m_pbex.group(3) or m_pbex.group(4) or ""
                body = (m_pbex.group(5) or "").strip()
                new_l = f"**{label} {num}{punct}** {body}" if body else f"**{label} {num}{punct}**"
                if formatted and formatted[-1] != "":
                    formatted.append("")
                    changes += 1
                if new_l != stripped:
                    changes += 1
                formatted.append(new_l)
                continue

            # Prefixed unbolded exercise item: `Bài tập 1.1 ...`, `Câu hỏi 1.2 ...`, `Exercise 1.1 ...`
            m_pex = _EXERCISE_PREFIXED_ITEM_RE.match(stripped)
            if m_pex:
                label = re.sub(r"\s+", " ", m_pex.group(1).strip())
                num = m_pex.group(2)
                punct = m_pex.group(3) or ""
                body = (m_pex.group(4) or "").strip()
                new_l = f"**{label} {num}{punct}** {body}" if body else f"**{label} {num}{punct}**"
                if formatted and formatted[-1] != "":
                    formatted.append("")
                formatted.append(new_l)
                changes += 1
                continue

            # Exercise item: `10.1 ...` -> `**10.1.** ...` (skip unit measurements like `3.3 V ...`)
            m_ex = _EXERCISE_ITEM_RE.match(stripped)
            if m_ex and not _EXERCISE_UNIT_FALSE_POS_RE.match(m_ex.group(2).strip()):
                num, body = m_ex.group(1), m_ex.group(2).strip()
                if formatted and formatted[-1] != "":
                    formatted.append("")
                formatted.append(f"**{num}.** {body}")
                changes += 1
                continue

            # Already bolded exercise item `**10.1** ...` -> ensure period `**10.1.** ...` and spacing
            m_bex = _EXERCISE_BOLD_ITEM_RE.match(stripped)
            if m_bex:
                num, body = m_bex.group(1), m_bex.group(2).strip()
                new_l = f"**{num}.** {body}"
                if formatted and formatted[-1] != "":
                    formatted.append("")
                    changes += 1
                if new_l != stripped:
                    changes += 1
                formatted.append(new_l)
                continue

            # Sub-item: `a) Flip-flop` -> `- **a)** Flip-flop`
            m_sub = _SUBITEM_RE.match(stripped)
            if m_sub:
                letter, body = m_sub.group(1).lower(), m_sub.group(2).strip()
                # Keep contiguous sub-items tight without extra blank lines between a), b), c)
                if (
                    len(formatted) >= 2
                    and formatted[-1] == ""
                    and formatted[-2].startswith("- **")
                ):
                    formatted.pop()
                formatted.append(f"- **{letter})** {body}")
                changes += 1
                continue

            formatted.append(line)

        rebuilt = rebuilt[: ex_start + 1] + formatted + rebuilt[ex_end:]

    return "\n".join(rebuilt), changes


# --------------------------------------------------------------------------- #
# 8. Diagnostics: floating figures interrupting sentences & section-number gaps
# --------------------------------------------------------------------------- #
_TERMINAL_PUNCT_RE = re.compile(r'[.!?:;"”»)\]]\s*$')
_LOWER_OR_MATH_START_RE = re.compile(
    r"^(?:[a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]|\$|\d)"
)


def detect_floating_figures(text: str) -> List[FloatingFigureWarning]:
    """Detect images/figure blocks that interrupt an incomplete sentence.

    Flags cases where the prose paragraph immediately before an image block ends
    without terminal punctuation AND the prose paragraph immediately after the
    figure/caption resumes with a lowercase letter, math `$`, or digit.
    Reports exact 1-based line numbers in the original `text` (accounting for
    multi-line YAML frontmatter and fenced code blocks).
    """
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=False,
        mask_html_comments=True,
    )
    masked = masker.mask(text)
    line_map = masker.original_line_numbers(masked)
    lines = masked.split("\n")
    n = len(lines)
    findings: List[FloatingFigureWarning] = []

    i = 0
    while i < n:
        s = lines[i].strip()
        is_fig_start = s.startswith("![") or (
            s.startswith("| ![") and "|" in s[3:]
        )
        if not is_fig_start:
            i += 1
            continue

        # Find previous non-blank line
        prev_idx = i - 1
        while prev_idx >= 0 and not lines[prev_idx].strip():
            prev_idx -= 1

        # Advance past contiguous figure block (grid rows + blank lines + `*Hình ...*` caption)
        fig_end = i + 1
        while fig_end < n:
            cur = lines[fig_end].strip()
            if (
                not cur
                or cur.startswith("![")
                or (cur.startswith("|") and ("![" in cur or ":---" in cur or re.match(r"^\|\s*\([a-z]\)", cur)))
                or re.match(r"^\*(?:Hình|Figure)\s+\d+", cur, re.IGNORECASE)
                or re.match(r"^(?:HÌNH|FIGURE)\s+\d+", cur)
                or re.match(r"^\([a-z]\)$", cur)
            ):
                fig_end += 1
            else:
                break

        if prev_idx >= 0 and fig_end < n:
            prev_line = lines[prev_idx].strip()
            next_line = lines[fig_end].strip()

            prev_is_prose = (
                bool(prev_line)
                and not prev_line.startswith(("#", ">", "|", "![", "$$", "-", "*", "<table"))
                and not re.match(r"^\*\*Bảng\s+\d+", prev_line)
                and len(prev_line) >= 12
            )
            next_is_prose = (
                bool(next_line)
                and not next_line.startswith(("#", ">", "|", "![", "$$", "<table"))
            )

            if (
                prev_is_prose
                and next_is_prose
                and not _TERMINAL_PUNCT_RE.search(prev_line)
                and _LOWER_OR_MATH_START_RE.match(next_line)
            ):
                real_line_no = line_map[i] if i < len(line_map) else (i + 1)
                before_ex = prev_line[-60:]
                after_ex = next_line[:60]
                msg = (
                    f"Potential floating figure interrupting sentence near line {real_line_no}: "
                    f"...{before_ex!r} -> {s[:50]!r} -> {after_ex!r}..."
                )
                findings.append(
                    FloatingFigureWarning(
                        line_number=real_line_no,
                        before_excerpt=before_ex,
                        figure_line=s,
                        after_excerpt=after_ex,
                        message=msg,
                    )
                )

        i = fig_end

    return findings


def detect_section_number_gaps(text: str) -> List[str]:
    """Detect missing/skipped section numbers (e.g., `10.3` -> `10.4.6` skipping `10.4.1–10.4.5`)."""
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(text)
    warnings: List[str] = []

    seen_l2: List[Tuple[int, int]] = []  # (ch, sec)
    seen_l3: Dict[Tuple[int, int], List[int]] = {}  # (ch, sec) -> [sub1, sub2, ...]

    for line in masked.split("\n"):
        m = _HEADING_LINE_RE.match(line)
        if not m:
            continue
        title = _normalize_spaced_section_prefix(m.group(2).strip())
        nm = _NUM_SECTION_RE.match(title)
        if not nm or _HEADING_UNIT_FALSE_POS_RE.match(nm.group(2).strip()):
            continue
        nums = [int(p) for p in nm.group(1).split(".")]
        if len(nums) == 2:
            seen_l2.append((nums[0], nums[1]))
        elif len(nums) == 3:
            seen_l3.setdefault((nums[0], nums[1]), []).append(nums[2])

    # Check level-2 continuity within same chapter
    for idx in range(1, len(seen_l2)):
        ch_prev, s_prev = seen_l2[idx - 1]
        ch_cur, s_cur = seen_l2[idx]
        if ch_prev == ch_cur and s_cur > s_prev + 1:
            missing = ", ".join(f"{ch_cur}.{k}" for k in range(s_prev + 1, s_cur))
            warnings.append(f"Section gap detected between {ch_prev}.{s_prev} and {ch_cur}.{s_cur} (missing: {missing}).")

    # Check level-3 continuity (including starting at > 1, e.g., jumping straight to 10.4.6)
    for (ch, sec), subs in seen_l3.items():
        if subs and subs[0] > 1:
            missing = f"{ch}.{sec}.1–{ch}.{sec}.{subs[0] - 1}" if subs[0] > 2 else f"{ch}.{sec}.1"
            warnings.append(
                f"Subsection gap detected: starts at {ch}.{sec}.{subs[0]} (missing: {missing})."
            )
        for idx in range(1, len(subs)):
            if subs[idx] > subs[idx - 1] + 1:
                missing = ", ".join(f"{ch}.{sec}.{k}" for k in range(subs[idx - 1] + 1, subs[idx]))
                warnings.append(
                    f"Subsection gap detected between {ch}.{sec}.{subs[idx - 1]} and {ch}.{sec}.{subs[idx]} (missing: {missing})."
                )

    return warnings


# --------------------------------------------------------------------------- #
# Main deterministic pipeline orchestrator
# --------------------------------------------------------------------------- #
def polish_markdown(
    text: str,
    opts: Optional[PolishOptions] = None,
) -> PolishResult:
    """Run the complete deterministic Obsidian textbook polish pipeline on `text`."""
    opts = opts or PolishOptions()
    stats: Dict[str, int] = {}
    warnings: List[str] = []
    meta: Dict[str, Any] = {}

    # Normalize line endings & strip UTF-8 BOM
    work = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")

    # 1. Repair broken fenced code blocks BEFORE masking code spans
    if opts.fix_code_fences:
        work, repaired, fence_warnings = repair_code_fences(work)
        stats["code_fences_repaired"] = repaired
        warnings.extend(fence_warnings)

    # 2. Pre-table currency escaping (BEFORE `convert_tables_in_markdown` so GFM table rows
    #    like `| A | $10 | ok | $20 |` never have their column separators corrupted as math pipes!)
    pre_currency_escaped = 0
    if opts.fix_math:
        cur_masker = SpanMasker(
            mask_frontmatter=True,
            mask_fenced_code=True,
            mask_inline_code=True,
            mask_html_comments=True,
        )
        work_cur_masked = cur_masker.mask(work)
        work_cur_masked, pre_currency_escaped = escape_currency_dollars(work_cur_masked)
        work = cur_masker.unmask(work_cur_masked)

    # 3. HTML <table> -> GFM conversion + table math pipe sanitization + caption formatting
    #    Runs BEFORE `convert_examples_to_callouts` so HTML `<table>` inside `## Ví dụ` is
    #    already clean GFM and receives `> ` cleanly on every row!
    if opts.fix_tables:
        tbl_res = convert_tables_in_markdown(work)
        work = tbl_res.text
        stats.update(tbl_res.stats)

    # 4. Protected-span pass for HTML colors, page artifacts, headings, callouts, footnotes, exercises
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(work)

    if opts.strip_html_colors:
        masked, n_colors = strip_html_colors_and_highlights(masked)
        stats["html_colors_stripped"] = n_colors

    if opts.strip_page_artifacts:
        masked, n_art = strip_page_artifacts(masked)
        stats["page_artifacts_removed"] = n_art

    if opts.fix_headings:
        masked, n_head = normalize_headings(masked)
        stats["headings_normalized"] = n_head

    if opts.fix_callouts:
        masked, n_call = convert_examples_to_callouts(masked)
        stats["callouts_converted"] = n_call

    if opts.fix_footnotes:
        masked, n_fn = normalize_footnotes(masked)
        stats["footnotes_normalized"] = n_fn

    if opts.fix_exercises:
        masked, n_ex = format_exercises_section(masked)
        stats["exercises_formatted"] = n_ex

    work = masker.unmask(masked)

    # 5. Multi-part `(a)/(b)/(c)/(d)` figure grids + single image width & caption normalization
    if opts.build_figure_grids:
        work, n_grids = build_multipart_figure_grids(
            work, base_dir=opts.base_dir, grid_4_layout=opts.grid_4_layout
        )
        stats["figure_grids_built"] = n_grids

    if opts.fix_images:
        work, img_stats = normalize_images_and_captions(work, base_dir=opts.base_dir)
        stats.update(img_stats)

    # 6. Deterministic OCR math, LaTeX, unit, reference, and currency fixes
    if opts.fix_math:
        math_res = fix_math_and_ocr(work)
        work = math_res.text
        stats.update(math_res.stats)
        stats["currency_escaped"] = stats.get("currency_escaped", 0) + pre_currency_escaped

    # 7. Ensure body has an H1 heading BEFORE `ensure_frontmatter` when 0 H1 headings exist
    #    and a title is available — guarantees 100% idempotency (`polish(polish(x)) == polish(x)`).
    if opts.fix_headings:
        existing_meta, _, _, _ = _parse_frontmatter_raw(work)
        candidate_title = str(
            (opts.frontmatter.title if (opts.frontmatter and opts.frontmatter.overwrite) else None)
            or existing_meta.get("title")
            or (opts.frontmatter.title if opts.frontmatter else "")
            or ""
        ).strip()
        if candidate_title:
            h1_masker = SpanMasker(
                mask_frontmatter=True,
                mask_fenced_code=True,
                mask_inline_code=True,
                mask_html_comments=True,
            )
            masked_body = h1_masker.mask(work)
            has_h1 = bool(re.search(r"^#[ \t]+\S", masked_body, re.MULTILINE))
            if not has_h1:
                fm_match = re.match(
                    r"\A---[ \t]*\n(?:.*?\n)?---[ \t]*(?:\n+|\Z)", work, re.DOTALL
                )
                if fm_match:
                    prefix = work[: fm_match.end()].rstrip("\n")
                    rest = work[fm_match.end() :].lstrip("\n")
                    work = f"{prefix}\n\n# {candidate_title}\n\n{rest}"
                else:
                    rest = work.lstrip("\n")
                    work = f"# {candidate_title}\n\n{rest}"
                stats["headings_normalized"] = stats.get("headings_normalized", 0) + 1

    # 8. Inject / update canonical YAML frontmatter (now sees any injected H1 on Run 1)
    if opts.inject_frontmatter:
        _, _, _, yaml_err = _parse_frontmatter_raw(work)
        if yaml_err is not None:
            warnings.append(yaml_err)
        else:
            work, meta = ensure_frontmatter(work, opts.frontmatter)
            stats["frontmatter_injected"] = 1

    # 9. Diagnostics (floating figures & section continuity gaps)
    floating: List[FloatingFigureWarning] = []
    if opts.detect_floating_figures:
        floating = detect_floating_figures(work)
        for fw in floating:
            warnings.append(fw.message)

    if opts.detect_section_gaps:
        warnings.extend(detect_section_number_gaps(work))

    # Clean trailing whitespace at EOF
    work = work.rstrip() + "\n"

    return PolishResult(
        text=work,
        stats=stats,
        warnings=warnings,
        floating_figures=floating,
        frontmatter=meta,
    )
