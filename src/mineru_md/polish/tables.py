"""HTML `<table>` to GFM Markdown converter, table math pipe-sanitizer, and caption formatter.

Follows the Obsidian `textbook-layout.css` contract:
- Captions immediately above tables: `**Bảng X.y:** <Title>`
- Auto-aligns columns (`:---:` for short/numeric/math/code values, `:---` for descriptive prose)
- Preserves HTML `<table>` when any cell uses `colspan > 1` or `rowspan > 1`
- Replaces `|...|` inside `$...$` math cells with `\\lvert...\\rvert` so GFM columns never break
- Preserves bold section divider rows cleanly
"""

from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from bs4 import BeautifulSoup, Tag

from .spans import (
    SpanMasker,
    is_escaped,
    iter_display_math_spans,
    iter_inline_math_spans,
    replace_spans,
)


@dataclass
class TableConvertResult:
    """Result of table conversion and caption normalization."""

    text: str
    stats: Dict[str, int] = field(default_factory=dict)


_TABLE_TAG_TOKEN_RE = re.compile(r"</?table\b[^>]*>", re.IGNORECASE)

# Matches table caption lines like `BẢNG 10.1 Ký hiệu...`, `Bảng A.1: ...`, `**BẢNG 10.1:** ...`
_TABLE_CAPTION_RE = re.compile(
    r"^(?P<bq>(?:[ \t]*>[ \t]*)*)"
    r"(?P<em_open>\*{1,2})?(?P<kw>BẢNG|Bảng|TABLE|Table)\s+"
    r"(?P<num>(?:e?[A-Za-z]\.\d+(?:\.\d+)*|e\d+(?:\.\d+)*|\d+(?:\.\d+)*))"
    r"(?P<sep_pre>\s*[:.—-])?(?P<em_mid>\*{1,2})?(?P<sep_post>\s*[:.—-])?"
    r"[ \t]*(?P<title>.+?)[ \t]*$"
)

# Prose verbs indicating a narrative sentence referencing a table rather than a caption
_PROSE_TABLE_REF_RE = re.compile(
    r"^(?:\([a-zA-Z]\)\s+)?(?:minh họa|hiển thị|cho thấy|trình bày|mô tả|so sánh|"
    r"chỉ ra|biểu diễn|liệt kê|cung cấp|tóm tắt|đưa ra|là\b|có\b|được\b|"
    r"shows|illustrates|depicts|presents|compares|summarizes|lists|gives)\b",
    re.IGNORECASE,
)

# Column-specifier environments whose `{c|c}` braces MUST NOT have `|` turned into `\mid`
_ARRAY_COLSPEC_RE = re.compile(
    r"(\\begin\{(?:array|tabular|tabularx|longtable)\}(?:\[[^\]]*\])?\{)([^{}]*\|[^{}]*)(\})"
)


def _find_top_level_html_tables(text: str) -> List[Tuple[int, int]]:
    """Find `(start, end)` spans of top-level `<table>...</table>` blocks using tag-depth scanning.

    Unlike non-greedy `.*?</table>`, this handles nested `<table>` elements without truncation.
    """
    spans: List[Tuple[int, int]] = []
    depth = 0
    start = -1
    for m in _TABLE_TAG_TOKEN_RE.finditer(text):
        tok = m.group(0).lower()
        is_close = tok.startswith("</")
        if not is_close:
            if depth == 0:
                start = m.start()
            depth += 1
        else:
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    spans.append((start, m.end()))
                    start = -1
    return spans


def _sanitize_math_inner_pipes(inner: str) -> Tuple[str, int]:
    """Convert raw `|` inside a single `$...$` math body into valid GFM-safe LaTeX.

    - Preserves `\\begin{array}{c|c}` / `\\begin{tabular}{...}` column specifiers.
    - Converts odd-backslash `\\|` (norm) to `\\Vert` without corrupting `\\\\|` (newline + pipe).
    - Converts `\\left|` / `\\right|` to `\\left\\lvert` / `\\right\\rvert`.
    - Uses a stack-based matcher for balanced & nested `|...|` (e.g. `$|a + |b||$` ->
      `$\\lvert a + \\lvert b \\rvert \\rvert$`) and converts binary/conditional `|` to `\\mid`.
    """
    if "|" not in inner:
        return inner, 0

    replaced = 0

    # 1. Escape raw `|` -> `\|` inside `\begin{array}{c|c}` / `\begin{tabular}{...}` colspecs
    #    so GFM never splits the table cell (and verify-md passes) without turning it into `\mid` or `\Vert`.
    saved_specs: List[Tuple[str, str]] = []

    def _mask_colspec(m: re.Match[str]) -> str:
        nonlocal replaced
        spec_inner = m.group(2)
        escaped_spec = re.sub(r"(?<!\\)\|", r"\\|", spec_inner)
        if escaped_spec != spec_inner:
            replaced += 1
        tok = f"\uE022COLSPEC{len(saved_specs):03d}\uE023"
        saved_specs.append((tok, f"{m.group(1)}{escaped_spec}{m.group(3)}"))
        return tok

    work = _ARRAY_COLSPEC_RE.sub(_mask_colspec, inner)

    # 2. Protect true escaped `\|` (odd number of backslashes) -> `\Vert` sentinel
    norm_sentinel = "\uE020ESCAPEDPIPE\uE021"
    chars_out: List[str] = []
    i = 0
    n = len(work)
    while i < n:
        if work[i] == "|" and is_escaped(work, i):
            # Remove the single escaping backslash immediately before `|`
            if chars_out and chars_out[-1] == "\\":
                chars_out.pop()
            chars_out.append(norm_sentinel)
            replaced += 1
        else:
            chars_out.append(work[i])
        i += 1
    work = "".join(chars_out)

    # 3. Handle explicit sizing prefixes `\left|`, `\right|`, `\bigl|`, `\bigr|`, `\Big|`, etc.
    work, n_l = re.subn(r"(\\(?:left|[Bb]igl|[Bb]iggl))\s*\|", r"\1\\lvert ", work)
    work, n_r = re.subn(r"(\\(?:right|[Bb]igr|[Bb]iggr))\s*\|", r"\1\\rvert", work)
    work, n_m = re.subn(r"(\\(?:middle|[Bb]igm|[Bb]iggm))\s*\|", r"\1\\mid ", work)
    replaced += n_l + n_r + n_m

    # 4. Stack-based matcher for remaining raw `|` (handles simple pairs, multiple pairs,
    #    nested `|a + |b||`, double-bar parallel/norm `$R_1 || R_2$` / `$||x||$`, and conditional `P(A|B)`)
    if "|" in work:
        tokens: List[str] = []
        open_stack: List[int] = []  # indices into `tokens` where `\lvert` was provisionally placed
        norm_depth = 0
        m_len = len(work)
        pos = 0

        def _prev_nonspace(idx: int) -> str:
            k = idx - 1
            while k >= 0 and work[k] in " \t":
                k -= 1
            return work[k] if k >= 0 else ""

        def _next_nonspace(idx: int) -> str:
            k = idx + 1
            while k < m_len and work[k] in " \t":
                k += 1
            return work[k] if k < m_len else ""

        _OPEN_PRECEDERS = set("([{+-=<>*/,:;~&^_|")
        _CLOSE_PRECEDERS = set(")}]'")

        while pos < m_len:
            if work[pos] != "|":
                tokens.append(work[pos])
                pos += 1
                continue

            # Look at immediate context
            prev_ch = _prev_nonspace(pos)
            next_ch = _next_nonspace(pos)

            # Determine if this `|` is a closing `\rvert`, opening `\lvert`, or binary `\mid`
            prev_is_operand = prev_ch.isalnum() or prev_ch in _CLOSE_PRECEDERS or (
                prev_ch == "|" and len(open_stack) > 0 and tokens and tokens[-1] == r" \rvert"
            )
            prev_is_opener = (prev_ch == "") or (prev_ch in _OPEN_PRECEDERS) or (
                prev_ch == "|" and tokens and tokens[-1] == r"\lvert "
            )
            # Check if preceded by a LaTeX operator word like `\pm`, `\ge`, `\le`, `\neq`, `\in`, `\cdot`, `\times`
            prefix_before = work[:pos].rstrip()
            if re.search(
                r"\\(?:pm|mp|ge|geq|le|leq|neq|approx|equiv|sim|cdot|times|div|in|notin|subset|quad|qquad|;|:|,)\s*$",
                prefix_before,
            ):
                prev_is_opener = True
                prev_is_operand = False

            # Handle double pipe `||` when not closing nested single `|...|`
            if pos + 1 < m_len and work[pos + 1] == "|" and not open_stack:
                after_double = _next_nonspace(pos + 1)
                if norm_depth > 0 and prev_is_operand:
                    norm_depth -= 1
                    tokens.append(r" \Vert")
                    replaced += 2
                    pos += 2
                    continue
                if prev_is_opener and after_double != "" and after_double not in ")]},;":
                    norm_depth += 1
                    tokens.append(r"\Vert ")
                    replaced += 2
                    pos += 2
                    continue
                if prev_is_operand and after_double != "" and after_double not in ")]},;":
                    tokens.append(r" \parallel ")
                    replaced += 2
                    pos += 2
                    continue

            if open_stack and prev_is_operand and (
                next_ch == ""
                or next_ch in ")]}+-=<>*/,:;&|"
                or work[pos + 1 :].lstrip().startswith("\\")
            ):
                open_stack.pop()
                tokens.append(r" \rvert")
                replaced += 1
            elif prev_is_opener and next_ch != "" and next_ch not in ")]},;":
                open_stack.append(len(tokens))
                tokens.append(r"\lvert ")
                replaced += 1
            elif open_stack and not prev_is_opener:
                open_stack.pop()
                tokens.append(r" \rvert")
                replaced += 1
            else:
                tokens.append(r" \mid ")
                replaced += 1
            pos += 1

        # Any unclosed provisional `\lvert` becomes `\vert`
        for tok_idx in open_stack:
            tokens[tok_idx] = r" \vert "

        work = "".join(tokens)

    # Restore `\Vert` and column specs
    work = work.replace(norm_sentinel, r"\Vert")
    for tok, orig_spec in reversed(saved_specs):
        work = work.replace(tok, orig_spec)
    work = re.sub(r"[ \t]{2,}", " ", work).strip()
    return work, replaced


def sanitize_math_pipes_in_cell(cell_text: str) -> Tuple[str, int]:
    """Convert raw `|...|` inside `$...$` and `$$...$$` math within a table cell to GFM-safe LaTeX.

    Also escapes any remaining unescaped raw `|` outside math (INCLUDING inside inline code
    spans, as required by GFM table parsing) to `\\|` so GFM column boundaries never break.
    """
    replaced = 0

    def _fix_display_math(raw_span: str) -> str:
        nonlocal replaced
        inner = raw_span[2:-2]
        fixed_inner, count = _sanitize_math_inner_pipes(inner)
        replaced += count
        return f"$${fixed_inner}$$"

    def _fix_inline_math(raw_span: str) -> str:
        nonlocal replaced
        inner = raw_span[1:-1]
        fixed_inner, count = _sanitize_math_inner_pipes(inner)
        replaced += count
        return f"${fixed_inner}$"

    out = replace_spans(cell_text, iter_display_math_spans(cell_text), _fix_display_math)
    out = replace_spans(out, iter_inline_math_spans(out), _fix_inline_math)

    # Escape any remaining unescaped raw `|` outside `$...$` / `$$...$$`
    # IMPORTANT: Do NOT mask inline code (`mask_inline_code=False`) because GFM splits
    # table cells on unescaped `|` even inside `` `a | b` `` code spans!
    cell_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
        mask_inline_math=True,
    )
    masked = cell_masker.mask(out)
    if "|" in masked:
        rebuilt: List[str] = []
        for idx, ch in enumerate(masked):
            if ch == "|" and not is_escaped(masked, idx):
                rebuilt.append(r"\|")
                replaced += 1
            else:
                rebuilt.append(ch)
        masked = "".join(rebuilt)
    out = cell_masker.unmask(masked)
    return out, replaced


def _has_merged_cells(table_tag: Tag) -> bool:
    """Return True if any `<td>` or `<th>` has `colspan > 1` or `rowspan > 1`."""
    for cell in table_tag.find_all(["td", "th"]):
        for attr in ("colspan", "rowspan"):
            raw = cell.get(attr)
            if raw is not None:
                try:
                    if int(str(raw).strip()) > 1:
                        return True
                except ValueError:
                    pass
    return False


def _render_cell_inline_markdown(cell: Tag) -> str:
    """Extract cell text preserving bold, italic, code, `<br>`, `<sup>`/`<sub>`, and `$...$` math."""
    parts: List[str] = []

    def _wrap_emphasis(raw_inner: str, marker: str) -> str:
        # Preserve leading/trailing spaces OUTSIDE `**...**` / `*...*` so adjacent words never fuse
        lead = " " if raw_inner[:1].isspace() else ""
        trail = " " if raw_inner[-1:].isspace() else ""
        core = raw_inner.strip()
        if not core:
            return lead or trail
        return f"{lead}{marker}{core}{marker}{trail}"

    def _walk(node) -> None:
        if isinstance(node, str):
            parts.append(str(node))
            return
        if not isinstance(node, Tag):
            return
        name = node.name.lower()
        if name == "br":
            parts.append("<br>")
            return
        if name in ("b", "strong"):
            raw_inner = _extract_inner(node)
            wrapped = _wrap_emphasis(raw_inner, "**")
            if wrapped:
                parts.append(wrapped)
            return
        if name in ("i", "em"):
            raw_inner = _extract_inner(node)
            wrapped = _wrap_emphasis(raw_inner, "*")
            if wrapped:
                parts.append(wrapped)
            return
        if name == "code":
            inner = node.get_text()
            if inner:
                if "`" in inner:
                    # CommonMark double-backtick span when inner contains backtick
                    pad = " " if (inner.startswith("`") or inner.endswith("`")) else ""
                    parts.append(f"``{pad}{inner}{pad}``")
                else:
                    parts.append(f"`{inner}`")
            return
        if name == "sup":
            inner = _extract_inner(node).strip()
            if inner:
                parts.append(f"<sup>{inner}</sup>")
            return
        if name == "sub":
            inner = _extract_inner(node).strip()
            if inner:
                parts.append(f"<sub>{inner}</sub>")
            return
        if name == "img":
            alt = node.get("alt", "")
            src = node.get("src", "")
            if src:
                parts.append(f"![{alt}]({src})")
            return
        if name == "a":
            href = str(node.get("href") or "").strip()
            label = _extract_inner(node).strip()
            if href and label:
                parts.append(f"[{label}]({href})")
            elif label:
                parts.append(label)
            elif href:
                parts.append(href)
            return
        if name == "table":
            # Flatten simple nested <table> (without colspan/rowspan) inline for GFM compatibility
            nested_rows: List[str] = []
            for ntr in _direct_table_rows(node):
                ncells = [
                    _render_cell_inline_markdown(nc).strip()
                    for nc in ntr.find_all(["th", "td"], recursive=False)
                ]
                ncells = [nc for nc in ncells if nc]
                if ncells:
                    nested_rows.append("; ".join(ncells))
            if nested_rows:
                parts.append("<br>".join(nested_rows))
            return
        for child in node.children:
            _walk(child)

    def _extract_inner(tag: Tag) -> str:
        sub: List[str] = []
        for ch in tag.children:
            if isinstance(ch, str):
                sub.append(str(ch))
            elif isinstance(ch, Tag):
                if ch.name.lower() == "br":
                    sub.append("<br>")
                else:
                    # Preserve edge spaces of child tags without stripping recursively
                    child_parts: List[str] = []
                    outer_parts_len = len(parts)
                    _walk(ch)
                    child_parts.extend(parts[outer_parts_len:])
                    del parts[outer_parts_len:]
                    sub.append("".join(child_parts))
        return "".join(sub)

    for child in cell.children:
        _walk(child)

    text = "".join(parts)
    # Normalize internal newlines and whitespace
    text = re.sub(r"[ \t]*\r?\n[ \t]*", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    # Trim stray spaces inside `$ ... $` using backslash-safe span scanner
    text = replace_spans(
        text,
        iter_inline_math_spans(text),
        lambda s: f"${s[1:-1].strip()}$",
    )
    return text


def _is_short_or_value_cell(cell: str) -> bool:
    """Return True if a cell looks numeric, symbolic, math-only, code-only, or short value."""
    s = cell.strip()
    if not s:
        return True
    # Pure inline math or code token
    if (s.startswith("$") and s.endswith("$") and s.count("$") == 2) or (
        s.startswith("`") and s.endswith("`") and s.count("`") == 2
    ):
        return len(s) <= 36
    # Numeric / unit value (e.g. `590 ps`, `n/a`, `0`, `-10 ps`, `100%`, `3:1`)
    if re.fullmatch(
        r"[-+~≈<>≤≥]?\d[\d.,/\-:×x\s]*(?:%|ps|ns|us|ms|s|fs|fF|pF|nF|uF|V|mV|A|mA|uA|nA|Hz|kHz|MHz|GHz|mm|um|nm|cm|m|W|mW|uW|k|M|G|Ω|kΩ)?",
        s,
        re.IGNORECASE,
    ):
        return True
    if s.lower() in ("n/a", "yes", "no", "có", "không", "—", "-", "x", "✓", "✗"):
        return True
    return len(s) <= 16 and len(s.split()) <= 2


def _direct_table_rows(table_tag: Tag) -> List[Tag]:
    """Return direct `<tr>` children of `table_tag` (including under `thead`/`tbody`/`tfoot`),
    excluding `<tr>` elements belonging to nested `<table>` blocks.
    """
    rows: List[Tag] = []
    for child in table_tag.children:
        if not isinstance(child, Tag):
            continue
        cname = child.name.lower()
        if cname == "tr":
            rows.append(child)
        elif cname in ("thead", "tbody", "tfoot"):
            rows.extend(child.find_all("tr", recursive=False))
    if not rows:
        rows = table_tag.find_all("tr")
    return rows


def _choose_column_alignment(col_cells: List[str]) -> str:
    """Auto-align column: `:---:` for short/numeric/value columns, `:---` for descriptive text."""
    non_empty = [c.strip() for c in col_cells if c.strip()]
    if not non_empty:
        return ":---:"

    # Strip bold-only divider rows from alignment stats
    data_cells = [
        c for c in non_empty if not (c.startswith("**") and c.endswith("**"))
    ] or non_empty

    short_ratio = sum(1 for c in data_cells if _is_short_or_value_cell(c)) / len(
        data_cells
    )
    max_len = max(len(c) for c in data_cells)
    avg_len = sum(len(c) for c in data_cells) / len(data_cells)

    if short_ratio >= 0.7 and max_len <= 40:
        return ":---:"
    if avg_len <= 14 and max_len <= 24:
        return ":---:"
    return ":---"


_HTML_TABLE_US_DOLLAR_RE = re.compile(r"\b(US[ \t]+)\$(?!\$)")


def _escape_us_currency_in_html_cell(inner: str) -> str:
    """Escape `US $` (e.g. `US $0.10`, `(US $)`) to `US \\$` inside preserved HTML table cells."""
    return _HTML_TABLE_US_DOLLAR_RE.sub(r"\1\\$", inner)


def _format_clean_html_table(table_tag: Tag) -> str:
    """Return a clean, centered HTML `<table>` for layout/colspan/rowspan/nested tables."""
    # Preserve optional <caption> without data loss
    caption_html = ""
    cap_tag = table_tag.find("caption", recursive=False)
    if cap_tag is not None:
        cap_inner = re.sub(r"\r?\n+", " ", cap_tag.decode_contents().strip())
        cap_inner = _escape_us_currency_in_html_cell(cap_inner)
        if cap_inner:
            caption_html = f"  <caption>{cap_inner}</caption>\n"

    # Only iterate direct rows of this table (or rows under thead/tbody/tfoot of this table, not nested tables)
    rows = _direct_table_rows(table_tag)

    rows_html: List[str] = []
    for tr in rows:
        cells_html: List[str] = []
        for cell in tr.find_all(["th", "td"], recursive=False):
            tag_name = cell.name.lower()
            attrs = []
            for attr in ("colspan", "rowspan", "align"):
                val = cell.get(attr)
                if val is not None:
                    val_str = " ".join(val) if isinstance(val, list) else str(val)
                    attrs.append(f'{attr}="{html_lib.escape(val_str, quote=True)}"')
            attr_str = (" " + " ".join(attrs)) if attrs else ""
            # Replace blank lines inside `<td>` so CommonMark never terminates the HTML block early
            inner = cell.decode_contents().strip()
            inner = re.sub(r"\r?\n[ \t]*\r?\n+", "<br>", inner)
            inner = _escape_us_currency_in_html_cell(inner)
            cells_html.append(f"<{tag_name}{attr_str}>{inner}</{tag_name}>")
        rows_html.append("  <tr>" + "".join(cells_html) + "</tr>")

    style_raw = table_tag.get("style", "")
    style_attr = " ".join(style_raw) if isinstance(style_raw, list) else str(style_raw or "")
    if not style_attr:
        open_tag = '<table style="margin: 0 auto;">'
    else:
        open_tag = f'<table style="{html_lib.escape(style_attr, quote=True)}">'
    return open_tag + "\n" + caption_html + "\n".join(rows_html) + "\n</table>"


def html_table_to_gfm(html: str) -> Tuple[str, bool, int]:
    """Convert a single HTML `<table>...</table>` snippet to GFM Markdown.

    Returns `(rendered_text, converted_to_gfm, math_pipes_fixed)`.
    If any cell (outer or nested) has `colspan > 1` or `rowspan > 1`, returns
    clean centered HTML with `converted_to_gfm = False`. Simple nested tables
    without merged cells are flattened cleanly into GFM so Gate 1 passes.
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        return html, False, 0

    if _has_merged_cells(table):
        return _format_clean_html_table(table), False, 0

    raw_rows: List[Tuple[bool, List[str]]] = []
    for tr in _direct_table_rows(table):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        is_header_row = all(c.name.lower() == "th" for c in cells)
        rendered_cells = [_render_cell_inline_markdown(c) for c in cells]
        raw_rows.append((is_header_row, rendered_cells))

    if not raw_rows:
        return html, False, 0

    num_cols = max(len(r[1]) for r in raw_rows)
    if num_cols == 0:
        return html, False, 0

    pipes_fixed = 0
    normalized_rows: List[List[str]] = []
    for _, cells in raw_rows:
        padded = list(cells) + [""] * (num_cols - len(cells))
        sanitized_row: List[str] = []
        for c in padded:
            sc, pf = sanitize_math_pipes_in_cell(c)
            pipes_fixed += pf
            sanitized_row.append(sc)
        normalized_rows.append(sanitized_row)

    header = normalized_rows[0]
    body_rows = normalized_rows[1:]

    # Compute column alignments from body rows (or header if single-row table)
    alignments: List[str] = []
    for col_idx in range(num_cols):
        col_vals = [r[col_idx] for r in body_rows] if body_rows else [header[col_idx]]
        alignments.append(_choose_column_alignment(col_vals))

    def _fmt_row(row: List[str]) -> str:
        # Clean formatting for bold section divider rows: `| **Section** | | ... |`
        if (
            row
            and row[0].startswith("**")
            and row[0].endswith("**")
            and all(not c for c in row[1:])
        ):
            tail = " | ".join("" for _ in row[1:])
            return f"| {row[0]} | {tail} |" if len(row) > 1 else f"| {row[0]} |"
        return "| " + " | ".join(row) + " |"

    lines = [
        _fmt_row(header),
        "| " + " | ".join(alignments) + " |",
    ]
    for r in body_rows:
        lines.append(_fmt_row(r))

    # Preserve optional HTML <caption> above the GFM table
    cap_tag = table.find("caption", recursive=False)
    if cap_tag is not None:
        cap_txt = _render_cell_inline_markdown(cap_tag)
        if cap_txt:
            return f"**{cap_txt}**\n\n" + "\n".join(lines), True, pipes_fixed

    return "\n".join(lines), True, pipes_fixed


def _split_unescaped_pipes(s: str) -> List[str]:
    """Split `s` on unescaped `|` characters (even-backslash safe)."""
    parts: List[str] = []
    start = 0
    for idx, ch in enumerate(s):
        if ch == "|" and not is_escaped(s, idx):
            parts.append(s[start:idx])
            start = idx + 1
    parts.append(s[start:])
    return parts


def _split_gfm_row_cells(rest: str, expected_cols: int) -> Tuple[str, List[str], str]:
    """Split a GFM table row body (after blockquote prefix) into `(lead, cells, trail)`
    strictly per-cell, keeping raw `|` inside `$...$` / `$$...$$` math together ONLY when
    the row has more `|` separators than `expected_cols`.
    """
    m_lead = re.match(r"^([ \t]*\|?)", rest)
    lead = m_lead.group(1) if m_lead else ""
    body = rest[len(lead) :]
    trail = ""
    if body:
        m_trail = re.search(r"(\|[ \t]*)$", body)
        if m_trail and not is_escaped(body, m_trail.start()):
            trail = m_trail.group(1)
            body = body[: m_trail.start()]

    raw_parts = _split_unescaped_pipes(body)
    if len(raw_parts) <= expected_cols:
        return lead, raw_parts, trail

    # Row has extra raw `|` characters (inside math spans): scan left-to-right keeping
    # balanced non-currency `$...$` / `$$...$$` spans intact within a single cell.
    cells: List[str] = []
    start = 0
    in_disp = False
    in_inline = False
    in_code_ticks = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "`" and not in_disp and not in_inline and not is_escaped(body, i):
            j = i
            while j < n and body[j] == "`":
                j += 1
            ticks = j - i
            if in_code_ticks == 0:
                in_code_ticks = ticks
            elif in_code_ticks == ticks:
                in_code_ticks = 0
            i = j
            continue
        if in_code_ticks == 0 and ch == "$" and not is_escaped(body, i):
            if i + 1 < n and body[i + 1] == "$":
                if not in_inline:
                    in_disp = not in_disp
                i += 2
                continue
            if not in_disp:
                if not in_inline:
                    # Do NOT treat currency-at-cell-end (`$10 |`) as opening inline math!
                    if not re.match(r"^\d+(?:[.,]\d+)*[ \t]*(?:\||$)", body[i + 1 :]):
                        in_inline = True
                else:
                    in_inline = False
            i += 1
            continue
        if (
            ch == "|"
            and not is_escaped(body, i)
            and not in_disp
            and not in_inline
            and in_code_ticks == 0
        ):
            cells.append(body[start:i])
            start = i + 1
        i += 1

    # If an unclosed stray `$` left math open at EOL, split the trailing segment on `|`
    # so we never collapse unrelated columns together.
    tail_seg = body[start:]
    if in_inline or in_disp:
        cells.extend(_split_unescaped_pipes(tail_seg))
    else:
        cells.append(tail_seg)
    return lead, cells, trail


def _fix_pipes_in_existing_gfm_tables(text: str) -> Tuple[str, int, int]:
    """Scan pre-existing GFM Markdown tables (including inside nested callouts/blockquotes),
    sanitize raw `|` inside `$...$` and `$$...$$` math strictly PER-CELL, and auto-align
    all-bare `| --- | --- |` separator rows using `_choose_column_alignment()`.
    """
    lines = text.split("\n")
    out_lines: List[str] = []
    fixed = 0
    aligned_tables = 0

    i = 0
    n = len(lines)
    sep_re = re.compile(
        r"^(?P<bq>(?:[ \t]*>[ \t]*)*)[ \t]*\|?(?:[ \t]*:?-{2,}:?[ \t]*\|)+[ \t]*:?-{2,}:?[ \t]*\|?[ \t]*$"
    )
    bq_strip_re = re.compile(r"^(?P<bq>(?:[ \t]*>[ \t]*)*)(?P<rest>.*)$")

    def _strip_bq(line: str) -> Tuple[str, str]:
        m = bq_strip_re.match(line)
        return (m.group("bq") or "", m.group("rest")) if m else ("", line)

    def _split_sep_cells(sep_rest: str) -> List[str]:
        s = sep_rest.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return s.split("|")

    def _count_sep_cols(sep_rest: str) -> int:
        return max(1, len(_split_sep_cells(sep_rest)))

    def _fix_cell_math(cell: str) -> str:
        nonlocal fixed
        if "$" not in cell or "|" not in cell:
            return cell

        def _fix_disp(raw_span: str) -> str:
            nonlocal fixed
            inner = raw_span[2:-2]
            if "|" not in inner:
                return raw_span
            fixed_inner, cnt = _sanitize_math_inner_pipes(inner)
            fixed += cnt
            return f"$${fixed_inner}$$"

        def _fix_inline(raw_span: str) -> str:
            nonlocal fixed
            inner = raw_span[1:-1]
            if "|" not in inner:
                return raw_span
            fixed_inner, cnt = _sanitize_math_inner_pipes(inner)
            fixed += cnt
            return f"${fixed_inner}$"

        res = replace_spans(cell, iter_display_math_spans(cell), _fix_disp)
        res = replace_spans(res, iter_inline_math_spans(res), _fix_inline)
        return res

    while i < n:
        if i + 1 < n:
            m_sep = sep_re.match(lines[i + 1])
            bq0, rest0 = _strip_bq(lines[i])
            if m_sep and "|" in rest0 and (m_sep.group("bq") or "").count(">") == bq0.count(">"):
                bq_depth = bq0.count(">")
                sep_bq, sep_rest = _strip_bq(lines[i + 1])
                sep_cells = _split_sep_cells(sep_rest)
                expected_cols = max(1, len(sep_cells))
                table_block = [lines[i], lines[i + 1]]
                j = i + 2
                while j < n:
                    bqj, restj = _strip_bq(lines[j])
                    if bqj.count(">") == bq_depth and "|" in restj and restj.strip():
                        table_block.append(lines[j])
                        j += 1
                    else:
                        break

                rebuilt_rows: List[str] = []
                parsed_rows_cells: List[List[str]] = []
                for idx, row in enumerate(table_block):
                    if idx == 1:
                        rebuilt_rows.append(row)
                        continue
                    row_bq, row_rest = _strip_bq(row)
                    lead, cells, trail = _split_gfm_row_cells(row_rest, expected_cols)
                    if "$" in row:
                        cells = [_fix_cell_math(c) for c in cells]
                        rebuilt_rows.append(row_bq + lead + "|".join(cells) + trail)
                    else:
                        rebuilt_rows.append(row)
                    padded = [c.strip() for c in cells] + [""] * max(0, expected_cols - len(cells))
                    parsed_rows_cells.append(padded[:expected_cols])

                # Auto-align all-bare `| --- | --- |` separator rows (no explicit `:` markers).
                # Once aligned to `:---:` / `:---`, every cell has `:`, making this 100% idempotent.
                if all(":" not in sc for sc in sep_cells):
                    data_rows = parsed_rows_cells[1:] if len(parsed_rows_cells) > 1 else parsed_rows_cells[:1]
                    alignments: List[str] = []
                    for col_idx in range(expected_cols):
                        col_vals = [r[col_idx] for r in data_rows]
                        alignments.append(_choose_column_alignment(col_vals))
                    indent_m = re.match(r"^[ \t]*", sep_rest)
                    lead_ws = indent_m.group(0) if indent_m else ""
                    new_sep = f"{sep_bq}{lead_ws}| " + " | ".join(alignments) + " |"
                    if new_sep != rebuilt_rows[1]:
                        rebuilt_rows[1] = new_sep
                        aligned_tables += 1

                out_lines.extend(rebuilt_rows)
                i = j
                continue

        out_lines.append(lines[i])
        i += 1

    return "\n".join(out_lines), fixed, aligned_tables


def _extract_table_caption_title(m: re.Match[str]) -> str:
    """Extract caption title from `_TABLE_CAPTION_RE` without breaking trailing `**bold**` terms."""
    raw = (m.group("title") or "").strip()
    em_open = m.group("em_open") or ""
    em_mid = m.group("em_mid") or ""
    if em_open and not em_mid:
        # Caption wrapper opened before keyword and was not closed after number (`**Bảng 10.1: Title**`)
        if raw.endswith(em_open):
            raw = raw[: -len(em_open)].strip()
    else:
        # Label is balanced or unemphasized: only unwrap if the ENTIRE title is a single outer emphasis pair
        for marker in ("**", "*"):
            mlen = len(marker)
            if (
                len(raw) > 2 * mlen
                and raw.startswith(marker)
                and raw.endswith(marker)
                and marker not in raw[mlen:-mlen]
            ):
                raw = raw[mlen:-mlen].strip()
                break
    return raw


def normalize_table_captions(text: str) -> Tuple[str, int]:
    """Normalize table captions immediately preceding a GFM or HTML table to `**Bảng X.y:** <Title>`."""
    lines = text.split("\n")
    n = len(lines)
    count = 0

    def _next_nonblank(start: int, in_bq: bool) -> int:
        k = start
        while k < n:
            s = lines[k].strip()
            if not s or (in_bq and re.fullmatch(r"(?:>[ \t]*)+", s)):
                k += 1
            else:
                break
        return k

    out: List[str] = []
    i = 0
    while i < n:
        line = lines[i]
        m = _TABLE_CAPTION_RE.match(line)
        if m:
            bq = m.group("bq") or ""
            in_bq = ">" in bq
            kw = m.group("kw")
            num = m.group("num")
            raw_title = _extract_table_caption_title(m)

            # Guard against narrative prose sentences starting with `Bảng 10.1 trình bày ...`
            is_strict_caption = (
                kw in ("BẢNG", "TABLE")
                or bool(m.group("em_open"))
                or bool(m.group("sep_pre") or m.group("sep_post"))
            )
            if not is_strict_caption and (
                _PROSE_TABLE_REF_RE.match(raw_title) or len(raw_title) > 160
            ):
                out.append(line)
                i += 1
                continue

            # Merge hard-break (`  \n`) wrapped multi-line table captions
            cap_end = i + 1
            title = raw_title
            while cap_end < n and lines[cap_end - 1].endswith("  "):
                cont = lines[cap_end].strip()
                if not cont or cont.startswith(("#", "!", "|", ">", "-", "*", "$", "<table")):
                    break
                title = f"{title} {cont}".strip()
                cap_end += 1

            nxt = _next_nonblank(cap_end, in_bq)
            is_table_following = False
            if nxt < n:
                nxt_s = lines[nxt].lstrip()
                if nxt_s.startswith("|") or nxt_s.lower().startswith("<table"):
                    is_table_following = True
                elif nxt_s.startswith(">") and (
                    "| " in nxt_s or "<table" in nxt_s.lower()
                ):
                    is_table_following = True

            if is_table_following:
                formatted = f"{bq}**Bảng {num}:** {title}"
                if cap_end > i + 1 or lines[i] != formatted:
                    count += 1
                out.append(formatted)
                i = cap_end
                continue

        out.append(line)
        i += 1

    return "\n".join(out), count


def convert_tables_in_markdown(text: str) -> TableConvertResult:
    """Convert HTML `<table>` blocks to GFM (preserving colspan/rowspan), sanitize math pipes, and format captions."""
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_code=False,
        mask_html_comments=True,
    )
    masked = masker.mask(text)

    stats: Dict[str, int] = {
        "html_tables_converted": 0,
        "html_tables_preserved": 0,
        "table_math_pipes_fixed": 0,
        "gfm_tables_aligned": 0,
        "table_captions_normalized": 0,
    }

    table_spans = _find_top_level_html_tables(masked)
    if table_spans:
        pieces: List[str] = []
        last = 0
        for start, end in table_spans:
            pieces.append(masked[last:start])
            raw_html = masked[start:end]

            # Detect whether this `<table>` starts inside a blockquote/callout line (e.g. `> <table>`)
            line_start = masked.rfind("\n", 0, start) + 1
            line_prefix = masked[line_start:start]
            bq_m = re.match(r"^([ \t]*>[ \t]*)+$", line_prefix)
            bq_prefix = line_prefix if bq_m else ""

            # Strip blockquote `> ` prefixes from inner lines before HTML parsing
            clean_html = raw_html
            if bq_prefix:
                clean_html = "\n".join(
                    re.sub(r"^(?:[ \t]*>[ \t]*)+", "", ln) for ln in raw_html.split("\n")
                )

            rendered, converted, pf = html_table_to_gfm(clean_html)
            stats["table_math_pipes_fixed"] += pf
            if converted:
                stats["html_tables_converted"] += 1
            else:
                stats["html_tables_preserved"] += 1

            # Re-apply blockquote prefix to lines 2..N so callout never splits!
            if bq_prefix and "\n" in rendered:
                r_lines = rendered.split("\n")
                rendered = "\n".join(
                    [r_lines[0]] + [f"{bq_prefix}{rl}" for rl in r_lines[1:]]
                )

            pieces.append(rendered)
            last = end
        pieces.append(masked[last:])
        work = "".join(pieces)
    else:
        work = masked

    # Also sanitize math pipes and auto-align bare `---` separators in existing GFM tables
    work, existing_pipes, aligned_tables = _fix_pipes_in_existing_gfm_tables(work)
    stats["table_math_pipes_fixed"] += existing_pipes
    stats["gfm_tables_aligned"] = aligned_tables

    # Format captions immediately above tables as `**Bảng X.y:** <Title>`
    work, caps = normalize_table_captions(work)
    stats["table_captions_normalized"] = caps

    return TableConvertResult(text=masker.unmask(work), stats=stats)
