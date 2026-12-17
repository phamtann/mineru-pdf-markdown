"""Stage 4: Offline Static MathML HTML Builder.

Converts polished Obsidian textbook Markdown (with YAML frontmatter, LaTeX math,
multi-part figure grids, wide tables, collapsible callouts, code blocks,
bidirectional footnotes, and exercises) into a self-contained static MathML HTML
reader matching the golden textbook UI.
"""

from __future__ import annotations

import html as html_lib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import quote, unquote

from markdown_it import MarkdownIt

from mineru_md.html.katex_runner import (
    ASSETS_DIR,
    KaTeXBatchRenderer,
    extract_latex_tag,
)

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    yaml = None


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class HtmlBuildOptions:
    """Configuration options for :func:`build_html`."""

    theme_default: Literal["dark", "light"] = "dark"
    offline_strict: bool = False
    auto_install_katex: bool = True
    katex_dir: Optional[Path] = None
    lang: str = "vi"
    wide_table_cols: int = 8
    storage_key: Optional[str] = None
    renderer: Optional[KaTeXBatchRenderer] = None
    preferred_runtime: Optional[str] = None


@dataclass
class HtmlBuildResult:
    """Summary returned by :func:`build_html`."""

    input_path: Path
    output_path: Path
    title: str
    headings_count: int = 0
    math_inline_count: int = 0
    math_display_count: int = 0
    figures_count: int = 0
    tables_count: int = 0
    callouts_count: int = 0
    code_blocks_count: int = 0
    footnotes_count: int = 0
    exercises_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": str(self.input_path),
            "output_path": str(self.output_path),
            "title": self.title,
            "headings_count": self.headings_count,
            "math_inline_count": self.math_inline_count,
            "math_display_count": self.math_display_count,
            "figures_count": self.figures_count,
            "tables_count": self.tables_count,
            "callouts_count": self.callouts_count,
            "code_blocks_count": self.code_blocks_count,
            "footnotes_count": self.footnotes_count,
            "exercises_count": self.exercises_count,
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# SVG Icons (inline, zero external assets)
# ---------------------------------------------------------------------------

_ICON_MENU = (
    '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/>'
    '<line x1="3" y1="18" x2="21" y2="18"/></svg>'
)

_ICON_COPY = (
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>'
    '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'
)

_ICON_CHEVRON = (
    '<svg class="chevron-svg" viewBox="0 0 24 24" width="18" height="18" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
    'aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>'
)

_CALLOUT_ICONS: dict[str, str] = {
    "example": (
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 '
        '12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>'
    ),
    "info": (
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
    ),
    "abstract": (
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>'
        '<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>'
    ),
    "note": (
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<line x1="16" y1="13" x2="8" y2="13"/>'
        '<line x1="16" y1="17" x2="8" y2="17"/></svg>'
    ),
}

_LANG_LABELS: dict[str, str] = {
    "spice": "SPICE",
    "hspice": "SPICE",
    "verilog": "Verilog",
    "systemverilog": "SystemVerilog",
    "sv": "SystemVerilog",
    "vhdl": "VHDL",
    "asm": "Assembly",
    "mips": "MIPS Assembly",
    "c": "C",
    "cpp": "C++",
    "python": "Python",
    "py": "Python",
    "perl": "Perl",
    "bash": "Shell",
    "sh": "Shell",
    "powershell": "PowerShell",
    "json": "JSON",
    "yaml": "YAML",
    "text": "Text",
    "txt": "Text",
    "": "Text",
}

_GOOGLE_FONTS_HREF = (
    "https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:"
    "ital,wght@0,400;0,500;0,600;0,700;1,400;1,600&amp;"
    "family=JetBrains+Mono:wght@400;500;600&amp;display=swap"
)


# ---------------------------------------------------------------------------
# Helpers: slugify, YAML frontmatter, captions, table splitting
# ---------------------------------------------------------------------------


def slugify_vi(text: str) -> str:
    """Create a URL/HTML-safe ASCII slug from Vietnamese/Unicode text."""
    s = re.sub(r"<[^>]+>", "", text)
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-") or "section"


def _strip_html_tags(text: str) -> str:
    """Strip HTML tags and normalize whitespace for ARIA labels."""
    clean = re.sub(r"<annotation[^>]*>.*?</annotation>", "", text, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"<[^>]+>", "", clean)
    clean = html_lib.unescape(clean)
    return re.sub(r"\s+", " ", clean).strip()


def _parse_frontmatter(md_text: str) -> tuple[dict[str, Any], str]:
    """Extract leading YAML frontmatter if present."""
    text = md_text.lstrip("\ufeff")
    match = re.match(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|$)", text, flags=re.DOTALL)
    if not match:
        return {}, text

    raw_yaml = match.group(1)
    body = text[match.end() :]
    meta: dict[str, Any] = {}
    if yaml is not None:
        try:
            loaded = yaml.safe_load(raw_yaml)
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}
    else:  # pragma: no cover
        for line in raw_yaml.splitlines():
            if ":" in line and not line.startswith((" ", "\t", "-")):
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, body


def _extract_footnotes(body: str) -> tuple[str, dict[str, str]]:
    """Extract Markdown footnote definitions ``[^id]: ...`` outside code fences."""
    lines = body.splitlines()
    out_lines: list[str] = []
    footnotes: dict[str, str] = {}
    in_fence = False
    fence_char = ""
    fence_len = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        unquoted = re.sub(r"^(?:\s*>\s?)+", "", line).lstrip()
        fence_m = re.match(r"^(`{3,}|~{3,})", unquoted)
        if fence_m:
            ch = fence_m.group(1)[0]
            flen = len(fence_m.group(1))
            if not in_fence:
                in_fence = True
                fence_char = ch
                fence_len = flen
            elif ch == fence_char and flen >= fence_len and re.match(
                rf"^{re.escape(ch)}{{{fence_len},}}\s*$", unquoted
            ):
                in_fence = False
                fence_char = ""
                fence_len = 0
            out_lines.append(line)
            i += 1
            continue

        if not in_fence:
            fn_m = re.match(r"^\[\^([^\]]+)\]:\s*(.*)$", line)
            if fn_m:
                fn_id = fn_m.group(1).strip()
                parts = [fn_m.group(2).strip()]
                i += 1
                while i < len(lines) and (
                    lines[i].startswith("    ") or lines[i].startswith("\t")
                ):
                    parts.append(lines[i].strip())
                    i += 1
                footnotes[fn_id] = " ".join(p for p in parts if p)
                continue

        out_lines.append(line)
        i += 1

    return "\n".join(out_lines), footnotes


def _normalize_img_src(src: str) -> str:
    """Normalize local image paths (Windows backslashes -> ``/``) and URI-encode unsafe chars."""
    s = src.strip()
    if not s or re.match(r"^(?:https?://|data:|//)", s, flags=re.IGNORECASE):
        return s
    s = s.replace("\\", "/")
    # Decode once then re-encode unsafe URI characters (spaces, #, ?, etc.) while keeping path/unicode readable
    decoded = unquote(s)
    return quote(decoded, safe="/:@!$&'()*+,;=-._~")


def _split_img_alt_width(raw_alt: str) -> tuple[str, Optional[str]]:
    """Split Obsidian ``alt|WIDTH`` or ``alt\\|WIDTH`` into ``(clean_alt, width)``."""
    w_m = re.search(r"\\?\|(\d+)(?:x\d+)?\s*$", raw_alt)
    if w_m:
        width = w_m.group(1)
        clean_alt = raw_alt[: w_m.start()].strip()
    else:
        width = None
        clean_alt = raw_alt.replace(r"\|", "|").strip()
    return clean_alt, width


def _parse_img_markdown_at(text: str, pos: int) -> Optional[tuple[str, Optional[str], str, int]]:
    """Parse ``![alt|WIDTH](src)`` or ``![alt](<src with spaces>)`` starting at ``pos``.

    Returns ``(clean_alt, width, normalized_src, end_pos)`` or ``None``.
    """
    n = len(text)
    if pos + 4 > n or text[pos : pos + 2] != "![":
        return None
    # Find closing ']' respecting backslash escapes
    i = pos + 2
    while i < n:
        if text[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if text[i] == "]":
            break
        if text[i] == "\n":
            return None
        i += 1
    if i >= n or text[i] != "]" or i + 1 >= n or text[i + 1] != "(":
        return None

    raw_alt = text[pos + 2 : i]
    j = i + 2
    while j < n and text[j] in (" ", "\t"):
        j += 1
    if j >= n:
        return None

    # Angle-bracket destination: ![alt](<path with spaces.png> "opt title")
    if text[j] == "<":
        end_ang = text.find(">", j + 1)
        if end_ang == -1 or "\n" in text[j + 1 : end_ang]:
            return None
        raw_src = text[j + 1 : end_ang].strip()
        k = end_ang + 1
        while k < n and text[k] in (" ", "\t"):
            k += 1
        if k < n and text[k] in ('"', "'"):
            q = text[k]
            k += 1
            while k < n and text[k] != q:
                if text[k] == "\\" and k + 1 < n:
                    k += 2
                    continue
                k += 1
            if k >= n:
                return None
            k += 1
            while k < n and text[k] in (" ", "\t"):
                k += 1
        if k >= n or text[k] != ")":
            return None
        end_pos = k + 1
    else:
        # Standard destination supporting balanced parentheses and optional title/spaces
        k = j
        paren_depth = 0
        while k < n:
            ch = text[k]
            if ch == "\\" and k + 1 < n:
                k += 2
                continue
            if ch == "\n":
                return None
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                if paren_depth == 0:
                    break
                paren_depth -= 1
            k += 1
        if k >= n or text[k] != ")":
            return None
        inner = text[j:k].strip()
        if not inner:
            return None
        # Strip optional trailing title "title" or 'title'
        title_m = re.match(r"^(.*?)\s+(?:\"[^\"]*\"|'[^']*')\s*$", inner)
        raw_src = title_m.group(1).strip() if title_m else inner
        end_pos = k + 1

    if not raw_src:
        return None
    clean_alt, width = _split_img_alt_width(raw_alt)
    return clean_alt, width, _normalize_img_src(raw_src), end_pos


def _parse_img_markdown(token: str) -> Optional[tuple[str, Optional[str], str]]:
    """Parse standalone ``![alt|WIDTH](src)`` or ``![alt](<src with spaces>)`` -> ``(clean_alt, width, src)``."""
    s = token.strip()
    parsed = _parse_img_markdown_at(s, 0)
    if parsed is None or parsed[3] != len(s):
        return None
    return parsed[0], parsed[1], parsed[2]


_RE_FIG_CAPTION = re.compile(
    r"^\*(Hình|HÌNH|Figure|Fig\.?)\s+([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*)\s*([:.]?)\s*(.*?)\*\s*$"
)

_RE_TABLE_CAPTION = re.compile(
    r"^(?:\*\*(Bảng|BẢNG|Table)\s+([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*)\s*([:.]?)\*\*\s*([:.]?)\s*(.*)"
    r"|\*(Bảng|BẢNG|Table)\s+([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*)\s*([:.]?)\s*(.*?)\*)\s*$"
)

def _parse_sublabel_line(line: str) -> Optional[str]:
    """Match italicized (``*(a) Label*``) or short plain (``(a)``, ``(d)``, ``(a) Label``)
    figure sub-label lines, guarding against full prose sentences."""
    s = line.strip()
    if not s or _parse_figure_caption(s) is not None:
        return None
    # Italicized sublabel: *(a)* or *(c) Đặc tính truyền đạt DC*
    m_em = re.match(r"^\*\s*(\([a-z0-9]{1,2}\)(?:\s+[^*]+)?)\s*\*\s*$", s, flags=re.IGNORECASE)
    if m_em:
        return m_em.group(1).strip()
    # Plain un-italicized sublabel: (a), (d), or short (a) Label (never full prose)
    m_plain = re.match(r"^(\([a-z0-9]{1,2}\))(?:\s+(.+))?$", s, flags=re.IGNORECASE)
    if m_plain:
        tag = m_plain.group(1)
        rest = (m_plain.group(2) or "").strip()
        if not rest:
            return tag
        if len(rest) <= 80 and ". " not in rest and not re.search(r"[.!?]$", rest):
            return f"{tag} {rest}"
    return None


def _parse_figure_caption(line: str) -> Optional[tuple[str, str, str]]:
    """Match ``*Hình X.y: caption*`` -> ``(label_prefix, fig_num, caption_rest)``."""
    m = _RE_FIG_CAPTION.match(line.strip())
    if not m:
        return None
    kind = "Hình" if m.group(1).lower().startswith("h") else m.group(1)
    num = m.group(2)
    rest = m.group(4).strip()
    return kind, num, rest


def _parse_table_caption(line: str) -> Optional[tuple[str, str, str]]:
    """Match ``**Bảng X.y:** title`` -> ``(kind, table_num, title_rest)``."""
    m = _RE_TABLE_CAPTION.match(line.strip())
    if not m:
        return None
    if m.group(1) is not None:
        kind = "Bảng" if m.group(1).lower().startswith("b") else m.group(1)
        num = m.group(2)
        rest = m.group(5).strip()
    else:
        kind = "Bảng" if m.group(6).lower().startswith("b") else m.group(6)
        num = m.group(7)
        rest = m.group(9).strip()
    return kind, num, rest


def _split_gfm_row(line: str) -> list[str]:
    """Split a GFM table row on unescaped ``|`` outside inline code and math (``$`` / ``$$``)."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        # Ensure trailing pipe is not escaped (odd number of preceding backslashes)
        bs = 0
        k = len(s) - 2
        while k >= 0 and s[k] == "\\":
            bs += 1
            k -= 1
        if bs % 2 == 0:
            s = s[:-1]

    cells: list[str] = []
    buf: list[str] = []
    i = 0
    code_ticks = 0  # 0 = outside code, N = inside N-backtick code span
    math_dollars = 0  # 0 = outside math, 1 = inside $...$, 2 = inside $$...$$
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n and code_ticks == 0:
            buf.append(ch)
            buf.append(s[i + 1])
            i += 2
            continue
        if ch == "`" and math_dollars == 0:
            j = i
            while j < n and s[j] == "`":
                j += 1
            run = j - i
            if code_ticks == 0:
                code_ticks = run
            elif run == code_ticks:
                code_ticks = 0
            buf.append(s[i:j])
            i = j
            continue
        if ch == "$" and code_ticks == 0:
            if i + 1 < n and s[i + 1] == "$":
                if math_dollars == 0:
                    math_dollars = 2
                    buf.append("$$")
                    i += 2
                    continue
                if math_dollars == 2:
                    math_dollars = 0
                    buf.append("$$")
                    i += 2
                    continue
            if math_dollars == 0:
                math_dollars = 1
            elif math_dollars == 1:
                math_dollars = 0
            buf.append(ch)
            i += 1
            continue
        if ch == "|" and code_ticks == 0 and math_dollars == 0:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def _unescape_table_pipes(cell: str) -> str:
    """Unescape ``\\|`` -> ``|`` ONLY outside inline code spans and ``$...$`` / ``$$...$$`` math."""
    out: list[str] = []
    i = 0
    n = len(cell)
    code_ticks = 0
    math_dollars = 0
    while i < n:
        ch = cell[i]
        if ch == "\\" and i + 1 < n and code_ticks == 0:
            nxt = cell[i + 1]
            if nxt == "|" and math_dollars == 0:
                out.append("|")
                i += 2
                continue
            out.append(ch)
            out.append(nxt)
            i += 2
            continue
        if ch == "`" and math_dollars == 0:
            j = i
            while j < n and cell[j] == "`":
                j += 1
            run = j - i
            if code_ticks == 0:
                code_ticks = run
            elif run == code_ticks:
                code_ticks = 0
            out.append(cell[i:j])
            i = j
            continue
        if ch == "$" and code_ticks == 0:
            if i + 1 < n and cell[i + 1] == "$":
                if math_dollars == 0:
                    math_dollars = 2
                    out.append("$$")
                    i += 2
                    continue
                if math_dollars == 2:
                    math_dollars = 0
                    out.append("$$")
                    i += 2
                    continue
            if math_dollars == 0:
                math_dollars = 1
            elif math_dollars == 1:
                math_dollars = 0
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _is_gfm_separator(line: str) -> Optional[list[str]]:
    """Return list of column alignments (``left``/``center``/``right``) if separator row."""
    if "|" not in line:
        return None
    cells = _split_gfm_row(line)
    if not cells:
        return None
    aligns: list[str] = []
    for cell in cells:
        c = cell.strip()
        if not re.match(r"^:?-{1,}:?$", c):
            return None
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


# ---------------------------------------------------------------------------
# Document Compiler
# ---------------------------------------------------------------------------


@dataclass
class _TocEntry:
    level: int
    id: str
    html: str
    plain: str


class _DocumentCompiler:
    """Two-pass compiler: builds HTML with math placeholders, then batch-renders KaTeX."""

    def __init__(self, opts: HtmlBuildOptions) -> None:
        self.opts = opts
        self.md = MarkdownIt("commonmark", {"html": True, "breaks": False}).enable(
            ["strikethrough"]
        )
        self.used_ids: set[str] = set()
        self.toc: list[_TocEntry] = []
        self.math_items: list[tuple[str, bool]] = []
        self.math_inline_count = 0
        self.math_display_count = 0
        self.figures_count = 0
        self.tables_count = 0
        self.callouts_count = 0
        self.code_blocks_count = 0
        self.exercises_count = 0
        self.warnings: list[str] = []
        self.footnotes: dict[str, str] = {}
        self.fn_ref_counts: dict[str, int] = {}
        self.in_exercises = False
        self.h1_entry: Optional[_TocEntry] = None

    def alloc_id(self, base: str) -> str:
        slug = slugify_vi(base)
        if slug not in self.used_ids:
            self.used_ids.add(slug)
            return slug
        idx = 2
        while f"{slug}-{idx}" in self.used_ids:
            idx += 1
        final = f"{slug}-{idx}"
        self.used_ids.add(final)
        return final

    def register_math(self, latex: str, display: bool) -> str:
        idx = len(self.math_items)
        self.math_items.append((latex, display))
        if display:
            self.math_display_count += 1
            return f"@@MINERU_MATH_DISPLAY_{idx}@@"
        self.math_inline_count += 1
        return f"@@MINERU_MATH_INLINE_{idx}@@"

    # -- Inline rendering ---------------------------------------------------

    def render_inline(self, text: str) -> str:
        """Render inline Markdown with code/math/escaped-dollar/footnote protection."""
        if not text:
            return ""

        placeholders: dict[str, str] = {}

        def _stash(value: str, prefix: str = "PH") -> str:
            key = f"@@MINERU_{prefix}_{len(placeholders)}@@"
            placeholders[key] = value
            return key

        # 1-3. Single left-to-right scanner for inline code, inline/display math (honoring \$ inside math),
        #      prose escaped currency \$, and inline images ![alt|WIDTH](src).
        s = self._scan_inline_tokens(text, _stash)

        # 4. Protect allowed inline HTML tags (<br>, <sup>, <sub>)
        s = re.sub(
            r"<(?:br\s*/?|/?sup|/?sub)>",
            lambda m: _stash(
                "<br>" if m.group(0).lower().startswith("<br") else m.group(0).lower(),
                "TAG",
            ),
            s,
            flags=re.IGNORECASE,
        )

        # 5. Escape stray '<' not part of markdown autolinks (<https://...>)
        s = re.sub(r"<(?!https?://[^\s>]+>)", "&lt;", s)

        # 6. Replace footnote references [^id]
        def _replace_fnref(m: re.Match[str]) -> str:
            fn_id = m.group(1).strip()
            safe_id = slugify_vi(fn_id)
            cnt = self.fn_ref_counts.get(safe_id, 0) + 1
            self.fn_ref_counts[safe_id] = cnt
            ref_id = f"fnref-{safe_id}" if cnt == 1 else f"fnref-{safe_id}-{cnt}"
            self.used_ids.add(ref_id)
            label_escaped = html_lib.escape(fn_id)
            return _stash(
                f'<sup class="fn-sup"><a class="fn-ref" id="{ref_id}" '
                f'href="#fn-{safe_id}" role="doc-noteref" '
                f'aria-label="Chú thích {label_escaped}">[{label_escaped}]</a></sup>',
                "FN",
            )

        s = re.sub(r"\[\^([^\]]+)\]", _replace_fnref, s)

        # 7. Render remaining Markdown inline syntax (bold, italic, links, etc.)
        rendered = self.md.renderInline(s)

        # Make external links open safely in new tab if absolute http(s)
        rendered = re.sub(
            r'<a href="(https?://[^"]+)">',
            r'<a href="\1" target="_blank" rel="noopener noreferrer">',
            rendered,
        )

        # 8. Restore stashed placeholders (reverse order in case of nesting)
        for key in reversed(list(placeholders.keys())):
            rendered = rendered.replace(key, placeholders[key])

        return rendered

    def _scan_inline_tokens(self, text: str, stash_fn: Any) -> str:
        """Single left-to-right scanner for code spans, math (``$$``/``$``), ``\\$``, and inline images."""
        out: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]

            # 1. Inline code span (`...` or ``...``)
            if ch == "`":
                run_end = i
                while run_end < n and text[run_end] == "`":
                    run_end += 1
                run = run_end - i
                # Find matching closing backtick run of exact length `run`
                j = run_end
                found = -1
                while j < n:
                    if text[j] == "`":
                        k = j
                        while k < n and text[k] == "`":
                            k += 1
                        if k - j == run:
                            found = j
                            break
                        j = k
                        continue
                    j += 1
                if found != -1:
                    code_raw = text[run_end:found]
                    if (
                        len(code_raw) >= 2
                        and code_raw.startswith(" ")
                        and code_raw.endswith(" ")
                        and code_raw.strip()
                    ):
                        code_raw = code_raw[1:-1]
                    out.append(stash_fn(f"<code>{html_lib.escape(code_raw)}</code>", "CODE"))
                    i = found + run
                    continue
                out.append(text[i:run_end])
                i = run_end
                continue

            # 2. Backslash escapes outside code/math (honor \$ -> .no-math, preserve \\ and \` etc.)
            if ch == "\\" and i + 1 < n:
                nxt = text[i + 1]
                if nxt == "$":
                    out.append(stash_fn('<span class="no-math">$</span>', "DOL"))
                    i += 2
                    continue
                out.append(text[i : i + 2])
                i += 2
                continue

            # 3. Math expressions: $$...$$ and $...$ (honoring \$ and \\ inside math)
            if ch == "$":
                if i + 1 < n and text[i + 1] == "$":
                    j = i + 2
                    end = -1
                    while j + 1 < n:
                        if text[j] == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if text[j] == "$" and text[j + 1] == "$":
                            end = j
                            break
                        j += 1
                    if end != -1:
                        latex = text[i + 2 : end].strip()
                        if latex:
                            out.append(stash_fn(self._render_display_math(latex), "MDISP"))
                            i = end + 2
                            continue
                else:
                    j = i + 1
                    while j < n:
                        if text[j] == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if text[j] == "$":
                            break
                        j += 1
                    if j < n and text[j] == "$" and j > i + 1:
                        latex = text[i + 1 : j].strip()
                        if latex:
                            ph = self.register_math(latex, display=False)
                            out.append(stash_fn(f'<span class="math-inline">{ph}</span>', "MINL"))
                            i = j + 1
                            continue

            # 4. Inline image ![alt|WIDTH](src) -> clean zoomable <img> without leaking |WIDTH
            if ch == "!" and i + 1 < n and text[i + 1] == "[":
                parsed_img = _parse_img_markdown_at(text, i)
                if parsed_img is not None:
                    alt, width, src, end_pos = parsed_img
                    attrs = [
                        f'src="{html_lib.escape(src)}"',
                        f'alt="{html_lib.escape(alt)}"',
                    ]
                    if width:
                        attrs.append(f'width="{html_lib.escape(width)}"')
                    attrs.append('loading="lazy" decoding="async" data-zoomable')
                    out.append(stash_fn(f'<img {" ".join(attrs)}>', "IMG"))
                    i = end_pos
                    continue

            out.append(ch)
            i += 1
        return "".join(out)

    # -- Block rendering ----------------------------------------------------

    def render_blocks(self, text: str, *, is_root: bool = True) -> str:
        """Parse and render Markdown blocks into semantic HTML."""
        lines = text.splitlines()
        n = len(lines)
        i = 0
        parts: list[str] = []
        pending_table_caption: Optional[tuple[str, str, str]] = None

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # Skip blank lines
            if not stripped:
                i += 1
                continue

            # 1. Fenced code block
            fence_m = re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", stripped)
            if fence_m:
                fence = fence_m.group(1)
                lang = fence_m.group(2).strip().lower()
                i += 1
                code_lines: list[str] = []
                while i < n and not re.match(
                    rf"^\s*{re.escape(fence[0])}{{{len(fence)},}}\s*$", lines[i]
                ):
                    code_lines.append(lines[i])
                    i += 1
                if i < n:
                    i += 1  # consume closing fence
                code_html = self._render_code_block(lang, "\n".join(code_lines))

                # Check if immediately followed by *Hình X.y: ...* caption
                next_i = self._skip_blank(lines, i)
                cap = _parse_figure_caption(lines[next_i]) if next_i < n else None
                if cap is not None:
                    kind, num, rest = cap
                    fig_id = self.alloc_id(f"hinh-{num}")
                    cap_html = self._format_caption(kind, num, rest)
                    parts.append(
                        f'<figure class="fig-code" id="{fig_id}">\n'
                        f"  {code_html}\n"
                        f"  <figcaption>{cap_html}</figcaption>\n"
                        f"</figure>"
                    )
                    self.figures_count += 1
                    i = next_i + 1
                else:
                    parts.append(code_html)
                pending_table_caption = None
                continue

            # 2. Display math block ($$...$$)
            if self._is_display_math_block_start(lines, i):
                math_latex, i = self._consume_display_math(lines, i)
                if math_latex:
                    parts.append(self._render_display_math(math_latex))
                pending_table_caption = None
                continue

            # 3. Heading (# .. ######)
            head_m = re.match(r"^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$", stripped)
            if head_m:
                level = len(head_m.group(1))
                raw_title = head_m.group(2).strip()
                heading_html = self._render_heading(level, raw_title, is_root=is_root)
                if heading_html:
                    parts.append(heading_html)
                i += 1
                pending_table_caption = None
                continue

            # 4. Horizontal rule
            if re.match(r"^(?:[-*_]\s*){3,}$", stripped) and not stripped.startswith("|"):
                parts.append("<hr>")
                i += 1
                pending_table_caption = None
                continue

            # 5. Blockquote / Callout
            if stripped.startswith(">"):
                quote_lines: list[str] = []
                while i < n and lines[i].lstrip().startswith(">"):
                    q = lines[i].lstrip()[1:]
                    if q.startswith(" "):
                        q = q[1:]
                    quote_lines.append(q)
                    i += 1
                parts.append(self._render_blockquote_or_callout(quote_lines))
                pending_table_caption = None
                continue

            # 6. Raw HTML <table>...</table> block (bounded: only consume if closing </table> exists)
            if re.match(r"^<table\b", stripped, flags=re.IGNORECASE) and any(
                "</table>" in lines[k].lower() for k in range(i, n)
            ):
                html_lines: list[str] = []
                table_depth = 0
                while i < n:
                    cur_ln = lines[i]
                    html_lines.append(cur_ln)
                    table_depth += len(re.findall(r"<table\b", cur_ln, flags=re.IGNORECASE))
                    table_depth -= len(re.findall(r"</table\s*>", cur_ln, flags=re.IGNORECASE))
                    i += 1
                    if table_depth <= 0:
                        break
                raw_table = "\n".join(html_lines)
                next_i = self._skip_blank(lines, i)
                fig_cap = _parse_figure_caption(lines[next_i]) if next_i < n else None
                if fig_cap is not None:
                    i = next_i + 1
                parts.append(
                    self._render_raw_html_table(
                        raw_table,
                        table_caption=pending_table_caption,
                        fig_caption=fig_cap,
                    )
                )
                pending_table_caption = None
                continue

            # 7. Pending table caption (**Bảng X.y:** ...)
            tbl_cap = _parse_table_caption(stripped)
            if tbl_cap is not None:
                next_i = self._skip_blank(lines, i + 1)
                if next_i < n and (
                    (
                        next_i + 1 < n
                        and "|" in lines[next_i]
                        and _is_gfm_separator(lines[next_i + 1]) is not None
                    )
                    or re.match(r"^<table\b", lines[next_i].strip(), flags=re.IGNORECASE)
                ):
                    pending_table_caption = tbl_cap
                    i = next_i
                    continue

            # 8. GFM Table (either multi-part Figure Grid or Data Table)
            if (
                "|" in stripped
                and i + 1 < n
                and _is_gfm_separator(lines[i + 1]) is not None
            ):
                aligns = _is_gfm_separator(lines[i + 1]) or []
                header_cells = _split_gfm_row(lines[i])
                i += 2
                body_rows: list[list[str]] = []
                while i < n and lines[i].strip() and "|" in lines[i]:
                    body_rows.append(_split_gfm_row(lines[i]))
                    i += 1

                if self._is_figure_table(header_cells, body_rows):
                    fig_html, i = self._render_figure_table(header_cells, body_rows, lines, i)
                    parts.append(fig_html)
                else:
                    tbl_html, i = self._render_data_table(
                        header_cells,
                        aligns,
                        body_rows,
                        lines,
                        i,
                        table_caption=pending_table_caption,
                    )
                    parts.append(tbl_html)
                pending_table_caption = None
                continue

            # 9. Standalone image(s) -> single figure or stacked/grouped figure
            if _parse_img_markdown(stripped) is not None:
                fig_html, i = self._render_standalone_images(lines, i)
                parts.append(fig_html)
                pending_table_caption = None
                continue

            # 10. Unordered / Ordered list
            if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", stripped):
                list_lines: list[str] = []
                in_list_fence = False
                list_fence_ch = ""
                list_fence_len = 0
                while i < n:
                    cur = lines[i]
                    cur_st = cur.strip()
                    if in_list_fence:
                        list_lines.append(cur)
                        if re.match(
                            rf"^{re.escape(list_fence_ch)}{{{list_fence_len},}}\s*$", cur_st
                        ):
                            in_list_fence = False
                            list_fence_ch = ""
                            list_fence_len = 0
                        i += 1
                        continue
                    if not cur_st:
                        # Continue list only if next non-blank line is also a list item or indented
                        nxt = self._skip_blank(lines, i + 1)
                        if nxt < n and (
                            re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", lines[nxt])
                            or lines[nxt].startswith(("  ", "\t"))
                        ):
                            list_lines.append("")
                            i += 1
                            continue
                        break
                    if (
                        re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", cur)
                        or cur.startswith(("  ", "\t"))
                    ):
                        fm = re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", cur_st)
                        if fm and cur.startswith(("  ", "\t")):
                            in_list_fence = True
                            list_fence_ch = fm.group(1)[0]
                            list_fence_len = len(fm.group(1))
                        list_lines.append(cur)
                        i += 1
                    else:
                        break
                parts.append(
                    self._render_list_block(
                        list_lines,
                        is_after_exercise=bool(parts and 'class="exercise-prompt"' in parts[-1]),
                    )
                )
                pending_table_caption = None
                continue

            # 11. Paragraph (or Exercise Prompt)
            para_lines: list[str] = []
            while i < n and lines[i].strip():
                cur_s = lines[i].strip()
                if para_lines and (
                    re.match(r"^(?:#{1,6}\s+|```|~~~|>|<table\b)", cur_s, flags=re.IGNORECASE)
                    or self._is_display_math_block_start(lines, i)
                    or (_parse_img_markdown(cur_s) is not None)
                    or (
                        "|" in cur_s
                        and i + 1 < n
                        and _is_gfm_separator(lines[i + 1]) is not None
                    )
                    or re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", cur_s)
                ):
                    break
                para_lines.append(lines[i])
                i += 1

            para_text = self._join_paragraph_lines(para_lines)
            parts.append(self._render_paragraph(para_text))
            pending_table_caption = None

        return "\n\n".join(p for p in parts if p)

    @staticmethod
    def _skip_blank(lines: list[str], idx: int) -> int:
        n = len(lines)
        while idx < n and not lines[idx].strip():
            idx += 1
        return idx

    @staticmethod
    def _join_paragraph_lines(para_lines: list[str]) -> str:
        out: list[str] = []
        for idx, raw in enumerate(para_lines):
            if idx < len(para_lines) - 1 and raw.endswith("  "):
                out.append(raw.rstrip() + "<br>")
            else:
                out.append(raw.strip())
        return " ".join(out).replace("<br> ", "<br>")

    @staticmethod
    def _find_unescaped_ddollar(text: str, start: int = 0) -> int:
        """Find first unescaped ``$$`` at or after ``start`` (honoring ``\\\\`` pairs)."""
        j = start
        n = len(text)
        while j + 1 < n:
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == "$" and text[j + 1] == "$":
                return j
            j += 1
        return -1

    def _is_display_math_block_start(self, lines: list[str], idx: int) -> bool:
        """Return True iff ``lines[idx]`` starts a standalone ``$$...$$`` display math block.

        Rejects prose lines like ``$$x=1$$ và văn bản tiếp theo`` so they fall through
        to paragraph rendering instead of swallowing the rest of the document.
        """
        first = lines[idx].strip()
        if not first.startswith("$$"):
            return False
        if first == "$$":
            return True
        # Check if closing $$ occurs on the same line
        close_pos = self._find_unescaped_ddollar(first, 2)
        if close_pos != -1:
            trailing = first[close_pos + 2 :].strip()
            return trailing == ""
        # Multiline opener (e.g. "$$ a = b" closed on a later line): require closing $$ ahead
        for k in range(idx + 1, len(lines)):
            if self._find_unescaped_ddollar(lines[k].strip(), 0) != -1:
                return True
        return False

    def _consume_display_math(self, lines: list[str], start: int) -> tuple[str, int]:
        n = len(lines)
        first = lines[start].strip()
        # Single-line $$ ... $$ (including empty $$$$)
        close_pos = self._find_unescaped_ddollar(first, 2)
        if close_pos != -1 and first[close_pos + 2 :].strip() == "":
            return first[2:close_pos].strip(), start + 1

        content: list[str] = []
        rest = first[2:].strip()
        if rest:
            content.append(rest)
        i = start + 1
        while i < n:
            cur = lines[i]
            cur_s = cur.strip()
            if cur_s == "$$":
                i += 1
                break
            close_i = self._find_unescaped_ddollar(cur_s, 0)
            if close_i != -1 and cur_s[close_i + 2 :].strip() == "":
                before = cur_s[:close_i].strip()
                if before:
                    content.append(before)
                i += 1
                break
            content.append(cur)
            i += 1
        return "\n".join(content).strip(), i

    def _render_display_math(self, raw_latex: str) -> str:
        cleaned, tag = extract_latex_tag(raw_latex)
        ph = self.register_math(cleaned, display=True)
        if tag:
            eq_id = self.alloc_id(f"eq-{tag}")
            tag_esc = html_lib.escape(tag)
            return (
                f'<div class="math-display eq-row has-eq-num" id="{eq_id}" data-eq="{tag_esc}">'
                f'<div class="eq-math">{ph}</div>'
                f'<span class="eq-num">({tag_esc})</span></div>'
            )
        return f'<div class="math-display">{ph}</div>'

    def _render_heading(self, level: int, raw_title: str, *, is_root: bool) -> str:
        # Track exercise section state
        if level == 2:
            norm = slugify_vi(raw_title)
            self.in_exercises = norm in ("bai-tap", "exercises", "problems") or norm.startswith(
                ("bai-tap-", "exercises-", "problems-")
            )

        rendered_inner = self.render_inline(raw_title)
        plain_title = _strip_html_tags(
            re.sub(
                r"@@MINERU_MATH_(?:INLINE|DISPLAY)_(\d+)@@",
                lambda m: self.math_items[int(m.group(1))][0],
                rendered_inner,
            )
        )
        hid = self.alloc_id(plain_title)
        entry = _TocEntry(level=level, id=hid, html=rendered_inner, plain=plain_title)

        if is_root and level <= 4:
            self.toc.append(entry)
            if level == 1 and self.h1_entry is None:
                self.h1_entry = entry
                return ""  # Rendered inside <header class="doc-header">

        aria_label = html_lib.escape(f"Liên kết đến {plain_title}")
        return (
            f'<h{level} id="{hid}">{rendered_inner}'
            f'<a class="heading-anchor" href="#{hid}" aria-label="{aria_label}">#</a></h{level}>'
        )

    def _render_code_block(self, lang: str, code: str) -> str:
        self.code_blocks_count += 1
        label = _LANG_LABELS.get(lang, lang.upper() if lang else "Text")
        lang_class = f"language-{re.sub(r'[^a-z0-9_-]+', '', lang) or 'text'}"
        escaped = html_lib.escape(code)
        return (
            '<div class="code-block">\n'
            '  <div class="code-header">\n'
            f'    <span class="code-lang">{html_lib.escape(label)}</span>\n'
            '    <button type="button" class="copy-btn" data-copy-code aria-label="Sao chép mã">\n'
            f"      {_ICON_COPY}\n"
            "      <span>Sao chép</span>\n"
            "    </button>\n"
            "  </div>\n"
            f'  <pre><code class="{lang_class}">{escaped}</code></pre>\n'
            "</div>"
        )

    def _render_blockquote_or_callout(self, quote_lines: list[str]) -> str:
        if not quote_lines:
            return ""
        first = quote_lines[0].strip()
        co_m = re.match(r"^\[!([A-Za-z0-9_-]+)\]([+-])?(?:\s+(.*))?$", first)
        if not co_m:
            inner_html = self.render_blocks("\n".join(quote_lines), is_root=False)
            return f'<blockquote class="quote-block">\n{inner_html}\n</blockquote>'

        self.callouts_count += 1
        raw_type = co_m.group(1).lower()
        fold = co_m.group(2)  # '-', '+', or None
        raw_title = (co_m.group(3) or "").strip()

        # Normalize callout visual class
        if raw_type in ("example", "vi-du"):
            css_type = "example"
            default_title = "Ví dụ"
        elif raw_type in ("abstract", "summary", "tldr"):
            css_type = "abstract"
            default_title = "Tóm tắt"
        elif raw_type in ("note", "tip", "hint", "important", "warning", "caution"):
            css_type = "note"
            default_title = "Lưu ý"
        else:
            css_type = "info"
            default_title = "Thông tin"

        title_text = raw_title or default_title
        title_html = self.render_inline(title_text)
        icon_svg = _CALLOUT_ICONS.get(css_type, _CALLOUT_ICONS["info"])
        body_html = self.render_blocks("\n".join(quote_lines[1:]), is_root=False)

        # Semantic ID for Ví dụ X.y / Example X.y
        id_attr = ""
        ex_m = re.search(r"(?:Ví dụ|Example)\s+([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*)", title_text, flags=re.IGNORECASE)
        if ex_m:
            ex_id = self.alloc_id(f"vi-du-{ex_m.group(1)}")
            id_attr = f' id="{ex_id}"'

        if fold in ("-", "+"):
            open_attr = " open" if fold == "+" else ""
            return (
                f'<details class="callout callout-{css_type}"{id_attr}{open_attr}>\n'
                f'  <summary class="callout-header">\n'
                f'    <span class="callout-icon">{icon_svg}</span>\n'
                f'    <span class="callout-title">{title_html}</span>\n'
                f'    <span class="fm-chevron">{_ICON_CHEVRON}</span>\n'
                f"  </summary>\n"
                f'  <div class="callout-body">\n{body_html}\n  </div>\n'
                f"</details>"
            )

        return (
            f'<aside class="callout callout-{css_type}"{id_attr}>\n'
            f'  <div class="callout-header">\n'
            f'    <span class="callout-icon">{icon_svg}</span>\n'
            f'    <span class="callout-title">{title_html}</span>\n'
            f"  </div>\n"
            f'  <div class="callout-body">\n{body_html}\n  </div>\n'
            f"</aside>"
        )

    def _format_caption(self, kind: str, num: str, rest: str) -> str:
        prefix = f"<strong>{html_lib.escape(kind)} {html_lib.escape(num)}:</strong>"
        if rest:
            return f"{prefix} {self.render_inline(rest)}"
        return prefix

    def _img_tag(self, alt: str, width: Optional[str], src: str) -> str:
        norm_src = _normalize_img_src(src)
        attrs = [
            f'src="{html_lib.escape(norm_src)}"',
            f'alt="{html_lib.escape(alt)}"',
        ]
        if width:
            attrs.append(f'width="{html_lib.escape(width)}"')
        attrs.append('loading="lazy" decoding="async" data-zoomable')
        return f'<div class="img-frame"><img {" ".join(attrs)}></div>'

    @staticmethod
    def _is_figure_table(header_cells: list[str], body_rows: list[list[str]]) -> bool:
        """True if this GFM table is a multi-part figure grid (images in header row)."""
        non_empty = [c for c in header_cells if c.strip()]
        if not non_empty:
            return False
        return all(_parse_img_markdown(c) is not None for c in non_empty)

    def _render_figure_table(
        self,
        header_cells: list[str],
        body_rows: list[list[str]],
        lines: list[str],
        next_idx: int,
    ) -> tuple[str, int]:
        """Render a multi-part figure GFM table (1xN, 2x2, 4x2, asymmetric 2+1)."""
        all_rows = [header_cells] + body_rows
        image_rows: list[list[tuple[str, Optional[str], str, Optional[str]]]] = []
        r = 0
        while r < len(all_rows):
            row = all_rows[r]
            parsed_imgs = [_parse_img_markdown(c) for c in row]
            if any(p is not None for p in parsed_imgs):
                sublabels: list[Optional[str]] = [None] * len(row)
                if r + 1 < len(all_rows):
                    nxt_row = all_rows[r + 1]
                    if not any(_parse_img_markdown(c) is not None for c in nxt_row):
                        for ci in range(min(len(row), len(nxt_row))):
                            lbl = nxt_row[ci].strip()
                            if lbl:
                                sublabels[ci] = lbl
                        r += 1
                panels: list[tuple[str, Optional[str], str, Optional[str]]] = []
                for ci, p in enumerate(parsed_imgs):
                    if p is not None:
                        panels.append((p[0], p[1], p[2], sublabels[ci]))
                image_rows.append(panels)
            r += 1

        # Check for asymmetric trailing standalone image(s) before *Hình X.y:...* (e.g. H8.28 2+1)
        i = next_idx
        n = len(lines)
        while True:
            peek = self._skip_blank(lines, i)
            if peek >= n:
                break
            img = _parse_img_markdown(lines[peek])
            if img is None:
                break
            # Look ahead to ensure this trailing image belongs to the same figure (has sublabel or followed by caption)
            after_img = self._skip_blank(lines, peek + 1)
            sub_lbl: Optional[str] = None
            if after_img < n and _parse_figure_caption(lines[after_img]) is None:
                parsed_sub = _parse_sublabel_line(lines[after_img])
                if parsed_sub is not None:
                    sub_lbl = parsed_sub
                    i = after_img + 1
                    image_rows.append([(img[0], img[1], img[2], sub_lbl)])
                    continue
            # Also attach if the very next non-blank line is a *Hình X.y:...* caption
            if after_img < n and _parse_figure_caption(lines[after_img]) is not None:
                image_rows.append([(img[0], img[1], img[2], None)])
                i = peek + 1
                break
            break

        # Consume trailing *Hình X.y: ...* caption
        cap_idx = self._skip_blank(lines, i)
        cap = _parse_figure_caption(lines[cap_idx]) if cap_idx < n else None
        if cap is not None:
            i = cap_idx + 1

        fig_id_attr = ""
        cap_html = ""
        if cap is not None:
            kind, num, rest = cap
            fig_id = self.alloc_id(f"hinh-{num}")
            fig_id_attr = f' id="{fig_id}"'
            cap_html = f"\n  <figcaption>{self._format_caption(kind, num, rest)}</figcaption>"

        def _render_panel(p: tuple[str, Optional[str], str, Optional[str]]) -> str:
            alt, width, src, sub = p
            sub_html = f'<span class="fig-sublabel">{self.render_inline(sub)}</span>' if sub else ""
            return f'<div class="fig-panel">{self._img_tag(alt, width, src)}{sub_html}</div>'

        num_rows = len(image_rows)
        col_counts = [len(row) for row in image_rows]
        if num_rows == 1:
            inner_panels = "\n    ".join(_render_panel(p) for p in image_rows[0])
            container = f'  <div class="fig-row">\n    {inner_panels}\n  </div>'
        elif all(c == 2 for c in col_counts):
            flat = [p for row in image_rows for p in row]
            inner_panels = "\n    ".join(_render_panel(p) for p in flat)
            container = f'  <div class="fig-group-grid">\n    {inner_panels}\n  </div>'
        elif all(c == 4 for c in col_counts):
            flat = [p for row in image_rows for p in row]
            inner_panels = "\n    ".join(_render_panel(p) for p in flat)
            container = f'  <div class="fig-group-grid-4">\n    {inner_panels}\n  </div>'
        elif all(c == 1 for c in col_counts):
            flat = [p for row in image_rows for p in row]
            inner_panels = "\n    ".join(_render_panel(p) for p in flat)
            container = f'  <div class="fig-stack">\n    {inner_panels}\n  </div>'
        else:
            row_blocks: list[str] = []
            for row in image_rows:
                row_panels = "\n      ".join(_render_panel(p) for p in row)
                row_blocks.append(f'    <div class="fig-row">\n      {row_panels}\n    </div>')
            container = '  <div class="fig-group-rows">\n' + "\n".join(row_blocks) + "\n  </div>"

        self.figures_count += 1
        return f'<figure class="fig-group"{fig_id_attr}>\n{container}{cap_html}\n</figure>', i

    def _render_standalone_images(self, lines: list[str], start: int) -> tuple[str, int]:
        """Render one standalone image (``.fig-single``) or a vertical stack (``.fig-stack``)."""
        n = len(lines)
        i = start
        panels: list[tuple[str, Optional[str], str, Optional[str]]] = []

        while i < n:
            img = _parse_img_markdown(lines[i])
            if img is None:
                break
            i += 1
            sub: Optional[str] = None
            nxt = self._skip_blank(lines, i)
            if nxt < n and _parse_figure_caption(lines[nxt]) is None:
                parsed_sub = _parse_sublabel_line(lines[nxt])
                if parsed_sub is not None:
                    sub = parsed_sub
                    i = nxt + 1
            panels.append((img[0], img[1], img[2], sub))

            peek = self._skip_blank(lines, i)
            if peek < n and _parse_img_markdown(lines[peek]) is not None:
                i = peek
                continue
            break

        cap_idx = self._skip_blank(lines, i)
        cap = _parse_figure_caption(lines[cap_idx]) if cap_idx < n else None
        if cap is not None:
            i = cap_idx + 1

        fig_id_attr = ""
        cap_html = ""
        if cap is not None:
            kind, num, rest = cap
            fig_id = self.alloc_id(f"hinh-{num}")
            fig_id_attr = f' id="{fig_id}"'
            cap_html = f"\n  <figcaption>{self._format_caption(kind, num, rest)}</figcaption>"
        elif panels:
            m_alt = re.search(r"(?:Hình|Figure)\s+([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*)", panels[0][0])
            if m_alt:
                fig_id = self.alloc_id(f"hinh-{m_alt.group(1)}")
                fig_id_attr = f' id="{fig_id}"'

        self.figures_count += 1
        if len(panels) == 1 and panels[0][3] is None:
            alt, width, src, _ = panels[0]
            return (
                f'<figure class="fig-single"{fig_id_attr}>\n'
                f"  {self._img_tag(alt, width, src)}{cap_html}\n"
                f"</figure>",
                i,
            )

        panel_htmls = []
        for alt, width, src, sub in panels:
            sub_html = f'<span class="fig-sublabel">{self.render_inline(sub)}</span>' if sub else ""
            panel_htmls.append(f'<div class="fig-panel">{self._img_tag(alt, width, src)}{sub_html}</div>')
        inner = "\n    ".join(panel_htmls)
        return (
            f'<figure class="fig-group"{fig_id_attr}>\n'
            f'  <div class="fig-stack">\n    {inner}\n  </div>{cap_html}\n'
            f"</figure>",
            i,
        )

    def _render_data_table(
        self,
        header_cells: list[str],
        aligns: list[str],
        body_rows: list[list[str]],
        lines: list[str],
        next_idx: int,
        *,
        table_caption: Optional[tuple[str, str, str]] = None,
    ) -> tuple[str, int]:
        """Render a GFM data table with wide-table scroll, sticky col 1, and section rows."""
        self.tables_count += 1
        num_cols = max(len(header_cells), len(aligns), *(len(r) for r in body_rows)) if body_rows else max(len(header_cells), len(aligns))
        is_wide = num_cols >= self.opts.wide_table_cols

        def _align_at(ci: int) -> str:
            return aligns[ci] if ci < len(aligns) else "left"

        # Header
        ths = []
        for ci in range(num_cols):
            cell_raw = header_cells[ci] if ci < len(header_cells) else ""
            cell_html = self.render_inline(_unescape_table_pipes(cell_raw))
            ths.append(f'<th style="text-align: {_align_at(ci)};">{cell_html}</th>')
        thead_html = f"      <thead>\n        <tr>{''.join(ths)}</tr>\n      </thead>"

        # Body
        tr_lines: list[str] = []
        for row in body_rows:
            padded = [row[ci] if ci < len(row) else "" for ci in range(num_cols)]
            first_cell = padded[0].strip()
            is_section_row = (
                bool(re.match(r"^\*\*[^*]+\*\*$", first_cell))
                and all(not c.strip() for c in padded[1:])
            )
            tds = []
            for ci, cell_raw in enumerate(padded):
                cell_html = self.render_inline(_unescape_table_pipes(cell_raw))
                tds.append(f'<td style="text-align: {_align_at(ci)};">{cell_html}</td>')
            row_cls = ' class="table-section-row"' if is_section_row else ""
            tr_lines.append(f"        <tr{row_cls}>{''.join(tds)}</tr>")
        tbody_html = "      <tbody>\n" + "\n".join(tr_lines) + "\n      </tbody>"

        # Optional trailing figure caption (e.g. Hình 1.52) or table footnote
        i = next_idx
        n = len(lines)
        fig_cap_html = ""
        footnote_html = ""
        fig_id_attr = ""

        if table_caption is not None:
            kind, num, rest = table_caption
            tbl_id = self.alloc_id(f"bang-{num}")
            fig_id_attr = f' id="{tbl_id}"'
            cap_top = f'  <p class="table-caption">{self._format_caption(kind, num, rest)}</p>\n'
        else:
            cap_top = ""

        peek = self._skip_blank(lines, i)
        if peek < n:
            fcap = _parse_figure_caption(lines[peek])
            if fcap is not None:
                kind, num, rest = fcap
                if not fig_id_attr:
                    fig_id_attr = f' id="{self.alloc_id(f"hinh-{num}")}"'
                fig_cap_html = f'\n  <figcaption class="table-figcaption">{self._format_caption(kind, num, rest)}</figcaption>'
                i = peek + 1
                peek = self._skip_blank(lines, i)

        if peek < n and re.match(r"^(?:<sup>[a-z0-9*]+</sup>|\^[a-z0-9*]+)\s+", lines[peek].strip(), flags=re.IGNORECASE):
            fn_raw = re.sub(r"^\^([a-z0-9*]+)", r"<sup>\1</sup>", lines[peek].strip())
            footnote_html = f'\n  <p class="table-footnote">{self.render_inline(fn_raw)}</p>'
            i = peek + 1

        wrap_cls = "table-scroll" if is_wide else "table-wrap"
        table_cls = "data-table data-table-wide" if is_wide else "data-table"

        return (
            f'<figure class="table-block"{fig_id_attr}>\n'
            f"{cap_top}"
            f'  <div class="{wrap_cls}">\n'
            f'    <table class="{table_cls}">\n'
            f"{thead_html}\n"
            f"{tbody_html}\n"
            f"    </table>\n"
            f"  </div>{fig_cap_html}{footnote_html}\n"
            f"</figure>",
            i,
        )

    def _render_raw_html_table(
        self,
        raw_table: str,
        *,
        table_caption: Optional[tuple[str, str, str]] = None,
        fig_caption: Optional[tuple[str, str, str]] = None,
    ) -> str:
        """Pass through raw HTML ``<table>`` (e.g. Ch01 H1.66 ``colspan`` figure) cleanly."""
        # Render inline math/markdown ONLY inside text segments of <td>/<th>, preserving HTML tags like <b>/<em>
        def _render_cell_inner(m: re.Match[str]) -> str:
            open_tag, inner, close_tag = m.group(1), m.group(2), m.group(3)
            segments = re.split(r"(<[^>]+>)", inner)
            out_segs: list[str] = []
            for seg in segments:
                if not seg:
                    continue
                if seg.startswith("<") and seg.endswith(">"):
                    out_segs.append(seg)
                elif any(tok in seg for tok in ("$", "`", "*", "[^")):
                    out_segs.append(self.render_inline(seg))
                else:
                    out_segs.append(seg)
            return f"{open_tag}{''.join(out_segs)}{close_tag}"

        processed = re.sub(
            r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)",
            _render_cell_inner,
            raw_table,
            flags=re.DOTALL | re.IGNORECASE,
        )

        cap_top = ""
        id_attr = ""
        if table_caption is not None:
            tkind, tnum, trest = table_caption
            id_attr = f' id="{self.alloc_id(f"bang-{tnum}")}"'
            cap_top = f'  <p class="table-caption">{self._format_caption(tkind, tnum, trest)}</p>\n'

        has_colspan = bool(re.search(r"\b(?:colspan|rowspan)\s*=", processed, flags=re.IGNORECASE))
        if fig_caption is not None:
            kind, num, rest = fig_caption
            fig_id = self.alloc_id(f"hinh-{num}")
            if not id_attr:
                id_attr = f' id="{fig_id}"'
            cap_html = self._format_caption(kind, num, rest)
            self.figures_count += 1
            self.tables_count += 1
            if has_colspan or "pitch-table" in processed:
                if "class=" not in processed.split(">", 1)[0]:
                    processed = re.sub(
                        r"^<table\b",
                        '<table class="pitch-table"',
                        processed,
                        count=1,
                        flags=re.IGNORECASE,
                    )
                return (
                    f'<figure class="fig-pitch"{id_attr}>\n'
                    f"{cap_top}"
                    f'  <div class="pitch-table-wrap">\n{processed}\n  </div>\n'
                    f"  <figcaption>{cap_html}</figcaption>\n"
                    f"</figure>"
                )
            if "class=" not in processed.split(">", 1)[0]:
                processed = re.sub(
                    r"^<table\b",
                    '<table class="data-table"',
                    processed,
                    count=1,
                    flags=re.IGNORECASE,
                )
            return (
                f'<figure class="table-block"{id_attr}>\n'
                f"{cap_top}"
                f'  <div class="table-wrap">\n{processed}\n  </div>\n'
                f'  <figcaption class="table-figcaption">{cap_html}</figcaption>\n'
                f"</figure>"
            )

        self.tables_count += 1
        if "class=" not in processed.split(">", 1)[0]:
            processed = re.sub(
                r"^<table\b",
                '<table class="data-table"',
                processed,
                count=1,
                flags=re.IGNORECASE,
            )
        return (
            f'<figure class="table-block"{id_attr}>\n'
            f"{cap_top}"
            f'  <div class="table-wrap">\n{processed}\n  </div>\n'
            f"</figure>"
        )

    def _render_list_block(self, list_lines: list[str], *, is_after_exercise: bool = False) -> str:
        """Render (potentially nested) unordered/ordered lists without double-parsing rendered HTML."""
        protected_lines: list[str] = []
        list_phs: dict[str, tuple[str, bool]] = {}  # key -> (html, is_block)

        def _stash_list(html_val: str, *, is_block: bool) -> str:
            key = f"MINERULISTPH{len(list_phs)}END"
            list_phs[key] = (html_val, is_block)
            return key

        i = 0
        n = len(list_lines)
        cur_item_content_indent = 2

        while i < n:
            line = list_lines[i]
            stripped = line.strip()
            indent = len(line) - len(line.lstrip())

            # Fenced code block nested inside a list item
            fence_m = re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", stripped)
            if fence_m:
                fence = fence_m.group(1)
                lang = fence_m.group(2).strip().lower()
                i += 1
                code_lines: list[str] = []
                while i < n and not re.match(
                    rf"^\s*{re.escape(fence[0])}{{{len(fence)},}}\s*$", list_lines[i]
                ):
                    raw_cl = list_lines[i]
                    if len(raw_cl) >= indent and raw_cl[:indent].strip() == "":
                        code_lines.append(raw_cl[indent:])
                    else:
                        code_lines.append(raw_cl)
                    i += 1
                if i < n:
                    i += 1
                code_html = self._render_code_block(lang, "\n".join(code_lines))
                safe_indent = min(indent, cur_item_content_indent)
                protected_lines.append((" " * safe_indent) + _stash_list(code_html, is_block=True))
                continue

            # Display math block nested inside a list item
            if self._is_display_math_block_start(list_lines, i):
                math_latex, i = self._consume_display_math(list_lines, i)
                if math_latex:
                    safe_indent = min(indent, cur_item_content_indent)
                    protected_lines.append(
                        (" " * safe_indent)
                        + _stash_list(self._render_display_math(math_latex), is_block=True)
                    )
                continue

            m = re.match(r"^(\s*(?:[-*+]|\d+[.)])\s+)(.*)$", line)
            if m:
                marker = m.group(1)
                cur_item_content_indent = len(marker)
                item_html = self.render_inline(m.group(2))
                protected_lines.append(marker + _stash_list(item_html, is_block=False))
            elif stripped:
                safe_indent = min(indent, cur_item_content_indent)
                protected_lines.append(
                    (" " * safe_indent) + _stash_list(self.render_inline(stripped), is_block=False)
                )
            else:
                protected_lines.append("")
            i += 1

        rendered = self.md.render("\n".join(protected_lines)).strip()
        for key, (html_val, is_block) in list_phs.items():
            if is_block:
                rendered = rendered.replace(f"<p>{key}</p>", html_val)
            rendered = rendered.replace(key, html_val)
        if is_after_exercise and rendered.startswith("<ul>"):
            rendered = '<ul class="exercise-sublist">' + rendered[4:]
        return rendered

    def _render_paragraph(self, text: str) -> str:
        # Exercise prompt inside Bài tập / Exercises / Problems section:
        # supports `**8.1.** ...`, `**A.1.** ...`, `**Bài tập 1.1** ...`, `**Bài tập 2.3.** ...`,
        # `**Bài tập 1.1:** ...`, `**Câu hỏi 1.2** ...`, `**Exercise 1.1** ...`, `**Problem 1.1** ...`
        if self.in_exercises:
            pref_m = re.match(
                r"^\*\*(?P<prefix>Bài\s+tập|Câu\s+hỏi|Exercise|Problem)\s+"
                r"(?P<num>(?:[A-Z]|\d+)\.\d+)(?P<punct>[.:])?\*\*(?P<after>[.:])?"
                r"(?:\s+(?P<body>.+))?$",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if pref_m:
                prefix = re.sub(r"\s+", " ", pref_m.group("prefix").strip())
                ex_num = pref_m.group("num")
                punct = pref_m.group("punct") or pref_m.group("after") or ""
                ex_body = (pref_m.group("body") or "").strip()
                ex_id = self.alloc_id(f"{prefix}-{ex_num}")
                self.exercises_count += 1
                label_html = f"{html_lib.escape(prefix)} {html_lib.escape(ex_num)}{html_lib.escape(punct)}"
                if ex_body:
                    return (
                        f'<p class="exercise-prompt" id="{ex_id}">'
                        f'<span class="exercise-num">{label_html}</span> '
                        f"{self.render_inline(ex_body)}</p>"
                    )
                return (
                    f'<p class="exercise-prompt" id="{ex_id}">'
                    f'<span class="exercise-num">{label_html}</span></p>'
                )

            ex_m = re.match(
                r"^\*\*((?:[A-Z]|\d+)\.\d+)([.:])?\*\*([.:])?\s+(.+)$",
                text,
                flags=re.DOTALL,
            )
            if ex_m:
                ex_num = ex_m.group(1)
                punct = ex_m.group(2) or ex_m.group(3) or "."
                ex_body = ex_m.group(4).strip()
                ex_id = self.alloc_id(f"bai-tap-{ex_num}")
                self.exercises_count += 1
                return (
                    f'<p class="exercise-prompt" id="{ex_id}">'
                    f'<span class="exercise-num">{html_lib.escape(ex_num)}{html_lib.escape(punct)}</span> '
                    f"{self.render_inline(ex_body)}</p>"
                )
        return f"<p>{self.render_inline(text)}</p>"

    def render_footnotes_section(self) -> str:
        if not self.footnotes:
            return ""
        items: list[str] = []
        for fn_id, fn_md in self.footnotes.items():
            safe_id = slugify_vi(fn_id)
            li_id = self.alloc_id(f"fn-{safe_id}")
            body_html = self.render_inline(fn_md)
            if self.fn_ref_counts.get(safe_id, 0) > 0:
                ref_target = f"fnref-{safe_id}"
                backref = (
                    f'<a class="fn-backref" href="#{ref_target}" role="doc-backlink" '
                    f'aria-label="Quay lại vị trí chú thích {html_lib.escape(fn_id)}">&#8617;</a>'
                )
            else:
                backref = ""
            items.append(f'    <li id="{li_id}">{body_html}{backref}</li>')
        return (
            '<section class="footnotes" role="doc-endnotes" aria-label="Chú thích">\n'
            '  <p class="footnotes-title">Chú thích</p>\n'
            "  <ol>\n"
            + "\n".join(items)
            + "\n  </ol>\n</section>"
        )

    def substitute_math(self, html_doc: str, rendered_map: dict[tuple[str, bool], str]) -> str:
        """Replace all ``@@MINERU_MATH_*@@`` placeholders with compiled static MathML."""
        def _sub_display(m: re.Match[str]) -> str:
            idx = int(m.group(1))
            key = self.math_items[idx]
            return rendered_map[key]

        def _sub_inline(m: re.Match[str]) -> str:
            idx = int(m.group(1))
            key = self.math_items[idx]
            return rendered_map[key]

        out = re.sub(r"@@MINERU_MATH_DISPLAY_(\d+)@@", _sub_display, html_doc)
        out = re.sub(r"@@MINERU_MATH_INLINE_(\d+)@@", _sub_inline, out)
        return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_html(
    md_path: Path | str,
    out_path: Path | str | None = None,
    opts: HtmlBuildOptions | None = None,
) -> HtmlBuildResult:
    """Compile a Markdown file into a standalone offline static MathML HTML reader."""
    options = opts or HtmlBuildOptions()
    src_path = Path(md_path).resolve()
    dst_path = Path(out_path).resolve() if out_path is not None else src_path.with_suffix(".html")

    raw_md = src_path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw_md)
    body, footnotes = _extract_footnotes(body)

    compiler = _DocumentCompiler(options)
    compiler.footnotes = footnotes

    article_body_html = compiler.render_blocks(body, is_root=True)
    footnotes_html = compiler.render_footnotes_section()

    # Resolve metadata
    h1_entry = compiler.h1_entry
    title = str(meta.get("title") or (h1_entry.plain if h1_entry else src_path.stem)).strip()
    book = str(meta.get("book") or "").strip()
    raw_authors = meta.get("authors")
    if isinstance(raw_authors, list):
        authors_str = " & ".join(str(a).strip() for a in raw_authors if str(a).strip())
    elif raw_authors:
        authors_str = str(raw_authors).strip()
    else:
        authors_str = ""
    chapter = meta.get("chapter")
    source_pages = str(meta.get("source_pages") or "").strip()
    raw_tags = meta.get("tags")
    if isinstance(raw_tags, list):
        keywords_str = ", ".join(str(t).strip() for t in raw_tags if str(t).strip())
    elif raw_tags:
        keywords_str = str(raw_tags).strip()
    else:
        keywords_str = ""

    # Storage key for theme toggle
    if options.storage_key:
        storage_key = options.storage_key
    elif isinstance(chapter, int) and not isinstance(chapter, bool):
        storage_key = f"mineru-ch{chapter:02d}-theme"
    elif isinstance(chapter, str) and chapter.strip().isdigit():
        storage_key = f"mineru-ch{int(chapter.strip()):02d}-theme"
    else:
        storage_key = f"mineru-{slugify_vi(src_path.stem)}-theme"

    # Build doc-header
    if h1_entry is None:
        h1_id = compiler.alloc_id(title)
        h1_html = html_lib.escape(title)
        h1_plain = title
        compiler.toc.insert(0, _TocEntry(level=1, id=h1_id, html=h1_html, plain=h1_plain))
    else:
        h1_id = h1_entry.id
        h1_html = h1_entry.html
        h1_plain = h1_entry.plain

    meta_pills: list[str] = []
    if authors_str:
        meta_pills.append(
            f'            <span class="meta-pill"><strong>Tác giả:</strong> {html_lib.escape(authors_str)}</span>'
        )
    if source_pages:
        meta_pills.append(
            f'            <span class="meta-pill"><strong>Trang nguồn:</strong> {html_lib.escape(source_pages)}</span>'
        )
    if chapter is not None and str(chapter).strip() != "":
        meta_pills.append(
            f'            <span class="meta-pill"><strong>Chương:</strong> {html_lib.escape(str(chapter))}</span>'
        )

    eyebrow_html = (
        f'          <p class="doc-eyebrow">{html_lib.escape(book)}</p>\n' if book else ""
    )
    meta_row_html = (
        '          <div class="doc-meta-row">\n' + "\n".join(meta_pills) + "\n          </div>\n"
        if meta_pills
        else ""
    )
    doc_header_html = (
        '        <header class="doc-header">\n'
        f"{eyebrow_html}"
        f'          <h1 id="{h1_id}">{h1_html}'
        f'<a class="heading-anchor" href="#{h1_id}" '
        f'aria-label="{html_lib.escape(f"Liên kết đến {h1_plain}")}">#</a></h1>\n'
        f"{meta_row_html}"
        "        </header>"
    )

    # Build TOC list
    toc_lines = [
        f'          <li class="toc-item toc-l{e.level}">'
        f'<a class="toc-link" href="#{e.id}" data-target="{e.id}">{e.html}</a></li>'
        for e in compiler.toc
    ]
    toc_heading_label = f"Mục lục Chương {chapter}" if chapter is not None else "Mục lục"

    # Build Footer
    footer_left = " — ".join(p for p in (book, authors_str) if p) or title
    footer_right = (
        f"Nguồn: {src_path.name} ({source_pages})" if source_pages else f"Nguồn: {src_path.name}"
    )

    # Load static CSS & JS assets
    css_text = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    js_text = (ASSETS_DIR / "reader.js").read_text(encoding="utf-8")

    # Meta tags & optional Google Fonts
    page_title = f"{title} — {book}" if book else title
    desc = f"{page_title} ({authors_str})" if authors_str else page_title
    meta_tags = [
        f'  <title>{html_lib.escape(page_title)}</title>',
    ]
    if authors_str:
        meta_tags.append(f'  <meta name="author" content="{html_lib.escape(authors_str)}">')
    meta_tags.append(f'  <meta name="description" content="{html_lib.escape(desc)}">')
    if keywords_str:
        meta_tags.append(f'  <meta name="keywords" content="{html_lib.escape(keywords_str)}">')

    fonts_block = ""
    if not options.offline_strict:
        fonts_block = (
            '  <link rel="preconnect" href="https://fonts.googleapis.com">\n'
            '  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
            f'  <link rel="stylesheet" href="{_GOOGLE_FONTS_HREF}">\n'
        )

    brand_sub = f'\n        <span class="brand-sub">· {html_lib.escape(book)}</span>' if book else ""
    storage_key_js = json.dumps(storage_key).replace("</", "<\\/")

    assembled = f"""<!DOCTYPE html>
<html lang="{html_lib.escape(options.lang)}" data-theme="{html_lib.escape(options.theme_default)}" data-storage-key="{html_lib.escape(storage_key)}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
{chr(10).join(meta_tags)}
  <script>
    (function() {{
      try {{
        var t = localStorage.getItem({storage_key_js});
        if (t === 'light' || t === 'dark') {{
          document.documentElement.setAttribute('data-theme', t);
        }}
      }} catch (e) {{}}
    }})();
  </script>
{fonts_block}  <style>
{css_text}
  </style>
</head>
<body>
  <header class="topbar" role="banner">
    <div class="topbar-left">
      <button type="button" id="sidebar-toggle" class="icon-btn" aria-label="Bật/tắt mục lục" aria-expanded="true" aria-controls="sidebar">
        {_ICON_MENU}
        <span>Mục lục</span>
      </button>
      <div class="topbar-brand">
        <span>{html_lib.escape(title)}</span>{brand_sub}
      </div>
    </div>
    <div class="topbar-right">
      <button type="button" id="theme-toggle" class="icon-btn" aria-label="Chuyển giao diện sáng/tối">
        <span id="theme-icon"></span>
        <span id="theme-label">{'Sáng' if options.theme_default == 'dark' else 'Tối'}</span>
      </button>
    </div>
    <div class="progress-bar" id="progress-bar" aria-hidden="true"></div>
  </header>

  <div class="layout">
    <aside class="sidebar" id="sidebar" aria-label="{html_lib.escape(toc_heading_label)}">
      <div class="sidebar-header">
        <div class="sidebar-heading">
          <span>{html_lib.escape(toc_heading_label)}</span>
          <span class="toc-count">{len(compiler.toc)} mục</span>
        </div>
        <input type="search" id="toc-search" class="toc-search" placeholder="Lọc tiêu đề..." aria-label="Lọc mục lục">
      </div>
      <nav class="sidebar-nav">
        <ul class="toc-list" id="toc-list">
{chr(10).join(toc_lines)}
        </ul>
      </nav>
    </aside>
    <div class="sidebar-backdrop" id="sidebar-backdrop" aria-hidden="true"></div>

    <main class="main-wrap" id="main-content">
      <article class="article" id="article-content">
{doc_header_html}

{article_body_html}

{footnotes_html}

        <footer class="doc-footer">
          <span>{html_lib.escape(footer_left)}</span>
          <span>{html_lib.escape(footer_right)}</span>
        </footer>
      </article>
    </main>
  </div>

  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-hidden="true" aria-label="Xem ảnh phóng to">
    <button type="button" class="lightbox-close" id="lightbox-close" aria-label="Đóng xem ảnh">&times;</button>
    <div class="lightbox-stage">
      <img id="lightbox-img" src="" alt="">
    </div>
    <p class="lightbox-caption" id="lightbox-caption"></p>
  </div>

  <script>
{js_text}
  </script>
</body>
</html>
"""

    # Second pass: single batched KaTeX compilation
    if compiler.math_items:
        renderer = options.renderer or KaTeXBatchRenderer(
            cache_dir=options.katex_dir,
            auto_install=options.auto_install_katex,
            preferred_runtime=options.preferred_runtime,
        )
        rendered_map = renderer.render_batch(compiler.math_items)
        final_html = compiler.substitute_math(assembled, rendered_map)
    else:
        final_html = assembled

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(final_html, encoding="utf-8", newline="\n")

    return HtmlBuildResult(
        input_path=src_path,
        output_path=dst_path,
        title=title,
        headings_count=len(compiler.toc),
        math_inline_count=compiler.math_inline_count,
        math_display_count=compiler.math_display_count,
        figures_count=compiler.figures_count,
        tables_count=compiler.tables_count,
        callouts_count=compiler.callouts_count,
        code_blocks_count=compiler.code_blocks_count,
        footnotes_count=len(footnotes),
        exercises_count=compiler.exercises_count,
        warnings=compiler.warnings,
    )
