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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from markdown_it import MarkdownIt

from mineru_md.html._md_parse import (
    is_exercise_heading as _is_exercise_heading,
    is_gfm_separator as _is_gfm_separator,
    normalize_img_src as _normalize_img_src,
    parse_exercise_prompt as _parse_exercise_prompt,
    parse_figure_caption as _parse_figure_caption,
    parse_img_markdown as _parse_img_markdown,
    parse_img_markdown_at as _parse_img_markdown_at,
    parse_sublabel_line as _parse_sublabel_line,
    parse_table_caption as _parse_table_caption,
    slugify_vi,
    split_gfm_row as _split_gfm_row,
    split_img_alt_width as _split_img_alt_width,
)
from mineru_md.html.katex_runner import (
    ASSETS_DIR,
    KaTeXBatchRenderer,
    extract_latex_tag,
)
from mineru_md.logging_utils import nfc_path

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
    "riscv": "RISC-V Assembly",
    "asm": "Assembly",
    "mips": "MIPS Assembly",
    "c": "C",
    "cpp": "C++",
    "c++": "C++",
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

_CANONICAL_LANG_MAP: dict[str, str] = {
    "sv": "systemverilog",
    "systemverilog": "systemverilog",
    "verilog": "verilog",
    "vhdl": "vhdl",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "riscv": "riscv",
    "asm": "asm",
    "mips": "mips",
    "py": "python",
    "python": "python",
    "sh": "bash",
    "bash": "bash",
    "spice": "spice",
    "hspice": "spice",
}


def _canonical_lang(lang: str) -> str:
    lg = re.sub(r"[^a-z0-9_+-]+", "", (lang or "").strip().lower())
    return _CANONICAL_LANG_MAP.get(lg, lg or "text")


def _code_pair_kind(lang1: str, lang2: str) -> Optional[str]:
    """Return ``'hdl'`` or ``'isa'`` when two consecutive code fences form a dual-language pair."""
    c1 = _canonical_lang(lang1)
    c2 = _canonical_lang(lang2)
    sv_set = {"systemverilog", "verilog"}
    vhdl_set = {"vhdl"}
    c_set = {"c", "cpp"}
    asm_set = {"riscv", "asm", "mips"}
    if (c1 in sv_set and c2 in vhdl_set) or (c1 in vhdl_set and c2 in sv_set):
        return "hdl"
    if (c1 in c_set and c2 in asm_set) or (c1 in asm_set and c2 in c_set):
        return "isa"
    return None


# ---------------------------------------------------------------------------
# Offline Regex Syntax Highlighter (zero JS/CDN, 100% XSS-safe)
# ---------------------------------------------------------------------------

_SV_TOKEN_RE = re.compile(
    r"(?P<cmt>//[^\n]*|/\*[\s\S]*?\*/)"
    r"|(?P<str>\"(?:\\.|[^\"\\])*\")"
    r"|(?P<pp>`(?:include|define|ifdef|ifndef|elsif|else|endif|timescale|default_nettype|undef)\b|\$[A-Za-z_]\w*)"
    r"|(?P<num>\b\d+'[bBoOdDhH][0-9a-fA-FxXzZ_?]+\b|\b0[xX][0-9a-fA-F_]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    r"|(?P<type>\b(?:logic|wire|reg|bit|byte|shortint|int|longint|integer|real|time|signed|unsigned|enum|struct|union|packed|string|void|tri|supply0|supply1)\b)"
    r"|(?P<kw>\b(?:module|endmodule|input|output|inout|parameter|localparam|assign|always|always_ff|always_comb|always_latch|begin|end|if|else|case|casex|casez|endcase|default|for|while|repeat|forever|function|endfunction|task|endtask|generate|endgenerate|genvar|typedef|package|endpackage|import|interface|endinterface|modport|posedge|negedge|initial|return|break|continue|assert|property|disable|iff|wait)\b)"
)

_VHDL_TOKEN_RE = re.compile(
    r"(?P<cmt>--[^\n]*)"
    r"|(?P<str>\"(?:\"\"|[^\"\n])*\"|'[^'\n]')"
    r"|(?P<pp>\b(?:library|use)\b)"
    r"|(?P<num>\b(?:[xXbBoO]\"[0-9a-fA-F_]+\"|\d+#[0-9a-fA-F_]+#|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b)"
    r"|(?P<type>\b(?:std_logic|std_logic_vector|std_ulogic|std_ulogic_vector|unsigned|signed|integer|natural|positive|boolean|bit|bit_vector|character|string|real|time|array|record|subtype|type)\b)"
    r"|(?P<kw>\b(?:entity|architecture|is|of|begin|end|port|generic|map|in|out|inout|buffer|signal|variable|constant|component|process|if|then|elsif|else|case|when|others|with|select|for|while|loop|generate|downto|to|all|after|wait|until|rising_edge|falling_edge|event|and|or|nand|nor|xor|xnor|not|sll|srl|sla|sra|rol|ror|mod|rem|abs|return|function|procedure|package|body|attribute|alias|assert|report|severity)\b)",
    flags=re.IGNORECASE,
)

_C_TOKEN_RE = re.compile(
    r"(?P<cmt>//[^\n]*|/\*[\s\S]*?\*/)"
    r"|(?P<str>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
    r"|(?P<pp>^[ \t]*#[ \t]*[A-Za-z_]\w*(?:[ \t]+<[^>\n]+>)?)"
    r"|(?P<num>\b0[xX][0-9a-fA-F]+[uUlL]*\b|\b0[bB][01]+[uUlL]*\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[fFlLuU]*\b)"
    r"|(?P<type>\b(?:void|char|short|int|long|float|double|signed|unsigned|bool|_Bool|size_t|ssize_t|ptrdiff_t|intptr_t|uintptr_t|int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|FILE|string|vector|auto|wchar_t)\b)"
    r"|(?P<kw>\b(?:if|else|for|while|do|switch|case|default|break|continue|return|goto|struct|union|enum|typedef|const|volatile|static|extern|register|inline|restrict|sizeof|alignof|NULL|true|false|class|public|private|protected|virtual|override|namespace|using|template|typename|new|delete|try|catch|throw|nullptr|constexpr)\b)",
    flags=re.MULTILINE,
)

_RISCV_TOKEN_RE = re.compile(
    r"(?P<cmt>#[^\n]*|//[^\n]*)"
    r"|(?P<str>\"(?:\\.|[^\"\\])*\")"
    r"|(?P<pp>(?:^|(?<=\s))\.[A-Za-z_]\w*|\b[A-Za-z_]\w*:)"
    r"|(?P<num>(?<![\w.])(?:-?0[xX][0-9a-fA-F]+|-?0[bB][01]+|-?\d+)\b)"
    r"|(?P<type>\b(?:zero|ra|sp|gp|tp|fp|x(?:[0-9]|[12][0-9]|3[01])|t[0-6]|s(?:[0-9]|1[01])|a[0-7]|f(?:[0-9]|[12][0-9]|3[01])|ft(?:[0-9]|1[01])|fs(?:[0-9]|1[01])|fa[0-7]|pc)\b|\$(?:zero|at|v[01]|a[0-3]|t[0-9]|s[0-7]|k[01]|gp|sp|fp|ra|\d+)\b)"
    r"|(?P<kw>\b(?:add|addi|sub|mul|mulh|div|rem|and|andi|or|ori|xor|xori|sll|slli|srl|srli|sra|srai|slt|slti|sltu|sltiu|lui|auipc|lw|lh|lhu|lb|lbu|ld|lwu|sw|sh|sb|sd|beq|bne|blt|bge|bltu|bgeu|beqz|bnez|blez|bgez|bltz|bgtz|bgt|ble|bgtu|bleu|jal|jalr|j|jr|ret|call|tail|mv|li|la|nop|neg|not|seqz|snez|sltz|sgtz|ecall|ebreak|fence|csrrw|csrrs|csrrc|csrr|csrw|flw|fsw|fld|fsd|fadd\.s|fsub\.s|fmul\.s|fdiv\.s|addu|addiu|subu|mult|mfhi|mflo|sllv|srlv|syscall)\b)",
    flags=re.IGNORECASE,
)

_PY_TOKEN_RE = re.compile(
    r"(?P<cmt>#[^\n]*)"
    r"|(?P<str>\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
    r"|(?P<pp>@[A-Za-z_]\w*)"
    r"|(?P<num>\b0[xX][0-9a-fA-F_]+\b|\b0[bB][01_]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    r"|(?P<type>\b(?:int|float|str|bool|list|dict|tuple|set|bytes|None|True|False|self|cls)\b)"
    r"|(?P<kw>\b(?:def|class|return|if|elif|else|for|while|break|continue|pass|import|from|as|with|try|except|finally|raise|yield|lambda|and|or|not|in|is|global|nonlocal|assert|del|async|await)\b)"
)

_BASH_TOKEN_RE = re.compile(
    r"(?P<cmt>#[^\n]*)"
    r"|(?P<str>\"(?:\\.|[^\"\\])*\"|'[^']*')"
    r"|(?P<pp>\$\{[^}]+\}|\$[A-Za-z_]\w*|\$[0-9@*#?$!])"
    r"|(?P<num>\b\d+(?:\.\d+)?\b)"
    r"|(?P<kw>\b(?:if|then|else|elif|fi|for|while|until|do|done|case|esac|in|function|return|exit|export|local|readonly|set|unset|echo|printf|cd|ls|cp|mv|rm|mkdir|grep|sed|awk|cat|gcc|objdump|make|python|python3)\b)"
)

_SPICE_TOKEN_RE = re.compile(
    r"(?P<cmt>^\*[^\n]*|\$[^\n]*)"
    r"|(?P<str>'[^'\n]*'|\"[^\"\n]*\")"
    r"|(?P<pp>(?<!\w)\.[A-Za-z_]\w*)"
    r"|(?P<num>\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:meg|mil|[fpnumkgt])?\b)"
    r"|(?P<kw>\b(?:pulse|pwl|sin|exp|dc|ac|tran|vdd|gnd|vss)\b)",
    flags=re.MULTILINE | re.IGNORECASE,
)

_HIGHLIGHT_PATTERNS: dict[str, re.Pattern[str]] = {
    "systemverilog": _SV_TOKEN_RE,
    "verilog": _SV_TOKEN_RE,
    "vhdl": _VHDL_TOKEN_RE,
    "c": _C_TOKEN_RE,
    "cpp": _C_TOKEN_RE,
    "riscv": _RISCV_TOKEN_RE,
    "asm": _RISCV_TOKEN_RE,
    "mips": _RISCV_TOKEN_RE,
    "python": _PY_TOKEN_RE,
    "bash": _BASH_TOKEN_RE,
    "spice": _SPICE_TOKEN_RE,
}


def _highlight_code(lang: str, code: str) -> str:
    """Offline single-pass regex syntax highlighter with strict per-token HTML escaping."""
    pat = _HIGHLIGHT_PATTERNS.get(_canonical_lang(lang))
    if pat is None or not code:
        return html_lib.escape(code)
    parts: list[str] = []
    last = 0
    for m in pat.finditer(code):
        start, end = m.span()
        if start > last:
            parts.append(html_lib.escape(code[last:start]))
        kind = m.lastgroup
        parts.append(f'<span class="tok-{kind}">{html_lib.escape(m.group(0))}</span>')
        last = end
    if last < len(code):
        parts.append(html_lib.escape(code[last:]))
    return "".join(parts)


_LATEX_FMT_CMD_RE = re.compile(
    r"\\(?:overline|bar|underline|mathrm|mathbf|mathit|mathsf|text|textbf|texttt|textrm|textit|left|right|displaystyle|textstyle|quad|qquad)\b"
)


def _cell_visible_text(cell: str) -> str:
    """Estimate visible text length of a Markdown/LaTeX table cell for auto-alignment."""
    s = cell.strip()
    if not s:
        return ""
    # Strip HTML tags like <br>, <sup>, <sub>
    s = re.sub(r"<[^>]+>", " ", s)
    # Strip inline code backticks (keep content)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    # Strip math delimiters and LaTeX formatting commands (keep visible symbols)
    s = s.replace("$$", "").replace("$", "")
    s = _LATEX_FMT_CMD_RE.sub("", s)
    s = re.sub(r"\\(?:cdot|times|neq|leq|geq|approx|pm|mp|to|rightarrow|oplus|land|lor|neg)\b", "x", s)
    s = s.replace("{", "").replace("}", "").replace("\\|", "|")
    # Strip Markdown emphasis
    s = re.sub(r"[*_~]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _auto_column_align(header_cell: str, col_cells: list[str]) -> str:
    """Choose ``'center'`` for short/value/math/truth-table columns, ``'left'`` for prose."""
    non_empty = [_cell_visible_text(c) for c in col_cells]
    non_empty = [v for v in non_empty if v]
    if not non_empty:
        return "center" if len(_cell_visible_text(header_cell)) <= 24 else "left"
    for vis in non_empty:
        if len(vis) > 24:
            return "left"
        if ". " in vis or (vis.endswith(".") and len(vis.split()) >= 4):
            return "left"
    return "center"


_PAIRED_SAFE_INLINE_TAG_RE = re.compile(
    r"<(small|strong|em|b|i|u)>((?:(?!</?\1>).)*?)</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)

_GOOGLE_FONTS_HREF = (
    "https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:"
    "ital,wght@0,400;0,500;0,600;0,700;1,400;1,600&amp;"
    "family=JetBrains+Mono:wght@400;500;600&amp;display=swap"
)

# Shared core Dark/Light theme tokens (synchronized with assets/styles.css & book_index.py)
_SHARED_THEME_TOKENS_CSS = """\
    :root {
      --font-sans: 'Be Vietnam Pro', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --radius-md: 12px;
      --radius-lg: 16px;
      --transition: 0.2s cubic-bezier(0.22, 1, 0.36, 1);
    }
    [data-theme="dark"] {
      --bg-page: #11151d;
      --bg-surface: #171c27;
      --bg-elevated: #1d2433;
      --text-primary: #e6edf6;
      --text-secondary: #a6b4c8;
      --text-muted: #7c8ca3;
      --text-heading: #f4f8fd;
      --accent: #7dd3fc;
      --accent-purple: #c4b5fd;
      --accent-emerald: #6ee7b7;
      --accent-amber: #fcd34d;
      --accent-rose: #fda4af;
      --border: #263044;
      --topbar-bg: rgba(17, 21, 29, 0.9);
      --shadow-sm: 0 4px 16px rgba(0, 0, 0, 0.32);
    }
    [data-theme="light"] {
      --bg-page: #f8fafc;
      --bg-surface: #ffffff;
      --bg-elevated: #f1f5f9;
      --text-primary: #1e293b;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --text-heading: #0f172a;
      --accent: #1d4ed8;
      --accent-purple: #6d28d9;
      --accent-emerald: #047857;
      --accent-amber: #b45309;
      --accent-rose: #be123c;
      --border: #dbe3ee;
      --topbar-bg: rgba(255, 255, 255, 0.92);
      --shadow-sm: 0 2px 10px rgba(15, 23, 42, 0.06);
    }"""


# ---------------------------------------------------------------------------
# Helpers: YAML frontmatter, footnotes, table pipe unescaping, raw-table XSS
# ---------------------------------------------------------------------------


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


def _unescape_table_pipes(cell: str) -> str:
    """Unescape ``\\|`` -> ``|`` outside ``$...$`` / ``$$...$$`` math (including inside inline code).

    Per GFM / Obsidian table spec, pipes inside inline code spans in table cells
    must be escaped as ``\\|`` in Markdown (e.g. `` `y = a \\| b;` ``) and unescaped
    to ``|`` when rendered to HTML, whereas LaTeX norm delimiters ``\\|x\\|_2``
    inside math spans remain untouched.
    """
    out: list[str] = []
    i = 0
    n = len(cell)
    code_ticks = 0
    math_dollars = 0
    while i < n:
        ch = cell[i]
        if ch == "\\" and i + 1 < n:
            nxt = cell[i + 1]
            if code_ticks > 0:
                # Inside inline code: unescape ONLY \| -> | per GFM table spec; keep all other backslashes literal
                if nxt == "|" and math_dollars == 0:
                    out.append("|")
                    i += 2
                    continue
                out.append(ch)
                i += 1
                continue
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


_DANGEROUS_HTML_PAIRED_RE = re.compile(
    r"<(script|iframe|object|embed|applet|style|form)\b[^>]*>.*?</\1\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_DANGEROUS_HTML_TAG_RE = re.compile(
    r"</?(?:script|iframe|object|embed|applet|base|meta|link|form|style)\b[^>]*>",
    flags=re.IGNORECASE,
)
_HTML_EVENT_ATTR_RE = re.compile(
    r"""\s+on[a-z0-9_-]*\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>/]+)""",
    flags=re.IGNORECASE,
)
_HTML_URI_ATTR_RE = re.compile(
    r"""(\s+(?:href|src|action|formaction|xlink:href|poster|data)\s*=\s*)(?:"([^"]*)"|'([^']*)'|([^\s>/]+))""",
    flags=re.IGNORECASE,
)
_HTML_STYLE_ATTR_RE = re.compile(
    r"""\s+style\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>/]+))""",
    flags=re.IGNORECASE,
)


def _is_dangerous_uri(raw_val: str) -> bool:
    decoded = html_lib.unescape(raw_val)
    compact = re.sub(r"[\x00-\x20]+", "", decoded).lower()
    return (
        compact.startswith("javascript:")
        or compact.startswith("vbscript:")
        or compact.startswith("data:text/html")
    )


def _sanitize_html_tag(tag_str: str) -> str:
    """Strip inline ``on*=`` handlers, ``javascript:`` URLs, and unsafe ``style=`` from a tag."""
    if tag_str.startswith("</") or tag_str.startswith("<!--"):
        return tag_str
    cleaned = _HTML_EVENT_ATTR_RE.sub("", tag_str)

    def _check_uri(m: re.Match[str]) -> str:
        val = m.group(2) if m.group(2) is not None else (
            m.group(3) if m.group(3) is not None else (m.group(4) or "")
        )
        return "" if _is_dangerous_uri(val) else m.group(0)

    cleaned = _HTML_URI_ATTR_RE.sub(_check_uri, cleaned)

    def _check_style(m: re.Match[str]) -> str:
        val = m.group(1) if m.group(1) is not None else (
            m.group(2) if m.group(2) is not None else (m.group(3) or "")
        )
        decoded = html_lib.unescape(val)
        if re.search(
            r"expression\s*\(|javascript\s*:|vbscript\s*:|url\s*\(\s*[\"']?(?:https?:)?//",
            decoded,
            flags=re.IGNORECASE,
        ):
            return ""
        return m.group(0)

    cleaned = _HTML_STYLE_ATTR_RE.sub(_check_style, cleaned)
    return cleaned


def _sanitize_raw_html_table(raw_table: str) -> str:
    """Remove dangerous tags/attributes (XSS vectors) from a raw HTML ``<table>``."""
    s = _DANGEROUS_HTML_PAIRED_RE.sub("", raw_table)
    s = _DANGEROUS_HTML_TAG_RE.sub("", s)
    return re.sub(r"<[^>]+>", lambda m: _sanitize_html_tag(m.group(0)), s)


def _protect_cell_code_and_math(inner: str) -> tuple[str, dict[str, str]]:
    """Stash inline code spans and ``$...$`` / ``$$...$$`` math before HTML tag splitting.

    Prevents ``<`` / ``>`` inside math (e.g. ``$a < b$ and $c > d$``) or inline code
    from being misparsed as HTML tags.
    """
    stashed: dict[str, str] = {}

    def _put(raw_tok: str) -> str:
        key = f"@@MINERU_RAWCELL_{len(stashed)}@@"
        stashed[key] = raw_tok
        return key

    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        # 1. Inline code span (`...` / ``...``)
        if ch == "`":
            run_end = i
            while run_end < n and inner[run_end] == "`":
                run_end += 1
            run = run_end - i
            j = run_end
            found = -1
            while j < n:
                if inner[j] == "`":
                    k = j
                    while k < n and inner[k] == "`":
                        k += 1
                    if k - j == run:
                        found = j
                        break
                    j = k
                    continue
                j += 1
            if found != -1:
                out.append(_put(inner[i : found + run]))
                i = found + run
                continue
            out.append(inner[i:run_end])
            i = run_end
            continue

        # 2. Escaped dollar \$ outside math
        if ch == "\\" and i + 1 < n:
            out.append(inner[i : i + 2])
            i += 2
            continue

        # 3. Display $$...$$ or inline $...$ math (honoring \$ and \\ inside math)
        if ch == "$":
            if i + 1 < n and inner[i + 1] == "$":
                j = i + 2
                end = -1
                while j + 1 < n:
                    if inner[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if inner[j] == "$" and inner[j + 1] == "$":
                        end = j
                        break
                    j += 1
                if end != -1 and inner[i + 2 : end].strip():
                    out.append(_put(inner[i : end + 2]))
                    i = end + 2
                    continue
            else:
                j = i + 1
                while j < n:
                    if inner[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if inner[j] == "$":
                        break
                    j += 1
                if j < n and inner[j] == "$" and j > i + 1 and inner[i + 1 : j].strip():
                    out.append(_put(inner[i : j + 1]))
                    i = j + 1
                    continue

        out.append(ch)
        i += 1
    return "".join(out), stashed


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

        # 4. Protect allowed inline HTML tags (<br>, <sup>, <sub>) and closed bare safe tags
        #    (<small>, <strong>, <em>, <b>, <i>, <u> — no attributes, matched pairs only)
        s = re.sub(
            r"<(?:br\s*/?|/?sup|/?sub)>",
            lambda m: _stash(
                "<br>" if m.group(0).lower().startswith("<br") else m.group(0).lower(),
                "TAG",
            ),
            s,
            flags=re.IGNORECASE,
        )
        for _ in range(6):
            new_s = _PAIRED_SAFE_INLINE_TAG_RE.sub(
                lambda m: (
                    _stash(f"<{m.group(1).lower()}>", "TAG")
                    + m.group(2)
                    + _stash(f"</{m.group(1).lower()}>", "TAG")
                ),
                s,
            )
            if new_s == s:
                break
            s = new_s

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
                            out.append(
                                stash_fn(
                                    self._render_display_math(latex, inline_context=True),
                                    "MDISP",
                                )
                            )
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
        pending_caption: Optional[tuple[str, str, str]] = None

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # Skip blank lines
            if not stripped:
                i += 1
                continue

            # 1. Fenced code block (with automatic dual-language .code-pair grouping)
            fence_m = re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", stripped)
            if fence_m:
                lang1, code1, i = self._consume_fenced_code_block(lines, i)
                code_html1 = self._render_code_block(lang1, code1)

                # Check if immediately followed by a complementary dual-language code block
                peek2 = self._skip_blank(lines, i)
                block_html = code_html1
                if peek2 < n:
                    fence2_m = re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", lines[peek2].strip())
                    if fence2_m:
                        lang2_cand = fence2_m.group(2).strip().lower()
                        pair_kind = _code_pair_kind(lang1, lang2_cand)
                        if pair_kind is not None:
                            lang2, code2, i = self._consume_fenced_code_block(lines, peek2)
                            code_html2 = self._render_code_block(lang2, code2)
                            block_html = (
                                f'<div class="code-pair" data-pair="{pair_kind}">\n'
                                f"  {code_html1}\n"
                                f"  {code_html2}\n"
                                f"</div>"
                            )

                # Attach pending top caption and/or trailing *Hình X.y: ...* caption (max 1; never swallow 2nd)
                caps, i = self._consume_trailing_fig_captions(
                    lines,
                    i,
                    has_top_caption=(pending_caption is not None),
                    allow_multi=False,
                )
                if pending_caption is not None or caps:
                    top_html = ""
                    bottom_html = ""
                    if pending_caption is not None and caps:
                        p_kind, p_num, p_rest = pending_caption
                        fig_id = self.alloc_id(self._caption_id_base(p_kind, p_num))
                        top_html = f'  <p class="table-caption">{self._format_caption(p_kind, p_num, p_rest)}</p>\n'
                        bottom_html = f"\n  <figcaption>{self._format_captions_joined(caps)}</figcaption>"
                    elif pending_caption is not None:
                        p_kind, p_num, p_rest = pending_caption
                        fig_id = self.alloc_id(self._caption_id_base(p_kind, p_num))
                        if self._is_table_kind(p_kind):
                            top_html = f'  <p class="table-caption">{self._format_caption(p_kind, p_num, p_rest)}</p>\n'
                        else:
                            top_html = f"  <figcaption>{self._format_caption(p_kind, p_num, p_rest)}</figcaption>\n"
                    else:
                        first_kind, first_num, _ = caps[0]
                        fig_id = self.alloc_id(self._caption_id_base(first_kind, first_num))
                        bottom_html = f"\n  <figcaption>{self._format_captions_joined(caps)}</figcaption>"
                    parts.append(
                        f'<figure class="fig-code" id="{fig_id}">\n'
                        f"{top_html}"
                        f"  {block_html}{bottom_html}\n"
                        f"</figure>"
                    )
                    self.figures_count += 1
                else:
                    parts.append(block_html)
                pending_caption = None
                continue

            # 2. Display math block ($$...$$), with optional trailing figure caption -> <figure class="fig-math">
            if self._is_display_math_block_start(lines, i):
                math_latex, i = self._consume_display_math(lines, i)
                if math_latex:
                    math_html = self._render_display_math(math_latex)
                    caps, i = self._consume_trailing_fig_captions(lines, i, allow_multi=False)
                    if caps:
                        first_kind, first_num, _ = caps[0]
                        fig_id = self.alloc_id(self._caption_id_base(first_kind, first_num))
                        cap_html = self._format_captions_joined(caps)
                        parts.append(
                            f'<figure class="fig-math" id="{fig_id}">\n'
                            f"  {math_html}\n"
                            f"  <figcaption>{cap_html}</figcaption>\n"
                            f"</figure>"
                        )
                        self.figures_count += 1
                    else:
                        parts.append(math_html)
                pending_caption = None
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
                pending_caption = None
                continue

            # 4. Horizontal rule
            if re.match(r"^(?:[-*_]\s*){3,}$", stripped) and not stripped.startswith("|"):
                parts.append("<hr>")
                i += 1
                pending_caption = None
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
                pending_caption = None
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
                fig_caps, i = self._consume_trailing_fig_captions(
                    lines,
                    i,
                    has_top_caption=(pending_caption is not None),
                    allow_multi=False,
                )
                parts.append(
                    self._render_raw_html_table(
                        raw_table,
                        table_caption=pending_caption,
                        fig_captions=fig_caps,
                    )
                )
                pending_caption = None
                continue

            # 7. Pending caption ABOVE table, image, or code block
            #    - Bảng/Table caption above GFM table, raw HTML <table>, or image
            #    - Hình/Figure caption above GFM table, raw HTML <table>, image, or code block
            tbl_cap = _parse_table_caption(stripped)
            if tbl_cap is not None:
                next_i = self._skip_blank(lines, i + 1)
                if next_i < n and self._starts_attachable_media(lines, next_i, allow_code=False):
                    pending_caption = tbl_cap
                    i = next_i
                    continue

            fig_cap_above = _parse_figure_caption(stripped)
            if fig_cap_above is not None:
                next_i = self._skip_blank(lines, i + 1)
                if next_i < n and self._starts_attachable_media(lines, next_i, allow_code=True):
                    pending_caption = fig_cap_above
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
                    fig_html, i = self._render_figure_table(
                        header_cells,
                        body_rows,
                        lines,
                        i,
                        pending_caption=pending_caption,
                    )
                    parts.append(fig_html)
                else:
                    tbl_html, i = self._render_data_table(
                        header_cells,
                        aligns,
                        body_rows,
                        lines,
                        i,
                        table_caption=pending_caption,
                    )
                    parts.append(tbl_html)
                pending_caption = None
                continue

            # 9. Standalone image(s) -> single figure or stacked/grouped figure
            if _parse_img_markdown(stripped) is not None:
                fig_html, i = self._render_standalone_images(
                    lines,
                    i,
                    pending_caption=pending_caption,
                )
                parts.append(fig_html)
                pending_caption = None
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
                pending_caption = None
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
            pending_caption = None

        return "\n\n".join(p for p in parts if p)

    @staticmethod
    def _skip_blank(lines: list[str], idx: int) -> int:
        n = len(lines)
        while idx < n and not lines[idx].strip():
            idx += 1
        return idx

    @staticmethod
    def _is_table_kind(kind: str) -> bool:
        return kind.lower().startswith(("b", "t"))

    @classmethod
    def _caption_id_base(cls, kind: str, num: str) -> str:
        prefix = "bang" if cls._is_table_kind(kind) else "hinh"
        return f"{prefix}-{num}"

    def _starts_table_block(self, lines: list[str], idx: int) -> bool:
        """Return True if ``lines[idx]`` starts a GFM table or closed raw HTML ``<table>``."""
        n = len(lines)
        if idx >= n:
            return False
        s = lines[idx].strip()
        if not s:
            return False
        if "|" in s and idx + 1 < n and _is_gfm_separator(lines[idx + 1]) is not None:
            return True
        if re.match(r"^<table\b", s, flags=re.IGNORECASE) and any(
            "</table>" in lines[k].lower() for k in range(idx, n)
        ):
            return True
        return False

    def _starts_attachable_media(
        self,
        lines: list[str],
        idx: int,
        *,
        allow_code: bool = False,
    ) -> bool:
        """Return True if ``lines[idx]`` starts a table, image, or (optionally) fenced code block."""
        n = len(lines)
        if idx >= n:
            return False
        s = lines[idx].strip()
        if not s:
            return False
        # Standalone image
        if _parse_img_markdown(s) is not None:
            return True
        # GFM table (data table or figure grid)
        if "|" in s and idx + 1 < n and _is_gfm_separator(lines[idx + 1]) is not None:
            return True
        # Closed raw HTML <table>
        if re.match(r"^<table\b", s, flags=re.IGNORECASE) and any(
            "</table>" in lines[k].lower() for k in range(idx, n)
        ):
            return True
        # Fenced code block
        if allow_code and re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", s):
            return True
        return False

    def _consume_trailing_fig_captions(
        self,
        lines: list[str],
        start_idx: int,
        *,
        has_top_caption: bool = False,
        allow_multi: bool = False,
        allow_table_caption: bool = False,
    ) -> tuple[list[tuple[str, str, str]], int]:
        """Consume trailing figure caption(s) after a media block.

        When ``allow_multi=True`` (image figures only, where MinerU may merge 2+
        images into a single PNG), consumes consecutive figure captions into one
        ``<figcaption>``. When ``allow_multi=False`` (display math, data tables,
        raw HTML tables, code blocks), consumes at most ONE trailing caption so a
        misplaced 2nd caption is never swallowed and remains visible to
        ``no_orphan_p_captions``.

        When ``allow_table_caption=True`` (image figures only, e.g. image-rendered
        tables with ``*Bảng X.Y:*`` / ``**Bảng X.Y:**`` placed directly below), also
        attaches a trailing table caption as ``<figcaption>`` provided the caption
        is NOT immediately followed by another attachable table/image.

        Does not steal a caption that sits directly above the next media block
        (image/table/code) when the current block already has a caption (either
        a pending top caption or a 1st trailing caption).
        """
        caps: list[tuple[str, str, str]] = []
        n = len(lines)
        i = start_idx
        while True:
            peek = self._skip_blank(lines, i)
            if peek >= n:
                break
            cap = _parse_figure_caption(lines[peek])
            if cap is None:
                if allow_table_caption and not caps and not has_top_caption:
                    tbl_cap = _parse_table_caption(lines[peek])
                    if tbl_cap is not None:
                        after_peek = self._skip_blank(lines, peek + 1)
                        if not (after_peek < n and self._starts_table_block(lines, after_peek)):
                            caps.append(tbl_cap)
                            i = peek + 1
                break
            if caps or has_top_caption:
                after_peek = self._skip_blank(lines, peek + 1)
                if after_peek < n and self._starts_attachable_media(lines, after_peek, allow_code=True):
                    break
            caps.append(cap)
            i = peek + 1
            if not allow_multi:
                break
        return caps, i

    def _format_captions_joined(self, caps: list[tuple[str, str, str]]) -> str:
        return "<br>".join(self._format_caption(k, num, rest) for k, num, rest in caps)

    @staticmethod
    def _consume_fenced_code_block(lines: list[str], start_idx: int) -> tuple[str, str, int]:
        """Consume a fenced code block starting at ``start_idx`` -> ``(lang, code_str, next_idx)``."""
        n = len(lines)
        fence_m = re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", lines[start_idx].strip())
        assert fence_m is not None
        fence = fence_m.group(1)
        lang = fence_m.group(2).strip().lower()
        i = start_idx + 1
        code_lines: list[str] = []
        while i < n and not re.match(
            rf"^\s*{re.escape(fence[0])}{{{len(fence)},}}\s*$", lines[i]
        ):
            code_lines.append(lines[i])
            i += 1
        if i < n:
            i += 1  # consume closing fence
        return lang, "\n".join(code_lines), i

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

    def _render_display_math(self, raw_latex: str, *, inline_context: bool = False) -> str:
        cleaned, tag = extract_latex_tag(raw_latex)
        ph = self.register_math(cleaned, display=True)
        wrap_tag = "span" if inline_context else "div"
        inline_cls = " math-display-inline" if inline_context else ""
        if tag:
            eq_id = self.alloc_id(f"eq-{tag}")
            tag_esc = html_lib.escape(tag)
            return (
                f'<{wrap_tag} class="math-display{inline_cls} eq-row has-eq-num" '
                f'id="{eq_id}" data-eq="{tag_esc}">'
                f'<{wrap_tag} class="eq-math">{ph}</{wrap_tag}>'
                f'<span class="eq-num">({tag_esc})</span></{wrap_tag}>'
            )
        return f'<{wrap_tag} class="math-display{inline_cls}">{ph}</{wrap_tag}>'

    def _render_heading(self, level: int, raw_title: str, *, is_root: bool) -> str:
        # Track exercise section state (supports `## Bài tập`, `## 4.9 Bài tập`, `## C.9 Exercises`)
        if is_root:
            if level == 2:
                self.in_exercises = _is_exercise_heading(raw_title)
            elif level == 3 and _is_exercise_heading(raw_title):
                self.in_exercises = True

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
        canon = _canonical_lang(lang)
        label = _LANG_LABELS.get(lang, _LANG_LABELS.get(canon, lang.upper() if lang else "Text"))
        lang_class = f"language-{re.sub(r'[^a-z0-9_-]+', '', lang) or 'text'}"
        highlighted = _highlight_code(lang, code)
        return (
            f'<div class="code-block" data-lang="{html_lib.escape(canon)}">\n'
            '  <div class="code-header">\n'
            f'    <span class="code-lang">{html_lib.escape(label)}</span>\n'
            '    <button type="button" class="copy-btn" data-copy-code aria-label="Sao chép mã">\n'
            f"      {_ICON_COPY}\n"
            "      <span>Sao chép</span>\n"
            "    </button>\n"
            "  </div>\n"
            f'  <pre><code class="{lang_class}">{highlighted}</code></pre>\n'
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
        *,
        pending_caption: Optional[tuple[str, str, str]] = None,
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

        # Consume trailing *Hình X.y: ...* caption(s) (image grid allows merged 2nd caption
        # and trailing *Bảng X.y:* / **Bảng X.y:** captions for image-rendered tables)
        caps, i = self._consume_trailing_fig_captions(
            lines,
            i,
            has_top_caption=(pending_caption is not None),
            allow_multi=True,
            allow_table_caption=True,
        )

        fig_id_attr = ""
        cap_top = ""
        cap_html = ""
        if pending_caption is not None:
            p_kind, p_num, p_rest = pending_caption
            fig_id_attr = f' id="{self.alloc_id(self._caption_id_base(p_kind, p_num))}"'
            if caps or self._is_table_kind(p_kind):
                cap_top = f'  <p class="table-caption">{self._format_caption(p_kind, p_num, p_rest)}</p>\n'
            else:
                cap_top = f"  <figcaption>{self._format_caption(p_kind, p_num, p_rest)}</figcaption>\n"
        if caps:
            first_kind, first_num, _ = caps[0]
            if not fig_id_attr:
                fig_id_attr = f' id="{self.alloc_id(self._caption_id_base(first_kind, first_num))}"'
            cap_html = f"\n  <figcaption>{self._format_captions_joined(caps)}</figcaption>"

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
        return f'<figure class="fig-group"{fig_id_attr}>\n{cap_top}{container}{cap_html}\n</figure>', i

    def _render_standalone_images(
        self,
        lines: list[str],
        start: int,
        *,
        pending_caption: Optional[tuple[str, str, str]] = None,
    ) -> tuple[str, int]:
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

        caps, i = self._consume_trailing_fig_captions(
            lines,
            i,
            has_top_caption=(pending_caption is not None),
            allow_multi=True,
            allow_table_caption=True,
        )

        fig_id_attr = ""
        cap_top = ""
        cap_html = ""
        if pending_caption is not None:
            p_kind, p_num, p_rest = pending_caption
            fig_id_attr = f' id="{self.alloc_id(self._caption_id_base(p_kind, p_num))}"'
            if caps or self._is_table_kind(p_kind):
                cap_top = f'  <p class="table-caption">{self._format_caption(p_kind, p_num, p_rest)}</p>\n'
            else:
                cap_top = f"  <figcaption>{self._format_caption(p_kind, p_num, p_rest)}</figcaption>\n"
        if caps:
            first_kind, first_num, _ = caps[0]
            if not fig_id_attr:
                fig_id_attr = f' id="{self.alloc_id(self._caption_id_base(first_kind, first_num))}"'
            cap_html = f"\n  <figcaption>{self._format_captions_joined(caps)}</figcaption>"
        elif not fig_id_attr and panels:
            m_alt = re.search(r"(?:Hình|Figure)\s+([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*)", panels[0][0])
            if m_alt:
                fig_id = self.alloc_id(f"hinh-{m_alt.group(1)}")
                fig_id_attr = f' id="{fig_id}"'

        self.figures_count += 1
        if len(panels) == 1 and panels[0][3] is None:
            alt, width, src, _ = panels[0]
            return (
                f'<figure class="fig-single"{fig_id_attr}>\n'
                f"{cap_top}"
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
            f"{cap_top}"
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
        """Render a GFM data table with auto-centered short/value columns, wide-table scroll, sticky col 1, and section rows."""
        self.tables_count += 1
        num_cols = max(len(header_cells), len(aligns), *(len(r) for r in body_rows)) if body_rows else max(len(header_cells), len(aligns))
        is_wide = num_cols >= self.opts.wide_table_cols

        padded_rows: list[tuple[list[str], bool]] = []
        for row in body_rows:
            padded = [row[ci] if ci < len(row) else "" for ci in range(num_cols)]
            first_cell = padded[0].strip()
            is_section_row = (
                bool(re.match(r"^\*\*[^*]+\*\*$", first_cell))
                and all(not c.strip() for c in padded[1:])
            )
            padded_rows.append((padded, is_section_row))

        # Resolve per-column alignment: explicit :-- / :-: / --: honored verbatim;
        # bare `---` ("default") auto-centers short/numeric/math/truth-table columns and left-aligns prose.
        resolved_aligns: list[str] = []
        for ci in range(num_cols):
            raw_align = aligns[ci] if ci < len(aligns) else "default"
            if raw_align in ("left", "center", "right"):
                resolved_aligns.append(raw_align)
            else:
                hdr_c = header_cells[ci] if ci < len(header_cells) else ""
                col_cells = [p[ci] for p, is_sec in padded_rows if not is_sec]
                resolved_aligns.append(_auto_column_align(hdr_c, col_cells))

        def _align_at(ci: int) -> str:
            return resolved_aligns[ci] if ci < len(resolved_aligns) else "left"

        # Header
        ths = []
        for ci in range(num_cols):
            cell_raw = header_cells[ci] if ci < len(header_cells) else ""
            cell_html = self.render_inline(_unescape_table_pipes(cell_raw))
            ths.append(f'<th style="text-align: {_align_at(ci)};">{cell_html}</th>')
        thead_html = f"      <thead>\n        <tr>{''.join(ths)}</tr>\n      </thead>"

        # Body
        tr_lines: list[str] = []
        for padded, is_section_row in padded_rows:
            tds = []
            for ci, cell_raw in enumerate(padded):
                cell_html = self.render_inline(_unescape_table_pipes(cell_raw))
                tds.append(f'<td style="text-align: {_align_at(ci)};">{cell_html}</td>')
            row_cls = ' class="table-section-row"' if is_section_row else ""
            tr_lines.append(f"        <tr{row_cls}>{''.join(tds)}</tr>")
        tbody_html = "      <tbody>\n" + "\n".join(tr_lines) + "\n      </tbody>"

        # Optional trailing figure caption(s) (e.g. Hình 1.52) or table footnote
        i = next_idx
        n = len(lines)
        fig_cap_html = ""
        footnote_html = ""
        fig_id_attr = ""

        if table_caption is not None:
            kind, num, rest = table_caption
            tbl_id = self.alloc_id(self._caption_id_base(kind, num))
            fig_id_attr = f' id="{tbl_id}"'
            cap_top = f'  <p class="table-caption">{self._format_caption(kind, num, rest)}</p>\n'
        else:
            cap_top = ""

        fcaps, i = self._consume_trailing_fig_captions(
            lines,
            i,
            has_top_caption=(table_caption is not None),
            allow_multi=False,
        )
        if fcaps:
            first_kind, first_num, _ = fcaps[0]
            if not fig_id_attr:
                fig_id_attr = f' id="{self.alloc_id(self._caption_id_base(first_kind, first_num))}"'
            fig_cap_html = f'\n  <figcaption class="table-figcaption">{self._format_captions_joined(fcaps)}</figcaption>'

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
        fig_captions: Optional[list[tuple[str, str, str]]] = None,
    ) -> str:
        """Sanitize and render raw HTML ``<table>`` (protecting ``$...$`` math & code before tag split)."""
        all_fig_caps: list[tuple[str, str, str]] = list(fig_captions or [])
        if fig_caption is not None and not all_fig_caps:
            all_fig_caps = [fig_caption]

        # 1. Protect inline code and $...$ / $$...$$ inside cells BEFORE XSS sanitization & HTML tag split
        cell_stashes: dict[str, str] = {}

        def _stash_cell_tokens(m: re.Match[str]) -> str:
            open_tag, inner, close_tag = m.group(1), m.group(2), m.group(3)
            protected_inner, local_map = _protect_cell_code_and_math(inner)
            if local_map:
                # Re-key globally so multiple cells never collide
                remapped = protected_inner
                for local_key, val in local_map.items():
                    global_key = f"@@MINERU_RAWCELL_G_{len(cell_stashes)}@@"
                    cell_stashes[global_key] = val
                    remapped = remapped.replace(local_key, global_key)
                protected_inner = remapped
            return f"{open_tag}{protected_inner}{close_tag}"

        protected_table = re.sub(
            r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)",
            _stash_cell_tokens,
            raw_table,
            flags=re.DOTALL | re.IGNORECASE,
        )

        # 2. Sanitize dangerous tags (<script>, <iframe>, etc.) and unsafe attributes (on*=, javascript:)
        sanitized_table = _sanitize_raw_html_table(protected_table)

        # 3. Render inline math/markdown ONLY inside text segments of <td>/<th>, preserving safe HTML tags
        def _render_cell_inner(m: re.Match[str]) -> str:
            open_tag, inner, close_tag = m.group(1), m.group(2), m.group(3)
            segments = re.split(r"(<[^>]+>)", inner)
            out_segs: list[str] = []
            for seg in segments:
                if not seg:
                    continue
                if seg.startswith("<") and seg.endswith(">"):
                    out_segs.append(seg)
                    continue
                restored = seg
                if cell_stashes and "@@MINERU_RAWCELL_G_" in restored:
                    for key, val in cell_stashes.items():
                        if key in restored:
                            restored = restored.replace(key, val)
                if any(tok in restored for tok in ("$", "`", "*", "[^", "~")):
                    out_segs.append(self.render_inline(restored))
                else:
                    out_segs.append(restored)
            return f"{open_tag}{''.join(out_segs)}{close_tag}"

        processed = re.sub(
            r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)",
            _render_cell_inner,
            sanitized_table,
            flags=re.DOTALL | re.IGNORECASE,
        )
        # Ensure no raw cell stash placeholder ever survives outside <td>/<th>
        for key, val in cell_stashes.items():
            if key in processed:
                processed = processed.replace(key, html_lib.escape(val))

        cap_top = ""
        id_attr = ""
        if table_caption is not None:
            tkind, tnum, trest = table_caption
            id_attr = f' id="{self.alloc_id(self._caption_id_base(tkind, tnum))}"'
            cap_top = f'  <p class="table-caption">{self._format_caption(tkind, tnum, trest)}</p>\n'

        # Restrict `.pitch-table` strictly to explicit pitch markers or pitch-matching captions
        is_pitch_table = bool(
            re.search(
                r'\bclass\s*=\s*["\'][^"\']*\b(?:pitch-table|pitch-cell)\b',
                processed,
                flags=re.IGNORECASE,
            )
            or any(re.search(r"\bpitch\b", c[2], flags=re.IGNORECASE) for c in all_fig_caps)
            or (table_caption is not None and re.search(r"\bpitch\b", table_caption[2], flags=re.IGNORECASE))
        )

        if all_fig_caps:
            first_kind, first_num, _ = all_fig_caps[0]
            fig_id = self.alloc_id(self._caption_id_base(first_kind, first_num))
            if not id_attr:
                id_attr = f' id="{fig_id}"'
            cap_html = self._format_captions_joined(all_fig_caps)
            self.figures_count += 1
            self.tables_count += 1
            if is_pitch_table:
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
                    '<table class="data-table raw-html-table"',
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
                '<table class="data-table raw-html-table"',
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
        # Exercise prompt inside Bài tập / Exercises / Problems section (shared parser):
        # supports numeric (`**8.1.**`), appendix (`**A.1.**`), e-prefix (`**eC.1.**`),
        # starred (`**1.1*.**`, `1.1*`), and prefixed (`**Bài tập 1.1**`, `Bài tập 2.28`).
        if self.in_exercises:
            ex = _parse_exercise_prompt(text)
            if ex is not None:
                star = "*" if ex.starred else ""
                self.exercises_count += 1
                if ex.prefix:
                    ex_id = self.alloc_id(f"{ex.prefix}-{ex.number}")
                    label_html = (
                        f"{html_lib.escape(ex.prefix)} "
                        f"{html_lib.escape(ex.number)}{star}{html_lib.escape(ex.punct)}"
                    )
                    if ex.body:
                        return (
                            f'<p class="exercise-prompt" id="{ex_id}">'
                            f'<span class="exercise-num">{label_html}</span> '
                            f"{self.render_inline(ex.body)}</p>"
                        )
                    return (
                        f'<p class="exercise-prompt" id="{ex_id}">'
                        f'<span class="exercise-num">{label_html}</span></p>'
                    )
                ex_id = self.alloc_id(f"bai-tap-{ex.number}")
                label_html = f"{html_lib.escape(ex.number)}{star}{html_lib.escape(ex.punct)}"
                return (
                    f'<p class="exercise-prompt" id="{ex_id}">'
                    f'<span class="exercise-num">{label_html}</span> '
                    f"{self.render_inline(ex.body)}</p>"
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


def _format_chapter_labels(chapter: Any) -> Optional[tuple[str, str]]:
    """Return ``(pill_inner_html, toc_heading_label)`` for ``chapter`` metadata, or ``None``.

    Labels appendix letters/identifiers (``'A'``, ``'B'``, ``'eC'``, ``'Phụ lục B'``,
    ``'Appendix C'``) as ``Phụ lục <X>`` / ``Mục lục Phụ lục <X>`` instead of ``Chương <X>``.
    """
    if chapter is None or isinstance(chapter, bool):
        return None
    raw = str(chapter).strip()
    if not raw:
        return None
    m_pref = re.fullmatch(r"(?:Phụ\s*lục|Appendix)\s+([A-Za-z0-9]+)", raw, flags=re.IGNORECASE)
    if m_pref:
        app_id = m_pref.group(1)
        return (
            f"<strong>Phụ lục {html_lib.escape(app_id)}</strong>",
            f"Mục lục Phụ lục {app_id}",
        )
    if re.fullmatch(r"e?[A-Za-z]", raw):
        app_id = raw[0] + raw[1].upper() if len(raw) == 2 else raw.upper()
        return (
            f"<strong>Phụ lục {html_lib.escape(app_id)}</strong>",
            f"Mục lục Phụ lục {app_id}",
        )
    return (
        f"<strong>Chương:</strong> {html_lib.escape(raw)}",
        f"Mục lục Chương {raw}",
    )


def build_html(
    md_path: Path | str,
    out_path: Path | str | None = None,
    opts: HtmlBuildOptions | None = None,
) -> HtmlBuildResult:
    """Compile a Markdown file into a standalone offline static MathML HTML reader."""
    options = opts or HtmlBuildOptions()
    src_path = nfc_path(md_path).resolve()
    dst_path = nfc_path(out_path).resolve() if out_path is not None else src_path.with_suffix(".html")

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
    chapter_labels = _format_chapter_labels(chapter)
    if chapter_labels is not None:
        meta_pills.append(
            f'            <span class="meta-pill">{chapter_labels[0]}</span>'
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
    toc_heading_label = chapter_labels[1] if chapter_labels is not None else "Mục lục"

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
