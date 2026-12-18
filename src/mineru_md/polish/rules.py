"""Deterministic Obsidian textbook polish rule engine.

Orchestrates all deterministic cleaning, structural normalization, callout
conversion, code fence repair, footnote normalization, exercise formatting,
table conversion, image/grid normalization, OCR math fixes, YAML frontmatter
injection, and floating-figure / section-continuity diagnostics.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .frontmatter import (
    FrontmatterOptions,
    _parse_frontmatter_raw,
    ensure_frontmatter,
)
from .images import build_multipart_figure_grids, normalize_images_and_captions
from .math_fix import escape_currency_dollars, fix_math_and_ocr
from .spans import SpanMasker
from .tables import _find_top_level_html_tables, convert_tables_in_markdown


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
# 1b. Deterministic Code Block Normalizer (OCR hygiene, dual-lang split, re-tag)
# --------------------------------------------------------------------------- #
_CODE_WS_RE = re.compile(r"[\u2009\u2002\u2003\u00a0]")
_RECLASSIFIABLE_LANGS = frozenset(
    {
        "",
        "txt",
        "text",
        "javascript",
        "js",
        "lisp",
        "matlab",
        "ini",
        "batch",
        "bat",
        "python",
        "py",
        "pickle",
        "verilog",
        "cpp",
        "c++",
    }
)
_HDL_LANGS = frozenset({"vhdl", "systemverilog", "verilog"})

_HORIZ_SV_VHDL_HDR_RE = re.compile(r"^[ \t]*SystemVerilog[ \t]{3,}VHDL[ \t]*$", re.IGNORECASE)
_TRAPPED_HDL_EXAMPLE_RE = re.compile(
    r"^[ \t]*(?:HDL\s+Example|Ví\s+dụ\s+HDL)\s+(?P<num>(?:e?[A-Za-z]\.\d+(?:\.\d+)*|e\d+(?:\.\d+)*|\d+(?:\.\d+)*))\s*:?[ \t]*(?P<title>.*?)?[ \t]*$",
    re.IGNORECASE,
)

_SINGLE_LANG_HEADER_RES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"^[ \t]*(?://[ \t]*)?SystemVerilog[ \t]*$", re.IGNORECASE), "systemverilog"),
    (re.compile(r"^[ \t]*(?:--[ \t]*)?VHDL[ \t]*$", re.IGNORECASE), "vhdl"),
    (re.compile(r"^[ \t]*(?://[ \t]*|#[ \t]*)?High-Level\s+Code[ \t]*$", re.IGNORECASE), "c"),
    (re.compile(r"^[ \t]*(?://[ \t]*|#[ \t]*)?RISC-V\s+Assembly\s+Code[ \t]*$", re.IGNORECASE), "riscv"),
]

# Language guards (avoid misclassifying genuine Python / JS / MATLAB / C++)
_REAL_PYTHON_RE = re.compile(
    r"(?m)(?:^\s*(?:def\s+\w+\s*\(|class\s+\w+\s*(?:\(|:)|from\s+\w[\w.]*\s+import\b|"
    r"import\s+\w[\w.]*|elif\s+|for\s+\w+\s+in\s+|print\s*\()|\bself\.\w+)"
)
_REAL_JS_RE = re.compile(
    r"(?:\b(?:function\s+\w*\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=|"
    r"console\.\w+\s*\(|document\.\w+|require\s*\(|export\s+(?:default|const|function)\b)|=>)"
)
_REAL_MATLAB_RE = re.compile(
    r"(?m)(?:^\s*function\s+[^\n]*=|^\s*%(?!\s*\w)|\b(?:linspace|meshgrid|subplot|xlabel|ylabel|fprintf|zeros|ones|eye)\s*\()"
)
_REAL_CPP_RE = re.compile(
    r"(?:\bstd::|\b(?:cout|cin|cerr|nullptr|namespace\s+\w+|template\s*<|class\s+\w+\s*\{)|"
    r"#include\s*<(?:iostream|vector|string|map|memory|algorithm)>)"
)

# Content-based scoring patterns
_VHDL_STRONG_RES = [
    re.compile(r"\blibrary\s+IEEE\b", re.IGNORECASE),
    re.compile(r"\bSTD_LOGIC(?:_VECTOR)?\b", re.IGNORECASE),
    re.compile(r"\bentity\s+\w+\s+is\b", re.IGNORECASE),
    re.compile(r"\barchitecture\s+\w+\s+of\s+\w+\s+is\b", re.IGNORECASE),
    re.compile(r"\bdownto\b", re.IGNORECASE),
    re.compile(r"\bport\s+map\s*\(", re.IGNORECASE),
    re.compile(r"\bend\s+process\s*;", re.IGNORECASE),
    re.compile(r"<=\s*[^;\n]+\bwhen\b[^;\n]+\belse\b", re.IGNORECASE),
    re.compile(r"\bwith\s+\w+\s+select\b", re.IGNORECASE),
    re.compile(r"\b(?:rising|falling)_edge\s*\(", re.IGNORECASE),
    re.compile(r"(?im)^\s*signal\s+\w+\s*:"),
    re.compile(r"\b[A-Za-z_]\w*\s*<=\s*[^;\n]+\b(?:and|or|xor|nand|nor|xnor)\b[^;\n]*;", re.IGNORECASE),
    re.compile(r"\b[A-Za-z_]\w*\s*<=\s*\([^;\n]+=\s*[^;\n]+\)\s*;", re.IGNORECASE),
    re.compile(r"\b[A-Za-z_]\w*\s*<=\s*'[01xXzZ]'\s+when\b", re.IGNORECASE),
]
_SV_STRONG_RES = [
    re.compile(r"\balways_ff\b"),
    re.compile(r"\balways_comb\b"),
    re.compile(r"\balways_latch\b"),
    re.compile(r"\btypedef\s+enum\b"),
    re.compile(r"\b(?:input|output|inout)\s+logic\b"),
    re.compile(r"(?m)^\s*logic\s+(?:\[[^\]]+\]\s*)?[A-Za-z_]\w*"),
]
_VERILOG_SHARED_RES = [
    re.compile(r"\bmodule\s+\w+"),
    re.compile(r"\bendmodule\b"),
    re.compile(r"\bassign\s+[A-Za-z_{]"),
    re.compile(r"\balways\s*@"),
    re.compile(r"\b(?:input|output|inout)\s+(?:wire|reg|tri|logic)?\s*(?:\[[^\]]+\]\s*)?[A-Za-z_]"),
    re.compile(r"\d+'[bhdBHD][0-9a-fA-FxXzZ_]+"),
]
_RISCV_OPCODE_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[A-Za-z_.$]\w*:[ \t]*)?"
    r"(?:addi|add|sub|and|andi|or|ori|xor|xori|slt|slti|sltu|sltiu|"
    r"sll|slli|srl|srli|sra|srai|lw|lh|lb|lhu|lbu|ld|sw|sh|sb|sd|"
    r"beq|bne|blt|bge|bltu|bgeu|jal|jalr|lui|auipc|mv|li|la|jr|j|ret|"
    r"nop|ecall|mul|div|rem|flw|fsw|fadd\.s|fsub\.s)\b"
)
_RISCV_REG_RE = re.compile(
    r"\b(?:x(?:[0-9]|[12][0-9]|3[01])|zero|ra|sp|gp|tp|t[0-6]|s(?:[0-9]|1[01])|a[0-7]|ft\d+|fa\d+|fs\d+)\b"
)
_C_STRONG_RES = [
    re.compile(r"(?m)^\s*#include\s*[<\"][^>\"]+[>\"]"),
    re.compile(r"(?m)^\s*#define\s+\w+"),
    re.compile(r"\bint\s+main\s*\("),
    re.compile(r"\bu?int(?:8|16|32|64)_t\b"),
    re.compile(r"\b(?:printf|scanf|fprintf|sprintf|malloc|calloc|free|sizeof)\s*\("),
    re.compile(r"\btypedef\s+struct\b"),
    re.compile(r"\bvolatile\s+(?:u?int\d*_t|unsigned|int|char|void)\b"),
    re.compile(r"(?m)^\s*(?:void|int|unsigned|char|float|double|struct\s+\w+)\s+\w+\s*\([^;]*\)\s*\{"),
]
_C_MOD_RES = [
    re.compile(r"\bstruct\s+\w+"),
    re.compile(r"\breturn\s+[^;]+;"),
    re.compile(r"->\s*[A-Za-z_]"),
    re.compile(r"\b(?:int|char|float|double|unsigned)\s+\w+\s*(?:[=;\[\],)])"),
]
_BASH_CMD_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:\$[ \t]*)?(?:gcc|clang|riscv\S*gcc|objdump|riscv\S*objdump|make|chmod|\./\w+)\b"
)


def _collapse_spaced_operators(line: str) -> str:
    """Collapse OCR-spaced comparison/assignment operators (`= =`, `! =`, `< =`) outside string literals."""
    if not any(op in line for op in ("= =", "! =", "< =", "=\t=", "!\t=", "<\t=")):
        return line

    out: List[str] = []
    i = 0
    n = len(line)
    quote: Optional[str] = None
    while i < n:
        ch = line[i]
        if quote is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(line[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            # In Verilog/SV, `4'b0` uses `'` as a sized-literal tick, not a string quote!
            if ch == "'" and i > 0 and line[i - 1].isdigit():
                out.append(ch)
                i += 1
                continue
            quote = ch
            out.append(ch)
            i += 1
            continue
        # Outside strings: collapse `= =`, `! =`, `< =`
        if ch in ("=", "!", "<"):
            prev_ch = out[-1] if out else ""
            j = i + 1
            while j < n and line[j] in (" ", "\t"):
                j += 1
            if j > i + 1 and j < n and line[j] == "=":
                next_after = line[j + 1] if j + 1 < n else ""
                if (
                    (ch == "=" and prev_ch not in ("=", "!", "<", ">") and next_after != "=")
                    or (ch == "!" and next_after != "=")
                    or (ch == "<" and prev_ch != "<" and next_after != "=")
                ):
                    out.append(ch + "=")
                    i = j + 1
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def _clean_code_ocr_lines(code_lines: List[str], lang: str) -> Tuple[List[str], int]:
    """Apply deterministic OCR hygiene to lines inside a fenced code block."""
    lang_l = lang.strip().lower()
    is_hdl = lang_l in _HDL_LANGS
    is_vhdl = lang_l == "vhdl"
    cleaned: List[str] = []
    fixes = 0

    for raw_line in code_lines:
        line = _CODE_WS_RE.sub(" ", raw_line)
        if is_hdl:
            # Normalize double en-dash / em-dash (`––`, `——`) -> `--`
            line = line.replace("\u2013\u2013", "--").replace("\u2014\u2014", "--")
            if is_vhdl:
                # Leading en-dash/em-dash comment (`   – comment` -> `   -- comment`)
                line = re.sub(r"^([ \t]*)[\u2013\u2014]([ \t])", r"\1--\2", line)
                # Trailing comment after semicolon or wide spacing (`; – comment` -> `; -- comment`)
                line = re.sub(r"(;[ \t]*)[\u2013\u2014]([ \t])", r"\1--\2", line)
                line = re.sub(r"([ \t]{2,})[\u2013\u2014]([ \t])", r"\1--\2", line)
            # Subtraction en-dash/minus sign (`[width–1:0]`, `(width–1 downto 0)`, `N–1`, `a – b`)
            line = re.sub(
                r"(?<=[A-Za-z0-9_)\]])([ \t]*)[\u2013\u2212]([ \t]*)(?=[A-Za-z0-9_(])",
                r"\1-\2",
                line,
            )
        line = _collapse_spaced_operators(line)
        if line != raw_line:
            fixes += 1
        cleaned.append(line)

    return cleaned, fixes


def _match_single_lang_header(line: str) -> str:
    """Return canonical language if `line` is a standalone redundant language header, else `""`."""
    for pat, lang in _SINGLE_LANG_HEADER_RES:
        if pat.match(line):
            return lang
    return ""


def _classify_code_language(code_lines: List[str], current_lang: str, header_hint: str = "") -> str:
    """Deterministically re-classify untrusted/wrong MinerU fence tags based on code content."""
    cur = current_lang.strip().lower()
    sample = "\n".join(code_lines)
    if not sample.strip():
        return current_lang

    if header_hint:
        # If header explicitly said `SystemVerilog` / `VHDL` / `RISC-V Assembly Code`, trust it
        # unless it was `High-Level Code` which we still verify isn't HDL/RISC-V.
        if header_hint in ("systemverilog", "vhdl", "riscv"):
            return header_hint
        if header_hint == "c" and cur in _RECLASSIFIABLE_LANGS:
            return "c"

    if cur not in _RECLASSIFIABLE_LANGS:
        return current_lang

    # Protect genuine Python, JavaScript, MATLAB, and C++ code
    if cur in ("python", "py") and _REAL_PYTHON_RE.search(sample):
        return current_lang
    if cur in ("javascript", "js") and _REAL_JS_RE.search(sample):
        return current_lang
    if cur == "matlab" and _REAL_MATLAB_RE.search(sample):
        return current_lang
    if cur in ("cpp", "c++") and _REAL_CPP_RE.search(sample):
        return current_lang

    # Score VHDL
    vhdl_score = sum(3 for p in _VHDL_STRONG_RES if p.search(sample))
    if vhdl_score > 0:
        if re.search(r"\bprocess\s*\(", sample, re.IGNORECASE):
            vhdl_score += 1
        if re.search(r"(?im)^\s*end\s*;\s*$", sample):
            vhdl_score += 1

    # Score SystemVerilog vs Verilog
    sv_strong = sum(3 for p in _SV_STRONG_RES if p.search(sample))
    v_shared = sum(1 for p in _VERILOG_SHARED_RES if p.search(sample))
    if re.search(r"\blogic\b", sample) and (v_shared >= 1 or cur == "verilog"):
        sv_strong += 3
    sv_score = (sv_strong + v_shared) if sv_strong >= 3 else 0
    verilog_score = v_shared if (sv_strong == 0 and v_shared >= 2) else 0

    # Score RISC-V Assembly
    rv_ops = len(_RISCV_OPCODE_LINE_RE.findall(sample))
    rv_regs = len(_RISCV_REG_RE.findall(sample))
    riscv_score = 0
    if rv_ops >= 2 and rv_regs >= 1:
        riscv_score = rv_ops * 2 + min(rv_regs, 4)
    elif rv_ops == 1 and rv_regs >= 2 and cur in ("", "txt", "text", "ini", "matlab", "python", "py"):
        riscv_score = 4

    # Score C
    c_strong = sum(3 for p in _C_STRONG_RES if p.search(sample))
    c_mod = sum(1 for p in _C_MOD_RES if p.search(sample))
    c_score = (c_strong + c_mod) if (c_strong >= 3 or (c_mod >= 3 and ";" in sample)) else 0

    # Score Bash / shell commands
    bash_hits = len(_BASH_CMD_LINE_RE.findall(sample))
    bash_score = (bash_hits * 3) if (bash_hits >= 1 and vhdl_score == 0 and sv_score == 0 and c_score == 0 and riscv_score == 0) else 0

    # SPICE fallback for untagged/txt blocks
    if cur in ("", "txt", "text") and vhdl_score == 0 and sv_score == 0 and verilog_score == 0 and riscv_score == 0 and c_score == 0:
        inferred_spice = _infer_code_language(code_lines)
        if inferred_spice == "spice":
            return "spice"

    candidates = [
        ("vhdl", vhdl_score, 3),
        ("systemverilog", sv_score, 3),
        ("verilog", verilog_score, 2),
        ("riscv", riscv_score, 4),
        ("c", c_score, 3),
        ("bash", bash_score, 3),
    ]
    best_lang = ""
    best_score = 0
    for lang_name, score, min_thresh in candidates:
        if score >= min_thresh and score > best_score:
            best_lang = lang_name
            best_score = score

    return best_lang if best_lang else current_lang


def _trim_and_collapse_code_lines(lines: List[str]) -> List[str]:
    """Dedent, strip leading/trailing blank lines, and collapse runs of 2+ blank lines to 1."""
    stripped = [ln.rstrip() for ln in lines]
    while stripped and not stripped[0].strip():
        stripped.pop(0)
    while stripped and not stripped[-1].strip():
        stripped.pop()
    if not stripped:
        return []
    dedented = textwrap.dedent("\n".join(stripped)).split("\n")
    out: List[str] = []
    blank_run = 0
    for ln in dedented:
        if not ln.strip():
            blank_run += 1
            if blank_run <= 1:
                out.append("")
        else:
            blank_run = 0
            out.append(ln.rstrip())
    return out


_CODE_START_GUARD_RE = re.compile(
    r"^[ \t]*(?://|/\*|--|module\b|endmodule\b|entity\b|architecture\b|library\b|"
    r"use\b|assign\b|always(?:_ff|_comb|_latch)?\b|process\b|signal\b|component\b|"
    r"begin\b|end\b|input\b|output\b|inout\b|logic\b|wire\b|reg\b|parameter\b|"
    r"localparam\b|typedef\b|case\b|when\b|with\b|port\b)",
    re.IGNORECASE,
)


def _format_prose_paragraphs(lines: List[str]) -> List[str]:
    """Join soft-wrapped OCR prose lines into clean paragraphs, fixing `word-\\nnext` hyphens."""
    paragraphs: List[str] = []
    cur: List[str] = []

    def _flush() -> None:
        if not cur:
            return
        joined = ""
        for piece in cur:
            p = piece.strip()
            if not p:
                continue
            if not joined:
                joined = p
            elif joined.endswith("-") and len(joined) >= 2 and joined[-2].isalpha() and p[0].islower():
                joined = joined[:-1] + p
            else:
                joined = f"{joined} {p}"
        if joined:
            paragraphs.append(joined)
        cur.clear()

    for ln in lines:
        if not ln.strip():
            _flush()
            continue
        # Indented first line (>= 3 spaces) signals a new textbook paragraph
        if cur and re.match(r"^[ \t]{3,}\S", ln) and cur[-1].rstrip().endswith((".", "!", "?", ")")):
            _flush()
        cur.append(ln)
    _flush()
    return paragraphs


def _separate_trailing_prose(code_lines: List[str], lang: str) -> Tuple[List[str], List[str]]:
    """Separate obvious trailing non-code English prose after the final `endmodule` / `end;`."""
    if not code_lines:
        return code_lines, []

    end_idx = -1
    if lang == "systemverilog":
        for idx, ln in enumerate(code_lines):
            if re.match(r"^[ \t]*endmodule\b", ln):
                end_idx = idx
    elif lang == "vhdl":
        for idx, ln in enumerate(code_lines):
            s = ln.strip().lower()
            if re.match(r"^end(?:\s+(?:architecture|[a-z_]\w*))?\s*;$", s) and not re.match(
                r"^end\s+(?:if|case|process|component|loop|generate|record|function|procedure)\s*;$",
                s,
            ):
                end_idx = idx

    if end_idx == -1 or end_idx >= len(code_lines) - 1:
        return code_lines, []

    tail_raw = code_lines[end_idx + 1 :]
    nonblank_tail = [ln for ln in tail_raw if ln.strip()]
    if not nonblank_tail:
        return code_lines[: end_idx + 1], []

    # Guard: NEVER extract if any line in tail looks like HDL code or comments
    if any(_CODE_START_GUARD_RE.match(ln) for ln in nonblank_tail):
        return code_lines, []
    if any(re.search(r"<=|:=|=>|\bSTD_LOGIC\b|\bmodule\s+\w+", ln) for ln in nonblank_tail):
        return code_lines, []

    joined_tail = " ".join(ln.strip() for ln in nonblank_tail)
    words = re.findall(r"[A-Za-zÀ-ỹ]{2,}", joined_tail)
    if len(words) < 6 or not re.search(r"[.,:]", joined_tail):
        return code_lines, []

    prose_paras = _format_prose_paragraphs(tail_raw)
    if not prose_paras:
        return code_lines, []

    kept_code = code_lines[: end_idx + 1]
    while kept_code and not kept_code[-1].strip():
        kept_code.pop()
    return kept_code, prose_paras


def _split_horizontal_sv_vhdl(
    body: List[str],
) -> Optional[Tuple[Optional[str], List[str], List[str], List[str]]]:
    """Split horizontally mashed 2-column `SystemVerilog   VHDL` fence into paired code blocks.

    Returns `(hoisted_heading, sv_lines, vhdl_lines, trailing_prose_paragraphs)` or `None`.
    """
    norm_body = [_CODE_WS_RE.sub(" ", ln) for ln in body]
    idx = 0
    n = len(norm_body)
    while idx < n and not norm_body[idx].strip():
        idx += 1
    if idx >= n:
        return None

    hoisted_heading: Optional[str] = None
    m_trapped = _TRAPPED_HDL_EXAMPLE_RE.match(norm_body[idx])
    if m_trapped:
        num = m_trapped.group("num")
        title = (m_trapped.group("title") or "").strip()
        hoisted_heading = f"#### Ví dụ HDL {num}: {title}" if title else f"#### Ví dụ HDL {num}"
        idx += 1
        while idx < n and not norm_body[idx].strip():
            idx += 1
        if idx >= n:
            return None

    if not _HORIZ_SV_VHDL_HDR_RE.match(norm_body[idx]):
        return None

    hdr_line = norm_body[idx]
    hdr_col = hdr_line.upper().index("VHDL")
    data_lines = norm_body[idx + 1 :]
    if not any(ln.strip() for ln in data_lines):
        return None

    # Refine column gutter `col_x` near `hdr_col` minimizing mid-word splits
    band_lo = max(10, hdr_col - 3)
    band_hi = hdr_col + 2
    best_col = hdr_col
    best_penalty = (10**9, 10**9)
    for c in range(band_lo, band_hi + 1):
        word_splits = 0
        nonspace_hits = 0
        for ln in data_lines:
            if len(ln) > c:
                if ln[c - 1] != " " and ln[c] != " ":
                    word_splits += 1
                if ln[c - 1] != " ":
                    nonspace_hits += 1
        penalty = (word_splits, nonspace_hits * 2 + abs(c - hdr_col))
        if penalty < best_penalty:
            best_penalty = penalty
            best_col = c

    col_x = best_col
    left_raw: List[str] = []
    right_raw: List[str] = []
    for ln in data_lines:
        if len(ln) <= col_x:
            left_raw.append(ln.rstrip())
            right_raw.append("")
            continue
        split_c = col_x
        # If `col_x` falls mid-word on this specific line, nudge up to ±3 chars to a whitespace boundary
        if ln[split_c - 1] != " " and ln[split_c] != " ":
            for delta in (1, -1, 2, -2, 3, -3):
                cand = split_c + delta
                if 1 <= cand < len(ln) and ln[cand - 1] == " ":
                    split_c = cand
                    break
        left_raw.append(ln[:split_c].rstrip())
        right_raw.append(ln[split_c:].rstrip())

    sv_lines = _trim_and_collapse_code_lines(left_raw)
    vhdl_lines = _trim_and_collapse_code_lines(right_raw)

    sv_lines, sv_prose = _separate_trailing_prose(sv_lines, "systemverilog")
    vhdl_lines, vhdl_prose = _separate_trailing_prose(vhdl_lines, "vhdl")

    sv_lines, _ = _clean_code_ocr_lines(sv_lines, "systemverilog")
    vhdl_lines, _ = _clean_code_ocr_lines(vhdl_lines, "vhdl")

    return hoisted_heading, sv_lines, vhdl_lines, sv_prose + vhdl_prose


def _split_vertical_dual_lang(body: List[str]) -> Optional[List[Tuple[str, List[str]]]]:
    """Split vertically stacked dual-language fences (`SystemVerilog`+`VHDL` or `High-Level Code`+`RISC-V Assembly Code`)."""
    norm_body = [_CODE_WS_RE.sub(" ", ln) for ln in body]
    n = len(norm_body)
    first_idx = 0
    while first_idx < n and not norm_body[first_idx].strip():
        first_idx += 1
    if first_idx >= n:
        return None

    lang1 = _match_single_lang_header(norm_body[first_idx])
    if not lang1:
        return None

    valid_pairs = {
        "systemverilog": "vhdl",
        "vhdl": "systemverilog",
        "c": "riscv",
        "riscv": "c",
    }
    expected_lang2 = valid_pairs.get(lang1)
    if not expected_lang2:
        return None

    second_idx = -1
    for k in range(first_idx + 1, n):
        if _match_single_lang_header(norm_body[k]) == expected_lang2:
            second_idx = k
            break
    if second_idx == -1:
        return None

    part1 = _trim_and_collapse_code_lines(norm_body[first_idx + 1 : second_idx])
    part2 = _trim_and_collapse_code_lines(norm_body[second_idx + 1 :])
    if not part1 or not part2:
        return None

    part1, _ = _clean_code_ocr_lines(part1, lang1)
    part2, _ = _clean_code_ocr_lines(part2, expected_lang2)
    return [(lang1, part1), (expected_lang2, part2)]


def normalize_code_blocks(text: str) -> Tuple[str, Dict[str, int], List[str]]:
    """Deterministically normalize fenced code blocks:
    - Split horizontally mashed 2-column `SystemVerilog   VHDL` fences (hoisting trapped `HDL Example`
      headings and separating trailing non-code English prose outside fences)
    - Split vertically stacked dual-language fences (`SystemVerilog`+`VHDL`, `High-Level Code`+`RISC-V Assembly Code`)
    - Strip redundant first-line language headers inside single-language fences
    - Re-classify untrusted/wrong MinerU language tags from code content
    - Apply OCR hygiene (`U+2009`/`U+00A0` -> space, `––`/`–` -> `--`/`-` in HDL, `= =`/`! =`/`< =` -> `==`/`!=`/`<=`)
    """
    lines = text.split("\n")
    out: List[str] = []
    stats: Dict[str, int] = {
        "code_blocks_split": 0,
        "code_langs_reclassified": 0,
        "code_headers_stripped": 0,
        "code_ocr_lines_cleaned": 0,
    }
    warnings: List[str] = []

    open_re = re.compile(r"^([ \t>]*)(`{3,}|~{3,})[ \t]*([^\n]*)$")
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
        if bq_count == 0 and len(prefix.expandtabs(4)) >= 4:
            out.append(lines[i])
            i += 1
            continue
        if ch == "`" and "`" in info_raw:
            out.append(lines[i])
            i += 1
            continue

        if bq_count == 0:
            close_re = re.compile(rf"^[ ]{{0,3}}{re.escape(ch)}{{{flen},}}[ \t]*$")
        else:
            close_re = re.compile(rf"^[ \t>]*{re.escape(ch)}{{{flen},}}[ \t]*$")

        body_raw: List[str] = []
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
            body_raw.append(lines[j])
            j += 1

        if not closed:
            out.append(lines[i])
            out.extend(body_raw)
            i = j
            continue

        # Strip blockquote prefix from body lines if inside a callout/blockquote
        if bq_count > 0:
            bq_strip = re.compile(rf"^(?:[ \t]*>){{{bq_count}}}[ \t]?")
            inner_body = [bq_strip.sub("", ln, count=1) for ln in body_raw]
            blank_sep = prefix.rstrip()
        else:
            inner_body = list(body_raw)
            blank_sep = ""

        def _emit_fence(lang_tag: str, f_lines: List[str]) -> None:
            out.append(f"{prefix}{fence}{lang_tag}")
            for fl in f_lines:
                if bq_count > 0:
                    out.append(f"{prefix}{fl}" if fl else blank_sep)
                else:
                    out.append(fl)
            out.append(f"{prefix}{fence}")

        # 1. Horizontally mashed 2-column `SystemVerilog   VHDL` fence
        horiz = _split_horizontal_sv_vhdl(inner_body)
        if horiz is not None:
            hoisted_heading, sv_lines, vhdl_lines, trailing_prose = horiz
            if hoisted_heading:
                out.append(f"{prefix}{hoisted_heading}" if bq_count > 0 else hoisted_heading)
                out.append(blank_sep)
            emitted_any = False
            if sv_lines:
                _emit_fence("systemverilog", sv_lines)
                emitted_any = True
            if vhdl_lines:
                if emitted_any:
                    out.append(blank_sep)
                _emit_fence("vhdl", vhdl_lines)
                emitted_any = True
            if trailing_prose:
                for para in trailing_prose:
                    out.append(blank_sep)
                    out.append(f"{prefix}{para}" if bq_count > 0 else para)
            stats["code_blocks_split"] += 1
            i = j + 1
            continue

        # 2. Vertically stacked dual-language fence (`SV+VHDL` or `High-Level Code + RISC-V Assembly Code`)
        vert = _split_vertical_dual_lang(inner_body)
        if vert is not None:
            for idx_p, (part_lang, part_lines) in enumerate(vert):
                if idx_p > 0:
                    out.append(blank_sep)
                _emit_fence(part_lang, part_lines)
            stats["code_blocks_split"] += 1
            i = j + 1
            continue

        # 3. Single-language fence: strip redundant first-line language header, re-classify, clean OCR
        work_body = list(inner_body)
        header_hint = ""
        first_nb = 0
        while first_nb < len(work_body) and not work_body[first_nb].strip():
            first_nb += 1
        if first_nb < len(work_body):
            hdr_lang = _match_single_lang_header(_CODE_WS_RE.sub(" ", work_body[first_nb]))
            has_more_code = any(ln.strip() for ln in work_body[first_nb + 1 :])
            if hdr_lang and has_more_code:
                header_hint = hdr_lang
                work_body = work_body[first_nb + 1 :]
                while work_body and not work_body[0].strip():
                    work_body.pop(0)
                stats["code_headers_stripped"] += 1

        new_info = _classify_code_language(work_body, info_raw, header_hint=header_hint)
        if new_info.lower() != info_raw.lower():
            stats["code_langs_reclassified"] += 1

        cleaned_body, ocr_fixes = _clean_code_ocr_lines(work_body, new_info)
        stats["code_ocr_lines_cleaned"] += ocr_fixes

        if (
            new_info != info_raw
            or cleaned_body != inner_body
        ):
            _emit_fence(new_info, cleaned_body)
        else:
            out.append(lines[i])
            out.extend(body_raw)
            out.append(lines[j])
        i = j + 1

    return "\n".join(out), stats, warnings


# --------------------------------------------------------------------------- #
# 2. HTML color / highlight / inline emphasis stripping
# --------------------------------------------------------------------------- #
_FONT_TAG_RE = re.compile(r"<font\b[^>]*>(.*?)</font>", re.IGNORECASE | re.DOTALL)
_SPAN_STYLE_RE = re.compile(
    r'<span\b[^>]*\bstyle\s*=\s*["\'][^"\']*(?:color|background|highlight)[^"\']*["\'][^>]*>(.*?)</span>',
    re.IGNORECASE | re.DOTALL,
)
_DOCVORTEX_FOOTNOTE_SPAN_RE = re.compile(
    r'<span\b[^>]*\bclass\s*=\s*["\'][^"\']*\bdocvortex-page-footnote\b[^"\']*["\'][^>]*>(.*?)</span>',
    re.IGNORECASE | re.DOTALL,
)
_MARK_TAG_RE = re.compile(r"<mark\b[^>]*>(.*?)</mark>", re.IGNORECASE | re.DOTALL)
_SMALL_TAG_RE = re.compile(r"<small\b[^>]*>(.*?)</small>", re.IGNORECASE | re.DOTALL)
_STRONG_TAG_RE = re.compile(r"<(?:strong|b)\b[^>]*>(.*?)</(?:strong|b)>", re.IGNORECASE | re.DOTALL)
_EM_TAG_RE = re.compile(r"<(?:em|i)\b[^>]*>(.*?)</(?:em|i)>", re.IGNORECASE | re.DOTALL)
_U_TAG_RE = re.compile(r"<u\b[^>]*>(.*?)</u>", re.IGNORECASE | re.DOTALL)
_PLAIN_SPAN_RE = re.compile(r"<span\b[^>]*>(.*?)</span>", re.IGNORECASE | re.DOTALL)
_RESIDUAL_DIV_TAG_RE = re.compile(r"</?div\b[^>]*>", re.IGNORECASE)
# MinerU inline emphasis+subscript combos that would break Markdown if naively converted
_MINERU_ITALIC_VAR_EM_SCRIPT_RE = re.compile(
    r"(?<!\*)\*([A-Za-z])\*<em\b[^>]*>\s*<(sub|sup)>([A-Za-z0-9,:+\-]+)</\2>\s*</em>",
    re.IGNORECASE,
)
_MINERU_BOLD_STRONG_SUB_RANGE_RE = re.compile(
    r"(\*{2,3})([A-Za-z][A-Za-z0-9_]*)\1<strong\b[^>]*>\s*<sub>([^<]+)</sub>\s*</strong>\*\*(:[0-9]+)\*\*",
    re.IGNORECASE,
)
_MINERU_BOLD_STRONG_SCRIPT_RE = re.compile(
    r"(\*{2,3})([A-Za-z][A-Za-z0-9_]*)\1<strong\b[^>]*>\s*<(sub|sup)>([^<]+)</\3>\s*</strong>",
    re.IGNORECASE,
)
_MINERU_ITALIC_EM_SCRIPT_RE = re.compile(
    r"(?<!\*)\*([A-Za-z][A-Za-z0-9_]*)\*<em\b[^>]*>\s*<(sub|sup)>([^<]+)</\2>\s*</em>",
    re.IGNORECASE,
)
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
# Obsidian `==highlight==` (not `===`, no leading/trailing spaces, never across GFM `|` or C/Verilog `==`)
_OBSIDIAN_HIGHLIGHT_RE = re.compile(
    r"(?<![A-Za-z0-9_=\)\]!<>~])==(?!=)(?!\s)([^=\n|]+?)(?<!\s)==(?![A-Za-z0-9_=(\[])"
)


def _mask_html_tables(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Temporarily replace top-level preserved HTML `<table>...</table>` blocks with sentinels."""
    spans = _find_top_level_html_tables(text)
    if not spans:
        return text, []
    saved: List[Tuple[str, str]] = []
    pieces: List[str] = []
    last = 0
    for start, end in spans:
        pieces.append(text[last:start])
        tok = f"\uE030HTMLTBL{len(saved):04d}\uE031"
        saved.append((tok, text[start:end]))
        pieces.append(tok)
        last = end
    pieces.append(text[last:])
    return "".join(pieces), saved


def _unmask_html_tables(text: str, saved: List[Tuple[str, str]]) -> str:
    work = text
    for tok, orig in reversed(saved):
        work = work.replace(tok, orig)
    return work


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


def _wrap_inline_md_emphasis(raw_inner: str, marker: str) -> str:
    """Wrap `raw_inner` in Markdown `*`/`**` while keeping edge whitespace outside markers."""
    lead_m = re.match(r"^[ \t]+", raw_inner)
    trail_m = re.search(r"[ \t]+$", raw_inner)
    lead = lead_m.group(0) if lead_m else ""
    trail = trail_m.group(0) if trail_m else ""
    core = raw_inner.strip()
    if not core:
        return lead or trail
    # Avoid double-wrapping or creating broken `****` when inner is purely `<sub>`/`<sup>`
    if re.fullmatch(r"<(sub|sup)>.*?</\1>", core, re.IGNORECASE | re.DOTALL):
        return f"{lead}{core}{trail}"
    return f"{lead}{marker}{core}{marker}{trail}"


def strip_html_colors_and_highlights(
    text: str,
    *,
    keep_footnote_small: bool = False,
) -> Tuple[str, int]:
    """Strip `<font>`, styled `<span>`, `<mark>`, MinerU `docvortex-algorithm` wrappers,
    inline `style="..."` attributes, `==...==` highlights, stray `U+2009` thin spaces, and
    inline `<strong>`/`<em>`/`<u>`/`<small>` HTML leaks outside code, math, and HTML tables."""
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
    work = _sub_loop(_DOCVORTEX_FOOTNOTE_SPAN_RE, work)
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

    # Protect preserved HTML `<table>...</table>` blocks, HTML `<code>`, and math spans
    # before normalizing `U+2009`, `<strong>`, `<em>`, `<u>`, `<small>`, and `==...==`.
    work_tbl_masked, saved_tables = _mask_html_tables(work)

    math_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_indented_code=False,
        mask_inline_code=False,
        mask_html_code=True,
        mask_display_math=True,
        mask_inline_math=True,
    )
    masked = math_masker.mask(work_tbl_masked)

    # Normalize stray U+2009 thin spaces cleanly to normal ASCII spaces
    if "\u2009" in masked:
        masked, n_thin = re.subn(r"\u2009+", " ", masked)
        count += n_thin

    # Handle MinerU emphasis+subscript combos cleanly before generic `<em>`/`<strong>` conversion
    def _repl_italic_var_script(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        var, tag, sub = m.group(1), m.group(2).lower(), m.group(3)
        op = "_" if tag == "sub" else "^"
        return f"${var}{op}{{{sub}}}$"

    masked = _MINERU_ITALIC_VAR_EM_SCRIPT_RE.sub(_repl_italic_var_script, masked)

    masked, n_br = _MINERU_BOLD_STRONG_SUB_RANGE_RE.subn(r"\1\2\1<sub>\3\4</sub>", masked)
    count += n_br
    masked, n_bs = _MINERU_BOLD_STRONG_SCRIPT_RE.subn(r"\1\2\1<\3>\4</\3>", masked)
    count += n_bs
    masked, n_is = _MINERU_ITALIC_EM_SCRIPT_RE.subn(r"*\1*<\2>\3</\2>", masked)
    count += n_is

    # Convert inline `<strong>...</strong>` -> `**...**`, `<em>...</em>` -> `*...*`, `<u>...</u>` -> inner text
    while True:
        new_m, n_s = _STRONG_TAG_RE.subn(lambda m: _wrap_inline_md_emphasis(m.group(1), "**"), masked)
        if n_s == 0:
            break
        count += n_s
        masked = new_m

    while True:
        new_m, n_e = _EM_TAG_RE.subn(lambda m: _wrap_inline_md_emphasis(m.group(1), "*"), masked)
        if n_e == 0:
            break
        count += n_e
        masked = new_m

    masked = _sub_loop(_U_TAG_RE, masked)
    masked = _sub_loop(_PLAIN_SPAN_RE, masked)
    masked, n_div = _RESIDUAL_DIV_TAG_RE.subn("", masked)
    count += n_div

    # Strip `<small>...</small>` immediately unless `normalize_footnotes` will extract page footnotes next
    if not keep_footnote_small:
        masked = _sub_loop(_SMALL_TAG_RE, masked)

    masked, n_hl = _OBSIDIAN_HIGHLIGHT_RE.subn(r"\1", masked)
    count += n_hl
    work_unmasked = math_masker.unmask(masked)
    work = _unmask_html_tables(work_unmasked, saved_tables)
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

_EXPLICIT_PAGE_NUM_RE = re.compile(
    r"^[ \t]*(?:(?:page|trang)\s+\d{1,4}|[-–—]\s*\d{1,4}\s*[-–—])[ \t]*$",
    re.IGNORECASE,
)
_BARE_PAGE_NUM_RE = re.compile(r"^[ \t]*(\d{2,4})[ \t]*$")

_RUNNING_HEADER_RE = re.compile(
    r"^[ \t]*(?:\d{1,4}[ \t]{2,}(?:Chương|Chapter)\s+\d+[^\n]{0,80}|"
    r"(?:Chương|Chapter)\s+\d+[^\n]{0,80}[ \t]{2,}\d{1,4}|"
    r"<!--\s*={3,}\s*Phần\s+\d+\s*={3,}\s*-->)[ \t]*$",
    re.IGNORECASE,
)


def strip_page_artifacts(text: str) -> Tuple[str, int]:
    """Remove blank-page notices, running headers/footers, and isolated page numbers.

    Protects standalone numbers in prose/examples (e.g., `42`, `2024`) while still
    removing explicit page markers (`Page 12`, `- 42 -`) and bare page numbers at
    structural page boundaries (after a blank-page notice/running header or before a heading).
    """
    # Protect display math blocks so standalone numbers inside `$$...$$` are never deleted
    math_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_indented_code=False,
        mask_inline_code=False,
        mask_html_code=False,
        mask_html_comments=False,
        mask_display_math=True,
    )
    masked = math_masker.mask(text)

    lines = masked.split("\n")
    n = len(lines)
    keep: List[str] = []
    removed = 0
    prev_nonblank_was_artifact = False

    def _next_nonblank_line(start: int) -> str:
        for k in range(start, n):
            s = lines[k].strip()
            if s:
                return s
        return ""

    def _prev_nonblank_kept() -> str:
        for prev_l in reversed(keep):
            s = prev_l.strip()
            if s:
                return s
        return ""

    for i, line in enumerate(lines):
        if _BLANK_PAGE_RE.match(line):
            removed += 1
            prev_nonblank_was_artifact = True
            continue
        if _RUNNING_HEADER_RE.match(line):
            removed += 1
            prev_nonblank_was_artifact = True
            continue
        if _EXPLICIT_PAGE_NUM_RE.match(line):
            prev_blank = (i == 0) or (not lines[i - 1].strip())
            next_blank = (i == n - 1) or (not lines[i + 1].strip())
            if prev_blank and next_blank:
                removed += 1
                prev_nonblank_was_artifact = True
                continue
        m_bare = _BARE_PAGE_NUM_RE.match(line)
        if m_bare:
            prev_blank = (i == 0) or (not lines[i - 1].strip())
            next_blank = (i == n - 1) or (not lines[i + 1].strip())
            if prev_blank and next_blank:
                val = int(m_bare.group(1))
                # Never delete 4-digit years (1900-2099)
                is_year = 1900 <= val <= 2099
                prev_nb = _prev_nonblank_kept()
                next_nb = _next_nonblank_line(i + 1)
                at_boundary = (
                    prev_nonblank_was_artifact
                    or not prev_nb
                    or not next_nb
                    or next_nb.startswith("#")
                )
                prev_introduces_value = bool(
                    prev_nb and re.search(r"[:=,;\(\[]\s*$", prev_nb)
                )
                if not is_year and at_boundary and not prev_introduces_value:
                    removed += 1
                    prev_nonblank_was_artifact = True
                    continue
        if line.strip():
            prev_nonblank_was_artifact = False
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
    r"^((?:e?[A-Z]|e?\d+)(?:[ \t]*\.[ \t]*\d+)+)(?:[ \t]*\.)?([ \t]+.+)$"
)
_NUM_SECTION_RE = re.compile(r"^((?:e?[A-Z]|e?\d+)(?:\.\d+)+)\.?\s+(.+)$")
_HEADING_UNIT_FALSE_POS_RE = re.compile(
    r"^(?:V|mV|kV|uV|µV|μV|nV|pV|A|mA|uA|µA|μA|nA|pA|W|mW|uW|µW|μW|nW|kW|MW|"
    r"Hz|kHz|MHz|GHz|THz|"
    r"bps|kbps|Mbps|Gbps|Tbps|B/s|KB/s|MB/s|GB/s|TB/s|KB|MB|GB|TB|KiB|MiB|GiB|TiB|"
    r"nm|um|µm|μm|mm|cm|m|km|ps|ns|us|µs|μs|ms|fs|s|"
    r"fF|pF|nF|uF|µF|μF|mF|F|fH|pH|nH|uH|µH|μH|mH|H|"
    r"fJ|pJ|nJ|uJ|µJ|μJ|mJ|J|"
    r"Ohm|kOhm|MOhm|Ω|kΩ|MΩ|dB|dBm|ppm|ppb|K|°C|°F|%)(?![A-Za-zÀ-ỹ])"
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
    r"^(?:tóm tắt(?:\s+và\s+.*)?|summary(?:\s+and\s+.*)?|"
    r"bài tập(?:\s+cuối\s+chương)?|exercises?|problems?)$",
    re.IGNORECASE,
)
_PITFALL_EXIT_HEADING_RE = re.compile(
    r"^(?:tài liệu tham khảo|references?|ghi chú lịch sử|historical perspective|"
    r"nghiên cứu điển hình|case stud(?:y|ies)|đọc thêm|further reading|"
    r"phụ lục|appendix)\b",
    re.IGNORECASE,
)
_EX_NUM_PAT = r"(?:e?[A-Za-z]\.\d+(?:\.\d+)*|e\d+(?:\.\d+)*|\d+(?:\.\d+)*)"
_EXAMPLE_HEADING_RE = re.compile(
    rf"^(?:ví dụ(?:\s+(?:hdl|mã(?:\s+c)?))?|(?:(?:hdl|code)\s+)?example)\s+{_EX_NUM_PAT}\b",
    re.IGNORECASE,
)
_CODE_EXAMPLE_HEADING_RE = re.compile(
    rf"^(?P<label>(?:Ví dụ\s+(?:HDL|mã(?:\s+C)?)|(?:HDL|Code)\s+Example))\s+"
    rf"(?P<num>{_EX_NUM_PAT})(?:\s*[:—-])?(?:[ \t]+(?P<title>.+?))?[ \t]*$",
    re.IGNORECASE,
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

        # Standardize `Ví dụ HDL X.Y` / `Ví dụ mã X.Y` headings as `#### Label X.Y: Title`
        # so they never pollute H2 TOC and pair cleanly with `.code-pair` blocks in HTML.
        m_code_ex = _CODE_EXAMPLE_HEADING_RE.match(title)
        if m_code_ex and len(hashes) in (2, 3, 4):
            lbl = re.sub(r"\s+", " ", m_code_ex.group("label").strip())
            ex_num = m_code_ex.group("num")
            ex_t = (m_code_ex.group("title") or "").strip()
            new_line = f"#### {lbl} {ex_num}: {ex_t}" if ex_t else f"#### {lbl} {ex_num}"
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
    rf"^#{{2,4}}[ \t]+((?:Ví dụ(?:\s+(?:HDL|mã(?:\s+C)?))?|(?:(?:HDL|Code)\s+)?Example)\s+{_EX_NUM_PAT}(?:[^\n]*))[ \t]*$",
    re.IGNORECASE,
)
_SOLUTION_START_RE = re.compile(
    r"^(?:"
    r"(?:\*{1,2})?(?:LỜI GIẢI|Lời giải|SOLUTION|Solution)(?:\*{1,2})?\s*:(?:\*{1,2})?"
    r"|\*{1,2}(?:LỜI GIẢI|Lời giải|SOLUTION|Solution)\*{1,2}(?:\s*:)?(?=\s|$)"
    r"|(?:LỜI GIẢI|SOLUTION)(?=\s*$)"
    r"|#{3,4}[ \t]+(?:LỜI GIẢI|Lời giải|SOLUTION|Solution)\s*:?"
    r")[ \t]*(.*)$"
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
_SMALL_PAGE_FOOTNOTE_LINE_RE = re.compile(
    r"^(?P<bq>(?:[ \t]*>[ \t]*)*)[ \t]*<small\b[^>]*>[ \t]*"
    r"(?:<span\b[^>]*>[ \t]*)?"
    r"(?:<sup\b[^>]*>[ \t]*(?P<num_sup>\d{1,2})[ \t]*</sup>[ \t\u2009]*|(?P<num_plain>\d{1,2})[ \t\u2009]+)"
    r"(?P<body>.+?)"
    r"[ \t]*(?:</span>[ \t]*)?</small>[ \t]*$",
    re.IGNORECASE,
)
# Preceding token indicating `<sup>n</sup>` is a mathematical/scientific exponent (NEVER a footnote!)
_SCIENTIFIC_EXP_BEFORE_RE = re.compile(
    r"(?:\d|[\)\]\}]|(?:^|[^A-Za-zÀ-ỹ])(?:cm|mm|nm|um|μm|µm|km|dm|m|s|Hz|kHz|MHz|GHz|THz|"
    r"C|V|I|R|A|L|W|F|H|J|K|N|P|T|a|b|d|e|f|g|h|i|j|k|n|p|q|r|t|u|v|w|x|y|z))$",
)
_REFERENCES_HEADING_RE = re.compile(
    r"^#{1,3}[ \t]+(?:tài liệu tham khảo|references?|bibliography|nguồn tham khảo|further reading|đọc thêm)\b",
    re.IGNORECASE,
)


def _has_inline_footnote_ref(lines: List[str], num: str, skip_idx: int) -> bool:
    """Return True if `num` has a genuine `[^num]` or non-exponent `<sup>num</sup>` ref elsewhere."""
    ref_md_pat = re.compile(rf"\[\^{re.escape(num)}\](?!:)")
    sup_pat = re.compile(rf"<sup\b[^>]*>\s*{re.escape(num)}\s*</sup>", re.IGNORECASE)
    for idx, ln in enumerate(lines):
        if idx == skip_idx:
            continue
        if ref_md_pat.search(ln):
            return True
        for sm in sup_pat.finditer(ln):
            before = ln[max(0, sm.start() - 12) : sm.start()]
            if not _SCIENTIFIC_EXP_BEFORE_RE.search(before):
                return True
    return False


def normalize_footnotes(text: str) -> Tuple[str, int]:
    """Preserve valid `[^n]` footnotes, extract MinerU `<small>` page footnotes anywhere
    in the document (moving matched defs to `[^n]: ...` at EOF and converting orphaned
    ones to `> *Ghi chú n:* ...`), and convert `<sup>n</sup>` to `[^n]` ONLY when
    `n` has a matching footnote definition AND is not a scientific/math exponent
    (such as `10<sup>6</sup>`, `m<sup>2</sup>`, `V<sup>2</sup>`, `I<sup>2</sup>R`, or `C<sup>2</sup>MOS`).

    Never silently deletes unmatched `<sup>` superscripts and never converts numbered
    bibliography items inside `## Tài liệu tham khảo` / `## References`.
    """
    work_tbl_masked, saved_tables = _mask_html_tables(text)
    math_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_indented_code=False,
        mask_inline_code=False,
        mask_html_code=False,
        mask_html_comments=False,
        mask_display_math=True,
        mask_inline_math=True,
    )
    masked = math_masker.mask(work_tbl_masked)
    lines = masked.split("\n")
    changes = 0

    # Track lines inside `## Tài liệu tham khảo` / `## References` sections
    in_references: List[bool] = []
    cur_in_ref = False
    for line in lines:
        if _REFERENCES_HEADING_RE.match(line):
            cur_in_ref = True
        elif re.match(r"^#{1,2}[ \t]+\S", line):
            cur_in_ref = False
        in_references.append(cur_in_ref)

    # Collect existing `[^n]: ...` definition numbers
    defined_nums: set[str] = set()
    for line in lines:
        m = _DEF_FOOTNOTE_RE.match(line)
        if m:
            defined_nums.add(m.group(1))

    # Extract MinerU `<small>` page footnotes ANYWHERE in the document!
    extracted_defs: List[Tuple[str, str]] = []
    removed_indices: set[int] = set()
    for idx, line in enumerate(lines):
        if in_references[idx]:
            continue
        ms = _SMALL_PAGE_FOOTNOTE_LINE_RE.match(line)
        if not ms:
            continue
        bq = ms.group("bq") or ""
        num = ms.group("num_sup") or ms.group("num_plain") or ""
        raw_body = ms.group("body") or ""
        body = re.sub(r"</?span\b[^>]*>", "", raw_body, flags=re.IGNORECASE)
        body = re.sub(r"\u2009+", " ", body).strip()
        if not body:
            removed_indices.add(idx)
            changes += 1
            continue
        # Check for genuine inline ref elsewhere in doc (outside this line)
        has_ref = _has_inline_footnote_ref(lines, num, skip_idx=idx)
        if not has_ref and saved_tables:
            tbl_lines = [orig for _, orig in saved_tables]
            has_ref = _has_inline_footnote_ref(tbl_lines, num, skip_idx=-1)
        if has_ref and num not in defined_nums:
            extracted_defs.append((num, body))
            defined_nums.add(num)
            removed_indices.add(idx)
            changes += 1
        else:
            lines[idx] = f"{bq}> *Ghi chú {num}:* {body}"
            changes += 1

    # Also detect loose footnote definitions near EOF (last 25 lines) like `^1 ...`
    tail_start = max(0, len(lines) - 25)
    for idx in range(tail_start, len(lines)):
        if idx in removed_indices or in_references[idx]:
            continue
        m = _LOOSE_DEF_RE.match(lines[idx])
        if m:
            num = m.group(1) or m.group(2)
            body = m.group(3).strip()
            # Only treat as footnote def if referenced via `<sup>num</sup>` or `[^num]` earlier
            # AND NOT inside a numbered references section
            if _has_inline_footnote_ref(lines, num, skip_idx=idx):
                lines[idx] = f"[^{num}]: {body}"
                defined_nums.add(num)
                changes += 1

    kept_lines = [ln for idx, ln in enumerate(lines) if idx not in removed_indices]
    work = "\n".join(kept_lines)
    if removed_indices:
        work = re.sub(r"\n{3,}", "\n\n", work)

    # Strip any leftover non-footnote `<small>...</small>` tags outside tables & math
    while True:
        new_work, n_sm = _SMALL_TAG_RE.subn(r"\1", work)
        if n_sm == 0:
            break
        work = new_work
        changes += n_sm

    # Append extracted `[^N]: ...` definitions cleanly at EOF
    if extracted_defs:
        work_r = work.rstrip("\n")
        last_line = work_r.rsplit("\n", 1)[-1] if work_r else ""
        joiner = "\n" if _DEF_FOOTNOTE_RE.match(last_line) else "\n\n"
        defs_block = "\n".join(f"[^{num}]: {body}" for num, body in extracted_defs)
        work = f"{work_r}{joiner}{defs_block}" if work_r else defs_block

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
    work = math_masker.unmask(work)
    return _unmask_html_tables(work, saved_tables), changes


# --------------------------------------------------------------------------- #
# 7. Summary & Exercises formatting
# --------------------------------------------------------------------------- #
_EXERCISE_SECTION_RE = re.compile(
    r"^##[ \t]+(?:Bài tập|Exercises?|Problems?)\b", re.IGNORECASE
)
_EXERCISE_PREFIX_WORDS = r"(?:Bài\s+tập|Câu\s+hỏi|Exercise|Problem)"
_EXERCISE_NUM_PAT = r"(?:e?[A-Z]|e?\d+)\.\d+"
_EXERCISE_PREFIXED_ITEM_RE = re.compile(
    rf"^({_EXERCISE_PREFIX_WORDS})[ \t]+({_EXERCISE_NUM_PAT})([.:])?(?:[ \t]+(.+))?$",
    re.IGNORECASE,
)
_EXERCISE_PREFIXED_BOLD_RE = re.compile(
    rf"^\*\*({_EXERCISE_PREFIX_WORDS})[ \t]+({_EXERCISE_NUM_PAT})([.:])?\*\*([.:])?(?:[ \t]+(.+))?$",
    re.IGNORECASE,
)
_EXERCISE_ITEM_RE = re.compile(rf"^({_EXERCISE_NUM_PAT})\.?[ \t]+(.+)$")
_EXERCISE_BOLD_ITEM_RE = re.compile(rf"^\*\*({_EXERCISE_NUM_PAT})\.?\*\*[ \t]+(.+)$")
_SUBITEM_RE = re.compile(r"^([a-zA-Z])\)[ \t]+(.+)$")
# Guard against continuation lines starting with a physical measurement like `3.3 V là ...` or `3.3 µm là ...`
_EXERCISE_UNIT_FALSE_POS_RE = re.compile(
    r"^(?:V|mV|kV|uV|µV|μV|nV|pV|A|mA|uA|µA|μA|nA|pA|Hz|kHz|MHz|GHz|THz|"
    r"bps|kbps|Mbps|Gbps|Tbps|KB|MB|GB|TB|dB|dBm|ppm|ppb|K|°C|°F|"
    r"ps|ns|us|µs|μs|ms|fs|s|nm|um|µm|μm|mm|cm|m|km|"
    r"W|mW|uW|µW|μW|nW|kW|MW|Ω|kΩ|MΩ|Ohm|kOhm|MOhm|"
    r"F|fF|pF|nF|uF|µF|μF|mF|H|fH|pH|nH|uH|µH|μH|mH|J|fJ|pJ|nJ|uJ|µJ|μJ|mJ|%)(?![A-Za-zÀ-ỹ])"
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

            # Sub-item: `a) Flip-flop` -> `- **a)** Flip-flop` (preserve original letter case like `A)`)
            m_sub = _SUBITEM_RE.match(stripped)
            if m_sub:
                letter, body = m_sub.group(1), m_sub.group(2).strip()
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


_FLOATING_FIG_NUM_RE = r"(?:e?[A-Za-z]\.\d+(?:\.\d+)*|e\d+(?:\.\d+)*|\d+(?:\.\d+)*)"
_FLOATING_CAP_ITALIC_RE = re.compile(
    rf"^\*(?:Hình|Figure|Fig\.?)\s+{_FLOATING_FIG_NUM_RE}", re.IGNORECASE
)
_FLOATING_CAP_CAPS_RE = re.compile(
    rf"^(?:HÌNH|FIGURE|FIG\.?)\s+{_FLOATING_FIG_NUM_RE}"
)
_FLOATING_TBL_CAP_RE = re.compile(
    rf"^\*\*Bảng\s+{_FLOATING_FIG_NUM_RE}", re.IGNORECASE
)


def detect_floating_figures(text: str) -> List[FloatingFigureWarning]:
    """Detect images/figure blocks that interrupt an incomplete sentence.

    Flags cases where the prose paragraph immediately before an image block ends
    without terminal punctuation AND the prose paragraph immediately after the
    figure/caption resumes with a lowercase letter, math `$`, or digit.
    Handles bold/italic lead-ins (`**Lưu ý:** ...`), callout/blockquote figures,
    list figures, and Appendix figure captions (`*Hình A.1*`, `*Hình e9.1*`, `*Hình eC.1*`).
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

    def _split_bq(ln: str) -> Tuple[int, str]:
        m = re.match(r"^((?:[ \t]*>[ \t]*)+)(.*)$", ln)
        if m:
            return m.group(1).count(">"), m.group(2).strip()
        return 0, ln.strip()

    def _is_non_prose_prev(s: str) -> bool:
        if not s:
            return True
        if s.startswith(("#", "|", "![", "$$", "<table", "[!")):
            return True
        if re.fullmatch(r"[-*_]{3,}", s):
            return True
        if _FLOATING_TBL_CAP_RE.match(s) or _FLOATING_CAP_ITALIC_RE.match(s) or _FLOATING_CAP_CAPS_RE.match(s):
            return True
        return False

    i = 0
    while i < n:
        bq_depth, s = _split_bq(lines[i])
        s_fig = re.sub(r"^(?:[-*+]|\d+[.)])[ \t]+", "", s)
        is_fig_start = s_fig.startswith("![") or (
            s_fig.startswith("| ![") and "|" in s_fig[3:]
        )
        if not is_fig_start:
            i += 1
            continue

        # Find previous non-blank line at the same blockquote depth
        prev_idx = i - 1
        while prev_idx >= 0:
            pbq, ps = _split_bq(lines[prev_idx])
            if pbq != bq_depth:
                prev_idx = -1
                break
            if ps:
                break
            prev_idx -= 1

        # Advance past contiguous figure block (grid rows + blank lines + `*Hình ...*` caption)
        fig_end = i + 1
        while fig_end < n:
            cbq, cur = _split_bq(lines[fig_end])
            if cbq != bq_depth:
                break
            cur_fig = re.sub(r"^(?:[-*+]|\d+[.)])[ \t]+", "", cur)
            if (
                not cur
                or cur_fig.startswith("![")
                or (
                    cur.startswith("|")
                    and ("![" in cur or ":---" in cur or re.match(r"^\|\s*\([a-zA-Z]\)", cur))
                )
                or _FLOATING_CAP_ITALIC_RE.match(cur)
                or _FLOATING_CAP_CAPS_RE.match(cur)
                or re.match(r"^\([a-zA-Z]\)$", cur)
            ):
                fig_end += 1
            else:
                break

        if prev_idx >= 0 and fig_end < n:
            _, prev_raw = _split_bq(lines[prev_idx])
            nbq, next_line = _split_bq(lines[fig_end])
            prev_line = re.sub(r"^(?:[-*+]|\d+[.)])[ \t]+", "", prev_raw)

            prev_is_prose = (
                nbq == bq_depth
                and not _is_non_prose_prev(prev_line)
                and len(prev_line) >= 12
            )
            next_is_prose = (
                nbq == bq_depth
                and bool(next_line)
                and not next_line.startswith(("#", "|", "![", "$$", "<table", "[!"))
            )

            if (
                prev_is_prose
                and next_is_prose
                and not _TERMINAL_PUNCT_RE.search(prev_line)
                and _LOWER_OR_MATH_START_RE.match(next_line)
            ):
                real_line_no = line_map[i] if i < len(line_map) else (i + 1)
                before_ex = masker.unmask(prev_line)[-60:]
                after_ex = masker.unmask(next_line)[:60]
                fig_line_unmasked = masker.unmask(s)
                msg = (
                    f"Potential floating figure interrupting sentence near line {real_line_no}: "
                    f"...{before_ex!r} -> {fig_line_unmasked[:50]!r} -> {after_ex!r}..."
                )
                findings.append(
                    FloatingFigureWarning(
                        line_number=real_line_no,
                        before_excerpt=before_ex,
                        figure_line=fig_line_unmasked,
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

    seen_l2: List[Tuple[str, int]] = []  # (ch_prefix, sec)
    seen_l3: Dict[Tuple[str, int], List[int]] = {}  # (ch_prefix, sec) -> [sub1, sub2, ...]

    for line in masked.split("\n"):
        m = _HEADING_LINE_RE.match(line)
        if not m:
            continue
        title = _normalize_spaced_section_prefix(m.group(2).strip())
        nm = _NUM_SECTION_RE.match(title)
        if not nm or _HEADING_UNIT_FALSE_POS_RE.match(nm.group(2).strip()):
            continue
        parts = nm.group(1).split(".")
        ch_prefix = parts[0]
        sub_nums = [int(p) for p in parts[1:]]
        if len(sub_nums) == 1:
            seen_l2.append((ch_prefix, sub_nums[0]))
        elif len(sub_nums) == 2:
            seen_l3.setdefault((ch_prefix, sub_nums[0]), []).append(sub_nums[1])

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

    # 1. Repair broken fenced code blocks & deterministically normalize code blocks BEFORE masking
    if opts.fix_code_fences:
        work, repaired, fence_warnings = repair_code_fences(work)
        stats["code_fences_repaired"] = repaired
        warnings.extend(fence_warnings)

        work, code_stats, code_warnings = normalize_code_blocks(work)
        stats.update(code_stats)
        warnings.extend(code_warnings)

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
        for k, v in tbl_res.stats.items():
            if k != "html_tables_preserved":
                stats[k] = v

    # 4. Protected-span pass for HTML colors, page artifacts, headings, callouts, footnotes, exercises
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(work)

    if opts.strip_html_colors:
        masked, n_colors = strip_html_colors_and_highlights(
            masked, keep_footnote_small=opts.fix_footnotes
        )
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
            top_nonblank = [ln for ln in masked_body.split("\n") if ln.strip()][:30]
            has_h1 = any(re.match(r"^#[ \t]+\S", ln) for ln in top_nonblank)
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
            prev_work = work
            work, meta = ensure_frontmatter(work, opts.frontmatter)
            stats["frontmatter_injected"] = 1 if work.rstrip("\n") != prev_work.rstrip("\n") else 0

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
