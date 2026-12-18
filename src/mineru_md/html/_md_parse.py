"""Shared Markdown parsing helpers for Stage 4 HTML builder and Verification Gates.

Centralizes GFM table row splitting, image markdown parsing, figure/table
caption parsing (italic, bold, plain, including ``e``-prefix and appendix
numbering), sub-label parsing, and exercise heading/prompt detection so
``html.builder``, ``verify.md_gate``, and ``verify.html_gate`` never diverge.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote, unquote

# Technical measurement units after a number (e.g., `### 3.3 V Power Supply`, `1.8 nm`)
UNIT_AFTER_NUM_RE = re.compile(
    r"^\s*(?:V|mV|kV|A|mA|uA|µA|nA|pA|W|mW|uW|µW|Hz|kHz|MHz|GHz|THz|"
    r"nm|um|µm|mm|cm|m|ps|ns|us|µs|ms|s|fF|pF|nF|uF|µF|Ohm|kOhm|MOhm|Ω|kΩ|MΩ|%)\b",
)

# Numbering pattern for figures, tables, examples, and sections:
# supports numeric (1.1, 10.2.3), appendix (A.1, C.2), and e-prefix (e9.1, eA.1, eC.1).
DOC_NUM_PAT = r"e?(?:[A-Z]|\d+)(?:\.\d+)+"

# Caption number pattern (also allows single number like `Hình 1`, hyphen `8-1`, or suffix `8.1a`)
CAPTION_NUM_PAT = r"e?(?:[A-Z][.\-]\d+|\d+)(?:[.\-]\d+)*[a-z]?"

# Prose reference verbs that indicate a normal sentence mentioning a figure/table
# rather than a figure/table caption (only applied when no `:` follows the number).
_PROSE_REF_VERB_RE = re.compile(
    r"^(?:\([a-z]\)\s+)?(?:đã\s+|và\s+(?:e?[A-Z][.\-]|e)?\d|"
    r"trình\s+bày|cho\s+thấy|minh\s+họa|mô\s+tả|hiển\s+thị|chỉ\s+ra|"
    r"liệt\s+kê|biểu\s+diễn|so\s+sánh|cho\s+biết|nêu\s+rõ|tổng\s+hợp|"
    r"tóm\s+tắt|thêm\b|sửa\s+đổi|xem\b|"
    r"cung\s+cấp|đưa\s+ra|xem\s+xét|là\b|có\b|được\b|"
    r"shows?\b|illustrates?\b|depicts?\b|presents?\b|describes?\b|"
    r"lists?\b|compares?\b|summarizes?\b|gives?\b|provides?\b|"
    r"adds?\b|modifies?\b|see\b|"
    r"is\b|are\b|was\b|were\b|has\b|have\b)",
    flags=re.IGNORECASE,
)

# Optional leading section number before a heading title (`4.9 `, `C.9 `, `e9.5 `, `4 . 9 `)
_LEADING_SEC_NUM_RE = re.compile(
    r"^(?:e?(?:[A-Z]|\d+)(?:[ \t]*\.[ \t]*\d+)*\.?)\s+"
)


def slugify_vi(text: str) -> str:
    """Create a URL/HTML-safe ASCII slug from Vietnamese/Unicode text."""
    s = re.sub(r"<[^>]+>", "", text)
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-") or "section"


# ---------------------------------------------------------------------------
# Image Markdown Parsing
# ---------------------------------------------------------------------------


def normalize_img_src(src: str) -> str:
    """Normalize local image paths (Windows backslashes -> ``/``) and URI-encode unsafe chars."""
    s = src.strip()
    if not s or re.match(r"^(?:https?://|data:|//)", s, flags=re.IGNORECASE):
        return s
    s = s.replace("\\", "/")
    decoded = unquote(s)
    return quote(decoded, safe="/:@!$&'()*+,;=-._~")


def split_img_alt_width(raw_alt: str) -> tuple[str, Optional[str]]:
    """Split Obsidian ``alt|WIDTH`` or ``alt\\|WIDTH`` into ``(clean_alt, width)``."""
    w_m = re.search(r"\\?\|(\d+)(?:x\d+)?\s*$", raw_alt)
    if w_m:
        width = w_m.group(1)
        clean_alt = raw_alt[: w_m.start()].strip()
    else:
        width = None
        clean_alt = raw_alt.replace(r"\|", "|").strip()
    return clean_alt, width


def parse_img_markdown_at(
    text: str,
    pos: int,
    *,
    normalize_src: bool = True,
) -> Optional[tuple[str, Optional[str], str, int]]:
    """Parse ``![alt|WIDTH](src)`` or ``![alt](<src with spaces>)`` starting at ``pos``.

    Returns ``(clean_alt, width, src, end_pos)`` or ``None``.
    Ignores Obsidian wikilinks ``![[...]]``.
    """
    n = len(text)
    if pos + 4 > n or text[pos : pos + 2] != "![":
        return None
    if pos + 2 < n and text[pos + 2] == "[":
        return None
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
        title_m = re.match(r"^(.*?)\s+(?:\"[^\"]*\"|'[^']*')\s*$", inner)
        raw_src = title_m.group(1).strip() if title_m else inner
        end_pos = k + 1

    if not raw_src:
        return None
    clean_alt, width = split_img_alt_width(raw_alt)
    final_src = normalize_img_src(raw_src) if normalize_src else raw_src
    return clean_alt, width, final_src, end_pos


def parse_img_markdown(token: str) -> Optional[tuple[str, Optional[str], str]]:
    """Parse standalone ``![alt|WIDTH](src)`` -> ``(clean_alt, width, normalized_src)``."""
    s = token.strip()
    parsed = parse_img_markdown_at(s, 0, normalize_src=True)
    if parsed is None or parsed[3] != len(s):
        return None
    return parsed[0], parsed[1], parsed[2]


def extract_md_image_srcs(line: str) -> list[str]:
    """Extract all raw Markdown image destinations on ``line`` (ignoring ``![[...]]``)."""
    srcs: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        if line[i : i + 2] == "![":
            parsed = parse_img_markdown_at(line, i, normalize_src=False)
            if parsed is not None:
                srcs.append(parsed[2])
                i = parsed[3]
                continue
        i += 1
    return srcs


# ---------------------------------------------------------------------------
# GFM Table Row & Separator Parsing
# ---------------------------------------------------------------------------


def split_gfm_row(line: str) -> list[str]:
    """Split a GFM table row on unescaped ``|`` outside inline code and math (``$`` / ``$$``)."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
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
    code_ticks = 0
    math_dollars = 0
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


def is_gfm_separator(line: str) -> Optional[list[str]]:
    """Return list of column alignments (``default``/``left``/``center``/``right``) if separator row."""
    if "|" not in line:
        return None
    cells = split_gfm_row(line)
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
        elif c.startswith(":"):
            aligns.append("left")
        else:
            aligns.append("default")
    return aligns


# ---------------------------------------------------------------------------
# Figure / Table Captions & Sub-labels
# ---------------------------------------------------------------------------

_RE_FIG_CAPTION_ITALIC = re.compile(
    rf"^\*(Hình|HÌNH|Figure|Fig\.?)\s+({CAPTION_NUM_PAT})\s*(:|\.(?!\d))?\s*(.*?)\*\s*$"
)
_RE_FIG_CAPTION_BOLD_WRAP = re.compile(
    rf"^\*\*\*?(Hình|HÌNH|Figure|Fig\.?)\s+({CAPTION_NUM_PAT})\s*(:|\.(?!\d))?\s*(.*?)\*\*\*?\s*$"
)
_RE_FIG_CAPTION_BOLD_LEAD = re.compile(
    rf"^\*\*\*?(Hình|HÌNH|Figure|Fig\.?)\s+({CAPTION_NUM_PAT})\s*(:|\.(?!\d))?\*\*\*?\s*(:|\.(?!\d))?\s*(.*)$"
)
_RE_FIG_CAPTION_PLAIN = re.compile(
    rf"^(Hình|HÌNH|Figure|Fig\.?)\s+({CAPTION_NUM_PAT})(?:\s*(:|\.(?!\d))\s*(.*)|\s+(.*))?$"
)

_RE_TABLE_CAPTION_BOLD_LEAD = re.compile(
    rf"^\*\*(Bảng|BẢNG|Table)\s+({CAPTION_NUM_PAT})\s*(:|\.(?!\d))?\*\*\s*(:|\.(?!\d))?\s*(.*)$"
)
_RE_TABLE_CAPTION_BOLD_WRAP = re.compile(
    rf"^\*\*(Bảng|BẢNG|Table)\s+({CAPTION_NUM_PAT})\s*(:|\.(?!\d))?\s*(.*?)\*\*\s*$"
)
_RE_TABLE_CAPTION_ITALIC = re.compile(
    rf"^\*(Bảng|BẢNG|Table)\s+({CAPTION_NUM_PAT})\s*(:|\.(?!\d))?\s*(.*?)\*\s*$"
)
_RE_TABLE_CAPTION_PLAIN = re.compile(
    rf"^(Bảng|BẢNG|Table)\s+({CAPTION_NUM_PAT})(?:\s*(:|\.(?!\d))\s*(.*)|\s+(.*))?$"
)


def _is_prose_reference(rest: str, has_colon: bool) -> bool:
    """Return True if ``rest`` looks like a prose reference sentence rather than a caption."""
    if not rest or has_colon:
        return False
    if _PROSE_REF_VERB_RE.match(rest):
        return True
    if len(rest) > 280 and ". " in rest:
        return True
    return False


def parse_figure_caption(line: str) -> Optional[tuple[str, str, str]]:
    """Match italic, bold, or plain ``Hình/Figure/Fig. X.y`` captions -> ``(kind, num, rest)``.

    Supports numeric (``8.3``), appendix (``A.2``, ``C.1``), and e-prefix (``e9.1``, ``eC.1``).
    Guards plain/uncolonized lines against full prose references like ``Hình e9.4 trình bày ...``.
    """
    s = line.strip()
    if not s:
        return None

    # 1. Italicized: *Hình 8.3: Dạng sóng* (never rejected by prose guard)
    if s.startswith("*") and not s.startswith("**"):
        m = _RE_FIG_CAPTION_ITALIC.match(s)
        if m:
            kind = "Hình" if m.group(1).lower().startswith("h") else m.group(1)
            return kind, m.group(2), m.group(4).strip()
        return None

    # 2. Bold / bold-italic lead or wrap: **Hình 8.3:** Dạng sóng | **Hình 8.3: Dạng sóng**
    if s.startswith("**"):
        m = _RE_FIG_CAPTION_BOLD_LEAD.match(s)
        if m:
            kind = "Hình" if m.group(1).lower().startswith("h") else m.group(1)
            has_colon = (m.group(3) == ":") or (m.group(4) == ":")
            rest = m.group(5).strip()
            if _is_prose_reference(rest, has_colon):
                return None
            return kind, m.group(2), rest
        m = _RE_FIG_CAPTION_BOLD_WRAP.match(s)
        if m:
            kind = "Hình" if m.group(1).lower().startswith("h") else m.group(1)
            return kind, m.group(2), m.group(4).strip()
        return None

    # 3. Plain caption: `Hình e9.1 Phần cứng hỗ trợ cho I/O ánh xạ bộ nhớ`
    m = _RE_FIG_CAPTION_PLAIN.match(s)
    if m:
        kind = "Hình" if m.group(1).lower().startswith("h") else m.group(1)
        num = m.group(2)
        punct = m.group(3) or ""
        rest = (m.group(4) if m.group(3) is not None else (m.group(5) or "")).strip()
        if _is_prose_reference(rest, has_colon=(punct == ":")):
            return None
        return kind, num, rest
    return None


def parse_table_caption(line: str) -> Optional[tuple[str, str, str]]:
    """Match bold, italic, or plain ``Bảng/Table X.y`` captions -> ``(kind, num, rest)``."""
    s = line.strip()
    if not s:
        return None

    if s.startswith("**"):
        m = _RE_TABLE_CAPTION_BOLD_LEAD.match(s)
        if m:
            kind = "Bảng" if m.group(1).lower().startswith("b") else m.group(1)
            has_colon = (m.group(3) == ":") or (m.group(4) == ":")
            rest = m.group(5).strip()
            if _is_prose_reference(rest, has_colon):
                return None
            return kind, m.group(2), rest
        m = _RE_TABLE_CAPTION_BOLD_WRAP.match(s)
        if m:
            kind = "Bảng" if m.group(1).lower().startswith("b") else m.group(1)
            return kind, m.group(2), m.group(4).strip()
        return None

    if s.startswith("*"):
        m = _RE_TABLE_CAPTION_ITALIC.match(s)
        if m:
            kind = "Bảng" if m.group(1).lower().startswith("b") else m.group(1)
            return kind, m.group(2), m.group(4).strip()
        return None

    m = _RE_TABLE_CAPTION_PLAIN.match(s)
    if m:
        kind = "Bảng" if m.group(1).lower().startswith("b") else m.group(1)
        num = m.group(2)
        punct = m.group(3) or ""
        rest = (m.group(4) if m.group(3) is not None else (m.group(5) or "")).strip()
        if _is_prose_reference(rest, has_colon=(punct == ":")):
            return None
        return kind, num, rest
    return None


def parse_sublabel_line(line: str) -> Optional[str]:
    """Match italicized (``*(a) Label*``) or short plain (``(a)``, ``(d)``, ``(a) Label``)
    figure sub-label lines, guarding against full prose sentences."""
    s = line.strip()
    if not s or parse_figure_caption(s) is not None:
        return None
    m_em = re.match(r"^\*\s*(\([a-z0-9]{1,2}\)(?:\s+[^*]+)?)\s*\*\s*$", s, flags=re.IGNORECASE)
    if m_em:
        return m_em.group(1).strip()
    m_plain = re.match(r"^(\([a-z0-9]{1,2}\))(?:\s+(.+))?$", s, flags=re.IGNORECASE)
    if m_plain:
        tag = m_plain.group(1)
        rest = (m_plain.group(2) or "").strip()
        if not rest:
            return tag
        if len(rest) <= 80 and ". " not in rest and not re.search(r"[.!?]$", rest):
            return f"{tag} {rest}"
    return None


# ---------------------------------------------------------------------------
# Exercise Section & Prompt Parsing (aligned across builder, md_gate, html_gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExercisePromptMatch:
    """Parsed exercise prompt inside an Exercises / Bài tập section."""

    prefix: Optional[str]  # e.g., "Bài tập", "Exercise", or None for numeric-only
    number: str            # e.g., "1.1", "A.1", "e9.1", "eC.1"
    starred: bool          # True for starred exercises like `1.1*` or `**1.1*.**`
    punct: str             # ".", ":", or ""
    body: str              # remaining prompt body (may be empty for standalone heading-like prompts)


_EX_PREFIXED_RE = re.compile(
    r"^(?P<bold>\*\*)?"
    r"(?P<prefix>Bài\s+tập|Câu\s+hỏi|Exercise|Problem)\s+"
    r"(?P<num>e?(?:[A-Z]|\d+)\.\d+)"
    r"(?P<star1>\\?\*)?(?P<punct1>[.:])?"
    r"(?(bold)\*\*)"
    r"(?P<star2>\\?\*)?(?P<punct2>[.:])?"
    r"(?:\s+(?P<body>.+))?$",
    flags=re.IGNORECASE | re.DOTALL,
)

_EX_NUMERIC_RE = re.compile(
    r"^(?P<bold>\*\*)?"
    r"(?P<num>e?(?:[A-Z]|\d+)\.\d+)"
    r"(?P<star1>\\?\*)?(?P<punct1>[.:])?"
    r"(?(bold)\*\*)"
    r"(?P<star2>\\?\*)?(?P<punct2>[.:])?"
    r"\s+(?P<body>\S.*)$",
    flags=re.DOTALL,
)


def is_exercise_heading(raw_title: str) -> bool:
    """Return True if a heading title starts an Exercises / Bài tập section.

    Handles both unnumbered (``Bài tập``, ``Exercises``, ``Problems``) and
    numbered section headings (``4.9 Bài tập``, ``C.9 Exercises``, ``9.5 Problems``).
    """
    cleaned = _LEADING_SEC_NUM_RE.sub("", raw_title.strip())
    norm = slugify_vi(cleaned)
    return norm in ("bai-tap", "exercises", "problems") or norm.startswith(
        ("bai-tap-", "exercises-", "problems-")
    )


def parse_exercise_prompt(text: str) -> Optional[ExercisePromptMatch]:
    """Parse an exercise prompt line/paragraph inside a Bài tập / Exercises section.

    Supports:
    - Prefixed bold/unbolded: ``**Bài tập 1.1** ...``, ``Bài tập 2.28 ...``,
      ``**Exercise e9.1*** ...``, ``**Câu hỏi A.2:** ...``, ``**Problem eC.1.** ...``
    - Numeric bold/unbolded: ``**8.1.** ...``, ``**1.1*.** ...``, ``**eC.1.** ...``,
      ``1.1* Solve ...``, ``10.1 First exercise.`` (guards unbolded lines against
      technical measurements like ``3.3 V power supply``).
    """
    s = text.strip()
    if not s:
        return None

    pm = _EX_PREFIXED_RE.match(s)
    if pm:
        prefix = re.sub(r"\s+", " ", pm.group("prefix").strip())
        num = pm.group("num")
        starred = bool(pm.group("star1") or pm.group("star2"))
        punct = pm.group("punct1") or pm.group("punct2") or ""
        body = (pm.group("body") or "").strip()
        return ExercisePromptMatch(
            prefix=prefix,
            number=num,
            starred=starred,
            punct=punct,
            body=body,
        )

    nm = _EX_NUMERIC_RE.match(s)
    if nm:
        body = nm.group("body").strip()
        if not nm.group("bold") and UNIT_AFTER_NUM_RE.match(body):
            return None
        num = nm.group("num")
        starred = bool(nm.group("star1") or nm.group("star2"))
        punct = nm.group("punct1") or nm.group("punct2") or "."
        return ExercisePromptMatch(
            prefix=None,
            number=num,
            starred=starred,
            punct=punct,
            body=body,
        )

    return None
