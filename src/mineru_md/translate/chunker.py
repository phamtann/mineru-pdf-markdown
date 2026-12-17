"""Structure-aware Markdown chunker for LLM translation and formatting passes.

Guarantees chunks NEVER split inside:
- Fenced code blocks (``` or ~~~, including nested fences of longer delimiters)
- Multiline display math blocks ($$...$$)
- HTML <table>...</table> and <details>...</details> blocks
- Multi-line Obsidian callouts (> [!type] ... and contiguous > continuation lines)

Prefers splitting on Markdown heading boundaries, then blank lines, with a hard
safety cap at `2 * max_chars` outside protected blocks.
"""

from __future__ import annotations

import re
from typing import List, Optional

from mineru_md.logging_utils import log_warn

DEFAULT_MAX_CHARS = 20000
MIN_CHUNK_CHARS = 1200

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_CALLOUT_START_RE = re.compile(r"^\s{0,3}>\s*\[![A-Za-z0-9_-]+\][+-]?")
_BLOCKQUOTE_LINE_RE = re.compile(r"^\s{0,3}>")
_INLINE_CODE_RE = re.compile(r"`+[^`]*`+")
_UNESCAPED_DOLLAR2_RE = re.compile(r"(?<!\\)(?:\\\\)*\$\$")
_HTML_OPEN_RE = re.compile(r"<(?:table|details)(?=[\s>/])[^>]*>", re.IGNORECASE)
_HTML_CLOSE_RE = re.compile(r"</(?:table|details)\s*>", re.IGNORECASE)
_PIPE_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")


def _count_display_math_delimiters(line: str) -> int:
    """Count unescaped `$$` delimiters on a line, ignoring inline code spans."""
    without_inline_code = _INLINE_CODE_RE.sub("", line)
    return len(_UNESCAPED_DOLLAR2_RE.findall(without_inline_code))


def _html_depth_delta(line: str) -> int:
    """Return net opening minus closing count of HTML <table>/<details> tags."""
    opens = 0
    for m in _HTML_OPEN_RE.finditer(line):
        if not m.group(0).rstrip().endswith("/>"):
            opens += 1
    closes = len(_HTML_CLOSE_RE.findall(line))
    return opens - closes


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip()
    if len(line) - len(stripped) > 3:
        return False
    if not stripped.startswith(fence_char * fence_len):
        return False
    rest = stripped.lstrip(fence_char)
    return rest.strip() == ""


def _has_closing_fence(lines: List[str], start_idx: int, fence_char: str, fence_len: int) -> bool:
    for j in range(start_idx + 1, len(lines)):
        if _is_closing_fence(lines[j], fence_char, fence_len):
            return True
    return False


def _has_closing_display_math(lines: List[str], start_idx: int) -> bool:
    in_f = False
    f_ch = ""
    f_len = 0
    for j in range(start_idx + 1, len(lines)):
        ln = lines[j]
        if in_f:
            if _is_closing_fence(ln, f_ch, f_len):
                in_f = False
            continue
        m = _FENCE_OPEN_RE.match(ln)
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            in_f = True
            f_ch = m.group(1)[0]
            f_len = len(m.group(1))
            continue
        if _count_display_math_delimiters(ln) % 2 == 1:
            return True
    return False


def _has_closing_html_block(lines: List[str], start_idx: int, initial_depth: int) -> bool:
    depth = initial_depth
    in_f = False
    f_ch = ""
    f_len = 0
    for j in range(start_idx + 1, len(lines)):
        ln = lines[j]
        if in_f:
            if _is_closing_fence(ln, f_ch, f_len):
                in_f = False
            continue
        m = _FENCE_OPEN_RE.match(ln)
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            in_f = True
            f_ch = m.group(1)[0]
            f_len = len(m.group(1))
            continue
        depth += _html_depth_delta(ln)
        if depth <= 0:
            return True
    return False


def split_markdown_chunks(
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    *,
    force_line_split: bool = False,
) -> List[str]:
    """Split Markdown into LLM-safe chunks without breaking protected blocks.

    Parameters
    ----------
    text:
        Input Markdown string.
    max_chars:
        Soft target maximum character count per chunk (default 20,000).
        Hard safety cap is `2 * max_chars` at the earliest safe boundary.
    force_line_split:
        When True (used as fallback during recursive splitting of dense text
        lacking blank lines), permits splitting on any safe line boundary once
        `cur_len >= max_chars`, while still strictly respecting all protected
        blocks.
    """
    if not text or not text.strip():
        return []

    target = max(1, int(max_chars))
    hard_cap = target * 2
    heading_soft_threshold = int(target * 0.8)

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    last_blank_idx: Optional[int] = None

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_math = False
    html_depth = 0
    in_callout = False

    def can_break() -> bool:
        return (not in_fence) and (not in_math) and (html_depth <= 0) and (not in_callout)

    def flush_all() -> None:
        nonlocal cur, cur_len, last_blank_idx
        joined = "\n".join(cur).strip("\n")
        if joined.strip():
            chunks.append(joined)
        cur = []
        cur_len = 0
        last_blank_idx = None

    def flush_up_to(idx: int) -> None:
        nonlocal cur, cur_len, last_blank_idx
        head = "\n".join(cur[:idx]).strip("\n")
        if head.strip():
            chunks.append(head)
        cur = cur[idx:]
        while cur and cur[0].strip() == "":
            cur.pop(0)
        cur_len = sum(len(x) + 1 for x in cur)
        last_blank_idx = None

    for line_idx, line in enumerate(lines):
        # An Obsidian callout ends as soon as a line no longer starts with '>'.
        if in_callout and not _BLOCKQUOTE_LINE_RE.match(line):
            in_callout = False

        # Prefer breaking right BEFORE a heading when we are close to or over target.
        if (
            can_break()
            and cur
            and _HEADING_RE.match(line)
            and cur_len >= heading_soft_threshold
        ):
            flush_all()

        # Update protected block states for the current line.
        if in_fence:
            if _is_closing_fence(line, fence_char, fence_len):
                in_fence = False
                fence_char = ""
                fence_len = 0
        elif in_callout:
            # All '>' lines remain protected inside the callout block.
            pass
        else:
            fence_match = _FENCE_OPEN_RE.match(line)
            if fence_match and not in_math:
                seq = fence_match.group(1)
                info = fence_match.group(2)
                # CommonMark: backtick fence info string cannot contain backticks.
                if not (seq[0] == "`" and "`" in info):
                    if _has_closing_fence(lines, line_idx, seq[0], len(seq)):
                        in_fence = True
                        fence_char = seq[0]
                        fence_len = len(seq)
                    else:
                        log_warn(
                            f"Chunker encountered unclosed code fence at line {line_idx + 1}; "
                            "allowing safe splits to avoid chunker lockup."
                        )

            if not in_fence:
                if not in_math and html_depth == 0 and _CALLOUT_START_RE.match(line):
                    in_callout = True
                else:
                    # Update HTML table/details depth independently of `in_math` so a line opening
                    # both `<table>` and `$$` (e.g. `<table><tr><td>$$`) never drops table protection.
                    delta_html = _html_depth_delta(line)
                    if delta_html != 0:
                        next_depth = max(0, html_depth + delta_html)
                        if html_depth == 0 and next_depth > 0:
                            if _has_closing_html_block(lines, line_idx, next_depth):
                                html_depth = next_depth
                            else:
                                log_warn(
                                    f"Chunker encountered unclosed HTML <table>/<details> at line {line_idx + 1}; "
                                    "allowing safe splits to avoid chunker lockup."
                                )
                        else:
                            html_depth = next_depth

                    if _count_display_math_delimiters(line) % 2 == 1:
                        if not in_math:
                            if _has_closing_display_math(lines, line_idx):
                                in_math = True
                            else:
                                log_warn(
                                    f"Chunker encountered unclosed display math '$$' at line {line_idx + 1}; "
                                    "allowing safe splits to avoid chunker lockup."
                                )
                        else:
                            in_math = False

        cur.append(line)
        cur_len += len(line) + 1

        next_line = lines[line_idx + 1] if line_idx + 1 < len(lines) else ""
        in_pipe_table_mid = bool(
            _PIPE_TABLE_ROW_RE.match(line) and _PIPE_TABLE_ROW_RE.match(next_line)
        )

        if can_break() and cur:
            is_blank = line.strip() == ""
            if is_blank:
                if cur_len >= target:
                    flush_all()
                else:
                    last_blank_idx = len(cur)
            elif force_line_split and cur_len >= target and not in_pipe_table_mid:
                if last_blank_idx is not None and 0 < last_blank_idx < len(cur):
                    flush_up_to(last_blank_idx)
                    if cur_len >= target:
                        flush_all()
                else:
                    flush_all()
            elif cur_len >= hard_cap:
                if last_blank_idx is not None and 0 < last_blank_idx < len(cur):
                    flush_up_to(last_blank_idx)
                    if cur_len >= hard_cap:
                        flush_all()
                elif not in_pipe_table_mid or cur_len >= hard_cap + target:
                    flush_all()

    if cur:
        flush_all()

    return chunks


def strip_outer_fence(text: str) -> str:
    """Remove an accidental outer Markdown code fence wrapping the entire LLM output.

    Verifies that the opening fence on line 0 is NEVER closed on any intermediate line
    before the final line (preventing corruption when a chunk starts with one code block
    and ends with a separate code block). For untagged bare fences (```), only strips
    when the inner content clearly looks like Markdown.
    """
    t = text.strip()
    lines = t.split("\n")
    if len(lines) < 2:
        return text
    m = re.match(r"^(`{3,})(\w*)\s*$", lines[0].strip())
    if not m:
        return text
    outer_seq = m.group(1)
    outer_len = len(outer_seq)
    lang = m.group(2).lower()
    if not _is_closing_fence(lines[-1], "`", outer_len):
        return text

    # Ensure the outer fence stays open through all inner lines (no premature closing fence).
    inner_lines = lines[1:-1]
    nested_char = ""
    nested_len = 0
    for ln in inner_lines:
        if nested_char:
            if _is_closing_fence(ln, nested_char, nested_len):
                nested_char = ""
                nested_len = 0
            continue
        if _is_closing_fence(ln, "`", outer_len):
            # Line 0's fence was closed early -> lines[0] and lines[-1] are distinct code blocks!
            return text
        fm = _FENCE_OPEN_RE.match(ln)
        if fm:
            seq = fm.group(1)
            info = fm.group(2)
            if not (seq[0] == "`" and "`" in info):
                # Only treat as a nested inner fence if its delimiter is shorter than outer
                # OR uses a different fence character (~) OR has a language info string.
                if seq[0] != "`" or len(seq) < outer_len or info.strip():
                    nested_char = seq[0]
                    nested_len = len(seq)
    if nested_char:
        return text

    inner = "\n".join(inner_lines)
    if lang in ("markdown", "md"):
        return inner.strip("\n")
    if lang == "" and re.search(
        r"(?m)^\s{0,3}#{1,6}\s|!\[[^\]]*\]\(|^\s*\|.*\|\s*$|^\s*>\s*\[!",
        inner,
    ):
        return inner.strip("\n")
    return text
