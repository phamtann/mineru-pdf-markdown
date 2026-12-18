"""Collision-free protected-span masking for deterministic Markdown transformations.

Masks YAML frontmatter, fenced code blocks (``` / ~~~), inline code (`...`),
and optionally display/inline math spans so regex-based polish passes never
corrupt code, YAML metadata, or protected regions.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple


# Matches YAML frontmatter strictly at the beginning of a document (supports UTF-8 BOM, CRLF, empty block).
_FRONTMATTER_RE = re.compile(
    r"\A\ufeff?---[ \t]*\r?\n(?:.*?\r?\n)?---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)

# MinerU split-part comment markers that `strip_page_artifacts` intentionally strips.
_MINERU_PART_COMMENT_RE = re.compile(
    r"^<!--\s*={3,}\s*Phần\s+\d+\s*={3,}\s*-->$",
    re.IGNORECASE,
)

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_CODE_RE = re.compile(r"<code\b[^>]*>.*?</code>", re.IGNORECASE | re.DOTALL)
_BQ_ONLY_PREFIX_RE = re.compile(r"^(?:[ \t]*>[ \t]*)+$")
_LIST_ITEM_PREFIX_RE = re.compile(r"^([ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]+)")
_SENTINEL_ONLY_LINE_RE = re.compile(r"^[ \t]*\uE000MNRSP[0-9A-F]+X\d{5}\uE001[ \t]*\r?$")


def is_escaped(text: str, pos: int) -> bool:
    """Return True iff `text[pos]` is preceded by an ODD number of backslashes."""
    bs = 0
    k = pos - 1
    while k >= 0 and text[k] == "\\":
        bs += 1
        k -= 1
    return (bs % 2) == 1


def iter_display_math_spans(text: str) -> List[Tuple[int, int]]:
    """Return `(start, end)` indices of all unescaped `$$...$$` display math blocks.

    Uses even/odd backslash counting so LaTeX line breaks right before closing
    `$$` (e.g. `a = b \\\\$$`) are properly recognized as closing delimiters.
    """
    spans: List[Tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n - 1:
        if text[i] == "$" and text[i + 1] == "$" and not is_escaped(text, i):
            j = i + 2
            found = -1
            while j < n - 1:
                if text[j] == "$" and text[j + 1] == "$" and not is_escaped(text, j):
                    found = j + 2
                    break
                j += 1
            if found != -1:
                spans.append((i, found))
                i = found
                continue
            # Unclosed `$$`: do not swallow the rest of the document
            i += 2
            continue
        i += 1
    return spans


def iter_inline_math_spans(text: str) -> List[Tuple[int, int]]:
    """Return `(start, end)` indices of all single-line unescaped `$...$` spans.

    Skips `$$` display delimiters and uses even/odd backslash counting so
    `\\$` is treated as escaped while `\\\\$` terminates the math span.
    """
    spans: List[Tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "$":
            if is_escaped(text, i):
                i += 1
                continue
            # Skip unescaped `$$` runs
            if i + 1 < n and text[i + 1] == "$":
                j = i
                while j < n and text[j] == "$":
                    j += 1
                i = j
                continue
            if i == 0 or text[i - 1] != "$" or is_escaped(text, i - 1):
                # Scan to end of current line for matching single unescaped `$`
                line_end = text.find("\n", i + 1)
                if line_end == -1:
                    line_end = n
                j = i + 1
                found = -1
                while j < line_end:
                    if text[j] == "$":
                        if is_escaped(text, j):
                            j += 1
                            continue
                        if j + 1 < line_end and text[j + 1] == "$":
                            # Skip unescaped `$$` inside same line
                            while j < line_end and text[j] == "$":
                                j += 1
                            continue
                        if j > i + 1:
                            found = j + 1
                            break
                    j += 1
                if found != -1:
                    inner = text[i + 1 : found - 1]
                    if inner.strip():
                        spans.append((i, found))
                        i = found
                        continue
        i += 1
    return spans


def replace_spans(
    text: str,
    spans: List[Tuple[int, int]],
    repl_fn: Callable[[str], str],
) -> str:
    """Replace non-overlapping `(start, end)` spans in `text` using `repl_fn`."""
    if not spans:
        return text
    out: List[str] = []
    last = 0
    for start, end in spans:
        if start < last:
            continue
        out.append(text[last:start])
        out.append(repl_fn(text[start:end]))
        last = end
    out.append(text[last:])
    return "".join(out)


@dataclass(frozen=True)
class MaskedSpan:
    """Record of a single masked span."""

    token: str
    kind: str
    content: str


class SpanMasker:
    """Masks protected Markdown spans with collision-free sentinel tokens.

    Sentinel tokens use Unicode Private Use Area delimiters (`\\uE000` / `\\uE001`)
    and a random hex nonce guaranteed not to appear in the input text. Because
    the token contains no Markdown/LaTeX/HTML punctuation (`_`, `*`, `$`, `|`,
    `<`, `>`, `\\`, spaces), deterministic regex passes will neither match nor
    mutate masked regions.
    """

    def __init__(
        self,
        *,
        mask_frontmatter: bool = True,
        mask_fenced_code: bool = True,
        mask_indented_code: bool | None = None,
        mask_inline_code: bool = True,
        mask_html_code: bool | None = None,
        mask_html_comments: bool = True,
        mask_display_math: bool = False,
        mask_inline_math: bool = False,
    ) -> None:
        self.mask_frontmatter = mask_frontmatter
        self.mask_fenced_code = mask_fenced_code
        self.mask_indented_code = (
            mask_fenced_code if mask_indented_code is None else mask_indented_code
        )
        self.mask_inline_code = mask_inline_code
        self.mask_html_code = (
            mask_inline_code if mask_html_code is None else mask_html_code
        )
        self.mask_html_comments = mask_html_comments
        self.mask_display_math = mask_display_math
        self.mask_inline_math = mask_inline_math
        self._nonce: str = ""
        self._spans: List[MaskedSpan] = []

    @property
    def spans(self) -> List[MaskedSpan]:
        return list(self._spans)

    def _init_nonce(self, text: str) -> None:
        while True:
            nonce = secrets.token_hex(4).upper()
            if f"MNRSP{nonce}" not in text:
                self._nonce = nonce
                break
        self._spans = []

    def _register(self, kind: str, content: str) -> str:
        idx = len(self._spans)
        token = f"\uE000MNRSP{self._nonce}X{idx:05d}\uE001"
        self._spans.append(MaskedSpan(token=token, kind=kind, content=content))
        return token

    def mask(self, text: str) -> str:
        """Replace configured protected spans with sentinel tokens."""
        self._init_nonce(text)
        out = text

        if self.mask_frontmatter:
            out = self._mask_frontmatter(out)

        if self.mask_fenced_code:
            out = self._mask_fenced_code(out)

        if self.mask_indented_code:
            out = self._mask_indented_code(out)

        if self.mask_html_code:
            out = self._mask_html_code(out)

        if self.mask_html_comments:
            out = self._mask_html_comments(out)

        # Mask display math BEFORE inline code so LaTeX backticks (` ``quote'' `)
        # inside `$$...$$` are never misread as Markdown inline code spans.
        if self.mask_display_math:
            out = self._mask_display_math(out)

        if self.mask_inline_code:
            out = self._mask_inline_code(out)

        if self.mask_inline_math:
            out = self._mask_inline_math(out)

        return out

    def unmask(self, text: str) -> str:
        """Restore all sentinel tokens back to their original span content.

        When a multi-line masked span (such as a fenced code block) has been moved
        inside a blockquote or Obsidian callout (`> `), every restored continuation
        line receives the matching blockquote prefix so callouts never split.
        """
        if not self._spans:
            return text
        out = text
        # Restore in reverse registration order to cleanly unwind any nesting.
        for span in reversed(self._spans):
            if span.token not in out:
                continue
            if "\n" not in span.content:
                out = out.replace(span.token, span.content)
                continue
            tok = span.token
            tok_len = len(tok)
            content_lines = span.content.split("\n")
            pos = 0
            parts: List[str] = []
            while True:
                idx = out.find(tok, pos)
                if idx == -1:
                    parts.append(out[pos:])
                    break
                parts.append(out[pos:idx])
                line_start = out.rfind("\n", 0, idx) + 1
                line_before = out[line_start:idx]
                if line_before and _BQ_ONLY_PREFIX_RE.match(line_before):
                    target_depth = line_before.count(">")
                    nonempty_cont = [cl for cl in content_lines[1:] if cl not in ("", "\r")]
                    if nonempty_cont:
                        min_existing_depth = min(
                            (
                                re.match(r"^(?:[ \t]*>[ \t]*)+", cl).group(0).count(">")
                                if re.match(r"^(?:[ \t]*>[ \t]*)+", cl)
                                else 0
                            )
                            for cl in nonempty_cont
                        )
                    else:
                        min_existing_depth = 0
                    extra_depth = max(0, target_depth - min_existing_depth)
                    if extra_depth == 0:
                        parts.append(span.content)
                    else:
                        add_prefix = line_before if extra_depth == target_depth else ("> " * extra_depth)
                        bq_blank = add_prefix.rstrip(" \t")
                        rebuilt_lines = [content_lines[0]]
                        for cl in content_lines[1:]:
                            if cl in ("", "\r"):
                                rebuilt_lines.append(bq_blank + cl)
                            else:
                                rebuilt_lines.append(add_prefix + cl)
                        parts.append("\n".join(rebuilt_lines))
                else:
                    parts.append(span.content)
                pos = idx + tok_len
            out = "".join(parts)
        return out

    def original_line_numbers(self, masked_text: str) -> List[int]:
        """Return 1-based original line number for every 0-based line index in `masked_text`."""
        masked_lines = masked_text.split("\n")
        if not self._spans:
            return list(range(1, len(masked_lines) + 1))

        # Precompute extra newlines hidden inside each sentinel token (recursively unwound)
        token_extra_nl: Dict[str, int] = {}
        for span in self._spans:
            unwound = span.content
            for prev in reversed(self._spans):
                if prev.token in unwound:
                    unwound = unwound.replace(prev.token, prev.content)
            token_extra_nl[span.token] = unwound.count("\n")

        tok_re = re.compile(rf"\uE000MNRSP{re.escape(self._nonce)}X\d{{5}}\uE001")
        line_map: List[int] = []
        orig_line = 1
        for line in masked_lines:
            line_map.append(orig_line)
            extra = 0
            for m in tok_re.finditer(line):
                extra += token_extra_nl.get(m.group(0), 0)
            orig_line += 1 + extra
        return line_map

    def transform(self, text: str, fn: Callable[[str], str]) -> str:
        """Mask `text`, apply `fn` to the unmasked portions, and restore spans."""
        masked = self.mask(text)
        transformed = fn(masked)
        return self.unmask(transformed)

    def _mask_frontmatter(self, text: str) -> str:
        m = _FRONTMATTER_RE.match(text)
        if not m:
            return text
        raw = m.group(0)
        # Keep trailing newline outside token so line-start anchors after YAML work.
        if raw.endswith("\r\n"):
            tok = self._register("frontmatter", raw[:-2])
            return tok + "\r\n" + text[m.end() :]
        if raw.endswith("\n"):
            tok = self._register("frontmatter", raw[:-1])
            return tok + "\n" + text[m.end() :]
        tok = self._register("frontmatter", raw)
        return tok + text[m.end() :]

    def _mask_html_comments(self, text: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            # Leave MinerU split-part markers unmasked so `strip_page_artifacts` can clean them.
            if _MINERU_PART_COMMENT_RE.match(raw.strip()):
                return raw
            return self._register("html_comment", raw)

        return _HTML_COMMENT_RE.sub(_repl, text)

    def _mask_fenced_code(self, text: str) -> str:
        lines = text.split("\n")
        out_lines: List[str] = []
        i = 0
        n = len(lines)
        fence_open_re = re.compile(r"^([ \t>]*)(`{3,}|~{3,})([^\r\n]*)\r?$")

        while i < n:
            line = lines[i]
            m = fence_open_re.match(line)
            if m:
                prefix_raw = m.group(1)
                fence_chars = m.group(2)
                info = m.group(3)
                ch = fence_chars[0]
                fence_len = len(fence_chars)
                bq_count = prefix_raw.count(">")
                # Backtick fence info string cannot contain backticks (CommonMark)
                if ch == "`" and "`" in info:
                    out_lines.append(line)
                    i += 1
                    continue
                # Top-level 4+ space indented fence (e.g. inside a list item):
                # Mask as fenced code when a matching closing fence exists before dedenting.
                indent = len(prefix_raw.expandtabs(4))
                if bq_count == 0 and indent >= 4:
                    close_ind_re = re.compile(
                        rf"^[ \t]*{re.escape(ch)}{{{fence_len},}}[ \t]*\r?$"
                    )
                    j = i + 1
                    found_close = -1
                    while j < n:
                        cur = lines[j]
                        if cur.strip():
                            lead_m = re.match(r"^[ \t]*", cur)
                            cur_indent = len(lead_m.group(0).expandtabs(4)) if lead_m else 0
                            if cur_indent < indent:
                                break
                            if close_ind_re.match(cur) and cur_indent <= indent + 3:
                                found_close = j
                                break
                        j += 1
                    if found_close != -1:
                        block_text = "\n".join(lines[i : found_close + 1])
                        out_lines.append(self._register("fenced_code", block_text))
                        i = found_close + 1
                        continue
                    out_lines.append(line)
                    i += 1
                    continue

                block_lines = [line]
                i += 1
                if bq_count == 0:
                    # Top-level fence MUST NOT be closed by a blockquote line like `> ``` `
                    close_re = re.compile(
                        rf"^[ ]{{0,3}}{re.escape(ch)}{{{fence_len},}}[ \t]*\r?$"
                    )
                else:
                    close_re = re.compile(
                        rf"^[ \t>]*{re.escape(ch)}{{{fence_len},}}[ \t]*\r?$"
                    )
                while i < n:
                    cur = lines[i]
                    if bq_count > 0:
                        # Count leading blockquote markers before first non-whitespace/non-'>' char
                        lead_m = re.match(r"^[ \t>]*", cur)
                        cur_bq = lead_m.group(0).count(">") if lead_m else 0
                        if cur_bq < bq_count:
                            # Blockquote ended without closing the inner fence
                            break
                        block_lines.append(cur)
                        if close_re.match(cur):
                            i += 1
                            break
                    else:
                        block_lines.append(cur)
                        if close_re.match(cur):
                            i += 1
                            break
                    i += 1
                block_text = "\n".join(block_lines)
                out_lines.append(self._register("fenced_code", block_text))
            else:
                out_lines.append(line)
                i += 1

        return "\n".join(out_lines)

    def _mask_indented_code(self, text: str) -> str:
        """Mask CommonMark 4-space indented code blocks (both top-level and inside list items)."""
        lines = text.split("\n")
        n = len(lines)
        out_lines: List[str] = []
        i = 0
        prev_allows_indented = True
        list_content_col = 0

        while i < n:
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                out_lines.append(line)
                prev_allows_indented = True
                i += 1
                continue

            if _SENTINEL_ONLY_LINE_RE.match(line):
                out_lines.append(line)
                prev_allows_indented = True
                i += 1
                continue

            lead_m = re.match(r"^[ \t]*", line)
            indent = len(lead_m.group(0).expandtabs(4)) if lead_m else 0

            # Reset list context once a non-blank line dedents before the list content column
            if list_content_col > 0 and indent < list_content_col:
                list_content_col = 0

            min_code_indent = list_content_col + 4
            if (
                prev_allows_indented
                and indent >= min_code_indent
                and not stripped.startswith(">")
            ):
                # Consume indented code block (allowing internal blank lines)
                j = i + 1
                last_code_idx = i
                while j < n:
                    cur = lines[j]
                    cur_s = cur.strip()
                    if not cur_s:
                        j += 1
                        continue
                    if _SENTINEL_ONLY_LINE_RE.match(cur):
                        break
                    cur_lead = re.match(r"^[ \t]*", cur)
                    cur_ind = len(cur_lead.group(0).expandtabs(4)) if cur_lead else 0
                    if cur_ind >= min_code_indent and not cur_s.startswith(">"):
                        last_code_idx = j
                        j += 1
                    else:
                        break
                block_text = "\n".join(lines[i : last_code_idx + 1])
                out_lines.append(self._register("indented_code", block_text))
                prev_allows_indented = False
                i = last_code_idx + 1
                continue

            # Track list item content column so continuation paragraphs inside lists are not mis-masked
            list_m = _LIST_ITEM_PREFIX_RE.match(line)
            if list_m:
                list_content_col = len(list_m.group(1).expandtabs(4))
                prev_allows_indented = False
            elif stripped.startswith("#"):
                list_content_col = 0
                prev_allows_indented = True
            else:
                prev_allows_indented = False

            out_lines.append(line)
            i += 1

        return "\n".join(out_lines)

    def _mask_html_code(self, text: str) -> str:
        """Mask raw HTML `<code>...</code>` spans so code inside HTML tables stays untouched."""
        return _HTML_CODE_RE.sub(lambda m: self._register("html_code", m.group(0)), text)

    def _mask_inline_code(self, text: str) -> str:
        """Mask CommonMark-style inline code spans (`...`, ``...``, etc.)."""
        # Avoid eating LaTeX opening quotes (``...'' ) inside unmasked `$$...$$` display blocks
        disp_spans = iter_display_math_spans(text) if "$$" in text else []
        disp_idx = 0
        disp_len = len(disp_spans)

        out: List[str] = []
        i = 0
        n = len(text)

        while i < n:
            if text[i] == "`" and not is_escaped(text, i):
                # Advance display-math cursor past spans ending at or before `i`
                while disp_idx < disp_len and disp_spans[disp_idx][1] <= i:
                    disp_idx += 1
                if disp_idx < disp_len and disp_spans[disp_idx][0] < i < disp_spans[disp_idx][1]:
                    out.append(text[i])
                    i += 1
                    continue

                # Count opening backticks
                j = i
                while j < n and text[j] == "`":
                    j += 1
                ticks = j - i
                # Search for matching closing run of exact length `ticks` without crossing blank line
                # (handles both LF `\n\n` and CRLF `\r\n\r\n`)
                k = j
                found_end = -1
                while k < n:
                    if text[k] == "\n":
                        if k + 1 < n and text[k + 1] == "\n":
                            break
                        if k + 2 < n and text[k + 1] == "\r" and text[k + 2] == "\n":
                            break
                    if text[k] == "`":
                        m = k
                        while m < n and text[m] == "`":
                            m += 1
                        if m - k == ticks:
                            found_end = m
                            break
                        k = m
                        continue
                    k += 1

                if found_end != -1:
                    span_str = text[i:found_end]
                    out.append(self._register("inline_code", span_str))
                    i = found_end
                    continue
                # No matching closer; emit backticks literally
                out.append(text[i:j])
                i = j
            else:
                out.append(text[i])
                i += 1

        return "".join(out)

    def _mask_display_math(self, text: str) -> str:
        """Mask `$$...$$` display math blocks (single-line or multi-line, backslash-safe)."""
        spans = iter_display_math_spans(text)
        return replace_spans(text, spans, lambda s: self._register("display_math", s))

    def _mask_inline_math(self, text: str) -> str:
        """Mask `$...$` inline math spans (single-line, not `$$`, backslash-safe)."""
        spans = iter_inline_math_spans(text)
        return replace_spans(text, spans, lambda s: self._register("inline_math", s))
