"""Independent verification gate for Obsidian textbook Markdown (``verify-md``)."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import unquote

from mineru_md.html._md_parse import (
    DOC_NUM_PAT,
    UNIT_AFTER_NUM_RE as _UNIT_AFTER_NUM_RE,
    extract_md_image_srcs as _extract_md_image_srcs,
    is_exercise_heading as _is_exercise_heading,
    is_gfm_separator as _is_gfm_separator,
    parse_exercise_prompt as _parse_exercise_prompt,
    parse_figure_caption as _parse_figure_caption,
    parse_img_markdown as _parse_img_markdown,
    parse_sublabel_line as _parse_sublabel_line,
    parse_table_caption as _parse_table_caption,
    split_gfm_row as _split_gfm_row,
)
from mineru_md.logging_utils import nfc_path
from mineru_md.verify.models import CheckItem, GateReport

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    yaml = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BANNED_TAG_ENVS = frozenset(
    {
        "aligned",
        "cases",
        "dcases",
        "rcases",
        "drcases",
        "array",
        "align*",
        "gathered",
        "split",
        "alignedat",
        "matrix",
        "pmatrix",
        "bmatrix",
        "Bmatrix",
        "vmatrix",
        "Vmatrix",
        "smallmatrix",
        "subarray",
        "CD",
        "gather*",
        "equation*",
    }
)

_IMAGE_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".bmp", ".tif", ".tiff", ".avif"}
)


def _split_frontmatter(text: str) -> tuple[Optional[str], str, int]:
    """Return ``(raw_yaml_or_None, body_text, body_start_line)``."""
    clean = text.lstrip("\ufeff")
    m = re.match(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|$)", clean, flags=re.DOTALL)
    if not m:
        return None, clean, 1
    yaml_block = m.group(1)
    prefix = clean[: m.end()]
    start_line = prefix.count("\n") + 1
    return yaml_block, clean[m.end() :], start_line


def _scan_non_code_lines(
    body: str, start_line: int = 1
) -> tuple[list[tuple[int, str]], Optional[int]]:
    """Return ``(non_code_lines, unclosed_fence_line_or_None)``.

    Tracks fenced code blocks at root level or nested inside ``>`` callouts/blockquotes.
    """
    result: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_open_line: Optional[int] = None

    for offset, line in enumerate(body.splitlines()):
        lineno = start_line + offset
        unquoted = re.sub(r"^(?:\s*>\s?)+", "", line)
        stripped = unquoted.lstrip()
        m_open = re.match(r"^(`{3,}|~{3,})", stripped)
        if m_open:
            ch = m_open.group(1)[0]
            flen = len(m_open.group(1))
            if not in_fence:
                in_fence = True
                fence_char = ch
                fence_len = flen
                fence_open_line = lineno
                continue
            elif ch == fence_char and flen >= fence_len and re.match(
                rf"^{re.escape(ch)}{{{fence_len},}}\s*$", stripped
            ):
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_open_line = None
                continue
        if not in_fence:
            result.append((lineno, line))

    return result, (fence_open_line if in_fence else None)


def _iter_non_code_lines(body: str, start_line: int = 1) -> list[tuple[int, str]]:
    """Return ``(1-based line_no, line)`` for all lines outside fenced code blocks."""
    lines, _ = _scan_non_code_lines(body, start_line)
    return lines


def _strip_inline_code(line: str) -> str:
    """Replace inline code spans (`` `...` `` / `` ``...`` ``) with spaces of equal length."""
    return re.sub(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", lambda m: " " * len(m.group(0)), line)


def _mask_escaped_dollars(line: str) -> str:
    """Mask odd-backslash ``\\$`` while preserving even-backslash ``\\\\$``."""
    return re.sub(
        r"(?<!\\)((?:\\\\)*)\\\$",
        lambda m: m.group(1) + "  ",
        line,
    )


def _strip_inline_math(line: str) -> str:
    """Replace ``$$...$$`` and ``$...$`` spans (outside escaped ``\\$``) with spaces."""
    s = _mask_escaped_dollars(line)
    s = re.sub(r"\$\$(?:\\.|[^$\\])+\$\$", lambda m: " " * len(m.group(0)), s)
    s = re.sub(r"(?<!\$)\$(?!\$)(?:\\.|[^$\\])+\$(?!\$)", lambda m: " " * len(m.group(0)), s)
    return s


def _count_doc_metrics(text: str) -> dict[str, int]:
    """Extract comparable structural counts from raw or polished Markdown."""
    _, body, start_line = _split_frontmatter(text)
    non_code = _iter_non_code_lines(body, start_line)
    joined = "\n".join(line for _, line in non_code)

    # Numbered figures (supports numeric 10.1, appendix A.1/C.1, and e-prefix e9.1/eA.1/eC.1)
    fig_nums = set(
        re.findall(
            rf"(?:^|\n)\s*(?:>\s*)?(?:\*{{1,2}})?(?:Hình|HÌNH|Figure|Fig\.?)\s+({DOC_NUM_PAT})\b",
            joined,
        )
    )
    # Numbered tables (`**Bảng 10.1:**`, `BẢNG A.1`, `Bảng eC.1`, `Table e9.1`)
    table_nums = set(
        re.findall(
            rf"(?:^|\n)\s*(?:>\s*)?(?:\*{{1,2}})?(?:Bảng|BẢNG|Table)\s+({DOC_NUM_PAT})\b",
            joined,
        )
    )
    # Examples (`> [!example] Ví dụ 10.1`, `> [!vi-du] Ví dụ e9.1`, `## Code Example eC.1`)
    example_nums = set(
        re.findall(
            r"(?:^|\n)\s*(?:>\s*\[!(?:example|vi-du)\][+-]?\s*|#{1,4}\s*|\*\*)?"
            r"(?:(?:(?:C|HDL)\s+)?(?:Code\s+)?)?"
            rf"(?:Ví dụ(?:\s+(?:mã(?:\s+C)?|HDL|C))?|VÍ DỤ|Example)\s+({DOC_NUM_PAT})\b",
            joined,
            flags=re.IGNORECASE,
        )
    )
    # Exercises under Bài tập / Exercises / Problems section (including numbered `## 4.9 Bài tập`)
    in_ex = False
    exercise_nums: set[str] = set()
    for _, line in non_code:
        s = line.strip()
        hm = re.match(r"^(#{1,3})\s+(.+?)(?:\s+#+)?\s*$", s)
        if hm:
            lvl = len(hm.group(1))
            title = hm.group(2).strip()
            if _is_exercise_heading(title):
                in_ex = True
                continue
            if in_ex and lvl <= 2:
                in_ex = False
                continue
        if in_ex:
            ex = _parse_exercise_prompt(s)
            if ex is not None:
                exercise_nums.add(ex.number)

    # Images (Markdown, HTML <img>, and Obsidian wikilink embeds)
    image_count = 0
    html_img_pat = re.compile(r"<img\b[^>]*\bsrc=", flags=re.IGNORECASE)
    wiki_img_pat = re.compile(r"!\[\[([^\]]+)\]\]")
    for _, raw_line in non_code:
        clean_ln = _strip_inline_code(raw_line)
        image_count += len(_extract_md_image_srcs(clean_ln))
        image_count += len(html_img_pat.findall(clean_ln))
        for wm in wiki_img_pat.findall(clean_ln):
            target = wm.split("|", 1)[0].strip()
            if Path(target).suffix.lower() in _IMAGE_EXTS or target.lower().startswith("images/"):
                image_count += 1

    # Non-whitespace text length
    non_ws_len = len(re.sub(r"\s+", "", joined))

    return {
        "figures": len(fig_nums),
        "tables": len(table_nums),
        "examples": len(example_nums),
        "exercises": len(exercise_nums),
        "images": image_count,
        "non_whitespace_chars": non_ws_len,
    }


# ---------------------------------------------------------------------------
# Individual Checks
# ---------------------------------------------------------------------------


def _check_balanced_code_fences(unclosed_fence_line: Optional[int]) -> CheckItem:
    if unclosed_fence_line is not None:
        return CheckItem(
            name="balanced_code_fences",
            passed=False,
            severity="error",
            message=f"Unclosed fenced code block opened at L{unclosed_fence_line} (masks remainder of file).",
            details=[f"L{unclosed_fence_line}: unclosed ``` or ~~~ fence"],
        )
    return CheckItem(
        name="balanced_code_fences",
        passed=True,
        severity="error",
        message="All fenced code blocks are cleanly closed.",
    )


def _check_yaml_frontmatter(raw_yaml: Optional[str]) -> tuple[CheckItem, dict[str, Any]]:
    if raw_yaml is None:
        return (
            CheckItem(
                name="yaml_frontmatter",
                passed=False,
                severity="error",
                message="Missing YAML frontmatter block (`--- ... ---`).",
            ),
            {},
        )
    parsed: Any = None
    if yaml is not None:
        try:
            parsed = yaml.safe_load(raw_yaml)
        except Exception as exc:
            return (
                CheckItem(
                    name="yaml_frontmatter",
                    passed=False,
                    severity="error",
                    message=f"Invalid YAML frontmatter: {exc}",
                ),
                {},
            )
    else:  # pragma: no cover
        parsed = {}
        for line in raw_yaml.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                parsed[k.strip()] = v.strip()

    if not isinstance(parsed, dict):
        return (
            CheckItem(
                name="yaml_frontmatter",
                passed=False,
                severity="error",
                message="YAML frontmatter must be a mapping/dictionary.",
            ),
            {},
        )

    issues: list[str] = []
    if not parsed.get("title"):
        issues.append("Missing required `title` field in YAML frontmatter.")

    cssclasses = parsed.get("cssclasses")
    if isinstance(cssclasses, str):
        css_list = [cssclasses]
    elif isinstance(cssclasses, list):
        css_list = [str(c) for c in cssclasses]
    else:
        css_list = []

    if "textbook" not in css_list:
        issues.append("`cssclasses` must include `textbook`.")

    if issues:
        return (
            CheckItem(
                name="yaml_frontmatter",
                passed=False,
                severity="error",
                message="; ".join(issues),
                details=issues,
            ),
            parsed,
        )

    return (
        CheckItem(
            name="yaml_frontmatter",
            passed=True,
            severity="error",
            message="Valid YAML frontmatter with `title` and `cssclasses: [textbook]`.",
        ),
        parsed,
    )


def _check_single_h1(non_code: list[tuple[int, str]]) -> tuple[CheckItem, int]:
    h1s: list[str] = []
    for lineno, line in non_code:
        if re.match(r"^#\s+\S", line):
            h1s.append(f"L{lineno}: {line.strip()}")
    if len(h1s) == 1:
        return (
            CheckItem(
                name="single_h1",
                passed=True,
                severity="error",
                message=f"Exactly 1 H1 heading found ({h1s[0]}).",
            ),
            1,
        )
    return (
        CheckItem(
            name="single_h1",
            passed=False,
            severity="error",
            message=f"Expected exactly 1 H1 heading, found {len(h1s)}.",
            details=h1s,
        ),
        len(h1s),
    )


def _check_section_continuity(non_code: list[tuple[int, str]]) -> CheckItem:
    """Detect silent truncation, missing numbered/appendix sections, and mis-leveled headings."""
    groups: dict[tuple[str, ...], list[tuple[int, int, str]]] = defaultdict(list)
    anomalies: list[str] = []

    for lineno, line in non_code:
        m = re.match(
            r"^(#{2,6})\s+(e?(?:[A-Z]|\d+)(?:[ \t]*\.[ \t]*\d+)+)\b(.*)$",
            line.strip(),
        )
        if not m:
            continue
        level = len(m.group(1))
        raw_sec_str = m.group(2)
        sec_str = re.sub(r"[ \t]*\.[ \t]*", ".", raw_sec_str)
        rest = m.group(3)
        # Skip technical value headings such as `### 3.3 V Power Supply` or `### 1.8 V Domain`
        if _UNIT_AFTER_NUM_RE.match(rest):
            continue
        tokens = sec_str.split(".")
        if len(tokens) != level:
            expected_hashes = "#" * min(len(tokens), 6)
            anomalies.append(
                f"L{lineno}: mis-leveled heading `{m.group(1)} {raw_sec_str}` "
                f"(expected `{expected_hashes} {sec_str}`)"
            )
        parent = tuple(tokens[:-1])
        child = int(tokens[-1])
        groups[parent].append((child, lineno, sec_str))

    for parent, entries in groups.items():
        prefix = ".".join(parent)
        # Allow legitimate 0-indexed intro section (e.g., 1.0 -> 1.1 -> 1.2)
        expected = 0 if entries and entries[0][0] == 0 else 1
        seen: set[int] = set()
        for child, lineno, sec_str in entries:
            if child in seen:
                anomalies.append(f"L{lineno}: duplicate section {sec_str}")
                continue
            seen.add(child)
            if child > expected:
                if expected == child - 1:
                    anomalies.append(f"L{lineno}: missing section {prefix}.{expected} before {sec_str}")
                else:
                    anomalies.append(
                        f"L{lineno}: missing sections {prefix}.{expected}–{prefix}.{child - 1} "
                        f"before {sec_str}"
                    )
            elif child < expected:
                anomalies.append(
                    f"L{lineno}: out-of-order section {sec_str} (expected >= {prefix}.{expected})"
                )
            expected = max(expected, child + 1)

    if anomalies:
        return CheckItem(
            name="section_continuity",
            passed=False,
            severity="error",
            message=f"Detected {len(anomalies)} section numbering gap/anomaly(s).",
            details=anomalies,
        )
    return CheckItem(
        name="section_continuity",
        passed=True,
        severity="error",
        message="Section numbering is continuous with no missing ranges.",
    )


def _check_no_raw_html_tables(non_code: list[tuple[int, str]]) -> CheckItem:
    """Flag unconverted plain HTML ``<table>`` blocks while allowing merged-cell/pitch tables."""
    hits: list[str] = []
    n = len(non_code)
    i = 0
    while i < n:
        lineno, raw_line = non_code[i]
        clean = _strip_inline_math(_strip_inline_code(raw_line))
        if re.search(r"<table\b", clean, flags=re.IGNORECASE):
            block_lines = [clean]
            start_lineno = lineno
            i += 1
            while i < n and "</table>" not in block_lines[-1].lower():
                _, nxt_raw = non_code[i]
                block_lines.append(_strip_inline_math(_strip_inline_code(nxt_raw)))
                i += 1
            block_text = "\n".join(block_lines)
            is_allowed_complex = bool(
                re.search(r"\b(?:colspan|rowspan)\s*=", block_text, flags=re.IGNORECASE)
                or re.search(r'\bclass\s*=\s*["\'][^"\']*pitch-table', block_text, flags=re.IGNORECASE)
            )
            if not is_allowed_complex:
                hits.append(f"L{start_lineno}: raw HTML `<table>` without colspan/rowspan")
            continue
        i += 1

    if hits:
        return CheckItem(
            name="no_raw_html_tables",
            passed=False,
            severity="error",
            message=f"Found {len(hits)} unconverted raw HTML `<table>` block(s).",
            details=hits[:30],
        )
    return CheckItem(
        name="no_raw_html_tables",
        passed=True,
        severity="error",
        message="0 unconverted plain HTML `<table>` blocks.",
    )


def _check_no_html_color_or_highlight(non_code: list[tuple[int, str]]) -> CheckItem:
    hits: list[str] = []
    pat_html = re.compile(
        r"<(?:font|mark)\b|<(?:span|div|p|b|strong|i|em|td|th)\b[^>]*\bstyle\s*=",
        flags=re.IGNORECASE,
    )
    # Require non-whitespace inside AND non-word boundary outside ==...== so C/code prose
    # like `a == 1 and b == 2` or `a==b and c==d` does not false-positive as ==highlight==
    pat_hl = re.compile(r"(?<!\w)(?<!=)==(?!=)(?!\s)[^=\n]+?(?<!\s)==(?!=)(?!\w)")

    for lineno, line in non_code:
        clean = _strip_inline_math(_strip_inline_code(line))
        if pat_html.search(clean):
            hits.append(f"L{lineno}: HTML color/highlight tag: {line.strip()[:100]}")
        if pat_hl.search(clean):
            hits.append(f"L{lineno}: Obsidian ==highlight== markup: {line.strip()[:100]}")

    if hits:
        return CheckItem(
            name="no_html_color_or_highlight",
            passed=False,
            severity="error",
            message=f"Found {len(hits)} disallowed color/highlight tag(s).",
            details=hits[:30],
        )
    return CheckItem(
        name="no_html_color_or_highlight",
        passed=True,
        severity="error",
        message="0 HTML color/highlight tags (`<font>`, `<mark>`, inline `style=`, `==...==`).",
    )


def _check_balanced_math(non_code: list[tuple[int, str]]) -> CheckItem:
    """Check balanced `$$` display blocks, stray `$` inside `$$`, and `$` inline delimiters."""
    issues: list[str] = []
    in_display = False
    display_open_line = 0

    for lineno, raw_line in non_code:
        line = _strip_inline_code(raw_line)
        # Mask odd-backslash \$ while keeping even-backslash \\$ intact
        masked = _mask_escaped_dollars(line)

        pos = 0
        outside_parts: list[str] = []
        inside_parts: list[str] = []
        while pos < len(masked):
            idx = masked.find("$$", pos)
            if idx == -1:
                if in_display:
                    inside_parts.append(masked[pos:])
                else:
                    outside_parts.append(masked[pos:])
                break
            if not in_display:
                outside_parts.append(masked[pos:idx])
                in_display = True
                display_open_line = lineno
            else:
                inside_parts.append(masked[pos:idx])
                in_display = False
            pos = idx + 2

        # Always check single `$` outside display math on this line (even if this line opens `$$`)
        outside_display = "".join(outside_parts)
        if outside_display:
            singles = [m.start() for m in re.finditer(r"\$", outside_display)]
            if len(singles) % 2 != 0:
                issues.append(f"L{lineno}: unbalanced `$` delimiter: {raw_line.strip()[:100]}")
            elif len(singles) >= 2:
                # Catch pairs of unescaped currency `$` on the same line (e.g. `costs $40 and $80`, `$40–$80`)
                for k in range(0, len(singles) - 1, 2):
                    span = outside_display[singles[k] + 1 : singles[k + 1]]
                    after = outside_display[singles[k + 1] + 1 :]
                    if re.match(r"^\d", span) and re.match(r"^\d", after) and (
                        not span.strip()
                        or span[-1] in " \t,;:-–—/("
                        or bool(re.search(r"\s+[A-Za-zÀ-ỹ]{2,}", span))
                    ):
                        issues.append(
                            f"L{lineno}: likely unescaped currency `$` pair (use `\\$`): "
                            f"{raw_line.strip()[:100]}"
                        )
                        break

        # Reject unescaped single `$` inside `$$...$$` display math (invalid in LaTeX/KaTeX)
        inside_display = "".join(inside_parts)
        if "$" in inside_display:
            issues.append(
                f"L{lineno}: stray single `$` inside `$$` display math: {raw_line.strip()[:100]}"
            )

    if in_display:
        issues.append(f"L{display_open_line}: unclosed `$$` display math block.")

    if issues:
        return CheckItem(
            name="balanced_math_delimiters",
            passed=False,
            severity="error",
            message=f"Found {len(issues)} unbalanced math delimiter(s).",
            details=issues[:30],
        )
    return CheckItem(
        name="balanced_math_delimiters",
        passed=True,
        severity="error",
        message="All `$` and `$$` math delimiters are balanced.",
    )


def _check_no_tag_inside_env(non_code: list[tuple[int, str]]) -> CheckItem:
    """Ensure `\\tag{...}` never appears inside KaTeX-disallowed environments (handles nesting)."""
    issues: list[str] = []
    env_stack: list[str] = []
    tok_pat = re.compile(r"(?<!\\)(?:\\\\)*(?:\\(begin|end)\{([^}]+)\}|(\\tag\*?\s*\{))")

    for lineno, raw_line in non_code:
        clean = _strip_inline_code(raw_line)
        for m in tok_pat.finditer(clean):
            kind = m.group(1)
            env_name = m.group(2)
            tag_tok = m.group(3)
            if kind == "begin" and env_name:
                env_stack.append(env_name.strip())
            elif kind == "end" and env_name:
                target = env_name.strip()
                # Pop matching env from top of stack if present
                for idx in range(len(env_stack) - 1, -1, -1):
                    if env_stack[idx] == target:
                        del env_stack[idx:]
                        break
            elif tag_tok:
                banned_active = [e for e in env_stack if e in _BANNED_TAG_ENVS]
                if banned_active:
                    issues.append(
                        f"L{lineno}: `\\tag` found inside `\\begin{{{banned_active[-1]}}}`: "
                        f"{raw_line.strip()[:100]}"
                    )

    if issues:
        return CheckItem(
            name="no_tag_inside_env",
            passed=False,
            severity="error",
            message=f"Found {len(issues)} `\\tag` command(s) inside disallowed LaTeX environments.",
            details=issues[:30],
        )
    return CheckItem(
        name="no_tag_inside_env",
        passed=True,
        severity="error",
        message="0 `\\tag` commands inside disallowed math environments.",
    )


def _check_image_links(
    non_code: list[tuple[int, str]],
    md_dir: Path,
    vault_root: Optional[Path],
) -> tuple[CheckItem, Optional[CheckItem], int]:
    """Verify every local image link exists on disk; warn if only resolvable at ``vault_root``."""
    missing: list[str] = []
    vault_only: list[str] = []
    total = 0
    html_img_pat = re.compile(r"<img\b[^>]*\bsrc=[\"']([^\"']+)[\"']", flags=re.IGNORECASE)
    wiki_img_pat = re.compile(r"!\[\[([^\]]+)\]\]")

    for lineno, raw_line in non_code:
        line = _strip_inline_code(raw_line)
        srcs = _extract_md_image_srcs(line) + html_img_pat.findall(line)
        for wm in wiki_img_pat.findall(line):
            target = wm.split("|", 1)[0].strip()
            if Path(target).suffix.lower() in _IMAGE_EXTS or target.lower().startswith("images/"):
                srcs.append(target)

        for src in srcs:
            if re.match(r"^(?:https?://|data:|//)", src, flags=re.IGNORECASE):
                continue
            total += 1
            clean_src = src.split("#", 1)[0].split("?", 1)[0]
            decoded = unquote(clean_src)
            local_cand = md_dir / decoded
            if local_cand.is_file():
                continue
            if vault_root is not None and (vault_root / decoded).is_file():
                vault_only.append(
                    f"L{lineno}: '{src}' exists only at vault_root (not relative to {md_dir.name}; Stage 4 HTML will break)"
                )
                continue
            missing.append(f"L{lineno}: missing image '{src}'")

    vault_warn_check: Optional[CheckItem] = None
    if vault_only:
        vault_warn_check = CheckItem(
            name="image_links_relative_to_md",
            passed=False,
            severity="warning",
            message=f"{len(vault_only)} image link(s) resolve only at vault_root, not relative to the chapter directory.",
            details=vault_only[:30],
        )

    if missing:
        return (
            CheckItem(
                name="image_links_exist",
                passed=False,
                severity="error",
                message=f"{len(missing)} of {total} image link(s) are broken.",
                details=missing[:30],
            ),
            vault_warn_check,
            total,
        )
    return (
        CheckItem(
            name="image_links_exist",
            passed=True,
            severity="error",
            message=f"All {total} local image link(s) exist.",
        ),
        vault_warn_check,
        total,
    )


def _is_gfm_sep_line(unquoted: str) -> bool:
    return _is_gfm_separator(unquoted) is not None


def _check_gfm_table_columns(non_code: list[tuple[int, str]]) -> CheckItem:
    """Verify every GFM table header and body row matches the separator row column count."""
    issues: list[str] = []
    unquoted_lines = [
        (lineno, re.sub(r"^(?:\s*>\s?)+", "", raw).strip())
        for lineno, raw in non_code
    ]
    n = len(unquoted_lines)
    i = 0
    while i < n:
        lineno, u = unquoted_lines[i]
        if "|" in u and i + 1 < n:
            sep_aligns = _is_gfm_separator(unquoted_lines[i + 1][1])
            if sep_aligns is not None:
                expected_cols = len(sep_aligns)
                hdr_cols = len(_split_gfm_row(u))
                if hdr_cols != expected_cols:
                    issues.append(
                        f"L{lineno}: GFM table header has {hdr_cols} column(s), separator has {expected_cols}"
                    )
                j = i + 2
                while j < n and unquoted_lines[j][1] and "|" in unquoted_lines[j][1]:
                    row_ln, row_u = unquoted_lines[j]
                    row_cols = len(_split_gfm_row(row_u))
                    if row_cols != expected_cols:
                        issues.append(
                            f"L{row_ln}: GFM table row has {row_cols} column(s), expected {expected_cols}"
                        )
                    j += 1
                i = j
                continue
        i += 1

    if issues:
        return CheckItem(
            name="gfm_table_columns",
            passed=False,
            severity="error",
            message=f"Found {len(issues)} GFM table row(s) with mismatched column counts.",
            details=issues[:30],
        )
    return CheckItem(
        name="gfm_table_columns",
        passed=True,
        severity="error",
        message="All GFM tables have consistent column counts.",
    )


def _check_dangling_footnotes(non_code: list[tuple[int, str]]) -> CheckItem:
    """Detect ``[^id]`` footnote references that have no matching ``[^id]:`` definition."""
    defined: set[str] = set()
    ref_pat = re.compile(r"\[\^([A-Za-z0-9_-]+)\](?!:)")
    def_pat = re.compile(r"^\[\^([^\]]+)\]:")

    for _, raw in non_code:
        dm = def_pat.match(raw)
        if dm:
            defined.add(dm.group(1).strip())

    dangling: list[str] = []
    for lineno, raw in non_code:
        if def_pat.match(raw):
            continue
        clean = _strip_inline_math(_strip_inline_code(raw))
        for m in ref_pat.finditer(clean):
            fn_id = m.group(1).strip()
            if fn_id not in defined:
                dangling.append(f"L{lineno}: dangling footnote reference `[^{fn_id}]`")

    if dangling:
        return CheckItem(
            name="dangling_footnotes",
            passed=False,
            severity="error",
            message=f"Found {len(dangling)} dangling footnote reference(s) without definition.",
            details=dangling[:30],
        )
    return CheckItem(
        name="dangling_footnotes",
        passed=True,
        severity="error",
        message="0 dangling footnote references.",
    )


def _check_no_raw_html_inline_tags(non_code: list[tuple[int, str]]) -> CheckItem:
    """Reject raw inline HTML formatting/container tags outside code, math, and raw HTML tables."""
    hits: list[str] = []
    pat_inline_html = re.compile(
        r"</?(?:small|strong|em|b|i|u|span|div|sub|sup)(?:\s[^>]*)?>",
        flags=re.IGNORECASE,
    )
    in_display_math = False
    html_table_depth = 0

    for lineno, raw_line in non_code:
        unquoted = re.sub(r"^(?:\s*>\s?)+", "", raw_line).strip()
        # Track multi-line display math blocks
        if in_display_math:
            if _mask_escaped_dollars(unquoted).endswith("$$"):
                in_display_math = False
            continue
        if unquoted.startswith("$$"):
            masked = _mask_escaped_dollars(unquoted)
            if masked == "$$" or masked.find("$$", 2) == -1:
                in_display_math = True
                continue

        clean = _strip_inline_math(_strip_inline_code(raw_line))
        opens = len(re.findall(r"<table\b", clean, flags=re.IGNORECASE))
        closes = len(re.findall(r"</table\s*>", clean, flags=re.IGNORECASE))
        if opens > 0 or html_table_depth > 0:
            html_table_depth = max(0, html_table_depth + opens - closes)
            continue

        m = pat_inline_html.search(clean)
        if m:
            hits.append(f"L{lineno}: raw HTML inline tag `{m.group(0)}`: {raw_line.strip()[:100]}")

    if hits:
        return CheckItem(
            name="no_raw_html_inline_tags",
            passed=False,
            severity="error",
            message=f"Found {len(hits)} raw HTML inline tag(s) (`<small>`, `<em>`, `<strong>`, `<sub>`, `<sup>`, etc.) outside raw HTML tables.",
            details=hits[:30],
        )
    return CheckItem(
        name="no_raw_html_inline_tags",
        passed=True,
        severity="error",
        message="0 raw HTML inline tags outside code/math/raw HTML tables.",
    )


def _check_no_broken_boolean_tables(non_code: list[tuple[int, str]]) -> CheckItem:
    """Detect OCR-dropped overbars in Boolean axiom / truth tables (e.g. `0 = 1`, `A B` x4, `A + B` x4)."""
    issues: list[str] = []
    unquoted_lines = [
        (lineno, re.sub(r"^(?:\s*>\s?)+", "", raw).strip())
        for lineno, raw in non_code
    ]
    n = len(unquoted_lines)
    impossible_axiom_re = re.compile(r"^\$?\s*(?:0\s*=\s*1|1\s*=\s*0)\s*\$?$")
    spaced_minterm_re = re.compile(r"^[A-Z](?:\s+[A-Z])+$")
    maxterm_re = re.compile(r"^[A-Z](?:\s*\+\s*[A-Z])+$")
    compact_minterm_re = re.compile(r"^[A-Z]{2,4}$")

    def _norm_bool_cell(cell: str) -> str:
        s = cell.strip()
        if not s:
            return ""
        s = s.replace("$$", "").replace("$", "")
        s = re.sub(r"\\cdot\b", " ", s)
        s = re.sub(r"\s*\+\s*", " + ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    i = 0
    while i < n:
        lineno, u = unquoted_lines[i]
        if "|" in u and i + 1 < n and _is_gfm_separator(unquoted_lines[i + 1][1]) is not None:
            table_start = lineno
            j = i + 2
            body_rows: list[tuple[int, list[str]]] = []
            while j < n and unquoted_lines[j][1] and "|" in unquoted_lines[j][1]:
                r_ln, r_u = unquoted_lines[j]
                body_rows.append((r_ln, _split_gfm_row(r_u)))
                j += 1

            # 1. Impossible Boolean axioms: | 0 = 1 | or | 1 = 0 |
            for r_ln, cells in body_rows:
                for c in cells:
                    if impossible_axiom_re.match(c.strip()):
                        issues.append(
                            f"L{r_ln}: impossible Boolean axiom `{c.strip()}` (likely OCR-dropped overbar)"
                        )

            # 2. Truth table columns with >= 4 identical un-barred `A B` / `A + B` minterm/maxterm cells
            if len(body_rows) >= 4:
                max_cols = max(len(cells) for _, cells in body_rows)
                has_binary_col = False
                for ci in range(max_cols):
                    col_vals = [
                        cells[ci].strip().strip("$").strip()
                        for _, cells in body_rows
                        if ci < len(cells) and cells[ci].strip()
                    ]
                    if len(col_vals) >= 4 and set(col_vals) <= {"0", "1"} and {"0", "1"} <= set(col_vals):
                        has_binary_col = True
                        break

                for ci in range(max_cols):
                    counts: dict[str, int] = defaultdict(int)
                    for _, cells in body_rows:
                        if ci >= len(cells):
                            continue
                        norm = _norm_bool_cell(cells[ci])
                        if not norm:
                            continue
                        if (
                            spaced_minterm_re.match(norm)
                            or maxterm_re.match(norm)
                            or (has_binary_col and compact_minterm_re.match(norm))
                        ):
                            counts[norm] += 1
                    for expr, cnt in counts.items():
                        if cnt >= 4:
                            issues.append(
                                f"L{table_start}: truth table column {ci + 1} repeats `{expr}` {cnt}x "
                                f"(likely OCR-dropped overbars)"
                            )

            i = j
            continue
        i += 1

    if issues:
        return CheckItem(
            name="no_broken_boolean_tables",
            passed=False,
            severity="error",
            message=f"Found {len(issues)} broken Boolean axiom / truth-table defect(s) (OCR-dropped overbars).",
            details=issues[:30],
        )
    return CheckItem(
        name="no_broken_boolean_tables",
        passed=True,
        severity="error",
        message="0 broken Boolean axiom or truth-table overbar defects.",
    )


def _check_no_raw_bold_leaks(non_code: list[tuple[int, str]]) -> CheckItem:
    """Warn on CommonMark punctuation-trapped bold (e.g. ``**process(**a``, ``**process(**$a$``) or unclosed ``**``.

    Uses a backslash-aware CommonMark flanking delimiter scanner so valid adjacent bold spans
    (``**funct7**, **rs2**`` / ``**Tóm tắt**, **Bài tập**``) and escaped asterisks
    (``**Transistor CMOS\\***``) never false-positive, while genuine CommonMark flanking traps
    and unclosed ``**`` spans still trigger.
    """

    def _mask_inline_as_word(line: str) -> str:
        s = re.sub(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", lambda m: "X" * len(m.group(0)), line)
        s = _mask_escaped_dollars(s)
        s = re.sub(r"\$\$(?:\\.|[^$\\])+\$\$", lambda m: "X" * len(m.group(0)), s)
        s = re.sub(r"(?<!\$)\$(?!\$)(?:\\.|[^$\\])+\$(?!\$)", lambda m: "X" * len(m.group(0)), s)
        return s

    def _is_ws(ch: str) -> bool:
        return ch == "" or ch.isspace()

    def _is_punct(ch: str) -> bool:
        if not ch or ch.isspace():
            return False
        return unicodedata.category(ch)[0] in ("P", "S")

    def _scan_bold_leaks(text: str, lineno: int) -> list[str]:
        """Scan a single paragraph/line/cell using CommonMark left/right flanking rules."""
        found: list[str] = []
        n = len(text)
        i = 0
        prev_ch = ""
        bold_open = False
        bold_open_idx = -1

        while i < n:
            ch = text[i]
            # Honor backslash escapes (e.g. `\*` inside `**Transistor CMOS\***` is a literal `*`)
            if ch == "\\" and i + 1 < n:
                prev_ch = text[i + 1]
                i += 2
                continue
            if ch == "*":
                j = i
                while j < n and text[j] == "*":
                    j += 1
                run_len = j - i
                if j >= n:
                    after_ch = ""
                elif text[j] == "\\" and j + 1 < n:
                    after_ch = text[j + 1]
                else:
                    after_ch = text[j]

                left_flank = (not _is_ws(after_ch)) and (
                    not _is_punct(after_ch) or _is_ws(prev_ch) or _is_punct(prev_ch)
                )
                right_flank = (not _is_ws(prev_ch)) and (
                    not _is_punct(prev_ch) or _is_ws(after_ch) or _is_punct(after_ch)
                )

                if run_len in (2, 3):
                    marker = "*" * run_len
                    if not bold_open:
                        if left_flank:
                            bold_open = True
                            bold_open_idx = i
                        else:
                            snippet = text[max(0, i - 15) : min(n, j + 15)].strip()
                            found.append(
                                f"L{lineno}: CommonMark punctuation-trapped bold `{snippet}` leaks literal `{marker}`"
                            )
                    else:
                        if right_flank:
                            bold_open = False
                            bold_open_idx = -1
                        else:
                            snippet = text[max(0, bold_open_idx) : min(n, j + 12)].strip()
                            found.append(
                                f"L{lineno}: CommonMark punctuation-trapped bold `{snippet}` leaks literal `{marker}`"
                            )
                            bold_open = False
                            bold_open_idx = -1

                prev_ch = "*"
                i = j
                continue

            prev_ch = ch
            i += 1

        if bold_open:
            found.append(
                f"L{lineno}: unbalanced `**` bold delimiter in paragraph: {text.strip()[:100]}"
            )
        return found

    issues: list[str] = []
    in_display_math = False
    para_start = 0
    para_chunks: list[str] = []

    def _flush_para() -> None:
        nonlocal para_start, para_chunks
        if not para_chunks:
            return
        joined = " ".join(para_chunks)
        issues.extend(_scan_bold_leaks(joined, para_start))
        para_chunks = []
        para_start = 0

    for lineno, raw in non_code:
        unquoted = re.sub(r"^(?:\s*>\s?)+", "", raw).strip()
        if not unquoted:
            _flush_para()
            continue
        if unquoted.startswith("$$"):
            _flush_para()
            masked = _mask_escaped_dollars(unquoted)
            if masked == "$$" or masked.find("$$", 2) == -1:
                in_display_math = not in_display_math
            continue
        if in_display_math:
            if _mask_escaped_dollars(unquoted).endswith("$$"):
                in_display_math = False
            continue
        # Horizontal rule (`***`, `---`, `___`)
        if re.match(r"^(?:[-*_]\s*){3,}$", unquoted):
            _flush_para()
            continue

        # Tables: flush paragraph and inspect each GFM cell independently
        if "|" in unquoted:
            _flush_para()
            if _is_gfm_separator(unquoted) is None:
                for cell in _split_gfm_row(unquoted):
                    if "**" in cell:
                        issues.extend(_scan_bold_leaks(_mask_inline_as_word(cell), lineno))
            continue

        # Headings & callout headers: flush paragraph and inspect single line
        if unquoted.startswith("#") or re.match(r"^\[![A-Za-z0-9_-]+\]", unquoted):
            _flush_para()
            clean_x = _mask_inline_as_word(unquoted)
            if "**" in clean_x:
                issues.extend(_scan_bold_leaks(clean_x, lineno))
            continue

        # List items start a fresh paragraph unit (strip leading bullet so `* ` is not a delimiter)
        m_list = re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)(.*)$", unquoted)
        if m_list:
            _flush_para()
            item_x = _mask_inline_as_word(m_list.group(1))
            para_start = lineno
            para_chunks = [item_x]
            continue

        clean_x = _mask_inline_as_word(unquoted)
        if not para_chunks:
            para_start = lineno
        para_chunks.append(clean_x)

    _flush_para()

    if issues:
        return CheckItem(
            name="no_raw_bold_leaks",
            passed=False,
            severity="warning",
            message=f"Found {len(issues)} potential raw `**` bold leak(s).",
            details=issues[:30],
        )
    return CheckItem(
        name="no_raw_bold_leaks",
        passed=True,
        severity="warning",
        message="0 raw `**` bold leaks detected.",
    )


def _check_suspicious_code_fence_langs(body: str, start_line: int = 1) -> CheckItem:
    """Warn on mis-labeled code fences, mashed dual-language fences, duplicate headers, and HDL/C OCR artifacts."""
    warnings_list: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lang = ""
    fence_line = 0
    code_lines: list[str] = []

    _riscv_line_re = re.compile(
        r"^\s*(?:[A-Za-z_]\w*:\s*)?(?:addi|add|sub|lw|sw|lb|sb|beq|bne|blt|bge|jal|jalr|lui|auipc|mv|li|nop|ret|slli|srli)\b"
    )
    _dup_hdr_re = re.compile(
        r"^\s*(?:SystemVerilog|VHDL|High-Level\s+Code|RISC-V\s+Assembly(?:\s+Code)?)\s*$",
        flags=re.IGNORECASE,
    )
    _hdl_c_langs = frozenset(
        {"systemverilog", "sv", "verilog", "vhdl", "c", "cpp", "c++", "riscv", "asm", "mips"}
    )

    def _inspect_block(lineno: int, lang: str, lines_buf: list[str]) -> None:
        if not lines_buf:
            return
        code = "\n".join(lines_buf)
        lg = lang.lower()

        # 1. Blatant wrong-language tags
        if lg in ("javascript", "js"):
            if (
                re.search(r"\b(?:std_logic|downto|entity\s+\w+\s+is|architecture\s+\w+\s+of)\b", code, flags=re.IGNORECASE)
                or (re.search(r"<=", code) and re.search(r"\bwhen\b.+\belse\b", code, flags=re.IGNORECASE))
            ):
                warnings_list.append(f"L{lineno}: `{lang}` fence looks like VHDL code")
            elif re.search(r"\b(?:endmodule|always_ff|always_comb)\b|\bmodule\s+\w+\s*\(", code):
                warnings_list.append(f"L{lineno}: `{lang}` fence looks like Verilog/SystemVerilog code")
        elif lg in ("lisp", "scheme", "clojure"):
            if re.search(r"^\s*#include\s*[<\"']|\b(?:int\s+main|uint(?:8|16|32|64)_t|printf)\s*\(", code, flags=re.MULTILINE):
                warnings_list.append(f"L{lineno}: `{lang}` fence looks like C/C++ code")
        elif lg in ("matlab", "octave"):
            if re.search(r"^\s*#include\s*[<\"']|\b(?:int\s+main|malloc|printf)\s*\(", code, flags=re.MULTILINE):
                warnings_list.append(f"L{lineno}: `{lang}` fence looks like C/C++ code")
        elif lg in ("ini", "toml", "cfg"):
            asm_lines = sum(1 for ln in lines_buf if _riscv_line_re.match(ln))
            if asm_lines >= 2:
                warnings_list.append(f"L{lineno}: `{lang}` fence looks like RISC-V/MIPS Assembly")

        # 2. `verilog` tag used on SystemVerilog (`always_ff` / `always_comb` / `always_latch` / `logic`)
        if lg == "verilog" and re.search(r"\b(?:always_ff|always_comb|always_latch|logic)\b", code):
            warnings_list.append(
                f"L{lineno}: `verilog` fence uses SystemVerilog constructs (`logic`/`always_ff`/`always_comb`); use `systemverilog`"
            )

        # 3. Mashed dual-language fences (SystemVerilog + VHDL, or High-Level Code + RISC-V Assembly)
        has_sv = bool(re.search(r"\b(?:module\s+\w+|always_ff|always_comb|endmodule)\b", code))
        has_vhdl = bool(
            re.search(
                r"\b(?:library\s+IEEE|std_logic|architecture\s+\w+\s+of|entity\s+\w+\s+is)\b",
                code,
                flags=re.IGNORECASE,
            )
        )
        if (
            re.search(r"^\s*SystemVerilog\s{2,}VHDL\s*$", code, flags=re.MULTILINE | re.IGNORECASE)
            or (has_sv and has_vhdl)
        ):
            warnings_list.append(
                f"L{lineno}: mashed dual-language fence combining SystemVerilog + VHDL (split into paired fences)"
            )

        has_c = bool(
            re.search(
                r"^\s*#include\s*[<\"']|\b(?:int|void|char|uint\d+_t)\s+\w+\s*[=(;]",
                code,
                flags=re.MULTILINE,
            )
        )
        asm_count = sum(1 for ln in lines_buf if _riscv_line_re.match(ln))
        if (
            (
                re.search(r"High-Level\s+Code", code, flags=re.IGNORECASE)
                and re.search(r"RISC-V\s+Assembly", code, flags=re.IGNORECASE)
            )
            or (has_c and asm_count >= 2)
        ):
            warnings_list.append(
                f"L{lineno}: mashed dual-language fence combining High-Level C + RISC-V Assembly (split into paired fences)"
            )

        # 4. Duplicate language header line inside fence (e.g. bare `SystemVerilog`, `VHDL`, `High-Level Code`)
        first_nonempty = next((ln for ln in lines_buf if ln.strip()), "")
        if first_nonempty and _dup_hdr_re.match(first_nonempty):
            warnings_list.append(
                f"L{lineno}: duplicate language header line `{first_nonempty.strip()}` inside code fence"
            )

        # 5. OCR character artifacts (`U+2009`, en-dash `–`, spaced `= =`) inside HDL / C / ASM fences
        is_code_fence = (lg in _hdl_c_langs) or has_sv or has_vhdl or has_c
        if is_code_fence:
            if "\u2009" in code:
                warnings_list.append(f"L{lineno}: Unicode thin space `U+2009` inside `{lang or 'code'}` fence")
            if "\u2013" in code:
                warnings_list.append(f"L{lineno}: Unicode en-dash `–` (`U+2013`) inside `{lang or 'code'}` fence")
            if lg in ("systemverilog", "sv", "verilog", "vhdl", "c", "cpp", "c++") or has_sv or has_vhdl or has_c:
                if re.search(r"(?<![=!<>])=\s+=(?!=)", code):
                    warnings_list.append(f"L{lineno}: spaced `= =` operator inside `{lang or 'code'}` fence")

    for offset, line in enumerate(body.splitlines()):
        lineno = start_line + offset
        unquoted = re.sub(r"^(?:\s*>\s?)+", "", line)
        stripped = unquoted.lstrip()
        m_open = re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", stripped)
        if not in_fence and m_open:
            in_fence = True
            fence_char = m_open.group(1)[0]
            fence_len = len(m_open.group(1))
            fence_lang = m_open.group(2).strip()
            fence_line = lineno
            code_lines = []
            continue
        if in_fence:
            if re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped):
                _inspect_block(fence_line, fence_lang, code_lines)
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_lang = ""
                code_lines = []
                continue
            code_lines.append(unquoted)

    if warnings_list:
        return CheckItem(
            name="suspicious_code_fence_langs",
            passed=False,
            severity="warning",
            message=f"Found {len(warnings_list)} code fence issue(s) (mis-labeled tags, mashed dual-language fences, or OCR artifacts).",
            details=warnings_list[:30],
        )
    return CheckItem(
        name="suspicious_code_fence_langs",
        passed=True,
        severity="warning",
        message="No suspicious code-fence language tags or OCR artifacts detected.",
    )


def _check_code_fence_hygiene(
    lines: Sequence[tuple[int, str]] | Sequence[str],
) -> CheckItem:
    """Warn on code-fence hygiene defects:
      (a) unbalanced `{` vs `}` braces in `c` / `cpp` / `systemverilog` / `verilog` fences
          (ignoring string/char literals and `//` / `/* */` comments)
      (b) Unicode minus sign `−` (`U+2212`) inside code fences
    """
    numbered: list[tuple[int, str]] = []
    for idx, item in enumerate(lines, start=1):
        if isinstance(item, tuple):
            numbered.append(item)
        else:
            numbered.append((idx, item))

    brace_langs = frozenset({"c", "cpp", "c++", "systemverilog", "sv", "verilog"})
    c_like_char_langs = frozenset({"c", "cpp", "c++"})
    issues: list[str] = []

    def _check_braces(code: str, *, allow_char_literal: bool) -> tuple[int, int, int]:
        """Return `(open_count, close_count, min_depth)` ignoring comments & string/char literals."""
        open_cnt = 0
        close_cnt = 0
        depth = 0
        min_depth = 0
        i = 0
        n = len(code)
        while i < n:
            ch = code[i]
            nxt = code[i + 1] if i + 1 < n else ""
            # Single-line comment `// ... \n`
            if ch == "/" and nxt == "/":
                nl = code.find("\n", i + 2)
                i = n if nl == -1 else nl + 1
                continue
            # Multi-line comment `/* ... */`
            if ch == "/" and nxt == "*":
                end = code.find("*/", i + 2)
                i = n if end == -1 else end + 2
                continue
            # Double-quoted string literal `"..."`
            if ch == '"':
                i += 1
                while i < n:
                    if code[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if code[i] == '"':
                        i += 1
                        break
                    if code[i] == "\n":
                        break
                    i += 1
                continue
            # Single-quoted char literal `'...'` (C/C++ only; SV/Verilog uses `'` for sized/fill/pattern literals)
            if ch == "'" and allow_char_literal:
                i += 1
                while i < n:
                    if code[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if code[i] == "'":
                        i += 1
                        break
                    if code[i] == "\n":
                        break
                    i += 1
                continue
            if ch == "{":
                open_cnt += 1
                depth += 1
            elif ch == "}":
                close_cnt += 1
                depth -= 1
                if depth < min_depth:
                    min_depth = depth
            i += 1
        return open_cnt, close_cnt, min_depth

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lang = ""
    fence_line = 0
    code_buf: list[tuple[int, str]] = []

    def _inspect_fence(f_line: int, lang: str, buf: list[tuple[int, str]]) -> None:
        if not buf:
            return
        lg = lang.lower()
        # (b) Unicode minus sign U+2212 inside any code fence
        for cln, cline in buf:
            if "\u2212" in cline:
                issues.append(
                    f"L{cln}: Unicode minus sign `−` (`U+2212`) inside `{lang or 'code'}` fence (use ASCII `-`)"
                )
        # (a) Unbalanced `{` vs `}` braces in C / C++ / SystemVerilog / Verilog fences
        if lg in brace_langs:
            code_text = "\n".join(c for _, c in buf)
            opens, closes, min_d = _check_braces(
                code_text, allow_char_literal=(lg in c_like_char_langs)
            )
            if opens != closes or min_d < 0:
                issues.append(
                    f"L{f_line}: unbalanced braces in `{lang}` fence (`{{`: {opens}, `}}`: {closes})"
                )

    for lineno, raw_line in numbered:
        unquoted = re.sub(r"^(?:\s*>\s?)+", "", raw_line)
        stripped = unquoted.lstrip()
        m_open = re.match(r"^(`{3,}|~{3,})\s*([^\s`~]*)\s*$", stripped)
        if not in_fence and m_open:
            in_fence = True
            fence_char = m_open.group(1)[0]
            fence_len = len(m_open.group(1))
            fence_lang = m_open.group(2).strip()
            fence_line = lineno
            code_buf = []
            continue
        if in_fence:
            if re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped):
                _inspect_fence(fence_line, fence_lang, code_buf)
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_lang = ""
                code_buf = []
                continue
            code_buf.append((lineno, unquoted))

    if issues:
        return CheckItem(
            name="code_fence_hygiene",
            passed=False,
            severity="warning",
            message=f"Found {len(issues)} code-fence hygiene issue(s) (unbalanced braces or U+2212 minus).",
            details=issues[:30],
        )
    return CheckItem(
        name="code_fence_hygiene",
        passed=True,
        severity="warning",
        message="All checked code fences have balanced braces and zero U+2212 minus signs.",
    )


_BANNED_VI_CALQUES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("tiểu hạng", re.compile(r"\btiểu\s+hạng\b", flags=re.IGNORECASE), "minterm"),
    ("đại hạng", re.compile(r"\bđại\s+hạng\b", flags=re.IGNORECASE), "maxterm"),
    ("hạng ngụ ý", re.compile(r"\bhạng\s+ngụ\s+ý\b", flags=re.IGNORECASE), "implicant"),
    ("hạng tối thiểu", re.compile(r"\bhạng\s+tối\s+thiểu\b", flags=re.IGNORECASE), "minterm"),
    ("được khẳng định", re.compile(r"\bđược\s+khẳng\s+định\b", flags=re.IGNORECASE), "tích cực / được kích hoạt (asserted)"),
    ("hủy khẳng định", re.compile(r"\bhủy\s+khẳng\s+định\b", flags=re.IGNORECASE), "không tích cực / ngừng kích hoạt (deasserted)"),
    ("hiểm họa", re.compile(r"\bhiểm\s+họa\b", flags=re.IGNORECASE), "hazard"),
    ("bàn kiểm thử", re.compile(r"\bbàn\s+kiểm\s+thử\b", flags=re.IGNORECASE), "testbench"),
    ("phân đoạn văn bản", re.compile(r"\bphân\s+đoạn\s+văn\s+bản\b", flags=re.IGNORECASE), "text segment"),
    ("đường ống hóa", re.compile(r"\bđường\s+ống\s+hóa\b", flags=re.IGNORECASE), "pipelining / pipeline"),
    ("bit bẩn", re.compile(r"\bbit\s+bẩn\b", flags=re.IGNORECASE), "dirty bit"),
    ("phạt trượt", re.compile(r"\bphạt\s+trượt\b", flags=re.IGNORECASE), "miss penalty"),
    ("một-nóng/một nóng", re.compile(r"\bmột[\s-]nóng\b", flags=re.IGNORECASE), "one-hot"),
    ("đẩy bong bóng", re.compile(r"\bđẩy\s+bong\s+bóng\b", flags=re.IGNORECASE), "bubble pushing (mạch tổ hợp) / chèn bubble (pipeline)"),
    ("cộng nhớ gợn sóng", re.compile(r"\bcộng\s+nhớ\s+gợn\s+sóng\b", flags=re.IGNORECASE), "bộ cộng ripple-carry"),
    ("đầu nhỏ", re.compile(r"\bđầu\s+nhỏ\b", flags=re.IGNORECASE), "little-endian"),
    ("đầu lớn", re.compile(r"\bđầu\s+lớn\b", flags=re.IGNORECASE), "big-endian"),
    ("tệp thanh ghi", re.compile(r"\btệp\s+thanh\s+ghi\b", flags=re.IGNORECASE), "tập thanh ghi / register file"),
    ("danh sách nhạy cảm", re.compile(r"\bdanh\s+sách\s+nhạy\s+cảm\b", flags=re.IGNORECASE), "sensitivity list / danh sách độ nhạy"),
)


def _check_terminology_calques(non_code: list[tuple[int, str]]) -> CheckItem:
    """Warn on banned Vietnamese engineering calques and intra-file terminology drift."""
    warnings_list: list[str] = []
    in_display_math = False
    clean_lines: list[tuple[int, str]] = []

    for lineno, raw in non_code:
        unquoted = re.sub(r"^(?:\s*>\s?)+", "", raw).strip()
        if in_display_math:
            if _mask_escaped_dollars(unquoted).endswith("$$"):
                in_display_math = False
            continue
        if unquoted.startswith("$$"):
            masked = _mask_escaped_dollars(unquoted)
            if masked == "$$" or masked.find("$$", 2) == -1:
                in_display_math = True
                continue
        clean = _strip_inline_math(_strip_inline_code(raw))
        clean_lines.append((lineno, clean))

    # 1. Banned Vietnamese calques
    for label, pat, suggestion in _BANNED_VI_CALQUES:
        hit_lines = [lineno for lineno, txt in clean_lines if pat.search(txt)]
        if hit_lines:
            sample = ", ".join(f"L{ln}" for ln in hit_lines[:5])
            extra = f" (+{len(hit_lines) - 5} more)" if len(hit_lines) > 5 else ""
            warnings_list.append(
                f"Banned calque `{label}` ({len(hit_lines)}x at {sample}{extra}) -> use `{suggestion}`"
            )

    # 2. Intra-file terminology drift
    full_clean = "\n".join(txt for _, txt in clean_lines)
    has_chan_ly = bool(re.search(r"\bbảng\s+chân\s+lý\b", full_clean, flags=re.IGNORECASE))
    has_chan_tri = bool(re.search(r"\bbảng\s+chân\s+trị\b", full_clean, flags=re.IGNORECASE))
    if has_chan_ly and has_chan_tri:
        warnings_list.append(
            "Intra-file terminology drift: mixes `bảng chân lý` and `bảng chân trị` (pick one consistently)"
        )

    has_bo_nho_dem = bool(re.search(r"\bbộ\s+nhớ\s+đệm\b", full_clean, flags=re.IGNORECASE))
    # Ignore parenthetical intro `bộ nhớ đệm (cache)` when checking for standalone `cache` drift
    without_cache_gloss = re.sub(
        r"\bbộ\s+nhớ\s+đệm\s*\(\s*cache\s*\)",
        "bộ nhớ đệm",
        full_clean,
        flags=re.IGNORECASE,
    )
    has_cache = bool(re.search(r"\bcache\b", without_cache_gloss, flags=re.IGNORECASE))
    if has_bo_nho_dem and has_cache:
        warnings_list.append(
            "Intra-file terminology drift: mixes `bộ nhớ đệm` and `cache` (use `cache` consistently)"
        )

    if warnings_list:
        return CheckItem(
            name="terminology_calques",
            passed=False,
            severity="warning",
            message=f"Found {len(warnings_list)} Vietnamese terminology calque/drift warning(s).",
            details=warnings_list[:30],
        )
    return CheckItem(
        name="terminology_calques",
        passed=True,
        severity="warning",
        message="0 banned Vietnamese engineering calques or intra-file terminology drift.",
    )


# ---------------------------------------------------------------------------
# Layout Anomaly Warning Radar (Layer 1 — severity="warning" ONLY)
# ---------------------------------------------------------------------------

_LAYOUT_CAPTION_NUM_ORDER_RE = re.compile(
    r"^(?P<prefix>e?(?:[A-Z]|\d+))[.\-](?P<rest>\d+(?:[.\-]\d+)*)(?P<suffix>[a-z])?$"
)
_LAYOUT_CAPTION_SINGLE_NUM_RE = re.compile(r"^(?P<n>\d+)(?P<suffix>[a-z])?$")
_LAYOUT_EXPLICIT_CAP_RE = re.compile(
    r"^(?:\*+|(?:Hình|HÌNH|Figure|Fig\.?|Bảng|BẢNG|Table)\s+\S+\s*:)"
)
_LAYOUT_BIT_RULER_LABEL_RE = re.compile(r"^(?:bits?|bit\s*#?|vị\s*trí)\s*:?$", flags=re.IGNORECASE)
_LAYOUT_ELLIPSIS_RE = re.compile(r"^(?:\.{2,}|…+|—+|-+|–+)$")

_LAYOUT_MEDIA_BEFORE_CAP = frozenset({"image", "sublabel", "gfm_table", "html_table", "math", "code"})
_LAYOUT_MEDIA_AFTER_FIG_CAP = frozenset({"image", "gfm_table", "html_table", "code"})
_LAYOUT_MEDIA_AFTER_TBL_CAP = frozenset({"image", "gfm_table", "html_table"})
_LAYOUT_CAP_KINDS = frozenset({"fig_caption", "table_caption"})


@dataclass
class _LayoutBlock:
    kind: str
    start_line: int
    end_line: int
    q_depth: int
    is_data_table: bool = False
    caption: Optional[tuple[str, str, str]] = None
    lines: list[tuple[int, str]] = field(default_factory=list)


def _layout_quote_depth_and_unquote(line: str) -> tuple[int, str]:
    s = line.lstrip()
    if not s.startswith(">"):
        return 0, line
    depth = 0
    rest = line
    while True:
        qm = re.match(r"^\s*>\s?", rest)
        if not qm:
            break
        depth += 1
        rest = rest[qm.end() :]
    return depth, rest


def _parse_caption_order_key(num: str) -> Optional[tuple[str, tuple[tuple[int, ...], str]]]:
    """Parse caption number into ``(chapter_prefix, (numeric_parts_tuple, suffix))``."""
    s = num.strip()
    m = _LAYOUT_CAPTION_NUM_ORDER_RE.match(s)
    if m:
        parts = tuple(int(p) for p in re.split(r"[.\-]", m.group("rest")))
        return m.group("prefix"), (parts, m.group("suffix") or "")
    m2 = _LAYOUT_CAPTION_SINGLE_NUM_RE.match(s)
    if m2:
        return "", ((int(m2.group("n")),), m2.group("suffix") or "")
    return None


def _is_bit_ruler_line(unquoted: str) -> bool:
    """Return True if a short standalone non-table line is a bit-field ruler (>=6 consecutive ints)."""
    s = unquoted.strip()
    if not s or len(s) > 240:
        return False
    if "|" in s or s.startswith("#") or re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", s):
        return False
    if _parse_figure_caption(s) is not None or _parse_table_caption(s) is not None:
        return False

    cleaned = re.sub(r"[*_`$]+", " ", s)
    tokens = cleaned.split()
    if len(tokens) < 6:
        return False

    # Allow at most one leading label token (e.g. `Bit:`) and optional ellipsis separators
    idx = 0
    if _LAYOUT_BIT_RULER_LABEL_RE.match(tokens[0]):
        idx = 1

    nums: list[int] = []
    for tok in tokens[idx:]:
        if _LAYOUT_ELLIPSIS_RE.match(tok):
            # Break consecutive run across ellipsis by inserting a sentinel
            nums.append(-10**9)
            continue
        if re.fullmatch(r"\d+", tok):
            nums.append(int(tok))
            continue
        return False

    # Require >= 6 consecutive descending (-1) or ascending (+1) integers
    run_asc = 1
    run_desc = 1
    for j in range(1, len(nums)):
        prev_v, cur_v = nums[j - 1], nums[j]
        if prev_v < 0 or cur_v < 0:
            run_asc = 1
            run_desc = 1
            continue
        if cur_v == prev_v + 1:
            run_asc += 1
            run_desc = 1
        elif cur_v == prev_v - 1:
            run_desc += 1
            run_asc = 1
        else:
            run_asc = 1
            run_desc = 1
        if run_asc >= 6 or run_desc >= 6:
            return True
    return False


def _line_has_image_ref(raw_line: str) -> bool:
    clean = _strip_inline_code(raw_line)
    if _extract_md_image_srcs(clean):
        return True
    if re.search(r"<img\b", clean, flags=re.IGNORECASE):
        return True
    return False


def _tokenize_layout_blocks(numbered_lines: list[tuple[int, str]]) -> list[_LayoutBlock]:
    """Tokenize Markdown lines into structural blocks while masking fenced code blocks."""
    blocks: list[_LayoutBlock] = []
    n = len(numbered_lines)
    i = 0

    def _starts_structural_block(idx: int, expected_q: int) -> bool:
        if idx >= n:
            return True
        _, r_ln = numbered_lines[idx]
        qd, uraw = _layout_quote_depth_and_unquote(r_ln)
        u = uraw.strip()
        if qd != expected_q or not u:
            return True
        if re.match(r"^(`{3,}|~{3,})", u):
            return True
        if u.startswith("$$"):
            masked = _mask_escaped_dollars(u)
            if masked == "$$":
                return True
            cp = masked.find("$$", 2)
            if cp == -1 or masked[cp + 2 :].strip() == "":
                return True
        if re.match(r"^#{1,6}\s+\S", u):
            return True
        if re.match(r"^(?:[-*_]\s*){3,}$", u) and not u.startswith("|"):
            return True
        if qd > 0 and re.match(r"^\[![A-Za-z0-9_-]+\]", u):
            return True
        if re.match(r"^<table\b", u, flags=re.IGNORECASE):
            return True
        if "|" in u and idx + 1 < n:
            nq, nuraw = _layout_quote_depth_and_unquote(numbered_lines[idx + 1][1])
            if nq == expected_q and _is_gfm_separator(nuraw.strip()) is not None:
                return True
        if _parse_img_markdown(u) is not None:
            return True
        if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", u):
            return True
        if qd == 0 and re.match(r"^\[\^[^\]]+\]:", u):
            return True
        return False

    while i < n:
        lineno, raw = numbered_lines[i]
        q_depth, unquoted_raw = _layout_quote_depth_and_unquote(raw)
        unquoted = unquoted_raw.strip()

        if not unquoted:
            i += 1
            continue

        # 1. Fenced code block (mask entire interior cleanly)
        fm = re.match(r"^(`{3,}|~{3,})", unquoted)
        if fm:
            ch = fm.group(1)[0]
            flen = len(fm.group(1))
            start_ln = lineno
            end_ln = lineno
            i += 1
            while i < n:
                cln, craw = numbered_lines[i]
                _, curaw = _layout_quote_depth_and_unquote(craw)
                cu = curaw.lstrip()
                end_ln = cln
                i += 1
                if re.match(rf"^{re.escape(ch)}{{{flen},}}\s*$", cu):
                    break
            blocks.append(_LayoutBlock("code", start_ln, end_ln, q_depth))
            continue

        # 2. Standalone display math block ($$ ... $$)
        if unquoted.startswith("$$"):
            masked = _mask_escaped_dollars(unquoted)
            close_pos = -1 if masked == "$$" else masked.find("$$", 2)
            if masked == "$$" or close_pos == -1:
                start_ln = lineno
                end_ln = lineno
                i += 1
                while i < n:
                    mln, mraw = numbered_lines[i]
                    _, muraw = _layout_quote_depth_and_unquote(mraw)
                    mu = muraw.strip()
                    end_ln = mln
                    i += 1
                    if mu == "$$" or _mask_escaped_dollars(mu).endswith("$$"):
                        break
                blocks.append(_LayoutBlock("math", start_ln, end_ln, q_depth))
                continue
            if close_pos != -1 and masked[close_pos + 2 :].strip() == "":
                blocks.append(_LayoutBlock("math", lineno, lineno, q_depth))
                i += 1
                continue

        # 3. Heading
        if re.match(r"^#{1,6}\s+\S", unquoted):
            blocks.append(_LayoutBlock("heading", lineno, lineno, q_depth))
            i += 1
            continue

        # 4. Horizontal rule
        if re.match(r"^(?:[-*_]\s*){3,}$", unquoted) and not unquoted.startswith("|"):
            blocks.append(_LayoutBlock("hr", lineno, lineno, q_depth))
            i += 1
            continue

        # 5. Callout header (`> [!type] ...`)
        if q_depth > 0 and re.match(r"^\[![A-Za-z0-9_-]+\]", unquoted):
            blocks.append(_LayoutBlock("callout_header", lineno, lineno, q_depth))
            i += 1
            continue

        # 6. Footnote definition
        if q_depth == 0 and re.match(r"^\[\^[^\]]+\]:", unquoted):
            start_ln = lineno
            end_ln = lineno
            i += 1
            while i < n and (numbered_lines[i][1].startswith("    ") or numbered_lines[i][1].startswith("\t")):
                end_ln = numbered_lines[i][0]
                i += 1
            blocks.append(_LayoutBlock("footnote", start_ln, end_ln, q_depth))
            continue

        # 7. Raw HTML <table>...</table> block
        if re.match(r"^<table\b", unquoted, flags=re.IGNORECASE):
            has_close = False
            for k in range(i, n):
                kq, kuraw = _layout_quote_depth_and_unquote(numbered_lines[k][1])
                if q_depth > 0 and kq < q_depth:
                    break
                if "</table" in kuraw.lower():
                    has_close = True
                    break
            if has_close:
                start_ln = lineno
                end_ln = lineno
                depth_tbl = 0
                has_img = False
                while i < n:
                    tln, traw = numbered_lines[i]
                    _, turaw = _layout_quote_depth_and_unquote(traw)
                    tu = turaw.strip()
                    if _line_has_image_ref(tu):
                        has_img = True
                    depth_tbl += len(re.findall(r"<table\b", tu, flags=re.IGNORECASE))
                    depth_tbl -= len(re.findall(r"</table\s*>", tu, flags=re.IGNORECASE))
                    end_ln = tln
                    i += 1
                    if depth_tbl <= 0:
                        break
                blocks.append(
                    _LayoutBlock(
                        "html_table",
                        start_ln,
                        end_ln,
                        q_depth,
                        is_data_table=not has_img,
                    )
                )
                continue

        # 8. GFM table (data table vs figure-grid table containing `![` or `<img`)
        if "|" in unquoted and i + 1 < n:
            nq, nuraw = _layout_quote_depth_and_unquote(numbered_lines[i + 1][1])
            if nq == q_depth and _is_gfm_separator(nuraw.strip()) is not None:
                start_ln = lineno
                end_ln = numbered_lines[i + 1][0]
                has_img = _line_has_image_ref(unquoted)
                i += 2
                while i < n:
                    rln, rraw = numbered_lines[i]
                    rq, ruraw = _layout_quote_depth_and_unquote(rraw)
                    ru = ruraw.strip()
                    if rq != q_depth or not ru or "|" not in ru:
                        break
                    if _line_has_image_ref(ru):
                        has_img = True
                    end_ln = rln
                    i += 1
                blocks.append(
                    _LayoutBlock(
                        "gfm_table",
                        start_ln,
                        end_ln,
                        q_depth,
                        is_data_table=not has_img,
                    )
                )
                continue

        # 9. Standalone image
        if _parse_img_markdown(unquoted) is not None:
            blocks.append(_LayoutBlock("image", lineno, lineno, q_depth))
            i += 1
            continue

        # 10. Sub-label immediately following an image (keeps image+sublabel grouped)
        if (
            blocks
            and blocks[-1].kind == "image"
            and blocks[-1].q_depth == q_depth
            and _parse_sublabel_line(unquoted) is not None
        ):
            blocks.append(_LayoutBlock("sublabel", lineno, lineno, q_depth))
            i += 1
            continue

        # 11. List block
        if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", unquoted):
            start_ln = lineno
            end_ln = lineno
            i += 1
            while i < n:
                lln, lraw = numbered_lines[i]
                lq, luraw = _layout_quote_depth_and_unquote(lraw)
                lu = luraw.strip()
                if lq != q_depth or not lu:
                    break
                if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", lu) or luraw.startswith(("  ", "\t")):
                    end_ln = lln
                    i += 1
                else:
                    break
            blocks.append(_LayoutBlock("list", start_ln, end_ln, q_depth))
            continue

        # 12. Standalone figure or table caption
        fig_cap = _parse_figure_caption(unquoted)
        tbl_cap = _parse_table_caption(unquoted) if fig_cap is None else None
        if fig_cap is not None or tbl_cap is not None:
            is_explicit = bool(_LAYOUT_EXPLICIT_CAP_RE.match(unquoted))
            next_continues_prose = (
                not is_explicit
                and i + 1 < n
                and not _starts_structural_block(i + 1, q_depth)
                and _parse_figure_caption(_layout_quote_depth_and_unquote(numbered_lines[i + 1][1])[1].strip()) is None
                and _parse_table_caption(_layout_quote_depth_and_unquote(numbered_lines[i + 1][1])[1].strip()) is None
            )
            looks_long_prose = (not is_explicit) and len(unquoted) > 140 and ". " in unquoted
            if not next_continues_prose and not looks_long_prose:
                cap_kind = "fig_caption" if fig_cap is not None else "table_caption"
                blocks.append(
                    _LayoutBlock(
                        cap_kind,
                        lineno,
                        lineno,
                        q_depth,
                        caption=fig_cap or tbl_cap,
                    )
                )
                i += 1
                continue

        # 13. Prose paragraph (collecting consecutive non-blank prose lines)
        start_ln = lineno
        end_ln = lineno
        prose_lines: list[tuple[int, str]] = [(lineno, unquoted)]
        i += 1
        while i < n:
            if _starts_structural_block(i, q_depth):
                break
            pln, praw = numbered_lines[i]
            _, puraw = _layout_quote_depth_and_unquote(praw)
            pu = puraw.strip()
            # Stop before an explicitly formatted caption line so tight captions remain distinct
            if _LAYOUT_EXPLICIT_CAP_RE.match(pu) and (
                _parse_figure_caption(pu) is not None or _parse_table_caption(pu) is not None
            ):
                break
            prose_lines.append((pln, pu))
            end_ln = pln
            i += 1
        blocks.append(_LayoutBlock("prose", start_ln, end_ln, q_depth, lines=prose_lines))

    return blocks


def _check_layout_anomalies(
    lines: Sequence[tuple[int, str]] | Sequence[str],
) -> CheckItem:
    """Warn on 5 universal MinerU layout-corruption signals (always ``severity='warning'``).

    Signals detected (with fenced code blocks cleanly masked):
      (a) Consecutive captions without intervening media/table/math/code
      (b) Consecutive data tables with no caption between them
      (c) Out-of-order / reversed figure or table caption numbering within same prefix
      (d) Detached bit-ruler integer line immediately above or below a table
      (e) Prose-wedged uncaptioned image followed within 1-2 prose paragraphs by an orphan caption
    """
    numbered: list[tuple[int, str]] = []
    for idx, item in enumerate(lines, start=1):
        if isinstance(item, tuple):
            numbered.append(item)
        else:
            numbered.append((idx, item))

    blocks = _tokenize_layout_blocks(numbered)
    nb = len(blocks)
    issues: list[str] = []

    # (a) Consecutive captions without intervening media/table/math/code
    idx = 0
    while idx < nb:
        if blocks[idx].kind not in _LAYOUT_CAP_KINDS:
            idx += 1
            continue
        q = blocks[idx].q_depth
        end = idx + 1
        while end < nb and blocks[end].kind in _LAYOUT_CAP_KINDS and blocks[end].q_depth == q:
            end += 1
        run_len = end - idx
        if run_len >= 2:
            exempt = False
            if run_len == 2:
                c1, c2 = blocks[idx], blocks[idx + 1]
                prev_ok = (
                    idx > 0
                    and blocks[idx - 1].q_depth == q
                    and blocks[idx - 1].kind in _LAYOUT_MEDIA_BEFORE_CAP
                    and c1.kind == "fig_caption"
                )
                next_allowed = (
                    _LAYOUT_MEDIA_AFTER_FIG_CAP
                    if c2.kind == "fig_caption"
                    else _LAYOUT_MEDIA_AFTER_TBL_CAP
                )
                next_ok = (
                    end < nb
                    and blocks[end].q_depth == q
                    and blocks[end].kind in next_allowed
                )
                exempt = prev_ok and next_ok
            if not exempt:
                labels = [
                    f"{b.caption[0]} {b.caption[1]} (L{b.start_line})"
                    if b.caption
                    else f"L{b.start_line}"
                    for b in blocks[idx:end]
                ]
                if run_len == 2:
                    issues.append(
                        f"L{blocks[idx].start_line}, L{blocks[idx + 1].start_line}: "
                        f"[consecutive_captions] {labels[0]} followed directly by {labels[1]} "
                        f"without intervening media/table/math"
                    )
                else:
                    issues.append(
                        f"L{blocks[idx].start_line}-L{blocks[end - 1].start_line}: "
                        f"[consecutive_captions] {run_len} consecutive captions ({', '.join(labels)}) "
                        f"without intervening media/table/math"
                    )
        idx = end

    # (b) Consecutive data tables missing a caption (skipping figure-grid tables, and
    #     exempting table 1 with top `Bảng` caption + table 2 with bottom `Hình` caption)
    for k in range(nb - 1):
        b1, b2 = blocks[k], blocks[k + 1]
        if b1.is_data_table and b2.is_data_table and b1.q_depth == b2.q_depth:
            t1_has_top_tbl_cap = (
                k > 0
                and blocks[k - 1].q_depth == b1.q_depth
                and blocks[k - 1].kind == "table_caption"
            )
            t2_has_bottom_fig_cap = (
                k + 2 < nb
                and blocks[k + 2].q_depth == b2.q_depth
                and blocks[k + 2].kind == "fig_caption"
            )
            if t1_has_top_tbl_cap and t2_has_bottom_fig_cap:
                continue
            issues.append(
                f"L{b1.start_line}, L{b2.start_line}: [consecutive_data_tables] "
                f"Two consecutive data tables (L{b1.start_line} and L{b2.start_line}) with no caption between them"
            )

    # (c) Out-of-order / reversed caption numbering within the same chapter prefix
    last_seen_cap: dict[tuple[str, str], tuple[tuple[tuple[int, ...], str], str, int]] = {}
    for b in blocks:
        if b.kind not in _LAYOUT_CAP_KINDS or b.caption is None:
            continue
        ckind, cnum, _ = b.caption
        parsed_key = _parse_caption_order_key(cnum)
        if parsed_key is None:
            continue
        prefix, order_key = parsed_key
        category = "table" if b.kind == "table_caption" else "figure"
        group_id = (category, prefix)
        cur_label = f"{ckind} {cnum}"
        if group_id in last_seen_cap:
            prev_key, prev_label, prev_ln = last_seen_cap[group_id]
            if order_key < prev_key:
                issues.append(
                    f"L{b.start_line}: [out_of_order_caption] "
                    f"{prev_label} (L{prev_ln}) appears before {cur_label} (L{b.start_line})"
                )
        last_seen_cap[group_id] = (order_key, cur_label, b.start_line)

    # (d) Detached bit-ruler line immediately above or below a table
    reported_rulers: set[int] = set()
    for k, b in enumerate(blocks):
        if b.kind not in ("gfm_table", "html_table"):
            continue
        q = b.q_depth
        # Check above (immediately adjacent, or 1 caption block away)
        above_candidates = [k - 1]
        if k >= 2 and blocks[k - 1].q_depth == q and blocks[k - 1].kind in _LAYOUT_CAP_KINDS:
            above_candidates.append(k - 2)
        for ci in above_candidates:
            if ci >= 0 and blocks[ci].q_depth == q and blocks[ci].kind == "prose" and blocks[ci].lines:
                cand_ln, cand_txt = blocks[ci].lines[-1]
                if _is_bit_ruler_line(cand_txt) and cand_ln not in reported_rulers:
                    reported_rulers.add(cand_ln)
                    issues.append(
                        f"L{cand_ln}: [detached_bit_ruler] Standalone integer sequence above table "
                        f"at L{b.start_line}: {cand_txt[:80]!r}"
                    )
        # Check below (immediately adjacent, or 1 caption block away)
        below_candidates = [k + 1]
        if k + 2 < nb and blocks[k + 1].q_depth == q and blocks[k + 1].kind in _LAYOUT_CAP_KINDS:
            below_candidates.append(k + 2)
        for ci in below_candidates:
            if ci < nb and blocks[ci].q_depth == q and blocks[ci].kind == "prose" and blocks[ci].lines:
                cand_ln, cand_txt = blocks[ci].lines[0]
                if _is_bit_ruler_line(cand_txt) and cand_ln not in reported_rulers:
                    reported_rulers.add(cand_ln)
                    issues.append(
                        f"L{cand_ln}: [detached_bit_ruler] Standalone integer sequence below table "
                        f"at L{b.start_line}: {cand_txt[:80]!r}"
                    )

    # (e) Prose-wedged uncaptioned image + orphan figure caption within 1-2 prose paragraphs
    k = 0
    while k < nb:
        if blocks[k].kind != "image":
            k += 1
            continue
        q = blocks[k].q_depth
        img_start_ln = blocks[k].start_line
        # Check if image already has a top caption (not attached as bottom caption of earlier media)
        has_top_cap = False
        if k > 0 and blocks[k - 1].q_depth == q and blocks[k - 1].kind in _LAYOUT_CAP_KINDS:
            prev_is_prev_media_bottom = (
                k >= 2
                and blocks[k - 2].q_depth == q
                and blocks[k - 2].kind in _LAYOUT_MEDIA_BEFORE_CAP
                and blocks[k - 1].kind == "fig_caption"
            )
            if not prev_is_prev_media_bottom:
                has_top_cap = True

        # Advance across stacked standalone images / sublabels in the same figure group
        group_end = k + 1
        while (
            group_end < nb
            and blocks[group_end].q_depth == q
            and blocks[group_end].kind in ("image", "sublabel")
        ):
            group_end += 1

        has_bottom_cap = (
            group_end < nb
            and blocks[group_end].q_depth == q
            and blocks[group_end].kind in _LAYOUT_CAP_KINDS
        )

        if not has_top_cap and not has_bottom_cap:
            p = group_end
            prose_cnt = 0
            while p < nb and prose_cnt < 2 and blocks[p].q_depth == q and blocks[p].kind == "prose":
                prose_cnt += 1
                p += 1
            if (
                1 <= prose_cnt <= 2
                and p < nb
                and blocks[p].q_depth == q
                and blocks[p].kind == "fig_caption"
            ):
                # Do not flag if this caption is a legitimate top caption for a following uncaptioned media block
                is_legit_top_for_next = False
                if (
                    p + 1 < nb
                    and blocks[p + 1].q_depth == q
                    and blocks[p + 1].kind in _LAYOUT_MEDIA_AFTER_FIG_CAP
                ):
                    after_next = p + 2
                    if blocks[p + 1].kind == "image":
                        while (
                            after_next < nb
                            and blocks[after_next].q_depth == q
                            and blocks[after_next].kind in ("image", "sublabel")
                        ):
                            after_next += 1
                    next_has_bottom_cap = (
                        after_next < nb
                        and blocks[after_next].q_depth == q
                        and blocks[after_next].kind == "fig_caption"
                    )
                    if not next_has_bottom_cap:
                        is_legit_top_for_next = True

                if not is_legit_top_for_next:
                    cap_blk = blocks[p]
                    cap_label = (
                        f"{cap_blk.caption[0]} {cap_blk.caption[1]}"
                        if cap_blk.caption
                        else f"L{cap_blk.start_line}"
                    )
                    issues.append(
                        f"L{img_start_ln} -> L{cap_blk.start_line}: [prose_wedged_image_caption] "
                        f"Uncaptioned image at L{img_start_ln} separated by {prose_cnt} prose paragraph(s) "
                        f"from orphan caption {cap_label} at L{cap_blk.start_line}"
                    )

        k = group_end

    if issues:
        return CheckItem(
            name="layout_anomalies",
            passed=False,
            severity="warning",
            message=(
                f"Found {len(issues)} potential MinerU layout anomaly(s) "
                f"(inspect source PDF at flagged lines)."
            ),
            details=issues[:50],
        )
    return CheckItem(
        name="layout_anomalies",
        passed=True,
        severity="warning",
        message="0 MinerU layout anomalies detected.",
    )


def _check_unescaped_pipe_in_table_math(non_code: list[tuple[int, str]]) -> CheckItem:
    """Detect raw unescaped `|` inside `$...$` or `$$...$$` math on GFM table rows (including inside callouts)."""
    issues: list[str] = []
    # Identify lines belonging to GFM tables (outer-piped or pipe-less with separator row)
    unquoted_lines = [
        (lineno, raw, re.sub(r"^(?:\s*>\s?)+", "", raw).strip())
        for lineno, raw in non_code
    ]
    n = len(unquoted_lines)
    table_indices: set[int] = set()
    i = 0
    while i < n:
        _, _, u = unquoted_lines[i]
        if "|" in u and i + 1 < n and _is_gfm_sep_line(unquoted_lines[i + 1][2]):
            table_indices.add(i)
            j = i + 2
            while j < n and unquoted_lines[j][2] and "|" in unquoted_lines[j][2]:
                table_indices.add(j)
                j += 1
            i = j
            continue
        if u.startswith("|") and u.endswith("|") and len(u) > 2:
            table_indices.add(i)
        i += 1

    math_span_pat = re.compile(
        r"\$\$((?:\\.|[^$\\])+)\$\$|(?<!\$)\$(?!\$)((?:\\.|[^$\\])+)\$(?!\$)"
    )
    unescaped_pipe_pat = re.compile(r"(?<!\\)(?:\\\\)*\|")

    for idx in sorted(table_indices):
        lineno, _, u = unquoted_lines[idx]
        if _is_gfm_sep_line(u):
            continue
        clean = _strip_inline_code(u)
        masked = _mask_escaped_dollars(clean)
        for m in math_span_pat.finditer(masked):
            expr = m.group(1) if m.group(1) is not None else m.group(2)
            if expr and unescaped_pipe_pat.search(expr):
                delim = "$$" if m.group(1) is not None else "$"
                issues.append(
                    f"L{lineno}: unescaped `|` inside table math `{delim}{expr[:60]}{delim}`"
                )

    if issues:
        return CheckItem(
            name="no_unescaped_pipe_in_table_math",
            passed=False,
            severity="error",
            message=f"Found {len(issues)} unescaped `|` inside table math expression(s).",
            details=issues[:30],
        )
    return CheckItem(
        name="no_unescaped_pipe_in_table_math",
        passed=True,
        severity="error",
        message="0 unescaped `|` characters inside table math.",
    )


def _check_source_parity(
    md_metrics: dict[str, int],
    source_path: Path,
) -> list[CheckItem]:
    src_text = source_path.read_text(encoding="utf-8")
    src_metrics = _count_doc_metrics(src_text)
    checks: list[CheckItem] = []

    for key, label in (
        ("figures", "Figure count"),
        ("tables", "Table count"),
        ("examples", "Example count"),
        ("exercises", "Exercise count"),
        ("images", "Image count"),
    ):
        src_val = src_metrics[key]
        cur_val = md_metrics[key]
        if src_val > 0 and cur_val < src_val:
            checks.append(
                CheckItem(
                    name=f"parity_{key}",
                    passed=False,
                    severity="error",
                    message=f"{label} dropped from {src_val} (source) to {cur_val} (output).",
                )
            )
        else:
            checks.append(
                CheckItem(
                    name=f"parity_{key}",
                    passed=True,
                    severity="error",
                    message=f"{label} parity OK ({cur_val} >= {src_val}).",
                )
            )

    src_len = src_metrics["non_whitespace_chars"]
    cur_len = md_metrics["non_whitespace_chars"]
    ratio = (cur_len / src_len) if src_len > 0 else 1.0
    if src_len > 0 and ratio < 0.80:
        checks.append(
            CheckItem(
                name="parity_content_length",
                passed=False,
                severity="error",
                message=(
                    f"Content length regressed significantly: {cur_len} vs {src_len} chars "
                    f"({ratio:.1%} of source)."
                ),
            )
        )
    else:
        checks.append(
            CheckItem(
                name="parity_content_length",
                passed=True,
                severity="error",
                message=f"Content length non-regression OK ({cur_len} vs {src_len} chars, {ratio:.1%}).",
            )
        )

    return checks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def verify_markdown(
    md_path: Path | str,
    source_path: Path | str | None = None,
    vault_root: Path | str | None = None,
    *,
    check_html_tables: bool = True,
) -> GateReport:
    """Run the independent ``verify-md`` quality gate on a Markdown file."""
    path = nfc_path(md_path).resolve()
    text = path.read_text(encoding="utf-8")
    raw_yaml, body, start_line = _split_frontmatter(text)
    non_code, unclosed_fence_line = _scan_non_code_lines(body, start_line)

    checks: list[CheckItem] = []

    yaml_check, meta = _check_yaml_frontmatter(raw_yaml)
    checks.append(yaml_check)

    checks.append(_check_balanced_code_fences(unclosed_fence_line))

    h1_check, h1_count = _check_single_h1(non_code)
    checks.append(h1_check)

    checks.append(_check_section_continuity(non_code))
    if check_html_tables:
        checks.append(_check_no_raw_html_tables(non_code))
    checks.append(_check_no_html_color_or_highlight(non_code))
    checks.append(_check_no_raw_html_inline_tags(non_code))
    checks.append(_check_balanced_math(non_code))
    checks.append(_check_no_tag_inside_env(non_code))

    vroot = nfc_path(vault_root).resolve() if vault_root is not None else None
    img_check, vault_warn, img_count = _check_image_links(non_code, path.parent, vroot)
    checks.append(img_check)
    if vault_warn is not None:
        checks.append(vault_warn)

    checks.append(_check_unescaped_pipe_in_table_math(non_code))
    checks.append(_check_gfm_table_columns(non_code))
    checks.append(_check_no_broken_boolean_tables(non_code))
    checks.append(_check_dangling_footnotes(non_code))
    checks.append(_check_no_raw_bold_leaks(non_code))
    checks.append(_check_suspicious_code_fence_langs(body, start_line))
    body_numbered = [(start_line + offset, line) for offset, line in enumerate(body.splitlines())]
    checks.append(_check_code_fence_hygiene(body_numbered))
    checks.append(_check_terminology_calques(non_code))
    checks.append(_check_layout_anomalies(body_numbered))

    metrics = _count_doc_metrics(text)
    stats: dict[str, Any] = {
        "file": str(path),
        "title": meta.get("title"),
        "h1_count": h1_count,
        "local_image_links": img_count,
        **metrics,
    }

    if source_path is not None:
        src = nfc_path(source_path).resolve()
        checks.extend(_check_source_parity(metrics, src))
        stats["source_file"] = str(src)

    return GateReport.from_checks(checks, stats=stats)
