"""Independent verification gate for Obsidian textbook Markdown (``verify-md``)."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

from mineru_md.verify.models import CheckItem, GateReport

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    yaml = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_UNIT_AFTER_NUM_RE = re.compile(
    r"^\s*(?:V|mV|kV|A|mA|uA|µA|nA|pA|W|mW|uW|µW|Hz|kHz|MHz|GHz|THz|"
    r"nm|um|µm|mm|cm|m|ps|ns|us|µs|ms|s|fF|pF|nF|uF|µF|Ohm|kOhm|MOhm|Ω|kΩ|MΩ|%)\b",
)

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


def _extract_md_image_srcs(line: str) -> list[str]:
    """Extract all Markdown image destinations (standard, angle-bracket, or spaced) from ``line``."""
    srcs: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        if line[i : i + 2] == "![":
            # Skip Obsidian wikilink ![[...]] here (handled separately)
            if i + 2 < n and line[i + 2] == "[":
                i += 2
                continue
            j = i + 2
            while j < n:
                if line[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if line[j] == "]":
                    break
                j += 1
            if j < n and line[j] == "]" and j + 1 < n and line[j + 1] == "(":
                k = j + 2
                while k < n and line[k] in (" ", "\t"):
                    k += 1
                if k < n and line[k] == "<":
                    end_ang = line.find(">", k + 1)
                    if end_ang != -1:
                        raw = line[k + 1 : end_ang].strip()
                        end_p = line.find(")", end_ang + 1)
                        if end_p != -1 and raw:
                            srcs.append(raw)
                            i = end_p + 1
                            continue
                else:
                    p = k
                    depth = 0
                    while p < n:
                        if line[p] == "\\" and p + 1 < n:
                            p += 2
                            continue
                        if line[p] == "(":
                            depth += 1
                        elif line[p] == ")":
                            if depth == 0:
                                break
                            depth -= 1
                        p += 1
                    if p < n and line[p] == ")":
                        inner = line[k:p].strip()
                        title_m = re.match(r"^(.*?)\s+(?:\"[^\"]*\"|'[^']*')\s*$", inner)
                        raw = title_m.group(1).strip() if title_m else inner
                        if raw:
                            srcs.append(raw)
                        i = p + 1
                        continue
        i += 1
    return srcs


def _count_doc_metrics(text: str) -> dict[str, int]:
    """Extract comparable structural counts from raw or polished Markdown."""
    _, body, start_line = _split_frontmatter(text)
    non_code = _iter_non_code_lines(body, start_line)
    joined = "\n".join(line for _, line in non_code)

    # Numbered figures (supports both numeric 10.1 and appendix A.1, top-level or inside > callout)
    fig_nums = set(
        re.findall(
            r"(?:^|\n)\s*(?:>\s*)?(?:\*{1,2})?(?:Hình|HÌNH|Figure|Fig\.?)\s+((?:[A-Z]|\d+)(?:\.\d+)+)\b",
            joined,
        )
    )
    # Numbered tables (`**Bảng 10.1:**`, `BẢNG A.1`, `Table 10.1`)
    table_nums = set(
        re.findall(
            r"(?:^|\n)\s*(?:>\s*)?(?:\*{1,2})?(?:Bảng|BẢNG|Table)\s+((?:[A-Z]|\d+)(?:\.\d+)+)\b",
            joined,
        )
    )
    # Examples (`> [!example] Ví dụ 10.1`, `> [!vi-du] Ví dụ A.1`, `## Ví dụ 10.1`)
    example_nums = set(
        re.findall(
            r"(?:^|\n)\s*(?:>\s*\[!(?:example|vi-du)\][+-]?\s*|#{1,4}\s*|\*\*)?(?:Ví dụ|VÍ DỤ|Example)\s+((?:[A-Z]|\d+)(?:\.\d+)+)\b",
            joined,
            flags=re.IGNORECASE,
        )
    )
    # Exercises under Bài tập / Exercises / Problems section
    in_ex = False
    exercise_nums: set[str] = set()
    ex_prefixed_re = re.compile(
        r"^(?:\*\*)?(?:Bài\s+tập|Câu\s+hỏi|Exercise|Problem)\s+"
        r"((?:[A-Z]|\d+)\.\d+)[.:]?(?:\*\*)?[.:]?(?:\s+\S|$)",
        flags=re.IGNORECASE,
    )
    ex_numeric_re = re.compile(
        r"^(?P<bold>\*\*)?((?:[A-Z]|\d+)\.\d+)[.:]?(?(bold)\*\*)[.:]?\s+(\S.*)$"
    )
    for _, line in non_code:
        s = line.strip()
        if re.match(r"^#{1,3}\s+(?:Bài tập|BÀI TẬP|Exercises|Problems)\b", s, flags=re.IGNORECASE):
            in_ex = True
            continue
        if in_ex and re.match(r"^#{1,2}\s+", s):
            in_ex = False
            continue
        if in_ex:
            ex_pm = ex_prefixed_re.match(s)
            if ex_pm:
                exercise_nums.add(ex_pm.group(1))
                continue
            ex_m = ex_numeric_re.match(s)
            if ex_m:
                if ex_m.group("bold") or not _UNIT_AFTER_NUM_RE.match(ex_m.group(3)):
                    exercise_nums.add(ex_m.group(2))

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
    """Detect silent truncation, missing numbered sections, and mis-leveled headings."""
    groups: dict[tuple[int, ...], list[tuple[int, int, str]]] = defaultdict(list)
    anomalies: list[str] = []

    for lineno, line in non_code:
        m = re.match(r"^(#{2,6})\s+(\d+(?:[ \t]*\.[ \t]*\d+)+)\b(.*)$", line.strip())
        if not m:
            continue
        level = len(m.group(1))
        raw_sec_str = m.group(2)
        sec_str = re.sub(r"[ \t]*\.[ \t]*", ".", raw_sec_str)
        rest = m.group(3)
        # Skip technical value headings such as `### 3.3 V Power Supply` or `### 1.8 V Domain`
        if _UNIT_AFTER_NUM_RE.match(rest):
            continue
        parts = tuple(int(p) for p in sec_str.split("."))
        if len(parts) != level:
            expected_hashes = "#" * min(len(parts), 6)
            anomalies.append(
                f"L{lineno}: mis-leveled heading `{m.group(1)} {raw_sec_str}` "
                f"(expected `{expected_hashes} {sec_str}`)"
            )
        parent = parts[:-1]
        child = parts[-1]
        groups[parent].append((child, lineno, sec_str))

    for parent, entries in groups.items():
        prefix = ".".join(str(p) for p in parent)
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
    # Require non-whitespace right inside ==...== so prose `a == 1 and b == 2` does not false-positive
    pat_hl = re.compile(r"(?<!=)==(?!=)(?!\s)[^=\n]+?(?<!\s)==(?!=)")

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
    tok_pat = re.compile(r"\\(begin|end)\{([^}]+)\}|(?<!\\)(?:\\\\)*(\\tag\*?\s*\{)")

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
    if "|" not in unquoted:
        return False
    s = unquoted.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells = [c.strip() for c in s.split("|")]
    return bool(cells) and all(bool(re.match(r"^:?-{1,}:?$", c)) for c in cells)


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
    path = Path(md_path).resolve()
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
    checks.append(_check_balanced_math(non_code))
    checks.append(_check_no_tag_inside_env(non_code))

    vroot = Path(vault_root).resolve() if vault_root is not None else None
    img_check, vault_warn, img_count = _check_image_links(non_code, path.parent, vroot)
    checks.append(img_check)
    if vault_warn is not None:
        checks.append(vault_warn)

    checks.append(_check_unescaped_pipe_in_table_math(non_code))

    metrics = _count_doc_metrics(text)
    stats: dict[str, Any] = {
        "file": str(path),
        "title": meta.get("title"),
        "h1_count": h1_count,
        "local_image_links": img_count,
        **metrics,
    }

    if source_path is not None:
        src = Path(source_path).resolve()
        checks.extend(_check_source_parity(metrics, src))
        stats["source_file"] = str(src)

    return GateReport.from_checks(checks, stats=stats)
