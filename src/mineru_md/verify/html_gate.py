"""Independent verification gate for offline static MathML HTML (``verify-html``)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

from bs4 import BeautifulSoup, Comment, Doctype, NavigableString, Tag

from mineru_md.html.katex_runner import check_js_syntax, resolve_js_runtime
from mineru_md.verify.md_gate import (
    _extract_md_image_srcs,
    _mask_escaped_dollars,
    _split_frontmatter,
    _strip_inline_code,
)
from mineru_md.verify.models import CheckItem, GateReport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SKIP_TEXT_TAGS = frozenset({"code", "pre", "script", "style", "annotation", "title", "math", "mtext"})

_RAW_LATEX_CMD_RE = re.compile(
    r"\\(?:lambda|overline|underline|frac|dfrac|tfrac|mathrm|mathbf|mathit|mathsf|"
    r"mathbb|mathcal|operatorname|text|tag|begin|end|mu|Omega|omega|alpha|beta|gamma|"
    r"delta|Delta|epsilon|varepsilon|pi|sigma|tau|phi|theta|sqrt|sum|prod|int|cdot|"
    r"times|approx|leq|geq|neq|pm|mp|circ|lvert|rvert|left|right|to|rightarrow|"
    r"Rightarrow|infty|partial|nabla|propto|equiv|sim|simeq|hat|tilde|bar|vec|dot|"
    r"limits|quad|qquad|hspace|vspace|displaystyle|textstyle|log|ln|exp|sin|cos|tan|"
    r"max|min|lim|sup|inf|bigcup|bigcap|in|notin|subset|forall|exists|neg|land|lor|"
    r"oplus|otimes|lfloor|rfloor|lceil|rceil)\b|\\text\s*\{|\\tag\s*\{"
)

_LEAKED_PLACEHOLDER_RE = re.compile(r"@@MINERU_[A-Z_]+_\d+@@|MINERULISTPH\d+END")

_MATH_CDN_RE = re.compile(r"(?:katex|mathjax)", flags=re.IGNORECASE)

_EXTERNAL_URL_RE = re.compile(r"^(?:https?:)?//", flags=re.IGNORECASE)

_CSS_EXTERNAL_URL_RE = re.compile(
    r"(?:@import\s+(?:url\(\s*)?[\"']?(?:https?:)?//|url\(\s*[\"']?(?:https?:)?//)",
    flags=re.IGNORECASE,
)


def _split_gfm_row_independent(line: str) -> list[str]:
    """Independent GFM table row splitter (decoupled from ``html.builder``)."""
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


def _has_skipped_ancestor(node: NavigableString, skip_tags: frozenset[str] = _SKIP_TEXT_TAGS) -> bool:
    for parent in node.parents:
        if not isinstance(parent, Tag):
            continue
        if parent.name and parent.name.lower() in skip_tags:
            return True
        classes = parent.get("class") or []
        if "no-math" in classes:
            return True
    return False


def _check_zero_raw_latex(soup: BeautifulSoup) -> CheckItem:
    hits: list[str] = []
    for node in soup.descendants:
        if not isinstance(node, NavigableString):
            continue
        if isinstance(node, (Comment, Doctype)):
            continue
        text = str(node)
        if not text or not text.strip():
            continue
        if _has_skipped_ancestor(node):
            continue

        if "$" in text:
            hits.append(f"Raw `$` in visible text: {text.strip()[:100]!r}")
        else:
            m = _RAW_LATEX_CMD_RE.search(text)
            if m:
                hits.append(f"Raw LaTeX `{m.group(0)}` in visible text: {text.strip()[:100]!r}")

    if hits:
        return CheckItem(
            name="zero_raw_latex",
            passed=False,
            severity="error",
            message=f"Found {len(hits)} raw LaTeX/dollar leakage(s) in rendered HTML.",
            details=hits[:30],
        )
    return CheckItem(
        name="zero_raw_latex",
        passed=True,
        severity="error",
        message="0 raw LaTeX tokens or unrendered `$` outside code/math/annotation/.no-math.",
    )


def _check_zero_leaked_placeholders(soup: BeautifulSoup) -> CheckItem:
    """Reject any internal ``@@MINERU_*@@`` or ``MINERULISTPH*END`` placeholder leaks."""
    hits: list[str] = []
    code_skip = frozenset({"code", "pre", "script", "style"})
    for node in soup.descendants:
        if not isinstance(node, NavigableString) or isinstance(node, (Comment, Doctype)):
            continue
        text = str(node)
        if "MINERU" not in text:
            continue
        if _has_skipped_ancestor(node, skip_tags=code_skip):
            continue
        for m in _LEAKED_PLACEHOLDER_RE.finditer(text):
            hits.append(f"Leaked placeholder `{m.group(0)}` in: {text.strip()[:100]!r}")

    if hits:
        return CheckItem(
            name="zero_leaked_placeholders",
            passed=False,
            severity="error",
            message=f"Found {len(hits)} leaked internal compiler placeholder(s) in HTML.",
            details=hits[:30],
        )
    return CheckItem(
        name="zero_leaked_placeholders",
        passed=True,
        severity="error",
        message="0 leaked internal placeholders.",
    )


def _check_zero_merror(soup: BeautifulSoup) -> CheckItem:
    merrors = soup.find_all("merror")
    katex_errors = soup.find_all(class_="katex-error")
    total = len(merrors) + len(katex_errors)
    if total > 0:
        details = [el.get_text(" ", strip=True)[:100] for el in (merrors + katex_errors)[:20]]
        return CheckItem(
            name="zero_merror",
            passed=False,
            severity="error",
            message=f"Found {total} MathML `<merror>` / `.katex-error` element(s).",
            details=details,
        )
    return CheckItem(
        name="zero_merror",
        passed=True,
        severity="error",
        message="0 `<merror>` or `.katex-error` elements.",
    )


def _check_zero_math_cdn(soup: BeautifulSoup) -> CheckItem:
    refs: list[str] = []
    for tag in soup.find_all(["script", "link"]):
        url = tag.get("src") or tag.get("href") or ""
        if isinstance(url, list):
            url = " ".join(url)
        if url and _MATH_CDN_RE.search(url):
            refs.append(f"<{tag.name} ...={url!r}>")
    if refs:
        return CheckItem(
            name="zero_math_cdn",
            passed=False,
            severity="error",
            message=f"Found {len(refs)} KaTeX/MathJax CDN reference(s); HTML must use offline static MathML.",
            details=refs,
        )
    return CheckItem(
        name="zero_math_cdn",
        passed=True,
        severity="error",
        message="0 KaTeX/MathJax CDN references (100% static MathML).",
    )


def _check_offline_strict_no_external(soup: BeautifulSoup) -> CheckItem:
    """When ``--offline-strict`` is enabled, reject ALL external network resource URLs."""
    refs: list[str] = []
    for tag in soup.find_all(["script", "link", "img"]):
        attr = "href" if tag.name == "link" else "src"
        url = tag.get(attr) or ""
        if isinstance(url, list):
            url = " ".join(url)
        url_s = str(url).strip()
        if url_s and _EXTERNAL_URL_RE.match(url_s):
            refs.append(f"<{tag.name} {attr}={url_s!r}>")

    for idx, style in enumerate(soup.find_all("style"), start=1):
        css = style.string or style.get_text() or ""
        css_no_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
        for m in _CSS_EXTERNAL_URL_RE.finditer(css_no_comments):
            refs.append(f"<style> #{idx}: external CSS resource {m.group(0).strip()!r}")

    if refs:
        return CheckItem(
            name="offline_strict_no_external",
            passed=False,
            severity="error",
            message=f"Found {len(refs)} external network URL(s) under `--offline-strict`.",
            details=refs[:30],
        )
    return CheckItem(
        name="offline_strict_no_external",
        passed=True,
        severity="error",
        message="0 external network URLs (strict air-gapped offline HTML verified).",
    )


def _check_html_images_exist(soup: BeautifulSoup, html_dir: Path) -> CheckItem:
    """Verify every ``<img>`` inside ``<article>`` has a non-empty, resolvable ``src``."""
    article = soup.find("article") or soup.find("main") or soup.body or soup
    imgs = article.find_all("img")
    missing: list[str] = []
    local_count = 0

    for img in imgs:
        raw_src = str(img.get("src") or "").strip()
        if not raw_src:
            missing.append("<img> with empty `src` attribute")
            continue
        if re.match(r"^(?:https?://|data:|//)", raw_src, flags=re.IGNORECASE):
            continue
        local_count += 1
        clean_src = raw_src.split("#", 1)[0].split("?", 1)[0]
        decoded = unquote(clean_src)
        if not (html_dir / decoded).is_file():
            missing.append(f"missing local image '{raw_src}' (resolved: {html_dir / decoded})")

    if missing:
        return CheckItem(
            name="html_images_exist",
            passed=False,
            severity="error",
            message=f"{len(missing)} of {len(imgs)} HTML `<img>` element(s) have missing/empty sources.",
            details=missing[:30],
        )
    return CheckItem(
        name="html_images_exist",
        passed=True,
        severity="error",
        message=f"All {local_count} local HTML `<img>` source(s) exist on disk.",
    )


def _check_unique_ids(soup: BeautifulSoup) -> tuple[CheckItem, set[str]]:
    ids = [str(tag["id"]) for tag in soup.find_all(attrs={"id": True})]
    counts = Counter(ids)
    dupes = [f"#{k} (x{v})" for k, v in counts.items() if v > 1]
    if dupes:
        return (
            CheckItem(
                name="unique_ids",
                passed=False,
                severity="error",
                message=f"Found {len(dupes)} duplicate HTML `id` attribute(s).",
                details=dupes[:30],
            ),
            set(ids),
        )
    return (
        CheckItem(
            name="unique_ids",
            passed=True,
            severity="error",
            message=f"All {len(ids)} HTML `id` attributes are unique.",
        ),
        set(ids),
    )


def _check_toc_anchors(soup: BeautifulSoup, all_ids: set[str]) -> CheckItem:
    toc_links = soup.select(".toc-link")
    broken: list[str] = []

    # Check if TOC is present and populated whenever a sidebar + article headings exist
    article = soup.find("article") or soup.find("main") or soup.body or soup
    root_headings = [
        h
        for h in article.find_all(["h1", "h2", "h3", "h4"])
        if not h.find_parent(["aside", "blockquote", "details"])
    ]
    if soup.select_one("#toc-list") is not None and root_headings and not toc_links:
        broken.append(f"TOC list is empty despite {len(root_headings)} root heading(s) in article")

    for link in toc_links:
        href = str(link.get("href") or "").strip()
        if not href.startswith("#") or len(href) < 2:
            broken.append(f"TOC link has missing/invalid href={href!r}")
        else:
            target = href[1:]
            if target not in all_ids:
                broken.append(f"TOC href='{href}' target not found")
        dt = str(link.get("data-target") or "").strip()
        if dt and dt not in all_ids:
            broken.append(f"TOC data-target='{dt}' target not found")

    # Verify heading anchors, footnote refs/backrefs, and other internal #anchors inside article
    for a in article.select("a.heading-anchor, a.fn-ref, a.fn-backref, a[href^='#']"):
        href = str(a.get("href") or "").strip()
        if href == "#":
            continue
        if href.startswith("#") and href[1:] not in all_ids:
            classes = " ".join(a.get("class") or [])
            label = f".{classes}" if classes else "a"
            broken.append(f"Internal link ({label}) href='{href}' target not found")

    if broken:
        return CheckItem(
            name="toc_anchors_valid",
            passed=False,
            severity="error",
            message=f"Found {len(broken)} broken TOC/internal anchor target(s).",
            details=broken[:30],
        )
    return CheckItem(
        name="toc_anchors_valid",
        passed=True,
        severity="error",
        message=f"All {len(toc_links)} TOC anchor targets (and internal/footnote links) resolve cleanly.",
    )


def _check_css_brace_balance(soup: BeautifulSoup) -> CheckItem:
    styles = soup.find_all("style")
    issues: list[str] = []
    for idx, style in enumerate(styles, start=1):
        css = style.string or style.get_text() or ""
        # Strip quoted strings first, then comments /* ... */ so /* inside strings is safe
        css_clean = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', css)
        css_clean = re.sub(r"/\*.*?\*/", "", css_clean, flags=re.DOTALL)
        depth = 0
        min_depth = 0
        for ch in css_clean:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < min_depth:
                    min_depth = depth
        if min_depth < 0 or depth != 0:
            issues.append(f"<style> #{idx}: unbalanced braces (final depth={depth}, min={min_depth})")

    if issues:
        return CheckItem(
            name="css_brace_balance",
            passed=False,
            severity="error",
            message="; ".join(issues),
            details=issues,
        )
    return CheckItem(
        name="css_brace_balance",
        passed=True,
        severity="error",
        message=f"All {len(styles)} embedded `<style>` block(s) have balanced braces.",
    )


def _check_js_syntax(soup: BeautifulSoup) -> CheckItem:
    scripts = [
        s
        for s in soup.find_all("script")
        if not s.get("src")
        and (not s.get("type") or str(s.get("type")).lower() in ("text/javascript", "application/javascript", "module"))
    ]
    if not scripts:
        return CheckItem(
            name="js_syntax_valid",
            passed=True,
            severity="error",
            message="No inline `<script>` blocks to check.",
        )

    try:
        runtime = resolve_js_runtime()
    except RuntimeError as exc:
        return CheckItem(
            name="js_syntax_valid",
            passed=False,
            severity="warning",
            message=f"Skipped JS syntax check (no Node/Bun runtime available): {exc}",
        )

    errors: list[str] = []
    for idx, script in enumerate(scripts, start=1):
        code = script.string or script.get_text() or ""
        if not code.strip():
            continue
        ok, err = check_js_syntax(code, runtime=runtime)
        if not ok:
            errors.append(f"<script> #{idx}: {err[:200]}")

    if errors:
        return CheckItem(
            name="js_syntax_valid",
            passed=False,
            severity="error",
            message=f"{len(errors)} inline `<script>` block(s) failed syntax check ({runtime.kind}).",
            details=errors,
        )
    return CheckItem(
        name="js_syntax_valid",
        passed=True,
        severity="error",
        message=f"All {len(scripts)} inline `<script>` block(s) passed {runtime.kind} syntax check.",
    )


def _count_inline_math_on_line(line: str) -> int:
    """Count ``$$...$$`` and ``$...$`` spans on a single non-code line (ignoring image alt text)."""
    clean = _strip_inline_code(line)
    # Strip Markdown image tokens ![alt](src) since alt text is escaped verbatim, not compiled as MathML
    clean = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", clean)
    masked = _mask_escaped_dollars(clean)
    count = 0
    i = 0
    n = len(masked)
    while i < n:
        if masked[i] == "$":
            if i + 1 < n and masked[i + 1] == "$":
                end = masked.find("$$", i + 2)
                if end != -1 and masked[i + 2 : end].strip():
                    count += 1
                    i = end + 2
                    continue
            else:
                j = i + 1
                while j < n:
                    if masked[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if masked[j] == "$":
                        break
                    j += 1
                if j < n and masked[j] == "$" and j > i + 1 and masked[i + 1 : j].strip():
                    count += 1
                    i = j + 1
                    continue
        i += 1
    return count


_FIG_CAPTION_LINE_RE = re.compile(
    r"^\*(?:Hình|HÌNH|Figure|Fig\.?)\s+[0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*\s*[:.]?.*\*\s*$"
)
_TABLE_CAPTION_LINE_RE = re.compile(
    r"^(?:\*\*(?:Bảng|BẢNG|Table)\s+[0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*\s*[:.]?\*\*\s*[:.]?\s*.*"
    r"|\*(?:Bảng|BẢNG|Table)\s+[0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*\s*[:.]?.*\*)\s*$"
)
_HTML_GATE_EXERCISE_RE = re.compile(
    r"^(?:"
    r"\*\*(?:Bài\s+tập|Câu\s+hỏi|Exercise|Problem)\s+(?:[A-Z]|\d+)\.\d+[.:]?\*\*[.:]?(?:\s+\S|$)"
    r"|"
    r"\*\*(?:[A-Z]|\d+)\.\d+[.:]?\*\*[.:]?\s+\S"
    r")",
    flags=re.IGNORECASE,
)


def _is_standalone_md_image(line: str) -> bool:
    """True iff ``line`` (stripped) is a single standalone Markdown image ``![alt](src)``."""
    s = line.strip()
    if not s.startswith("![") or not s.endswith(")") or s.startswith("![["):
        return False
    n = len(s)
    j = 2
    while j < n:
        if s[j] == "\\" and j + 1 < n:
            j += 2
            continue
        if s[j] == "]":
            break
        j += 1
    if j >= n or s[j] != "]" or j + 1 >= n or s[j + 1] != "(":
        return False
    k = j + 2
    while k < n and s[k] in (" ", "\t"):
        k += 1
    if k >= n:
        return False
    if s[k] == "<":
        end_ang = s.find(">", k + 1)
        if end_ang == -1:
            return False
        end_p = s.find(")", end_ang + 1)
        return end_p == n - 1 and bool(s[k + 1 : end_ang].strip())
    p = k
    depth = 0
    while p < n:
        if s[p] == "\\" and p + 1 < n:
            p += 2
            continue
        if s[p] == "(":
            depth += 1
        elif s[p] == ")":
            if depth == 0:
                break
            depth -= 1
        p += 1
    return p == n - 1 and bool(s[k:p].strip())


def _is_sublabel_line(line: str) -> bool:
    """Match italicized (``*(a) Label*``) or short plain (``(a)``, ``(c) Label``) sub-label lines."""
    s = line.strip()
    if not s or _FIG_CAPTION_LINE_RE.match(s):
        return False
    if re.match(r"^\*\s*\([a-z0-9]{1,2}\)(?:\s+[^*]+)?\s*\*\s*$", s, flags=re.IGNORECASE):
        return True
    m_plain = re.match(r"^(\([a-z0-9]{1,2}\))(?:\s+(.+))?$", s, flags=re.IGNORECASE)
    if m_plain:
        rest = (m_plain.group(2) or "").strip()
        if not rest:
            return True
        if len(rest) <= 80 and ". " not in rest and not re.search(r"[.!?]$", rest):
            return True
    return False


def _count_md_parity_targets(md_path: Path) -> dict[str, int]:
    """Independently count elements in source Markdown for MD <-> HTML parity verification."""
    text = md_path.read_text(encoding="utf-8")
    _, body, _ = _split_frontmatter(text)
    lines = body.splitlines()
    n = len(lines)

    images = 0
    captions = 0
    tables = 0
    headings = 0
    h1_count = 0
    examples = 0
    callouts = 0
    footnotes = 0
    code_blocks = 0
    exercises = 0
    math_exprs = 0

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_q_depth = 0
    fence_can_attach_fig = False
    in_display_math = False
    in_exercises = False
    in_html_table = False
    html_table_depth = 0
    html_table_q_depth = 0
    in_gfm_table = False
    gfm_table_q_depth = 0
    gfm_table_expect_sep = False
    # Quote depth of immediately preceding block that can attach `<figcaption>` in builder.py
    # (standalone image / image+sublabel, GFM figure grid or data table, closed raw HTML <table>,
    # or non-list fenced code block); `None` when preceding block cannot attach a figcaption.
    last_fig_attachable_quote: Optional[int] = None
    last_was_image = False
    i = 0

    def _quote_depth_and_unquote(ln: str) -> tuple[int, str]:
        s = ln.lstrip()
        if not s.startswith(">"):
            return 0, ln
        depth = 0
        rest = ln
        while True:
            qm = re.match(r"^\s*>\s?", rest)
            if not qm:
                break
            depth += 1
            rest = rest[qm.end() :]
        return depth, rest

    def _is_img_cell(cell: str) -> bool:
        return _is_standalone_md_image(cell)

    def _is_sep(ln: str) -> bool:
        if "|" not in ln:
            return False
        s = ln.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        cells = [c.strip() for c in s.split("|")]
        return bool(cells) and all(bool(re.match(r"^:?-{1,}:?$", c)) for c in cells)

    def _next_nonblank_unquoted(start_idx: int, cur_q_depth: int) -> tuple[int, int, str]:
        k = start_idx
        while k < n:
            kq, ku = _quote_depth_and_unquote(lines[k])
            if cur_q_depth > 0 and kq < cur_q_depth:
                return n, kq, ""
            if ku.strip():
                return k, kq, ku.strip()
            k += 1
        return n, 0, ""

    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        q_depth, unquoted_raw = _quote_depth_and_unquote(raw)
        is_quoted = q_depth > 0
        unquoted = unquoted_raw.strip()

        # Fenced code blocks (top-level, inside callout quotes, or indented inside lists)
        fm = re.match(r"^(`{3,}|~{3,})", unquoted)
        if fm and not in_display_math:
            ch = fm.group(1)[0]
            flen = len(fm.group(1))
            if not in_fence:
                in_fence = True
                fence_char = ch
                fence_len = flen
                fence_q_depth = q_depth
                fence_can_attach_fig = not unquoted_raw.startswith(("  ", "\t"))
                in_gfm_table = False
                last_fig_attachable_quote = None
                last_was_image = False
                code_blocks += 1
                i += 1
                continue
            elif ch == fence_char and flen >= fence_len and re.match(
                rf"^{re.escape(ch)}{{{fence_len},}}\s*$", unquoted
            ):
                in_fence = False
                fence_char = ""
                fence_len = 0
                last_fig_attachable_quote = fence_q_depth if fence_can_attach_fig else None
                last_was_image = False
                i += 1
                continue

        if in_fence:
            i += 1
            continue

        # Multi-line display math block $$ ... $$
        if in_display_math:
            if unquoted == "$$" or (unquoted.endswith("$$") and _mask_escaped_dollars(unquoted).endswith("$$")):
                in_display_math = False
            in_gfm_table = False
            last_fig_attachable_quote = None
            last_was_image = False
            i += 1
            continue

        if unquoted == "$$":
            in_display_math = True
            in_gfm_table = False
            last_fig_attachable_quote = None
            last_was_image = False
            math_exprs += 1
            i += 1
            continue

        if unquoted.startswith("$$"):
            masked_u = _mask_escaped_dollars(unquoted)
            close_pos = masked_u.find("$$", 2)
            if close_pos == -1:
                in_display_math = True
                in_gfm_table = False
                last_fig_attachable_quote = None
                last_was_image = False
                math_exprs += 1
                i += 1
                continue
            if close_pos != -1 and masked_u[close_pos + 2 :].strip() == "":
                if unquoted[2:close_pos].strip():
                    math_exprs += 1
                in_gfm_table = False
                last_fig_attachable_quote = None
                last_was_image = False
                i += 1
                continue

        # Blank line (top-level or empty `>` line inside a quote/callout)
        if not unquoted:
            in_gfm_table = False
            if last_fig_attachable_quote is not None:
                if q_depth == 0 and last_fig_attachable_quote > 0:
                    last_fig_attachable_quote = None
                    last_was_image = False
                elif q_depth > 0 and last_fig_attachable_quote > q_depth:
                    last_fig_attachable_quote = None
                    last_was_image = False
            i += 1
            continue

        # Count inline math on non-code, non-display-block lines
        math_exprs += _count_inline_math_on_line(unquoted)

        # Footnote definitions
        if not is_quoted and re.match(r"^\[\^[^\]]+\]:\s*", stripped):
            in_gfm_table = False
            last_fig_attachable_quote = None
            last_was_image = False
            footnotes += 1
            i += 1
            continue

        # Headings H1..H4 (both root and inside callouts/blockquotes)
        hm = re.match(r"^(#{1,4})\s+\S", unquoted)
        if hm:
            in_gfm_table = False
            last_fig_attachable_quote = None
            last_was_image = False
            headings += 1
            if not is_quoted and len(hm.group(1)) == 1:
                h1_count += 1
            if not is_quoted:
                if re.match(
                    r"^##\s+(?:Bài tập|BÀI TẬP|Exercises|Problems)\b",
                    stripped,
                    flags=re.IGNORECASE,
                ):
                    in_exercises = True
                elif re.match(r"^##\s+", stripped):
                    in_exercises = False
            i += 1
            continue

        # Callouts (`> [!type]`) and examples (`> [!example]` / `> [!vi-du]`)
        is_callout_header = False
        if is_quoted:
            co_m = re.match(r"^\[!([A-Za-z0-9_-]+)\]([+-])?(?:\s|$)", unquoted)
            if co_m:
                is_callout_header = True
                callouts += 1
                if co_m.group(1).lower() in ("example", "vi-du"):
                    examples += 1

        # Images on this line (outside inline code)
        line_no_code = _strip_inline_code(unquoted)
        images += len(_extract_md_image_srcs(line_no_code))
        images += len(re.findall(r"<img\b[^>]*\bsrc=", line_no_code, flags=re.IGNORECASE))

        if is_callout_header:
            in_gfm_table = False
            last_fig_attachable_quote = None
            last_was_image = False
            i += 1
            continue

        # Raw HTML <table>...</table> block tracking
        if in_html_table:
            html_table_depth += len(re.findall(r"<table\b", unquoted, flags=re.IGNORECASE))
            html_table_depth -= len(re.findall(r"</table\s*>", unquoted, flags=re.IGNORECASE))
            if html_table_depth <= 0:
                in_html_table = False
                last_fig_attachable_quote = html_table_q_depth
                last_was_image = False
            i += 1
            continue

        if re.match(r"^<table\b", unquoted, flags=re.IGNORECASE):
            in_gfm_table = False
            tables += 1
            has_close = False
            for k in range(i, n):
                kq, ku = _quote_depth_and_unquote(lines[k])
                if q_depth > 0 and kq < q_depth:
                    break
                if "</table" in ku.lower():
                    has_close = True
                    break
            if has_close:
                html_table_depth = len(re.findall(r"<table\b", unquoted, flags=re.IGNORECASE)) - len(
                    re.findall(r"</table\s*>", unquoted, flags=re.IGNORECASE)
                )
                if html_table_depth <= 0:
                    last_fig_attachable_quote = q_depth
                    last_was_image = False
                else:
                    in_html_table = True
                    html_table_q_depth = q_depth
            else:
                last_fig_attachable_quote = None
                last_was_image = False
            i += 1
            continue

        # Ongoing GFM table rows
        if in_gfm_table:
            if gfm_table_expect_sep:
                gfm_table_expect_sep = False
                last_fig_attachable_quote = gfm_table_q_depth
                last_was_image = False
                i += 1
                continue
            if q_depth == gfm_table_q_depth and "|" in unquoted:
                last_fig_attachable_quote = gfm_table_q_depth
                last_was_image = False
                i += 1
                continue
            in_gfm_table = False

        # Start of GFM table (check if data table vs multi-part figure table)
        if "|" in unquoted and i + 1 < n:
            nxt_q, nxt_unq_raw = _quote_depth_and_unquote(lines[i + 1])
            if nxt_q == q_depth and _is_sep(nxt_unq_raw.strip()):
                hdr_cells = [c.strip() for c in _split_gfm_row_independent(unquoted) if c.strip()]
                is_fig_tbl = bool(hdr_cells) and all(_is_img_cell(c) for c in hdr_cells)
                if not is_fig_tbl:
                    tables += 1
                in_gfm_table = True
                gfm_table_q_depth = q_depth
                gfm_table_expect_sep = True
                last_fig_attachable_quote = q_depth
                last_was_image = False
                i += 1
                continue

        # Standalone image line -> attaches trailing sublabel / `<figcaption>`
        if _is_standalone_md_image(unquoted):
            last_fig_attachable_quote = q_depth
            last_was_image = True
            i += 1
            continue

        # Sub-label line immediately following a standalone image keeps `<figcaption>` attachable
        if last_fig_attachable_quote == q_depth and last_was_image and _is_sublabel_line(unquoted):
            last_was_image = False
            i += 1
            continue

        # Captions: *Hình X.y:...* (ONLY when preceded by an attachable figure/grid/table/code block)
        # OR **Bảng X.y:** (when actually followed by a table)
        if _FIG_CAPTION_LINE_RE.match(unquoted):
            if last_fig_attachable_quote == q_depth:
                captions += 1
            last_fig_attachable_quote = None
            last_was_image = False
            i += 1
            continue

        if _TABLE_CAPTION_LINE_RE.match(unquoted):
            nxt_idx, nxt_q, nxt_u = _next_nonblank_unquoted(i + 1, q_depth)
            is_followed_by_table = False
            if nxt_idx < n and nxt_q == q_depth:
                if re.match(r"^<table\b", nxt_u, flags=re.IGNORECASE):
                    is_followed_by_table = True
                elif "|" in nxt_u and nxt_idx + 1 < n:
                    nxt2_q, nxt2_u = _quote_depth_and_unquote(lines[nxt_idx + 1])
                    if nxt2_q == q_depth and _is_sep(nxt2_u.strip()):
                        is_followed_by_table = True
            if is_followed_by_table:
                captions += 1
            last_fig_attachable_quote = None
            last_was_image = False
            i += 1
            continue

        # Exercise prompts under Bài tập / Exercises / Problems
        if not is_quoted and in_exercises and _HTML_GATE_EXERCISE_RE.match(stripped):
            exercises += 1

        last_fig_attachable_quote = None
        last_was_image = False
        i += 1

    return {
        "images": images,
        "captions": captions,
        "tables": tables,
        "headings": headings,
        "h1_count": h1_count,
        "callouts": callouts,
        "examples": examples,
        "footnotes": footnotes,
        "code_blocks": code_blocks,
        "exercises": exercises,
        "math": math_exprs,
    }


def _count_html_parity_targets(soup: BeautifulSoup) -> dict[str, int]:
    article = soup.find("article") or soup.find("main") or soup.body or soup
    return {
        "images": len(article.find_all("img")),
        "captions": len(article.find_all("figcaption")) + len(article.select(".table-caption")),
        "tables": len(article.find_all("table")),
        "headings": len(article.find_all(["h1", "h2", "h3", "h4"])),
        "callouts": len(article.select(".callout")),
        "examples": len(article.select(".callout-example")),
        "footnotes": len(article.select(".footnotes li")),
        "code_blocks": len(article.select(".code-block")),
        "exercises": len(article.select(".exercise-prompt")),
        "math": len(article.find_all("math")),
    }


def _check_md_html_parity(
    soup: BeautifulSoup,
    md_path: Path,
) -> tuple[list[CheckItem], dict[str, int], dict[str, int]]:
    md_counts = _count_md_parity_targets(md_path)
    html_counts = _count_html_parity_targets(soup)
    checks: list[CheckItem] = []

    # Account for synthetic <header class="doc-header"><h1> when source Markdown had 0 H1s
    expected_headings = md_counts["headings"]
    if md_counts.get("h1_count", 1) == 0 and soup.select_one("article header.doc-header > h1") is not None:
        expected_headings += 1

    for key in (
        "images",
        "captions",
        "tables",
        "headings",
        "callouts",
        "examples",
        "footnotes",
        "code_blocks",
        "exercises",
        "math",
    ):
        expected = expected_headings if key == "headings" else md_counts[key]
        actual = html_counts[key]
        ok = actual == expected
        checks.append(
            CheckItem(
                name=f"parity_{key}",
                passed=ok,
                severity="error",
                message=(
                    f"{key} parity OK ({actual} == {expected})."
                    if ok
                    else f"{key} mismatch: HTML has {actual}, Markdown has {expected}."
                ),
            )
        )
    return checks, md_counts, html_counts


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def verify_html(
    html_path: Path | str,
    md_path: Path | str | None = None,
    *,
    offline_strict: bool = False,
) -> GateReport:
    """Run the independent ``verify-html`` quality gate on a generated HTML file."""
    path = Path(html_path).resolve()
    raw_html = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw_html, "html.parser")

    checks: list[CheckItem] = []
    checks.append(_check_zero_raw_latex(soup))
    checks.append(_check_zero_leaked_placeholders(soup))
    checks.append(_check_zero_merror(soup))
    checks.append(_check_zero_math_cdn(soup))
    if offline_strict:
        checks.append(_check_offline_strict_no_external(soup))
    checks.append(_check_html_images_exist(soup, path.parent))

    id_check, all_ids = _check_unique_ids(soup)
    checks.append(id_check)

    checks.append(_check_toc_anchors(soup, all_ids))
    checks.append(_check_css_brace_balance(soup))
    checks.append(_check_js_syntax(soup))

    html_counts = _count_html_parity_targets(soup)
    stats: dict[str, Any] = {
        "file": str(path),
        "math_elements": len(soup.find_all("math")),
        "toc_links": len(soup.select(".toc-link")),
        "unique_ids": len(all_ids),
        "offline_strict": offline_strict,
        **html_counts,
    }

    if md_path is not None:
        md = Path(md_path).resolve()
        parity_checks, md_counts, _ = _check_md_html_parity(soup, md)
        checks.extend(parity_checks)
        stats["md_file"] = str(md)
        stats["md_counts"] = md_counts

    return GateReport.from_checks(checks, stats=stats)
