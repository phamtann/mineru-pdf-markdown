"""Optional LLM-assisted polish operations with strict no-content-loss guards.

Provides:
- `clean_before_toc`: legacy `clean` TOC-boundary detector with heuristic fallback
  and optional collapsible `> [!info]-` front-matter callout wrapper (zero `##` inside).
- `llm_fix_markdown`: legacy `fix` formatting & Mermaid error repair/removal while
  preserving images and captions.
- `llm_polish_markdown`: opt-in `--llm` semantic polish targeting leftover English
  headings/captions and floating-figure sentence repair, protected by a strict
  no-content-loss diff guard.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .spans import (
    SpanMasker,
    is_escaped,
    iter_display_math_spans,
    iter_inline_math_spans,
)


CLEAN_HEAD_CHARS = 12000

CLEAN_SYSTEM = (
    "You are given the BEGINNING of a book that was converted to Markdown from a PDF. "
    "Identify where the front matter (cover, title page, copyright, dedication, foreword/preface, "
    "blank pages, etc.) ENDS and the Table of Contents BEGINS. "
    'Return a JSON object exactly like {"marker": "<verbatim text of the line where the Table of Contents starts>"}. '
    "The marker MUST be copied verbatim from a single line in the input (for example a heading line "
    "such as 'Table of Contents' or 'Contents'; if there is no such heading, use the first table-of-contents entry line). "
    "Choose the EARLIEST line that marks the start of the Table of Contents. Return ONLY the JSON object, nothing else."
)

FIX_SYSTEM = (
    "You are a careful Markdown formatting fixer for documents extracted from PDF/OCR. "
    "Improve formatting WITHOUT changing meaning. Rules:\n"
    "- Output ONLY the corrected Markdown — no explanations, do NOT wrap the whole answer in a code fence.\n"
    "- Fix presentation problems only: misaligned/malformed tables, wrong or broken heading levels, "
    "stray/duplicated spaces, broken bullet/numbered lists, bad line breaks.\n"
    "- DO NOT translate. DO NOT change the wording of prose. DO NOT modify fenced code blocks (```), "
    "inline code, image links ![](...), URLs, or file paths.\n"
    "- ```mermaid``` blocks: if a diagram has obvious errors (self-loops like 'g2 --> g2', duplicate/undefined nodes, "
    "invalid syntax), fix it minimally. If it is irreparable or clearly nonsensical, REMOVE that ```mermaid``` block "
    "together with its wrapping <details>...</details>, but KEEP the associated image and caption.\n"
    "- Never delete textual content, captions, tables, or images."
)

SEMANTIC_POLISH_SYSTEM = (
    "You are a meticulous technical editor polishing a Vietnamese textbook chapter in Obsidian Markdown. "
    "Follow these rules strictly:\n"
    "- Output ONLY the polished Markdown — no explanations, do NOT wrap the output in a code fence.\n"
    "- Translate any leftover untranslated English headings, figure/table captions, table headers, "
    "or mid-sentence English fragments into natural technical Vietnamese (keeping standard technical acronyms "
    "and English terms in parentheses where appropriate).\n"
    "- If a floating figure/image block interrupts a sentence mid-way (sentence ends without terminal punctuation "
    "before the image and continues lowercase/math after the caption), smoothly rejoin the split sentence into one "
    "complete paragraph and place the intact figure + caption immediately after that paragraph.\n"
    "- NEVER drop, summarize, or shorten paragraphs. NEVER delete or modify image paths `![...](images/...)`, "
    "`|WIDTH` / `\\|WIDTH`, LaTeX equations `$$...$$` / `$...$`, tables, callouts, footnotes, or code blocks.\n"
    "- Keep all heading levels (`#`, `##`, `###`, `####`) and section numbers intact."
)


@dataclass
class CleanTocResult:
    """Result of `clean_before_toc`."""

    text: str
    marker: Optional[str]
    removed_chars: int
    wrapped_callout: bool = False


@dataclass
class LLMPolishOptions:
    """Options for optional LLM semantic polish (`llm_polish_markdown`)."""

    target_lang: str = "Vietnamese"
    max_chars: int = 12000
    max_loss_ratio: float = 0.15  # Reject chunks losing > 15% non-whitespace text
    checkpoint_path: Optional[Path] = None
    allow_mermaid_removal: bool = False
    keep_checkpoint: bool = False


@dataclass
class LLMPolishResult:
    """Result of `llm_fix_markdown` or `llm_polish_markdown`."""

    text: str
    chunks_total: int = 0
    chunks_accepted: int = 0
    chunks_rejected: int = 0
    warnings: List[str] = field(default_factory=list)


def _strip_outer_fence(text: str) -> str:
    """Remove an accidental outer ```markdown / ```md / plain ``` fence wrapping an LLM response."""
    t = text.strip()
    lines = t.split("\n")
    if len(lines) < 2 or lines[-1].strip() != "```":
        return text
    m = re.match(r"^```(\w*)\s*$", lines[0].strip())
    if not m:
        return text
    lang = m.group(1).lower()
    inner = "\n".join(lines[1:-1])
    if lang in ("markdown", "md", "json"):
        return inner.strip("\n")
    if lang == "" and re.search(
        r"(?m)^\s{0,3}#{1,6}\s|!\[[^\]]*\]\(|^\s*\|.*\|\s*$", inner
    ):
        return inner.strip("\n")
    return text


def _call_llm(llm_client: Any, system: str, user: str) -> Tuple[str, Optional[str]]:
    """Invoke `llm_client` supporting W2's `chat_response()`, `chat() -> ChatResponse`, and raw `str`."""
    if hasattr(llm_client, "chat_response") and callable(llm_client.chat_response):
        resp = llm_client.chat_response(system, user)
    else:
        resp = llm_client.chat(system, user)
    if isinstance(resp, str):
        finish_reason = getattr(llm_client, "last_finish_reason", None)
        return resp, finish_reason
    # W2's ChatResponse(text, finish_reason, ...)
    text = getattr(resp, "text", None)
    if text is None:
        text = str(resp)
    finish_reason = getattr(resp, "finish_reason", None)
    return text, finish_reason


def _parse_marker(res: str) -> str:
    cleaned = _strip_outer_fence(res).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return str(obj.get("marker") or "").strip()
    except Exception:
        m = re.search(r'"marker"\s*:\s*"([^"]+)"', cleaned)
        if m:
            return m.group(1).strip()
    return ""


def _find_marker_pos(text: str, marker: str) -> int:
    marker = (marker or "").strip()
    if not marker:
        return -1
    idx = text.find(marker)
    if idx != -1:
        return idx

    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()

    nmk = _norm(marker)
    if not nmk:
        return -1
    offset = 0
    for line in text.split("\n"):
        if nmk in _norm(line):
            return offset
        offset += len(line) + 1
    return -1


def _wrap_frontmatter_as_callout(
    front_text: str,
    title: str = "Thông tin xuất bản & Phần mở đầu",
) -> str:
    """Wrap stripped front matter into a collapsible `> [!info]-` callout with zero `##` headings inside."""
    lines = front_text.strip().split("\n")
    out = [f"> [!info]- {title}"]
    heading_re = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
    for line in lines:
        if not line.strip():
            out.append(">")
            continue
        hm = heading_re.match(line)
        if hm:
            # Convert headings to bold text so zero `##` exist inside the callout!
            out.append(f"> **{hm.group(1).strip()}**")
        else:
            out.append(f"> {line}")
    return "\n".join(out)


_LEADING_YAML_FM_RE = re.compile(
    r"\A\ufeff?---[ \t]*\r?\n(?:.*?\r?\n)?---[ \t]*(?:\r?\n)+",
    re.DOTALL,
)


def clean_before_toc(
    llm_client: Optional[Any],
    text: str,
    head_chars: int = CLEAN_HEAD_CHARS,
    *,
    wrap_frontmatter_callout: bool = False,
    callout_title: str = "Thông tin xuất bản & Phần mở đầu",
) -> CleanTocResult:
    """Locate where the Table of Contents begins and strip (or collapse into `> [!info]-`) front matter.

    Preserves leading YAML frontmatter (`---...---`) untouched and automatically falls back
    to heuristic TOC detection when `llm_client` is None, raises an exception, or fails to
    return a valid verbatim marker.
    """
    fm_match = _LEADING_YAML_FM_RE.match(text)
    yaml_prefix = fm_match.group(0) if fm_match else ""
    body = text[len(yaml_prefix) :]

    marker: Optional[str] = None
    pos = -1

    if llm_client is not None:
        head = body[:head_chars]
        try:
            raw_res, _ = _call_llm(llm_client, CLEAN_SYSTEM, head)
            cand = _parse_marker(raw_res)
            if cand:
                pos = _find_marker_pos(body, cand)
                if pos > 0:
                    marker = cand
        except Exception:
            pos = -1

    if pos <= 0:
        hm = re.search(
            r"(?im)^[ \t]{0,3}#{0,6}[ \t]*(?:table of contents|contents|mục lục)[ \t]*$",
            body,
        )
        if hm and hm.start() > 0:
            pos = hm.start()
            marker = "(heuristic) " + hm.group(0).strip()

    if pos <= 0:
        return CleanTocResult(
            text=text,
            marker=None,
            removed_chars=0,
            wrapped_callout=False,
        )

    front = body[:pos]
    rest = body[pos:]

    if wrap_frontmatter_callout and front.strip():
        callout = _wrap_frontmatter_as_callout(front, title=callout_title)
        return CleanTocResult(
            text=f"{yaml_prefix}{callout}\n\n{rest.lstrip()}",
            marker=marker,
            removed_chars=len(front),
            wrapped_callout=True,
        )

    return CleanTocResult(
        text=f"{yaml_prefix}{rest}",
        marker=marker,
        removed_chars=len(front),
        wrapped_callout=False,
    )


# --------------------------------------------------------------------------- #
# Structure-aware chunking & strict no-content-loss guard
# --------------------------------------------------------------------------- #
_FENCE_OPEN_RE = re.compile(r"^[ \t>]*(`{3,}|~{3,})([^\r\n]*)$")
_HTML_OPEN_BLOCK_RE = re.compile(r"<(?:table|details)(?:\s[^>]*)?>", re.IGNORECASE)
_HTML_CLOSE_BLOCK_RE = re.compile(r"</(?:table|details)\s*>", re.IGNORECASE)


def _line_has_unescaped_ddollar(s: str) -> Tuple[bool, bool, int]:
    """Return `(starts_with_dd, ends_with_dd, unescaped_dd_count)` for a stripped line."""
    dd_positions: List[int] = []
    i = 0
    n = len(s)
    while i < n - 1:
        if s[i] == "$" and s[i + 1] == "$" and not is_escaped(s, i):
            dd_positions.append(i)
            i += 2
            continue
        i += 1
    starts = bool(dd_positions and dd_positions[0] == 0)
    ends = bool(dd_positions and dd_positions[-1] == n - 2)
    return starts, ends, len(dd_positions)


def _split_chunks_safe(text: str, max_chars: int = 10000) -> List[str]:
    """Split Markdown on heading/blank boundaries without breaking code, math, tables, or callouts."""
    lines = text.split("\n")
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_display_math = False
    html_depth = 0
    heading_re = re.compile(r"^\s{0,3}#{1,6}\s")

    def can_break(line: str) -> bool:
        return (
            not in_fence
            and not in_display_math
            and html_depth <= 0
            and not line.lstrip().startswith(">")
        )

    for line in lines:
        stripped = line.strip()
        if not in_fence:
            fm = _FENCE_OPEN_RE.match(line)
            if fm:
                fc = fm.group(1)
                info = fm.group(2)
                # Skip single-line inline triple-backtick code like ```` ```foo``` ````
                if not (fc[0] == "`" and "`" in info):
                    in_fence = True
                    fence_char = fc[0]
                    fence_len = len(fc)
        else:
            close_pat = rf"^[ \t>]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$"
            if re.match(close_pat, line):
                in_fence = False
                fence_char = ""
                fence_len = 0

        if not in_fence:
            # Handle both opening `$$` and closing `x = y $$` cleanly (even/odd backslash safe)
            starts_dd, ends_dd, dd_cnt = _line_has_unescaped_ddollar(stripped)
            if dd_cnt % 2 == 1:
                if not in_display_math and starts_dd:
                    in_display_math = True
                elif in_display_math and (starts_dd or ends_dd):
                    in_display_math = False
                elif dd_cnt == 1:
                    in_display_math = not in_display_math

            # Strip inline code before counting HTML block tags so prose like `` `<table>` `` doesn't lock depth
            no_code = re.sub(r"`[^`\n]+`", "", line)
            html_depth += len(_HTML_OPEN_BLOCK_RE.findall(no_code))
            html_depth -= len(_HTML_CLOSE_BLOCK_RE.findall(no_code))
            if html_depth < 0:
                html_depth = 0

        if can_break(line) and bool(heading_re.match(line)) and cur_len >= max_chars and cur:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0

        cur.append(line)
        cur_len += len(line) + 1

        if can_break(line) and not line.strip() and cur_len >= int(max_chars * 1.4):
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0
        elif can_break(line) and cur_len >= max_chars * 2:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0

    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if c.strip()]


_IMG_MD_SRC_RE = re.compile(
    r"!\[[^\]]*\]\((?:<([^>]+)>|([^)\"'<\s]+(?:[ \t]+[^)\"'<\s]+)*))"
)
_IMG_WIKI_SRC_RE = re.compile(r"!\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
_IMG_HTML_SRC_RE = re.compile(r'<img\b[^>]*?\bsrc=["\']([^"\']+)["\']', re.IGNORECASE)
_GFM_TABLE_SEP_RE = re.compile(
    r"(?m)^(?:[ \t]*>[ \t]*)?[ \t]*\|?(?:[ \t]*:?-{2,}:?[ \t]*\|)+[ \t]*:?-{2,}:?[ \t]*\|?[ \t]*$"
)
# Bounded so `<details>` NEVER spans past its own `</details>` into a later unrelated ```mermaid``` block!
_MERMAID_BLOCK_RE = re.compile(
    r"(?:<details\b[^>]*>(?:(?!</details>).)*?)?```mermaid\b.*?```(?:(?:(?!<details\b).)*?</details>)?",
    re.IGNORECASE | re.DOTALL,
)
_CALLOUT_START_RE = re.compile(r"(?m)^[ \t]*>[ \t]*\[![A-Za-z0-9_-]+\]")
_FOOTNOTE_DEF_RE = re.compile(r"(?m)^\[\^(\d{1,3})\]:[ \t]+")


def _count_structural_elements(text: str) -> Dict[str, Any]:
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(text)
    fenced_code = sum(1 for sp in masker.spans if sp.kind == "fenced_code")

    images: List[str] = []
    for m in _IMG_MD_SRC_RE.finditer(masked):
        src = (m.group(1) or m.group(2) or "").strip()
        if src:
            images.append(src)
    for m in _IMG_WIKI_SRC_RE.finditer(masked):
        src = m.group(1).strip()
        if src:
            images.append(src)
    for m in _IMG_HTML_SRC_RE.finditer(masked):
        src = m.group(1).strip()
        if src:
            images.append(src)

    html_tables = len(re.findall(r"<table\b", masked, re.IGNORECASE))
    gfm_tables = len(_GFM_TABLE_SEP_RE.findall(masked))
    display_eqs = len(iter_display_math_spans(masked))

    # Mask display math before counting inline math
    disp_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
    )
    no_disp = disp_masker.mask(masked)
    inline_eqs = len(iter_inline_math_spans(no_disp))

    headings = len(re.findall(r"(?m)^\s{0,3}#{1,6}\s+\S", masked))
    callouts = len(_CALLOUT_START_RE.findall(masked))
    footnote_defs = len(_FOOTNOTE_DEF_RE.findall(masked))
    non_ws_chars = len(re.sub(r"\s+", "", text))
    return {
        "images": images,
        "tables": html_tables + gfm_tables,
        "display_eqs": display_eqs,
        "inline_eqs": inline_eqs,
        "headings": headings,
        "fenced_code": fenced_code,
        "callouts": callouts,
        "footnote_defs": footnote_defs,
        "non_ws_chars": non_ws_chars,
    }


def validate_chunk_preservation(
    original: str,
    candidate: str,
    *,
    max_loss_ratio: float = 0.15,
    allow_mermaid_removal: bool = False,
) -> Tuple[bool, List[str]]:
    """Strict no-content-loss guard comparing LLM output against original chunk.

    Rejects any candidate that:
    - Loses more than `max_loss_ratio` (default 15%) of non-whitespace text, OR
    - Drops any image path (Markdown, Obsidian `![[...]]`, or HTML `<img>`), OR
    - Drops any table (GFM or HTML), OR
    - Drops any display equation (`$$...$$`) or wipes/heavily drops inline math (`$...$`), OR
    - Drops any heading, fenced code block, callout (`> [!...]`), or footnote definition.
    """
    baseline = (
        _MERMAID_BLOCK_RE.sub("", original) if allow_mermaid_removal else original
    )
    orig_s = _count_structural_elements(baseline)
    cand_s = _count_structural_elements(candidate)
    reasons: List[str] = []

    if orig_s["non_ws_chars"] > 0:
        min_allowed = orig_s["non_ws_chars"] * (1.0 - max_loss_ratio)
        if cand_s["non_ws_chars"] < min_allowed:
            loss_pct = (1.0 - cand_s["non_ws_chars"] / orig_s["non_ws_chars"]) * 100.0
            reasons.append(
                f"Text loss {loss_pct:.1f}% exceeds allowed {max_loss_ratio * 100:.0f}% threshold."
            )

    # Every original image path must still appear
    orig_imgs = orig_s["images"]
    cand_imgs = cand_s["images"]
    if len(cand_imgs) < len(orig_imgs):
        reasons.append(
            f"Image count dropped ({len(orig_imgs)} -> {len(cand_imgs)})."
        )
    else:
        cand_set = set(cand_imgs)
        missing_imgs = [p for p in orig_imgs if p not in cand_set]
        if missing_imgs:
            reasons.append(f"Missing image reference(s): {missing_imgs}.")

    if cand_s["tables"] < orig_s["tables"]:
        reasons.append(
            f"Table count dropped ({orig_s['tables']} -> {cand_s['tables']})."
        )

    if cand_s["display_eqs"] < orig_s["display_eqs"]:
        reasons.append(
            f"Display equation count dropped ({orig_s['display_eqs']} -> {cand_s['display_eqs']})."
        )

    if orig_s["inline_eqs"] > 0 and cand_s["inline_eqs"] == 0:
        reasons.append(
            f"Inline math wiped ({orig_s['inline_eqs']} -> 0)."
        )
    elif orig_s["inline_eqs"] >= 3 and cand_s["inline_eqs"] < int(orig_s["inline_eqs"] * 0.7):
        reasons.append(
            f"Inline math count dropped significantly ({orig_s['inline_eqs']} -> {cand_s['inline_eqs']})."
        )

    if cand_s["headings"] < orig_s["headings"]:
        reasons.append(
            f"Heading count dropped ({orig_s['headings']} -> {cand_s['headings']})."
        )

    if cand_s["fenced_code"] < orig_s["fenced_code"]:
        reasons.append(
            f"Fenced code block count dropped ({orig_s['fenced_code']} -> {cand_s['fenced_code']})."
        )

    if cand_s["callouts"] < orig_s["callouts"]:
        reasons.append(
            f"Callout count dropped ({orig_s['callouts']} -> {cand_s['callouts']})."
        )

    if cand_s["footnote_defs"] < orig_s["footnote_defs"]:
        reasons.append(
            f"Footnote definition count dropped ({orig_s['footnote_defs']} -> {cand_s['footnote_defs']})."
        )

    return len(reasons) == 0, reasons


def _load_cache(path: Optional[Path]) -> Dict[str, str]:
    cache: Dict[str, str] = {}
    if path and Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cache[obj["hash"]] = obj["result"]
            except (ValueError, KeyError):
                continue
    return cache


def _save_cache(path: Optional[Path], key: str, result: str) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"hash": key, "result": result}, ensure_ascii=False) + "\n")
        f.flush()


def _run_guarded_chunks(
    llm_client: Any,
    text: str,
    system_prompt: str,
    *,
    op_salt: str,
    max_chars: int = 10000,
    max_loss_ratio: float = 0.15,
    allow_mermaid_removal: bool = False,
    checkpoint_path: Optional[Path] = None,
    keep_checkpoint: bool = False,
) -> LLMPolishResult:
    # Preserve leading YAML frontmatter untouched (supports BOM, CRLF, empty block)
    fm_match = _LEADING_YAML_FM_RE.match(text)
    frontmatter_prefix = fm_match.group(0) if fm_match else ""
    body = text[len(frontmatter_prefix) :]

    chunks = _split_chunks_safe(body, max_chars=max_chars)
    cache = _load_cache(checkpoint_path)
    model_name = getattr(llm_client, "model", "unknown")
    prompt_sig = hashlib.sha1(system_prompt.encode("utf-8")).hexdigest()[:8]

    out_chunks: List[str] = []
    accepted = 0
    rejected = 0
    warnings: List[str] = []

    for idx, chunk in enumerate(chunks, 1):
        key = hashlib.sha1(
            f"{op_salt}|{model_name}|{prompt_sig}|{max_loss_ratio:.3f}\x00{chunk}".encode("utf-8")
        ).hexdigest()[:16]
        if key in cache:
            out_chunks.append(cache[key].rstrip())
            accepted += 1
            continue

        raw_out, finish_reason = _call_llm(llm_client, system_prompt, chunk)
        candidate = _strip_outer_fence(raw_out).rstrip()

        if finish_reason == "length":
            rejected += 1
            warnings.append(
                f"Chunk {idx}/{len(chunks)} truncated (finish_reason=length); kept original chunk."
            )
            out_chunks.append(chunk.rstrip())
            continue

        ok, reasons = validate_chunk_preservation(
            chunk,
            candidate,
            max_loss_ratio=max_loss_ratio,
            allow_mermaid_removal=allow_mermaid_removal,
        )
        if not ok:
            rejected += 1
            warnings.append(
                f"Chunk {idx}/{len(chunks)} rejected by no-content-loss guard ({'; '.join(reasons)}); kept original chunk."
            )
            out_chunks.append(chunk.rstrip())
            continue

        _save_cache(checkpoint_path, key, candidate)
        cache[key] = candidate
        out_chunks.append(candidate)
        accepted += 1

    # Remove temporary checkpoint file on clean completion so Obsidian vault stays 100% clean
    if checkpoint_path and rejected == 0 and not keep_checkpoint:
        try:
            Path(checkpoint_path).unlink(missing_ok=True)
        except OSError:
            pass

    rebuilt = frontmatter_prefix + "\n\n".join(out_chunks) + ("\n" if out_chunks else "")
    return LLMPolishResult(
        text=rebuilt,
        chunks_total=len(chunks),
        chunks_accepted=accepted,
        chunks_rejected=rejected,
        warnings=warnings,
    )


def llm_fix_markdown(
    llm_client: Any,
    text: str,
    *,
    max_chars: int = 10000,
    checkpoint_path: Optional[Path] = None,
    keep_checkpoint: bool = False,
) -> LLMPolishResult:
    """Legacy `fix` formatting & Mermaid diagram error repair/removal (keeping image & caption).

    Guarded by strict preservation checks (allowing removal of broken Mermaid blocks).
    """
    return _run_guarded_chunks(
        llm_client,
        text,
        FIX_SYSTEM,
        op_salt="fix",
        max_chars=max_chars,
        max_loss_ratio=0.15,
        allow_mermaid_removal=True,
        checkpoint_path=checkpoint_path,
        keep_checkpoint=keep_checkpoint,
    )


def llm_polish_markdown(
    llm_client: Any,
    text: str,
    opts: Optional[LLMPolishOptions] = None,
) -> LLMPolishResult:
    """Optional `--llm` semantic polish for leftover English headings/captions & floating-figure repair.

    Protected by strict no-content-loss guard rejecting chunks losing >15% text
    or dropping images, tables, display/inline equations, headings, code blocks, callouts, or footnotes.
    """
    opts = opts or LLMPolishOptions()
    return _run_guarded_chunks(
        llm_client,
        text,
        SEMANTIC_POLISH_SYSTEM,
        op_salt=f"polish|{opts.target_lang}",
        max_chars=opts.max_chars,
        max_loss_ratio=opts.max_loss_ratio,
        allow_mermaid_removal=opts.allow_mermaid_removal,
        checkpoint_path=opts.checkpoint_path,
        keep_checkpoint=opts.keep_checkpoint,
    )
