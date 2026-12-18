"""Optional LLM-assisted polish operations with strict no-content-loss guards.

Provides:
- `clean_before_toc`: legacy `clean` TOC-boundary detector with heuristic fallback
  and optional collapsible `> [!info]-` front-matter callout wrapper (zero `##` inside).
- `llm_fix_markdown`: legacy `fix` formatting & Mermaid error repair/removal while
  preserving images and captions.
- `llm_polish_markdown`: opt-in `--llm` semantic polish targeting leftover source-language
  headings/captions and floating-figure sentence repair, protected by a strict
  no-content-loss diff guard.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from mineru_md.llm.checkpoint import CheckpointStore, build_salt, is_vietnamese_lang
from mineru_md.llm.client import (
    LLMAuthError,
    LLMBudgetExceededError,
    LLMCancelledError,
    LLMClient,
)
from mineru_md.llm.presets import MAX_WORKERS, estimate_provider_cost
from mineru_md.translate.chunker import split_markdown_chunks, strip_outer_fence

from .spans import (
    SpanMasker,
    iter_display_math_spans,
    iter_inline_math_spans,
)

# Backwards-compatible alias for tests/callers importing `_split_chunks_safe`.
_split_chunks_safe = split_markdown_chunks

CLEAN_HEAD_CHARS = 12000

_TRUNCATED_FINISH_REASONS = frozenset(
    {"length", "max_tokens", "content_filter", "recitation", "safety"}
)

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


def build_semantic_polish_system_prompt(target_lang: str = "Vietnamese") -> str:
    """Build target-language-aware system prompt for optional `--llm` semantic polish."""
    lang = (target_lang or "Vietnamese").strip()
    loanword_rule = (
        "- STANDARD TECHNICAL LOANWORDS: Preserve internationally standard engineering loanwords "
        "(e.g., minterm, maxterm, implicant, don't care, K-map, SOP/POS, flip-flop, latch, mux, "
        "pipeline, hazard, stall, flush, cache, little-endian/big-endian, testbench, one-hot, "
        "dirty bit, register file, netlist, breadboard) cleanly in English — NEVER re-translate "
        "them into awkward literal calques."
    )
    if is_vietnamese_lang(lang):
        loanword_rule += (
            " Explicitly FORBIDDEN Vietnamese calques: `minterm != tiểu hạng`, `maxterm != đại hạng`, "
            "`asserted != khẳng định` (use `tích cực` / `được kích hoạt`), `hazard != hiểm họa`, "
            "`testbench != bàn kiểm thử`, `dirty bit != bit bẩn`, `pipeline != đường ống hóa`, "
            "`register file != tệp thanh ghi`."
        )
    return (
        f"You are a meticulous technical editor polishing a {lang} textbook chapter in Obsidian Markdown. "
        "Follow these rules strictly:\n"
        "- Output ONLY the polished Markdown — no explanations, do NOT wrap the output in a code fence.\n"
        "- Translate any leftover untranslated source-language headings, figure/table captions, table headers, "
        f"or mid-sentence prose fragments into natural technical {lang} (keeping standard technical acronyms, "
        "Tier A technical loanwords, and first-mention English terms in parentheses where appropriate).\n"
        f"{loanword_rule}\n"
        "- If a floating figure/image block interrupts a sentence mid-way (sentence ends without terminal punctuation "
        "before the image and continues lowercase/math after the caption), smoothly rejoin the split sentence into one "
        "complete paragraph and place the intact figure + caption immediately after that paragraph.\n"
        "- NEVER drop, summarize, or shorten paragraphs. NEVER delete or modify image paths `![...](images/...)`, "
        "`|WIDTH` / `\\|WIDTH`, LaTeX equations `$$...$$` / `$...$`, tables, callouts, footnotes, or code blocks.\n"
        "- Keep all heading levels (`#`, `##`, `###`, `####`) and section numbers intact."
    )


SEMANTIC_POLISH_SYSTEM = build_semantic_polish_system_prompt("Vietnamese")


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
    workers: int = 1
    max_cost_usd: Optional[float] = None
    max_calls: Optional[int] = None
    cancel_event: Optional[threading.Event] = None


@dataclass
class LLMPolishResult:
    """Result of `llm_fix_markdown` or `llm_polish_markdown`."""

    text: str
    chunks_total: int = 0
    chunks_accepted: int = 0
    chunks_rejected: int = 0
    warnings: List[str] = field(default_factory=list)
    chunks_cached: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0


def _call_llm(
    llm_client: Any,
    system: str,
    user: str,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, Optional[str], int, int]:
    """Invoke `LLMClient.chat_response()` (or compatible mock client) returning text, finish_reason, and usage."""
    if isinstance(llm_client, LLMClient):
        resp = llm_client.chat_response(system, user, cancel_event=cancel_event)
        return resp.text, resp.finish_reason, resp.prompt_tokens, resp.completion_tokens

    if hasattr(llm_client, "chat_response") and callable(llm_client.chat_response):
        fn = llm_client.chat_response
        if cancel_event is not None and _accepts_kwarg(fn, "cancel_event"):
            resp = fn(system, user, cancel_event=cancel_event)
        else:
            resp = fn(system, user)
    else:
        resp = llm_client.chat(system, user)

    if isinstance(resp, str):
        return resp, None, 0, 0
    text = getattr(resp, "text", None)
    if text is None:
        text = str(resp)
    finish_reason = getattr(resp, "finish_reason", None)
    prompt_tokens = int(getattr(resp, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(resp, "completion_tokens", 0) or 0)
    return text, finish_reason, prompt_tokens, completion_tokens


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


def _parse_marker(res: str) -> str:
    cleaned = strip_outer_fence(res, allow_json=True).strip()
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
    to heuristic TOC detection when `llm_client` is None, raises a transient exception, or fails
    to return a valid verbatim marker. Authentication and cancellation errors always propagate.
    """
    fm_match = _LEADING_YAML_FM_RE.match(text)
    yaml_prefix = fm_match.group(0) if fm_match else ""
    body = text[len(yaml_prefix) :]

    marker: Optional[str] = None
    pos = -1

    if llm_client is not None:
        head = body[:head_chars]
        try:
            raw_res, _, _, _ = _call_llm(llm_client, CLEAN_SYSTEM, head)
            cand = _parse_marker(raw_res)
            if cand:
                pos = _find_marker_pos(body, cand)
                if pos > 0:
                    marker = cand
        except (LLMAuthError, LLMCancelledError, LLMBudgetExceededError):
            raise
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
# Strict no-content-loss guard
# --------------------------------------------------------------------------- #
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
    - Drops or swaps any image path multiplicity (Markdown, Obsidian `![[...]]`, or HTML `<img>`), OR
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

    # Every original image path must appear with at least the same multiplicity (Counter check).
    orig_imgs = orig_s["images"]
    cand_imgs = cand_s["images"]
    if len(cand_imgs) < len(orig_imgs):
        reasons.append(
            f"Image count dropped ({len(orig_imgs)} -> {len(cand_imgs)})."
        )
    else:
        orig_counts = Counter(orig_imgs)
        cand_counts = Counter(cand_imgs)
        missing_imgs = [
            f"{p} ({cand_counts.get(p, 0)}/{cnt})"
            for p, cnt in orig_counts.items()
            if cand_counts.get(p, 0) < cnt
        ]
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


class _PolishBudgetGuard:
    """Thread-safe cancellation + cost/call-count guard for LLM polish passes."""

    def __init__(
        self,
        *,
        max_cost_usd: Optional[float] = None,
        max_calls: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
        cost_fn: Optional[Callable[[int, int], float]] = None,
    ) -> None:
        self.max_cost_usd = max_cost_usd
        self.max_calls = max_calls
        self.cancel_event = cancel_event if cancel_event is not None else threading.Event()
        self._cost_fn = cost_fn or (lambda _p, _c: 0.0)
        self._lock = threading.Lock()
        self.calls_made = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.fatal_error: Optional[BaseException] = None

    def trip(self, exc: BaseException) -> None:
        """Record the first root-cause fatal exception and signal cancellation to all workers."""
        with self._lock:
            if self.fatal_error is None:
                self.fatal_error = exc
        self.cancel_event.set()

    def before_call(self) -> None:
        if self.cancel_event.is_set():
            raise LLMCancelledError("LLM polish cancelled.")
        with self._lock:
            if self.cancel_event.is_set():
                raise LLMCancelledError("LLM polish cancelled.")
            if self.max_calls is not None and self.calls_made >= self.max_calls:
                err = LLMBudgetExceededError(
                    f"LLM polish max_calls budget reached ({self.calls_made}/{self.max_calls})."
                )
                if self.fatal_error is None:
                    self.fatal_error = err
                self.cancel_event.set()
                raise err
            if self.max_cost_usd is not None:
                spent = self._cost_fn(self.prompt_tokens, self.completion_tokens)
                if spent >= self.max_cost_usd:
                    err = LLMBudgetExceededError(
                        f"Estimated LLM polish cost (${spent:.4f}) reached max_cost_usd (${self.max_cost_usd:.4f})."
                    )
                    if self.fatal_error is None:
                        self.fatal_error = err
                    self.cancel_event.set()
                    raise err
            self.calls_made += 1

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self.prompt_tokens += max(0, int(prompt_tokens))
            self.completion_tokens += max(0, int(completion_tokens))
            if self.max_cost_usd is not None:
                spent = self._cost_fn(self.prompt_tokens, self.completion_tokens)
                if spent > self.max_cost_usd:
                    err = LLMBudgetExceededError(
                        f"Estimated LLM polish cost (${spent:.4f}) exceeded max_cost_usd (${self.max_cost_usd:.4f})."
                    )
                    if self.fatal_error is None:
                        self.fatal_error = err
                    self.cancel_event.set()
                    raise err


@dataclass
class _PolishChunkOutcome:
    index: int
    text: str
    accepted: bool
    warning: Optional[str]
    prompt_tokens: int
    completion_tokens: int


def _run_guarded_chunks(
    llm_client: Any,
    text: str,
    system_prompt: str,
    *,
    op: str,
    target_lang: str = "",
    max_chars: int = 10000,
    max_loss_ratio: float = 0.15,
    allow_mermaid_removal: bool = False,
    checkpoint_path: Optional[Path] = None,
    keep_checkpoint: bool = False,
    workers: int = 1,
    max_cost_usd: Optional[float] = None,
    max_calls: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
) -> LLMPolishResult:
    # Preserve leading YAML frontmatter untouched (supports BOM, CRLF, empty block)
    fm_match = _LEADING_YAML_FM_RE.match(text)
    frontmatter_prefix = fm_match.group(0) if fm_match else ""
    body = text[len(frontmatter_prefix) :]

    chunks = split_markdown_chunks(body, max_chars=max_chars)
    total_chunks = len(chunks)
    if total_chunks == 0:
        return LLMPolishResult(text=frontmatter_prefix, chunks_total=0)

    provider_name = str(getattr(llm_client, "provider", "") or "")
    model_name = str(getattr(llm_client, "model", "unknown") or "unknown")
    prompt_sig = hashlib.sha1(system_prompt.encode("utf-8")).hexdigest()[:8]

    salt = build_salt(
        op=op,
        provider=provider_name,
        model=model_name,
        target_lang=target_lang,
        prompt_v=prompt_sig,
        extra_hash=f"loss={max_loss_ratio:.3f}|mrm={int(allow_mermaid_removal)}",
    )
    store = CheckpointStore(checkpoint_path, salt=salt, auto_load=True)

    out_chunks: List[Optional[str]] = [None] * total_chunks
    pending: List[Tuple[int, str]] = []
    accepted = 0
    cached_count = 0
    rejected = 0
    warnings: List[str] = []
    prompt_tokens = 0
    completion_tokens = 0

    for idx, chunk in enumerate(chunks):
        cached = store.get(chunk)
        if cached is not None:
            out_chunks[idx] = cached.rstrip()
            accepted += 1
            cached_count += 1
        else:
            pending.append((idx, chunk))

    cost_fn = lambda p_tok, c_tok: estimate_provider_cost(
        provider_name, p_tok, c_tok, model=model_name
    )
    guard = _PolishBudgetGuard(
        max_cost_usd=max_cost_usd,
        max_calls=max_calls,
        cancel_event=cancel_event,
        cost_fn=cost_fn,
    )

    def _process_one(idx: int, chunk: str) -> _PolishChunkOutcome:
        try:
            guard.before_call()
            raw_out, finish_reason, p_tok, c_tok = _call_llm(
                llm_client,
                system_prompt,
                chunk,
                cancel_event=guard.cancel_event,
            )
            guard.record_usage(p_tok, c_tok)
        except (LLMAuthError, LLMBudgetExceededError, KeyboardInterrupt) as exc:
            guard.trip(exc)
            raise

        candidate = strip_outer_fence(raw_out).rstrip()
        norm_finish = (finish_reason or "").strip().lower()
        if norm_finish in _TRUNCATED_FINISH_REASONS:
            return _PolishChunkOutcome(
                index=idx,
                text=chunk.rstrip(),
                accepted=False,
                warning=(
                    f"Chunk {idx + 1}/{total_chunks} truncated/filtered "
                    f"(finish_reason={finish_reason!r}); kept original chunk."
                ),
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )

        ok, reasons = validate_chunk_preservation(
            chunk,
            candidate,
            max_loss_ratio=max_loss_ratio,
            allow_mermaid_removal=allow_mermaid_removal,
        )
        if not ok:
            return _PolishChunkOutcome(
                index=idx,
                text=chunk.rstrip(),
                accepted=False,
                warning=(
                    f"Chunk {idx + 1}/{total_chunks} rejected by no-content-loss guard "
                    f"({'; '.join(reasons)}); kept original chunk."
                ),
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )

        store.put(chunk, candidate, index=idx + 1)
        return _PolishChunkOutcome(
            index=idx,
            text=candidate,
            accepted=True,
            warning=None,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )

    if pending:
        eff_workers = max(1, min(MAX_WORKERS, int(workers), len(pending)))
        if eff_workers == 1:
            try:
                for idx, chunk in pending:
                    outcome = _process_one(idx, chunk)
                    out_chunks[outcome.index] = outcome.text
                    prompt_tokens += outcome.prompt_tokens
                    completion_tokens += outcome.completion_tokens
                    if outcome.accepted:
                        accepted += 1
                    else:
                        rejected += 1
                        if outcome.warning:
                            warnings.append(outcome.warning)
            except BaseException:
                guard.cancel_event.set()
                raise
        else:
            executor = ThreadPoolExecutor(max_workers=eff_workers)
            aborted = False
            futures = {
                executor.submit(_process_one, idx, chunk): idx for idx, chunk in pending
            }
            try:
                for fut in as_completed(futures):
                    outcome = fut.result()
                    out_chunks[outcome.index] = outcome.text
                    prompt_tokens += outcome.prompt_tokens
                    completion_tokens += outcome.completion_tokens
                    if outcome.accepted:
                        accepted += 1
                    else:
                        rejected += 1
                        if outcome.warning:
                            warnings.append(outcome.warning)
            except BaseException as exc:
                aborted = True
                guard.cancel_event.set()
                for pending_fut in futures:
                    pending_fut.cancel()
                if isinstance(exc, LLMCancelledError) and guard.fatal_error is not None:
                    raise guard.fatal_error from None
                raise
            finally:
                executor.shutdown(wait=not aborted, cancel_futures=aborted)

    # Remove temporary checkpoint file on clean completion so Obsidian vault stays 100% clean
    if checkpoint_path and rejected == 0 and not keep_checkpoint:
        store.cleanup()

    ordered = [c if c is not None else "" for c in out_chunks]
    rebuilt = frontmatter_prefix + "\n\n".join(ordered) + ("\n" if ordered else "")
    est_cost = estimate_provider_cost(
        provider_name, prompt_tokens, completion_tokens, model=model_name
    )
    return LLMPolishResult(
        text=rebuilt,
        chunks_total=total_chunks,
        chunks_accepted=accepted,
        chunks_rejected=rejected,
        warnings=warnings,
        chunks_cached=cached_count,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost_usd=est_cost,
    )


def llm_fix_markdown(
    llm_client: Any,
    text: str,
    *,
    max_chars: int = 10000,
    checkpoint_path: Optional[Path] = None,
    keep_checkpoint: bool = False,
    workers: int = 1,
    max_cost_usd: Optional[float] = None,
    max_calls: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
) -> LLMPolishResult:
    """Legacy `fix` formatting & Mermaid diagram error repair/removal (keeping image & caption).

    Guarded by strict preservation checks (allowing removal of broken Mermaid blocks).
    """
    return _run_guarded_chunks(
        llm_client,
        text,
        FIX_SYSTEM,
        op="fix",
        max_chars=max_chars,
        max_loss_ratio=0.15,
        allow_mermaid_removal=True,
        checkpoint_path=checkpoint_path,
        keep_checkpoint=keep_checkpoint,
        workers=workers,
        max_cost_usd=max_cost_usd,
        max_calls=max_calls,
        cancel_event=cancel_event,
    )


def llm_polish_markdown(
    llm_client: Any,
    text: str,
    opts: Optional[LLMPolishOptions] = None,
) -> LLMPolishResult:
    """Optional `--llm` semantic polish for leftover source headings/captions & floating-figure repair.

    Protected by strict no-content-loss guard rejecting chunks losing >15% text
    or dropping images, tables, display/inline equations, headings, code blocks, callouts, or footnotes.
    """
    opts = opts or LLMPolishOptions()
    system_prompt = build_semantic_polish_system_prompt(opts.target_lang)
    return _run_guarded_chunks(
        llm_client,
        text,
        system_prompt,
        op="polish",
        target_lang=opts.target_lang,
        max_chars=opts.max_chars,
        max_loss_ratio=opts.max_loss_ratio,
        allow_mermaid_removal=opts.allow_mermaid_removal,
        checkpoint_path=opts.checkpoint_path,
        keep_checkpoint=opts.keep_checkpoint,
        workers=opts.workers,
        max_cost_usd=opts.max_cost_usd,
        max_calls=opts.max_calls,
        cancel_event=opts.cancel_event,
    )
