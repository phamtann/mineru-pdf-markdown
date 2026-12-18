"""Stage 2 high-concurrency Markdown translation engine with truncation guard.

Features:
- Concurrent chunk translation via `ThreadPoolExecutor(max_workers=opts.workers)`
  preserving exact original chunk order on reassembly.
- Thread-safe JSONL checkpointing keyed by `op|provider|model|target_lang|glossary_hash|prompt_v`.
- Truncation & Silent-Drop Guard checking `finish_reason == "length"` AND per-chunk
  structural invariants (non-code char ratio < 0.55, missing image links, display math
  `$$` block count mismatch, missing headings, unclosed blocks, and abrupt mid-sentence
  cutoffs). Failed chunks are recursively split (`// 2` down to `MIN_CHUNK_CHARS`) and
  retried; incomplete chunks are NEVER cached.
- Dry-run estimator (`estimate_translation`) reporting chunk counts, estimated tokens,
  provider USD cost, and ETA with zero API calls.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

from mineru_md.llm.checkpoint import CheckpointStore, build_salt, is_vietnamese_lang
from mineru_md.llm.client import (
    LLMAuthError,
    LLMBudgetExceededError,
    LLMCancelledError,
    LLMClient,
    LLMContextLengthError,
)
from mineru_md.llm.presets import (
    DEFAULT_PROVIDER,
    estimate_provider_cost,
    resolve_provider_settings,
)

from .chunker import (
    DEFAULT_MAX_CHARS,
    MIN_CHUNK_CHARS,
    _FENCE_OPEN_RE,
    _INLINE_CODE_RE,
    _count_display_math_delimiters,
    _html_depth_delta,
    _is_closing_fence,
    split_markdown_chunks,
    strip_outer_fence,
)
from .glossary import Glossary
from .prompts import PROMPT_VERSION, build_translate_system_prompt

ProgressCallback = Callable[[int, int, str], None]

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_MD_IMG_RE = re.compile(r"!\[[^\]]*\]\(\s*(?:<([^>]+)>|((?:[^()\s]|\([^()\s]*\))+))")
_WIKI_IMG_RE = re.compile(r"!\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
_HTML_IMG_RE = re.compile(r"""<img[^>]+?\ssrc=["']([^"']+)["']""", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+")
_HTML_TABLE_OPEN_RE = re.compile(r"<table(?=\s|>|/|$)[^>]*>?", re.IGNORECASE)
_HTML_TR_OPEN_RE = re.compile(r"<tr(?=\s|>|/|$)[^>]*>?", re.IGNORECASE)
_PIPE_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_PIPE_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{1,}:?\s*\|)+\s*$")
_UNESCAPED_DOLLAR2_RE = re.compile(r"(?<!\\)(?:\\\\)*\$\$")
_UNESCAPED_SINGLE_DOLLAR_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)")
_CURRENCY_DOLLAR_RE = re.compile(
    r"(?<!\\)(?<!\$)\$\d+(?:,\d{3})*(?:\.\d+)?(?=[.,;:!?)}\]]?(?:\s+(?![+\-*/=<>\\^_])|$))"
)
_LEADING_YAML_FM_RE = re.compile(
    r"\A\ufeff?---[ \t]*\r?\n(?:.*?\r?\n)?---[ \t]*(?:\r?\n)+",
    re.DOTALL,
)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_TRUNCATED_FINISH_REASONS = frozenset(
    {"length", "max_tokens", "content_filter", "recitation", "safety"}
)
_TERMINAL_PUNCT_RE = re.compile(
    r"""(?:[.!?:;)\]}»”’"'`$>*_。！？：；》」』）】〉〕…‥．]|</[A-Za-z0-9]+>)\s*$"""
)
_STRICT_SENTENCE_END_RE = re.compile(
    r"""[.!?。！？．](?:[)\]}"'»”’*_》」』）】〉〕]*)\s*$"""
)
_DANGLING_PUNCT_RE = re.compile(r"(?:[,(\[{\\]|\s[-–—])\s*$")

_DANGLING_END_WORDS = frozenset(
    {
        # Vietnamese prepositions / conjunctions / articles that cannot end a complete sentence
        "trên",
        "dưới",
        "của",
        "và",
        "hoặc",
        "với",
        "trong",
        "cho",
        "để",
        "là",
        "tại",
        "từ",
        "bởi",
        "như",
        "về",
        "khi",
        "nếu",
        "thì",
        "mà",
        "các",
        "một",
        "những",
        "nhưng",
        "vì",
        "do",
        "theo",
        "bằng",
        "giữa",
        "cùng",
        "hay",
        "vào",
        "qua",
        "đến",
        "tới",
        # English dangling connectors
        "and",
        "or",
        "the",
        "of",
        "in",
        "on",
        "to",
        "for",
        "with",
        "by",
        "from",
        "that",
        "which",
        "is",
        "are",
        "was",
        "were",
        "a",
        "an",
    }
)


@dataclass
class TranslateOptions:
    """Configuration options for Stage 2 Markdown translation."""

    target_lang: str = "Vietnamese"
    provider: str = DEFAULT_PROVIDER
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    thinking_level: Optional[str] = None
    reasoning_effort: Optional[str] = None
    max_chars: int = DEFAULT_MAX_CHARS
    min_chunk_chars: int = MIN_CHUNK_CHARS
    workers: Optional[int] = None
    rpm: Optional[int] = None
    glossary: Optional[Glossary] = None
    domain: Optional[str] = None
    glossary_path: Optional[Union[Path, str]] = None
    checkpoint_path: Optional[Union[Path, str]] = None
    no_resume: bool = False
    keep_checkpoint: bool = False
    extra_instructions: str = ""
    min_char_ratio: float = 0.55
    max_char_ratio: float = 3.5
    max_split_depth: int = 4
    timeout: float = 300.0
    max_retries: int = 5
    dry_run: bool = False
    max_cost_usd: Optional[float] = None
    max_calls: Optional[int] = None
    cancel_event: Optional[threading.Event] = None


@dataclass(frozen=True)
class TranslationEstimate:
    """Dry-run cost, token, chunk, and time estimate without making LLM calls."""

    provider: str
    model: str
    target_lang: str
    chunk_count: int
    cached_chunks: int
    pending_chunks: int
    total_chars: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float
    workers: int
    estimated_seconds: float
    glossary_fingerprint: str


@dataclass(frozen=True)
class ChunkValidationIssue:
    """Single structural or truncation guard violation detected on a translated chunk."""

    code: str
    detail: str


@dataclass
class TranslateResult:
    """Structured outcome of `translate_markdown`."""

    text: str
    chunk_count: int
    cached_chunks: int
    translated_chunks: int
    split_retries: int = 0
    incomplete_chunks: int = 0
    warnings: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    provider: str = DEFAULT_PROVIDER
    model: str = ""


def _split_leading_frontmatter(text: str) -> Tuple[str, str]:
    """Separate optional leading YAML frontmatter (`---...---`) from the Markdown body."""
    m = _LEADING_YAML_FM_RE.match(text)
    if m:
        return m.group(0), text[m.end() :]
    return "", text


def _strip_fenced_code(text: str) -> Tuple[str, bool, int]:
    """Return (text_without_fenced_code, has_unclosed_fence, closed_fence_count)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept: List[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_bq = 0
    fence_count = 0

    for line in lines:
        if in_fence:
            if _is_closing_fence(line, fence_char, fence_len, fence_bq):
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_bq = 0
                fence_count += 1
            continue
        m = _FENCE_OPEN_RE.match(line)
        if m:
            seq = m.group("seq")
            info = m.group("info")
            bq_d = m.group("bq").count(">")
            if not (seq[0] == "`" and "`" in info):
                in_fence = True
                fence_char = seq[0]
                fence_len = len(seq)
                fence_bq = bq_d
                continue
        kept.append(line)

    return "\n".join(kept), in_fence, fence_count


def _extract_images(non_code_text: str) -> Counter:
    """Extract multiset of image target paths from Markdown, Obsidian wikilinks, and HTML tags."""
    counts: Counter = Counter()
    for m in _MD_IMG_RE.finditer(non_code_text):
        raw_target = m.group(1) if m.group(1) is not None else m.group(2)
        target = (raw_target or "").strip().strip('"').strip("'")
        if target:
            counts[target] += 1
    for m in _WIKI_IMG_RE.finditer(non_code_text):
        target = m.group(1).strip()
        if target:
            counts[target] += 1
    for m in _HTML_IMG_RE.finditer(non_code_text):
        target = m.group(1).strip()
        if target:
            counts[target] += 1
    return counts


def _count_table_structures(non_code_text: str) -> Tuple[int, int]:
    """Return ``(table_count, data_row_count)`` across both HTML ``<table>`` and GFM pipe tables."""
    html_tables = len(_HTML_TABLE_OPEN_RE.findall(non_code_text))
    html_rows = len(_HTML_TR_OPEN_RE.findall(non_code_text))

    pipe_tables = 0
    pipe_rows = 0
    lines = non_code_text.split("\n")
    i = 0
    while i < len(lines):
        if (
            i + 1 < len(lines)
            and _PIPE_TABLE_ROW_RE.match(lines[i])
            and _PIPE_TABLE_SEP_RE.match(lines[i + 1])
        ):
            pipe_tables += 1
            pipe_rows += 1  # header row
            i += 2
            while i < len(lines) and _PIPE_TABLE_ROW_RE.match(lines[i]):
                pipe_rows += 1
                i += 1
            continue
        i += 1
    return html_tables + pipe_tables, html_rows + pipe_rows


def _count_inline_math_dollars(non_code_text: str) -> int:
    """Count unescaped single ``$`` outside display math ``$$...$$``, inline code, and currency."""
    in_display = False
    single_count = 0
    for line in non_code_text.split("\n"):
        clean = _INLINE_CODE_RE.sub("", line)
        # Split line around unescaped $$ tokens to track display-math segments cleanly.
        parts = _UNESCAPED_DOLLAR2_RE.split(clean)
        for idx, seg in enumerate(parts):
            if idx > 0:
                in_display = not in_display
            if not in_display:
                seg_no_currency = _CURRENCY_DOLLAR_RE.sub("", seg)
                single_count += len(_UNESCAPED_SINGLE_DOLLAR_RE.findall(seg_no_currency))
    return single_count


def _count_display_math_delimiters_in_text(non_code_text: str) -> int:
    total = 0
    for line in non_code_text.split("\n"):
        total += _count_display_math_delimiters(line)
    return total


def _count_headings(non_code_text: str) -> int:
    return sum(1 for line in non_code_text.split("\n") if _HEADING_RE.match(line))


def _unclosed_html_depth(non_code_text: str) -> int:
    depth = 0
    for line in non_code_text.split("\n"):
        depth = max(0, depth + _html_depth_delta(line))
    return depth


def _non_code_prose_len(non_code_text: str) -> int:
    stripped = _MD_IMG_RE.sub("", non_code_text)
    stripped = _WIKI_IMG_RE.sub("", stripped)
    stripped = _URL_RE.sub("", stripped)
    compact = re.sub(r"\s+", " ", stripped).strip()
    return len(compact)


def _cjk_fraction(text: str) -> float:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return 0.0
    return len(_CJK_CHAR_RE.findall(compact)) / float(len(compact))


def _detect_repetition_loop(src_non_code: str, out_non_code: str) -> Optional[str]:
    """Detect degenerate LLM repetition loops in linear time (line- and sentence-level)."""
    def _segments(text: str) -> Counter:
        counts: Counter = Counter()
        for raw in re.split(r"[\n.!?。！？]+", text):
            seg = re.sub(r"\s+", " ", raw).strip()
            if len(seg) < 25:
                continue
            if seg.startswith(("|", "#", ">", "$$", "<tr", "<td", "<th")):
                continue
            counts[seg.lower()] += 1
        return counts

    out_segs = _segments(out_non_code)
    if not out_segs:
        return None
    src_segs = _segments(src_non_code)
    # Compare against the source's peak repetition count so translated text that faithfully
    # mirrors legitimately repeated source sentences never triggers a false positive.
    max_src_repeat = max(src_segs.values(), default=0)
    threshold = max(6, max_src_repeat * 3)
    for seg, count in out_segs.items():
        if count >= threshold:
            return f"Segment repeated {count}x in output (hallucination loop): {seg[:50]!r}"
    return None


def _last_non_empty_line(text: str) -> str:
    for line in reversed(text.replace("\r\n", "\n").split("\n")):
        s = line.strip()
        if s:
            return s
    return ""


def _looks_abruptly_truncated(src_non_code: str, out_non_code: str) -> Optional[str]:
    """Detect abrupt mid-sentence cutoffs (e.g., '...tối thiểu trên' with no punctuation)."""
    src_last = _last_non_empty_line(src_non_code)
    out_last = _last_non_empty_line(out_non_code)
    if not src_last or not out_last:
        return None

    # Only check prose endings when the source itself ended cleanly with sentence punctuation.
    if not _STRICT_SENTENCE_END_RE.search(src_last):
        return None

    # Skip non-prose trailing lines (headings, images, tables, display math, callout headers).
    if (
        _HEADING_RE.match(out_last)
        or out_last.startswith(("![", "|", "$$", "---", "***", "<"))
        or out_last.endswith("$$")
    ):
        return None

    if _TERMINAL_PUNCT_RE.search(out_last):
        return None

    if _DANGLING_PUNCT_RE.search(out_last):
        return f"Output ends with dangling punctuation: {out_last[-40:]!r}"

    # Check trailing word against known dangling prepositions/conjunctions.
    word_match = re.search(r"([A-Za-zÀ-ỹ]+)\s*$", out_last)
    if word_match:
        last_word = word_match.group(1).lower()
        if last_word in _DANGLING_END_WORDS:
            return f"Output ends abruptly on dangling connector {last_word!r}: {out_last[-50:]!r}"

    # Long prose paragraph lacking any terminal punctuation while source ended with `.`/`!`/`?`.
    if len(out_last) >= 40 and not out_last.startswith(("#", "> [!", "-", "*", "+")):
        return f"Output prose line ends without terminal punctuation: {out_last[-50:]!r}"

    return None


def validate_chunk_translation(
    src: str,
    out: str,
    finish_reason: Optional[str],
    *,
    min_char_ratio: float = 0.55,
    max_char_ratio: float = 3.5,
) -> List[ChunkValidationIssue]:
    """Check finish_reason and structural invariants to catch truncation, drops, & hallucinations."""
    issues: List[ChunkValidationIssue] = []

    norm_finish = (finish_reason or "").strip().lower()
    if norm_finish in _TRUNCATED_FINISH_REASONS:
        issues.append(
            ChunkValidationIssue(
                "finish_reason_length",
                f"Model stopped with truncated/filtered finish_reason={finish_reason!r}.",
            )
        )

    if src.strip() and not out.strip():
        issues.append(ChunkValidationIssue("empty_output", "Translated output is empty."))
        return issues

    src_non_code, src_unclosed_fence, src_fence_count = _strip_fenced_code(src)
    out_non_code, out_unclosed_fence, out_fence_count = _strip_fenced_code(out)

    # 1. Non-code character ratio guard (detects silent section drops & hallucination expansion).
    src_len = _non_code_prose_len(src_non_code)
    out_len = _non_code_prose_len(out_non_code)
    if src_len >= 200:
        ratio = out_len / float(src_len)
        eff_min_ratio = min_char_ratio
        # Faithful Latin -> CJK translations are naturally ~2.5-3.5x denser per character.
        if _cjk_fraction(out_non_code) >= 0.30 and _cjk_fraction(src_non_code) < 0.10:
            eff_min_ratio = min(min_char_ratio, 0.25)
        if ratio < eff_min_ratio:
            issues.append(
                ChunkValidationIssue(
                    "low_char_ratio",
                    f"Output/input non-code char ratio {ratio:.2f} < {eff_min_ratio:.2f} "
                    f"({out_len} vs {src_len} chars).",
                )
            )
        elif max_char_ratio > 0 and ratio > max_char_ratio:
            issues.append(
                ChunkValidationIssue(
                    "hallucination_expansion",
                    f"Output/input non-code char ratio {ratio:.2f} > {max_char_ratio:.2f} "
                    f"({out_len} vs {src_len} chars; suspected hallucination).",
                )
            )

    rep_reason = _detect_repetition_loop(src_non_code, out_non_code)
    if rep_reason:
        issues.append(ChunkValidationIssue("repetition_loop", rep_reason))

    # 1b. Fenced code block preservation guard.
    if src_fence_count > 0 and out_fence_count < src_fence_count:
        issues.append(
            ChunkValidationIssue(
                "code_block_mismatch",
                f"Missing fenced code block(s) in translation: expected at least {src_fence_count}, got {out_fence_count}.",
            )
        )

    # 1c. Table block & row preservation guard (HTML <table> and GFM pipe tables).
    src_tables, src_rows = _count_table_structures(src_non_code)
    out_tables, out_rows = _count_table_structures(out_non_code)
    if src_tables > 0:
        if out_tables < src_tables:
            issues.append(
                ChunkValidationIssue(
                    "table_mismatch",
                    f"Missing table(s) in translation: expected {src_tables}, got {out_tables}.",
                )
            )
        elif src_rows >= 4 and out_rows < max(1, int(src_rows * 0.7)):
            issues.append(
                ChunkValidationIssue(
                    "table_mismatch",
                    f"Truncated table rows in translation: expected ~{src_rows} rows, got {out_rows}.",
                )
            )

    # 2. Missing image links guard.
    src_imgs = _extract_images(src_non_code)
    out_imgs = _extract_images(out_non_code)
    missing_imgs: List[str] = []
    for path, count in src_imgs.items():
        if out_imgs.get(path, 0) < count:
            missing_imgs.append(f"{path} ({out_imgs.get(path, 0)}/{count})")
    if missing_imgs:
        issues.append(
            ChunkValidationIssue(
                "missing_images",
                f"Missing image link(s) in translation: {', '.join(missing_imgs[:5])}",
            )
        )

    # 3. Display math `$$` block count & balance guard.
    src_d2 = _count_display_math_delimiters_in_text(src_non_code)
    out_d2 = _count_display_math_delimiters_in_text(out_non_code)
    if out_d2 % 2 != 0:
        issues.append(
            ChunkValidationIssue(
                "math_block_mismatch",
                f"Unbalanced display math '$$' delimiters in output (count={out_d2}).",
            )
        )
    elif src_d2 % 2 == 0 and (src_d2 // 2) != (out_d2 // 2):
        issues.append(
            ChunkValidationIssue(
                "math_block_mismatch",
                f"Display math '$$' block count mismatch: expected {src_d2 // 2}, got {out_d2 // 2}.",
            )
        )
    elif src_d2 % 2 != 0 and (out_d2 // 2) < (src_d2 // 2):
        issues.append(
            ChunkValidationIssue(
                "math_block_mismatch",
                f"Display math '$$' block count dropped: expected at least {src_d2 // 2}, got {out_d2 // 2}.",
            )
        )

    # 3b. Inline math `$` balance & total-wipe guard (only when source itself is balanced).
    src_s1 = _count_inline_math_dollars(src_non_code)
    out_s1 = _count_inline_math_dollars(out_non_code)
    if src_s1 > 0 and src_s1 % 2 == 0:
        if out_s1 % 2 != 0:
            issues.append(
                ChunkValidationIssue(
                    "inline_math_unbalanced",
                    f"Unbalanced inline math '$' delimiters in output (count={out_s1}).",
                )
            )
        elif src_s1 >= 4 and out_s1 == 0:
            issues.append(
                ChunkValidationIssue(
                    "inline_math_wiped",
                    f"All inline math '$...$' expressions were wiped ({src_s1 // 2} -> 0).",
                )
            )
        elif src_s1 >= 8 and out_s1 < max(2, int(src_s1 * 0.4)):
            issues.append(
                ChunkValidationIssue(
                    "inline_math_wiped",
                    f"Inline math '$...$' expressions heavily dropped ({src_s1 // 2} -> {out_s1 // 2}).",
                )
            )

    # 4. Missing heading count guard.
    src_headings = _count_headings(src_non_code)
    out_headings = _count_headings(out_non_code)
    if out_headings < src_headings:
        issues.append(
            ChunkValidationIssue(
                "heading_count_mismatch",
                f"Missing headings in translation: expected at least {src_headings}, got {out_headings}.",
            )
        )

    # 5. Unclosed blocks or abrupt mid-sentence truncation guard.
    if out_unclosed_fence and not src_unclosed_fence:
        issues.append(
            ChunkValidationIssue("abrupt_truncation", "Output ends inside an unclosed code fence.")
        )
    elif _unclosed_html_depth(out_non_code) > 0 and _unclosed_html_depth(src_non_code) == 0:
        issues.append(
            ChunkValidationIssue(
                "abrupt_truncation", "Output ends inside an unclosed HTML <table>/<details> block."
            )
        )
    else:
        abrupt_reason = _looks_abruptly_truncated(src_non_code, out_non_code)
        if abrupt_reason:
            issues.append(ChunkValidationIssue("abrupt_truncation", abrupt_reason))

    return issues


def _resolve_glossary(opts: TranslateOptions) -> Glossary:
    if opts.glossary is not None:
        return opts.glossary
    return Glossary.load(opts.glossary_path, domain=opts.domain)


def _extra_instructions_hash(extra_instructions: str) -> str:
    cleaned = (extra_instructions or "").strip()
    if not cleaned:
        return ""
    return hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:12]


def estimate_translation(text: str, opts: Optional[TranslateOptions] = None) -> TranslationEstimate:
    """Estimate chunk count, tokens, USD cost, and ETA for `--dry-run` (zero API calls, read-only)."""
    o = opts or TranslateOptions()
    cfg = resolve_provider_settings(
        o.provider,
        api_key=o.api_key,
        base_url=o.base_url,
        model=o.model,
        temperature=o.temperature,
        workers=o.workers,
        max_tokens=o.max_tokens,
        thinking_level=o.thinking_level,
    )
    glossary = _resolve_glossary(o)
    system_prompt = build_translate_system_prompt(
        o.target_lang,
        glossary,
        extra_instructions=o.extra_instructions,
    )
    _, body = _split_leading_frontmatter(text)
    chunks = split_markdown_chunks(body, max_chars=o.max_chars)
    salt = build_salt(
        op="translate",
        provider=cfg.provider,
        model=cfg.model,
        target_lang=o.target_lang,
        glossary_hash=glossary.fingerprint(),
        prompt_v=PROMPT_VERSION,
        extra_hash=_extra_instructions_hash(o.extra_instructions),
    )

    cached_count = 0
    pending_chunks: List[str] = []
    if o.checkpoint_path and not o.no_resume:
        store = CheckpointStore(o.checkpoint_path, salt=salt, auto_load=True, read_only=True)
        for ch in chunks:
            if store.has(ch):
                cached_count += 1
            else:
                pending_chunks.append(ch)
    else:
        pending_chunks = list(chunks)

    # Conservative token heuristic (~3.6 chars/token for technical English/Markdown).
    # Vietnamese diacritics inflate output token counts sharply on DeepSeek BPE (~3.8x
    # observed in E2E: 1,971k / 518k) and ~2.2x on Gemini/Qwen/GLM tokenizers.
    sys_tokens = max(1, int(math.ceil(len(system_prompt) / 3.6)))
    pending_chunk_tokens = sum(max(1, int(math.ceil(len(c) / 3.6))) for c in pending_chunks)
    est_input_tokens = pending_chunk_tokens + sys_tokens * len(pending_chunks)
    if is_vietnamese_lang(o.target_lang):
        output_multiplier = 3.8 if cfg.provider == "deepseek" else 2.2
    else:
        output_multiplier = 1.15
    est_output_tokens = int(math.ceil(pending_chunk_tokens * output_multiplier))
    est_cost = cfg.preset.estimate_cost(est_input_tokens, est_output_tokens, model=cfg.model)

    workers = max(1, cfg.workers)
    batches = math.ceil(len(pending_chunks) / float(workers)) if pending_chunks else 0
    if batches == 0:
        est_seconds = 0.0
    else:
        avg_out_per_chunk = est_output_tokens / float(len(pending_chunks))
        sec_per_batch = min(90.0, max(3.0, avg_out_per_chunk / 80.0))
        est_seconds = batches * sec_per_batch
        if o.rpm and o.rpm > 0:
            rpm_floor = len(pending_chunks) / (o.rpm / 60.0)
            est_seconds = max(est_seconds, rpm_floor)

    return TranslationEstimate(
        provider=cfg.provider,
        model=cfg.model,
        target_lang=o.target_lang,
        chunk_count=len(chunks),
        cached_chunks=cached_count,
        pending_chunks=len(pending_chunks),
        total_chars=len(text),
        estimated_input_tokens=est_input_tokens,
        estimated_output_tokens=est_output_tokens,
        estimated_cost_usd=est_cost,
        workers=workers,
        estimated_seconds=est_seconds,
        glossary_fingerprint=glossary.fingerprint(),
    )


class _RunBudgetGuard:
    """Thread-safe cancellation + cost/call-count circuit breaker shared across workers."""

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
            raise LLMCancelledError("Translation cancelled.")
        with self._lock:
            if self.cancel_event.is_set():
                raise LLMCancelledError("Translation cancelled.")
            if self.max_calls is not None and self.calls_made >= self.max_calls:
                err = LLMBudgetExceededError(
                    f"LLM max_calls budget reached ({self.calls_made}/{self.max_calls})."
                )
                if self.fatal_error is None:
                    self.fatal_error = err
                self.cancel_event.set()
                raise err
            if self.max_cost_usd is not None:
                spent = self._cost_fn(self.prompt_tokens, self.completion_tokens)
                if spent >= self.max_cost_usd:
                    err = LLMBudgetExceededError(
                        f"Estimated LLM cost (${spent:.4f}) reached max_cost_usd (${self.max_cost_usd:.4f})."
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
                        f"Estimated LLM cost (${spent:.4f}) exceeded max_cost_usd (${self.max_cost_usd:.4f})."
                    )
                    if self.fatal_error is None:
                        self.fatal_error = err
                    self.cancel_event.set()
                    raise err


def _rejoin_subchunks(
    original_chunk: str,
    raw_subs: List[str],
    translated_parts: List[str],
    used_force_line_split: bool,
) -> str:
    """Rejoin recursively split sub-chunks without injecting spurious blank lines mid-paragraph."""
    if not translated_parts:
        return ""
    if len(translated_parts) == 1:
        return translated_parts[0]
    if not used_force_line_split:
        return "\n\n".join(translated_parts)

    normalized = original_chunk.replace("\r\n", "\n").replace("\r", "\n")
    out: List[str] = [translated_parts[0]]
    cursor = 0
    for idx in range(len(raw_subs) - 1):
        left = raw_subs[idx]
        right = raw_subs[idx + 1]
        sep = "\n"
        pos_left = normalized.find(left, cursor)
        if pos_left != -1:
            after_left = pos_left + len(left)
            pos_right = normalized.find(right, after_left)
            if pos_right != -1:
                between = normalized[after_left:pos_right]
                if between.count("\n") >= 2:
                    sep = "\n\n"
                cursor = pos_right
        out.append(sep)
        out.append(translated_parts[idx + 1])
    return "".join(out)


@dataclass
class _ChunkRunOutcome:
    index: int
    chunk: str
    text: str
    complete: bool
    split_retries: int
    warnings: List[str]
    prompt_tokens: int
    completion_tokens: int


def _translate_chunk_guarded(
    client: LLMClient,
    system_prompt: str,
    chunk: str,
    max_chars: int,
    opts: TranslateOptions,
    *,
    chunk_label: str,
    depth: int = 0,
    store: Optional[CheckpointStore] = None,
    guard: Optional[_RunBudgetGuard] = None,
) -> Tuple[str, bool, int, List[str], int, int]:
    """Translate one chunk with truncation & silent-drop guard + recursive splitting."""
    if guard is not None and guard.cancel_event.is_set():
        raise LLMCancelledError("Translation cancelled.")

    # Reuse cached recursive sub-chunks individually so partial progress is never lost.
    if depth > 0 and store is not None:
        cached_sub = store.get(chunk)
        if cached_sub is not None:
            return cached_sub.rstrip(), True, 0, [], 0, 0

    def _attempt_split(trigger_summary: str, base_pt: int, base_ct: int) -> Optional[Tuple[str, bool, int, List[str], int, int]]:
        if depth >= opts.max_split_depth or len(chunk) <= opts.min_chunk_chars:
            return None
        smaller = max(min(max_chars, len(chunk)) // 2, opts.min_chunk_chars)
        used_force_line_split = False
        subs = split_markdown_chunks(chunk, smaller)
        if len(subs) <= 1:
            subs = split_markdown_chunks(chunk, smaller, force_line_split=True)
            used_force_line_split = True
        if len(subs) <= 1:
            return None

        parts: List[str] = []
        all_complete = True
        total_retries = 1
        all_warnings: List[str] = [
            f"{chunk_label} (depth {depth}): guard triggered [{trigger_summary}] -> split into {len(subs)} sub-chunks (~{smaller} chars)."
        ]
        prompt_toks_acc = base_pt
        comp_toks_acc = base_ct
        for sub_idx, sub in enumerate(subs, start=1):
            sub_text, sub_ok, sub_retries, sub_warns, sub_pt, sub_ct = _translate_chunk_guarded(
                client,
                system_prompt,
                sub,
                smaller,
                opts,
                chunk_label=f"{chunk_label}.{sub_idx}",
                depth=depth + 1,
                store=store,
                guard=guard,
            )
            parts.append(sub_text)
            all_complete = all_complete and sub_ok
            total_retries += sub_retries
            all_warnings.extend(sub_warns)
            prompt_toks_acc += sub_pt
            comp_toks_acc += sub_ct
        rejoined = _rejoin_subchunks(chunk, subs, parts, used_force_line_split)
        return rejoined, all_complete, total_retries, all_warnings, prompt_toks_acc, comp_toks_acc

    if guard is not None:
        guard.before_call()

    cancel_ev = guard.cancel_event if guard is not None else opts.cancel_event
    try:
        resp = client.chat_response(system_prompt, chunk, cancel_event=cancel_ev)
    except LLMContextLengthError as exc:
        split_res = _attempt_split(f"context_length_exceeded: {exc}", 0, 0)
        if split_res is not None:
            return split_res
        raise

    cleaned = strip_outer_fence(resp.text).rstrip()
    prompt_toks = resp.prompt_tokens
    comp_toks = resp.completion_tokens

    if guard is not None:
        guard.record_usage(prompt_toks, comp_toks)

    issues = validate_chunk_translation(
        chunk,
        cleaned,
        resp.finish_reason,
        min_char_ratio=opts.min_char_ratio,
        max_char_ratio=opts.max_char_ratio,
    )
    if not issues:
        if depth > 0 and store is not None:
            store.put(chunk, cleaned, index=0)
        return cleaned, True, 0, [], prompt_toks, comp_toks

    issue_summary = "; ".join(f"{iss.code}: {iss.detail}" for iss in issues)

    split_res = _attempt_split(issue_summary, prompt_toks, comp_toks)
    if split_res is not None:
        return split_res

    warning = (
        f"{chunk_label}: incomplete/guard failed at depth {depth} and cannot split further "
        f"[{issue_summary}]. Not cached in checkpoint."
    )
    return cleaned, False, 0, [warning], prompt_toks, comp_toks


def translate_markdown(
    text: str,
    opts: Optional[TranslateOptions] = None,
    *,
    llm_client: Optional[LLMClient] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> TranslateResult:
    """Translate a Markdown document concurrently with checkpoint resume & truncation guard."""
    t0 = time.monotonic()
    o = opts or TranslateOptions()
    cfg = resolve_provider_settings(
        o.provider,
        api_key=o.api_key,
        base_url=o.base_url,
        model=o.model,
        temperature=o.temperature,
        workers=o.workers,
        max_tokens=o.max_tokens,
        thinking_level=o.thinking_level,
    )

    # When a caller supplies an already-configured LLMClient, reflect its model/provider in salt & cost.
    effective_provider = llm_client.provider if llm_client is not None else cfg.provider
    effective_model = llm_client.model if llm_client is not None else cfg.model

    glossary = _resolve_glossary(o)
    system_prompt = build_translate_system_prompt(
        o.target_lang,
        glossary,
        extra_instructions=o.extra_instructions,
    )
    yaml_prefix, body = _split_leading_frontmatter(text)
    chunks = split_markdown_chunks(body, max_chars=o.max_chars)
    total_chunks = len(chunks)

    if total_chunks == 0:
        return TranslateResult(
            text=yaml_prefix,
            chunk_count=0,
            cached_chunks=0,
            translated_chunks=0,
            elapsed_seconds=time.monotonic() - t0,
            provider=effective_provider,
            model=effective_model,
        )

    # Dry-run MUST have zero filesystem side effects (never clear/touch checkpoint).
    if o.dry_run:
        est = estimate_translation(text, o)
        return TranslateResult(
            text=text,
            chunk_count=est.chunk_count,
            cached_chunks=est.cached_chunks,
            translated_chunks=0,
            warnings=["Dry-run enabled; no LLM API calls were made."],
            prompt_tokens=est.estimated_input_tokens,
            completion_tokens=est.estimated_output_tokens,
            estimated_cost_usd=est.estimated_cost_usd,
            elapsed_seconds=time.monotonic() - t0,
            provider=est.provider,
            model=est.model,
        )

    salt = build_salt(
        op="translate",
        provider=effective_provider,
        model=effective_model,
        target_lang=o.target_lang,
        glossary_hash=glossary.fingerprint(),
        prompt_v=PROMPT_VERSION,
        extra_hash=_extra_instructions_hash(o.extra_instructions),
    )
    store = CheckpointStore(o.checkpoint_path, salt=salt, auto_load=not o.no_resume)
    if o.no_resume:
        store.clear()

    results: List[Optional[str]] = [None] * total_chunks
    pending: List[Tuple[int, str]] = []
    cached_count = 0

    for idx, ch in enumerate(chunks):
        cached = store.get(ch)
        if cached is not None:
            results[idx] = cached.rstrip()
            cached_count += 1
        else:
            pending.append((idx, ch))

    completed_count = cached_count
    if progress_cb is not None and cached_count > 0:
        progress_cb(completed_count, total_chunks, f"Resumed {cached_count}/{total_chunks} cached chunks")

    cost_fn = lambda p_tok, c_tok: estimate_provider_cost(
        effective_provider, p_tok, c_tok, model=effective_model
    )
    guard = _RunBudgetGuard(
        max_cost_usd=o.max_cost_usd,
        max_calls=o.max_calls,
        cancel_event=o.cancel_event,
        cost_fn=cost_fn,
    )

    owned_client = llm_client is None
    client = llm_client
    if client is None:
        client = LLMClient.from_preset(
            o.provider,
            api_key=o.api_key,
            base_url=o.base_url,
            model=o.model,
            temperature=o.temperature,
            max_tokens=o.max_tokens,
            thinking_level=o.thinking_level,
            reasoning_effort=o.reasoning_effort,
            timeout=o.timeout,
            max_retries=o.max_retries,
            rpm=o.rpm,
            cancel_event=guard.cancel_event,
        )

    translated_count = 0
    split_retries = 0
    incomplete_count = 0
    warnings: List[str] = []
    prompt_tokens = 0
    completion_tokens = 0

    try:
        if pending:
            workers = max(1, min(cfg.workers, len(pending)))

            def _worker(idx: int, ch: str) -> _ChunkRunOutcome:
                try:
                    out_text, ok, retries, warns, p_tok, c_tok = _translate_chunk_guarded(
                        client,
                        system_prompt,
                        ch,
                        o.max_chars,
                        o,
                        chunk_label=f"chunk {idx + 1}/{total_chunks}",
                        store=store,
                        guard=guard,
                    )
                except (LLMAuthError, LLMBudgetExceededError, KeyboardInterrupt) as exc:
                    guard.trip(exc)
                    raise
                if ok:
                    # Persist immediately inside worker (CheckpointStore is thread-safe) so
                    # sibling completed chunks are never lost if another worker raises.
                    store.put(ch, out_text, index=idx + 1)
                return _ChunkRunOutcome(
                    index=idx,
                    chunk=ch,
                    text=out_text,
                    complete=ok,
                    split_retries=retries,
                    warnings=warns,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                )

            if workers == 1:
                try:
                    for idx, ch in pending:
                        outcome = _worker(idx, ch)
                        results[outcome.index] = outcome.text
                        translated_count += 1
                        split_retries += outcome.split_retries
                        warnings.extend(outcome.warnings)
                        prompt_tokens += outcome.prompt_tokens
                        completion_tokens += outcome.completion_tokens
                        if not outcome.complete:
                            incomplete_count += 1
                        completed_count += 1
                        if progress_cb is not None:
                            status = "ok" if outcome.complete else "incomplete"
                            progress_cb(
                                completed_count,
                                total_chunks,
                                f"Translated chunk {outcome.index + 1}/{total_chunks} ({status})",
                            )
                except BaseException:
                    guard.cancel_event.set()
                    raise
            else:
                executor = ThreadPoolExecutor(max_workers=workers)
                aborted = False
                futures = {
                    executor.submit(_worker, idx, ch): idx for idx, ch in pending
                }
                try:
                    for fut in as_completed(futures):
                        outcome = fut.result()
                        results[outcome.index] = outcome.text
                        translated_count += 1
                        split_retries += outcome.split_retries
                        warnings.extend(outcome.warnings)
                        prompt_tokens += outcome.prompt_tokens
                        completion_tokens += outcome.completion_tokens
                        if not outcome.complete:
                            incomplete_count += 1
                        completed_count += 1
                        if progress_cb is not None:
                            status = "ok" if outcome.complete else "incomplete"
                            progress_cb(
                                completed_count,
                                total_chunks,
                                f"Translated chunk {outcome.index + 1}/{total_chunks} ({status})",
                            )
                except BaseException as exc:
                    aborted = True
                    guard.cancel_event.set()
                    for pending_fut in futures:
                        pending_fut.cancel()
                    if isinstance(exc, LLMCancelledError) and guard.fatal_error is not None:
                        raise guard.fatal_error from None
                    raise
                finally:
                    # Do NOT block up to 300s waiting for in-flight threads on fatal abort/interrupt.
                    executor.shutdown(wait=not aborted, cancel_futures=aborted)
    finally:
        if owned_client and client is not None:
            client.close()

    ordered_parts = [part if part is not None else "" for part in results]
    body_text = "\n\n".join(ordered_parts)
    if body_text and not body_text.endswith("\n"):
        body_text += "\n"
    final_text = f"{yaml_prefix}{body_text}"

    # Only remove checkpoint file when every single chunk completed cleanly.
    if incomplete_count == 0 and not o.keep_checkpoint:
        store.cleanup()

    est_cost = estimate_provider_cost(
        effective_provider, prompt_tokens, completion_tokens, model=effective_model
    )
    return TranslateResult(
        text=final_text,
        chunk_count=total_chunks,
        cached_chunks=cached_count,
        translated_chunks=translated_count,
        split_retries=split_retries,
        incomplete_chunks=incomplete_count,
        warnings=warnings,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost_usd=est_cost,
        elapsed_seconds=time.monotonic() - t0,
        provider=effective_provider,
        model=effective_model,
    )
