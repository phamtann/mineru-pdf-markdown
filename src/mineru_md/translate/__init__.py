"""Stage 2 High-Concurrency Markdown Translation engine."""

from mineru_md.llm.checkpoint import is_vietnamese_lang

from .chunker import (
    DEFAULT_MAX_CHARS,
    MIN_CHUNK_CHARS,
    split_markdown_chunks,
    strip_outer_fence,
)
from .engine import (
    ChunkValidationIssue,
    ProgressCallback,
    TranslateOptions,
    TranslateResult,
    TranslationEstimate,
    estimate_translation,
    translate_markdown,
    validate_chunk_translation,
)
from .glossary import BUILTIN_DOMAINS, Glossary, GlossaryEntry
from .prompts import PROMPT_VERSION, build_translate_system_prompt

__all__ = [
    "BUILTIN_DOMAINS",
    "ChunkValidationIssue",
    "DEFAULT_MAX_CHARS",
    "Glossary",
    "GlossaryEntry",
    "MIN_CHUNK_CHARS",
    "PROMPT_VERSION",
    "ProgressCallback",
    "TranslateOptions",
    "TranslateResult",
    "TranslationEstimate",
    "build_translate_system_prompt",
    "estimate_translation",
    "is_vietnamese_lang",
    "split_markdown_chunks",
    "strip_outer_fence",
    "translate_markdown",
    "validate_chunk_translation",
]
