"""Stage 2 High-Concurrency Markdown Translation engine."""

from mineru_md.llm.checkpoint import is_vietnamese_lang

from .agent_bridge import (
    MANIFEST_FILENAME,
    SYSTEM_PROMPT_FILENAME,
    AgentMergeResult,
    AgentTranslationPlan,
    ChunkRecord,
    WorkerSlice,
    merge_agent_translation,
    prepare_agent_translation,
    validate_agent_chunk,
)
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
    "AgentMergeResult",
    "AgentTranslationPlan",
    "BUILTIN_DOMAINS",
    "ChunkRecord",
    "ChunkValidationIssue",
    "DEFAULT_MAX_CHARS",
    "Glossary",
    "GlossaryEntry",
    "MANIFEST_FILENAME",
    "MIN_CHUNK_CHARS",
    "PROMPT_VERSION",
    "ProgressCallback",
    "SYSTEM_PROMPT_FILENAME",
    "TranslateOptions",
    "TranslateResult",
    "TranslationEstimate",
    "WorkerSlice",
    "build_translate_system_prompt",
    "estimate_translation",
    "is_vietnamese_lang",
    "merge_agent_translation",
    "prepare_agent_translation",
    "split_markdown_chunks",
    "strip_outer_fence",
    "translate_markdown",
    "validate_agent_chunk",
    "validate_chunk_translation",
]
