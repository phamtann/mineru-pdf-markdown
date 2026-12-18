"""End-to-end 4-stage pipeline orchestrator with checkpoint/resume and quality gates.

Stage order:
    ``convert -> translate -> polish -> audit-images -> verify-md -> build-html -> verify-html``
"""

from __future__ import annotations

from mineru_md.extract import run_mineru_on_colab, run_mineru_on_modal
from mineru_md.html.book_index import (
    _extract_chapter_display_title,
    build_book_index_html,
    extract_chapter_display_title,
)

from .book import (
    _build_chapter_pipeline_options,
    _collect_index_outcomes,
    _find_existing_chapter_input,
    find_existing_chapter_input,
    run_book_pipeline,
)
from .models import (
    PIPELINE_STAGES,
    PIPELINE_STATE_FILENAME,
    BookPipelineOptions,
    BookPipelineResult,
    ChapterPipelineOutcome,
    PipelineOptions,
    PipelineResult,
    ProgressHook,
    StageOutcome,
    _is_inside_obsidian_vault,
    build_katex_renderer,
    ensure_images_available,
    find_obsidian_vault_root,
    is_inside_obsidian_vault,
    lang_suffix,
    render_book_pipeline_summary,
    render_pipeline_summary,
    resolve_checkpoint_path,
    resolve_state_path,
)
from .publish import (
    PublishedChapter,
    PublishOptions,
    PublishResult,
    publish_book,
    render_publish_summary,
)
from .single import run_pipeline

# Backward-compatible private alias kept for tests monkeypatching `mineru_md.pipeline._build_katex_renderer`
_build_katex_renderer = build_katex_renderer

__all__ = [
    "PIPELINE_STAGES",
    "PIPELINE_STATE_FILENAME",
    "ProgressHook",
    "PipelineOptions",
    "StageOutcome",
    "PipelineResult",
    "render_pipeline_summary",
    "run_pipeline",
    "BookPipelineOptions",
    "ChapterPipelineOutcome",
    "BookPipelineResult",
    "render_book_pipeline_summary",
    "build_book_index_html",
    "extract_chapter_display_title",
    "find_existing_chapter_input",
    "run_book_pipeline",
    "PublishOptions",
    "PublishedChapter",
    "PublishResult",
    "publish_book",
    "render_publish_summary",
    "build_katex_renderer",
    "ensure_images_available",
    "find_obsidian_vault_root",
    "is_inside_obsidian_vault",
    "lang_suffix",
    "resolve_checkpoint_path",
    "resolve_state_path",
    "run_mineru_on_colab",
    "run_mineru_on_modal",
    "_build_katex_renderer",
    "_extract_chapter_display_title",
    "_is_inside_obsidian_vault",
    "_find_existing_chapter_input",
    "_collect_index_outcomes",
    "_build_chapter_pipeline_options",
]
