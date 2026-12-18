"""Shared data models, path/checkpoint helpers, and Rich renderers for the pipeline package."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from mineru_md.config import AppConfig
from mineru_md.extract import BookManifest, ChapterSpec
from mineru_md.html import KaTeXBatchRenderer
from mineru_md.logging_utils import get_console, nfc_path

PIPELINE_STAGES: Tuple[str, ...] = (
    "convert",
    "translate",
    "polish",
    "audit-images",
    "verify-md",
    "build-html",
    "verify-html",
)

PIPELINE_STATE_FILENAME = ".pipeline_state.json"

ProgressHook = Callable[[str, str, str], None]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


STAGE_ALIASES: Dict[str, str] = {
    "extract": "convert",
}


def validate_stage_name(stage: str, flag_name: str) -> str:
    norm = stage.strip().lower()
    norm = STAGE_ALIASES.get(norm, norm)
    if norm not in PIPELINE_STAGES:
        raise ValueError(
            f"Invalid {flag_name} stage {stage!r}. "
            f"Choose from: {', '.join(PIPELINE_STAGES)} (alias: extract -> convert)."
        )
    return norm


def file_fingerprint(path: Optional[Path]) -> Optional[str]:
    """Return SHA-256 hex digest of a file for cache staleness checks, or None if absent."""
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def find_obsidian_vault_root(path: Path) -> Optional[Path]:
    """Return the nearest ancestor directory (including ``path``) containing ``.obsidian``."""
    cur = path.resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".obsidian").is_dir():
            return candidate
    return None


def is_inside_obsidian_vault(path: Path) -> bool:
    """Return True if ``path`` or any ancestor directory contains ``.obsidian``."""
    return find_obsidian_vault_root(path) is not None


_is_inside_obsidian_vault = is_inside_obsidian_vault


def external_pipeline_state_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    candidate = base / "mineru-pdf-markdown" / "pipeline_state"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "mineru-pdf-markdown" / "pipeline_state"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _is_under_vault(target_dir: Path, vault_root: Optional[Path] = None) -> bool:
    resolved_dir = target_dir.resolve()
    if vault_root is not None:
        try:
            resolved_dir.relative_to(nfc_path(vault_root).expanduser().resolve())
            return True
        except ValueError:
            pass
    return is_inside_obsidian_vault(resolved_dir)


def resolve_state_path(out_dir: Path, opts: "PipelineOptions") -> Path:
    """Resolve where ``.pipeline_state.json`` is stored without polluting Obsidian vaults."""
    if opts.state_dir is not None:
        return nfc_path(opts.state_dir).expanduser().resolve() / PIPELINE_STATE_FILENAME

    if _is_under_vault(out_dir, opts.vault_root):
        key = hashlib.sha256(str(out_dir.resolve()).lower().encode("utf-8")).hexdigest()[:16]
        return external_pipeline_state_dir() / f"state_{key}.json"

    return out_dir / PIPELINE_STATE_FILENAME


def resolve_checkpoint_path(
    out_path: Path,
    kind: str,
    *,
    state_dir: Optional[Path] = None,
    vault_root: Optional[Path] = None,
) -> Path:
    """Resolve a vault-safe ``.jsonl`` checkpoint path (translate / fix / llm_polish).

    When ``out_path`` lives inside an Obsidian vault (or under ``vault_root``), the
    checkpoint is redirected into the external cache directory so vaults stay 100% clean
    even on failure or ``--keep-checkpoint``.
    """
    resolved_out = nfc_path(out_path).expanduser().resolve()
    filename = f".{resolved_out.name}.{kind}.jsonl"
    if state_dir is not None:
        return nfc_path(state_dir).expanduser().resolve() / filename

    if _is_under_vault(resolved_out.parent, vault_root):
        key = hashlib.sha256(str(resolved_out).lower().encode("utf-8")).hexdigest()[:16]
        ckpt_dir = external_pipeline_state_dir() / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        return ckpt_dir / f"{key}_{resolved_out.name}.{kind}.jsonl"

    return resolved_out.parent / filename


def ensure_images_available(src_md: Path, out_dir: Path) -> None:
    """When outputting into a separate directory, mirror sibling ``images/`` read-only if absent."""
    import shutil

    if src_md.parent.resolve() == out_dir.resolve():
        return
    src_images = src_md.parent / "images"
    dst_images = out_dir / "images"
    if src_images.is_dir() and not dst_images.exists():
        shutil.copytree(src_images, dst_images)


def lang_suffix(target_lang: str) -> str:
    low = (target_lang or "Vietnamese").strip().lower()
    mapping = {
        "vietnamese": "vi",
        "vi": "vi",
        "english": "en",
        "en": "en",
        "japanese": "ja",
        "ja": "ja",
        "chinese": "zh",
        "zh": "zh",
        "korean": "ko",
        "ko": "ko",
        "french": "fr",
        "fr": "fr",
        "german": "de",
        "de": "de",
    }
    return mapping.get(low, "".join(ch for ch in low if ch.isalnum())[:8] or "translated")


def build_katex_renderer(
    cfg: AppConfig,
    katex_dir: Optional[Path],
    auto_install: bool,
) -> Optional[KaTeXBatchRenderer]:
    """Build a :class:`KaTeXBatchRenderer` when a preferred JS runtime is configured."""
    if not cfg.html.js_runtime:
        return None
    return KaTeXBatchRenderer(
        cache_dir=katex_dir,
        auto_install=auto_install,
        preferred_runtime=cfg.html.js_runtime,
    )


@dataclass
class PipelineOptions:
    """Configuration for :func:`run_pipeline`."""

    input_path: Optional[Path] = None
    output_dir: Optional[Path] = None
    from_stage: Optional[str] = None
    to_stage: Optional[str] = None
    skip_stages: List[str] = field(default_factory=list)
    from_colab_zip: Optional[Path] = None

    # Stage 1: convert / colab ingest
    backend: Optional[str] = None
    pages_per_split: Optional[int] = None
    pages: Optional[str] = None
    by_chapters: bool = False
    merge: bool = True
    mineru_model: Optional[str] = None
    lang: Optional[str] = None
    ocr: Optional[bool] = None
    enable_formula: Optional[bool] = None
    enable_table: Optional[bool] = None
    local_mode: Optional[str] = None
    local_url: Optional[str] = None
    timeout: Optional[int] = None
    poll_interval: Optional[int] = None
    convert_workers: Optional[int] = None
    keep_temp: bool = False
    legacy_img_names: bool = False
    mineru_api_key: Optional[str] = None
    mineru_base_url: Optional[str] = None
    password: Optional[str] = None
    colab_remote: bool = False
    colab_gpu: str = "L4"
    colab_fallback_gpu: Optional[str] = None
    colab_provision_retry_interval: int = 60
    colab_provision_max_wait: int = 0
    colab_tier: Optional[str] = None
    colab_session: Optional[str] = None
    colab_keep_session: bool = False
    modal_app: Optional[str] = None
    modal_function: Optional[str] = None
    modal_tier: Optional[str] = None
    modal_max_parallel: Optional[int] = None
    modal_profile: Optional[str] = None

    # Stage 2: translate
    provider: Optional[str] = None
    model: Optional[str] = None
    target_lang: Optional[str] = None
    workers: Optional[int] = None
    rpm: Optional[int] = None
    max_chars: Optional[int] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    thinking_level: Optional[str] = None
    domain: Optional[str] = None
    glossary_path: Optional[Path] = None
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    keep_checkpoint: bool = False
    max_cost_usd: Optional[float] = None
    max_calls: Optional[int] = None

    # Stage 3: polish & audit-images
    title: Optional[str] = None
    book: Optional[str] = None
    authors: Optional[List[str]] = None
    chapter: Optional[str] = None
    source_pages: Optional[str] = None
    tags: Optional[List[str]] = None
    grid_4_layout: str = "2x2"
    inject_frontmatter: bool = True
    llm_polish: bool = False
    vault_root: Optional[Path] = None
    audit_apply: bool = False
    audit_delete_junk: bool = False
    source_md: Optional[Path] = None

    # Stage 4: build-html
    theme: Optional[str] = None
    offline_strict: bool = False
    katex_dir: Optional[Path] = None
    auto_install_katex: bool = True

    # Pipeline control
    fail_fast: bool = False
    dry_run: bool = False
    no_resume: bool = False
    state_dir: Optional[Path] = None
    json_report: Optional[Path] = None
    config: Optional[AppConfig] = None
    config_file: Optional[Path] = None


@dataclass
class StageOutcome:
    """Execution outcome for a single pipeline stage."""

    stage: str
    status: str  # "done" | "cached" | "skipped" | "failed" | "incomplete" | "dry-run"
    duration_seconds: float = 0.0
    output_path: Optional[Path] = None
    message: str = ""
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "duration_seconds": round(self.duration_seconds, 3),
            "output_path": str(self.output_path) if self.output_path else None,
            "message": self.message,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "details": self.details,
        }


@dataclass
class PipelineResult:
    """Aggregated result of an end-to-end pipeline run."""

    ok: bool
    dry_run: bool
    output_dir: Path
    stages: List[StageOutcome] = field(default_factory=list)
    artifacts: Dict[str, Optional[str]] = field(default_factory=dict)
    total_duration_seconds: float = 0.0
    stopped_early: bool = False
    stop_reason: Optional[str] = None
    state_path: Optional[Path] = None
    json_report_path: Optional[Path] = None

    def stage_map(self) -> Dict[str, StageOutcome]:
        return {s.stage: s for s in self.stages}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "dry_run": self.dry_run,
            "output_dir": str(self.output_dir),
            "total_duration_seconds": round(self.total_duration_seconds, 3),
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "artifacts": dict(self.artifacts),
            "state_path": str(self.state_path) if self.state_path else None,
            "json_report_path": str(self.json_report_path) if self.json_report_path else None,
            "stages": [s.to_dict() for s in self.stages],
        }

    def render(self, console: Optional[Console] = None) -> None:
        """Render a Rich summary table of all pipeline stages."""
        render_pipeline_summary(self, console=console)


def render_pipeline_summary(
    result: PipelineResult, console: Optional[Console] = None
) -> None:
    """Print a clean Rich summary table for :class:`PipelineResult`."""
    c = console or get_console()
    title = "Pipeline Summary (DRY-RUN)" if result.dry_run else "Pipeline Summary"
    table = Table(title=title, show_lines=False)
    table.add_column("Stage", style="bold cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Time", justify="right", no_wrap=True)
    table.add_column("Output / Notes")

    status_styles = {
        "done": "[green]DONE[/green]",
        "cached": "[blue]CACHED[/blue]",
        "skipped": "[dim]SKIPPED[/dim]",
        "incomplete": "[bold yellow]INCOMPLETE[/bold yellow]",
        "failed": "[bold red]FAILED[/bold red]",
        "dry-run": "[yellow]DRY-RUN[/yellow]",
    }

    for st in result.stages:
        badge = status_styles.get(st.status, st.status.upper())
        elapsed = f"{st.duration_seconds:.2f}s" if st.duration_seconds > 0 else "-"
        parts: List[str] = []
        if st.message:
            parts.append(rich_escape(st.message))
        if st.output_path is not None:
            parts.append(f"-> {rich_escape(st.output_path.name)}")
        if st.errors:
            parts.append(f"[red]({len(st.errors)} error(s))[/red]")
        elif st.warnings:
            parts.append(f"[yellow]({len(st.warnings)} warning(s))[/yellow]")
        table.add_row(rich_escape(st.stage), badge, elapsed, " ".join(parts) or "-")

    c.print(table)
    overall = "[green]PASS[/green]" if result.ok else "[bold red]FAIL[/bold red]"
    c.print(
        f"Overall: {overall} | Total time: {result.total_duration_seconds:.2f}s | "
        f"Output dir: {rich_escape(str(result.output_dir))}"
    )
    if result.stop_reason:
        c.print(f"[yellow]Stopped early:[/yellow] {rich_escape(result.stop_reason)}")


@dataclass
class BookPipelineOptions:
    """Configuration for multi-chapter textbook orchestration via :func:`run_book_pipeline`."""

    pdf_path: Optional[Path] = None
    output_dir: Optional[Path] = None
    manifest_path: Optional[Path] = None
    book_title: Optional[str] = None
    authors: Optional[List[str]] = None
    chapters_spec: Optional[str] = None
    include_front_matter: bool = False
    include_appendix: bool = True
    include_back_matter: bool = False
    llm_toc: bool = False
    fallback_pages_per_split: int = 100

    # Stage range
    from_stage: Optional[str] = None
    to_stage: Optional[str] = None
    skip_stages: List[str] = field(default_factory=list)

    # Stage 1: extraction / shared Colab GPU session / parallel Modal
    backend: Optional[str] = None
    colab_remote: bool = False
    gpu: str = "L4"
    fallback_gpu: Optional[str] = None
    provision_retry_interval: int = 60
    provision_max_wait: int = 0
    tier: Optional[str] = None
    session_name: Optional[str] = None
    keep_session: bool = False
    modal_app: Optional[str] = None
    modal_function: Optional[str] = None
    modal_max_parallel: Optional[int] = None
    modal_profile: Optional[str] = None
    pages_per_split: Optional[int] = None
    merge: bool = True
    mineru_model: Optional[str] = None
    lang: str = "en"
    ocr: Optional[bool] = None
    enable_formula: Optional[bool] = None
    enable_table: Optional[bool] = None
    local_mode: Optional[str] = None
    local_url: Optional[str] = None
    timeout: Optional[int] = None
    poll_interval: Optional[int] = None
    convert_workers: Optional[int] = None
    keep_temp: bool = False
    legacy_img_names: bool = False
    mineru_api_key: Optional[str] = None
    mineru_base_url: Optional[str] = None
    password: Optional[str] = None

    # Stage 2: translation
    provider: Optional[str] = None
    model: Optional[str] = None
    target_lang: Optional[str] = None
    workers: Optional[int] = None
    rpm: Optional[int] = None
    max_chars: Optional[int] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    thinking_level: Optional[str] = None
    domain: Optional[str] = None
    glossary_path: Optional[Path] = None
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    keep_checkpoint: bool = False
    max_cost_usd: Optional[float] = None
    max_calls: Optional[int] = None

    # Stage 3: polish & audit
    tags: Optional[List[str]] = None
    grid_4_layout: str = "2x2"
    inject_frontmatter: bool = True
    llm_polish: bool = False
    vault_root: Optional[Path] = None
    audit_apply: bool = False
    audit_delete_junk: bool = False

    # Stage 4: HTML & book index
    theme: Optional[str] = None
    offline_strict: bool = False
    katex_dir: Optional[Path] = None
    auto_install_katex: bool = True
    build_index: bool = False

    # Control
    fail_fast: bool = False
    dry_run: bool = False
    no_resume: bool = False
    state_dir: Optional[Path] = None
    json_report: Optional[Path] = None
    config: Optional[AppConfig] = None
    config_file: Optional[Path] = None


@dataclass
class ChapterPipelineOutcome:
    """Execution outcome for a single chapter inside :func:`run_book_pipeline`."""

    chapter: ChapterSpec
    status: str  # "done" | "failed" | "skipped" | "dry-run"
    output_dir: Path
    pdf_path: Optional[Path] = None
    raw_md: Optional[Path] = None
    translated_md: Optional[Path] = None
    polished_md: Optional[Path] = None
    html_path: Optional[Path] = None
    duration_seconds: float = 0.0
    pipeline_result: Optional[PipelineResult] = None
    message: str = ""
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chapter": self.chapter.to_dict(),
            "status": self.status,
            "output_dir": str(self.output_dir),
            "pdf_path": str(self.pdf_path) if self.pdf_path else None,
            "raw_md": str(self.raw_md) if self.raw_md else None,
            "translated_md": str(self.translated_md) if self.translated_md else None,
            "polished_md": str(self.polished_md) if self.polished_md else None,
            "html_path": str(self.html_path) if self.html_path else None,
            "duration_seconds": round(self.duration_seconds, 3),
            "message": self.message,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "pipeline_result": self.pipeline_result.to_dict() if self.pipeline_result else None,
        }


@dataclass
class BookPipelineResult:
    """Aggregated result of a multi-chapter textbook pipeline run."""

    ok: bool
    dry_run: bool
    output_dir: Path
    manifest: BookManifest
    manifest_path: Optional[Path] = None
    chapters: List[ChapterPipelineOutcome] = field(default_factory=list)
    index_html_path: Optional[Path] = None
    colab_session_name: Optional[str] = None
    colab_session_stopped: Optional[bool] = None
    modal_app_name: Optional[str] = None
    total_duration_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    json_report_path: Optional[Path] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "dry_run": self.dry_run,
            "output_dir": str(self.output_dir),
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "book_title": self.manifest.book_title,
            "authors": list(self.manifest.authors),
            "detection_method": self.manifest.detection_method,
            "total_pages": self.manifest.total_pages,
            "selected_chapters": len(self.chapters),
            "index_html_path": str(self.index_html_path) if self.index_html_path else None,
            "colab_session_name": self.colab_session_name,
            "colab_session_stopped": self.colab_session_stopped,
            "modal_app_name": self.modal_app_name,
            "total_duration_seconds": round(self.total_duration_seconds, 3),
            "warnings": list(self.warnings),
            "json_report_path": str(self.json_report_path) if self.json_report_path else None,
            "chapters": [c.to_dict() for c in self.chapters],
        }

    def render(self, console: Optional[Console] = None) -> None:
        render_book_pipeline_summary(self, console=console)


def render_book_pipeline_summary(
    result: BookPipelineResult,
    console: Optional[Console] = None,
) -> None:
    """Render a Rich summary table of all chapters processed by :func:`run_book_pipeline`."""
    c = console or get_console()
    mode = " (DRY-RUN)" if result.dry_run else ""
    table = Table(
        title=rich_escape(f"Book Pipeline{mode} — {result.manifest.book_title}"),
        show_lines=False,
    )
    table.add_column("#", style="bold cyan", no_wrap=True)
    table.add_column("Kind", no_wrap=True)
    table.add_column("Title")
    table.add_column("Pages", justify="right", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Time", justify="right", no_wrap=True)
    table.add_column("Output / Notes")

    status_styles = {
        "done": "[green]DONE[/green]",
        "skipped": "[dim]SKIPPED[/dim]",
        "failed": "[bold red]FAILED[/bold red]",
        "dry-run": "[yellow]DRY-RUN[/yellow]",
    }

    for item in result.chapters:
        ch = item.chapter
        badge = status_styles.get(item.status, item.status.upper())
        elapsed = f"{item.duration_seconds:.1f}s" if item.duration_seconds > 0 else "-"
        num_label = ch.number or str(ch.index)
        pages_label = f"{ch.start_page_1based}-{ch.end_page_1based} ({ch.page_count}p)"
        notes_parts: List[str] = []
        if item.message:
            notes_parts.append(rich_escape(item.message))
        if item.html_path is not None:
            notes_parts.append(f"-> {rich_escape(item.html_path.name)}")
        elif item.polished_md is not None:
            notes_parts.append(f"-> {rich_escape(item.polished_md.name)}")
        elif item.raw_md is not None:
            notes_parts.append(f"-> {rich_escape(item.raw_md.name)}")
        if item.errors:
            notes_parts.append(f"[red]({len(item.errors)} error(s))[/red]")
        table.add_row(
            rich_escape(num_label),
            rich_escape(ch.kind),
            rich_escape(ch.title),
            pages_label,
            badge,
            elapsed,
            " ".join(notes_parts) or "-",
        )

    c.print(table)
    overall = "[green]PASS[/green]" if result.ok else "[bold red]FAIL[/bold red]"
    extra_bits = [
        f"Overall: {overall}",
        f"Method: {rich_escape(result.manifest.detection_method)}",
        f"Chapters: {len(result.chapters)}",
        f"Time: {result.total_duration_seconds:.1f}s",
    ]
    if result.colab_session_name:
        stopped_txt = "stopped" if result.colab_session_stopped else "kept-alive"
        extra_bits.append(f"Colab: {rich_escape(result.colab_session_name)} ({stopped_txt})")
    if result.modal_app_name:
        extra_bits.append(f"Modal: {rich_escape(result.modal_app_name)} (L4)")
    if result.index_html_path:
        extra_bits.append(f"Index: {rich_escape(str(result.index_html_path))}")
    c.print(" | ".join(extra_bits))
