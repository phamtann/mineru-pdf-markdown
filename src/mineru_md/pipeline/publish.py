"""Publish finished book chapters cleanly into a flat Obsidian Vault folder (``book publish``)."""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from mineru_md.config import AppConfig, _repo_root
from mineru_md.extract import BookManifest, ChapterSpec
from mineru_md.html import HtmlBuildOptions, build_html
from mineru_md.html.book_index import build_book_index_html
from mineru_md.logging_utils import get_console, log_warn, nfc_path, write_json_report
from mineru_md.polish.spans import SpanMasker
from mineru_md.verify import verify_html, verify_markdown

from .book import find_existing_chapter_input
from .models import (
    ChapterPipelineOutcome,
    file_fingerprint,
    find_obsidian_vault_root,
)


@dataclass
class PublishOptions:
    """Configuration for :func:`publish_book`."""

    work_dir: Path
    vault_book_dir: Path
    theme: Optional[str] = None
    offline_strict: bool = False
    dry_run: bool = False
    skip_verify: bool = False
    katex_dir: Optional[Path] = None
    auto_install_katex: bool = True
    json_report: Optional[Path] = None
    config: Optional[AppConfig] = None
    config_file: Optional[Path] = None


@dataclass
class PublishedChapter:
    """Per-chapter outcome from :func:`publish_book`."""

    chapter: ChapterSpec
    ok: bool = True
    src_md: Optional[Path] = None
    src_html: Optional[Path] = None
    source_raw_md: Optional[Path] = None
    dest_md: Optional[Path] = None
    dest_html: Optional[Path] = None
    images_copied: int = 0
    images_deduplicated: int = 0
    image_renames: Dict[str, str] = field(default_factory=dict)
    html_rebuilt: bool = False
    md_gate_passed: Optional[bool] = None
    html_gate_passed: Optional[bool] = None
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chapter": self.chapter.to_dict(),
            "ok": self.ok,
            "src_md": str(self.src_md) if self.src_md else None,
            "src_html": str(self.src_html) if self.src_html else None,
            "source_raw_md": str(self.source_raw_md) if self.source_raw_md else None,
            "dest_md": str(self.dest_md) if self.dest_md else None,
            "dest_html": str(self.dest_html) if self.dest_html else None,
            "images_copied": self.images_copied,
            "images_deduplicated": self.images_deduplicated,
            "image_renames": dict(self.image_renames),
            "html_rebuilt": self.html_rebuilt,
            "md_gate_passed": self.md_gate_passed,
            "html_gate_passed": self.html_gate_passed,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


@dataclass
class PublishResult:
    """Aggregated result of :func:`publish_book`."""

    ok: bool
    dry_run: bool
    work_dir: Path
    vault_book_dir: Path
    book_title: str
    chapters: List[PublishedChapter] = field(default_factory=list)
    index_html_path: Optional[Path] = None
    images_copied_total: int = 0
    images_deduplicated_total: int = 0
    image_collisions_resolved: int = 0
    stale_files: List[Path] = field(default_factory=list)
    snippet_status: str = "not-applicable"  # "ok" | "missing" | "outdated" | "unreadable" | "not-applicable"
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    total_duration_seconds: float = 0.0
    json_report_path: Optional[Path] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "dry_run": self.dry_run,
            "work_dir": str(self.work_dir),
            "vault_book_dir": str(self.vault_book_dir),
            "book_title": self.book_title,
            "index_html_path": str(self.index_html_path) if self.index_html_path else None,
            "images_copied_total": self.images_copied_total,
            "images_deduplicated_total": self.images_deduplicated_total,
            "image_collisions_resolved": self.image_collisions_resolved,
            "stale_files": [str(p) for p in self.stale_files],
            "snippet_status": self.snippet_status,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "total_duration_seconds": round(self.total_duration_seconds, 3),
            "json_report_path": str(self.json_report_path) if self.json_report_path else None,
            "chapters": [c.to_dict() for c in self.chapters],
        }

    def render(self, console: Optional[Console] = None) -> None:
        render_publish_summary(self, console=console)


def render_publish_summary(
    result: PublishResult,
    console: Optional[Console] = None,
) -> None:
    """Render a Rich summary table for :class:`PublishResult`."""
    c = console or get_console()
    mode = " (DRY-RUN)" if result.dry_run else ""
    table = Table(
        title=rich_escape(f"Book Publish{mode} — {result.book_title}"),
        show_lines=False,
    )
    table.add_column("#", style="bold cyan", no_wrap=True)
    table.add_column("Chapter")
    table.add_column("MD / HTML")
    table.add_column("Images", justify="right", no_wrap=True)
    table.add_column("Gates", no_wrap=True)

    for item in result.chapters:
        ch = item.chapter
        num_label = ch.number or str(ch.index)
        files_bits: List[str] = []
        if item.dest_md:
            files_bits.append(rich_escape(item.dest_md.name))
        if item.dest_html:
            suffix = " (rebuilt)" if item.html_rebuilt else ""
            files_bits.append(rich_escape(item.dest_html.name) + suffix)
        img_str = f"{item.images_copied}"
        if item.image_renames:
            img_str += f" ({len(item.image_renames)} renamed)"
        if result.dry_run:
            gate_str = "[yellow]DRY-RUN[/yellow]"
        elif item.md_gate_passed is None and item.html_gate_passed is None:
            gate_str = "[dim]SKIPPED[/dim]"
        elif item.ok:
            gate_str = "[green]PASS[/green]"
        else:
            gate_str = f"[bold red]FAIL ({len(item.errors)})[/bold red]"
        table.add_row(
            rich_escape(num_label),
            rich_escape(ch.title),
            " / ".join(files_bits) or "-",
            img_str,
            gate_str,
        )

    c.print(table)
    overall = "[green]PASS[/green]" if result.ok else "[bold red]FAIL[/bold red]"
    c.print(
        f"Overall: {overall} | Chapters: {len(result.chapters)} | "
        f"Images: {result.images_copied_total} copied, {result.images_deduplicated_total} dedup, "
        f"{result.image_collisions_resolved} collision(s) resolved | "
        f"Dest: {rich_escape(str(result.vault_book_dir))}"
    )


def _rewrite_markdown_image_names(md_text: str, rename_map: Dict[str, str]) -> str:
    """Safely rewrite renamed ``images/<old>`` references in Markdown outside code spans."""
    if not rename_map:
        return md_text

    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
    )
    masked = masker.mask(md_text)

    for old_name, new_name in rename_map.items():
        old_enc = quote(old_name, safe="")
        new_enc = quote(new_name, safe="")

        # Markdown & HTML relative paths: images/<old> (plain or percent-encoded)
        for old_tok, new_tok in ((old_name, new_name), (old_enc, new_enc)):
            if not old_tok:
                continue
            pat = re.compile(
                r"(images/)" + re.escape(old_tok) + r"(?=(?:[)\s\"'<>|#?]|$))"
            )
            masked = pat.sub(lambda m, nt=new_tok: m.group(1) + nt, masked)

        # Obsidian wikilinks: ![[old_name]] or ![[old_name|width]] or ![[images/old_name|width]]
        wiki_pat = re.compile(
            r"(!\[\[(?:images/)?)" + re.escape(old_name) + r"(?=(?:\||#|\]\]))"
        )
        masked = wiki_pat.sub(lambda m, nn=new_name: m.group(1) + nn, masked)

    return masker.unmask(masked)


def _canonical_snippet_path() -> Optional[Path]:
    repo = _repo_root()
    candidates = []
    if repo is not None:
        candidates.append(repo / "assets" / "obsidian" / "textbook-layout.css")
    candidates.append(
        Path(__file__).resolve().parents[3] / "assets" / "obsidian" / "textbook-layout.css"
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _check_obsidian_snippet(
    vault_root: Optional[Path],
) -> Tuple[str, Optional[str]]:
    if vault_root is None:
        return "not-applicable", None
    snippet = vault_root / ".obsidian" / "snippets" / "textbook-layout.css"
    canonical = _canonical_snippet_path()
    if not snippet.is_file():
        return (
            "missing",
            f"Obsidian CSS snippet missing at {snippet}. "
            "Copy 'assets/obsidian/textbook-layout.css' into "
            f"'{snippet}' and enable it under Settings -> Appearance -> CSS snippets.",
        )
    cur_sha = file_fingerprint(snippet)
    if cur_sha is None:
        return (
            "unreadable",
            f"Unable to read Obsidian CSS snippet at {snippet}. "
            "Check file permissions or ensure the snippet file is accessible.",
        )
    if canonical is not None:
        ref_sha = file_fingerprint(canonical)
        if ref_sha and cur_sha != ref_sha:
            return (
                "outdated",
                f"Obsidian CSS snippet at {snippet} differs from repository "
                "'assets/obsidian/textbook-layout.css'. Update it for the latest styles.",
            )
    return "ok", None


def publish_book(opts: PublishOptions) -> PublishResult:
    """Publish finished chapter ``.md``, ``.html``, ``images/``, and flat ``index.html`` to a vault."""
    import mineru_md.pipeline as _pipe_pkg

    t0 = time.monotonic()
    work_dir = nfc_path(opts.work_dir).expanduser().resolve()
    vault_book_dir = nfc_path(opts.vault_book_dir).expanduser().resolve()

    if not work_dir.is_dir():
        raise FileNotFoundError(f"Book work directory not found: {work_dir}")
    manifest_path = work_dir / "book_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Book manifest not found: {manifest_path}. Run 'book plan' or 'book run' first."
        )

    cfg = opts.config or AppConfig.load(config_file=opts.config_file)
    eff_theme = opts.theme or cfg.html.theme_default or "dark"
    eff_strict = bool(opts.offline_strict or cfg.html.offline_strict)
    katex_dir = opts.katex_dir or (Path(cfg.html.katex_dir) if cfg.html.katex_dir else None)

    manifest = BookManifest.load(manifest_path)
    chapters_root = work_dir / "chapters"
    if not chapters_root.is_dir():
        raise FileNotFoundError(f"Chapters directory not found: {chapters_root}")

    warnings: List[str] = []
    errors: List[str] = []

    # 1. Check Obsidian CSS snippet status (if destination is inside an Obsidian vault)
    vault_root = find_obsidian_vault_root(vault_book_dir)
    snippet_status, snippet_warn = _check_obsidian_snippet(vault_root)
    if snippet_warn:
        warnings.append(snippet_warn)
        log_warn(snippet_warn)

    # 2. Plan per-chapter artifacts and resolve cross-chapter image SHA-256 collisions
    dest_images_dir = vault_book_dir / "images"
    dest_images_index: Dict[str, Tuple[str, str]] = {}  # lower_name -> (actual_name, sha256)
    published_chapters: List[PublishedChapter] = []
    planned_image_copies: List[Tuple[Path, Path]] = []
    expected_root_files_lower: set[str] = {"index.html"}

    for ch in manifest.chapters:
        ch_dir = chapters_root / ch.slug
        if not ch_dir.is_dir():
            continue

        src_md = find_existing_chapter_input(ch_dir, ch.slug, "build-html")
        src_html: Optional[Path] = None
        if src_md is not None and src_md.with_suffix(".html").is_file():
            src_html = src_md.with_suffix(".html")
        else:
            htmls = sorted(
                (p for p in ch_dir.glob("*.html") if p.is_file() and not p.name.startswith(".")),
                key=lambda p: (p.stat().st_mtime_ns, p.name),
                reverse=True,
            )
            if htmls:
                src_html = htmls[0]

        if src_md is None and src_html is None:
            continue

        raw_source = ch_dir / f"{ch.slug}.md"
        source_raw_md = (
            raw_source
            if raw_source.is_file() and (src_md is None or raw_source.resolve() != src_md.resolve())
            else None
        )

        dest_md = (vault_book_dir / src_md.name) if src_md is not None else None
        dest_html = (
            (vault_book_dir / src_html.name)
            if src_html is not None
            else (vault_book_dir / f"{src_md.stem}.html" if src_md is not None else None)
        )
        if dest_md is not None:
            expected_root_files_lower.add(dest_md.name.lower())
        if dest_html is not None:
            expected_root_files_lower.add(dest_html.name.lower())

        # Resolve images for this chapter
        ch_renames: Dict[str, str] = {}
        ch_copied = 0
        ch_dedup = 0
        src_images_dir = ch_dir / "images"
        if src_images_dir.is_dir():
            for img_file in sorted(p for p in src_images_dir.iterdir() if p.is_file()):
                sha = file_fingerprint(img_file) or ""
                key = img_file.name.lower()
                if key not in dest_images_index:
                    dest_images_index[key] = (img_file.name, sha)
                    planned_image_copies.append((img_file, dest_images_dir / img_file.name))
                    ch_copied += 1
                else:
                    existing_name, existing_sha = dest_images_index[key]
                    if existing_sha == sha:
                        ch_dedup += 1
                        if existing_name != img_file.name:
                            ch_renames[img_file.name] = existing_name
                    else:
                        # Different image bytes with same filename -> deterministic rename
                        cand = f"{ch.slug}_{img_file.name}"
                        if cand.lower() in dest_images_index and dest_images_index[cand.lower()][1] != sha:
                            cand = f"{ch.slug}_{img_file.stem}_{sha[:8]}{img_file.suffix}"
                        dest_images_index[cand.lower()] = (cand, sha)
                        ch_renames[img_file.name] = cand
                        planned_image_copies.append((img_file, dest_images_dir / cand))
                        ch_copied += 1

        published_chapters.append(
            PublishedChapter(
                chapter=ch,
                ok=True,
                src_md=src_md,
                src_html=src_html,
                source_raw_md=source_raw_md,
                dest_md=dest_md,
                dest_html=dest_html,
                images_copied=ch_copied,
                images_deduplicated=ch_dedup,
                image_renames=ch_renames,
            )
        )

    if not published_chapters:
        err = f"No built chapter .md/.html artifacts found under {chapters_root}."
        errors.append(err)
        result = PublishResult(
            ok=False,
            dry_run=opts.dry_run,
            work_dir=work_dir,
            vault_book_dir=vault_book_dir,
            book_title=manifest.book_title,
            snippet_status=snippet_status,
            warnings=warnings,
            errors=errors,
            total_duration_seconds=time.monotonic() - t0,
        )
        if opts.json_report is not None:
            result.json_report_path = write_json_report(opts.json_report, result.to_dict())
        return result

    # 3. Check for stale chapter .md/.html files already sitting in vault_book_dir
    stale_files: List[Path] = []
    if vault_book_dir.is_dir():
        for existing in sorted(vault_book_dir.iterdir()):
            if not existing.is_file() or existing.name.startswith("."):
                continue
            if existing.suffix.lower() not in (".md", ".html", ".htm"):
                continue
            if existing.name.lower() not in expected_root_files_lower:
                stale_files.append(existing)
                w = (
                    f"Stale file in destination {vault_book_dir}: '{existing.name}' "
                    "(not part of current published book chapters)."
                )
                warnings.append(w)
                log_warn(w)

    images_copied_total = sum(c.images_copied for c in published_chapters)
    images_dedup_total = sum(c.images_deduplicated for c in published_chapters)
    collisions_total = sum(len(c.image_renames) for c in published_chapters)

    # 4. Dry-run exits before any filesystem writes
    if opts.dry_run:
        result = PublishResult(
            ok=True,
            dry_run=True,
            work_dir=work_dir,
            vault_book_dir=vault_book_dir,
            book_title=manifest.book_title,
            chapters=published_chapters,
            index_html_path=vault_book_dir / "index.html",
            images_copied_total=images_copied_total,
            images_deduplicated_total=images_dedup_total,
            image_collisions_resolved=collisions_total,
            stale_files=stale_files,
            snippet_status=snippet_status,
            warnings=warnings,
            errors=errors,
            total_duration_seconds=time.monotonic() - t0,
        )
        if opts.json_report is not None:
            result.json_report_path = write_json_report(opts.json_report, result.to_dict())
        return result

    # 5. Live copy: images, Markdown (with collision rewrite), HTML (rebuilt if colliding)
    vault_book_dir.mkdir(parents=True, exist_ok=True)
    if planned_image_copies:
        dest_images_dir.mkdir(parents=True, exist_ok=True)
        for src_img, dst_img in planned_image_copies:
            shutil.copy2(src_img, dst_img)

    renderer = None
    renderer_initialized = False
    overall_ok = True

    for item in published_chapters:
        if item.src_md is not None and item.dest_md is not None:
            if item.image_renames:
                raw_text = item.src_md.read_text(encoding="utf-8")
                updated_text = _rewrite_markdown_image_names(raw_text, item.image_renames)
                item.dest_md.write_text(updated_text, encoding="utf-8", newline="\n")
            else:
                shutil.copy2(item.src_md, item.dest_md)

        need_rebuild_html = bool(item.image_renames and item.dest_md is not None)
        if need_rebuild_html and item.dest_md is not None and item.dest_html is not None:
            if not renderer_initialized:
                renderer = _pipe_pkg._build_katex_renderer(cfg, katex_dir, opts.auto_install_katex)
                renderer_initialized = True
            h_opts = HtmlBuildOptions(
                theme_default=eff_theme,  # type: ignore[arg-type]
                offline_strict=eff_strict,
                auto_install_katex=opts.auto_install_katex,
                katex_dir=katex_dir,
                renderer=renderer,
            )
            h_res = build_html(item.dest_md, item.dest_html, h_opts)
            item.dest_html = h_res.output_path
            item.html_rebuilt = True
            item.warnings.extend(h_res.warnings)
        elif item.src_html is not None and item.dest_html is not None:
            shutil.copy2(item.src_html, item.dest_html)

    # 6. Build flat index.html (`./<percent_encoded>.html`)
    index_outcomes = [
        ChapterPipelineOutcome(
            chapter=item.chapter,
            status="done" if item.ok else "failed",
            output_dir=vault_book_dir,
            raw_md=item.source_raw_md,
            polished_md=item.dest_md,
            html_path=item.dest_html if (item.dest_html and item.dest_html.is_file()) else None,
        )
        for item in published_chapters
    ]
    index_html_path = build_book_index_html(
        manifest,
        index_outcomes,
        vault_book_dir,
        theme=eff_theme,
        offline_strict=eff_strict,
        flat_layout=True,
    )

    # 7. Run verify-md (with --source from work_dir) & verify-html --offline-strict
    if not opts.skip_verify:
        for item in published_chapters:
            if item.dest_md is not None and item.dest_md.is_file():
                md_gate = verify_markdown(
                    item.dest_md,
                    source_path=item.source_raw_md,
                    vault_root=vault_root,
                )
                item.md_gate_passed = md_gate.passed
                item.warnings.extend(md_gate.warnings)
                if not md_gate.passed:
                    item.ok = False
                    item.errors.extend(md_gate.errors)

            if item.dest_html is not None and item.dest_html.is_file():
                html_gate = verify_html(
                    item.dest_html,
                    md_path=item.dest_md if (item.dest_md and item.dest_md.is_file()) else None,
                    offline_strict=True,
                )
                item.html_gate_passed = html_gate.passed
                item.warnings.extend(html_gate.warnings)
                if not html_gate.passed:
                    item.ok = False
                    item.errors.extend(html_gate.errors)

            if not item.ok:
                overall_ok = False
                errors.extend(f"[{item.chapter.slug}] {e}" for e in item.errors)

    result = PublishResult(
        ok=overall_ok,
        dry_run=False,
        work_dir=work_dir,
        vault_book_dir=vault_book_dir,
        book_title=manifest.book_title,
        chapters=published_chapters,
        index_html_path=index_html_path,
        images_copied_total=images_copied_total,
        images_deduplicated_total=images_dedup_total,
        image_collisions_resolved=collisions_total,
        stale_files=stale_files,
        snippet_status=snippet_status,
        warnings=warnings,
        errors=errors,
        total_duration_seconds=time.monotonic() - t0,
    )
    if opts.json_report is not None:
        result.json_report_path = write_json_report(opts.json_report, result.to_dict())
    return result
