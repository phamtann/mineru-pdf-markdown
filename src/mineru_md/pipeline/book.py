"""Multi-chapter textbook pipeline orchestrator (``run_book_pipeline``)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from mineru_md.config import AppConfig
from mineru_md.extract import (
    BookManifest,
    ChapterSpec,
    ColabRunOptions,
    ModalRunOptions,
    plan_book_chapters,
    resolve_backend_spec,
    split_book_from_manifest,
)
from mineru_md.html.book_index import build_book_index_html
from mineru_md.llm import LLMClient
from mineru_md.logging_utils import log_error, nfc_path, write_json_report

from .models import (
    PIPELINE_STAGES,
    BookPipelineOptions,
    BookPipelineResult,
    ChapterPipelineOutcome,
    PipelineOptions,
    ProgressHook,
    lang_suffix,
    validate_stage_name,
)
from .single import _build_llm_client, run_pipeline


def _has_textbook_frontmatter(md_path: Path) -> bool:
    """Return True if ``md_path`` starts with YAML frontmatter declaring ``cssclasses: ... textbook``."""
    try:
        head = md_path.read_text(encoding="utf-8", errors="ignore")[:2048].lstrip("\ufeff")
    except OSError:
        return False
    if not head.startswith("---"):
        return False
    end_idx = head.find("\n---", 3)
    if end_idx == -1:
        return False
    fm = head[3:end_idx]
    return "cssclasses" in fm and "textbook" in fm


def _is_translated_slug_md(md_path: Path, slug: str) -> bool:
    name = md_path.name
    if not name.startswith(f"{slug}.") or not name.endswith(".md"):
        return False
    if name == f"{slug}.md" or name.endswith(".polished.md"):
        return False
    return True


def find_existing_chapter_input(
    chapter_dir: Path,
    slug: str,
    start_stage: str,
    *,
    target_lang: Optional[str] = None,
) -> Optional[Path]:
    """Locate the best existing artifact in ``chapter_dir`` when starting mid-pipeline.

    Preserves manually renamed / polished chapters (e.g. ``Chương 01 - Tên chương.md``
    with ``cssclasses: [textbook]``) and supports any ``--target-lang`` suffix.
    """
    if not chapter_dir.is_dir():
        return None
    if start_stage == "verify-html":
        htmls = sorted(
            (p for p in chapter_dir.glob("*.html") if p.is_file() and not p.name.startswith(".")),
            key=lambda p: (p.stat().st_mtime_ns, p.name),
            reverse=True,
        )
        return htmls[0] if htmls else None

    all_mds = [
        p for p in sorted(chapter_dir.glob("*.md")) if p.is_file() and not p.name.startswith(".")
    ]
    if not all_mds:
        return None

    lang_suf = lang_suffix(target_lang) if target_lang else None

    if start_stage in ("build-html", "verify-md", "audit-images"):
        # Tier 1: Polished textbook notes (including renamed `Chương N - ...md`)
        textbook_mds = [p for p in all_mds if _has_textbook_frontmatter(p)]
        if textbook_mds:
            textbook_mds.sort(
                key=lambda p: (
                    p.name != f"{slug}.md" and not _is_translated_slug_md(p, slug),
                    p.stat().st_mtime_ns,
                    p.name,
                ),
                reverse=True,
            )
            return textbook_mds[0]

        # Tier 2: Explicit *.polished.md (e.g. built with --no-frontmatter)
        polished = sorted(
            (p for p in all_mds if p.name.endswith(".polished.md")),
            key=lambda p: (p.stat().st_mtime_ns, p.name),
            reverse=True,
        )
        if polished:
            return polished[0]

        # Tier 3: Translated chapter (matching target_lang first, then any <slug>.<lang>.md)
        if lang_suf:
            exact_tr = chapter_dir / f"{slug}.{lang_suf}.md"
            if exact_tr.is_file():
                return exact_tr
        translated = [p for p in all_mds if _is_translated_slug_md(p, slug)]
        if translated:
            return translated[0]

        # Tier 4: Raw chapter markdown or fallback
        raw = chapter_dir / f"{slug}.md"
        if raw.is_file():
            return raw
        return all_mds[0]

    if start_stage == "polish":
        if lang_suf:
            exact_tr = chapter_dir / f"{slug}.{lang_suf}.md"
            if exact_tr.is_file():
                return exact_tr
        translated = [p for p in all_mds if _is_translated_slug_md(p, slug)]
        if translated:
            return translated[0]
        raw = chapter_dir / f"{slug}.md"
        if raw.is_file():
            return raw
        non_pol = [p for p in all_mds if not p.name.endswith(".polished.md")]
        return non_pol[0] if non_pol else all_mds[0]

    # start_stage == "translate"
    preferred = chapter_dir / f"{slug}.md"
    if preferred.is_file():
        return preferred
    mds = [
        p
        for p in all_mds
        if not p.name.endswith(".polished.md")
        and not _is_translated_slug_md(p, slug)
        and not _has_textbook_frontmatter(p)
    ]
    if mds:
        return mds[0]
    return all_mds[0]


_find_existing_chapter_input = find_existing_chapter_input


def _collect_index_outcomes(
    manifest: BookManifest,
    current_outcomes: Sequence[ChapterPipelineOutcome],
    chapters_root: Path,
) -> List[ChapterPipelineOutcome]:
    """Merge current-run chapter outcomes with previously built chapters on disk."""
    by_slug = {o.chapter.slug: o for o in current_outcomes}
    merged: List[ChapterPipelineOutcome] = []

    for ch in manifest.chapters:
        if ch.slug in by_slug:
            merged.append(by_slug[ch.slug])
            continue
        ch_dir = chapters_root / ch.slug
        if not ch_dir.is_dir():
            continue
        htmls = sorted(
            (p for p in ch_dir.glob("*.html") if p.is_file()),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )
        if htmls:
            pol_md = find_existing_chapter_input(ch_dir, ch.slug, "build-html")
            merged.append(
                ChapterPipelineOutcome(
                    chapter=ch,
                    status="done",
                    output_dir=ch_dir,
                    polished_md=pol_md,
                    html_path=htmls[0],
                    message="Previously built chapter",
                )
            )
    return merged or list(current_outcomes)


def _build_chapter_pipeline_options(
    opts: BookPipelineOptions,
    manifest: BookManifest,
    chapter: ChapterSpec,
    *,
    input_path: Path,
    chapter_dir: Path,
    from_stage: str,
    to_stage: str,
    source_md: Optional[Path] = None,
    cfg: Optional[AppConfig] = None,
) -> PipelineOptions:
    chapter_title = chapter.title
    if chapter.kind == "chapter" and chapter.number and not chapter_title.lower().startswith(("chương", "chapter")):
        chapter_title = f"Chương {chapter.number} - {chapter.title}"
    elif chapter.kind == "appendix" and chapter.number and not chapter_title.lower().startswith(("phụ lục", "appendix")):
        chapter_title = f"Phụ lục {chapter.number} - {chapter.title}"

    return PipelineOptions(
        input_path=input_path,
        output_dir=chapter_dir,
        from_stage=from_stage,
        to_stage=to_stage,
        skip_stages=list(opts.skip_stages or []),
        backend=opts.backend,
        pages_per_split=opts.pages_per_split,
        merge=opts.merge,
        mineru_model=opts.mineru_model,
        lang=opts.lang,
        ocr=opts.ocr,
        enable_formula=opts.enable_formula,
        enable_table=opts.enable_table,
        local_mode=opts.local_mode,
        local_url=opts.local_url,
        timeout=opts.timeout,
        poll_interval=opts.poll_interval,
        convert_workers=opts.convert_workers,
        keep_temp=opts.keep_temp,
        legacy_img_names=opts.legacy_img_names,
        mineru_api_key=opts.mineru_api_key,
        mineru_base_url=opts.mineru_base_url,
        password=opts.password,
        colab_remote=opts.colab_remote,
        colab_gpu=opts.gpu,
        colab_fallback_gpu=opts.fallback_gpu,
        colab_provision_retry_interval=opts.provision_retry_interval,
        colab_provision_max_wait=opts.provision_max_wait,
        colab_tier=opts.tier,
        colab_session=opts.session_name,
        colab_keep_session=opts.keep_session,
        modal_app=opts.modal_app,
        modal_function=opts.modal_function,
        modal_tier=opts.tier,
        modal_max_parallel=opts.modal_max_parallel,
        modal_profile=opts.modal_profile,
        provider=opts.provider,
        model=opts.model,
        target_lang=opts.target_lang,
        workers=opts.workers,
        rpm=opts.rpm,
        max_chars=opts.max_chars,
        max_tokens=opts.max_tokens,
        temperature=opts.temperature,
        thinking_level=opts.thinking_level,
        domain=opts.domain,
        glossary_path=opts.glossary_path,
        llm_api_key=opts.llm_api_key,
        llm_base_url=opts.llm_base_url,
        keep_checkpoint=opts.keep_checkpoint,
        max_cost_usd=opts.max_cost_usd,
        max_calls=opts.max_calls,
        title=chapter_title,
        book=manifest.book_title,
        authors=list(manifest.authors) if manifest.authors else None,
        chapter=chapter.number or str(chapter.index),
        source_pages=f"{chapter.start_page_1based}-{chapter.end_page_1based}",
        tags=list(opts.tags) if opts.tags else None,
        grid_4_layout=opts.grid_4_layout,
        inject_frontmatter=opts.inject_frontmatter,
        llm_polish=opts.llm_polish,
        vault_root=opts.vault_root,
        audit_apply=opts.audit_apply,
        audit_delete_junk=opts.audit_delete_junk,
        source_md=source_md,
        theme=opts.theme,
        offline_strict=opts.offline_strict,
        katex_dir=opts.katex_dir,
        auto_install_katex=opts.auto_install_katex,
        fail_fast=opts.fail_fast,
        dry_run=opts.dry_run,
        no_resume=opts.no_resume,
        state_dir=opts.state_dir,
        config=cfg,
        config_file=opts.config_file,
    )


def run_book_pipeline(
    opts: BookPipelineOptions,
    *,
    progress_cb: Optional[ProgressHook] = None,
    llm_client: Optional[LLMClient] = None,
) -> BookPipelineResult:
    """Orchestrate multi-chapter textbook conversion from a PDF + ``book_manifest.json``.

    When ``backend == "modal"`` or (``backend == "colab"`` and ``colab_remote=True``),
    selected chapters are extracted in batch (parallel Modal Serverless L4 or 1 shared
    Colab GPU VM), followed by per-chapter Stages 2–4 with checkpoint resume and an
    optional ``index.html`` landing page.
    """
    import mineru_md.pipeline as _pipe_pkg

    t_total = time.monotonic()
    manifest_src = nfc_path(opts.manifest_path).expanduser().resolve() if opts.manifest_path else None
    pdf_path = nfc_path(opts.pdf_path).expanduser().resolve() if opts.pdf_path else None

    if pdf_path is not None and not pdf_path.is_file():
        raise FileNotFoundError(f"Book PDF not found: {pdf_path}")
    if pdf_path is None and (manifest_src is None or not manifest_src.is_file()):
        raise FileNotFoundError("Book pipeline requires a PDF path or an existing --manifest file.")

    start_stage = validate_stage_name(opts.from_stage, "--from") if opts.from_stage else PIPELINE_STAGES[0]
    end_stage = validate_stage_name(opts.to_stage, "--to") if opts.to_stage else PIPELINE_STAGES[-1]
    from_idx = PIPELINE_STAGES.index(start_stage)
    to_idx = PIPELINE_STAGES.index(end_stage)
    if from_idx > to_idx:
        raise ValueError(f"--from stage {start_stage!r} comes after --to stage {end_stage!r}.")
    skips = {validate_stage_name(s, "--skip") for s in (opts.skip_stages or [])}

    cfg = opts.config or AppConfig.load(config_file=opts.config_file)

    # Load or build BookManifest
    if manifest_src is not None and manifest_src.is_file():
        manifest = BookManifest.load(manifest_src)
        if pdf_path is not None and pdf_path.is_file():
            manifest.pdf_path = pdf_path
        elif pdf_path is None:
            pdf_path = manifest.pdf_path
        if opts.book_title:
            manifest.book_title = opts.book_title
        if opts.authors:
            manifest.authors = list(opts.authors)
    else:
        assert pdf_path is not None
        toc_client = None
        owned_toc_client = False
        if opts.llm_toc:
            if llm_client is not None:
                toc_client = llm_client
            else:
                toc_client = _build_llm_client(
                    cfg,
                    PipelineOptions(
                        provider=opts.provider,
                        model=opts.model,
                        llm_api_key=opts.llm_api_key,
                        llm_base_url=opts.llm_base_url,
                        temperature=opts.temperature,
                        max_tokens=opts.max_tokens,
                        thinking_level=opts.thinking_level,
                        rpm=opts.rpm,
                    ),
                )
                owned_toc_client = True
        try:
            manifest = plan_book_chapters(
                pdf_path,
                book_title=opts.book_title,
                authors=opts.authors,
                llm_client=toc_client,
                password=opts.password,
                fallback_pages_per_split=opts.fallback_pages_per_split,
            )
        finally:
            if owned_toc_client and toc_client is not None:
                toc_client.close()

    base_ref = pdf_path or manifest_src
    assert base_ref is not None
    out_dir = (
        nfc_path(opts.output_dir).expanduser().resolve()
        if opts.output_dir is not None
        else base_ref.parent / f"{base_ref.stem}_book"
    )
    pdfs_dir = out_dir / "pdfs"
    chapters_root = out_dir / "chapters"

    selected = manifest.filter_chapters(
        spec=opts.chapters_spec,
        include_front_matter=opts.include_front_matter,
        include_appendix=opts.include_appendix,
        include_back_matter=opts.include_back_matter,
    )
    if not selected:
        raise ValueError(
            f"No chapters matched selection (chapters={opts.chapters_spec!r}, "
            f"include_front_matter={opts.include_front_matter}, include_appendix={opts.include_appendix})."
        )

    raw_backend = (opts.backend or cfg.mineru.backend or "cloud").strip().lower()
    spec = resolve_backend_spec(raw_backend)
    backend_name = spec.name

    convert_active = (from_idx <= PIPELINE_STAGES.index("convert") <= to_idx) and ("convert" not in skips)
    use_shared_colab = convert_active and spec.supports_batch and backend_name == "colab" and opts.colab_remote
    use_batch_modal = convert_active and spec.supports_batch and backend_name == "modal"

    eff_colab_tier = opts.tier or "standard"
    eff_modal_tier = opts.tier or cfg.modal.tier or "standard"

    warnings: List[str] = list(manifest.warnings)

    # Dry-run planning mode (zero filesystem / API / VM side effects)
    if opts.dry_run:
        active_stages = [
            s for i, s in enumerate(PIPELINE_STAGES) if from_idx <= i <= to_idx and s not in skips
        ]
        gpu_desc = f"{opts.gpu}->{opts.fallback_gpu}" if opts.fallback_gpu else opts.gpu
        if use_shared_colab:
            backend_desc = f"colab-remote ({gpu_desc}/{eff_colab_tier}, 1 shared VM)"
        elif use_batch_modal:
            eff_modal_app = opts.modal_app or cfg.modal.app_name
            eff_modal_par = (
                opts.modal_max_parallel
                if opts.modal_max_parallel is not None
                else cfg.modal.max_parallel
            )
            eff_modal_profile = (opts.modal_profile or cfg.modal.profile or "").strip() or None
            prof_note = f", profile={eff_modal_profile}" if eff_modal_profile else ""
            backend_desc = (
                f"modal (L4/{eff_modal_tier}, app={eff_modal_app}, max_parallel={eff_modal_par}{prof_note})"
            )
        else:
            backend_desc = backend_name
        dry_outcomes: List[ChapterPipelineOutcome] = []
        translate_active = "translate" in active_stages
        tot_tr_chunks = 0
        tot_tr_in = 0
        tot_tr_out = 0
        tot_tr_cost = 0.0
        estimated_tr_chapters = 0
        if translate_active:
            from mineru_md.translate import TranslateOptions, estimate_translation

        for ch in selected:
            ch_dir = chapters_root / ch.slug
            msg = (
                f"Would run {' -> '.join(active_stages)} "
                f"[backend={backend_desc}, provider={opts.provider or cfg.llm.provider}]"
            )
            if translate_active:
                raw_cand = ch_dir / ch.md_filename
                if raw_cand.is_file():
                    try:
                        est = estimate_translation(
                            raw_cand.read_text(encoding="utf-8"),
                            TranslateOptions(
                                provider=opts.provider or cfg.llm.provider,
                                model=opts.model,
                                target_lang=opts.target_lang or cfg.llm.target_lang,
                                domain=opts.domain,
                                glossary_path=opts.glossary_path,
                                max_chars=opts.max_chars or cfg.llm.max_chars,
                                workers=opts.workers,
                                no_resume=opts.no_resume,
                            ),
                        )
                        estimated_tr_chapters += 1
                        tot_tr_chunks += est.chunk_count
                        tot_tr_in += est.estimated_input_tokens
                        tot_tr_out += est.estimated_output_tokens
                        tot_tr_cost += est.estimated_cost_usd
                        msg = (
                            f"Would run {' -> '.join(active_stages)} "
                            f"[{est.provider}/{est.model}: {est.pending_chunks}/{est.chunk_count} chunks, "
                            f"~{est.estimated_input_tokens:,} in / {est.estimated_output_tokens:,} out, "
                            f"~${est.estimated_cost_usd:.4f}]"
                        )
                    except Exception:
                        pass
            dry_outcomes.append(
                ChapterPipelineOutcome(
                    chapter=ch,
                    status="dry-run",
                    output_dir=ch_dir,
                    pdf_path=pdfs_dir / ch.pdf_filename,
                    message=msg,
                )
            )
        if estimated_tr_chapters > 0:
            warnings.append(
                f"Dry-run translation estimate ({estimated_tr_chapters}/{len(selected)} extracted chapter(s)): "
                f"{tot_tr_chunks} chunks, ~{tot_tr_in:,} input / ~{tot_tr_out:,} output tokens, "
                f"est. ${tot_tr_cost:.4f} USD."
            )
        result = BookPipelineResult(
            ok=True,
            dry_run=True,
            output_dir=out_dir,
            manifest=manifest,
            manifest_path=manifest_src,
            chapters=dry_outcomes,
            index_html_path=(out_dir / "index.html") if opts.build_index else None,
            total_duration_seconds=time.monotonic() - t_total,
            warnings=warnings,
        )
        if opts.json_report is not None:
            result.json_report_path = write_json_report(opts.json_report, result.to_dict())
        return result

    # Live execution
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_manifest_path = manifest.save(out_dir / "book_manifest.json")

    chapter_pdf_map: Dict[str, Path] = {}
    if convert_active:
        all_present = (not opts.no_resume) and all((pdfs_dir / ch.pdf_filename).is_file() for ch in selected)
        if all_present:
            chapter_pdf_map = {ch.slug: (pdfs_dir / ch.pdf_filename) for ch in selected}
        else:
            split_pairs = split_book_from_manifest(
                manifest,
                pdfs_dir,
                chapters_spec=opts.chapters_spec,
                include_front_matter=opts.include_front_matter,
                include_appendix=opts.include_appendix,
                include_back_matter=opts.include_back_matter,
                password=opts.password,
            )
            chapter_pdf_map = {ch.slug: pdf_p for ch, pdf_p in split_pairs}

    batch_raw_by_slug: Dict[str, Path] = {}
    colab_session_name: Optional[str] = None
    colab_session_stopped: Optional[bool] = None
    colab_gpu_actual: str = opts.gpu
    modal_app_actual: Optional[str] = None
    batch_error: Optional[str] = None
    batch_errors_by_slug: Dict[str, str] = {}
    overall_ok = True

    if use_shared_colab:
        chapters_root.mkdir(parents=True, exist_ok=True)
        ordered_pdfs = [chapter_pdf_map[ch.slug] for ch in selected if ch.slug in chapter_pdf_map]
        colab_opts = ColabRunOptions(
            gpu=opts.gpu,
            fallback_gpu=opts.fallback_gpu,
            provision_retry_interval=opts.provision_retry_interval,
            provision_max_wait=opts.provision_max_wait,
            tier=eff_colab_tier,
            language=opts.lang,
            session_name=opts.session_name,
            keep_session=opts.keep_session,
            pages_per_split=(
                opts.pages_per_split
                if opts.pages_per_split is not None
                else spec.default_pages_per_split
            ),
            merge=opts.merge,
            legacy_img_names=opts.legacy_img_names,
            timeout_per_part=opts.timeout if opts.timeout is not None else 600,
            resume=not opts.no_resume,
            password=opts.password,
        )
        try:
            remote_res = _pipe_pkg.run_mineru_on_colab(ordered_pdfs, chapters_root, opts=colab_opts)
            colab_session_name = remote_res.session_name
            colab_session_stopped = remote_res.session_stopped
            colab_gpu_actual = remote_res.gpu
            warnings.extend(remote_res.warnings)
            for src_pdf, con_res in remote_res.items:
                raw_md = con_res.merged_markdown or (
                    con_res.markdown_files[0] if con_res.markdown_files else None
                )
                if raw_md is not None:
                    batch_raw_by_slug[src_pdf.stem] = raw_md
        except Exception as exc:
            batch_error = f"{type(exc).__name__}: {exc}"
            overall_ok = False
            warnings.append(f"Shared Colab extraction aborted mid-batch: {batch_error}")
            log_error(f"Shared Colab batch extraction failed: {exc}")
            for ch in selected:
                ch_dir = chapters_root / ch.slug
                if (ch_dir / ".done").is_file():
                    cand_md = ch_dir / f"{ch.slug}.md"
                    if cand_md.is_file():
                        batch_raw_by_slug[ch.slug] = cand_md
    elif use_batch_modal:
        chapters_root.mkdir(parents=True, exist_ok=True)
        ordered_pdfs = [chapter_pdf_map[ch.slug] for ch in selected if ch.slug in chapter_pdf_map]
        eff_modal_app = opts.modal_app or cfg.modal.app_name
        eff_modal_fn = opts.modal_function or cfg.modal.function_name
        eff_modal_profile = (opts.modal_profile or cfg.modal.profile or "").strip() or None
        use_toml_profile = bool(eff_modal_profile and eff_modal_profile.lower() != "env")
        eff_modal_par = (
            opts.modal_max_parallel
            if opts.modal_max_parallel is not None
            else cfg.modal.max_parallel
        )
        modal_opts = ModalRunOptions(
            app_name=eff_modal_app,
            function_name=eff_modal_fn,
            tier=eff_modal_tier,
            language=opts.lang,
            pages_per_split=(
                opts.pages_per_split
                if opts.pages_per_split is not None
                else cfg.modal.pages_per_split
            ),
            max_parallel=eff_modal_par,
            resume=not opts.no_resume,
            merge=opts.merge,
            legacy_img_names=opts.legacy_img_names,
            flat_output=False,
            profile=eff_modal_profile,
            token_id=None if use_toml_profile else (cfg.modal.token_id or None),
            token_secret=None if use_toml_profile else (cfg.modal.token_secret or None),
            password=opts.password,
        )
        try:
            modal_res = _pipe_pkg.run_mineru_on_modal(ordered_pdfs, chapters_root, opts=modal_opts)
            modal_app_actual = getattr(modal_res, "app_name", None) or eff_modal_app
            warnings.extend(getattr(modal_res, "warnings", []))
            for src_pdf, con_res in modal_res.items:
                raw_md = con_res.merged_markdown or (
                    con_res.markdown_files[0] if con_res.markdown_files else None
                )
                if raw_md is not None:
                    batch_raw_by_slug[src_pdf.stem] = raw_md
            failed_list = getattr(modal_res, "failed_items", None) or getattr(modal_res, "failed", None)
            if isinstance(failed_list, dict) and failed_list:
                overall_ok = False
                for fp, msg in failed_list.items():
                    batch_errors_by_slug[Path(fp).stem] = str(msg)
            elif isinstance(failed_list, (list, tuple)) and failed_list:
                overall_ok = False
                for entry in failed_list:
                    if isinstance(entry, tuple) and len(entry) >= 2:
                        batch_errors_by_slug[Path(entry[0]).stem] = str(entry[1])
        except Exception as exc:
            modal_app_actual = eff_modal_app
            batch_error = f"{type(exc).__name__}: {exc}"
            overall_ok = False
            warnings.append(f"Modal parallel extraction aborted mid-batch: {batch_error}")
            log_error(f"Modal parallel batch extraction failed: {exc}")
            partial = getattr(exc, "partial_result", None)
            if partial is not None:
                warnings.extend(getattr(partial, "warnings", []))
                for src_pdf, con_res in getattr(partial, "items", []):
                    raw_md = con_res.merged_markdown or (
                        con_res.markdown_files[0] if con_res.markdown_files else None
                    )
                    if raw_md is not None:
                        batch_raw_by_slug[src_pdf.stem] = raw_md
                for fp, msg in getattr(partial, "failed_items", []):
                    batch_errors_by_slug[Path(fp).stem] = str(msg)
            for ch in selected:
                if ch.slug in batch_raw_by_slug:
                    continue
                ch_dir = chapters_root / ch.slug
                if (ch_dir / ".done").is_file():
                    cand_md = ch_dir / f"{ch.slug}.md"
                    if cand_md.is_file():
                        batch_raw_by_slug[ch.slug] = cand_md

    chapter_outcomes: List[ChapterPipelineOutcome] = []
    eff_target_lang = opts.target_lang or cfg.llm.target_lang or "Vietnamese"
    use_batch_extract = use_shared_colab or use_batch_modal

    for ch in selected:
        t_ch = time.monotonic()
        ch_dir = chapters_root / ch.slug
        ch_pdf = chapter_pdf_map.get(ch.slug)

        if use_batch_extract:
            raw_md = batch_raw_by_slug.get(ch.slug)
            if raw_md is None or not raw_md.is_file():
                overall_ok = False
                err_msg = (
                    batch_errors_by_slug.get(ch.slug)
                    or batch_error
                    or f"Missing extracted Markdown for {ch.slug}"
                )
                batch_name = "Modal Serverless L4" if use_batch_modal else "Shared Colab"
                chapter_outcomes.append(
                    ChapterPipelineOutcome(
                        chapter=ch,
                        status="failed",
                        output_dir=ch_dir,
                        pdf_path=ch_pdf,
                        duration_seconds=time.monotonic() - t_ch,
                        message=f"{batch_name} run failed before extracting chapter"
                        if (batch_error or ch.slug in batch_errors_by_slug)
                        else f"{batch_name} run produced no Markdown for chapter",
                        errors=[err_msg],
                    )
                )
                if opts.fail_fast:
                    break
                continue

            if to_idx == PIPELINE_STAGES.index("convert"):
                extract_msg = (
                    f"Extracted via Modal Serverless L4 ({modal_app_actual}/{eff_modal_tier})"
                    if use_batch_modal
                    else f"Extracted via shared Colab GPU ({colab_gpu_actual}/{eff_colab_tier})"
                )
                chapter_outcomes.append(
                    ChapterPipelineOutcome(
                        chapter=ch,
                        status="done",
                        output_dir=ch_dir,
                        pdf_path=ch_pdf,
                        raw_md=raw_md,
                        duration_seconds=time.monotonic() - t_ch,
                        message=extract_msg,
                    )
                )
                continue

            next_stage = PIPELINE_STAGES[max(from_idx, 1)]
            ch_opts = _build_chapter_pipeline_options(
                opts,
                manifest,
                ch,
                input_path=raw_md,
                chapter_dir=ch_dir,
                from_stage=next_stage,
                to_stage=end_stage,
                source_md=raw_md,
                cfg=cfg,
            )
            p_res = run_pipeline(ch_opts, progress_cb=progress_cb, llm_client=llm_client)
        elif convert_active:
            assert ch_pdf is not None
            ch_opts = _build_chapter_pipeline_options(
                opts,
                manifest,
                ch,
                input_path=ch_pdf,
                chapter_dir=ch_dir,
                from_stage=start_stage,
                to_stage=end_stage,
                cfg=cfg,
            )
            p_res = run_pipeline(ch_opts, progress_cb=progress_cb, llm_client=llm_client)
        else:
            existing_input = find_existing_chapter_input(
                ch_dir, ch.slug, start_stage, target_lang=eff_target_lang
            )
            if existing_input is None:
                overall_ok = False
                chapter_outcomes.append(
                    ChapterPipelineOutcome(
                        chapter=ch,
                        status="failed",
                        output_dir=ch_dir,
                        pdf_path=ch_pdf,
                        duration_seconds=time.monotonic() - t_ch,
                        message=f"No input artifact found in {ch_dir} for stage '{start_stage}'",
                        errors=[f"Missing input artifact for {ch.slug} at stage '{start_stage}'"],
                    )
                )
                if opts.fail_fast:
                    break
                continue
            raw_source = ch_dir / f"{ch.slug}.md"
            detected_source = (
                raw_source
                if raw_source.is_file() and raw_source.resolve() != existing_input.resolve()
                else None
            )
            ch_opts = _build_chapter_pipeline_options(
                opts,
                manifest,
                ch,
                input_path=existing_input,
                chapter_dir=ch_dir,
                from_stage=start_stage,
                to_stage=end_stage,
                source_md=detected_source,
                cfg=cfg,
            )
            p_res = run_pipeline(ch_opts, progress_cb=progress_cb, llm_client=llm_client)

        if not p_res.ok:
            overall_ok = False

        raw_md_out = (
            Path(p_res.artifacts["raw_md"])
            if p_res.artifacts.get("raw_md")
            else batch_raw_by_slug.get(ch.slug)
        )
        tr_md_out = (
            Path(p_res.artifacts["translated_md"])
            if p_res.artifacts.get("translated_md")
            else None
        )
        pol_md_out = (
            Path(p_res.artifacts["polished_md"])
            if p_res.artifacts.get("polished_md")
            else None
        )
        html_out = Path(p_res.artifacts["html"]) if p_res.artifacts.get("html") else None

        ch_warnings: List[str] = []
        ch_errors: List[str] = []
        for st in p_res.stages:
            ch_warnings.extend(st.warnings)
            ch_errors.extend(st.errors)

        done_stages = [s.stage for s in p_res.stages if s.status in ("done", "cached")]
        summary_msg = (
            f"Completed {', '.join(done_stages)}"
            if p_res.ok
            else (p_res.stop_reason or f"Failed ({len(ch_errors)} error(s))")
        )
        chapter_outcomes.append(
            ChapterPipelineOutcome(
                chapter=ch,
                status="done" if p_res.ok else "failed",
                output_dir=ch_dir,
                pdf_path=ch_pdf,
                raw_md=raw_md_out,
                translated_md=tr_md_out,
                polished_md=pol_md_out,
                html_path=html_out,
                duration_seconds=time.monotonic() - t_ch,
                pipeline_result=p_res,
                message=summary_msg,
                warnings=ch_warnings,
                errors=ch_errors,
            )
        )
        if not p_res.ok and opts.fail_fast:
            break

    index_html_path: Optional[Path] = None
    if opts.build_index:
        eff_theme = opts.theme or cfg.html.theme_default or "dark"
        eff_strict = opts.offline_strict or cfg.html.offline_strict
        index_outcomes = _collect_index_outcomes(manifest, chapter_outcomes, chapters_root)
        index_html_path = build_book_index_html(
            manifest,
            index_outcomes,
            out_dir,
            theme=eff_theme,
            offline_strict=eff_strict,
        )

    result = BookPipelineResult(
        ok=overall_ok,
        dry_run=False,
        output_dir=out_dir,
        manifest=manifest,
        manifest_path=saved_manifest_path,
        chapters=chapter_outcomes,
        index_html_path=index_html_path,
        colab_session_name=colab_session_name,
        colab_session_stopped=colab_session_stopped,
        modal_app_name=modal_app_actual,
        total_duration_seconds=time.monotonic() - t_total,
        warnings=warnings,
    )
    if opts.json_report is not None:
        result.json_report_path = write_json_report(opts.json_report, result.to_dict())
    return result
