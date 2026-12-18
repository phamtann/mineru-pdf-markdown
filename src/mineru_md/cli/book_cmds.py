"""Multi-chapter textbook CLI handlers: ``book plan``, ``book split``, ``book run``, ``book publish``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional, Sequence

from rich.markup import escape as rich_escape
from rich.table import Table

from mineru_md.extract import (
    BookManifest,
    plan_book_chapters,
    split_book_from_manifest,
)
from mineru_md.logging_utils import (
    log_error,
    log_info,
    log_success,
    log_warn,
    nfc_path,
    write_json_report,
)
from mineru_md.pipeline import (
    BookPipelineOptions,
    PublishOptions,
    publish_book,
    run_book_pipeline,
)

from .common import build_llm_client_from_args, parse_csv_list, resolve_llm_args


def render_book_manifest_table(
    manifest: BookManifest,
    shown_chapters: Sequence[Any],
    *,
    filtered: bool = False,
) -> None:
    import mineru_md.cli as _cli_pkg

    console = _cli_pkg.get_console()
    subtitle = (
        f"showing {len(shown_chapters)}/{len(manifest.chapters)}"
        if filtered
        else f"{len(shown_chapters)} entries"
    )
    table = Table(
        title=rich_escape(
            f"Book Chapter Plan — {manifest.book_title} "
            f"[{manifest.detection_method}, {manifest.total_pages}p, {subtitle}]"
        ),
        show_lines=False,
    )
    table.add_column("#", style="bold cyan", justify="right", no_wrap=True)
    table.add_column("Kind", no_wrap=True)
    table.add_column("Chapter", no_wrap=True)
    table.add_column("Title")
    table.add_column("PDF Pages", justify="right", no_wrap=True)
    table.add_column("Count", justify="right", no_wrap=True)
    table.add_column("PDF File", style="dim")

    for ch in shown_chapters:
        table.add_row(
            str(ch.index),
            rich_escape(ch.kind),
            rich_escape(ch.number or "-"),
            rich_escape(ch.title),
            f"{ch.start_page_1based}-{ch.end_page_1based}",
            f"{ch.page_count}p",
            rich_escape(ch.pdf_filename),
        )
    console.print(table)
    if manifest.authors:
        console.print(f"Authors: {rich_escape(', '.join(manifest.authors))}")


def cmd_book_plan(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    pdf_path = nfc_path(args.pdf).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Book PDF not found: {pdf_path}")

    llm_client = build_llm_client_from_args(args, cfg) if args.llm_toc else None
    try:
        manifest = plan_book_chapters(
            pdf_path,
            book_title=args.book_title,
            authors=parse_csv_list(args.authors),
            llm_client=llm_client,
            password=args.password,
            fallback_pages_per_split=args.fallback_pages_per_split,
        )
    finally:
        if llm_client is not None:
            llm_client.close()

    has_filter = bool(
        args.chapters
        or args.include_front_matter
        or args.no_appendix
        or args.include_back_matter
    )
    if has_filter:
        shown = manifest.filter_chapters(
            spec=args.chapters,
            include_front_matter=args.include_front_matter,
            include_appendix=not args.no_appendix,
            include_back_matter=args.include_back_matter,
        )
    else:
        shown = list(manifest.chapters)

    render_book_manifest_table(manifest, shown, filtered=has_filter)
    for w in manifest.warnings:
        log_warn(w)

    saved_path: Optional[Path] = None
    if args.output:
        saved_path = manifest.save(nfc_path(args.output).expanduser().resolve())
        log_success(f"Saved book manifest -> {saved_path}")

    if args.json_report:
        payload = manifest.to_dict()
        payload["selected_chapters"] = [ch.to_dict() for ch in shown]
        if saved_path:
            payload["manifest_path"] = str(saved_path)
        write_json_report(args.json_report, payload)
    return 0


def cmd_book_split(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    pdf_path = nfc_path(args.pdf).expanduser().resolve() if args.pdf else None
    if pdf_path is not None and not pdf_path.is_file():
        raise FileNotFoundError(f"Book PDF not found: {pdf_path}")

    if args.manifest:
        manifest_path = nfc_path(args.manifest).expanduser().resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
        manifest = BookManifest.load(manifest_path)
        if pdf_path is not None:
            manifest.pdf_path = pdf_path
        if args.book_title:
            manifest.book_title = args.book_title
        if args.authors:
            parsed_authors = parse_csv_list(args.authors)
            if parsed_authors:
                manifest.authors = parsed_authors
    else:
        if pdf_path is None:
            raise ValueError("book split requires a PDF path or --manifest.")
        llm_client = build_llm_client_from_args(args, cfg) if args.llm_toc else None
        try:
            manifest = plan_book_chapters(
                pdf_path,
                book_title=args.book_title,
                authors=parse_csv_list(args.authors),
                llm_client=llm_client,
                password=args.password,
                fallback_pages_per_split=args.fallback_pages_per_split,
            )
        finally:
            if llm_client is not None:
                llm_client.close()

    out_dir = nfc_path(args.output_dir).expanduser().resolve()
    if getattr(args, "dry_run", False):
        selected = manifest.filter_chapters(
            spec=args.chapters,
            include_front_matter=args.include_front_matter,
            include_appendix=not args.no_appendix,
            include_back_matter=args.include_back_matter,
        )
        render_book_manifest_table(manifest, selected, filtered=True)
        log_info(
            f"[dry-run] Would split {len(selected)} chapter PDF(s) from '{manifest.book_title}' -> {out_dir}"
        )
        if args.json_report:
            write_json_report(
                args.json_report,
                {
                    "dry_run": True,
                    "book_title": manifest.book_title,
                    "detection_method": manifest.detection_method,
                    "output_dir": str(out_dir),
                    "chapters": [
                        {"chapter": ch.to_dict(), "pdf_path": str(out_dir / ch.pdf_filename)}
                        for ch in selected
                    ],
                },
            )
        return 0

    outputs = split_book_from_manifest(
        manifest,
        out_dir,
        chapters_spec=args.chapters,
        include_front_matter=args.include_front_matter,
        include_appendix=not args.no_appendix,
        include_back_matter=args.include_back_matter,
        password=args.password,
    )
    saved_manifest = manifest.save(out_dir / "book_manifest.json")
    for w in manifest.warnings:
        log_warn(w)
    log_success(
        f"Split {len(outputs)} chapter PDF(s) from '{manifest.book_title}' "
        f"[{manifest.detection_method}] -> {out_dir}"
    )
    for ch, out_pdf in outputs:
        log_info(
            f"  - {out_pdf.name} (pp. {ch.start_page_1based}-{ch.end_page_1based}, "
            f"{ch.page_count}p): {ch.title}"
        )

    if args.json_report:
        write_json_report(
            args.json_report,
            {
                "book_title": manifest.book_title,
                "detection_method": manifest.detection_method,
                "manifest_path": str(saved_manifest),
                "output_dir": str(out_dir),
                "chapters": [
                    {"chapter": ch.to_dict(), "pdf_path": str(out_pdf)}
                    for ch, out_pdf in outputs
                ],
            },
        )
    return 0


def cmd_book_run(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    provider, api_key, base_url, model = resolve_llm_args(args, cfg)
    opts = BookPipelineOptions(
        pdf_path=Path(args.pdf) if args.pdf else None,
        output_dir=Path(args.output_dir),
        manifest_path=Path(args.manifest) if args.manifest else None,
        book_title=args.book_title,
        authors=parse_csv_list(args.authors),
        chapters_spec=args.chapters,
        include_front_matter=args.include_front_matter,
        include_appendix=not args.no_appendix,
        include_back_matter=args.include_back_matter,
        llm_toc=args.llm_toc,
        fallback_pages_per_split=args.fallback_pages_per_split,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
        skip_stages=list(args.skip_stages or []),
        backend=args.backend,
        colab_remote=args.colab_remote,
        gpu=args.gpu,
        fallback_gpu=args.fallback_gpu,
        provision_retry_interval=args.provision_retry_interval,
        provision_max_wait=getattr(args, "provision_max_wait", 0),
        tier=args.tier,
        session_name=args.session_name,
        keep_session=args.keep_session,
        modal_app=args.modal_app,
        modal_function=getattr(args, "modal_function", None),
        modal_max_parallel=args.modal_max_parallel,
        modal_profile=getattr(args, "modal_profile", None),
        pages_per_split=args.pages_per_split,
        mineru_model=args.mineru_model,
        lang=args.lang,
        ocr=True if args.ocr else None,
        enable_formula=False if args.no_formula else None,
        enable_table=False if args.no_table else None,
        local_mode=args.local_mode,
        local_url=args.local_url,
        timeout=args.timeout,
        poll_interval=args.poll_interval,
        convert_workers=args.convert_workers,
        keep_temp=args.keep_temp,
        legacy_img_names=args.legacy_img_names,
        mineru_api_key=args.mineru_api_key,
        mineru_base_url=args.mineru_base_url,
        password=args.password,
        provider=provider,
        model=model,
        target_lang=args.target_lang,
        workers=args.workers,
        rpm=args.rpm,
        max_chars=args.max_chars,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        thinking_level=args.thinking_level,
        domain=args.domain,
        glossary_path=Path(args.glossary) if args.glossary else None,
        llm_api_key=api_key,
        llm_base_url=base_url,
        keep_checkpoint=args.keep_checkpoint,
        max_cost_usd=getattr(args, "max_cost_usd", None),
        tags=parse_csv_list(args.tags),
        grid_4_layout=args.grid_4,
        inject_frontmatter=not args.no_frontmatter,
        llm_polish=args.llm_polish,
        vault_root=Path(args.vault_root) if args.vault_root else None,
        audit_apply=args.audit_apply,
        audit_delete_junk=args.audit_delete_junk,
        theme=args.theme,
        offline_strict=args.offline_strict,
        katex_dir=Path(args.katex_dir) if args.katex_dir else None,
        auto_install_katex=not args.no_auto_katex,
        build_index=args.build_index,
        fail_fast=args.fail_fast,
        dry_run=args.dry_run,
        no_resume=args.no_resume,
        state_dir=Path(args.state_dir) if args.state_dir else None,
        json_report=Path(args.json_report) if args.json_report else None,
        config=cfg,
        config_file=Path(args.config_file) if args.config_file else None,
    )
    res = run_book_pipeline(opts)
    res.render(_cli_pkg.get_console())
    return 0 if res.ok else 1


def cmd_book_publish(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    opts = PublishOptions(
        work_dir=Path(args.work_dir),
        vault_book_dir=Path(args.vault_book_dir),
        theme=args.theme,
        offline_strict=args.offline_strict,
        dry_run=args.dry_run,
        skip_verify=args.skip_verify,
        katex_dir=Path(args.katex_dir) if getattr(args, "katex_dir", None) else None,
        auto_install_katex=not getattr(args, "no_auto_katex", False),
        json_report=Path(args.json_report) if args.json_report else None,
        config=cfg,
        config_file=Path(args.config_file) if getattr(args, "config_file", None) else None,
    )
    res = publish_book(opts)
    res.render(_cli_pkg.get_console())
    for err in res.errors:
        log_error(err)
    return 0 if res.ok else 1
