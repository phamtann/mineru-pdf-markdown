"""Stages 2–4 & Orchestrator CLI handlers: translate, clean, fix, polish, audit-images, rename, verify-*, build-html, process, pipeline."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from rich.markup import escape as rich_escape
from rich.table import Table

from mineru_md.html import HtmlBuildOptions, build_html
from mineru_md.logging_utils import (
    log_error,
    log_info,
    log_success,
    log_warn,
    nfc_path,
    write_json_report,
)
from mineru_md.pipeline import (
    PipelineOptions,
    build_katex_renderer,
    ensure_images_available,
    lang_suffix,
    resolve_checkpoint_path,
    run_pipeline,
)
from mineru_md.polish import (
    FrontmatterOptions,
    ImageAuditOptions,
    LLMPolishOptions,
    PolishOptions,
    audit_images,
    build_audit_contact_sheet,
    clean_before_toc,
    llm_fix_markdown,
    llm_polish_markdown,
    polish_markdown,
    safe_rename_with_backlinks,
)
from mineru_md.translate import (
    TranslateOptions,
    estimate_translation,
    translate_markdown,
)
from mineru_md.verify import verify_html, verify_markdown

from .common import build_llm_client_from_args, parse_csv_list, resolve_llm_args


def cmd_translate(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    in_path = nfc_path(args.input).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {in_path}")

    provider, api_key, base_url, model = resolve_llm_args(args, cfg)
    eff_target_lang = args.target_lang or cfg.llm.target_lang or "Vietnamese"
    eff_glossary_raw = args.glossary or cfg.llm.glossary
    lang_code = lang_suffix(eff_target_lang)
    out_path = (
        nfc_path(args.output).expanduser().resolve()
        if args.output
        else in_path.parent / f"{in_path.stem}.{lang_code}.md"
    )
    ckpt_path = resolve_checkpoint_path(out_path, "translate")

    t_opts = TranslateOptions(
        target_lang=eff_target_lang,
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=args.temperature if args.temperature is not None else cfg.llm.temperature,
        max_tokens=args.max_tokens if args.max_tokens is not None else cfg.llm.max_tokens,
        thinking_level=args.thinking_level or cfg.resolve_thinking_level(provider),
        max_chars=args.max_chars or cfg.llm.max_chars,
        workers=args.workers if args.workers is not None else cfg.resolve_llm_workers(provider),
        rpm=args.rpm if args.rpm is not None else cfg.llm.rpm,
        domain=args.domain,
        glossary_path=nfc_path(eff_glossary_raw).expanduser().resolve() if eff_glossary_raw else None,
        checkpoint_path=ckpt_path,
        no_resume=args.no_resume,
        keep_checkpoint=args.keep_checkpoint,
        dry_run=args.dry_run,
        max_cost_usd=getattr(args, "max_cost_usd", None),
    )
    text = in_path.read_text(encoding="utf-8")

    if args.dry_run:
        est = estimate_translation(text, t_opts)
        console = _cli_pkg.get_console()
        table = Table(title="Translation Dry-Run Estimate")
        table.add_column("Metric", style="bold cyan")
        table.add_column("Value")
        table.add_row("Input", rich_escape(str(in_path)))
        table.add_row("Planned Output", rich_escape(str(out_path)))
        table.add_row("Provider / Model", rich_escape(f"{est.provider} / {est.model}"))
        table.add_row("Target Language", rich_escape(est.target_lang))
        table.add_row(
            "Chunks (total / cached / pending)",
            f"{est.chunk_count} / {est.cached_chunks} / {est.pending_chunks}",
        )
        table.add_row("Characters", f"{est.total_chars:,}")
        table.add_row(
            "Estimated Tokens (in / out)",
            f"{est.estimated_input_tokens:,} / {est.estimated_output_tokens:,}",
        )
        table.add_row("Estimated Cost (USD)", f"${est.estimated_cost_usd:.4f}")
        table.add_row("Workers / Est. Time", f"{est.workers} / ~{est.estimated_seconds:.1f}s")
        table.add_row("Glossary Fingerprint", est.glossary_fingerprint)
        console.print(table)
        if args.json_report:
            write_json_report(args.json_report, asdict(est))
        return 0

    res = translate_markdown(text, t_opts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(res.text, encoding="utf-8")
    for w in res.warnings:
        log_warn(w)
    if res.incomplete_chunks > 0:
        log_error(
            f"Translation completed with {res.incomplete_chunks} incomplete/truncated chunk(s) -> {out_path} "
            "(re-run without --no-resume to retry incomplete chunks)"
        )
    else:
        log_success(
            f"Translated {in_path.name} -> {out_path} "
            f"[{res.provider}/{res.model}, chunks={res.chunk_count}, cached={res.cached_chunks}, "
            f"cost~${res.estimated_cost_usd:.4f}, {res.elapsed_seconds:.1f}s]"
        )
    if args.json_report:
        payload = asdict(res)
        payload.pop("text", None)
        payload["output_path"] = str(out_path)
        write_json_report(args.json_report, payload)
    return 1 if res.incomplete_chunks > 0 else 0


def cmd_clean(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    in_path = nfc_path(args.input).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {in_path}")
    out_path = (
        nfc_path(args.output).expanduser().resolve()
        if args.output
        else in_path.parent / f"{in_path.stem}.cleaned.md"
    )
    client = None if args.no_llm else build_llm_client_from_args(args, cfg)
    try:
        text = in_path.read_text(encoding="utf-8")
        res = clean_before_toc(
            client,
            text,
            head_chars=args.head_chars,
            wrap_frontmatter_callout=args.wrap_callout,
            callout_title=args.callout_title,
        )
    finally:
        if client is not None:
            client.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(res.text, encoding="utf-8")
    mode = "wrapped in callout" if res.wrapped_callout else f"trimmed {res.removed_chars} char(s)"
    log_success(f"Cleaned {in_path.name} ({mode}, marker={res.marker!r}) -> {out_path}")
    return 0


def cmd_fix(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    in_path = nfc_path(args.input).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {in_path}")
    out_path = (
        nfc_path(args.output).expanduser().resolve()
        if args.output
        else in_path.parent / f"{in_path.stem}.fixed.md"
    )
    ckpt = resolve_checkpoint_path(out_path, "fix")
    if args.no_resume and ckpt.is_file():
        ckpt.unlink(missing_ok=True)
    client = build_llm_client_from_args(args, cfg)
    try:
        text = in_path.read_text(encoding="utf-8")
        res = llm_fix_markdown(
            client,
            text,
            max_chars=args.max_chars or 10000,
            checkpoint_path=ckpt,
            keep_checkpoint=getattr(args, "keep_checkpoint", False),
            workers=args.workers if getattr(args, "workers", None) is not None else 1,
            max_cost_usd=getattr(args, "max_cost_usd", None),
        )
    finally:
        client.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(res.text, encoding="utf-8")
    for w in res.warnings:
        log_warn(w)
    if res.chunks_rejected > 0:
        log_error(
            f"Fix finished with {res.chunks_rejected} rejected chunk(s) -> {out_path} "
            f"[chunks={res.chunks_total}, accepted={res.chunks_accepted}, rejected={res.chunks_rejected}]"
        )
    else:
        log_success(
            f"Fixed {in_path.name} -> {out_path} "
            f"[chunks={res.chunks_total}, accepted={res.chunks_accepted}, rejected={res.chunks_rejected}]"
        )
    if args.json_report:
        write_json_report(
            args.json_report,
            {
                "input_path": str(in_path),
                "output_path": str(out_path),
                "chunks_total": res.chunks_total,
                "chunks_accepted": res.chunks_accepted,
                "chunks_rejected": res.chunks_rejected,
                "chunks_cached": res.chunks_cached,
                "estimated_cost_usd": res.estimated_cost_usd,
                "warnings": res.warnings,
            },
        )
    return 1 if res.chunks_rejected > 0 else 0


def cmd_polish(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    in_path = nfc_path(args.input).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {in_path}")
    out_path = (
        nfc_path(args.output).expanduser().resolve()
        if args.output
        else in_path.parent / f"{in_path.stem}.polished.md"
    )

    fm_opts = FrontmatterOptions(
        title=args.title,
        book=args.book,
        authors=parse_csv_list(args.authors),
        chapter=args.chapter,
        source_pages=args.source_pages,
        tags=parse_csv_list(args.tags),
        source_stem=in_path.stem,
    )
    p_opts = PolishOptions(
        base_dir=in_path.parent,
        frontmatter=fm_opts,
        inject_frontmatter=not args.no_frontmatter,
        grid_4_layout=args.grid_4,
    )
    src_text = in_path.read_text(encoding="utf-8")
    p_res = polish_markdown(src_text, p_opts)
    final_text = p_res.text
    report_data: Dict[str, Any] = p_res.to_dict()
    llm_rejected = 0

    if args.llm:
        client = build_llm_client_from_args(args, cfg)
        ckpt = resolve_checkpoint_path(out_path, "llm_polish")
        if args.no_resume and ckpt.is_file():
            ckpt.unlink(missing_ok=True)
        try:
            lp_res = llm_polish_markdown(
                client,
                final_text,
                LLMPolishOptions(
                    target_lang=args.target_lang or cfg.llm.target_lang or "Vietnamese",
                    max_chars=args.max_chars or 12000,
                    checkpoint_path=ckpt,
                    keep_checkpoint=getattr(args, "keep_checkpoint", False),
                    workers=args.workers if getattr(args, "workers", None) is not None else 1,
                    max_cost_usd=getattr(args, "max_cost_usd", None),
                ),
            )
        finally:
            client.close()
        final_text = lp_res.text
        llm_rejected = lp_res.chunks_rejected
        report_data["llm_polish"] = {
            "chunks_total": lp_res.chunks_total,
            "chunks_accepted": lp_res.chunks_accepted,
            "chunks_rejected": lp_res.chunks_rejected,
            "chunks_cached": lp_res.chunks_cached,
            "estimated_cost_usd": lp_res.estimated_cost_usd,
            "warnings": lp_res.warnings,
        }
        for w in lp_res.warnings:
            log_warn(w)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(final_text, encoding="utf-8")

    for w in p_res.warnings:
        log_warn(w)
    total_ops = sum(v for v in p_res.stats.values() if isinstance(v, int))
    if llm_rejected > 0:
        log_error(
            f"Polished {in_path.name} -> {out_path} with {llm_rejected} LLM-polish rejected chunk(s)"
        )
    else:
        log_success(
            f"Polished {in_path.name} -> {out_path} "
            f"[{total_ops} deterministic fix(es), {len(p_res.floating_figures)} floating-fig alert(s)]"
        )
    if args.json_report:
        report_data["input_path"] = str(in_path)
        report_data["output_path"] = str(out_path)
        write_json_report(args.json_report, report_data)
    return 1 if llm_rejected > 0 else 0


def cmd_audit_images(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    md_path = nfc_path(args.md_path).expanduser().resolve()
    if not md_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")
    vault_root = nfc_path(args.vault_root).expanduser().resolve() if args.vault_root else None
    opts = ImageAuditOptions(
        vault_root=vault_root,
        apply=args.apply,
        delete_junk=args.delete_junk,
    )
    rep = audit_images(md_path, opts)
    console = _cli_pkg.get_console()
    table = Table(title=rich_escape(f"Image Audit — {md_path.name}"))
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    table.add_row("Total image refs", str(rep.total_refs))
    table.add_row("Unique images", str(rep.unique_images))
    table.add_row("Missing images", str(rep.missing_count))
    table.add_row("Junk candidates", str(len(rep.junk_candidates)))
    table.add_row("Duplicates / near-dups", str(len(rep.duplicates)))
    table.add_row("Unreferenced in images/", str(len(rep.unreferenced_files)))
    table.add_row("Protected by other chapters", str(len(rep.protected_files)))
    table.add_row("Deleted files", str(len(rep.deleted_files)))
    console.print(table)
    for w in rep.warnings:
        log_warn(w)

    flagged_only = bool(getattr(args, "flagged_only", False))
    sheet_written: Path | None = None
    if getattr(args, "contact_sheet", None):
        sheet_dest = nfc_path(args.contact_sheet).expanduser().resolve()
        sheet_written = build_audit_contact_sheet(
            rep,
            sheet_dest,
            flagged_only=flagged_only,
        )
        if sheet_written is not None:
            log_success(f"Contact sheet written -> {sheet_written}")
        else:
            scope = "flagged" if flagged_only else "audited"
            log_info(f"No {scope} images matched; skipped contact sheet creation.")

    if args.json_report:
        payload = rep.to_dict(flagged_only=flagged_only)
        if sheet_written is not None:
            payload["contact_sheet_path"] = str(sheet_written)
        write_json_report(args.json_report, payload)
    return 0


def cmd_rename(args: argparse.Namespace) -> int:
    md_path = nfc_path(args.md_path).expanduser().resolve()
    if not md_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")
    vault_root = nfc_path(args.vault_root).expanduser().resolve() if args.vault_root else None
    rep = safe_rename_with_backlinks(
        md_path=md_path,
        new_name=args.new_name,
        vault_root=vault_root,
        dry_run=not args.apply,
    )
    mode = "APPLIED" if rep.applied else "DRY-RUN (pass --apply to execute)"
    log_info(f"Rename [{mode}]: {rep.old_path.name} -> {rep.new_path.name}")
    log_info(
        f"Backlinks affected: {rep.backlink_count} across {len(rep.updated_files)} file(s)"
        + (f" | SHA-256 verified: {rep.sha256_verified}" if rep.applied else "")
    )
    for w in rep.warnings:
        log_warn(w)
    if args.json_report:
        write_json_report(args.json_report, rep.to_dict())
    return 0


def cmd_verify_md(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    md_path = nfc_path(args.md_path).expanduser().resolve()
    source_path = nfc_path(args.source).expanduser().resolve() if args.source else None
    vault_root = nfc_path(args.vault_root).expanduser().resolve() if args.vault_root else None
    report = verify_markdown(md_path, source_path=source_path, vault_root=vault_root)
    _cli_pkg._render_gate_report(f"Markdown Quality Gate — {md_path.name}", report)
    if args.json_report:
        write_json_report(args.json_report, report.to_dict())
    return 0 if report.passed else 1


def cmd_build_html(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    md_path = nfc_path(args.md_path).expanduser().resolve()
    if not md_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")
    out_path = nfc_path(args.output).expanduser().resolve() if args.output else None
    katex_dir = (
        nfc_path(args.katex_dir).expanduser().resolve()
        if args.katex_dir
        else (Path(cfg.html.katex_dir) if cfg.html.katex_dir else None)
    )
    eff_theme = args.theme or cfg.html.theme_default or "dark"
    auto_install = not args.no_auto_katex
    renderer = build_katex_renderer(cfg, katex_dir, auto_install)
    opts = HtmlBuildOptions(
        theme_default=eff_theme,  # type: ignore[arg-type]
        offline_strict=args.offline_strict or cfg.html.offline_strict,
        auto_install_katex=auto_install,
        katex_dir=katex_dir,
        renderer=renderer,
    )
    res = build_html(md_path, out_path, opts)
    for w in res.warnings:
        log_warn(w)
    log_success(
        f"Built offline MathML HTML -> {res.output_path} "
        f"[headings={res.headings_count}, math={res.math_inline_count}+{res.math_display_count}, "
        f"figs={res.figures_count}, tables={res.tables_count}]"
    )
    if args.json_report:
        write_json_report(args.json_report, res.to_dict())
    return 0


def cmd_verify_html(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    html_path = nfc_path(args.html_path).expanduser().resolve()
    md_path = nfc_path(args.md).expanduser().resolve() if args.md else None
    report = verify_html(
        html_path,
        md_path=md_path,
        offline_strict=bool(getattr(args, "offline_strict", False)),
    )
    _cli_pkg._render_gate_report(f"HTML Quality & Parity Gate — {html_path.name}", report)
    if args.json_report:
        write_json_report(args.json_report, report.to_dict())
    return 0 if report.passed else 1


def cmd_process(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    in_path = nfc_path(args.input).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {in_path}")
    out_path = (
        nfc_path(args.output).expanduser().resolve()
        if args.output
        else in_path.parent / f"{in_path.stem}.processed.md"
    )
    text = in_path.read_text(encoding="utf-8")
    summary: Dict[str, Any] = {"input_path": str(in_path), "output_path": str(out_path), "steps": {}}

    need_llm = (not args.no_clean) or (not args.no_fix) or (not args.no_translate)
    client = build_llm_client_from_args(args, cfg) if need_llm else None
    has_incomplete = False

    try:
        if not args.no_clean:
            c_res = clean_before_toc(
                client,
                text,
                head_chars=args.head_chars,
                wrap_frontmatter_callout=args.wrap_callout,
            )
            text = c_res.text
            summary["steps"]["clean"] = {
                "marker": c_res.marker,
                "removed_chars": c_res.removed_chars,
                "wrapped_callout": c_res.wrapped_callout,
            }
            log_info(f"[clean] marker={c_res.marker!r}, removed_chars={c_res.removed_chars}")

        if not args.no_fix:
            fix_ckpt = resolve_checkpoint_path(out_path, "fix")
            if args.no_resume and fix_ckpt.is_file():
                fix_ckpt.unlink(missing_ok=True)
            f_res = llm_fix_markdown(
                client,
                text,
                max_chars=args.max_chars or 10000,
                checkpoint_path=fix_ckpt,
                keep_checkpoint=getattr(args, "keep_checkpoint", False),
                workers=args.workers if getattr(args, "workers", None) is not None else 1,
                max_cost_usd=getattr(args, "max_cost_usd", None),
            )
            text = f_res.text
            if f_res.chunks_rejected > 0:
                has_incomplete = True
            summary["steps"]["fix"] = {
                "chunks_total": f_res.chunks_total,
                "chunks_accepted": f_res.chunks_accepted,
                "chunks_rejected": f_res.chunks_rejected,
            }
            log_info(f"[fix] chunks={f_res.chunks_total}, accepted={f_res.chunks_accepted}")

        if not args.no_translate:
            provider, api_key, base_url, model = resolve_llm_args(args, cfg)
            eff_target_lang = args.target_lang or cfg.llm.target_lang or "Vietnamese"
            eff_glossary_raw = args.glossary or cfg.llm.glossary
            tr_ckpt = resolve_checkpoint_path(out_path, "translate")
            t_opts = TranslateOptions(
                target_lang=eff_target_lang,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=args.temperature if args.temperature is not None else cfg.llm.temperature,
                max_tokens=args.max_tokens if args.max_tokens is not None else cfg.llm.max_tokens,
                thinking_level=args.thinking_level or cfg.resolve_thinking_level(provider),
                max_chars=args.max_chars or cfg.llm.max_chars,
                workers=args.workers if args.workers is not None else cfg.resolve_llm_workers(provider),
                rpm=args.rpm if args.rpm is not None else cfg.llm.rpm,
                domain=args.domain,
                glossary_path=nfc_path(eff_glossary_raw).expanduser().resolve() if eff_glossary_raw else None,
                checkpoint_path=tr_ckpt,
                no_resume=args.no_resume,
                keep_checkpoint=args.keep_checkpoint,
                max_cost_usd=getattr(args, "max_cost_usd", None),
            )
            t_res = translate_markdown(text, t_opts, llm_client=client)
            text = t_res.text
            if t_res.incomplete_chunks > 0:
                has_incomplete = True
            summary["steps"]["translate"] = {
                "provider": t_res.provider,
                "model": t_res.model,
                "chunk_count": t_res.chunk_count,
                "incomplete_chunks": t_res.incomplete_chunks,
                "estimated_cost_usd": t_res.estimated_cost_usd,
            }
            log_info(
                f"[translate] {t_res.chunk_count} chunk(s) via {t_res.provider}/{t_res.model} "
                f"(~${t_res.estimated_cost_usd:.4f})"
            )
    finally:
        if client is not None:
            client.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_images_available(in_path, out_path.parent)

    if args.polish:
        polish_base = out_path.parent if (out_path.parent / "images").is_dir() else in_path.parent
        p_res = polish_markdown(
            text,
            PolishOptions(
                base_dir=polish_base,
                frontmatter=FrontmatterOptions(source_stem=in_path.stem),
            ),
        )
        text = p_res.text
        summary["steps"]["polish"] = p_res.stats
        log_info(f"[polish] {sum(v for v in p_res.stats.values() if isinstance(v, int))} transform(s)")

    out_path.write_text(text, encoding="utf-8")
    log_success(f"Processed {in_path.name} -> {out_path}")

    if args.build_html:
        katex_dir = Path(cfg.html.katex_dir) if cfg.html.katex_dir else None
        eff_theme = args.theme or cfg.html.theme_default or "dark"
        eff_strict = args.offline_strict or cfg.html.offline_strict
        renderer = build_katex_renderer(cfg, katex_dir, True)
        h_res = build_html(
            out_path,
            out_path.with_suffix(".html"),
            HtmlBuildOptions(
                theme_default=eff_theme,  # type: ignore[arg-type]
                offline_strict=eff_strict,
                katex_dir=katex_dir,
                renderer=renderer,
            ),
        )
        summary["steps"]["build_html"] = h_res.to_dict()
        log_success(f"Built HTML -> {h_res.output_path}")

    if args.json_report:
        write_json_report(args.json_report, summary)
    return 1 if has_incomplete else 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    provider, api_key, base_url, model = resolve_llm_args(args, cfg)

    opts = PipelineOptions(
        input_path=Path(args.input) if args.input else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
        skip_stages=list(args.skip_stages or []),
        from_colab_zip=Path(args.from_colab_zip) if args.from_colab_zip else None,
        # Stage 1
        backend=args.backend,
        pages_per_split=args.pages_per_split,
        pages=args.pages,
        by_chapters=args.by_chapters,
        merge=args.merge,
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
        colab_remote=args.colab_remote,
        colab_gpu=args.gpu,
        colab_fallback_gpu=args.fallback_gpu,
        colab_provision_retry_interval=args.provision_retry_interval,
        colab_provision_max_wait=getattr(args, "provision_max_wait", 0),
        colab_tier=args.tier,
        colab_session=args.colab_session,
        colab_keep_session=args.keep_session,
        modal_app=args.modal_app,
        modal_function=getattr(args, "modal_function", None),
        modal_tier=args.tier,
        modal_max_parallel=args.modal_max_parallel,
        modal_profile=getattr(args, "modal_profile", None),
        # Stage 2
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
        # Stage 3
        title=args.title,
        book=args.book,
        authors=parse_csv_list(args.authors),
        chapter=args.chapter,
        source_pages=args.source_pages,
        tags=parse_csv_list(args.tags),
        grid_4_layout=args.grid_4,
        inject_frontmatter=not args.no_frontmatter,
        llm_polish=args.llm_polish,
        vault_root=Path(args.vault_root) if args.vault_root else None,
        audit_apply=args.audit_apply,
        audit_delete_junk=args.audit_delete_junk,
        source_md=Path(args.source) if args.source else None,
        # Stage 4
        theme=args.theme,
        offline_strict=args.offline_strict,
        katex_dir=Path(args.katex_dir) if args.katex_dir else None,
        auto_install_katex=not args.no_auto_katex,
        # Control
        fail_fast=args.fail_fast,
        dry_run=args.dry_run,
        no_resume=args.no_resume,
        state_dir=Path(args.state_dir) if args.state_dir else None,
        json_report=Path(args.json_report) if args.json_report else None,
        config=cfg,
        config_file=Path(args.config_file) if args.config_file else None,
    )
    res = run_pipeline(opts)
    res.render(_cli_pkg.get_console())
    return 0 if res.ok else 1
