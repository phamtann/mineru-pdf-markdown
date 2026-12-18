"""Stage 1 CLI handlers: ``convert``, ``split``, ``merge``, ``colab *``, ``modal *``."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from typing import Any, Dict, Tuple

from rich.markup import escape as rich_escape
from rich.table import Table

from mineru_md.extract import (
    DEFAULT_MODAL_WORKER_PATH,
    ColabRunOptions,
    ConsolidateOptions,
    ExtractOptions,
    ModalRunnerError,
    ModalRunOptions,
    create_backend,
    generate_colab_notebook,
    ingest_colab_output,
    merge_pdf,
    resolve_backend_spec,
    split_pdf,
)
from mineru_md.extract.pdf_ops import crop_pdf_region
from mineru_md.logging_utils import (
    log_error,
    log_info,
    log_success,
    log_warn,
    nfc_path,
    write_json_report,
)

from .common import expand_pdf_inputs


def cmd_convert(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    overrides: Dict[str, Any] = {}
    if args.backend:
        overrides["backend"] = args.backend
    if args.api_key:
        overrides["api_key"] = args.api_key
    if args.base_url:
        overrides["base_url"] = args.base_url
    if args.mineru_model:
        overrides["model_version"] = args.mineru_model
    if args.lang:
        overrides["language"] = args.lang
    if args.local_mode:
        overrides["local_mode"] = args.local_mode
    if args.local_url:
        overrides["local_url"] = args.local_url
    if getattr(args, "modal_app", None):
        overrides["modal_app"] = args.modal_app
    if getattr(args, "modal_function", None):
        overrides["modal_function_name"] = args.modal_function
    if getattr(args, "modal_max_parallel", None) is not None:
        overrides["modal_max_parallel"] = args.modal_max_parallel
    if getattr(args, "modal_profile", None):
        overrides["modal_profile"] = args.modal_profile
    cfg = _cli_pkg._load_cfg(args, overrides=overrides)

    pdf_path = nfc_path(args.input).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    out_dir = (
        nfc_path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else pdf_path.parent / f"{pdf_path.stem}_mineru"
    )
    spec = resolve_backend_spec(cfg.mineru.backend)
    backend = create_backend(spec.name, cfg)
    extra: Dict[str, Any] = {}
    if spec.name == "colab" and getattr(args, "remote", False):
        extra.update(
            {
                "remote": True,
                "gpu": getattr(args, "gpu", "L4"),
                "fallback_gpu": getattr(args, "fallback_gpu", None),
                "provision_retry_interval": getattr(args, "provision_retry_interval", 60),
                "provision_max_wait": getattr(args, "provision_max_wait", 0),
                "tier": getattr(args, "tier", None) or args.local_mode or "standard",
                "session_name": getattr(args, "colab_session", None),
                "keep_session": bool(getattr(args, "keep_session", False)),
                "resume": not args.no_resume,
            }
        )
    elif spec.name == "colab":
        extra["gpu"] = getattr(args, "gpu", "L4")
    elif spec.name == "modal":
        eff_profile = (
            getattr(args, "modal_profile", None) or cfg.modal.profile or ""
        ).strip() or None
        use_toml_profile = bool(eff_profile and eff_profile.lower() != "env")
        extra.update(
            {
                "app_name": getattr(args, "modal_app", None) or cfg.modal.app_name,
                "function_name": getattr(args, "modal_function", None) or cfg.modal.function_name,
                "tier": getattr(args, "tier", None)
                or args.local_mode
                or cfg.modal.tier
                or "standard",
                "max_parallel": getattr(args, "modal_max_parallel", None)
                if getattr(args, "modal_max_parallel", None) is not None
                else cfg.modal.max_parallel,
                "resume": not args.no_resume,
                "modal_profile": eff_profile,
                "token_id": None if use_toml_profile else (cfg.modal.token_id or None),
                "token_secret": None if use_toml_profile else (cfg.modal.token_secret or None),
            }
        )

    is_colab_remote = spec.name == "colab" and getattr(args, "remote", False)
    is_modal = spec.name == "modal"
    eff_pages = (
        args.pages_per_split
        if args.pages_per_split is not None
        else (
            spec.default_pages_per_split
            if is_colab_remote
            else (cfg.modal.pages_per_split if is_modal else cfg.mineru.pages_per_split)
        )
    )
    opts = ExtractOptions(
        pages_per_split=eff_pages,
        pages=args.pages,
        by_chapters=args.by_chapters,
        merge=args.merge,
        model_version=args.mineru_model or cfg.mineru.model_version,
        language=args.lang or cfg.mineru.language,
        ocr=True if args.ocr else cfg.mineru.ocr,
        enable_formula=False if args.no_formula else cfg.mineru.enable_formula,
        enable_table=False if args.no_table else cfg.mineru.enable_table,
        timeout=args.timeout or (600 if is_colab_remote else cfg.mineru.timeout),
        poll_interval=args.poll_interval or cfg.mineru.poll_interval,
        max_workers=args.workers or cfg.mineru.max_workers,
        resume=not args.no_resume,
        keep_temp=args.keep_temp,
        legacy_img_names=args.legacy_img_names,
        local_mode=args.local_mode or cfg.mineru.local_mode,
        local_url=args.local_url or cfg.mineru.local_url,
        password=args.password,
        extra=extra,
    )
    res = backend.extract(pdf_path, out_dir, opts)
    for w in res.warnings:
        log_warn(w)
    primary = res.merged_markdown or (res.markdown_files[0] if res.markdown_files else res.output_dir)
    log_success(
        f"Converted {pdf_path.name} ({res.total_pages} pages, backend={res.backend}) -> {primary} "
        f"[images={res.images_total}, dedup={res.images_deduplicated}]"
    )
    if args.json_report:
        write_json_report(args.json_report, asdict(res))
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    pdf_path = nfc_path(args.input).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    out_dir = nfc_path(args.output_dir).expanduser().resolve() if args.output_dir else None
    parts, total_pages = split_pdf(
        pdf_path,
        pages_per_split=args.pages_per_split,
        out_dir=out_dir,
        pages=args.pages,
        by_chapters=args.by_chapters,
        password=args.password,
    )
    log_success(f"Split {pdf_path.name} ({total_pages} pages) into {len(parts)} part(s):")
    for p in parts:
        log_info(f"  - {p}")
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    inputs = [nfc_path(p).expanduser().resolve() for p in args.inputs]
    output = nfc_path(args.output).expanduser().resolve()
    total_pages = merge_pdf(inputs, output, password=args.password)
    log_success(f"Merged {len(inputs)} PDF(s) ({total_pages} pages) -> {output}")
    return 0


def _parse_bbox_arg(raw: Any) -> Tuple[float, float, float, float]:
    if isinstance(raw, (list, tuple)):
        tokens = list(raw)
    elif isinstance(raw, str):
        tokens = [tok for tok in re.split(r"[\s,]+", raw.strip()) if tok]
    else:
        raise ValueError(f"Unsupported bbox format: {raw!r}")
    if len(tokens) != 4:
        raise ValueError(
            f"bbox must contain 4 numbers (x0,y0,x1,y1), got {len(tokens)}: {raw!r}"
        )
    try:
        x0, y0, x1, y1 = (float(t) for t in tokens)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric coordinate in bbox {raw!r}") from exc
    return (x0, y0, x1, y1)


def cmd_crop_pdf(args: argparse.Namespace) -> int:
    raw_pdf = getattr(args, "pdf", None) or getattr(args, "input", None)
    if not raw_pdf:
        raise ValueError("Input PDF path is required for crop-pdf.")
    pdf_path = nfc_path(raw_pdf).expanduser().resolve()
    output = nfc_path(args.output).expanduser().resolve()
    page = int(args.page)
    bbox = _parse_bbox_arg(args.bbox)
    dpi = int(getattr(args, "dpi", 250) or 250)
    normalized = bool(getattr(args, "normalized", False))

    out_path = crop_pdf_region(
        pdf_path,
        page,
        bbox,
        output,
        dpi=dpi,
        normalized=normalized,
    )
    log_success(f"Cropped {pdf_path.name} page {page} (dpi={dpi}) -> {out_path}")
    if getattr(args, "json_report", None):
        write_json_report(
            args.json_report,
            {
                "pdf_path": str(pdf_path),
                "page": page,
                "bbox": list(bbox),
                "dpi": dpi,
                "normalized": normalized,
                "output_path": str(out_path),
            },
        )
    return 0


def cmd_colab_generate(args: argparse.Namespace) -> int:
    out_path = nfc_path(args.output).expanduser().resolve()
    generated = generate_colab_notebook(
        output_path=out_path,
        gpu=args.gpu,
        tier=args.tier,
        drive_input_dir=args.drive_input,
        drive_output_dir=args.drive_output,
        language=args.lang,
        pages_per_split=args.pages_per_split,
    )
    log_success(f"Generated Colab notebook ({args.gpu} / {args.tier}) -> {generated}")
    return 0


def cmd_colab_ingest(args: argparse.Namespace) -> int:
    source = nfc_path(args.source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Colab output source not found: {source}")
    out_dir = (
        nfc_path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else source.parent / f"{source.stem}_mineru"
    )
    opts = ConsolidateOptions(merge=args.merge, legacy_img_names=args.legacy_img_names)
    res = ingest_colab_output(source, out_dir, opts=opts)
    primary = res.merged_markdown or (res.markdown_files[0] if res.markdown_files else res.output_dir)
    log_success(
        f"Ingested Colab output ({res.parts_count} part(s), {res.images_unique} unique image(s), "
        f"{res.images_deduplicated} dedup) -> {primary}"
    )
    if args.json_report:
        write_json_report(args.json_report, asdict(res))
    return 0


def cmd_colab_run(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    pdf_paths = expand_pdf_inputs(args.inputs)
    out_dir = nfc_path(args.output_dir).expanduser().resolve()
    opts = ColabRunOptions(
        gpu=args.gpu,
        fallback_gpu=args.fallback_gpu,
        provision_retry_interval=args.provision_retry_interval,
        provision_max_wait=getattr(args, "provision_max_wait", 0),
        tier=args.tier,
        language=args.lang,
        session_name=args.session_name,
        keep_session=args.keep_session,
        pages_per_split=args.pages_per_split,
        merge=args.merge,
        legacy_img_names=args.legacy_img_names,
        timeout_per_part=args.timeout,
        resume=not getattr(args, "no_resume", False),
        password=getattr(args, "password", None),
    )

    def _progress(idx: int, total: int, msg: str) -> None:
        log_info(f"[colab {idx}/{total}] {msg}")

    res = _cli_pkg.run_mineru_on_colab(pdf_paths, out_dir, opts=opts, progress_cb=_progress)
    for w in res.warnings:
        log_warn(w)

    console = _cli_pkg.get_console()
    table = Table(title=rich_escape(f"Colab GPU Run — {res.session_name} ({res.gpu} / {res.tier})"))
    table.add_column("PDF", style="bold cyan")
    table.add_column("Output Markdown")
    table.add_column("Images", justify="right", no_wrap=True)
    table.add_column("Dedup", justify="right", no_wrap=True)
    for pdf_p, con_res in res.items:
        md = con_res.merged_markdown or (
            con_res.markdown_files[0] if con_res.markdown_files else con_res.output_dir
        )
        table.add_row(
            rich_escape(pdf_p.name),
            rich_escape(str(md)),
            str(con_res.images_unique),
            str(con_res.images_deduplicated),
        )
    console.print(table)
    stopped_msg = "session stopped" if res.session_stopped else "session kept alive (--keep-session)"
    log_success(
        f"Colab run finished ({len(res.items)} PDF(s), {res.elapsed_seconds:.1f}s, {stopped_msg}) -> {out_dir}"
    )
    if args.json_report:
        payload = {
            "session_name": res.session_name,
            "gpu": res.gpu,
            "tier": res.tier,
            "session_stopped": res.session_stopped,
            "elapsed_seconds": round(res.elapsed_seconds, 3),
            "warnings": list(res.warnings),
            "items": [
                {
                    "pdf_path": str(pdf_p),
                    "output_dir": str(con_res.output_dir),
                    "merged_markdown": str(con_res.merged_markdown) if con_res.merged_markdown else None,
                    "markdown_files": [str(m) for m in con_res.markdown_files],
                    "images_unique": con_res.images_unique,
                    "images_deduplicated": con_res.images_deduplicated,
                }
                for pdf_p, con_res in res.items
            ],
        }
        write_json_report(args.json_report, payload)
    return 0


def cmd_colab_status(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    st = _cli_pkg.check_colab_auth()
    console = _cli_pkg.get_console()
    table = Table(title="Google Colab CLI Status")
    table.add_column("Field", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Installed", "[green]YES[/green]" if st.installed else "[red]NO[/red]")
    table.add_row("Binary", rich_escape(str(st.binary_path)) if st.binary_path else "-")
    table.add_row("Authenticated", "[green]YES[/green]" if st.logged_in else "[yellow]NO[/yellow]")
    table.add_row("Balance (CU)", f"{st.balance_cu:.2f} CU" if st.balance_cu is not None else "-")
    table.add_row("Usage Rate", f"{st.usage_rate:.2f}/hr" if st.usage_rate is not None else "-")
    table.add_row("Active VMs", str(st.active_assignments) if st.active_assignments is not None else "-")
    if st.raw_message and not st.logged_in:
        table.add_row("Details", rich_escape(st.raw_message))
    console.print(table)
    if args.json_report:
        write_json_report(
            args.json_report,
            {
                "installed": st.installed,
                "binary_path": str(st.binary_path) if st.binary_path else None,
                "logged_in": st.logged_in,
                "balance_cu": st.balance_cu,
                "usage_rate": st.usage_rate,
                "active_assignments": st.active_assignments,
                "raw_message": st.raw_message,
            },
        )
    return 0 if (st.installed and st.logged_in) else 1


def cmd_modal_status(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    overrides: Dict[str, Any] = {}
    if getattr(args, "modal_profile", None):
        overrides["modal_profile"] = args.modal_profile
    cfg = _cli_pkg._load_cfg(args, overrides=overrides or None)
    app_name = args.modal_app or cfg.modal.app_name
    function_name = getattr(args, "modal_function", None) or cfg.modal.function_name
    eff_profile = (
        getattr(args, "modal_profile", None) or cfg.modal.profile or ""
    ).strip() or None
    use_toml_profile = bool(eff_profile and eff_profile.lower() != "env")
    st = _cli_pkg.check_modal_status(
        token_id=None if use_toml_profile else (cfg.modal.token_id or None),
        token_secret=None if use_toml_profile else (cfg.modal.token_secret or None),
        app_name=app_name,
        function_name=function_name,
        check_deployed=bool(args.check_deployed),
        profile=eff_profile,
    )
    auth_ok = bool(st.has_token_id and st.has_token_secret)
    available_profiles = list(getattr(st, "available_profiles", []) or [])
    active_profile = getattr(st, "profile", None)
    payload: Dict[str, Any] = {
        "sdk_installed": bool(st.sdk_installed),
        "sdk_version": st.sdk_version,
        "auth_source": st.auth_source,
        "profile": active_profile,
        "available_profiles": available_profiles,
        "has_token_id": bool(st.has_token_id),
        "has_token_secret": bool(st.has_token_secret),
        "authenticated": auth_ok,
        "app_name": app_name,
        "function_name": function_name,
        "deployed": getattr(st, "deployed", None),
        "detail": getattr(st, "detail", ""),
    }

    if args.json_stdout:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        console = _cli_pkg.get_console()
        table = Table(title="Modal Serverless L4 Status")
        table.add_column("Field", style="bold cyan", no_wrap=True)
        table.add_column("Value")
        table.add_row(
            "SDK Installed",
            f"[green]YES[/green] ({rich_escape(st.sdk_version or 'installed')})"
            if st.sdk_installed
            else "[red]NO[/red] (run: uv sync --extra modal)",
        )
        table.add_row(
            "Auth Configured",
            f"[green]YES[/green] ({rich_escape(st.auth_source)})"
            if auth_ok
            else "[yellow]NO[/yellow] (set MODAL_TOKEN_ID/MODAL_TOKEN_SECRET in .env or --profile <name>)",
        )
        table.add_row(
            "Active Profile",
            rich_escape(str(active_profile)) if active_profile else "-",
        )
        table.add_row(
            "Available Profiles",
            rich_escape(", ".join(available_profiles)) if available_profiles else "-",
        )
        table.add_row("Token ID Present", "YES" if st.has_token_id else "NO")
        table.add_row("Token Secret Present", "YES" if st.has_token_secret else "NO")
        table.add_row("App / Function", f"{rich_escape(app_name)} :: {rich_escape(function_name)}")
        if args.check_deployed or payload["deployed"] is not None:
            dep_val = payload["deployed"]
            dep_str = (
                "[green]YES[/green]"
                if dep_val is True
                else ("[red]NO[/red]" if dep_val is False else "-")
            )
            table.add_row("Worker Deployed", dep_str)
        if payload["detail"]:
            table.add_row("Details", rich_escape(str(payload["detail"])))
        console.print(table)

    if args.json_report:
        write_json_report(args.json_report, payload)

    ok = bool(st.sdk_installed and auth_ok)
    if args.check_deployed:
        ok = ok and (payload["deployed"] is True)
    return 0 if ok else 1


def cmd_modal_deploy(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    overrides: Dict[str, Any] = {}
    if getattr(args, "modal_profile", None):
        overrides["modal_profile"] = args.modal_profile
    cfg = _cli_pkg._load_cfg(args, overrides=overrides or None)
    eff_profile = (
        getattr(args, "modal_profile", None) or cfg.modal.profile or ""
    ).strip() or None
    use_toml_profile = bool(eff_profile and eff_profile.lower() != "env")
    worker_path = (
        nfc_path(args.worker).expanduser().resolve()
        if args.worker
        else DEFAULT_MODAL_WORKER_PATH
    )
    ok, msg = _cli_pkg.deploy_modal_worker(
        worker_path=worker_path,
        token_id=None if use_toml_profile else (cfg.modal.token_id or None),
        token_secret=None if use_toml_profile else (cfg.modal.token_secret or None),
        timeout=args.timeout,
        profile=eff_profile,
    )
    if ok:
        log_success(f"Deployed Modal worker ({worker_path.name}): {msg}")
        return 0
    log_error(f"Modal deploy failed: {msg}")
    return 1


def cmd_modal_run(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    overrides: Dict[str, Any] = {}
    if getattr(args, "modal_profile", None):
        overrides["modal_profile"] = args.modal_profile
    cfg = _cli_pkg._load_cfg(args, overrides=overrides or None)
    pdf_paths = expand_pdf_inputs(args.inputs)
    out_dir = nfc_path(args.output_dir).expanduser().resolve()
    app_name = args.modal_app or cfg.modal.app_name
    function_name = getattr(args, "modal_function", None) or cfg.modal.function_name
    eff_profile = (
        getattr(args, "modal_profile", None) or cfg.modal.profile or ""
    ).strip() or None
    use_toml_profile = bool(eff_profile and eff_profile.lower() != "env")
    eff_tier = args.tier or cfg.modal.tier or "standard"
    eff_pages_per_split = (
        args.pages_per_split
        if args.pages_per_split is not None
        else cfg.modal.pages_per_split
    )
    eff_max_parallel = (
        args.max_parallel
        if args.max_parallel is not None
        else cfg.modal.max_parallel
    )

    opts = ModalRunOptions(
        app_name=app_name,
        function_name=function_name,
        tier=eff_tier,
        language=args.lang,
        pages_per_split=eff_pages_per_split,
        max_parallel=eff_max_parallel,
        resume=not getattr(args, "no_resume", False),
        merge=args.merge,
        legacy_img_names=args.legacy_img_names,
        flat_output=False,
        profile=eff_profile,
        token_id=None if use_toml_profile else (cfg.modal.token_id or None),
        token_secret=None if use_toml_profile else (cfg.modal.token_secret or None),
        password=getattr(args, "password", None),
    )

    def _progress(idx: int, total: int, msg: str) -> None:
        log_info(f"[modal {idx}/{total}] {msg}")

    partial_error_msg: str | None = None
    try:
        res = _cli_pkg.run_mineru_on_modal(pdf_paths, out_dir, opts=opts, progress_cb=_progress)
    except ModalRunnerError as exc:
        if exc.partial_result is None:
            raise
        res = exc.partial_result
        partial_error_msg = str(exc)
        log_error(partial_error_msg)

    for w in getattr(res, "warnings", []):
        log_warn(w)

    console = _cli_pkg.get_console()
    res_app = getattr(res, "app_name", app_name)
    res_tier = getattr(res, "tier", eff_tier)
    table = Table(title=rich_escape(f"Modal Serverless L4 Run — {res_app} ({res_tier})"))
    table.add_column("PDF", style="bold cyan")
    table.add_column("Output Markdown")
    table.add_column("Images", justify="right", no_wrap=True)
    table.add_column("Dedup", justify="right", no_wrap=True)
    for pdf_p, con_res in res.items:
        md = con_res.merged_markdown or (
            con_res.markdown_files[0] if con_res.markdown_files else con_res.output_dir
        )
        table.add_row(
            rich_escape(pdf_p.name),
            rich_escape(str(md)),
            str(con_res.images_unique),
            str(con_res.images_deduplicated),
        )
    console.print(table)
    elapsed = getattr(res, "elapsed_seconds", 0.0)
    failed_items = getattr(res, "failed_items", None) or getattr(res, "failed", None) or []
    has_failures = bool(failed_items) or (partial_error_msg is not None)
    if has_failures:
        log_warn(
            f"Modal run finished with partial failures ({len(res.items)} ok, {len(failed_items)} failed, "
            f"{elapsed:.1f}s) -> {out_dir}"
        )
    else:
        log_success(
            f"Modal run finished ({len(res.items)} PDF(s), {elapsed:.1f}s) -> {out_dir}"
        )
    if args.json_report:
        if isinstance(failed_items, dict):
            failed_payload: Any = {str(k): str(v) for k, v in failed_items.items()}
        else:
            failed_payload = [
                {"pdf_path": str(item[0]), "error": str(item[1])}
                if isinstance(item, tuple) and len(item) >= 2
                else str(item)
                for item in failed_items
            ]
        payload = {
            "ok": not has_failures,
            "error": partial_error_msg,
            "app_name": res_app,
            "function_name": getattr(res, "function_name", function_name),
            "tier": res_tier,
            "elapsed_seconds": round(elapsed, 3),
            "warnings": list(getattr(res, "warnings", [])),
            "failed_items": failed_payload,
            "items": [
                {
                    "pdf_path": str(pdf_p),
                    "output_dir": str(con_res.output_dir),
                    "merged_markdown": str(con_res.merged_markdown) if con_res.merged_markdown else None,
                    "markdown_files": [str(m) for m in con_res.markdown_files],
                    "images_unique": con_res.images_unique,
                    "images_deduplicated": con_res.images_deduplicated,
                }
                for pdf_p, con_res in res.items
            ],
        }
        write_json_report(args.json_report, payload)
    return 1 if has_failures else 0
