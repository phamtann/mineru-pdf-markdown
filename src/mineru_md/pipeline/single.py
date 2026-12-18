"""Single-document 7-step textbook pipeline orchestrator (``run_pipeline``)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mineru_md.config import AppConfig
from mineru_md.extract import (
    ConsolidateOptions,
    ExtractOptions,
    create_backend,
    ingest_colab_output,
    resolve_backend_spec,
)
from mineru_md.html import HtmlBuildOptions, build_html
from mineru_md.llm import LLMClient
from mineru_md.logging_utils import log_error, nfc_path, write_json_report
from mineru_md.polish import (
    FrontmatterOptions,
    ImageAuditOptions,
    LLMPolishOptions,
    PolishOptions,
    audit_images,
    llm_polish_markdown,
    polish_markdown,
)
from mineru_md.translate import (
    PROMPT_VERSION,
    Glossary,
    TranslateOptions,
    estimate_translation,
    translate_markdown,
)
from mineru_md.verify import verify_html, verify_markdown

from .models import (
    PIPELINE_STAGES,
    PipelineOptions,
    PipelineResult,
    ProgressHook,
    StageOutcome,
    ensure_images_available,
    file_fingerprint,
    lang_suffix,
    resolve_checkpoint_path,
    resolve_state_path,
    utc_now,
    validate_stage_name,
)


def _stage_input_path(
    stage: str,
    opts: PipelineOptions,
    input_path: Optional[Path],
    artifacts: Dict[str, Optional[str]],
) -> Optional[Path]:
    if stage == "convert":
        if opts.from_colab_zip is not None:
            return nfc_path(opts.from_colab_zip).expanduser().resolve()
        return input_path
    active = artifacts.get("active_md")
    return Path(active) if active else None


def _stage_options_key(stage: str, opts: PipelineOptions, cfg: AppConfig) -> str:
    if stage == "build-html":
        theme = opts.theme or cfg.html.theme_default or "dark"
        strict = bool(opts.offline_strict or cfg.html.offline_strict)
        return f"theme={theme}|strict={strict}"
    if stage == "translate":
        tlang = opts.target_lang or cfg.llm.target_lang or "Vietnamese"
        prov = opts.provider or cfg.llm.provider or "deepseek"
        model = opts.model or cfg.llm.model or ""
        eff_glossary = opts.glossary_path or (Path(cfg.llm.glossary) if cfg.llm.glossary else None)
        eff_domain = (opts.domain or ("custom" if eff_glossary else "general")).strip().lower()
        try:
            glossary_fp = Glossary.load(eff_glossary, domain=opts.domain).fingerprint()
        except Exception:
            glossary_fp = str(eff_glossary) if eff_glossary else ""
        return (
            f"lang={tlang}|prov={prov}|model={model}"
            f"|domain={eff_domain}|glossary={glossary_fp}|prompt_v={PROMPT_VERSION}"
        )
    if stage == "polish":
        return f"fm={opts.inject_frontmatter}|llm={opts.llm_polish}|grid4={opts.grid_4_layout}"
    return ""


def _load_pipeline_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.is_file():
        return {"stages": {}, "artifacts": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("stages", {})
            data.setdefault("artifacts", {})
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"stages": {}, "artifacts": {}}


def _save_pipeline_state(state_path: Path, state: Dict[str, Any]) -> None:
    state["updated_at"] = utc_now()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def _resolve_plan(
    opts: PipelineOptions,
) -> Tuple[int, int, set[str], Path, Optional[Path]]:
    """Validate stage bounds and resolve ``(from_idx, to_idx, skips, out_dir, input_path)``."""
    input_path = nfc_path(opts.input_path).expanduser().resolve() if opts.input_path else None
    colab_zip = (
        nfc_path(opts.from_colab_zip).expanduser().resolve() if opts.from_colab_zip else None
    )

    if opts.from_stage:
        start_stage = validate_stage_name(opts.from_stage, "--from")
    elif colab_zip is not None:
        start_stage = "convert"
    elif input_path is not None:
        suf = input_path.suffix.lower()
        if suf == ".pdf":
            start_stage = "convert"
        elif suf in (".md", ".markdown"):
            start_stage = "translate"
        elif suf in (".html", ".htm"):
            start_stage = "verify-html"
        else:
            start_stage = "convert"
    else:
        raise ValueError("Pipeline requires an input file or --from-colab-zip.")

    end_stage = (
        validate_stage_name(opts.to_stage, "--to") if opts.to_stage else PIPELINE_STAGES[-1]
    )

    from_idx = PIPELINE_STAGES.index(start_stage)
    to_idx = PIPELINE_STAGES.index(end_stage)
    if from_idx > to_idx:
        raise ValueError(
            f"--from stage {start_stage!r} comes after --to stage {end_stage!r}."
        )

    skips = {validate_stage_name(s, "--skip") for s in (opts.skip_stages or [])}

    if opts.output_dir is not None:
        out_dir = nfc_path(opts.output_dir).expanduser().resolve()
    elif colab_zip is not None:
        out_dir = colab_zip.parent / f"{colab_zip.stem}_mineru"
    elif input_path is not None:
        if input_path.suffix.lower() == ".pdf":
            out_dir = input_path.parent / f"{input_path.stem}_mineru"
        else:
            out_dir = input_path.parent
    else:
        out_dir = Path.cwd().resolve()

    return from_idx, to_idx, skips, out_dir, input_path


def _derive_translated_path(src_md: Path, out_dir: Path, target_lang: str) -> Path:
    suffix = lang_suffix(target_lang)
    stem = src_md.stem
    if stem.endswith(f".{suffix}"):
        return out_dir / f"{stem}.translated.md"
    return out_dir / f"{stem}.{suffix}.md"


def _derive_polished_path(src_md: Path, out_dir: Path) -> Path:
    stem = src_md.stem
    if stem.endswith(".polished"):
        return out_dir / f"{stem}.out.md"
    return out_dir / f"{stem}.polished.md"


def _derive_html_path(md_path: Path, out_dir: Path) -> Path:
    return out_dir / f"{md_path.stem}.html"


def _build_llm_client(cfg: AppConfig, opts: PipelineOptions) -> LLMClient:
    provider = opts.provider or cfg.llm.provider or "deepseek"
    api_key, base_url, model = cfg.resolve_llm_endpoint(provider)
    return LLMClient.from_preset(
        provider=provider,
        api_key=opts.llm_api_key or api_key or None,
        base_url=opts.llm_base_url or base_url or None,
        model=opts.model or model or None,
        temperature=opts.temperature if opts.temperature is not None else cfg.llm.temperature,
        max_tokens=opts.max_tokens if opts.max_tokens is not None else cfg.llm.max_tokens,
        thinking_level=opts.thinking_level or cfg.resolve_thinking_level(provider),
        rpm=opts.rpm if opts.rpm is not None else cfg.llm.rpm,
    )


def _pair_md_for_html(html_path: Path, existing_active_md: Optional[str]) -> Optional[Path]:
    """Auto-pair a sibling ``.md`` file for ``verify-html`` so MD<->HTML parity checks always run."""
    sibling_md = html_path.with_suffix(".md")
    if sibling_md.is_file():
        return sibling_md.resolve()

    if existing_active_md:
        cand = Path(existing_active_md)
        if cand.is_file():
            return cand.resolve()

    # Fallback: locate the best polished/translated Markdown in the same folder
    from .book import find_existing_chapter_input

    return find_existing_chapter_input(html_path.parent, html_path.stem, "build-html")


def _stage_convert(
    opts: PipelineOptions,
    cfg: AppConfig,
    out_dir: Path,
    input_path: Optional[Path],
    artifacts: Dict[str, Optional[str]],
) -> StageOutcome:
    stage = "convert"
    if opts.from_colab_zip is not None:
        colab_src = nfc_path(opts.from_colab_zip).expanduser().resolve()
        if not colab_src.exists():
            raise FileNotFoundError(f"Colab source not found: {colab_src}")
        c_opts = ConsolidateOptions(
            merge=opts.merge,
            legacy_img_names=opts.legacy_img_names,
        )
        c_res = ingest_colab_output(colab_src, out_dir, opts=c_opts)
        md_out = c_res.merged_markdown or (c_res.markdown_files[0] if c_res.markdown_files else None)
        if md_out is None:
            raise RuntimeError("Colab ingest produced no Markdown files.")
        artifacts["raw_md"] = str(md_out)
        artifacts["active_md"] = str(md_out)
        if artifacts["source_md"] is None:
            artifacts["source_md"] = str(md_out)
        return StageOutcome(
            stage=stage,
            status="done",
            output_path=md_out,
            message=(
                f"Ingested Colab output ({c_res.parts_count} part(s), "
                f"{c_res.images_unique} unique image(s))"
            ),
            details={
                "parts_count": c_res.parts_count,
                "images_total": c_res.images_total,
                "images_unique": c_res.images_unique,
                "images_deduplicated": c_res.images_deduplicated,
            },
        )

    if input_path is None or not input_path.is_file():
        raise FileNotFoundError(f"Input PDF not found: {input_path}")

    raw_backend_name = (opts.backend or cfg.mineru.backend or "cloud").strip().lower()
    spec = resolve_backend_spec(raw_backend_name)
    backend_name = spec.name

    cli_overrides: Dict[str, Any] = {"backend": backend_name}
    if opts.mineru_api_key:
        cli_overrides["api_key"] = opts.mineru_api_key
    if opts.mineru_base_url:
        cli_overrides["base_url"] = opts.mineru_base_url
    if opts.local_url:
        cli_overrides["local_url"] = opts.local_url
    if opts.local_mode:
        cli_overrides["local_mode"] = opts.local_mode
    if opts.modal_app:
        cli_overrides["modal_app"] = opts.modal_app
    if opts.modal_function:
        cli_overrides["modal_function_name"] = opts.modal_function
    if opts.modal_max_parallel is not None:
        cli_overrides["modal_max_parallel"] = opts.modal_max_parallel
    if opts.modal_tier:
        cli_overrides["modal_tier"] = opts.modal_tier
    if opts.modal_profile:
        cli_overrides["modal_profile"] = opts.modal_profile

    eff_config_file = opts.config_file or cfg.config_path
    eff_cfg = (
        AppConfig.load(config_file=eff_config_file, cli_overrides=cli_overrides)
        if cli_overrides
        else cfg
    )
    backend = create_backend(backend_name, eff_cfg)
    is_colab_remote = backend_name == "colab" and opts.colab_remote
    is_modal = backend_name == "modal"
    ex_extra: Dict[str, Any] = {}
    if is_colab_remote:
        ex_extra.update(
            {
                "remote": True,
                "gpu": opts.colab_gpu,
                "fallback_gpu": opts.colab_fallback_gpu,
                "provision_retry_interval": opts.colab_provision_retry_interval,
                "provision_max_wait": opts.colab_provision_max_wait,
                "tier": opts.colab_tier or opts.local_mode or "standard",
                "session_name": opts.colab_session,
                "keep_session": opts.colab_keep_session,
                "resume": not opts.no_resume,
            }
        )
    elif is_modal:
        eff_modal_profile = (opts.modal_profile or eff_cfg.modal.profile or "").strip() or None
        use_toml_profile = bool(eff_modal_profile and eff_modal_profile.lower() != "env")
        ex_extra.update(
            {
                "app_name": opts.modal_app or eff_cfg.modal.app_name,
                "function_name": opts.modal_function or eff_cfg.modal.function_name,
                "tier": opts.modal_tier
                or opts.colab_tier
                or opts.local_mode
                or eff_cfg.modal.tier
                or "standard",
                "max_parallel": opts.modal_max_parallel
                if opts.modal_max_parallel is not None
                else eff_cfg.modal.max_parallel,
                "resume": not opts.no_resume,
                "modal_profile": eff_modal_profile,
                "token_id": None if use_toml_profile else (eff_cfg.modal.token_id or None),
                "token_secret": None if use_toml_profile else (eff_cfg.modal.token_secret or None),
            }
        )

    eff_pages_per_split = (
        opts.pages_per_split
        if opts.pages_per_split is not None
        else (
            spec.default_pages_per_split
            if is_colab_remote
            else (
                eff_cfg.modal.pages_per_split
                if is_modal
                else eff_cfg.mineru.pages_per_split
            )
        )
    )
    eff_timeout = (
        opts.timeout
        if opts.timeout is not None
        else (600 if is_colab_remote else eff_cfg.mineru.timeout)
    )
    eff_ocr = opts.ocr if opts.ocr is not None else eff_cfg.mineru.ocr
    eff_formula = (
        opts.enable_formula
        if opts.enable_formula is not None
        else eff_cfg.mineru.enable_formula
    )
    eff_table = (
        opts.enable_table
        if opts.enable_table is not None
        else eff_cfg.mineru.enable_table
    )

    ex_opts = ExtractOptions(
        pages_per_split=eff_pages_per_split,
        pages=opts.pages,
        by_chapters=opts.by_chapters,
        merge=opts.merge,
        model_version=opts.mineru_model or eff_cfg.mineru.model_version,
        language=opts.lang or eff_cfg.mineru.language,
        ocr=eff_ocr,
        enable_formula=eff_formula,
        enable_table=eff_table,
        timeout=eff_timeout,
        poll_interval=opts.poll_interval or eff_cfg.mineru.poll_interval,
        max_workers=opts.convert_workers or eff_cfg.mineru.max_workers,
        resume=not opts.no_resume,
        keep_temp=opts.keep_temp,
        legacy_img_names=opts.legacy_img_names,
        local_mode=opts.local_mode or eff_cfg.mineru.local_mode,
        local_url=opts.local_url or eff_cfg.mineru.local_url,
        password=opts.password,
        extra=ex_extra,
    )
    ex_res = backend.extract(input_path, out_dir, ex_opts)
    md_out = ex_res.merged_markdown or (ex_res.markdown_files[0] if ex_res.markdown_files else None)
    if md_out is None:
        raise RuntimeError(f"Backend '{backend_name}' produced no Markdown output.")
    artifacts["raw_md"] = str(md_out)
    artifacts["active_md"] = str(md_out)
    if artifacts["source_md"] is None:
        artifacts["source_md"] = str(md_out)
    return StageOutcome(
        stage=stage,
        status="done",
        output_path=md_out,
        message=(
            f"Extracted {ex_res.total_pages} page(s) via {ex_res.backend} "
            f"({ex_res.images_total} image(s), {ex_res.images_deduplicated} dedup)"
        ),
        warnings=list(ex_res.warnings),
        details={
            "backend": ex_res.backend,
            "total_pages": ex_res.total_pages,
            "images_total": ex_res.images_total,
            "images_deduplicated": ex_res.images_deduplicated,
        },
    )


def _stage_translate(
    opts: PipelineOptions,
    cfg: AppConfig,
    out_dir: Path,
    artifacts: Dict[str, Optional[str]],
    llm_client: Optional[LLMClient],
) -> StageOutcome:
    stage = "translate"
    active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
    if active_md is None or not active_md.is_file():
        raise FileNotFoundError(f"Markdown input for translate not found: {active_md}")
    ensure_images_available(active_md, out_dir)
    eff_target_lang = opts.target_lang or cfg.llm.target_lang or "Vietnamese"
    eff_glossary = opts.glossary_path or (Path(cfg.llm.glossary) if cfg.llm.glossary else None)
    out_md = _derive_translated_path(active_md, out_dir, eff_target_lang)
    ckpt_path = resolve_checkpoint_path(
        out_md, "translate", state_dir=opts.state_dir, vault_root=opts.vault_root
    )
    provider = opts.provider or cfg.llm.provider or "deepseek"
    api_key, base_url, model = cfg.resolve_llm_endpoint(provider)
    t_opts = TranslateOptions(
        target_lang=eff_target_lang,
        provider=provider,
        model=opts.model or model,
        base_url=opts.llm_base_url or base_url,
        api_key=opts.llm_api_key or api_key or None,
        temperature=opts.temperature if opts.temperature is not None else cfg.llm.temperature,
        max_tokens=opts.max_tokens if opts.max_tokens is not None else cfg.llm.max_tokens,
        thinking_level=opts.thinking_level or cfg.resolve_thinking_level(provider),
        max_chars=opts.max_chars or cfg.llm.max_chars,
        workers=opts.workers if opts.workers is not None else cfg.resolve_llm_workers(provider),
        rpm=opts.rpm if opts.rpm is not None else cfg.llm.rpm,
        domain=opts.domain,
        glossary_path=eff_glossary,
        checkpoint_path=ckpt_path,
        no_resume=opts.no_resume,
        keep_checkpoint=opts.keep_checkpoint,
        max_cost_usd=opts.max_cost_usd,
        max_calls=opts.max_calls,
    )
    src_text = active_md.read_text(encoding="utf-8")
    t_res = translate_markdown(src_text, t_opts, llm_client=llm_client)
    out_md.write_text(t_res.text, encoding="utf-8")
    if artifacts["source_md"] is None:
        artifacts["source_md"] = str(active_md)
    artifacts["translated_md"] = str(out_md)
    artifacts["active_md"] = str(out_md)
    is_incomplete = t_res.incomplete_chunks > 0
    return StageOutcome(
        stage=stage,
        status="incomplete" if is_incomplete else "done",
        output_path=out_md,
        message=(
            f"Translated {t_res.chunk_count} chunk(s) via {t_res.provider}/{t_res.model} "
            f"(cached={t_res.cached_chunks}, incomplete={t_res.incomplete_chunks}, "
            f"cost~${t_res.estimated_cost_usd:.4f})"
            if is_incomplete
            else f"Translated {t_res.chunk_count} chunk(s) via {t_res.provider}/{t_res.model} "
            f"(cached={t_res.cached_chunks}, cost~${t_res.estimated_cost_usd:.4f})"
        ),
        warnings=list(t_res.warnings),
        errors=(
            [f"{t_res.incomplete_chunks} chunk(s) remained incomplete/truncated"]
            if is_incomplete
            else []
        ),
        details={
            "provider": t_res.provider,
            "model": t_res.model,
            "chunk_count": t_res.chunk_count,
            "cached_chunks": t_res.cached_chunks,
            "translated_chunks": t_res.translated_chunks,
            "split_retries": t_res.split_retries,
            "incomplete_chunks": t_res.incomplete_chunks,
            "prompt_tokens": t_res.prompt_tokens,
            "completion_tokens": t_res.completion_tokens,
            "estimated_cost_usd": t_res.estimated_cost_usd,
        },
    )


def _stage_polish(
    opts: PipelineOptions,
    cfg: AppConfig,
    out_dir: Path,
    artifacts: Dict[str, Optional[str]],
    llm_client: Optional[LLMClient],
) -> StageOutcome:
    stage = "polish"
    active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
    if active_md is None or not active_md.is_file():
        raise FileNotFoundError(f"Markdown input for polish not found: {active_md}")
    ensure_images_available(active_md, out_dir)
    out_md = _derive_polished_path(active_md, out_dir)

    fm_opts = FrontmatterOptions(
        title=opts.title,
        book=opts.book,
        authors=opts.authors,
        chapter=opts.chapter,
        source_pages=opts.source_pages,
        tags=opts.tags,
        source_stem=active_md.stem,
    )
    p_opts = PolishOptions(
        base_dir=out_dir,
        frontmatter=fm_opts,
        inject_frontmatter=opts.inject_frontmatter,
        grid_4_layout=opts.grid_4_layout,
    )
    src_text = active_md.read_text(encoding="utf-8")
    p_res = polish_markdown(src_text, p_opts)
    final_text = p_res.text
    warnings = list(p_res.warnings)
    errors: List[str] = []
    details: Dict[str, Any] = p_res.to_dict()
    llm_rejected = 0

    if opts.llm_polish:
        owned_client = llm_client is None
        client = llm_client or _build_llm_client(cfg, opts)
        lp_ckpt = resolve_checkpoint_path(
            out_md, "llm_polish", state_dir=opts.state_dir, vault_root=opts.vault_root
        )
        if opts.no_resume and lp_ckpt.is_file():
            lp_ckpt.unlink(missing_ok=True)
        lp_opts = LLMPolishOptions(
            target_lang=opts.target_lang or cfg.llm.target_lang or "Vietnamese",
            max_chars=opts.max_chars or 12000,
            checkpoint_path=lp_ckpt,
            keep_checkpoint=opts.keep_checkpoint,
            workers=opts.workers if opts.workers is not None else 1,
            max_cost_usd=opts.max_cost_usd,
            max_calls=opts.max_calls,
        )
        try:
            lp_res = llm_polish_markdown(client, final_text, lp_opts)
        finally:
            if owned_client:
                client.close()
        final_text = lp_res.text
        warnings.extend(lp_res.warnings)
        llm_rejected = lp_res.chunks_rejected
        if llm_rejected > 0:
            errors.append(
                f"{llm_rejected} chunk(s) rejected by LLM semantic polish no-loss guard"
            )
        details["llm_polish"] = {
            "chunks_total": lp_res.chunks_total,
            "chunks_accepted": lp_res.chunks_accepted,
            "chunks_rejected": lp_res.chunks_rejected,
            "chunks_cached": lp_res.chunks_cached,
            "estimated_cost_usd": lp_res.estimated_cost_usd,
        }

    out_md.write_text(final_text, encoding="utf-8")
    artifacts["polished_md"] = str(out_md)
    artifacts["active_md"] = str(out_md)
    changed_ops = sum(v for v in p_res.stats.values() if isinstance(v, int))
    return StageOutcome(
        stage=stage,
        status="incomplete" if llm_rejected > 0 else "done",
        output_path=out_md,
        message=(
            f"Polished Markdown ({changed_ops} transform(s), "
            f"{len(p_res.floating_figures)} floating-fig alert(s))"
        ),
        warnings=warnings,
        errors=errors,
        details=details,
    )


def _stage_audit_images(
    opts: PipelineOptions,
    artifacts: Dict[str, Optional[str]],
) -> StageOutcome:
    stage = "audit-images"
    active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
    if active_md is None or not active_md.is_file():
        raise FileNotFoundError(f"Markdown input for audit-images not found: {active_md}")
    ia_opts = ImageAuditOptions(
        vault_root=opts.vault_root,
        apply=opts.audit_apply,
        delete_junk=opts.audit_delete_junk,
    )
    rep = audit_images(active_md, ia_opts)
    return StageOutcome(
        stage=stage,
        status="done",
        output_path=active_md,
        message=(
            f"Refs={rep.total_refs}, unique={rep.unique_images}, "
            f"missing={rep.missing_count}, junk={len(rep.junk_candidates)}, "
            f"dups={len(rep.duplicates)}"
        ),
        warnings=list(rep.warnings),
        details=rep.to_dict(),
    )


def _stage_verify_md(
    opts: PipelineOptions,
    artifacts: Dict[str, Optional[str]],
) -> StageOutcome:
    stage = "verify-md"
    active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
    if active_md is None or not active_md.is_file():
        raise FileNotFoundError(f"Markdown input for verify-md not found: {active_md}")
    source_md = Path(artifacts["source_md"]) if artifacts["source_md"] else None
    if source_md is not None and source_md.resolve() == active_md.resolve():
        source_md = None
    gate = verify_markdown(active_md, source_path=source_md, vault_root=opts.vault_root)
    return StageOutcome(
        stage=stage,
        status="done" if gate.passed else "failed",
        output_path=active_md,
        message=(
            f"Markdown gate {'PASS' if gate.passed else 'FAIL'} "
            f"({len(gate.errors)} error(s), {len(gate.warnings)} warning(s))"
        ),
        warnings=list(gate.warnings),
        errors=list(gate.errors),
        details=gate.to_dict(),
    )


def _stage_build_html(
    opts: PipelineOptions,
    cfg: AppConfig,
    out_dir: Path,
    artifacts: Dict[str, Optional[str]],
) -> StageOutcome:
    import mineru_md.pipeline as _pipe_pkg

    stage = "build-html"
    active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
    if active_md is None or not active_md.is_file():
        raise FileNotFoundError(f"Markdown input for build-html not found: {active_md}")
    html_out = _derive_html_path(active_md, out_dir)
    katex_dir = opts.katex_dir or (Path(cfg.html.katex_dir) if cfg.html.katex_dir else None)
    eff_theme = opts.theme or cfg.html.theme_default or "dark"
    eff_strict = opts.offline_strict or cfg.html.offline_strict
    renderer = _pipe_pkg._build_katex_renderer(cfg, katex_dir, opts.auto_install_katex)
    h_opts = HtmlBuildOptions(
        theme_default=eff_theme,  # type: ignore[arg-type]
        offline_strict=eff_strict,
        auto_install_katex=opts.auto_install_katex,
        katex_dir=katex_dir,
        renderer=renderer,
    )
    h_res = build_html(active_md, html_out, h_opts)
    artifacts["html"] = str(h_res.output_path)
    return StageOutcome(
        stage=stage,
        status="done",
        output_path=h_res.output_path,
        message=(
            f"Built HTML ({h_res.headings_count} headings, "
            f"{h_res.math_inline_count} inline + {h_res.math_display_count} display MathML, "
            f"{h_res.figures_count} figs, {h_res.tables_count} tables)"
        ),
        warnings=list(h_res.warnings),
        details=h_res.to_dict(),
    )


def _stage_verify_html(
    opts: PipelineOptions,
    cfg: AppConfig,
    artifacts: Dict[str, Optional[str]],
) -> StageOutcome:
    stage = "verify-html"
    html_path = Path(artifacts["html"]) if artifacts["html"] else None
    if html_path is None or not html_path.is_file():
        raise FileNotFoundError(f"HTML input for verify-html not found: {html_path}")
    active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
    if active_md is None or not active_md.is_file():
        paired = _pair_md_for_html(html_path, artifacts.get("active_md"))
        if paired is not None:
            active_md = paired
            artifacts["active_md"] = str(paired)
    eff_strict = opts.offline_strict or cfg.html.offline_strict
    gate = verify_html(html_path, md_path=active_md, offline_strict=eff_strict)
    return StageOutcome(
        stage=stage,
        status="done" if gate.passed else "failed",
        output_path=html_path,
        message=(
            f"HTML gate {'PASS' if gate.passed else 'FAIL'} "
            f"({len(gate.errors)} error(s), {len(gate.warnings)} warning(s))"
        ),
        warnings=list(gate.warnings),
        errors=list(gate.errors),
        details=gate.to_dict(),
    )


def _execute_stage(
    *,
    stage: str,
    opts: PipelineOptions,
    cfg: AppConfig,
    out_dir: Path,
    input_path: Optional[Path],
    artifacts: Dict[str, Optional[str]],
    llm_client: Optional[LLMClient],
) -> StageOutcome:
    if stage == "convert":
        return _stage_convert(opts, cfg, out_dir, input_path, artifacts)
    if stage == "translate":
        return _stage_translate(opts, cfg, out_dir, artifacts, llm_client)
    if stage == "polish":
        return _stage_polish(opts, cfg, out_dir, artifacts, llm_client)
    if stage == "audit-images":
        return _stage_audit_images(opts, artifacts)
    if stage == "verify-md":
        return _stage_verify_md(opts, artifacts)
    if stage == "build-html":
        return _stage_build_html(opts, cfg, out_dir, artifacts)
    if stage == "verify-html":
        return _stage_verify_html(opts, cfg, artifacts)
    raise ValueError(f"Unhandled pipeline stage: {stage!r}")


def _dry_run_stage_outcome(
    stage: str,
    opts: PipelineOptions,
    cfg: AppConfig,
    artifacts: Dict[str, Optional[str]],
) -> StageOutcome:
    dry_details: Dict[str, Any] = {}
    msg = f"Planned stage '{stage}'"
    if stage == "convert":
        if opts.from_colab_zip:
            msg = f"Would ingest Colab output from {opts.from_colab_zip}"
        else:
            raw_backend = (opts.backend or cfg.mineru.backend or "cloud").strip().lower()
            try:
                backend_name = resolve_backend_spec(raw_backend).name
            except ValueError:
                backend_name = raw_backend
            if backend_name == "modal":
                eff_app = opts.modal_app or cfg.modal.app_name
                eff_tier = opts.modal_tier or opts.colab_tier or cfg.modal.tier
                eff_par = (
                    opts.modal_max_parallel
                    if opts.modal_max_parallel is not None
                    else cfg.modal.max_parallel
                )
                msg = (
                    f"Would extract PDF via 'modal' backend "
                    f"(L4/{eff_tier}, app={eff_app}, max_parallel={eff_par})"
                )
            else:
                msg = f"Would extract PDF via '{backend_name}' backend"
    elif stage == "translate":
        active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
        eff_target_lang = opts.target_lang or cfg.llm.target_lang or "Vietnamese"
        eff_provider = opts.provider or cfg.llm.provider or "deepseek"
        eff_glossary = opts.glossary_path or (Path(cfg.llm.glossary) if cfg.llm.glossary else None)
        if active_md and active_md.is_file():
            md_text = active_md.read_text(encoding="utf-8")
            t_opts = TranslateOptions(
                target_lang=eff_target_lang,
                provider=eff_provider,
                model=opts.model or cfg.llm.model,
                max_chars=opts.max_chars or cfg.llm.max_chars,
                workers=opts.workers if opts.workers is not None else cfg.resolve_llm_workers(eff_provider),
                domain=opts.domain,
                glossary_path=eff_glossary,
                dry_run=True,
            )
            est = estimate_translation(md_text, t_opts)
            dry_details = asdict(est)
            msg = (
                f"Would translate {est.chunk_count} chunk(s) via {est.provider}/{est.model} "
                f"(~${est.estimated_cost_usd:.4f})"
            )
        else:
            msg = (
                f"Would translate extracted Markdown via "
                f"{eff_provider} -> {eff_target_lang}"
            )
    elif stage == "polish":
        msg = (
            "Would run deterministic Obsidian polish"
            + (" + LLM semantic polish" if opts.llm_polish else "")
        )
    elif stage == "audit-images":
        mode = "apply/delete" if (opts.audit_apply and opts.audit_delete_junk) else "dry-run report"
        msg = f"Would audit images ({mode})"
    elif stage == "verify-md":
        msg = "Would run Markdown quality gate"
    elif stage == "build-html":
        eff_theme = opts.theme or cfg.html.theme_default or "dark"
        eff_strict = opts.offline_strict or cfg.html.offline_strict
        msg = (
            f"Would build offline MathML HTML (theme={eff_theme}, "
            f"offline_strict={eff_strict})"
        )
    elif stage == "verify-html":
        msg = "Would run HTML parity & quality gate"
    return StageOutcome(stage=stage, status="dry-run", message=msg, details=dry_details)


def run_pipeline(
    opts: PipelineOptions,
    *,
    progress_cb: Optional[ProgressHook] = None,
    llm_client: Optional[LLMClient] = None,
) -> PipelineResult:
    """Execute the configured subset of the 7-step textbook pipeline.

    Returns a :class:`PipelineResult` containing per-stage outcomes, produced
    artifact paths, and overall pass/fail status.
    """
    t_total = time.monotonic()
    from_idx, to_idx, skips, out_dir, input_path = _resolve_plan(opts)

    cfg = opts.config or AppConfig.load(config_file=opts.config_file)
    state_path = resolve_state_path(out_dir, opts)

    if not opts.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        if opts.no_resume and state_path.is_file():
            state_path.unlink(missing_ok=True)
        state = (
            _load_pipeline_state(state_path)
            if not opts.no_resume
            else {"stages": {}, "artifacts": {}}
        )
    else:
        state = {"stages": {}, "artifacts": {}}

    artifacts: Dict[str, Optional[str]] = {
        "input": str(input_path) if input_path else None,
        "colab_zip": str(nfc_path(opts.from_colab_zip).expanduser().resolve())
        if opts.from_colab_zip
        else None,
        "raw_md": None,
        "source_md": None,
        "translated_md": None,
        "polished_md": None,
        "active_md": None,
        "html": None,
    }

    # Merge/preserve existing saved artifacts from .pipeline_state.json when resuming
    # mid-pipeline (e.g. `--from verify-html`) so earlier stage paths are NEVER wiped to null.
    saved_artifacts = state.get("artifacts")
    if not opts.no_resume and isinstance(saved_artifacts, dict):
        for key in ("raw_md", "source_md", "translated_md", "polished_md", "active_md", "html"):
            val = saved_artifacts.get(key)
            if isinstance(val, str) and val and Path(val).is_file():
                artifacts[key] = val

    if opts.source_md is not None:
        artifacts["source_md"] = str(nfc_path(opts.source_md).expanduser().resolve())

    # Seed initial active artifact from input_path when starting mid-pipeline
    if input_path is not None:
        suf = input_path.suffix.lower()
        if suf in (".md", ".markdown"):
            artifacts["active_md"] = str(input_path)
            if from_idx <= PIPELINE_STAGES.index("translate"):
                artifacts["raw_md"] = str(input_path)
                if artifacts["source_md"] is None:
                    artifacts["source_md"] = str(input_path)
            elif from_idx <= PIPELINE_STAGES.index("polish"):
                artifacts["translated_md"] = str(input_path)
            else:
                if artifacts["polished_md"] is None:
                    artifacts["polished_md"] = str(input_path)
        elif suf in (".html", ".htm"):
            artifacts["html"] = str(input_path)
            paired_md = _pair_md_for_html(input_path, artifacts.get("active_md"))
            if paired_md is not None:
                artifacts["active_md"] = str(paired_md)
                if artifacts["polished_md"] is None:
                    artifacts["polished_md"] = str(paired_md)

    outcomes: List[StageOutcome] = []
    overall_ok = True
    stopped_early = False
    stop_reason: Optional[str] = None

    def _notify(stage: str, status: str, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, status, msg)

    for idx, stage in enumerate(PIPELINE_STAGES):
        if idx < from_idx or idx > to_idx:
            reason = f"Outside range ({PIPELINE_STAGES[from_idx]}..{PIPELINE_STAGES[to_idx]})"
            outcomes.append(StageOutcome(stage=stage, status="skipped", message=reason))
            continue
        if stage in skips:
            outcomes.append(StageOutcome(stage=stage, status="skipped", message="Skipped by --skip"))
            continue
        if stopped_early:
            outcomes.append(
                StageOutcome(
                    stage=stage,
                    status="skipped",
                    message=f"Skipped after early stop: {stop_reason}",
                )
            )
            continue

        if opts.dry_run:
            outcomes.append(_dry_run_stage_outcome(stage, opts, cfg, artifacts))
            continue

        stage_in_path = _stage_input_path(stage, opts, input_path, artifacts)
        stage_in_fp = file_fingerprint(stage_in_path)
        stage_opts_key = _stage_options_key(stage, opts, cfg)

        cached_info = state.get("stages", {}).get(stage)
        if (
            not opts.no_resume
            and isinstance(cached_info, dict)
            and cached_info.get("status") == "done"
            and stage in ("convert", "translate", "polish", "build-html")
        ):
            cached_out = cached_info.get("output_path")
            cached_in_fp = cached_info.get("input_sha256")
            cached_opts_key = cached_info.get("options_key", "")
            input_matches = (
                cached_in_fp is None
                or stage_in_fp is None
                or cached_in_fp == stage_in_fp
            )
            opts_match = (not cached_opts_key) or (cached_opts_key == stage_opts_key)
            if cached_out and Path(cached_out).is_file() and input_matches and opts_match:
                cached_p = Path(cached_out)
                if stage == "convert":
                    artifacts["raw_md"] = str(cached_p)
                    artifacts["active_md"] = str(cached_p)
                    if artifacts["source_md"] is None:
                        artifacts["source_md"] = str(cached_p)
                elif stage == "translate":
                    artifacts["translated_md"] = str(cached_p)
                    artifacts["active_md"] = str(cached_p)
                elif stage == "polish":
                    artifacts["polished_md"] = str(cached_p)
                    artifacts["active_md"] = str(cached_p)
                elif stage == "build-html":
                    artifacts["html"] = str(cached_p)
                outcome = StageOutcome(
                    stage=stage,
                    status="cached",
                    output_path=cached_p,
                    message="Resumed from pipeline checkpoint",
                )
                outcomes.append(outcome)
                _notify(stage, "cached", outcome.message)
                continue

        t_stage = time.monotonic()
        _notify(stage, "running", f"Starting stage '{stage}'")
        try:
            outcome = _execute_stage(
                stage=stage,
                opts=opts,
                cfg=cfg,
                out_dir=out_dir,
                input_path=input_path,
                artifacts=artifacts,
                llm_client=llm_client,
            )
        except Exception as exc:
            elapsed = time.monotonic() - t_stage
            outcome = StageOutcome(
                stage=stage,
                status="failed",
                duration_seconds=elapsed,
                message=str(exc),
                errors=[f"{type(exc).__name__}: {exc}"],
            )
            log_error(f"Stage '{stage}' failed: {exc}")
        else:
            outcome.duration_seconds = time.monotonic() - t_stage

        outcomes.append(outcome)
        _notify(stage, outcome.status, outcome.message)

        state["stages"][stage] = {
            "status": outcome.status,
            "input_path": str(stage_in_path) if stage_in_path else None,
            "input_sha256": stage_in_fp,
            "output_path": str(outcome.output_path) if outcome.output_path else None,
            "output_sha256": file_fingerprint(outcome.output_path),
            "options_key": stage_opts_key,
            "updated_at": utc_now(),
        }
        state["artifacts"] = dict(artifacts)
        _save_pipeline_state(state_path, state)

        if outcome.status in ("failed", "incomplete"):
            overall_ok = False
            is_gate = stage in ("verify-md", "verify-html")
            if outcome.status == "failed" and (not is_gate or opts.fail_fast):
                stopped_early = True
                stop_reason = f"Stage '{stage}' failed" + (" (--fail-fast)" if is_gate else "")
            elif outcome.status == "incomplete" and opts.fail_fast:
                stopped_early = True
                stop_reason = f"Stage '{stage}' finished with incomplete chunks (--fail-fast)"

    total_duration = time.monotonic() - t_total
    result = PipelineResult(
        ok=overall_ok,
        dry_run=opts.dry_run,
        output_dir=out_dir,
        stages=outcomes,
        artifacts=artifacts,
        total_duration_seconds=total_duration,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        state_path=None if opts.dry_run else state_path,
    )

    if opts.json_report is not None:
        report_dest = write_json_report(opts.json_report, result.to_dict())
        result.json_report_path = report_dest

    return result
