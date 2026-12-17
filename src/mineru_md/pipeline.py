"""End-to-end 4-stage pipeline orchestrator with checkpoint/resume and quality gates.

Stage order:
    ``convert -> translate -> polish -> audit-images -> verify-md -> build-html -> verify-html``
"""

from __future__ import annotations

import hashlib
import html as html_lib
import inspect
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields as dataclass_fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from mineru_md.config import AppConfig
from mineru_md.extract import (
    BookManifest,
    ChapterSpec,
    ColabRunOptions,
    ConsolidateOptions,
    ExtractOptions,
    ModalRunOptions,
    get_backend,
    ingest_colab_output,
    plan_book_chapters,
    run_mineru_on_colab,
    run_mineru_on_modal,
    split_book_from_manifest,
)
from mineru_md.html import HtmlBuildOptions, KaTeXBatchRenderer, build_html
from mineru_md.llm import LLMClient
from mineru_md.logging_utils import (
    get_console,
    log_error,
    log_info,
    log_success,
    log_warn,
    nfc_path,
    write_json_report,
)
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
    TranslateOptions,
    estimate_translation,
    translate_markdown,
)
from mineru_md.verify import verify_html, verify_markdown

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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_stage_name(stage: str, flag_name: str) -> str:
    norm = stage.strip().lower()
    if norm not in PIPELINE_STAGES:
        raise ValueError(
            f"Invalid {flag_name} stage {stage!r}. "
            f"Choose from: {', '.join(PIPELINE_STAGES)}."
        )
    return norm


def _file_fingerprint(path: Optional[Path]) -> Optional[str]:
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


def _is_inside_obsidian_vault(path: Path) -> bool:
    """Return True if ``path`` or any ancestor directory contains ``.obsidian``."""
    cur = path.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / ".obsidian").is_dir():
            return True
    return False


def _external_pipeline_state_dir() -> Path:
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


def _resolve_state_path(out_dir: Path, opts: "PipelineOptions") -> Path:
    """Resolve where ``.pipeline_state.json`` is stored without polluting Obsidian vaults."""
    if opts.state_dir is not None:
        return nfc_path(opts.state_dir).expanduser().resolve() / PIPELINE_STATE_FILENAME

    vault_ancestor = False
    if opts.vault_root is not None:
        try:
            out_dir.resolve().relative_to(nfc_path(opts.vault_root).expanduser().resolve())
            vault_ancestor = True
        except ValueError:
            vault_ancestor = False

    if vault_ancestor or _is_inside_obsidian_vault(out_dir):
        key = hashlib.sha256(str(out_dir.resolve()).lower().encode("utf-8")).hexdigest()[:16]
        return _external_pipeline_state_dir() / f"state_{key}.json"

    return out_dir / PIPELINE_STATE_FILENAME


def _make_colab_run_options(**kwargs: Any) -> ColabRunOptions:
    """Construct :class:`ColabRunOptions` forwarding only supported fields (e.g. ``resume``)."""
    valid_names = {f.name for f in dataclass_fields(ColabRunOptions)}
    filtered = {k: v for k, v in kwargs.items() if k in valid_names}
    return ColabRunOptions(**filtered)


def _make_modal_run_options(**kwargs: Any) -> ModalRunOptions:
    """Construct :class:`ModalRunOptions` forwarding only supported fields."""
    valid_names = {f.name for f in dataclass_fields(ModalRunOptions)}
    filtered = {k: v for k, v in kwargs.items() if k in valid_names}
    return ModalRunOptions(**filtered)


def _call_verify_html(
    html_path: Path,
    *,
    md_path: Optional[Path] = None,
    offline_strict: bool = False,
) -> Any:
    """Invoke :func:`verify_html` passing ``offline_strict`` when supported."""
    params = inspect.signature(verify_html).parameters
    if "offline_strict" in params:
        return verify_html(html_path, md_path=md_path, offline_strict=offline_strict)
    return verify_html(html_path, md_path=md_path)


def _stage_input_path(
    stage: str,
    opts: "PipelineOptions",
    input_path: Optional[Path],
    artifacts: Dict[str, Optional[str]],
) -> Optional[Path]:
    if stage == "convert":
        if opts.from_colab_zip is not None:
            return nfc_path(opts.from_colab_zip).expanduser().resolve()
        return input_path
    active = artifacts.get("active_md")
    return Path(active) if active else None


def _stage_options_key(stage: str, opts: "PipelineOptions", cfg: AppConfig) -> str:
    if stage == "build-html":
        theme = opts.theme or cfg.html.theme_default or "dark"
        strict = bool(opts.offline_strict or cfg.html.offline_strict)
        return f"theme={theme}|strict={strict}"
    if stage == "translate":
        tlang = opts.target_lang or cfg.llm.target_lang or "Vietnamese"
        prov = opts.provider or cfg.llm.provider or "deepseek"
        return f"lang={tlang}|prov={prov}|model={opts.model or cfg.llm.model or ''}"
    if stage == "polish":
        return f"fm={opts.inject_frontmatter}|llm={opts.llm_polish}|grid4={opts.grid_4_layout}"
    return ""


def _build_katex_renderer(
    cfg: AppConfig,
    katex_dir: Optional[Path],
    auto_install: bool,
) -> Optional[KaTeXBatchRenderer]:
    if not cfg.html.js_runtime:
        return None
    params = inspect.signature(KaTeXBatchRenderer.__init__).parameters
    kwargs: Dict[str, Any] = {
        "cache_dir": katex_dir,
        "auto_install": auto_install,
    }
    if "preferred_runtime" in params:
        kwargs["preferred_runtime"] = cfg.html.js_runtime
    return KaTeXBatchRenderer(**kwargs)


def _lang_suffix(target_lang: str) -> str:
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
    ocr: bool = False
    enable_formula: bool = True
    enable_table: bool = True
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
    status: str  # "done" | "cached" | "skipped" | "failed" | "dry-run"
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
    state["updated_at"] = _utc_now()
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

    # Infer default starting stage if not explicitly given
    if opts.from_stage:
        start_stage = _validate_stage_name(opts.from_stage, "--from")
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
        _validate_stage_name(opts.to_stage, "--to") if opts.to_stage else PIPELINE_STAGES[-1]
    )

    from_idx = PIPELINE_STAGES.index(start_stage)
    to_idx = PIPELINE_STAGES.index(end_stage)
    if from_idx > to_idx:
        raise ValueError(
            f"--from stage {start_stage!r} comes after --to stage {end_stage!r}."
        )

    skips = {_validate_stage_name(s, "--skip") for s in (opts.skip_stages or [])}

    # Resolve output directory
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


def _ensure_images_available(src_md: Path, out_dir: Path) -> None:
    """When outputting into a separate directory, mirror sibling ``images/`` read-only if absent."""
    if src_md.parent.resolve() == out_dir.resolve():
        return
    src_images = src_md.parent / "images"
    dst_images = out_dir / "images"
    if src_images.is_dir() and not dst_images.exists():
        shutil.copytree(src_images, dst_images)


def _derive_translated_path(src_md: Path, out_dir: Path, target_lang: str) -> Path:
    suffix = _lang_suffix(target_lang)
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
    state_path = _resolve_state_path(out_dir, opts)

    if not opts.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        if opts.no_resume and state_path.is_file():
            state_path.unlink(missing_ok=True)
        state = _load_pipeline_state(state_path) if not opts.no_resume else {"stages": {}, "artifacts": {}}
    else:
        state = {"stages": {}, "artifacts": {}}

    artifacts: Dict[str, Optional[str]] = {
        "input": str(input_path) if input_path else None,
        "colab_zip": str(nfc_path(opts.from_colab_zip).expanduser().resolve())
        if opts.from_colab_zip
        else None,
        "raw_md": None,
        "source_md": str(nfc_path(opts.source_md).expanduser().resolve())
        if opts.source_md
        else None,
        "translated_md": None,
        "polished_md": None,
        "active_md": None,
        "html": None,
    }

    # Seed initial active artifact from input_path when starting mid-pipeline
    if input_path is not None:
        suf = input_path.suffix.lower()
        if suf in (".md", ".markdown"):
            artifacts["active_md"] = str(input_path)
            if from_idx <= PIPELINE_STAGES.index("translate"):
                artifacts["raw_md"] = str(input_path)
                if artifacts["source_md"] is None:
                    artifacts["source_md"] = str(input_path)
            else:
                artifacts["translated_md"] = str(input_path)
        elif suf in (".html", ".htm"):
            artifacts["html"] = str(input_path)

    outcomes: List[StageOutcome] = []
    overall_ok = True
    stopped_early = False
    stop_reason: Optional[str] = None

    def _notify(stage: str, status: str, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, status, msg)

    for idx, stage in enumerate(PIPELINE_STAGES):
        # 1) Outside [from_idx, to_idx] or explicitly skipped
        if idx < from_idx or idx > to_idx:
            reason = f"Outside range ({PIPELINE_STAGES[from_idx]}..{PIPELINE_STAGES[to_idx]})"
            outcomes.append(StageOutcome(stage=stage, status="skipped", message=reason))
            continue
        if stage in skips:
            outcomes.append(StageOutcome(stage=stage, status="skipped", message="Skipped by --skip"))
            continue
        if stopped_early:
            outcomes.append(
                StageOutcome(stage=stage, status="skipped", message=f"Skipped after early stop: {stop_reason}")
            )
            continue

        # 2) Dry-run planning mode (zero side effects)
        if opts.dry_run:
            dry_details: Dict[str, Any] = {}
            msg = f"Planned stage '{stage}'"
            if stage == "convert":
                if opts.from_colab_zip:
                    msg = f"Would ingest Colab output from {opts.from_colab_zip}"
                else:
                    backend_name = (opts.backend or cfg.mineru.backend or "cloud").strip().lower()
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

            outcomes.append(
                StageOutcome(stage=stage, status="dry-run", message=msg, details=dry_details)
            )
            continue

        # 3) Resume checkpoint check (for heavy stages convert / translate / polish / build-html)
        stage_in_path = _stage_input_path(stage, opts, input_path, artifacts)
        stage_in_fp = _file_fingerprint(stage_in_path)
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

        # 4) Execute stage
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

        # Persist checkpoint with input/output fingerprints for staleness invalidation
        state["stages"][stage] = {
            "status": outcome.status,
            "input_path": str(stage_in_path) if stage_in_path else None,
            "input_sha256": stage_in_fp,
            "output_path": str(outcome.output_path) if outcome.output_path else None,
            "output_sha256": _file_fingerprint(outcome.output_path),
            "options_key": stage_opts_key,
            "updated_at": _utc_now(),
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

        backend_name = (opts.backend or cfg.mineru.backend or "cloud").strip().lower()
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
        eff_config_file = opts.config_file or cfg.config_path
        eff_cfg = (
            AppConfig.load(config_file=eff_config_file, cli_overrides=cli_overrides)
            if cli_overrides
            else cfg
        )
        backend = get_backend(backend_name, eff_cfg)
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
            ex_extra.update(
                {
                    "app_name": opts.modal_app or eff_cfg.modal.app_name,
                    "function_name": opts.modal_function or eff_cfg.modal.function_name,
                    "tier": opts.modal_tier or opts.colab_tier or opts.local_mode or eff_cfg.modal.tier or "standard",
                    "max_parallel": opts.modal_max_parallel
                    if opts.modal_max_parallel is not None
                    else eff_cfg.modal.max_parallel,
                    "resume": not opts.no_resume,
                    "token_id": eff_cfg.modal.token_id or None,
                    "token_secret": eff_cfg.modal.token_secret or None,
                }
            )
        eff_pages_per_split = (
            opts.pages_per_split
            if opts.pages_per_split is not None
            else (
                25
                if is_colab_remote
                else (eff_cfg.modal.pages_per_split if is_modal else eff_cfg.mineru.pages_per_split)
            )
        )
        eff_timeout = (
            opts.timeout
            if opts.timeout is not None
            else (600 if is_colab_remote else eff_cfg.mineru.timeout)
        )
        ex_opts = ExtractOptions(
            pages_per_split=eff_pages_per_split,
            pages=opts.pages,
            by_chapters=opts.by_chapters,
            merge=opts.merge,
            model_version=opts.mineru_model or eff_cfg.mineru.model_version,
            language=opts.lang or eff_cfg.mineru.language,
            ocr=opts.ocr,
            enable_formula=opts.enable_formula,
            enable_table=opts.enable_table,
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

    if stage == "translate":
        active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
        if active_md is None or not active_md.is_file():
            raise FileNotFoundError(f"Markdown input for translate not found: {active_md}")
        _ensure_images_available(active_md, out_dir)
        eff_target_lang = opts.target_lang or cfg.llm.target_lang or "Vietnamese"
        eff_glossary = opts.glossary_path or (Path(cfg.llm.glossary) if cfg.llm.glossary else None)
        out_md = _derive_translated_path(active_md, out_dir, eff_target_lang)
        ckpt_path = out_md.parent / f".{out_md.name}.translate.jsonl"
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

    if stage == "polish":
        active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
        if active_md is None or not active_md.is_file():
            raise FileNotFoundError(f"Markdown input for polish not found: {active_md}")
        _ensure_images_available(active_md, out_dir)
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
        details: Dict[str, Any] = p_res.to_dict()

        if opts.llm_polish:
            owned_client = llm_client is None
            client = llm_client or _build_llm_client(cfg, opts)
            lp_ckpt = out_md.parent / f".{out_md.name}.llm_polish.jsonl"
            if opts.no_resume and lp_ckpt.is_file():
                lp_ckpt.unlink(missing_ok=True)
            lp_opts = LLMPolishOptions(
                target_lang=opts.target_lang or cfg.llm.target_lang or "Vietnamese",
                max_chars=opts.max_chars or 12000,
                checkpoint_path=lp_ckpt,
            )
            try:
                lp_res = llm_polish_markdown(client, final_text, lp_opts)
            finally:
                if owned_client:
                    client.close()
            final_text = lp_res.text
            warnings.extend(lp_res.warnings)
            details["llm_polish"] = {
                "chunks_total": lp_res.chunks_total,
                "chunks_accepted": lp_res.chunks_accepted,
                "chunks_rejected": lp_res.chunks_rejected,
            }

        out_md.write_text(final_text, encoding="utf-8")
        artifacts["polished_md"] = str(out_md)
        artifacts["active_md"] = str(out_md)
        changed_ops = sum(v for v in p_res.stats.values() if isinstance(v, int))
        return StageOutcome(
            stage=stage,
            status="done",
            output_path=out_md,
            message=(
                f"Polished Markdown ({changed_ops} transform(s), "
                f"{len(p_res.floating_figures)} floating-fig alert(s))"
            ),
            warnings=warnings,
            details=details,
        )

    if stage == "audit-images":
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

    if stage == "verify-md":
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

    if stage == "build-html":
        active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
        if active_md is None or not active_md.is_file():
            raise FileNotFoundError(f"Markdown input for build-html not found: {active_md}")
        html_out = _derive_html_path(active_md, out_dir)
        katex_dir = opts.katex_dir or (Path(cfg.html.katex_dir) if cfg.html.katex_dir else None)
        eff_theme = opts.theme or cfg.html.theme_default or "dark"
        eff_strict = opts.offline_strict or cfg.html.offline_strict
        renderer = _build_katex_renderer(cfg, katex_dir, opts.auto_install_katex)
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

    if stage == "verify-html":
        html_path = Path(artifacts["html"]) if artifacts["html"] else None
        if html_path is None or not html_path.is_file():
            raise FileNotFoundError(f"HTML input for verify-html not found: {html_path}")
        active_md = Path(artifacts["active_md"]) if artifacts["active_md"] else None
        eff_strict = opts.offline_strict or cfg.html.offline_strict
        gate = _call_verify_html(html_path, md_path=active_md, offline_strict=eff_strict)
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

    raise ValueError(f"Unhandled pipeline stage: {stage!r}")


# ---------------------------------------------------------------------------
# Multi-chapter Book Pipeline Orchestrator
# ---------------------------------------------------------------------------

_GOOGLE_FONTS_HREF = (
    "https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:"
    "ital,wght@0,400;0,500;0,600;0,700;1,400;1,600&amp;"
    "family=JetBrains+Mono:wght@400;500;600&amp;display=swap"
)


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

    # Stage 1: extraction / shared Colab GPU session
    backend: Optional[str] = None
    colab_remote: bool = False
    gpu: str = "L4"
    fallback_gpu: Optional[str] = None
    provision_retry_interval: int = 60
    provision_max_wait: int = 0
    tier: str = "standard"
    session_name: Optional[str] = None
    keep_session: bool = False
    modal_app: Optional[str] = None
    modal_function: Optional[str] = None
    modal_max_parallel: Optional[int] = None
    pages_per_split: Optional[int] = None
    merge: bool = True
    mineru_model: Optional[str] = None
    lang: str = "en"
    ocr: bool = False
    enable_formula: bool = True
    enable_table: bool = True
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


def _chapter_kind_badge(kind: str, number: Optional[str]) -> str:
    if kind == "chapter":
        return f"Chương {number}" if number else "Chương"
    if kind == "appendix":
        return f"Phụ lục {number}" if number else "Phụ lục"
    if kind == "front_matter":
        return "Phần mở đầu"
    if kind == "back_matter":
        return "Phần cuối sách"
    return kind.replace("_", " ").title()


_HTML_H1_RE = re.compile(r"<h1\b[^>]*>(.*?)</h1>", re.IGNORECASE | re.DOTALL)
_HTML_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_MD_FM_TITLE_RE = re.compile(r"^title:\s*[\"']?(.+?)[\"']?\s*$", re.MULTILINE)
_MD_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def _extract_chapter_display_title(item: ChapterPipelineOutcome) -> str:
    """Prefer translated/polished title from built HTML or Markdown over raw manifest title."""
    if item.html_path is not None and item.html_path.is_file():
        try:
            head = item.html_path.read_text(encoding="utf-8", errors="ignore")[:16384]
            for pat in (_HTML_H1_RE, _HTML_TITLE_RE):
                m = pat.search(head)
                if m:
                    raw = html_lib.unescape(_HTML_TAG_STRIP_RE.sub("", m.group(1))).strip()
                    raw = re.sub(r"\s*#\s*$", "", raw).strip()
                    if raw and raw.lower() not in ("ch1", "ch2", "document"):
                        return raw
        except OSError:
            pass

    for md_cand in (item.polished_md, item.translated_md):
        if md_cand is not None and md_cand.is_file():
            try:
                head = md_cand.read_text(encoding="utf-8", errors="ignore")[:4096]
                if head.startswith("---"):
                    end_idx = head.find("\n---", 3)
                    if end_idx != -1:
                        fm_m = _MD_FM_TITLE_RE.search(head[3:end_idx])
                        if fm_m and fm_m.group(1).strip():
                            return fm_m.group(1).strip()
                h1_m = _MD_H1_RE.search(head)
                if h1_m and h1_m.group(1).strip():
                    return h1_m.group(1).strip()
            except OSError:
                pass

    return item.chapter.title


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
            pol_md = _find_existing_chapter_input(ch_dir, ch.slug, "build-html")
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


def build_book_index_html(
    manifest: BookManifest,
    chapter_outcomes: Sequence[ChapterPipelineOutcome],
    out_dir: Path,
    *,
    theme: str = "dark",
    offline_strict: bool = False,
) -> Path:
    """Generate an offline ``index.html`` landing page linking all built chapter HTMLs.

    Matches the Catppuccin Dark / Academic Paper Light visual language of
    ``mineru_md.html.builder`` with zero external JS dependencies.
    """
    dest_dir = nfc_path(out_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    index_path = dest_dir / "index.html"

    theme_default = "light" if (theme or "").strip().lower() == "light" else "dark"
    authors_str = ", ".join(manifest.authors)
    total_selected_pages = sum(c.chapter.page_count for c in chapter_outcomes)
    ready_count = sum(1 for c in chapter_outcomes if c.html_path is not None and c.html_path.is_file())
    storage_key = f"mineru-book-index-theme:{manifest.book_title[:40]}"
    storage_key_json = json.dumps(storage_key, ensure_ascii=False).replace("</", "<\\/")

    fonts_block = ""
    if not offline_strict:
        fonts_block = (
            '  <link rel="preconnect" href="https://fonts.googleapis.com">\n'
            '  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
            f'  <link rel="stylesheet" href="{_GOOGLE_FONTS_HREF}">\n'
        )

    cards_html: List[str] = []
    for item in chapter_outcomes:
        ch = item.chapter
        badge = _chapter_kind_badge(ch.kind, ch.number)
        pages_text = f"Trang PDF {ch.start_page_1based}–{ch.end_page_1based} · {ch.page_count} trang"
        href: Optional[str] = None
        if item.html_path is not None:
            try:
                rel = item.html_path.resolve().relative_to(dest_dir)
                href = rel.as_posix()
            except ValueError:
                href = item.html_path.as_posix()

        status_cls = f"status-{item.status}"
        status_label = {
            "done": "Sẵn sàng",
            "failed": "Lỗi",
            "skipped": "Bỏ qua",
            "dry-run": "Dự kiến",
        }.get(item.status, item.status)

        display_title = _extract_chapter_display_title(item)
        title_esc = html_lib.escape(display_title)
        badge_esc = html_lib.escape(badge)
        pages_esc = html_lib.escape(pages_text)
        kind_cls = f"kind-{html_lib.escape(ch.kind)}"
        search_hay = f"{badge} {display_title} {ch.title}".lower()

        inner = (
            f'          <div class="card-top">\n'
            f'            <span class="chapter-badge {kind_cls}">{badge_esc}</span>\n'
            f'            <span class="status-pill {status_cls}">{html_lib.escape(status_label)}</span>\n'
            f'          </div>\n'
            f'          <h2 class="card-title">{title_esc}</h2>\n'
            f'          <div class="card-meta">\n'
            f'            <span>{pages_esc}</span>\n'
            f'            <span class="card-cta">{"Đọc chương →" if href else "Chưa tạo HTML"}</span>\n'
            f'          </div>'
        )
        if href:
            cards_html.append(
                f'        <a class="chapter-card" href="{html_lib.escape(href)}" '
                f'data-search="{html_lib.escape(search_hay)}">\n'
                f"{inner}\n"
                f"        </a>"
            )
        else:
            cards_html.append(
                f'        <div class="chapter-card chapter-card-disabled" '
                f'data-search="{html_lib.escape(search_hay)}">\n'
                f"{inner}\n"
                f"        </div>"
            )

    authors_html = (
        f'        <p class="book-authors">{html_lib.escape(authors_str)}</p>\n' if authors_str else ""
    )

    page_html = f"""<!DOCTYPE html>
<html lang="vi" data-theme="{theme_default}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{html_lib.escape(manifest.book_title)} — Mục lục sách</title>
  <script>
    (function() {{
      try {{
        var t = localStorage.getItem({storage_key_json});
        if (t === 'light' || t === 'dark') {{
          document.documentElement.setAttribute('data-theme', t);
        }}
      }} catch (e) {{}}
    }})();
  </script>
{fonts_block}  <style>
    :root {{
      --font-sans: 'Be Vietnam Pro', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --radius-md: 12px;
      --radius-lg: 16px;
      --transition: 0.2s cubic-bezier(0.22, 1, 0.36, 1);
    }}
    [data-theme="dark"] {{
      --bg-page: #11151d;
      --bg-surface: #171c27;
      --bg-elevated: #1d2433;
      --text-primary: #e6edf6;
      --text-secondary: #a6b4c8;
      --text-muted: #7c8ca3;
      --text-heading: #f4f8fd;
      --accent: #7dd3fc;
      --accent-purple: #c4b5fd;
      --accent-emerald: #6ee7b7;
      --accent-amber: #fcd34d;
      --accent-rose: #fda4af;
      --border: #263044;
      --topbar-bg: rgba(17, 21, 29, 0.9);
      --shadow-sm: 0 4px 16px rgba(0, 0, 0, 0.32);
    }}
    [data-theme="light"] {{
      --bg-page: #f8fafc;
      --bg-surface: #ffffff;
      --bg-elevated: #f1f5f9;
      --text-primary: #1e293b;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --text-heading: #0f172a;
      --accent: #1d4ed8;
      --accent-purple: #6d28d9;
      --accent-emerald: #047857;
      --accent-amber: #b45309;
      --accent-rose: #be123c;
      --border: #dbe3ee;
      --topbar-bg: rgba(255, 255, 255, 0.92);
      --shadow-sm: 0 2px 10px rgba(15, 23, 42, 0.06);
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: var(--font-sans);
      background: var(--bg-page);
      color: var(--text-primary);
      line-height: 1.6;
      min-height: 100vh;
    }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      padding: 0.75rem 1.5rem;
      background: var(--topbar-bg);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
    }}
    .brand {{ font-weight: 700; color: var(--text-heading); font-size: 0.98rem; }}
    .icon-btn {{
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      padding: 0.42rem 0.85rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg-surface);
      color: var(--text-primary);
      font: inherit;
      font-size: 0.86rem;
      cursor: pointer;
      transition: border-color var(--transition), transform var(--transition);
    }}
    .icon-btn:hover {{ border-color: var(--accent); }}
    .container {{ max-width: 1040px; margin: 0 auto; padding: 2.25rem 1.5rem 4rem; }}
    .hero {{
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 1.85rem 2rem;
      box-shadow: var(--shadow-sm);
      margin-bottom: 1.75rem;
    }}
    .eyebrow {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--accent);
      font-weight: 600;
      margin-bottom: 0.4rem;
    }}
    .hero h1 {{
      margin: 0 0 0.45rem;
      font-size: clamp(1.5rem, 2.8vw, 2.15rem);
      color: var(--text-heading);
      line-height: 1.25;
    }}
    .book-authors {{ margin: 0 0 1rem; color: var(--text-secondary); font-size: 1rem; }}
    .stats-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      margin-bottom: 1.15rem;
    }}
    .stat-chip {{
      font-family: var(--font-mono);
      font-size: 0.8rem;
      padding: 0.3rem 0.7rem;
      border-radius: 999px;
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      color: var(--text-secondary);
    }}
    .filter-input {{
      width: 100%;
      max-width: 420px;
      padding: 0.58rem 0.9rem;
      border-radius: 9px;
      border: 1px solid var(--border);
      background: var(--bg-page);
      color: var(--text-primary);
      font: inherit;
      font-size: 0.92rem;
    }}
    .filter-input:focus {{ outline: 2px solid var(--accent); outline-offset: 1px; }}
    .chapter-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(295px, 1fr));
      gap: 1rem;
    }}
    .chapter-card {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 0.75rem;
      text-decoration: none;
      color: inherit;
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 1.15rem 1.25rem;
      box-shadow: var(--shadow-sm);
      transition: transform var(--transition), border-color var(--transition);
    }}
    a.chapter-card:hover {{
      transform: translateY(-2px);
      border-color: var(--accent);
    }}
    .chapter-card-disabled {{ opacity: 0.68; }}
    .card-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
    }}
    .chapter-badge {{
      font-family: var(--font-mono);
      font-size: 0.76rem;
      font-weight: 600;
      padding: 0.2rem 0.55rem;
      border-radius: 6px;
      background: var(--bg-elevated);
      color: var(--accent);
    }}
    .kind-appendix {{ color: var(--accent-purple); }}
    .kind-front_matter, .kind-back_matter {{ color: var(--text-secondary); }}
    .status-pill {{
      font-size: 0.74rem;
      font-weight: 600;
      padding: 0.16rem 0.5rem;
      border-radius: 999px;
      border: 1px solid var(--border);
    }}
    .status-done {{ color: var(--accent-emerald); }}
    .status-failed {{ color: var(--accent-rose); }}
    .status-dry-run {{ color: var(--accent-amber); }}
    .card-title {{
      margin: 0;
      font-size: 1.02rem;
      color: var(--text-heading);
      line-height: 1.4;
    }}
    .card-meta {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      font-size: 0.82rem;
      color: var(--text-muted);
      border-top: 1px solid var(--border);
      padding-top: 0.65rem;
    }}
    .card-cta {{ color: var(--accent); font-weight: 600; white-space: nowrap; }}
    .footer {{
      margin-top: 2.5rem;
      text-align: center;
      font-size: 0.82rem;
      color: var(--text-muted);
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">{html_lib.escape(manifest.book_title)}</div>
    <button type="button" id="theme-toggle" class="icon-btn" aria-label="Chuyển giao diện sáng/tối">
      <span id="theme-label">{'Sáng' if theme_default == 'dark' else 'Tối'}</span>
    </button>
  </header>
  <main class="container">
    <section class="hero">
      <div class="eyebrow">Thư viện giáo trình Offline MathML</div>
      <h1>{html_lib.escape(manifest.book_title)}</h1>
{authors_html}      <div class="stats-row">
        <span class="stat-chip">{len(chapter_outcomes)} chương/mục</span>
        <span class="stat-chip">{ready_count} HTML sẵn sàng</span>
        <span class="stat-chip">{total_selected_pages} / {manifest.total_pages} trang PDF</span>
        <span class="stat-chip">Phương pháp: {html_lib.escape(manifest.detection_method)}</span>
      </div>
      <input type="search" id="chapter-filter" class="filter-input" placeholder="Lọc theo tên chương hoặc số chương..." aria-label="Lọc chương">
    </section>
    <section class="chapter-grid" id="chapter-grid">
{chr(10).join(cards_html)}
    </section>
    <footer class="footer">
      Tạo bởi <code>mineru-pdf-markdown</code> · 100% HTML5 + MathML ngoại tuyến
    </footer>
  </main>
  <script>
    (function() {{
      var root = document.documentElement;
      var btn = document.getElementById('theme-toggle');
      var lbl = document.getElementById('theme-label');
      function syncLabel() {{
        var cur = root.getAttribute('data-theme') || 'dark';
        if (lbl) lbl.textContent = cur === 'dark' ? 'Sáng' : 'Tối';
      }}
      syncLabel();
      if (btn) {{
        btn.addEventListener('click', function() {{
          var next = (root.getAttribute('data-theme') === 'dark') ? 'light' : 'dark';
          root.setAttribute('data-theme', next);
          try {{ localStorage.setItem({storage_key_json}, next); }} catch (e) {{}}
          syncLabel();
        }});
      }}
      var input = document.getElementById('chapter-filter');
      var cards = document.querySelectorAll('#chapter-grid .chapter-card');
      if (input) {{
        input.addEventListener('input', function() {{
          var q = (input.value || '').trim().toLowerCase();
          cards.forEach(function(card) {{
            var hay = card.getAttribute('data-search') || '';
            card.style.display = (!q || hay.indexOf(q) !== -1) ? '' : 'none';
          }});
        }});
      }}
    }})();
  </script>
</body>
</html>
"""
    index_path.write_text(page_html, encoding="utf-8", newline="\n")
    return index_path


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


def _find_existing_chapter_input(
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

    lang_suf = _lang_suffix(target_lang) if target_lang else None

    if start_stage in ("build-html", "verify-md", "audit-images"):
        # Tier 1: Polished textbook notes (including Neon-renamed `Chương N - ...md`)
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

    When ``backend == "colab"`` and ``colab_remote=True``, all selected chapters
    are extracted in **one shared Google Colab GPU session** via
    :func:`mineru_md.extract.run_mineru_on_colab` (with guaranteed session shutdown
    unless ``keep_session=True``), followed by per-chapter Stages 2–4 with
    checkpoint resume and an optional ``index.html`` landing page.
    """
    t_total = time.monotonic()
    manifest_src = nfc_path(opts.manifest_path).expanduser().resolve() if opts.manifest_path else None
    pdf_path = nfc_path(opts.pdf_path).expanduser().resolve() if opts.pdf_path else None

    if pdf_path is not None and not pdf_path.is_file():
        raise FileNotFoundError(f"Book PDF not found: {pdf_path}")
    if pdf_path is None and (manifest_src is None or not manifest_src.is_file()):
        raise FileNotFoundError("Book pipeline requires a PDF path or an existing --manifest file.")

    start_stage = _validate_stage_name(opts.from_stage, "--from") if opts.from_stage else PIPELINE_STAGES[0]
    end_stage = _validate_stage_name(opts.to_stage, "--to") if opts.to_stage else PIPELINE_STAGES[-1]
    from_idx = PIPELINE_STAGES.index(start_stage)
    to_idx = PIPELINE_STAGES.index(end_stage)
    if from_idx > to_idx:
        raise ValueError(f"--from stage {start_stage!r} comes after --to stage {end_stage!r}.")
    skips = {_validate_stage_name(s, "--skip") for s in (opts.skip_stages or [])}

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

    backend_name = (opts.backend or cfg.mineru.backend or "cloud").strip().lower()
    use_shared_colab = (
        from_idx <= PIPELINE_STAGES.index("convert") <= to_idx
        and "convert" not in skips
        and backend_name == "colab"
        and opts.colab_remote
    )
    use_batch_modal = (
        from_idx <= PIPELINE_STAGES.index("convert") <= to_idx
        and "convert" not in skips
        and backend_name == "modal"
    )

    warnings: List[str] = list(manifest.warnings)

    # Dry-run planning mode (zero filesystem / API / VM side effects)
    if opts.dry_run:
        active_stages = [
            s for i, s in enumerate(PIPELINE_STAGES) if from_idx <= i <= to_idx and s not in skips
        ]
        gpu_desc = f"{opts.gpu}->{opts.fallback_gpu}" if opts.fallback_gpu else opts.gpu
        if use_shared_colab:
            backend_desc = f"colab-remote ({gpu_desc}/{opts.tier}, 1 shared VM)"
        elif use_batch_modal:
            eff_modal_app = opts.modal_app or cfg.modal.app_name
            eff_modal_par = (
                opts.modal_max_parallel
                if opts.modal_max_parallel is not None
                else cfg.modal.max_parallel
            )
            backend_desc = f"modal (L4/{opts.tier}, app={eff_modal_app}, max_parallel={eff_modal_par})"
        else:
            backend_desc = backend_name
        dry_outcomes: List[ChapterPipelineOutcome] = []
        for ch in selected:
            ch_dir = chapters_root / ch.slug
            msg = (
                f"Would run {' -> '.join(active_stages)} "
                f"[backend={backend_desc}, provider={opts.provider or cfg.llm.provider}]"
            )
            dry_outcomes.append(
                ChapterPipelineOutcome(
                    chapter=ch,
                    status="dry-run",
                    output_dir=ch_dir,
                    pdf_path=pdfs_dir / ch.pdf_filename,
                    message=msg,
                )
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

    convert_active = (from_idx <= PIPELINE_STAGES.index("convert") <= to_idx) and ("convert" not in skips)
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

    # Optional batch Stage 1 extraction (shared Colab GPU VM OR parallel Modal Serverless L4)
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
        colab_opts = _make_colab_run_options(
            gpu=opts.gpu,
            fallback_gpu=opts.fallback_gpu,
            provision_retry_interval=opts.provision_retry_interval,
            provision_max_wait=opts.provision_max_wait,
            tier=opts.tier,
            language=opts.lang,
            session_name=opts.session_name,
            keep_session=opts.keep_session,
            pages_per_split=opts.pages_per_split if opts.pages_per_split is not None else 25,
            merge=opts.merge,
            legacy_img_names=opts.legacy_img_names,
            timeout_per_part=opts.timeout if opts.timeout is not None else 600,
            resume=not opts.no_resume,
        )
        try:
            remote_res = run_mineru_on_colab(ordered_pdfs, chapters_root, opts=colab_opts)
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
            # Salvage any chapters that already finished with a `.done` marker & Markdown on disk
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
        eff_modal_par = (
            opts.modal_max_parallel
            if opts.modal_max_parallel is not None
            else cfg.modal.max_parallel
        )
        modal_opts = _make_modal_run_options(
            app_name=eff_modal_app,
            function_name=eff_modal_fn,
            tier=opts.tier,
            language=opts.lang,
            pages_per_split=opts.pages_per_split
            if opts.pages_per_split is not None
            else cfg.modal.pages_per_split,
            max_parallel=eff_modal_par,
            resume=not opts.no_resume,
            merge=opts.merge,
            legacy_img_names=opts.legacy_img_names,
            flat_output=False,
            token_id=cfg.modal.token_id or None,
            token_secret=cfg.modal.token_secret or None,
        )
        try:
            modal_res = run_mineru_on_modal(ordered_pdfs, chapters_root, opts=modal_opts)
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
            # Salvage any chapters that already finished with a `.done` marker & Markdown on disk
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
                    f"Extracted via Modal Serverless L4 ({modal_app_actual}/{opts.tier})"
                    if use_batch_modal
                    else f"Extracted via shared Colab GPU ({colab_gpu_actual}/{opts.tier})"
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
            existing_input = _find_existing_chapter_input(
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

        raw_md_out = Path(p_res.artifacts["raw_md"]) if p_res.artifacts.get("raw_md") else batch_raw_by_slug.get(ch.slug)
        tr_md_out = Path(p_res.artifacts["translated_md"]) if p_res.artifacts.get("translated_md") else None
        pol_md_out = Path(p_res.artifacts["polished_md"]) if p_res.artifacts.get("polished_md") else None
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


__all__ = [
    "PIPELINE_STAGES",
    "PIPELINE_STATE_FILENAME",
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
    "run_book_pipeline",
]
