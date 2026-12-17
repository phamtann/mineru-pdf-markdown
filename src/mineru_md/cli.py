"""Unified CLI entrypoint for ``mineru-pdf-markdown`` (``mineru-md`` / ``mineru_tool.py``)."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rich.markup import escape as rich_escape
from rich.table import Table

from mineru_md import __version__
from mineru_md.config import AppConfig
from mineru_md.doctor import run_doctor
from mineru_md.extract import (
    DEFAULT_MODAL_APP_NAME,
    DEFAULT_MODAL_WORKER_PATH,
    VALID_COLAB_GPUS,
    VALID_COLAB_TIERS,
    VALID_LOCAL_MODES,
    VALID_REMOTE_COLAB_GPUS,
    BookManifest,
    ColabRunnerError,
    ColabRunOptions,
    ConsolidateOptions,
    EncryptedPdfError,
    ExtractOptions,
    InvalidPageRangeError,
    LocalMinerUError,
    MinerUApiError,
    ModalRunnerError,
    ModalRunOptions,
    check_colab_auth,
    check_modal_status,
    deploy_modal_worker,
    generate_colab_notebook,
    get_backend,
    ingest_colab_output,
    merge_pdf,
    plan_book_chapters,
    run_mineru_on_colab,
    run_mineru_on_modal,
    split_book_from_manifest,
    split_pdf,
)
from mineru_md.html import HtmlBuildOptions, KaTeXRenderError, build_html
from mineru_md.llm import (
    PROVIDER_PRESETS,
    VALID_THINKING_LEVELS,
    LLMClient,
    LLMError,
)
from mineru_md.logging_utils import (
    get_console,
    log_error,
    log_info,
    log_success,
    log_warn,
    nfc_path,
    setup_console,
    write_json_report,
)
from mineru_md.pipeline import (
    PIPELINE_STAGES,
    BookPipelineOptions,
    PipelineOptions,
    _build_katex_renderer,
    _call_verify_html,
    _ensure_images_available,
    _lang_suffix,
    _make_colab_run_options,
    _make_modal_run_options,
    run_book_pipeline,
    run_pipeline,
)
from mineru_md.polish import (
    CLEAN_HEAD_CHARS,
    FrontmatterOptions,
    ImageAuditOptions,
    LLMPolishOptions,
    PolishOptions,
    audit_images,
    clean_before_toc,
    llm_fix_markdown,
    llm_polish_markdown,
    polish_markdown,
    safe_rename_with_backlinks,
)
from mineru_md.translate import (
    BUILTIN_DOMAINS,
    TranslateOptions,
    estimate_translation,
    translate_markdown,
)
from mineru_md.verify import GateReport, verify_html, verify_markdown

PROVIDER_CHOICES = tuple(PROVIDER_PRESETS.keys())
FALLBACK_COLAB_GPU_CHOICES = ("L4", "A100", "H100", "T4")


def _parse_gpu_choice(value: str) -> str:
    return value.strip().upper()


def _parse_csv_list(values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not values:
        return None
    out: List[str] = []
    for item in values:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out or None


def _add_llm_common_args(
    parser: argparse.ArgumentParser,
    *,
    include_translate_args: bool = False,
    include_chunk_args: bool = True,
    default_max_chars: Optional[int] = None,
) -> None:
    parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default=None,
        help=f"LLM provider preset (default from config/env: deepseek). Choices: {', '.join(PROVIDER_CHOICES)}.",
    )
    parser.add_argument("--model", default=None, help="Override LLM model ID.")
    parser.add_argument("--api-key", dest="llm_api_key", default=None, help="Override LLM API key.")
    parser.add_argument("--base-url", dest="llm_base_url", default=None, help="Override LLM OpenAI-compatible base URL.")
    # Backward-compatible legacy aliases from mineru_tool.py
    parser.add_argument(
        "--openai-key",
        dest="openai_key",
        default=None,
        help="Legacy alias for --api-key (backward compatibility with mineru_tool.py).",
    )
    parser.add_argument(
        "--openai-base-url",
        dest="openai_base_url",
        default=None,
        help="Legacy alias for --base-url (backward compatibility with mineru_tool.py).",
    )
    if include_chunk_args:
        parser.add_argument(
            "--max-chars",
            type=int,
            default=default_max_chars,
            help="Max characters per chunk.",
        )
    parser.add_argument("--max-tokens", type=int, default=None, help="Max output tokens per LLM call.")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    if include_chunk_args:
        parser.add_argument("--no-resume", action="store_true", help="Ignore/clear existing checkpoints and start fresh.")

    if include_translate_args:
        parser.add_argument("--target-lang", default=None, help="Target language (default from config: Vietnamese).")
        parser.add_argument("--workers", type=int, default=None, help="Concurrent worker threads (default: provider preset).")
        parser.add_argument("--rpm", type=int, default=None, help="Optional requests-per-minute rate limit.")
        parser.add_argument(
            "--thinking-level",
            choices=VALID_THINKING_LEVELS,
            default=None,
            help="Thinking level for Gemini models (minimal|low|medium|high).",
        )
        parser.add_argument(
            "--domain",
            choices=BUILTIN_DOMAINS,
            default=None,
            help="Built-in terminology domain glossary (vlsi|cs|general).",
        )
        parser.add_argument(
            "--glossary",
            default=None,
            help="Path to custom glossary file (YAML, JSON, or Markdown table/list).",
        )
        parser.add_argument(
            "--keep-checkpoint",
            action="store_true",
            help="Keep JSONL chunk checkpoint after completion.",
        )


def _resolve_llm_args(
    args: argparse.Namespace, cfg: AppConfig
) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """Resolve ``(provider, api_key, base_url, model)`` honoring legacy ``--openai-*`` aliases."""
    explicit_provider = getattr(args, "provider", None)
    openai_key = getattr(args, "openai_key", None)
    openai_base_url = getattr(args, "openai_base_url", None)
    llm_api_key = getattr(args, "llm_api_key", None)
    llm_base_url = getattr(args, "llm_base_url", None)
    explicit_model = getattr(args, "model", None)

    # If legacy --openai-base-url is supplied without --provider, route through custom preset
    if explicit_provider:
        provider = explicit_provider
    elif openai_base_url and not llm_base_url:
        provider = "custom"
    else:
        provider = cfg.llm.provider or "deepseek"

    cfg_key, cfg_base, cfg_model = cfg.resolve_llm_endpoint(provider)
    api_key = llm_api_key or openai_key or cfg_key or None
    base_url = llm_base_url or openai_base_url or cfg_base or None
    model = explicit_model or cfg_model or None
    return provider, api_key, base_url, model


def _build_llm_client_from_args(args: argparse.Namespace, cfg: AppConfig) -> LLMClient:
    provider, api_key, base_url, model = _resolve_llm_args(args, cfg)
    return LLMClient.from_preset(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=getattr(args, "temperature", None)
        if getattr(args, "temperature", None) is not None
        else cfg.llm.temperature,
        max_tokens=getattr(args, "max_tokens", None)
        if getattr(args, "max_tokens", None) is not None
        else cfg.llm.max_tokens,
        thinking_level=getattr(args, "thinking_level", None) or cfg.resolve_thinking_level(provider),
        rpm=getattr(args, "rpm", None) if getattr(args, "rpm", None) is not None else cfg.llm.rpm,
    )


def _render_gate_report(title: str, report: GateReport) -> None:
    console = get_console()
    table = Table(title=rich_escape(title), show_lines=False)
    table.add_column("Check", style="bold cyan")
    table.add_column("Severity", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Message")

    for chk in report.checks:
        if chk.passed:
            status = "[green]PASS[/green]"
        elif chk.severity == "error":
            status = "[bold red]FAIL[/bold red]"
        else:
            status = "[yellow]WARN[/yellow]"
        msg = chk.message
        if chk.details and not chk.passed:
            preview = "; ".join(chk.details[:3])
            if len(chk.details) > 3:
                preview += f" (+{len(chk.details) - 3} more)"
            msg = f"{msg} — {preview}" if msg else preview
        table.add_row(
            rich_escape(chk.name),
            rich_escape(chk.severity),
            status,
            rich_escape(msg) if msg else "-",
        )

    console.print(table)
    overall = "[green]PASS[/green]" if report.passed else "[bold red]FAIL[/bold red]"
    console.print(
        f"Gate result: {overall} ({len(report.errors)} error(s), {len(report.warnings)} warning(s))"
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct and return the top-level CLI :class:`argparse.ArgumentParser`."""
    parser = argparse.ArgumentParser(
        prog="mineru-md",
        description=(
            "End-to-end PDF -> Markdown -> Translated Obsidian Textbook -> "
            "Offline MathML HTML pipeline powered by MinerU."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", dest="config_file", default=None, help="Path to optional mineru-md.toml.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors in terminal output.")
    parser.add_argument("--quiet", action="store_true", help="Suppress non-error informational output.")
    parser.add_argument("--debug", action="store_true", help="Show full tracebacks on unexpected errors.")

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. doctor
    p_doc = sub.add_parser("doctor", help="Check Python/venv, JS runtime, KaTeX cache, GPU VRAM, MinerU, and API keys.")
    p_doc.add_argument("--check-network", action="store_true", help="Probe remote MinerU / LLM endpoints.")
    p_doc.add_argument("--install-katex", action="store_true", help="Install/bootstrap KaTeX into external cache.")
    p_doc.add_argument("--json-report", default=None, help="Write diagnostics JSON report to path.")
    p_doc.set_defaults(func=_cmd_doctor)

    # 2. convert
    p_conv = sub.add_parser("convert", help="Stage 1: Extract PDF to Markdown + deduplicated images/.")
    p_conv.add_argument("input", help="Input PDF path.")
    p_conv.add_argument("-o", "--output-dir", default=None, help="Output directory (default: <stem>_mineru).")
    p_conv.add_argument("--backend", choices=("cloud", "local", "colab", "modal"), default=None, help="Extraction backend.")
    p_conv.add_argument("--pages-per-split", type=int, default=None, help="Max pages per PDF part (default: 100).")
    p_conv.add_argument("--pages", default=None, help="Page range spec, e.g. '1-50,100-120'.")
    p_conv.add_argument("--by-chapters", action="store_true", help="Split PDF by top-level outline bookmarks.")
    mg = p_conv.add_mutually_exclusive_group()
    mg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge parts into one .md (default).")
    mg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep per-part .md files separate.")
    p_conv.add_argument("--model", dest="mineru_model", default=None, help="MinerU model version (vlm|pipeline|MinerU-HTML).")
    p_conv.add_argument("--lang", default=None, help="Document language hint (ch|en|...).")
    p_conv.add_argument("--ocr", action="store_true", help="Force OCR on pages.")
    p_conv.add_argument("--no-formula", action="store_true", help="Disable formula recognition.")
    p_conv.add_argument("--no-table", action="store_true", help="Disable table recognition.")
    p_conv.add_argument("--local-mode", choices=VALID_LOCAL_MODES, default=None, help="Local MinerU 4.4+ parsing mode.")
    p_conv.add_argument("--local-url", default=None, help="Local MinerU HTTP server URL.")
    p_conv.add_argument("--timeout", type=int, default=None, help="Polling timeout in seconds.")
    p_conv.add_argument("--poll-interval", type=int, default=None, help="Polling interval in seconds.")
    p_conv.add_argument("--workers", type=int, default=None, help="Concurrent upload/download workers.")
    p_conv.add_argument("--no-resume", action="store_true", help="Ignore saved .convert_state.json checkpoint.")
    p_conv.add_argument("--keep-temp", action="store_true", help="Keep temporary split PDFs and downloaded ZIPs.")
    p_conv.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_conv.add_argument("--api-key", default=None, help="Override MINERU_API_KEY.")
    p_conv.add_argument("--base-url", default=None, help="Override MINERU_BASE_URL.")
    p_conv.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_conv.add_argument("--remote", "--colab-remote", dest="remote", action="store_true", help="With --backend colab, run MinerU remotely on Colab GPU.")
    p_conv.add_argument("--gpu", choices=VALID_REMOTE_COLAB_GPUS, default="L4", help="Colab GPU for --backend colab --remote (default: L4).")
    p_conv.add_argument("--fallback-gpu", type=_parse_gpu_choice, choices=FALLBACK_COLAB_GPU_CHOICES, default=None, help="Optional fallback Colab GPU on HTTP 503 (e.g. A100; default: None — retry primary GPU, never downgrade to T4).")
    p_conv.add_argument("--provision-retry-interval", type=int, default=60, help="Seconds between Colab GPU HTTP 503 provisioning retries (default: 60).")
    p_conv.add_argument("--tier", choices=VALID_COLAB_TIERS, default=None, help="MinerU 4.4+ tier for remote Colab or Modal (standard|advanced|basic|flash).")
    p_conv.add_argument("--session", dest="colab_session", default=None, help="Optional Colab session name to create/reuse.")
    p_conv.add_argument("--keep-session", action="store_true", help="Keep Colab VM running after extraction finishes.")
    p_conv.add_argument("--modal-app", default=None, help="Modal app name for --backend modal (default from config: mineru-pdf-markdown).")
    p_conv.add_argument("--modal-max-parallel", type=int, default=None, help="Max concurrent Modal L4 containers (default: 4).")
    p_conv.add_argument("--json-report", default=None, help="Write extraction summary JSON report.")
    p_conv.set_defaults(func=_cmd_convert)

    # 3. split
    p_split = sub.add_parser("split", help="Split a PDF by page count, page ranges, or chapter bookmarks.")
    p_split.add_argument("input", help="Input PDF path.")
    p_split.add_argument("--pages-per-split", type=int, default=100, help="Pages per split part (default: 100).")
    p_split.add_argument("--pages", default=None, help="Page range spec (e.g. '1-30,45-60').")
    p_split.add_argument("--by-chapters", action="store_true", help="Split by PDF outline chapters.")
    p_split.add_argument("-o", "--output-dir", default=None, help="Output directory for split PDFs.")
    p_split.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_split.set_defaults(func=_cmd_split)

    # 4. merge
    p_merge = sub.add_parser("merge", help="Merge multiple PDF files into a single PDF in order.")
    p_merge.add_argument("inputs", nargs="+", help="Input PDF paths in merge order.")
    p_merge.add_argument("-o", "--output", required=True, help="Output merged PDF path.")
    p_merge.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_merge.set_defaults(func=_cmd_merge)

    # 5. colab (generate | ingest | run | status)
    p_colab = sub.add_parser("colab", help="Google Colab GPU helpers (generate notebook / ingest ZIP / automated remote run / status).")
    colab_sub = p_colab.add_subparsers(dest="colab_command", required=True)

    p_cgen = colab_sub.add_parser("generate", help="Generate a ready-to-run MinerU 4.4+ Colab .ipynb notebook.")
    p_cgen.add_argument("-o", "--output", default="mineru_colab.ipynb", help="Output .ipynb path.")
    p_cgen.add_argument("--gpu", choices=VALID_COLAB_GPUS, default="L4", help="Target Colab GPU (default: L4).")
    p_cgen.add_argument("--tier", choices=VALID_COLAB_TIERS, default="standard", help="MinerU 4.4+ parsing tier.")
    p_cgen.add_argument("--drive-input", default="/content/drive/MyDrive/mineru_in", help="Google Drive input folder.")
    p_cgen.add_argument("--drive-output", default="/content/drive/MyDrive/mineru_out", help="Google Drive output folder.")
    p_cgen.add_argument("--lang", default="ch", help="Document language hint (default: ch).")
    p_cgen.add_argument("--pages-per-split", type=int, default=25, help="Pages per split inside notebook (default: 25).")
    p_cgen.set_defaults(func=_cmd_colab_generate)

    p_cing = colab_sub.add_parser("ingest", help="Ingest a Colab output ZIP or directory into consolidated Markdown + images/.")
    p_cing.add_argument("source", help="Path to Colab output .zip or extracted directory.")
    p_cing.add_argument("-o", "--output-dir", default=None, help="Output directory (default: <stem>_mineru).")
    cmg = p_cing.add_mutually_exclusive_group()
    cmg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge parts into one .md (default).")
    cmg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep per-part .md files separate.")
    p_cing.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_cing.add_argument("--json-report", default=None, help="Write consolidation JSON report.")
    p_cing.set_defaults(func=_cmd_colab_ingest)

    p_crun = colab_sub.add_parser("run", help="Run MinerU 4.4+ remotely on a Google Colab GPU VM via google-colab-cli.")
    p_crun.add_argument("inputs", nargs="+", help="One or more PDF files or directories containing PDFs.")
    p_crun.add_argument("-o", "--output-dir", required=True, help="Output directory for consolidated per-PDF Markdown + images/.")
    p_crun.add_argument("--gpu", choices=VALID_REMOTE_COLAB_GPUS, default="L4", help="Colab GPU runtime (default: L4).")
    p_crun.add_argument("--fallback-gpu", type=_parse_gpu_choice, choices=FALLBACK_COLAB_GPU_CHOICES, default=None, help="Optional fallback Colab GPU on HTTP 503 (e.g. A100; default: None — retry primary GPU, never downgrade to T4).")
    p_crun.add_argument("--provision-retry-interval", type=int, default=60, help="Seconds between Colab GPU HTTP 503 provisioning retries (default: 60).")
    p_crun.add_argument("--tier", choices=VALID_COLAB_TIERS, default="standard", help="MinerU 4.4+ parsing tier (default: standard).")
    p_crun.add_argument("--lang", default="en", help="Document language hint (default: en).")
    p_crun.add_argument("--session", dest="session_name", default=None, help="Colab session name to create or reuse.")
    p_crun.add_argument("--keep-session", action="store_true", help="Keep Colab VM alive after completion (default: always stop).")
    p_crun.add_argument("--pages-per-split", type=int, default=25, help="Max pages per remote MinerU split (default: 25).")
    crmg = p_crun.add_mutually_exclusive_group()
    crmg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge parts into one .md (default).")
    crmg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep per-part .md files separate.")
    p_crun.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_crun.add_argument("--timeout", "--timeout-per-part", dest="timeout", type=int, default=600, help="Timeout per PDF part in seconds (default: 600).")
    p_crun.add_argument("--no-resume", action="store_true", help="Ignore existing .done markers and re-extract all PDFs.")
    p_crun.add_argument("--json-report", default=None, help="Write remote Colab run JSON report.")
    p_crun.set_defaults(func=_cmd_colab_run)

    p_cst = colab_sub.add_parser("status", help="Check google-colab-cli installation, OAuth login, CU balance, and active VMs.")
    p_cst.add_argument("--json-report", default=None, help="Write Colab status JSON report.")
    p_cst.set_defaults(func=_cmd_colab_status)

    # 5a. modal (status | deploy | run)
    p_modal = sub.add_parser("modal", help="Modal Serverless L4 GPU helpers (status / deploy worker / parallel run).")
    modal_sub = p_modal.add_subparsers(dest="modal_command", required=True)

    p_mst = modal_sub.add_parser("status", help="Check Modal SDK installation, token/config auth, and optional deployed worker.")
    p_mst.add_argument("--check-deployed", action="store_true", help="Probe Modal remotely to verify the deployed worker function exists.")
    p_mst.add_argument("--modal-app", default=None, help=f"Modal app name to inspect (default from config: {DEFAULT_MODAL_APP_NAME}).")
    p_mst.add_argument("--json", dest="json_stdout", action="store_true", help="Print status as JSON to stdout (tokens always redacted).")
    p_mst.add_argument("--json-report", default=None, help="Write Modal status JSON report to path.")
    p_mst.set_defaults(func=_cmd_modal_status)

    p_mdep = modal_sub.add_parser("deploy", help="Deploy the Modal Serverless L4 MinerU worker app (1-time setup).")
    p_mdep.add_argument("--worker", default=None, help=f"Path to Modal worker script (default: {DEFAULT_MODAL_WORKER_PATH.name}).")
    p_mdep.add_argument("--timeout", type=int, default=900, help="Deployment timeout in seconds (default: 900).")
    p_mdep.set_defaults(func=_cmd_modal_deploy)

    p_mrun = modal_sub.add_parser("run", help="Run MinerU 4.4+ in parallel on Modal Serverless L4 GPUs.")
    p_mrun.add_argument("inputs", nargs="+", help="One or more PDF files or directories containing PDFs.")
    p_mrun.add_argument("-o", "--output-dir", required=True, help="Output directory for consolidated per-PDF Markdown + images/.")
    p_mrun.add_argument("--tier", choices=VALID_COLAB_TIERS, default="standard", help="MinerU 4.4+ parsing tier (default: standard).")
    p_mrun.add_argument("--lang", default="en", help="Document language hint (default: en).")
    p_mrun.add_argument("--pages-per-split", type=int, default=25, help="Max pages per remote MinerU split (default: 25).")
    p_mrun.add_argument("--max-parallel", type=int, default=4, help="Max concurrent Modal L4 containers (default: 4).")
    p_mrun.add_argument("--modal-app", default=None, help=f"Modal app name (default from config: {DEFAULT_MODAL_APP_NAME}).")
    mrmg = p_mrun.add_mutually_exclusive_group()
    mrmg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge parts into one .md (default).")
    mrmg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep per-part .md files separate.")
    p_mrun.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_mrun.add_argument("--no-resume", action="store_true", help="Ignore existing .done markers and re-extract all PDFs.")
    p_mrun.add_argument("--json-report", default=None, help="Write Modal parallel run JSON report.")
    p_mrun.set_defaults(func=_cmd_modal_run)

    # 5b. book (plan | split | run)
    p_book = sub.add_parser("book", help="Smart textbook chapter planner, manifest splitter, and multi-chapter pipeline.")
    book_sub = p_book.add_subparsers(dest="book_command", required=True)

    p_bplan = book_sub.add_parser("plan", help="Detect textbook chapters (outline / TOC / optional LLM) and preview or save book_manifest.json.")
    p_bplan.add_argument("pdf", help="Input textbook PDF path.")
    p_bplan.add_argument("-o", "--output", default=None, help="Optional output path to save book_manifest.json.")
    p_bplan.add_argument("--book-title", default=None, help="Override inferred book title.")
    p_bplan.add_argument("--authors", action="append", default=None, help="Override inferred authors (comma-separated or repeatable).")
    p_bplan.add_argument("--chapters", default=None, help="Filter chapter selection preview, e.g. '1-9', '1,3,5', 'all'.")
    p_bplan.add_argument("--include-front-matter", action="store_true", help="Include front matter in filtered view.")
    p_bplan.add_argument("--no-appendix", action="store_true", help="Exclude appendices from filtered view.")
    p_bplan.add_argument("--include-back-matter", action="store_true", help="Include back matter in filtered view.")
    p_bplan.add_argument("--llm-toc", action="store_true", help="Enable LLM TOC fallback when PDF outline & deterministic TOC fail.")
    _add_llm_common_args(p_bplan, include_translate_args=False, include_chunk_args=False)
    p_bplan.add_argument("--fallback-pages-per-split", type=int, default=100, help="Fallback chunk size when no TOC exists (default: 100).")
    p_bplan.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_bplan.add_argument("--json-report", default=None, help="Write plan summary JSON report.")
    p_bplan.set_defaults(func=_cmd_book_plan)

    p_bsplit = book_sub.add_parser("split", help="Split selected textbook chapters into clean per-chapter PDFs.")
    p_bsplit.add_argument("pdf", nargs="?", default=None, help="Input textbook PDF path (optional when --manifest is provided).")
    p_bsplit.add_argument("-o", "--output-dir", required=True, help="Output directory for per-chapter PDFs.")
    p_bsplit.add_argument("--manifest", default=None, help="Existing book_manifest.json to split from.")
    p_bsplit.add_argument("--book-title", default=None, help="Override inferred book title.")
    p_bsplit.add_argument("--authors", action="append", default=None, help="Override inferred authors.")
    p_bsplit.add_argument("--chapters", default=None, help="Chapter selection, e.g. '1-9', '1,3,5', 'all'.")
    p_bsplit.add_argument("--include-front-matter", action="store_true", help="Include front matter PDF.")
    p_bsplit.add_argument("--no-appendix", action="store_true", help="Exclude appendix PDFs.")
    p_bsplit.add_argument("--include-back-matter", action="store_true", help="Include back matter PDFs.")
    p_bsplit.add_argument("--llm-toc", action="store_true", help="Enable LLM TOC fallback if planning fresh.")
    _add_llm_common_args(p_bsplit, include_translate_args=False, include_chunk_args=False)
    p_bsplit.add_argument("--fallback-pages-per-split", type=int, default=100, help="Fallback chunk size when no TOC exists.")
    p_bsplit.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_bsplit.add_argument("--dry-run", action="store_true", help="Preview chapters that would be split without writing PDF files.")
    p_bsplit.add_argument("--json-report", default=None, help="Write split summary JSON report.")
    p_bsplit.set_defaults(func=_cmd_book_split)

    p_brun = book_sub.add_parser("run", help="Orchestrate chapter-by-chapter textbook pipeline (Modal Serverless L4 / Colab GPU -> DeepSeek -> Polish -> HTML + index).")
    p_brun.add_argument("pdf", nargs="?", default=None, help="Input textbook PDF path (optional when --manifest is provided).")
    p_brun.add_argument("-o", "--output-dir", required=True, help="Output directory for manifest, split PDFs, chapters/, and optional index.html.")
    p_brun.add_argument("--manifest", default=None, help="Existing book_manifest.json to reuse.")
    p_brun.add_argument("--book-title", default=None, help="Override inferred book title.")
    p_brun.add_argument("--authors", action="append", default=None, help="Override inferred authors.")
    p_brun.add_argument("--chapters", default=None, help="Chapter selection, e.g. '1-9', '1,3,5', 'all'.")
    p_brun.add_argument("--include-front-matter", action="store_true", help="Include front matter.")
    p_brun.add_argument("--no-appendix", action="store_true", help="Exclude appendices.")
    p_brun.add_argument("--include-back-matter", action="store_true", help="Include back matter.")
    p_brun.add_argument("--llm-toc", action="store_true", help="Enable LLM TOC fallback when outline/TOC detection fails.")
    p_brun.add_argument("--fallback-pages-per-split", type=int, default=100, help="Fallback chunk size when no TOC exists.")
    p_brun.add_argument("--backend", choices=("colab", "modal", "cloud", "local"), default=None, help="Stage 1 extraction backend.")
    p_brun.add_argument("--colab-remote", action="store_true", help="With --backend colab, reuse ONE remote Colab GPU VM for all chapters.")
    p_brun.add_argument("--gpu", choices=VALID_REMOTE_COLAB_GPUS, default="L4", help="Colab GPU for --colab-remote (default: L4).")
    p_brun.add_argument("--fallback-gpu", type=_parse_gpu_choice, choices=FALLBACK_COLAB_GPU_CHOICES, default=None, help="Optional fallback Colab GPU on HTTP 503 (e.g. A100; default: None — retry primary GPU, never downgrade to T4).")
    p_brun.add_argument("--provision-retry-interval", type=int, default=60, help="Seconds between Colab GPU HTTP 503 provisioning retries (default: 60).")
    p_brun.add_argument("--tier", choices=VALID_COLAB_TIERS, default="standard", help="MinerU 4.4+ parsing tier (default: standard).")
    p_brun.add_argument("--session", dest="session_name", default=None, help="Optional Colab session name to create or reuse.")
    p_brun.add_argument("--keep-session", action="store_true", help="Keep Colab VM running after extraction finishes.")
    p_brun.add_argument("--modal-app", default=None, help=f"Modal app name for --backend modal (default from config: {DEFAULT_MODAL_APP_NAME}).")
    p_brun.add_argument("--modal-max-parallel", type=int, default=None, help="Max concurrent Modal L4 containers for --backend modal (default: 4).")
    p_brun.add_argument("--pages-per-split", type=int, default=None, help="Max pages per split part (default: 25 for Colab remote / Modal, 100 otherwise).")
    p_brun.add_argument("--lang", default="en", help="MinerU document language hint (default: en).")
    p_brun.add_argument("--mineru-model", default=None, help="MinerU model version (vlm|pipeline).")
    p_brun.add_argument("--ocr", action="store_true", help="Enable OCR in MinerU.")
    p_brun.add_argument("--no-formula", action="store_true", help="Disable formula recognition.")
    p_brun.add_argument("--no-table", action="store_true", help="Disable table recognition.")
    p_brun.add_argument("--local-mode", choices=VALID_LOCAL_MODES, default=None, help="Local MinerU 4.4+ mode.")
    p_brun.add_argument("--local-url", default=None, help="Local MinerU HTTP server URL.")
    p_brun.add_argument("--timeout", type=int, default=None, help="Stage 1 timeout in seconds.")
    p_brun.add_argument("--poll-interval", type=int, default=None, help="Stage 1 cloud polling interval in seconds.")
    p_brun.add_argument("--convert-workers", type=int, default=None, help="Stage 1 concurrent upload/download workers.")
    p_brun.add_argument("--mineru-api-key", default=None, help="Override MINERU_API_KEY.")
    p_brun.add_argument("--mineru-base-url", default=None, help="Override MINERU_BASE_URL.")
    p_brun.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_brun.add_argument("--keep-temp", action="store_true", help="Keep Stage 1 temp files.")
    p_brun.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    _add_llm_common_args(p_brun, include_translate_args=True)
    p_brun.add_argument("--from", dest="from_stage", choices=PIPELINE_STAGES, default=None, help="Start stage (default: convert).")
    p_brun.add_argument("--to", dest="to_stage", choices=PIPELINE_STAGES, default=None, help="End stage (default: verify-html).")
    p_brun.add_argument("--skip", dest="skip_stages", action="append", choices=PIPELINE_STAGES, default=[], help="Stage to skip (repeatable).")
    p_brun.add_argument("--tags", action="append", default=None, help="YAML tags applied to chapters.")
    p_brun.add_argument("--grid-4", choices=("2x2", "1x4"), default="2x2", help="4-panel figure grid layout.")
    p_brun.add_argument("--llm-polish", action="store_true", help="Run optional LLM semantic polish in Stage 3.")
    p_brun.add_argument("--no-frontmatter", action="store_true", help="Skip YAML frontmatter injection.")
    p_brun.add_argument("--vault-root", default=None, help="Vault root for audit-images and verify-md.")
    p_brun.add_argument("--audit-apply", action="store_true", help="Apply destructive image audit changes.")
    p_brun.add_argument("--audit-delete-junk", action="store_true", help="Delete safe junk images during audit.")
    p_brun.add_argument("--theme", choices=("dark", "light"), default=None, help="Default HTML reader theme (default from config: dark).")
    p_brun.add_argument("--offline-strict", action="store_true", help="Strict offline HTML (no external font link).")
    p_brun.add_argument("--katex-dir", default=None, help="Override external KaTeX cache directory.")
    p_brun.add_argument("--no-auto-katex", action="store_true", help="Disable automatic KaTeX installation.")
    p_brun.add_argument("--build-index", action="store_true", help="Generate offline index.html linking all chapter HTMLs.")
    p_brun.add_argument("--state-dir", default=None, help="External directory for pipeline state files (keeps vaults clean).")
    p_brun.add_argument("--fail-fast", action="store_true", help="Stop immediately when a chapter or quality gate fails.")
    p_brun.add_argument("--dry-run", action="store_true", help="Preview multi-chapter plan without writing files or launching VMs.")
    p_brun.add_argument("--json-report", default=None, help="Write BookPipelineResult JSON report.")
    p_brun.set_defaults(func=_cmd_book_run)

    # 6. translate
    p_tr = sub.add_parser("translate", help="Stage 2: High-concurrency LLM Markdown translation with checkpoint/resume.")
    p_tr.add_argument("input", help="Input Markdown file.")
    p_tr.add_argument("-o", "--output", default=None, help="Output translated Markdown file.")
    _add_llm_common_args(p_tr, include_translate_args=True)
    p_tr.add_argument("--dry-run", action="store_true", help="Estimate chunks, tokens, and cost without calling any API.")
    p_tr.add_argument("--json-report", default=None, help="Write translation metrics/estimate JSON report.")
    p_tr.set_defaults(func=_cmd_translate)

    # 7. clean
    p_clean = sub.add_parser("clean", help="Trim front-matter before Table of Contents (or wrap in collapsible callout).")
    p_clean.add_argument("input", help="Input Markdown file.")
    p_clean.add_argument("-o", "--output", default=None, help="Output Markdown path (default: <stem>.cleaned.md).")
    p_clean.add_argument(
        "--wrap-callout",
        action="store_true",
        help="Wrap front-matter in a collapsible > [!info]- callout instead of deleting it.",
    )
    p_clean.add_argument(
        "--callout-title",
        default="Thông tin xuất bản & Phần mở đầu",
        help="Title for --wrap-callout block.",
    )
    p_clean.add_argument(
        "--head-chars",
        type=int,
        default=CLEAN_HEAD_CHARS,
        help=f"Leading characters scanned for TOC boundary (default: {CLEAN_HEAD_CHARS}).",
    )
    p_clean.add_argument("--no-llm", action="store_true", help="Use heuristic TOC detection without calling an LLM.")
    _add_llm_common_args(p_clean, include_translate_args=False, include_chunk_args=False)
    p_clean.set_defaults(func=_cmd_clean)

    # 8. fix
    p_fix = sub.add_parser("fix", help="LLM formatting & broken-Mermaid fixer (preserves images/code/prose).")
    p_fix.add_argument("input", help="Input Markdown file.")
    p_fix.add_argument("-o", "--output", default=None, help="Output Markdown path (default: <stem>.fixed.md).")
    _add_llm_common_args(p_fix, include_translate_args=False, default_max_chars=10000)
    p_fix.add_argument("--json-report", default=None, help="Write fix metrics JSON report.")
    p_fix.set_defaults(func=_cmd_fix)

    # 9. polish
    p_pol = sub.add_parser("polish", help="Stage 3: Deterministic Obsidian textbook polish (+ optional --llm semantic pass).")
    p_pol.add_argument("input", help="Input Markdown file.")
    p_pol.add_argument("-o", "--output", default=None, help="Output Markdown path (default: <stem>.polished.md).")
    p_pol.add_argument("--title", default=None, help="YAML frontmatter title.")
    p_pol.add_argument("--book", default=None, help="YAML frontmatter book name.")
    p_pol.add_argument("--authors", action="append", default=None, help="Authors (comma-separated or repeatable).")
    p_pol.add_argument("--chapter", default=None, help="Chapter number/label.")
    p_pol.add_argument("--source-pages", default=None, help="Source PDF page range (e.g. '402-455').")
    p_pol.add_argument("--tags", action="append", default=None, help="YAML tags (comma-separated or repeatable).")
    p_pol.add_argument("--grid-4", choices=("2x2", "1x4"), default="2x2", help="Layout for 4-panel figure grids.")
    p_pol.add_argument("--llm", action="store_true", help="Run optional semantic LLM polish pass with no-loss guard.")
    p_pol.add_argument("--no-frontmatter", action="store_true", help="Skip YAML frontmatter injection.")
    p_pol.add_argument("--target-lang", default=None, help="Target language for --llm polish (default from config: Vietnamese).")
    _add_llm_common_args(p_pol, include_translate_args=False)
    p_pol.add_argument("--json-report", default=None, help="Write polish report JSON.")
    p_pol.set_defaults(func=_cmd_polish)

    # 10. audit-images
    p_aud = sub.add_parser("audit-images", help="Pillow image audit: missing refs, junk candidates, near-duplicates, sizing.")
    p_aud.add_argument("md_path", help="Markdown file to audit.")
    p_aud.add_argument("--vault-root", default=None, help="Vault root scanned to protect cross-chapter image refs.")
    p_aud.add_argument("--apply", action="store_true", help="Allow destructive actions (required with --delete-junk).")
    p_aud.add_argument("--delete-junk", action="store_true", help="Delete safe junk images (only when --apply is also set).")
    p_aud.add_argument("--json-report", default=None, help="Write image audit JSON report.")
    p_aud.set_defaults(func=_cmd_audit_images)

    # 11. rename
    p_ren = sub.add_parser("rename", help="Safely rename a Markdown chapter & update vault [[wikilinks]] (dry-run by default).")
    p_ren.add_argument("md_path", help="Current Markdown file path.")
    p_ren.add_argument("new_name", help="New filename (e.g. 'Chương 10 - Tên chương.md').")
    p_ren.add_argument("--vault-root", default=None, help="Vault root to scan for [[wikilinks]] (defaults to parent dir).")
    p_ren.add_argument("--apply", action="store_true", help="Execute rename and backlink updates (default is dry-run).")
    p_ren.add_argument("--json-report", default=None, help="Write rename plan/result JSON report.")
    p_ren.set_defaults(func=_cmd_rename)

    # 12. verify-md
    p_vmd = sub.add_parser("verify-md", help="Independent Markdown quality gate (non-zero exit code on failure).")
    p_vmd.add_argument("md_path", help="Markdown file to verify.")
    p_vmd.add_argument("--source", default=None, help="Optional pre-translation source .md for structural parity checks.")
    p_vmd.add_argument("--vault-root", default=None, help="Optional vault root for link verification.")
    p_vmd.add_argument("--json-report", default=None, help="Write GateReport JSON.")
    p_vmd.set_defaults(func=_cmd_verify_md)

    # 13. build-html
    p_bhtml = sub.add_parser("build-html", help="Stage 4: Build offline standalone MathML HTML textbook reader.")
    p_bhtml.add_argument("md_path", help="Polished Markdown file.")
    p_bhtml.add_argument("-o", "--output", default=None, help="Output HTML path (default: <stem>.html).")
    p_bhtml.add_argument("--theme", choices=("dark", "light"), default=None, help="Default reader theme (default from config: dark).")
    p_bhtml.add_argument("--offline-strict", action="store_true", help="Omit Google Fonts link for air-gapped offline HTML.")
    p_bhtml.add_argument("--katex-dir", default=None, help="Override external KaTeX cache directory.")
    p_bhtml.add_argument("--no-auto-katex", action="store_true", help="Do not auto-install KaTeX if missing.")
    p_bhtml.add_argument("--json-report", default=None, help="Write HtmlBuildResult JSON report.")
    p_bhtml.set_defaults(func=_cmd_build_html)

    # 14. verify-html
    p_vhtml = sub.add_parser("verify-html", help="Independent offline HTML quality & parity gate (non-zero exit on fail).")
    p_vhtml.add_argument("html_path", help="Built HTML file to verify.")
    p_vhtml.add_argument("--md", default=None, help="Optional source Markdown file for 100%% parity checks.")
    p_vhtml.add_argument("--offline-strict", action="store_true", help="Fail if any external http(s):// or // URLs are present.")
    p_vhtml.add_argument("--json-report", default=None, help="Write GateReport JSON.")
    p_vhtml.set_defaults(func=_cmd_verify_html)

    # 15. process (backward-compatible clean -> fix -> translate + optional upgrades)
    p_proc = sub.add_parser(
        "process",
        help="Backward-compatible clean -> fix -> translate workflow (+ optional --polish and --build-html).",
    )
    p_proc.add_argument("input", help="Input Markdown file.")
    p_proc.add_argument("-o", "--output", default=None, help="Output Markdown file (default: <stem>.processed.md).")
    p_proc.add_argument("--no-clean", action="store_true", help="Skip clean step.")
    p_proc.add_argument("--no-fix", action="store_true", help="Skip LLM fix step.")
    p_proc.add_argument("--no-translate", action="store_true", help="Skip translation step.")
    p_proc.add_argument("--wrap-callout", action="store_true", help="Wrap front-matter in callout during clean.")
    p_proc.add_argument("--head-chars", type=int, default=CLEAN_HEAD_CHARS, help="Head chars for TOC scan.")
    _add_llm_common_args(p_proc, include_translate_args=True)
    p_proc.add_argument("--polish", action="store_true", help="Run Stage 3 deterministic Obsidian polish after translate.")
    p_proc.add_argument("--build-html", action="store_true", help="Run Stage 4 offline MathML HTML build at the end.")
    p_proc.add_argument("--theme", choices=("dark", "light"), default=None, help="Theme for --build-html (default from config: dark).")
    p_proc.add_argument("--offline-strict", action="store_true", help="Strict offline mode for --build-html.")
    p_proc.add_argument("--json-report", default=None, help="Write process summary JSON report.")
    p_proc.set_defaults(func=_cmd_process)

    # 16. pipeline (full 7-step end-to-end runner)
    p_pipe = sub.add_parser(
        "pipeline",
        help="End-to-end runner: convert -> translate -> polish -> audit-images -> verify-md -> build-html -> verify-html.",
    )
    p_pipe.add_argument("input", nargs="?", default=None, help="Input PDF, Markdown, or HTML file (optional with --from-colab-zip).")
    p_pipe.add_argument("-o", "--output-dir", default=None, help="Output directory.")
    p_pipe.add_argument("--from", dest="from_stage", choices=PIPELINE_STAGES, default=None, help="Start pipeline at stage.")
    p_pipe.add_argument("--to", dest="to_stage", choices=PIPELINE_STAGES, default=None, help="Stop pipeline after stage.")
    p_pipe.add_argument(
        "--skip",
        dest="skip_stages",
        action="append",
        choices=PIPELINE_STAGES,
        default=[],
        help="Stage to skip (repeatable).",
    )
    p_pipe.add_argument("--from-colab-zip", default=None, help="Ingest Colab output ZIP/dir as Stage 1 convert input.")

    # Stage 1 pipeline args
    p_pipe.add_argument("--backend", choices=("cloud", "local", "colab", "modal"), default=None, help="Extraction backend.")
    p_pipe.add_argument("--pages-per-split", type=int, default=None, help="Pages per split for PDF extraction (default: 25 for Colab remote / Modal, 100 otherwise).")
    p_pipe.add_argument("--pages", default=None, help="Page range spec for PDF extraction.")
    p_pipe.add_argument("--by-chapters", action="store_true", help="Split PDF by chapter bookmarks.")
    pmg = p_pipe.add_mutually_exclusive_group()
    pmg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge extracted parts (default).")
    pmg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep extracted parts separate.")
    p_pipe.add_argument("--mineru-model", default=None, help="MinerU model version (vlm|pipeline).")
    p_pipe.add_argument("--lang", default=None, help="MinerU document language.")
    p_pipe.add_argument("--ocr", action="store_true", help="Enable OCR in MinerU.")
    p_pipe.add_argument("--no-formula", action="store_true", help="Disable formula recognition in MinerU.")
    p_pipe.add_argument("--no-table", action="store_true", help="Disable table recognition in MinerU.")
    p_pipe.add_argument("--local-mode", choices=VALID_LOCAL_MODES, default=None, help="Local MinerU 4.4+ mode.")
    p_pipe.add_argument("--local-url", default=None, help="Local MinerU server URL.")
    p_pipe.add_argument("--timeout", type=int, default=None, help="Stage 1 timeout in seconds.")
    p_pipe.add_argument("--poll-interval", type=int, default=None, help="Stage 1 cloud polling interval in seconds.")
    p_pipe.add_argument("--convert-workers", type=int, default=None, help="Stage 1 concurrent upload/download workers.")
    p_pipe.add_argument("--mineru-api-key", default=None, help="Override MINERU_API_KEY.")
    p_pipe.add_argument("--mineru-base-url", default=None, help="Override MINERU_BASE_URL.")
    p_pipe.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_pipe.add_argument("--keep-temp", action="store_true", help="Keep Stage 1 temp files.")
    p_pipe.add_argument("--password", default=None, help="Password for encrypted PDF.")
    p_pipe.add_argument("--colab-remote", action="store_true", help="With --backend colab, run MinerU remotely on Colab GPU.")
    p_pipe.add_argument("--gpu", choices=VALID_REMOTE_COLAB_GPUS, default="L4", help="Colab GPU for --colab-remote (default: L4).")
    p_pipe.add_argument("--fallback-gpu", type=_parse_gpu_choice, choices=FALLBACK_COLAB_GPU_CHOICES, default=None, help="Optional fallback Colab GPU on HTTP 503 (e.g. A100; default: None — retry primary GPU, never downgrade to T4).")
    p_pipe.add_argument("--provision-retry-interval", type=int, default=60, help="Seconds between Colab GPU HTTP 503 provisioning retries (default: 60).")
    p_pipe.add_argument("--tier", choices=VALID_COLAB_TIERS, default=None, help="MinerU 4.4+ tier for remote Colab or Modal.")
    p_pipe.add_argument("--session", dest="colab_session", default=None, help="Optional Colab session name to create/reuse.")
    p_pipe.add_argument("--keep-session", action="store_true", help="Keep Colab VM alive after extraction finishes.")
    p_pipe.add_argument("--modal-app", default=None, help=f"Modal app name for --backend modal (default from config: {DEFAULT_MODAL_APP_NAME}).")
    p_pipe.add_argument("--modal-max-parallel", type=int, default=None, help="Max concurrent Modal L4 containers for --backend modal (default: 4).")

    # Stage 2 pipeline args
    _add_llm_common_args(p_pipe, include_translate_args=True)

    # Stage 3 pipeline args
    p_pipe.add_argument("--title", default=None, help="YAML frontmatter title.")
    p_pipe.add_argument("--book", default=None, help="YAML frontmatter book name.")
    p_pipe.add_argument("--authors", action="append", default=None, help="YAML authors.")
    p_pipe.add_argument("--chapter", default=None, help="YAML chapter label.")
    p_pipe.add_argument("--source-pages", default=None, help="YAML source_pages.")
    p_pipe.add_argument("--tags", action="append", default=None, help="YAML tags.")
    p_pipe.add_argument("--grid-4", choices=("2x2", "1x4"), default="2x2", help="4-panel figure grid layout.")
    p_pipe.add_argument("--llm-polish", action="store_true", help="Run optional LLM semantic polish in Stage 3.")
    p_pipe.add_argument("--no-frontmatter", action="store_true", help="Skip YAML frontmatter injection.")
    p_pipe.add_argument("--vault-root", default=None, help="Vault root for audit-images and verify-md.")
    p_pipe.add_argument("--audit-apply", action="store_true", help="Apply destructive image audit changes.")
    p_pipe.add_argument("--audit-delete-junk", action="store_true", help="Delete safe junk images during audit.")
    p_pipe.add_argument("--source", default=None, help="Original pre-translation Markdown for verify-md parity.")

    # Stage 4 pipeline args
    p_pipe.add_argument("--theme", choices=("dark", "light"), default=None, help="Default HTML reader theme (default from config: dark).")
    p_pipe.add_argument("--offline-strict", action="store_true", help="Strict offline HTML (no external font link).")
    p_pipe.add_argument("--katex-dir", default=None, help="Override external KaTeX cache directory.")
    p_pipe.add_argument("--no-auto-katex", action="store_true", help="Disable automatic KaTeX installation.")

    # Control flags
    p_pipe.add_argument("--state-dir", default=None, help="External directory for pipeline state file (keeps vaults clean).")
    p_pipe.add_argument("--fail-fast", action="store_true", help="Stop immediately when verify-md or verify-html fails.")
    p_pipe.add_argument("--dry-run", action="store_true", help="Preview pipeline plan & cost without executing stages.")
    p_pipe.add_argument("--json-report", default=None, help="Write PipelineResult JSON report.")
    p_pipe.set_defaults(func=_cmd_pipeline)

    return parser


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def _load_cfg(args: argparse.Namespace, overrides: Optional[Dict[str, Any]] = None) -> AppConfig:
    cfg_file = Path(args.config_file) if getattr(args, "config_file", None) else None
    return AppConfig.load(config_file=cfg_file, cli_overrides=overrides)


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    report = run_doctor(
        check_network=args.check_network,
        install_katex=args.install_katex,
        config=cfg,
    )
    report.render(get_console())
    if args.json_report:
        write_json_report(args.json_report, report.to_dict())
        log_info(f"JSON report written to {args.json_report}")
    return 0 if report.ok else 1


def _cmd_convert(args: argparse.Namespace) -> int:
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
    if getattr(args, "modal_max_parallel", None) is not None:
        overrides["modal_max_parallel"] = args.modal_max_parallel
    cfg = _load_cfg(args, overrides=overrides)

    pdf_path = nfc_path(args.input).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    out_dir = (
        nfc_path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else pdf_path.parent / f"{pdf_path.stem}_mineru"
    )
    backend = get_backend(cfg.mineru.backend, cfg)
    extra: Dict[str, Any] = {}
    if cfg.mineru.backend == "colab" and getattr(args, "remote", False):
        extra.update(
            {
                "remote": True,
                "gpu": getattr(args, "gpu", "L4"),
                "fallback_gpu": getattr(args, "fallback_gpu", None),
                "provision_retry_interval": getattr(args, "provision_retry_interval", 60),
                "tier": getattr(args, "tier", None) or args.local_mode or "standard",
                "session_name": getattr(args, "colab_session", None),
                "keep_session": bool(getattr(args, "keep_session", False)),
                "resume": not args.no_resume,
            }
        )
    elif cfg.mineru.backend == "colab":
        extra["gpu"] = getattr(args, "gpu", "L4")
    elif cfg.mineru.backend == "modal":
        extra.update(
            {
                "app_name": getattr(args, "modal_app", None) or cfg.modal.app_name,
                "function_name": cfg.modal.function_name,
                "tier": getattr(args, "tier", None) or args.local_mode or cfg.modal.tier or "standard",
                "max_parallel": getattr(args, "modal_max_parallel", None)
                if getattr(args, "modal_max_parallel", None) is not None
                else cfg.modal.max_parallel,
                "resume": not args.no_resume,
                "token_id": cfg.modal.token_id or None,
                "token_secret": cfg.modal.token_secret or None,
            }
        )

    is_colab_remote = cfg.mineru.backend == "colab" and getattr(args, "remote", False)
    is_modal = cfg.mineru.backend == "modal"
    opts = ExtractOptions(
        pages_per_split=args.pages_per_split
        or (25 if is_colab_remote else (cfg.modal.pages_per_split if is_modal else cfg.mineru.pages_per_split)),
        pages=args.pages,
        by_chapters=args.by_chapters,
        merge=args.merge,
        model_version=args.mineru_model or cfg.mineru.model_version,
        language=args.lang or cfg.mineru.language,
        ocr=args.ocr or cfg.mineru.ocr,
        enable_formula=not args.no_formula,
        enable_table=not args.no_table,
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


def _cmd_split(args: argparse.Namespace) -> int:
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


def _cmd_merge(args: argparse.Namespace) -> int:
    inputs = [nfc_path(p).expanduser().resolve() for p in args.inputs]
    output = nfc_path(args.output).expanduser().resolve()
    total_pages = merge_pdf(inputs, output, password=args.password)
    log_success(f"Merged {len(inputs)} PDF(s) ({total_pages} pages) -> {output}")
    return 0


def _cmd_colab_generate(args: argparse.Namespace) -> int:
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


def _cmd_colab_ingest(args: argparse.Namespace) -> int:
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


def _expand_pdf_inputs(raw_inputs: Sequence[str]) -> List[Path]:
    pdfs: List[Path] = []
    seen: set[Path] = set()
    for raw in raw_inputs:
        p = nfc_path(raw).expanduser().resolve()
        if p.is_file():
            if p.suffix.lower() != ".pdf":
                raise ValueError(f"Expected a .pdf file or directory, got: {p}")
            if p not in seen:
                pdfs.append(p)
                seen.add(p)
        elif p.is_dir():
            dir_pdfs = sorted(child.resolve() for child in p.glob("*.pdf") if child.is_file())
            if not dir_pdfs:
                raise FileNotFoundError(f"No .pdf files found inside directory: {p}")
            for child in dir_pdfs:
                if child not in seen:
                    pdfs.append(child)
                    seen.add(child)
        else:
            raise FileNotFoundError(f"Input PDF or directory not found: {p}")
    return pdfs


def _cmd_colab_run(args: argparse.Namespace) -> int:
    pdf_paths = _expand_pdf_inputs(args.inputs)
    out_dir = nfc_path(args.output_dir).expanduser().resolve()
    opts = _make_colab_run_options(
        gpu=args.gpu,
        fallback_gpu=args.fallback_gpu,
        provision_retry_interval=args.provision_retry_interval,
        tier=args.tier,
        language=args.lang,
        session_name=args.session_name,
        keep_session=args.keep_session,
        pages_per_split=args.pages_per_split,
        merge=args.merge,
        legacy_img_names=args.legacy_img_names,
        timeout_per_part=args.timeout,
        resume=not getattr(args, "no_resume", False),
    )

    def _progress(idx: int, total: int, msg: str) -> None:
        log_info(f"[colab {idx}/{total}] {msg}")

    res = run_mineru_on_colab(pdf_paths, out_dir, opts=opts, progress_cb=_progress)
    for w in res.warnings:
        log_warn(w)

    console = get_console()
    table = Table(title=rich_escape(f"Colab GPU Run — {res.session_name} ({res.gpu} / {res.tier})"))
    table.add_column("PDF", style="bold cyan")
    table.add_column("Output Markdown")
    table.add_column("Images", justify="right", no_wrap=True)
    table.add_column("Dedup", justify="right", no_wrap=True)
    for pdf_p, con_res in res.items:
        md = con_res.merged_markdown or (con_res.markdown_files[0] if con_res.markdown_files else con_res.output_dir)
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


def _cmd_colab_status(args: argparse.Namespace) -> int:
    st = check_colab_auth()
    console = get_console()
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


def _cmd_modal_status(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    app_name = args.modal_app or cfg.modal.app_name
    st = check_modal_status(
        token_id=cfg.modal.token_id or None,
        token_secret=cfg.modal.token_secret or None,
        app_name=app_name,
        function_name=cfg.modal.function_name,
        check_deployed=bool(args.check_deployed),
    )
    auth_ok = bool(st.has_token_id and st.has_token_secret)
    payload: Dict[str, Any] = {
        "sdk_installed": bool(st.sdk_installed),
        "sdk_version": st.sdk_version,
        "auth_source": st.auth_source,
        "has_token_id": bool(st.has_token_id),
        "has_token_secret": bool(st.has_token_secret),
        "authenticated": auth_ok,
        "app_name": app_name,
        "function_name": cfg.modal.function_name,
        "deployed": getattr(st, "deployed", None),
        "detail": getattr(st, "detail", ""),
    }

    if args.json_stdout:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        console = get_console()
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
            else "[yellow]NO[/yellow] (set MODAL_TOKEN_ID/MODAL_TOKEN_SECRET in .env)",
        )
        table.add_row("Token ID Present", "YES" if st.has_token_id else "NO")
        table.add_row("Token Secret Present", "YES" if st.has_token_secret else "NO")
        table.add_row("App / Function", f"{rich_escape(app_name)} :: {rich_escape(cfg.modal.function_name)}")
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


def _cmd_modal_deploy(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    worker_path = (
        nfc_path(args.worker).expanduser().resolve()
        if args.worker
        else DEFAULT_MODAL_WORKER_PATH
    )
    ok, msg = deploy_modal_worker(
        worker_path=worker_path,
        token_id=cfg.modal.token_id or None,
        token_secret=cfg.modal.token_secret or None,
        timeout=args.timeout,
    )
    if ok:
        log_success(f"Deployed Modal worker ({worker_path.name}): {msg}")
        return 0
    log_error(f"Modal deploy failed: {msg}")
    return 1


def _cmd_modal_run(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    pdf_paths = _expand_pdf_inputs(args.inputs)
    out_dir = nfc_path(args.output_dir).expanduser().resolve()
    app_name = args.modal_app or cfg.modal.app_name
    opts = _make_modal_run_options(
        app_name=app_name,
        function_name=cfg.modal.function_name,
        tier=args.tier,
        language=args.lang,
        pages_per_split=args.pages_per_split,
        max_parallel=args.max_parallel,
        resume=not getattr(args, "no_resume", False),
        merge=args.merge,
        legacy_img_names=args.legacy_img_names,
        flat_output=False,
        token_id=cfg.modal.token_id or None,
        token_secret=cfg.modal.token_secret or None,
    )

    def _progress(idx: int, total: int, msg: str) -> None:
        log_info(f"[modal {idx}/{total}] {msg}")

    res = run_mineru_on_modal(pdf_paths, out_dir, opts=opts, progress_cb=_progress)
    for w in getattr(res, "warnings", []):
        log_warn(w)

    console = get_console()
    res_app = getattr(res, "app_name", app_name)
    res_tier = getattr(res, "tier", args.tier)
    table = Table(title=rich_escape(f"Modal Serverless L4 Run — {res_app} ({res_tier})"))
    table.add_column("PDF", style="bold cyan")
    table.add_column("Output Markdown")
    table.add_column("Images", justify="right", no_wrap=True)
    table.add_column("Dedup", justify="right", no_wrap=True)
    for pdf_p, con_res in res.items:
        md = con_res.merged_markdown or (con_res.markdown_files[0] if con_res.markdown_files else con_res.output_dir)
        table.add_row(
            rich_escape(pdf_p.name),
            rich_escape(str(md)),
            str(con_res.images_unique),
            str(con_res.images_deduplicated),
        )
    console.print(table)
    elapsed = getattr(res, "elapsed_seconds", 0.0)
    failed_items = getattr(res, "failed_items", None) or getattr(res, "failed", None) or []
    if failed_items:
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
            "app_name": res_app,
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
    return 1 if failed_items else 0


def _render_book_manifest_table(
    manifest: BookManifest,
    shown_chapters: Sequence[Any],
    *,
    filtered: bool = False,
) -> None:
    console = get_console()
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


def _cmd_book_plan(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    pdf_path = nfc_path(args.pdf).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Book PDF not found: {pdf_path}")

    llm_client = _build_llm_client_from_args(args, cfg) if args.llm_toc else None
    try:
        manifest = plan_book_chapters(
            pdf_path,
            book_title=args.book_title,
            authors=_parse_csv_list(args.authors),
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

    _render_book_manifest_table(manifest, shown, filtered=has_filter)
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


def _cmd_book_split(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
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
            parsed_authors = _parse_csv_list(args.authors)
            if parsed_authors:
                manifest.authors = parsed_authors
    else:
        if pdf_path is None:
            raise ValueError("book split requires a PDF path or --manifest.")
        llm_client = _build_llm_client_from_args(args, cfg) if args.llm_toc else None
        try:
            manifest = plan_book_chapters(
                pdf_path,
                book_title=args.book_title,
                authors=_parse_csv_list(args.authors),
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
        _render_book_manifest_table(manifest, selected, filtered=True)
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
        log_info(f"  - {out_pdf.name} (pp. {ch.start_page_1based}-{ch.end_page_1based}, {ch.page_count}p): {ch.title}")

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


def _cmd_book_run(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    provider, api_key, base_url, model = _resolve_llm_args(args, cfg)
    opts = BookPipelineOptions(
        pdf_path=Path(args.pdf) if args.pdf else None,
        output_dir=Path(args.output_dir),
        manifest_path=Path(args.manifest) if args.manifest else None,
        book_title=args.book_title,
        authors=_parse_csv_list(args.authors),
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
        tier=args.tier,
        session_name=args.session_name,
        keep_session=args.keep_session,
        modal_app=args.modal_app,
        modal_max_parallel=args.modal_max_parallel,
        pages_per_split=args.pages_per_split,
        mineru_model=args.mineru_model,
        lang=args.lang,
        ocr=args.ocr,
        enable_formula=not args.no_formula,
        enable_table=not args.no_table,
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
        tags=_parse_csv_list(args.tags),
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
    res.render(get_console())
    return 0 if res.ok else 1


def _cmd_translate(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    in_path = nfc_path(args.input).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {in_path}")

    provider, api_key, base_url, model = _resolve_llm_args(args, cfg)
    eff_target_lang = args.target_lang or cfg.llm.target_lang or "Vietnamese"
    eff_glossary_raw = args.glossary or cfg.llm.glossary
    lang_code = _lang_suffix(eff_target_lang)
    out_path = (
        nfc_path(args.output).expanduser().resolve()
        if args.output
        else in_path.parent / f"{in_path.stem}.{lang_code}.md"
    )
    ckpt_path = out_path.parent / f".{out_path.name}.translate.jsonl"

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
    )
    text = in_path.read_text(encoding="utf-8")

    if args.dry_run:
        est = estimate_translation(text, t_opts)
        console = get_console()
        table = Table(title="Translation Dry-Run Estimate")
        table.add_column("Metric", style="bold cyan")
        table.add_column("Value")
        table.add_row("Input", rich_escape(str(in_path)))
        table.add_row("Planned Output", rich_escape(str(out_path)))
        table.add_row("Provider / Model", rich_escape(f"{est.provider} / {est.model}"))
        table.add_row("Target Language", rich_escape(est.target_lang))
        table.add_row("Chunks (total / cached / pending)", f"{est.chunk_count} / {est.cached_chunks} / {est.pending_chunks}")
        table.add_row("Characters", f"{est.total_chars:,}")
        table.add_row("Estimated Tokens (in / out)", f"{est.estimated_input_tokens:,} / {est.estimated_output_tokens:,}")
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


def _cmd_clean(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    in_path = nfc_path(args.input).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {in_path}")
    out_path = (
        nfc_path(args.output).expanduser().resolve()
        if args.output
        else in_path.parent / f"{in_path.stem}.cleaned.md"
    )
    client = None if args.no_llm else _build_llm_client_from_args(args, cfg)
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


def _cmd_fix(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    in_path = nfc_path(args.input).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {in_path}")
    out_path = (
        nfc_path(args.output).expanduser().resolve()
        if args.output
        else in_path.parent / f"{in_path.stem}.fixed.md"
    )
    ckpt = out_path.parent / f".{out_path.name}.fix.jsonl"
    if args.no_resume and ckpt.is_file():
        ckpt.unlink(missing_ok=True)
    client = _build_llm_client_from_args(args, cfg)
    try:
        text = in_path.read_text(encoding="utf-8")
        res = llm_fix_markdown(
            client,
            text,
            max_chars=args.max_chars or 10000,
            checkpoint_path=ckpt,
        )
    finally:
        client.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(res.text, encoding="utf-8")
    for w in res.warnings:
        log_warn(w)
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
                "warnings": res.warnings,
            },
        )
    return 0


def _cmd_polish(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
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
        authors=_parse_csv_list(args.authors),
        chapter=args.chapter,
        source_pages=args.source_pages,
        tags=_parse_csv_list(args.tags),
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

    if args.llm:
        client = _build_llm_client_from_args(args, cfg)
        ckpt = out_path.parent / f".{out_path.name}.llm_polish.jsonl"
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
                ),
            )
        finally:
            client.close()
        final_text = lp_res.text
        report_data["llm_polish"] = {
            "chunks_total": lp_res.chunks_total,
            "chunks_accepted": lp_res.chunks_accepted,
            "chunks_rejected": lp_res.chunks_rejected,
            "warnings": lp_res.warnings,
        }
        for w in lp_res.warnings:
            log_warn(w)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(final_text, encoding="utf-8")

    for w in p_res.warnings:
        log_warn(w)
    total_ops = sum(v for v in p_res.stats.values() if isinstance(v, int))
    log_success(
        f"Polished {in_path.name} -> {out_path} "
        f"[{total_ops} deterministic fix(es), {len(p_res.floating_figures)} floating-fig alert(s)]"
    )
    if args.json_report:
        report_data["input_path"] = str(in_path)
        report_data["output_path"] = str(out_path)
        write_json_report(args.json_report, report_data)
    return 0


def _cmd_audit_images(args: argparse.Namespace) -> int:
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
    console = get_console()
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
    if args.json_report:
        write_json_report(args.json_report, rep.to_dict())
    return 0


def _cmd_rename(args: argparse.Namespace) -> int:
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


def _cmd_verify_md(args: argparse.Namespace) -> int:
    md_path = nfc_path(args.md_path).expanduser().resolve()
    source_path = nfc_path(args.source).expanduser().resolve() if args.source else None
    vault_root = nfc_path(args.vault_root).expanduser().resolve() if args.vault_root else None
    report = verify_markdown(md_path, source_path=source_path, vault_root=vault_root)
    _render_gate_report(f"Markdown Quality Gate — {md_path.name}", report)
    if args.json_report:
        write_json_report(args.json_report, report.to_dict())
    return 0 if report.passed else 1


def _cmd_build_html(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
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
    renderer = _build_katex_renderer(cfg, katex_dir, auto_install)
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


def _cmd_verify_html(args: argparse.Namespace) -> int:
    html_path = nfc_path(args.html_path).expanduser().resolve()
    md_path = nfc_path(args.md).expanduser().resolve() if args.md else None
    report = _call_verify_html(
        html_path,
        md_path=md_path,
        offline_strict=bool(getattr(args, "offline_strict", False)),
    )
    _render_gate_report(f"HTML Quality & Parity Gate — {html_path.name}", report)
    if args.json_report:
        write_json_report(args.json_report, report.to_dict())
    return 0 if report.passed else 1


def _cmd_process(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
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
    client = _build_llm_client_from_args(args, cfg) if need_llm else None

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
            fix_ckpt = out_path.parent / f".{out_path.name}.fix.jsonl"
            if args.no_resume and fix_ckpt.is_file():
                fix_ckpt.unlink(missing_ok=True)
            f_res = llm_fix_markdown(
                client,
                text,
                max_chars=args.max_chars or 10000,
                checkpoint_path=fix_ckpt,
            )
            text = f_res.text
            summary["steps"]["fix"] = {
                "chunks_total": f_res.chunks_total,
                "chunks_accepted": f_res.chunks_accepted,
                "chunks_rejected": f_res.chunks_rejected,
            }
            log_info(f"[fix] chunks={f_res.chunks_total}, accepted={f_res.chunks_accepted}")

        if not args.no_translate:
            provider, api_key, base_url, model = _resolve_llm_args(args, cfg)
            eff_target_lang = args.target_lang or cfg.llm.target_lang or "Vietnamese"
            eff_glossary_raw = args.glossary or cfg.llm.glossary
            tr_ckpt = out_path.parent / f".{out_path.name}.translate.jsonl"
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
            )
            t_res = translate_markdown(text, t_opts, llm_client=client)
            text = t_res.text
            summary["steps"]["translate"] = {
                "provider": t_res.provider,
                "model": t_res.model,
                "chunk_count": t_res.chunk_count,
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
    _ensure_images_available(in_path, out_path.parent)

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
        renderer = _build_katex_renderer(cfg, katex_dir, True)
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
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    provider, api_key, base_url, model = _resolve_llm_args(args, cfg)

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
        ocr=args.ocr,
        enable_formula=not args.no_formula,
        enable_table=not args.no_table,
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
        colab_tier=args.tier,
        colab_session=args.colab_session,
        colab_keep_session=args.keep_session,
        modal_app=args.modal_app,
        modal_tier=args.tier,
        modal_max_parallel=args.modal_max_parallel,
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
        # Stage 3
        title=args.title,
        book=args.book,
        authors=_parse_csv_list(args.authors),
        chapter=args.chapter,
        source_pages=args.source_pages,
        tags=_parse_csv_list(args.tags),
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
    res.render(get_console())
    return 0 if res.ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments, configure Windows UTF-8 console, and dispatch subcommand."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    setup_console(no_color=getattr(args, "no_color", False), quiet=getattr(args, "quiet", False))

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        log_warn("Interrupted by user.")
        return 130
    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        subprocess.TimeoutExpired,
        MinerUApiError,
        LocalMinerUError,
        ColabRunnerError,
        ModalRunnerError,
        LLMError,
        EncryptedPdfError,
        InvalidPageRangeError,
        KaTeXRenderError,
    ) as exc:
        if getattr(args, "debug", False):
            raise
        log_error(str(exc))
        return 1


__all__ = [
    "PROVIDER_CHOICES",
    "build_parser",
    "main",
]
