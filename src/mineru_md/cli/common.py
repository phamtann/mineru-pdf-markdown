"""Shared CLI helpers, LLM argument resolvers, GateReport renderer, and ``doctor`` handler."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rich.markup import escape as rich_escape
from rich.table import Table

from mineru_md.config import AppConfig
from mineru_md.doctor import run_doctor
from mineru_md.llm import PROVIDER_PRESETS, VALID_THINKING_LEVELS, LLMClient, ModelRegistry
from mineru_md.logging_utils import log_info, nfc_path, write_json_report
from mineru_md.pipeline.models import STAGE_ALIASES
from mineru_md.translate import BUILTIN_DOMAINS
from mineru_md.verify import GateReport

PROVIDER_CHOICES = tuple(PROVIDER_PRESETS.keys())
FALLBACK_COLAB_GPU_CHOICES = ("L4", "A100", "H100", "T4")


def parse_gpu_choice(value: str) -> str:
    return value.strip().upper()


def parse_stage_choice(value: str) -> str:
    norm = value.strip().lower()
    return STAGE_ALIASES.get(norm, norm)


def parse_csv_list(values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not values:
        return None
    out: List[str] = []
    for item in values:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out or None


def add_llm_common_args(
    parser: argparse.ArgumentParser,
    *,
    include_translate_args: bool = False,
    include_chunk_args: bool = True,
    default_max_chars: Optional[int] = None,
) -> None:
    """Attach shared LLM provider, sampling, rate-limit, and cost-budget flags to a subparser."""
    parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default=None,
        help=(
            f"LLM provider preset (default from config/env: deepseek). "
            f"Choices: {', '.join(PROVIDER_CHOICES)}."
        ),
    )
    parser.add_argument("--model", default=None, help="Override LLM model ID.")
    parser.add_argument("--api-key", dest="llm_api_key", default=None, help="Override LLM API key.")
    parser.add_argument(
        "--base-url",
        dest="llm_base_url",
        default=None,
        help="Override LLM OpenAI-compatible base URL.",
    )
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
    parser.add_argument(
        "--thinking-level",
        choices=VALID_THINKING_LEVELS,
        default=None,
        help="Thinking level for Gemini models (minimal|low|medium|high).",
    )
    parser.add_argument("--rpm", type=int, default=None, help="Optional requests-per-minute rate limit.")

    if include_chunk_args:
        parser.add_argument(
            "--workers",
            type=int,
            default=None,
            help="Concurrent LLM worker threads (default: provider preset for translate, 1 for fix/polish).",
        )
        parser.add_argument(
            "--max-cost-usd",
            type=float,
            default=None,
            help="Abort remaining LLM calls if estimated spend exceeds this USD budget cap.",
        )
        parser.add_argument(
            "--no-resume",
            action="store_true",
            help="Ignore/clear existing checkpoints and start fresh.",
        )
        parser.add_argument(
            "--keep-checkpoint",
            action="store_true",
            help="Keep JSONL chunk checkpoint after completion.",
        )

    if include_translate_args:
        parser.add_argument(
            "--target-lang",
            default=None,
            help="Target language (default from config: Vietnamese).",
        )
        parser.add_argument(
            "--domain",
            choices=BUILTIN_DOMAINS,
            default=None,
            help=f"Built-in terminology domain glossary ({'|'.join(BUILTIN_DOMAINS)}).",
        )
        parser.add_argument(
            "--glossary",
            default=None,
            help="Path to custom glossary file (YAML, JSON, or Markdown table/list).",
        )


def load_cfg(args: argparse.Namespace, overrides: Optional[Dict[str, Any]] = None) -> AppConfig:
    cfg_file = Path(args.config_file) if getattr(args, "config_file", None) else None
    cfg = AppConfig.load(config_file=cfg_file, cli_overrides=overrides)
    ModelRegistry.register_custom_providers_from_config(cfg)
    return cfg


def resolve_llm_args(
    args: argparse.Namespace, cfg: AppConfig
) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """Resolve ``(provider, api_key, base_url, model)`` honoring legacy ``--openai-*`` aliases."""
    explicit_provider = getattr(args, "provider", None)
    openai_key = getattr(args, "openai_key", None)
    openai_base_url = getattr(args, "openai_base_url", None)
    llm_api_key = getattr(args, "llm_api_key", None)
    llm_base_url = getattr(args, "llm_base_url", None)
    explicit_model = getattr(args, "model", None)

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


def build_llm_client_from_args(args: argparse.Namespace, cfg: AppConfig) -> LLMClient:
    provider, api_key, base_url, model = resolve_llm_args(args, cfg)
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


def render_gate_report(title: str, report: GateReport) -> None:
    import mineru_md.cli as _cli_pkg

    console = _cli_pkg.get_console()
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


def expand_pdf_inputs(raw_inputs: Sequence[str]) -> List[Path]:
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


def cmd_doctor(args: argparse.Namespace) -> int:
    import mineru_md.cli as _cli_pkg

    cfg = _cli_pkg._load_cfg(args)
    report = run_doctor(
        check_network=args.check_network,
        install_katex=args.install_katex,
        config=cfg,
    )
    report.render(_cli_pkg.get_console())
    if args.json_report:
        write_json_report(args.json_report, report.to_dict())
        log_info(f"JSON report written to {args.json_report}")
    return 0 if report.ok else 1
