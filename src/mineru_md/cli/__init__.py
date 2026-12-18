"""Unified CLI entrypoint for ``mineru-pdf-markdown`` (``mineru-md`` / ``mineru_tool.py``)."""

from __future__ import annotations

import subprocess
from typing import Optional, Sequence

from mineru_md.extract import (
    ColabRunnerError,
    EncryptedPdfError,
    InvalidPageRangeError,
    LocalMinerUError,
    MinerUApiError,
    ModalRunnerError,
    check_colab_auth,
    check_modal_status,
    deploy_modal_worker,
    run_mineru_on_colab,
    run_mineru_on_modal,
)
from mineru_md.html import KaTeXRenderError
from mineru_md.llm import LLMError
from mineru_md.logging_utils import get_console, log_error, log_warn, setup_console

from .common import (
    PROVIDER_CHOICES,
    load_cfg as _load_cfg,
    render_gate_report as _render_gate_report,
)
from .parser import build_parser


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
    "_load_cfg",
    "_render_gate_report",
    "get_console",
    "check_colab_auth",
    "check_modal_status",
    "deploy_modal_worker",
    "run_mineru_on_colab",
    "run_mineru_on_modal",
]
