"""Base contracts and backend factory for Stage 1 PDF extraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from mineru_md.config import AppConfig

VALID_MINERU_TIERS: Tuple[str, ...] = ("standard", "advanced", "basic", "flash")


def build_mineru_cli_command(
    cli_kind: str,
    cli_path: str,
    input_pdf: Union[str, Path],
    output_path: Union[str, Path],
    *,
    tier: str = "standard",
    language: str = "en",
    output_format: Optional[str] = None,
    ocr: bool = False,
    enable_formula: bool = True,
    enable_table: bool = True,
) -> List[str]:
    """Build a unified MinerU 4.4+ (``mineru-kit``) or legacy ``mineru`` CLI command.

    MinerU 4.4+ ``mineru-kit parse`` uses positional input, ``-o <out>``, ``--tier``,
    and optional ``--format`` (language routing is automatic in MinerU 4.x).
    Legacy ``mineru`` CLI uses ``-p <pdf> -o <dir> -l <lang>`` plus optional
    ``-m ocr`` / ``--formula`` / ``--table`` flags.
    """
    kind = (cli_kind or "").strip().lower()
    tier_norm = (tier or "standard").strip().lower()
    if tier_norm not in VALID_MINERU_TIERS:
        raise ValueError(
            f"Invalid MinerU tier {tier!r}. Expected one of: {', '.join(VALID_MINERU_TIERS)}."
        )

    if kind == "mineru-kit":
        cmd = [
            cli_path,
            "parse",
            str(input_pdf),
            "-o",
            str(output_path),
            "--tier",
            tier_norm,
        ]
        if output_format:
            cmd.extend(["--format", str(output_format)])
        return cmd

    cmd = [
        cli_path,
        "-p",
        str(input_pdf),
        "-o",
        str(output_path),
        "-l",
        language or "en",
    ]
    if ocr:
        cmd.extend(["-m", "ocr"])
    if not enable_formula:
        cmd.extend(["--formula", "false"])
    if not enable_table:
        cmd.extend(["--table", "false"])
    return cmd


@dataclass
class ExtractOptions:
    pages_per_split: int = 100
    pages: Optional[str] = None
    by_chapters: bool = False
    merge: bool = True
    model_version: str = "vlm"
    language: str = "ch"
    ocr: bool = False
    enable_formula: bool = True
    enable_table: bool = True
    timeout: int = 1800
    poll_interval: int = 5
    max_workers: int = 4
    resume: bool = True
    keep_temp: bool = False
    legacy_img_names: bool = False
    dedup_images: bool = True
    local_mode: str = "standard"  # standard | advanced | basic | flash
    local_url: Optional[str] = None
    password: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PartResult:
    index: int
    name: str
    md_path: Optional[Path] = None
    status: str = "done"  # done | failed | skipped | pending
    error: Optional[str] = None
    page_range: Optional[Tuple[int, int]] = None
    images_count: int = 0


@dataclass
class ExtractResult:
    backend: str
    input_path: Path
    output_dir: Path
    markdown_files: List[Path]
    merged_markdown: Optional[Path]
    images_dir: Path
    total_pages: int
    parts: List[PartResult] = field(default_factory=list)
    images_total: int = 0
    images_deduplicated: int = 0
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ExtractionBackend(ABC):
    """Abstract base class for Stage 1 PDF -> Markdown extraction backends."""

    name: str = "base"

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig.load()

    @abstractmethod
    def extract(
        self,
        pdf_path: Path,
        out_dir: Path,
        opts: Optional[ExtractOptions] = None,
    ) -> ExtractResult:
        """Extract ``pdf_path`` into ``out_dir`` and return an :class:`ExtractResult`."""


def get_backend(
    name: str,
    config: Optional[AppConfig] = None,
    *,
    modal_opts: Optional[Any] = None,
) -> ExtractionBackend:
    """Instantiate an extraction backend by name (``cloud``, ``local``, ``colab``, or ``modal``)."""
    cfg = config or AppConfig.load()
    key = (name or cfg.mineru.backend or "cloud").strip().lower()

    if key in ("cloud", "api", "302", "302ai", "mineru.net"):
        from mineru_md.extract.cloud import CloudExtractionBackend

        return CloudExtractionBackend(cfg)
    if key in ("local", "cli", "server"):
        from mineru_md.extract.local import LocalExtractionBackend

        return LocalExtractionBackend(cfg)
    if key in ("colab", "notebook"):
        from mineru_md.extract.colab import ColabExtractionBackend

        return ColabExtractionBackend(cfg)
    if key in ("modal", "modal-l4", "serverless"):
        from mineru_md.extract.modal_backend import ModalExtractionBackend

        return ModalExtractionBackend(cfg, modal_opts=modal_opts)

    raise ValueError(
        f"Unknown extraction backend {name!r}. Expected one of: 'cloud', 'local', 'colab', 'modal'."
    )


__all__ = [
    "VALID_MINERU_TIERS",
    "build_mineru_cli_command",
    "ExtractOptions",
    "PartResult",
    "ExtractResult",
    "ExtractionBackend",
    "get_backend",
]
