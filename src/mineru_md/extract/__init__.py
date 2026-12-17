"""Stage 1 PDF extraction package (Cloud API, Local MinerU 4.4+, Colab, PDF ops, Consolidator)."""

from __future__ import annotations

from mineru_md.extract.base import (
    ExtractOptions,
    ExtractionBackend,
    ExtractResult,
    PartResult,
    VALID_MINERU_TIERS,
    build_mineru_cli_command,
    get_backend,
)
from mineru_md.extract.book import (
    VALID_CHAPTER_KINDS,
    BookManifest,
    ChapterSpec,
    plan_book_chapters,
    split_book_from_manifest,
)
from mineru_md.extract.cloud import (
    DEFAULT_MINERU_BASE_URL,
    MAX_FILES_PER_BATCH,
    MINERU_NET_BASE_URL,
    STATE_FILENAME,
    CloudExtractionBackend,
    ConvertState,
    MinerUApiError,
    MinerUCloudClient,
)
from mineru_md.extract.colab import (
    VALID_COLAB_GPUS,
    VALID_COLAB_TIERS,
    VALID_REMOTE_COLAB_GPUS,
    ColabAuthStatus,
    ColabExtractionBackend,
    ColabRemoteResult,
    ColabRunnerError,
    ColabRunOptions,
    check_colab_auth,
    find_colab_cli,
    generate_colab_notebook,
    ingest_colab_output,
    run_colab_cli_hook,
    run_mineru_on_colab,
)
from mineru_md.extract.consolidator import (
    ConsolidateOptions,
    ConsolidateResult,
    consolidate_directory,
    consolidate_parts,
    extract_zip_safe,
    find_markdown,
    sha256_file,
)
from mineru_md.extract.local import (
    VALID_LOCAL_MODES,
    LocalExtractionBackend,
    LocalMinerUError,
)
from mineru_md.extract.pdf_ops import (
    EncryptedPdfError,
    InvalidPageRangeError,
    OutlineAnalysis,
    OutlineNode,
    analyze_pdf_outline,
    clean_bookmark_title,
    get_pdf_chapters,
    get_pdf_page_count,
    merge_pdf,
    open_pdf,
    parse_page_ranges,
    slice_pdf,
    split_pdf,
    split_pdf_by_chapters,
)

__all__ = [
    # Base
    "VALID_MINERU_TIERS",
    "build_mineru_cli_command",
    "ExtractOptions",
    "PartResult",
    "ExtractResult",
    "ExtractionBackend",
    "get_backend",
    # Book Planner & Manifest
    "VALID_CHAPTER_KINDS",
    "ChapterSpec",
    "BookManifest",
    "plan_book_chapters",
    "split_book_from_manifest",
    # PDF Ops
    "EncryptedPdfError",
    "InvalidPageRangeError",
    "OutlineNode",
    "OutlineAnalysis",
    "clean_bookmark_title",
    "analyze_pdf_outline",
    "open_pdf",
    "get_pdf_page_count",
    "parse_page_ranges",
    "slice_pdf",
    "get_pdf_chapters",
    "split_pdf_by_chapters",
    "split_pdf",
    "merge_pdf",
    # Consolidator
    "ConsolidateOptions",
    "ConsolidateResult",
    "sha256_file",
    "extract_zip_safe",
    "find_markdown",
    "consolidate_parts",
    "consolidate_directory",
    # Cloud
    "DEFAULT_MINERU_BASE_URL",
    "MINERU_NET_BASE_URL",
    "MAX_FILES_PER_BATCH",
    "STATE_FILENAME",
    "MinerUApiError",
    "ConvertState",
    "MinerUCloudClient",
    "CloudExtractionBackend",
    # Local
    "VALID_LOCAL_MODES",
    "LocalMinerUError",
    "LocalExtractionBackend",
    # Colab
    "VALID_COLAB_GPUS",
    "VALID_REMOTE_COLAB_GPUS",
    "VALID_COLAB_TIERS",
    "ColabRunnerError",
    "ColabAuthStatus",
    "ColabRunOptions",
    "ColabRemoteResult",
    "find_colab_cli",
    "check_colab_auth",
    "generate_colab_notebook",
    "ingest_colab_output",
    "run_colab_cli_hook",
    "run_mineru_on_colab",
    "ColabExtractionBackend",
]
