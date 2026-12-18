"""Stage 3: Obsidian Textbook Polish, Deterministic Rule Engine, Image Auditor,
Vault Backlink Rename, and Optional LLM Polish.
"""

from .frontmatter import (
    BacklinkUpdate,
    FrontmatterOptions,
    RenameReport,
    ensure_frontmatter,
    parse_frontmatter,
    render_frontmatter,
    safe_rename_with_backlinks,
    validate_safe_filename,
)
from .images import (
    ImageAuditItem,
    ImageAuditOptions,
    ImageAuditReport,
    VLMImageClassifier,
    VLMVerdict,
    audit_images,
    build_audit_contact_sheet,
    build_multipart_figure_grids,
    compute_dhash,
    compute_display_width,
    dhash_hamming_distance,
    normalize_images_and_captions,
    scan_vault_image_references,
)
from .llm_polish import (
    CLEAN_HEAD_CHARS,
    CleanTocResult,
    LLMPolishOptions,
    LLMPolishResult,
    clean_before_toc,
    llm_fix_markdown,
    llm_polish_markdown,
    validate_chunk_preservation,
)
from .math_fix import (
    MathFixResult,
    clean_math_expression,
    escape_currency_dollars,
    fix_math_and_ocr,
    move_tag_outside_environments,
)
from .rules import (
    FloatingFigureWarning,
    PolishOptions,
    PolishResult,
    detect_floating_figures,
    detect_section_number_gaps,
    polish_markdown,
)
from .spans import (
    MaskedSpan,
    SpanMasker,
    is_escaped,
    iter_display_math_spans,
    iter_inline_math_spans,
    replace_spans,
)
from .tables import (
    TableConvertResult,
    convert_tables_in_markdown,
    html_table_to_gfm,
    normalize_table_captions,
    sanitize_math_pipes_in_cell,
)

__all__ = [
    # spans
    "MaskedSpan",
    "SpanMasker",
    "is_escaped",
    "iter_display_math_spans",
    "iter_inline_math_spans",
    "replace_spans",
    # math_fix
    "MathFixResult",
    "clean_math_expression",
    "escape_currency_dollars",
    "fix_math_and_ocr",
    "move_tag_outside_environments",
    # tables
    "TableConvertResult",
    "convert_tables_in_markdown",
    "html_table_to_gfm",
    "normalize_table_captions",
    "sanitize_math_pipes_in_cell",
    # frontmatter & vault rename
    "BacklinkUpdate",
    "FrontmatterOptions",
    "RenameReport",
    "ensure_frontmatter",
    "parse_frontmatter",
    "render_frontmatter",
    "safe_rename_with_backlinks",
    "validate_safe_filename",
    # images
    "ImageAuditItem",
    "ImageAuditOptions",
    "ImageAuditReport",
    "VLMImageClassifier",
    "VLMVerdict",
    "audit_images",
    "build_audit_contact_sheet",
    "build_multipart_figure_grids",
    "compute_dhash",
    "compute_display_width",
    "dhash_hamming_distance",
    "normalize_images_and_captions",
    "scan_vault_image_references",
    # rules
    "FloatingFigureWarning",
    "PolishOptions",
    "PolishResult",
    "detect_floating_figures",
    "detect_section_number_gaps",
    "polish_markdown",
    # llm_polish
    "CLEAN_HEAD_CHARS",
    "CleanTocResult",
    "LLMPolishOptions",
    "LLMPolishResult",
    "clean_before_toc",
    "llm_fix_markdown",
    "llm_polish_markdown",
    "validate_chunk_preservation",
]
