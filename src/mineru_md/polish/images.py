"""Pillow-based image auditor, balanced Obsidian width calculator, multi-part figure grid builder,
and cross-chapter vault-safe junk pruning.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple
from urllib.parse import unquote

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from .spans import SpanMasker
from .tables import sanitize_math_pipes_in_cell


# Markdown image reference: `![alt](path)`, `![alt](<path with spaces>)`, or `![alt|width](path "title")`
_MD_IMAGE_RE = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\("
    r"(?:<(?P<target_ab>[^>]+)>|(?P<target>[^)\"'<\s]+(?:[ \t]+[^)\"'<\s]+)*))"
    r"(?P<tail>(?:[ \t]+(?:\"[^\"]*\"|'[^']*'))?[ \t]*)\)"
)
# HTML `<img src="...">`
_HTML_IMG_RE = re.compile(r'<img\b[^>]*?\bsrc=["\']([^"\']+)["\']', re.IGNORECASE)
# Obsidian wiki-embed `![[images/foo.png|300]]`
_WIKI_IMG_RE = re.compile(r"!\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")

# Standalone image line (optionally inside a blockquote/callout, including nested `> >`)
_STANDALONE_IMG_LINE_RE = re.compile(
    r"^(?P<bq>(?:[ \t]*>[ \t]*)*)!\[(?P<alt>[^\]]*)\]\("
    r"(?:<(?P<path_ab>[^>]+)>|(?P<path>[^)\"'<\s]+(?:[ \t]+[^)\"'<\s]+)*))"
    r"(?P<tail>(?:[ \t]+(?:\"[^\"]*\"|'[^']*'))?[ \t]*)\)[ \t]*$"
)

# Figure number pattern supporting chapter (`10.1`), Appendix (`A.1`), and electronic (`e9.1`, `eC.1`)
_FIG_NUM_PAT = r"(?:e?[A-Za-z]\.\d+(?:\.\d+)*|e\d+(?:\.\d+)*|\d+(?:\.\d+)*)"

# Figure caption line immediately after an image/grid:
# Matches `HÌNH 10.1 ...`, `HÌNH A.1 ...`, `*Hình 10.1: ...*`, `**Hình 10.1:** ...`, `FIGURE e9.1 ...`.
# Requires whitespace or punctuation after the figure number so `Hình 10.17(a)` never matches.
_FIG_CAPTION_RE = re.compile(
    r"^(?P<bq>(?:[ \t]*>[ \t]*)*)"
    rf"(?P<em_open>\*{{1,2}})?(?P<kw>HÌNH|Hình|FIGURE|Figure|FIG\.?|Fig\.?)\s+(?P<num>{_FIG_NUM_PAT})"
    r"(?P<sep_pre>\s*[:—-])?(?P<em_mid>\*{1,2})?(?P<sep_post>\s*[:—-])?"
    r"(?:[ \t]+(?P<title>.+?)|(?P<title_empty>))[ \t]*$"
)

# Flags eligible for automatic deletion when `--apply --delete-junk` is requested.
# `near_duplicate`, `badge_icon`, and `code_box_screenshot` are intentionally EXCLUDED
# from auto-deletion to prevent accidental loss of similar textbook schematics, small
# inline symbols, or screenshots needing transcription; they remain flagged for visual review.
_AUTO_DELETABLE_FLAGS = frozenset(
    {"blank", "tiny_icon", "decorative_bar", "corrupt", "exact_duplicate", "vlm_junk"}
)
_PILLOW_READ_ERRORS = (OSError, Image.DecompressionBombError, ValueError, SyntaxError)

# Strict standalone figure caption line (when NOT immediately preceded by an image):
# Matches ONLY ALL-CAPS `HÌNH`/`FIGURE`/`FIG.` OR explicitly emphasized `*Hình X.y...*` / `**Hình X.y...**`.
# NEVER matches plain mixed-case prose paragraphs starting with `Hình X.y ...`!
_STANDALONE_FIG_CAPTION_RE = re.compile(
    r"^(?P<bq>(?:[ \t]*>[ \t]*)*)"
    r"(?:"
    rf"(?:HÌNH|FIGURE|FIG\.?)\s+(?P<num_caps>{_FIG_NUM_PAT})(?:\s*[:—-]|\s+|\s*$)(?P<title_caps>.*?)"
    r"|"
    rf"(?P<em_open_s>\*{{1,2}})(?:HÌNH|Hình|FIGURE|Figure|FIG\.?|Fig\.?)\s+(?P<num_em>{_FIG_NUM_PAT})"
    r"(?P<sep_pre_s>\s*[:—-])?(?P<em_mid_s>\*{1,2})?(?P<sep_post_s>\s*[:—-])?"
    r"[ \t]*(?P<title_em>.*?)"
    r")[ \t]*$"
)

# Prose verbs that indicate a narrative sentence referencing a figure rather than a caption
_PROSE_FIG_REF_RE = re.compile(
    r"^(?:\([a-zA-Z]\)\s+)?(?:đã\s+|và\s+(?:e?[A-Z][.\-]|e)?\d|"
    r"(?:minh họa|hiển thị|cho thấy|trình bày|mô tả|so sánh|"
    r"chỉ ra|biểu diễn|liệt kê|cung cấp|tóm tắt|đưa ra|cho biết|nêu rõ|tổng hợp|xem xét|"
    r"thêm|sửa đổi|xem|sử dụng|dùng|giải thích|là|có|được|"
    r"shows?|illustrates?|depicts?|presents?|describes?|compares?|summarizes?|lists?|gives?|"
    r"provides?|adds?|modifies?|uses?|explains?|see|is|are|was|were|has|have)\b)",
    re.IGNORECASE,
)

# Subfigure label line: `(a)`, `(b) Mạch động`, `*(a)*`, `(c)`
_SUBLABEL_RE = re.compile(
    r"^(?P<bq>(?:[ \t]*>[ \t]*)*)"
    r"(?:\*{1,2})?(?P<label>\([a-zA-Z]\)(?:\s+[^\n]{1,80})?)(?:\*{1,2})?[ \t]*$"
)

# Badge context keywords (margin icons like Web Enhanced / OPTIONAL)
_BADGE_CONTEXT_RE = re.compile(
    r"\b(?:web\s+enhanced|optional|www\.cmosvlsi\.com)\b", re.IGNORECASE
)


@dataclass
class VLMVerdict:
    """Result returned by an optional pluggable VLM visual junk classifier."""

    is_junk: bool
    reason: str = ""
    confidence: float = 1.0


class VLMImageClassifier(Protocol):
    """Optional pluggable VLM classifier hook for confirming visual junk candidates."""

    def classify(self, image_path: Path, context: str = "") -> VLMVerdict:
        ...


@dataclass
class ImageAuditOptions:
    """Configuration for `audit_images`."""

    vault_root: Optional[Path] = None
    apply: bool = False
    delete_junk: bool = False
    tiny_threshold_px: int = 80
    badge_max_dim_px: int = 220
    badge_min_dim_px: int = 65
    max_aspect_ratio: float = 12.0
    blank_std_threshold: float = 3.0
    near_dup_hamming: int = 2
    code_box_min_width_px: int = 900
    code_box_tint_threshold: float = 0.30
    vlm_classifier: Optional[VLMImageClassifier] = None
    vlm_only_candidates: bool = True


@dataclass
class ImageAuditItem:
    """Audit metrics and classification for a single image reference."""

    rel_path: str
    resolved_path: Optional[Path]
    exists: bool
    width: int = 0
    height: int = 0
    aspect_ratio: float = 0.0
    grayscale_std: float = 0.0
    md5: str = ""
    dhash: str = ""
    recommended_width: int = 500
    in_callout: bool = False
    flags: List[str] = field(default_factory=list)
    is_junk_candidate: bool = False
    duplicate_of: Optional[str] = None
    referenced_by_other_chapters: List[str] = field(default_factory=list)
    safe_to_delete: bool = False
    deleted: bool = False
    vlm_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "resolved_path": str(self.resolved_path) if self.resolved_path else None,
            "exists": self.exists,
            "width": self.width,
            "height": self.height,
            "aspect_ratio": round(self.aspect_ratio, 3),
            "grayscale_std": round(self.grayscale_std, 3),
            "md5": self.md5,
            "dhash": self.dhash,
            "recommended_width": self.recommended_width,
            "in_callout": self.in_callout,
            "flags": list(self.flags),
            "is_junk_candidate": self.is_junk_candidate,
            "duplicate_of": self.duplicate_of,
            "referenced_by_other_chapters": list(self.referenced_by_other_chapters),
            "safe_to_delete": self.safe_to_delete,
            "deleted": self.deleted,
            "vlm_reason": self.vlm_reason,
        }


@dataclass
class ImageAuditReport:
    """Full audit report for a Markdown document's embedded images."""

    md_path: Path
    total_refs: int
    unique_images: int
    missing_count: int
    items: List[ImageAuditItem] = field(default_factory=list)
    junk_candidates: List[ImageAuditItem] = field(default_factory=list)
    duplicates: List[ImageAuditItem] = field(default_factory=list)
    unreferenced_files: List[Path] = field(default_factory=list)
    deleted_files: List[Path] = field(default_factory=list)
    protected_files: List[Path] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self, flagged_only: bool = False) -> Dict[str, Any]:
        selected_items = (
            [item for item in self.items if item.flags or item.is_junk_candidate]
            if flagged_only
            else self.items
        )
        return {
            "md_path": str(self.md_path),
            "flagged_only": flagged_only,
            "total_refs": self.total_refs,
            "unique_images": self.unique_images,
            "missing_count": self.missing_count,
            "junk_count": len(self.junk_candidates),
            "duplicate_count": len(self.duplicates),
            "unreferenced_count": len(self.unreferenced_files),
            "junk_candidates": [item.to_dict() for item in self.junk_candidates],
            "duplicates": [item.to_dict() for item in self.duplicates],
            "unreferenced_files": [str(p) for p in self.unreferenced_files],
            "deleted_files": [str(p) for p in self.deleted_files],
            "protected_files": [str(p) for p in self.protected_files],
            "warnings": list(self.warnings),
            "items": [item.to_dict() for item in selected_items],
        }


def _to_opaque_rgb(img: Image.Image) -> Image.Image:
    """Convert `img` to opaque `"RGB"` after compositing alpha/transparency onto white."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def _to_opaque_grayscale(img: Image.Image) -> Image.Image:
    """Convert `img` to grayscale `"L"` after compositing alpha/transparency onto white.

    Prevents black-on-transparent RGBA/LA/palette PNG diagrams from collapsing to solid
    black (`stddev == 0.0`) and falsely tripping the `"blank"` junk detector.
    """
    return _to_opaque_rgb(img).convert("L")


def _tinted_code_box_fraction(img: Image.Image) -> float:
    """Return fraction of pixels matching tinted textbook code-box backgrounds
    (Harris-blue `#c3d2e1`–`#f0f6ff` or light-shaded neutral gray box).
    """
    rgb = _to_opaque_rgb(img)
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    if max(rgb.size) > 240:
        rgb = rgb.copy()
        rgb.thumbnail((240, 240), resampling)
    getter = getattr(rgb, "get_flattened_data", rgb.getdata)
    pixels = list(getter())
    if not pixels:
        return 0.0
    tinted = 0
    for r, g, b in pixels:
        # Harris-blue code box tint OR uniform light-gray shaded code box (excluding pure white)
        if (195 <= r <= 240 and 210 <= g <= 246 and 225 <= b <= 255 and (b - r) >= 8) or (
            218 <= r <= 244 and 218 <= g <= 244 and 218 <= b <= 244 and (max(r, g, b) - min(r, g, b)) <= 6
        ):
            tinted += 1
    return tinted / len(pixels)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit (8x8) perceptual difference hash (dHash) as a 16-char hex string."""
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    gray = _to_opaque_grayscale(img).resize((hash_size + 1, hash_size), resampling)
    getter = getattr(gray, "get_flattened_data", gray.getdata)
    pixels = list(getter())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
    return f"{bits:0{hash_size * hash_size // 4}x}"


def dhash_hamming_distance(h1: str, h2: str) -> int:
    """Return Hamming distance between two hex dHash strings."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def compute_display_width(
    width_px: int,
    height_px: int,
    *,
    in_callout: bool = False,
) -> int:
    """Compute balanced Obsidian display width (`|WIDTH`) from intrinsic pixel dimensions.

    Rules:
    - Small images (`width_px <= 310`): scale up to `<= 1.35x` pixel width, capped `<= 420px`.
    - Medium images (`310 < width_px <= 680`): mapped smoothly to `405–565px`.
    - Wide images (`width_px > 680`): capped at `680–720px`.
    - Inside callouts (`in_callout=True`): capped `<= 620px`.
    """
    if width_px <= 0 or height_px <= 0:
        return 420 if in_callout else 500

    aspect = width_px / max(height_px, 1)

    if width_px <= 310:
        # Up to <= 1.35x pixel width, capped <= 420px
        raw = min(420.0, width_px * 1.35)
        w = int(round(raw / 5.0) * 5)
        w = max(w, min(width_px, 60))
        # Guarantee strictly <= 1.35x and <= 420
        if w > int(width_px * 1.35):
            w = int(width_px * 1.35)
        w = min(w, 420)
    elif width_px <= 680:
        # Medium: smoothly map into 405–565px
        t = (width_px - 310) / (680 - 310)
        raw = 405.0 + t * (565.0 - 405.0)
        w = int(round(raw / 5.0) * 5)
        w = max(405, min(565, w))
    else:
        # Wide: 680–720px cap
        if width_px <= 900:
            w = 680
        elif width_px <= 1200:
            w = 700
        else:
            w = 720

    # Tall portrait figures: keep readable without blowing up vertical height
    if aspect < 0.7 and w > 480:
        w = 480

    if in_callout:
        w = min(w, 620)

    return max(w, 1)


def _compute_grid_cell_width(
    img_path: Optional[Path],
    cols: int,
    *,
    in_callout: bool = False,
) -> int:
    """Compute per-panel width for multi-part `(a)/(b)/(c)/(d)` figure grids."""
    max_per_col = {
        2: 340 if not in_callout else 290,
        3: 240 if not in_callout else 200,
        4: 185 if not in_callout else 155,
    }.get(cols, 280)

    if img_path and img_path.is_file() and img_path.suffix.lower() != ".svg":
        try:
            with Image.open(img_path) as im:
                im_t = ImageOps.exif_transpose(im)
                w_px, h_px = im_t.size
            single = compute_display_width(w_px, h_px, in_callout=in_callout)
            return min(single, max_per_col)
        except _PILLOW_READ_ERRORS:
            pass
    return max_per_col


def _strip_url_query_fragment(target: str) -> str:
    """Strip `#fragment` (e.g. Obsidian `#dark`) and `?query` from a local image path."""
    return re.split(r"[#?]", target, maxsplit=1)[0].strip()


def _resolve_existing_image_path(base_dir: Path, rel_path: str) -> Tuple[Path, bool]:
    """Resolve `rel_path` under `base_dir` with `#fragment`/`?query` stripping and
    NFC/NFD fallback so Windows NTFS and macOS filenames both resolve cleanly.
    """
    clean_rel = _strip_url_query_fragment(unquote(rel_path.strip()))
    candidates: List[str] = []
    for form in ("NFC", "NFD"):
        norm_rel = unicodedata.normalize(form, clean_rel)
        if norm_rel not in candidates:
            candidates.append(norm_rel)

    first_resolved: Optional[Path] = None
    for cand in candidates:
        try:
            p = (base_dir / cand).resolve()
        except OSError:
            continue
        if first_resolved is None:
            first_resolved = p
        if p.is_file():
            return p, True

    # Fallback: scan parent directory matching NFC-normalized filename (handles mixed NFC/NFD on NTFS)
    if first_resolved is not None and first_resolved.parent.is_dir():
        target_nfc = unicodedata.normalize("NFC", first_resolved.name).lower()
        try:
            for entry in first_resolved.parent.iterdir():
                if (
                    unicodedata.normalize("NFC", entry.name).lower() == target_nfc
                    and entry.is_file()
                ):
                    return entry.resolve(), True
        except OSError:
            pass

    return (first_resolved or (base_dir / clean_rel).resolve()), False


def _canonical_path_key(path: Path) -> str:
    """Return NFC-normalized, case-folded absolute path key for cross-chapter indexing."""
    return unicodedata.normalize("NFC", str(path.resolve())).replace("\\", "/").lower()


def _extract_image_refs_from_text(text: str) -> List[Tuple[str, bool, str, str]]:
    """Return list of `(rel_path, in_callout, surrounding_context, kind)` in document order."""
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(text)
    lines = masked.split("\n")
    refs: List[Tuple[str, bool, str, str]] = []

    for idx, line in enumerate(lines):
        in_callout = line.lstrip().startswith(">")
        ctx_start = max(0, idx - 2)
        ctx_end = min(len(lines), idx + 3)
        ctx = "\n".join(lines[ctx_start:ctx_end])

        for m in _MD_IMAGE_RE.finditer(line):
            raw_t = m.group("target_ab") or m.group("target") or ""
            target = _strip_url_query_fragment(unicodedata.normalize("NFC", unquote(raw_t.strip())))
            if target and not re.match(r"^(?:https?:|data:)", target, re.IGNORECASE):
                refs.append((target, in_callout, ctx, "md"))

        for m in _HTML_IMG_RE.finditer(line):
            target = _strip_url_query_fragment(unicodedata.normalize("NFC", unquote(m.group(1).strip())))
            if target and not re.match(r"^(?:https?:|data:)", target, re.IGNORECASE):
                refs.append((target, in_callout, ctx, "html"))

        for m in _WIKI_IMG_RE.finditer(line):
            target = _strip_url_query_fragment(unicodedata.normalize("NFC", unquote(m.group(1).strip())))
            if target:
                refs.append((target, in_callout, ctx, "wiki"))

    return refs


_PIPELINE_STAGE_SUFFIXES = frozenset(
    {"vi", "en", "polished", "raw", "fixed", "bak", "orig", "tmp", "translated", "clean", "draft"}
)
_CHAPTER_NUM_IN_NAME_RE = re.compile(
    r"(?:^|[\s_\-/])(?:ch(?:apter)?|chuong|chương)[\s_\-]*0*(\d+)(?![0-9])",
    re.IGNORECASE,
)


def _pipeline_base_stem(path: Path) -> str:
    """Strip `.md` and stacked pipeline stage suffixes (`.vi`, `.polished`, `.raw`, ...)."""
    name = path.name
    if name.lower().endswith(".md"):
        name = name[:-3]
    while "." in name:
        base, ext = name.rsplit(".", 1)
        if ext.lower() in _PIPELINE_STAGE_SUFFIXES and base:
            name = base
        else:
            break
    return name


def _extract_chapter_num_from_name(name: str) -> Optional[int]:
    m = _CHAPTER_NUM_IN_NAME_RE.search(unicodedata.normalize("NFC", name))
    return int(m.group(1)) if m else None


def _extract_frontmatter_alias_stems(md_file: Path) -> set[str]:
    """Read YAML frontmatter `aliases` from `md_file` (if any) as lowercase stems/base stems."""
    aliases: set[str] = set()
    if not md_file.is_file():
        return aliases
    try:
        from .frontmatter import _parse_frontmatter_raw

        raw_text = md_file.read_text(encoding="utf-8")
        meta, _, _, _ = _parse_frontmatter_raw(raw_text)
        raw_aliases = meta.get("aliases")
        if isinstance(raw_aliases, str):
            raw_aliases = [raw_aliases]
        if isinstance(raw_aliases, list):
            for entry in raw_aliases:
                s = str(entry).strip()
                if not s:
                    continue
                if s.lower().endswith(".md"):
                    s = s[:-3]
                aliases.add(s.lower())
                aliases.add(_pipeline_base_stem(Path(f"{s}.md")).lower())
    except (OSError, UnicodeDecodeError):
        pass
    return aliases


def _is_same_chapter_pipeline_sibling(
    candidate: Path,
    target: Path,
    *,
    target_base: str,
    target_ch_num: Optional[int],
    target_aliases: set[str],
) -> bool:
    """Return True iff `candidate` is a pipeline sibling of `target` in the exact same directory.

    Excludes same-directory pipeline artifacts (`<stem>.md`, `<stem>.vi.md`, `<stem>.polished.md`,
    frontmatter alias lineage, or chapter-folder stem siblings like `ch01_foo/ch01_foo.vi.md`
    next to `ch01_foo/Chương 01 - Foo.md`), while ALWAYS protecting sibling chapters in other
    directories and distinct chapter files in the same vault folder (`ch09.md` vs `ch10.md`).
    """
    if candidate.parent != target.parent:
        return False

    cand_stem_l = candidate.stem.lower()
    cand_base = _pipeline_base_stem(candidate).lower()

    # 1. Identical pipeline base stem (e.g. ch01.md / ch01.vi.md / ch01.polished.md)
    if cand_base == target_base:
        return True

    # 2. Explicit pipeline lineage recorded in target's YAML frontmatter `aliases`
    if cand_stem_l in target_aliases or cand_base in target_aliases:
        return True

    # 3. Single-chapter folder lineage where one file's base stem matches the directory name
    #    (e.g. `ch01_from_zero_to_one/ch01_from_zero_to_one.vi.md` vs `Chương 01 - ... .md`)
    dir_name_l = target.parent.name.lower()
    cand_ch_num = _extract_chapter_num_from_name(cand_base)
    if cand_base == dir_name_l:
        if target_ch_num is None or cand_ch_num is None or target_ch_num == cand_ch_num:
            return True
    if target_base == dir_name_l:
        eff_target_ch = target_ch_num if target_ch_num is not None else _extract_chapter_num_from_name(dir_name_l)
        if eff_target_ch is not None and cand_ch_num == eff_target_ch:
            return True

    return False


def scan_vault_image_references(
    vault_root: Path,
    exclude_md: Optional[Path] = None,
) -> Dict[str, List[Path]]:
    """Scan all `*.md` files under `vault_root` (excluding `exclude_md` and its
    same-directory pipeline sibling files) for image references.

    Returns a mapping from both NFC-normalized basename AND normalized relative path to
    the list of Markdown files referencing that image.
    """
    root = Path(vault_root).expanduser().resolve()
    excl = Path(exclude_md).expanduser().resolve() if exclude_md else None
    ref_map: Dict[str, List[Path]] = {}

    if not root.exists():
        return ref_map

    excl_base = _pipeline_base_stem(excl).lower() if excl is not None else ""
    excl_ch_num = _extract_chapter_num_from_name(excl.stem) if excl is not None else None
    excl_aliases = _extract_frontmatter_alias_stems(excl) if excl is not None else set()

    for md_file in sorted(root.rglob("*.md")):
        resolved = md_file.resolve()
        if excl is not None:
            if resolved == excl:
                continue
            if _is_same_chapter_pipeline_sibling(
                resolved,
                excl,
                target_base=excl_base,
                target_ch_num=excl_ch_num,
                target_aliases=excl_aliases,
            ):
                continue
        try:
            text = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        seen_in_file: set[str] = set()
        for rel_path, _, _, kind in _extract_image_refs_from_text(text):
            keys_for_ref: List[str] = []
            # 1. Resolved path relative to the linking Markdown file's directory
            rel_resolved, _ = _resolve_existing_image_path(resolved.parent, rel_path)
            keys_for_ref.append(_canonical_path_key(rel_resolved))

            # 2. Vault-root-relative path (Obsidian "Absolute path in vault" mode)
            vault_resolved, vault_exists = _resolve_existing_image_path(root, rel_path)
            if vault_exists:
                keys_for_ref.append(_canonical_path_key(vault_resolved))

            # 3. Bare Obsidian wiki-embed (`![[image.png]]` with no directory separator)
            norm = unicodedata.normalize("NFC", rel_path).replace("\\", "/").lstrip("./")
            if kind == "wiki" and "/" not in norm:
                keys_for_ref.append("wiki:" + norm.lower())

            for key in keys_for_ref:
                if key not in seen_in_file:
                    seen_in_file.add(key)
                    ref_map.setdefault(key, []).append(resolved)

    return ref_map


def _is_referenced_elsewhere(
    rel_path: str,
    resolved_path: Optional[Path],
    other_refs: Dict[str, List[Path]],
) -> List[str]:
    keys: List[str] = []
    if resolved_path is not None:
        keys.append(_canonical_path_key(resolved_path))
        base = unicodedata.normalize("NFC", resolved_path.name).lower()
        keys.append("wiki:" + base)
    else:
        norm = unicodedata.normalize("NFC", rel_path).replace("\\", "/").lstrip("./").lower()
        keys.append("wiki:" + Path(norm).name)

    holders: List[Path] = []
    seen: set[Path] = set()
    for key in keys:
        for p in other_refs.get(key, []):
            if p not in seen:
                seen.add(p)
                holders.append(p)
    return [str(p) for p in holders]


def _cleanup_deleted_image_refs_in_markdown(
    text: str,
    md_dir: Path,
    *,
    removed_paths: set[Path],
    redirect_paths: Dict[Path, str],
) -> str:
    """Atomically remove deleted junk image references (and redirect deleted exact duplicates)
    in `text` while protecting YAML frontmatter, fenced/inline code, and HTML comments.
    """
    if not removed_paths and not redirect_paths:
        return text

    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(text)

    def _resolve_target(raw_t: str) -> Optional[Path]:
        decoded = _strip_url_query_fragment(unicodedata.normalize("NFC", unquote(raw_t.strip())))
        if not decoded or re.match(r"^(?:https?:|data:)", decoded, re.IGNORECASE):
            return None
        res_p, _ = _resolve_existing_image_path(md_dir, decoded)
        return res_p

    out_lines: List[str] = []
    for line in masked.split("\n"):
        # Check standalone Markdown image line first so we drop the entire empty line cleanly
        m_std = _STANDALONE_IMG_LINE_RE.match(line)
        if m_std:
            raw_p = m_std.group("path_ab") or m_std.group("path") or ""
            res_p = _resolve_target(raw_p)
            if res_p in redirect_paths:
                bq = m_std.group("bq") or ""
                alt = m_std.group("alt")
                tail = m_std.group("tail") or ""
                new_t = redirect_paths[res_p]
                rendered_t = f"<{new_t}>" if " " in new_t else new_t
                out_lines.append(f"{bq}![{alt}]({rendered_t}{tail})")
                continue
            if res_p in removed_paths:
                continue

        # Handle inline Markdown images, HTML <img>, and Obsidian ![[...]] embeds
        new_line = line

        def _repl_md(m: re.Match[str]) -> str:
            raw_t = m.group("target_ab") or m.group("target") or ""
            res_p = _resolve_target(raw_t)
            if res_p in redirect_paths:
                new_t = redirect_paths[res_p]
                rendered_t = f"<{new_t}>" if " " in new_t else new_t
                return f"![{m.group('alt')}]({rendered_t}{m.group('tail') or ''})"
            if res_p in removed_paths:
                return ""
            return m.group(0)

        new_line = _MD_IMAGE_RE.sub(_repl_md, new_line)

        def _repl_html(m: re.Match[str]) -> str:
            res_p = _resolve_target(m.group(1))
            if res_p in redirect_paths:
                return m.group(0).replace(m.group(1), redirect_paths[res_p], 1)
            if res_p in removed_paths:
                return ""
            return m.group(0)

        new_line = re.sub(
            r'<img\b[^>]*?\bsrc=["\']([^"\']+)["\'][^>]*?/?>',
            _repl_html,
            new_line,
            flags=re.IGNORECASE,
        )

        def _repl_wiki(m: re.Match[str]) -> str:
            res_p = _resolve_target(m.group(1))
            if res_p in redirect_paths:
                return m.group(0).replace(m.group(1), redirect_paths[res_p], 1)
            if res_p in removed_paths:
                return ""
            return m.group(0)

        new_line = _WIKI_IMG_RE.sub(_repl_wiki, new_line)

        # If a non-blank line became completely empty (or bare `>`) solely because an image was stripped, drop it
        if line.strip() and not new_line.strip():
            continue
        out_lines.append(new_line)

    rebuilt = "\n".join(out_lines)
    rebuilt = re.sub(r"\n{3,}", "\n\n", rebuilt)
    return masker.unmask(rebuilt)


def audit_images(
    md_path: Path,
    opts: Optional[ImageAuditOptions] = None,
) -> ImageAuditReport:
    """Inspect all images embedded in `md_path` using Pillow, flag junk/duplicates,
    compute balanced Obsidian display widths, and enforce cross-chapter vault deletion safety.

    Dry-run by default (`opts.apply=False`). Files on disk are ONLY deleted when
    `opts.apply=True` AND `opts.delete_junk=True` AND `item.safe_to_delete=True`
    (auto-deletable junk flags only — never `near_duplicate` or `badge_icon`, and
    zero other chapters under `vault_root` reference the file). When files are deleted,
    their Markdown references in `md_path` are atomically removed (or redirected for
    exact duplicates) so Gate 1 `verify-md` remains green.
    """
    opts = opts or ImageAuditOptions()
    src_md = Path(md_path).expanduser().resolve()
    if not src_md.is_file():
        raise FileNotFoundError(f"Markdown file not found: {src_md}")

    md_dir = src_md.parent
    vault_root = (
        Path(opts.vault_root).expanduser().resolve()
        if opts.vault_root is not None
        else md_dir
    )

    raw_md_bytes = src_md.read_bytes()
    raw_text = raw_md_bytes.decode("utf-8")
    had_crlf = "\r\n" in raw_text
    text = raw_text.replace("\r\n", "\n")
    refs = _extract_image_refs_from_text(text)

    # Scan sibling/vault chapters BEFORE any deletion decision
    other_chapter_refs = scan_vault_image_references(vault_root, exclude_md=src_md)

    items: List[ImageAuditItem] = []
    seen_md5: Dict[str, Tuple[str, Path]] = {}
    seen_dhashes: List[Tuple[str, str, Path, float]] = []  # (dhash, rel_path, resolved_path, aspect_ratio)
    referenced_resolved: set[Path] = set()
    warnings: List[str] = []

    if opts.vault_root is None:
        warnings.append(
            f"vault_root not specified; cross-chapter protection only scans {md_dir}."
        )

    for rel_path, in_callout, context, _kind in refs:
        candidate_path, exists = _resolve_existing_image_path(md_dir, rel_path)
        item = ImageAuditItem(
            rel_path=rel_path,
            resolved_path=candidate_path,
            exists=exists,
            in_callout=in_callout,
        )

        if not exists:
            item.flags.append("missing")
            item.is_junk_candidate = True
            item.recommended_width = 420 if in_callout else 500
            items.append(item)
            continue

        referenced_resolved.add(candidate_path)
        item.referenced_by_other_chapters = _is_referenced_elsewhere(
            rel_path, candidate_path, other_chapter_refs
        )

        # Exempt vector `.svg` diagrams from Pillow raster inspection (Pillow cannot decode SVG)
        if candidate_path.suffix.lower() == ".svg":
            try:
                item.md5 = hashlib.md5(candidate_path.read_bytes()).hexdigest()
            except OSError as exc:
                warnings.append(f"Failed to read SVG {candidate_path}: {exc}")
            item.recommended_width = 420 if in_callout else 500
            if item.md5 and item.md5 in seen_md5:
                first_rel, first_res = seen_md5[item.md5]
                if candidate_path != first_res:
                    item.flags.append("exact_duplicate")
                    item.duplicate_of = first_rel
                    item.is_junk_candidate = True
            elif item.md5:
                seen_md5[item.md5] = (rel_path, candidate_path)
            item.safe_to_delete = False
            items.append(item)
            continue

        tinted_code_frac = 0.0
        try:
            raw_bytes = candidate_path.read_bytes()
            item.md5 = hashlib.md5(raw_bytes).hexdigest()

            with Image.open(candidate_path) as im:
                im_t = ImageOps.exif_transpose(im)
                w, h = im_t.size
                item.width = w
                item.height = h
                item.aspect_ratio = (w / h) if h > 0 else 0.0

                gray = _to_opaque_grayscale(im_t)
                stat = ImageStat.Stat(gray)
                item.grayscale_std = float(stat.stddev[0]) if stat.stddev else 0.0
                item.dhash = compute_dhash(im_t)
                if w >= opts.code_box_min_width_px and item.grayscale_std >= opts.blank_std_threshold:
                    tinted_code_frac = _tinted_code_box_fraction(im_t)

            item.recommended_width = compute_display_width(
                item.width, item.height, in_callout=in_callout
            )
        except _PILLOW_READ_ERRORS as exc:
            item.flags.append("corrupt")
            item.is_junk_candidate = True
            item.safe_to_delete = len(item.referenced_by_other_chapters) == 0
            warnings.append(f"Failed to read image {candidate_path}: {exc}")
            items.append(item)
            continue

        # Blank / near-blank frame check
        if item.grayscale_std < opts.blank_std_threshold:
            item.flags.append("blank")

        # Tiny icon check
        if max(item.width, item.height) < opts.tiny_threshold_px:
            item.flags.append("tiny_icon")
        else:
            # Badge-sized narrow/margin icons (e.g. `OPTIONAL`, `Web Enhanced`)
            min_dim = min(item.width, item.height)
            max_dim = max(item.width, item.height)
            has_fig_caption = bool(
                re.search(rf"\b(?:hình|figure|fig\.)\s+{_FIG_NUM_PAT}", context, re.IGNORECASE)
            )
            if min_dim <= opts.badge_min_dim_px and max_dim <= opts.badge_max_dim_px:
                item.flags.append("badge_icon")
            elif _BADGE_CONTEXT_RE.search(context) and max_dim <= 240:
                item.flags.append("badge_icon")
            elif max_dim <= 115 and not has_fig_caption:
                item.flags.append("badge_icon")

        # Decorative rule/bar check
        if item.aspect_ratio > opts.max_aspect_ratio or (
            item.aspect_ratio > 0 and item.aspect_ratio < (1.0 / opts.max_aspect_ratio)
        ):
            item.flags.append("decorative_bar")

        # Wide tinted code-box screenshot check (review-only, NEVER auto-deleted!)
        if (
            "blank" not in item.flags
            and item.width >= opts.code_box_min_width_px
            and tinted_code_frac >= opts.code_box_tint_threshold
        ):
            item.flags.append("code_box_screenshot")

        # Exact MD5 duplicate check (only flag DIFFERENT files on disk; repeated valid refs to the
        # exact same image path are legitimate reuse, never junk!)
        if item.md5 in seen_md5:
            first_rel, first_res = seen_md5[item.md5]
            if candidate_path != first_res:
                item.flags.append("exact_duplicate")
                item.duplicate_of = first_rel
        else:
            seen_md5[item.md5] = (rel_path, candidate_path)
            # Near-duplicate perceptual dHash check (only for non-blank images with matching aspect ratio ±5%)
            if "blank" not in item.flags and item.dhash:
                for prev_dh, prev_rel, prev_res, prev_ar in seen_dhashes:
                    if prev_res == candidate_path:
                        continue
                    max_ar = max(item.aspect_ratio, prev_ar)
                    ar_close = (
                        max_ar > 0
                        and abs(item.aspect_ratio - prev_ar) / max_ar <= 0.05
                    )
                    if ar_close and dhash_hamming_distance(item.dhash, prev_dh) <= opts.near_dup_hamming:
                        item.flags.append("near_duplicate")
                        item.duplicate_of = prev_rel
                        break
                seen_dhashes.append((item.dhash, rel_path, candidate_path, item.aspect_ratio))

        # Optional pluggable VLM classifier confirmation
        prelim_junk = bool(item.flags)
        if opts.vlm_classifier is not None and (
            prelim_junk or not opts.vlm_only_candidates
        ):
            try:
                verdict = opts.vlm_classifier.classify(candidate_path, context=context)
                item.vlm_reason = verdict.reason
                if verdict.is_junk and "vlm_junk" not in item.flags:
                    item.flags.append("vlm_junk")
                elif not verdict.is_junk and prelim_junk:
                    # VLM overrode heuristic junk flag (except missing/corrupt/exact_duplicate)
                    item.flags = [
                        f for f in item.flags if f in ("missing", "corrupt", "exact_duplicate")
                    ]
            except Exception as exc:
                warnings.append(f"VLM classifier error on {candidate_path.name}: {exc}")

        item.is_junk_candidate = bool(item.flags)
        has_auto_deletable = bool(set(item.flags) & _AUTO_DELETABLE_FLAGS)
        item.safe_to_delete = (
            item.exists
            and has_auto_deletable
            and len(item.referenced_by_other_chapters) == 0
        )
        items.append(item)

    # Check unreferenced files in local `images/` folder (excluding files referenced by sibling chapters!)
    unreferenced_files: List[Path] = []
    images_dir = md_dir / "images"
    if images_dir.is_dir():
        for img_file in sorted(images_dir.iterdir()):
            if not img_file.is_file():
                continue
            res_img = img_file.resolve()
            if res_img in referenced_resolved:
                continue
            if _is_referenced_elsewhere(f"images/{img_file.name}", res_img, other_chapter_refs):
                continue
            unreferenced_files.append(res_img)

    # Apply deletions ONLY when explicitly requested AND vault-safe
    deleted_files: List[Path] = []
    protected_files: List[Path] = []
    deleted_set: set[Path] = set()
    removed_ref_paths: set[Path] = set()
    redirect_ref_paths: Dict[Path, str] = {}

    for item in items:
        if not item.is_junk_candidate or not item.exists or item.resolved_path is None:
            continue
        if item.referenced_by_other_chapters:
            protected_files.append(item.resolved_path)
            warnings.append(
                f"Protected {item.resolved_path.name} from deletion: referenced by "
                f"{len(item.referenced_by_other_chapters)} other chapter(s)."
            )
            continue
        # Never auto-delete items that only carry review-only flags (e.g., `near_duplicate`, `badge_icon`)
        if not item.safe_to_delete:
            continue
        # Never delete the primary copy of an exact duplicate if the same path is kept earlier!
        if "exact_duplicate" in item.flags and item.duplicate_of == item.rel_path:
            continue
        if opts.apply and opts.delete_junk:
            # Verify no non-junk reference in this same document points to the same file
            same_file_kept = any(
                other.resolved_path == item.resolved_path and not other.is_junk_candidate
                for other in items
            )
            if same_file_kept:
                protected_files.append(item.resolved_path)
                continue
            if item.resolved_path not in deleted_set and item.resolved_path.exists():
                item.resolved_path.unlink()
                deleted_set.add(item.resolved_path)
                deleted_files.append(item.resolved_path)
                item.deleted = True
                # Track Markdown reference cleanup: redirect exact duplicates to canonical copy,
                # remove all other confirmed junk references so `verify-md` stays green.
                is_pure_exact_dup = (
                    set(item.flags) == {"exact_duplicate"}
                    and item.duplicate_of is not None
                    and (md_dir / item.duplicate_of).resolve() not in deleted_set
                )
                if is_pure_exact_dup and item.duplicate_of:
                    redirect_ref_paths[item.resolved_path] = item.duplicate_of
                else:
                    removed_ref_paths.add(item.resolved_path)

    # Atomically update `src_md` to remove/redirect references to any deleted files
    if deleted_files and (removed_ref_paths or redirect_ref_paths):
        cleaned_md = _cleanup_deleted_image_refs_in_markdown(
            text,
            md_dir,
            removed_paths=removed_ref_paths,
            redirect_paths=redirect_ref_paths,
        )
        if cleaned_md != text:
            if had_crlf:
                cleaned_md = cleaned_md.replace("\n", "\r\n")
            src_md.write_bytes(cleaned_md.encode("utf-8"))

    junk_candidates = [it for it in items if it.is_junk_candidate]
    duplicates = [
        it for it in items if "exact_duplicate" in it.flags or "near_duplicate" in it.flags
    ]
    missing_count = sum(1 for it in items if not it.exists)
    unique_paths = {it.rel_path for it in items}

    return ImageAuditReport(
        md_path=src_md,
        total_refs=len(refs),
        unique_images=len(unique_paths),
        missing_count=missing_count,
        items=items,
        junk_candidates=junk_candidates,
        duplicates=duplicates,
        unreferenced_files=unreferenced_files,
        deleted_files=deleted_files,
        protected_files=protected_files,
        warnings=warnings,
    )


def build_audit_contact_sheet(
    report: ImageAuditReport,
    output_path: Path,
    *,
    flagged_only: bool = True,
    columns: int = 4,
    thumb_size: Tuple[int, int] = (240, 180),
    padding: int = 12,
    label_height: int = 54,
    max_images: int = 64,
) -> Optional[Path]:
    """Render a Pillow contact-sheet grid JPEG/PNG of audited images for visual/VLM review.

    When `flagged_only=True` (default), includes only items with flags (`tiny_icon`,
    `blank`, `badge_icon`, `near_duplicate`, `exact_duplicate`, `decorative_bar`,
    `corrupt`, `missing`, `vlm_junk`). Returns `None` if zero items match without
    writing an empty file.
    """
    raw_items = (
        [it for it in report.items if it.flags or it.is_junk_candidate]
        if flagged_only
        else list(report.items)
    )
    if not raw_items:
        return None

    # Deduplicate by resolved_path/rel_path while preserving order
    selected: List[ImageAuditItem] = []
    seen_keys: set[str] = set()
    for it in raw_items:
        key = str(it.resolved_path) if it.resolved_path else it.rel_path
        if key in seen_keys:
            continue
        seen_keys.add(key)
        selected.append(it)
        if len(selected) >= max_images:
            break

    if not selected:
        return None

    cols = max(1, min(columns, len(selected)))
    rows = (len(selected) + cols - 1) // cols
    tw, th = max(64, thumb_size[0]), max(64, thumb_size[1])
    border_pad = 4
    cell_w = tw + 2 * border_pad
    cell_h = th + border_pad + label_height

    canvas_w = cols * cell_w + (cols + 1) * padding
    canvas_h = rows * cell_h + (rows + 1) * padding
    sheet = Image.new("RGB", (canvas_w, canvas_h), (245, 246, 248))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    resampling = getattr(Image, "Resampling", Image).LANCZOS

    def _fit_text(txt: str, max_chars: int = 34) -> str:
        return txt if len(txt) <= max_chars else (txt[: max_chars - 3] + "...")

    for idx, it in enumerate(selected):
        r = idx // cols
        c = idx % cols
        x0 = padding + c * (cell_w + padding)
        y0 = padding + r * (cell_h + padding)
        x1 = x0 + cell_w
        y1 = y0 + cell_h

        # Severity border color: red for auto-deletable/missing, amber for review-only, gray for clean
        flag_set = set(it.flags)
        if flag_set & (_AUTO_DELETABLE_FLAGS | {"missing"}):
            border_color = (220, 53, 69)
        elif flag_set:
            border_color = (217, 119, 6)
        else:
            border_color = (180, 185, 192)

        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=border_color, width=2)

        tx0 = x0 + border_pad
        ty0 = y0 + border_pad
        tx1 = tx0 + tw
        ty1 = ty0 + th
        draw.rectangle([tx0, ty0, tx1, ty1], fill=(248, 249, 250), outline=(225, 228, 232), width=1)

        placeholder_label: Optional[str] = None
        if not it.exists or it.resolved_path is None or not it.resolved_path.is_file():
            placeholder_label = "[MISSING]"
        elif it.resolved_path.suffix.lower() == ".svg":
            placeholder_label = "[SVG]"
        else:
            try:
                with Image.open(it.resolved_path) as im:
                    im_t = ImageOps.exif_transpose(im)
                    if im_t.mode in ("RGBA", "LA") or (
                        im_t.mode == "P" and "transparency" in im_t.info
                    ):
                        rgba = im_t.convert("RGBA")
                        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                        rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                    else:
                        rgb = im_t.convert("RGB")
                    thumb = ImageOps.contain(rgb, (tw - 4, th - 4), resampling)
                    px = tx0 + (tw - thumb.width) // 2
                    py = ty0 + (th - thumb.height) // 2
                    sheet.paste(thumb, (px, py))
            except _PILLOW_READ_ERRORS:
                placeholder_label = "[CORRUPT]"

        if placeholder_label:
            draw.line([tx0, ty0, tx1, ty1], fill=(210, 214, 220), width=1)
            draw.line([tx0, ty1, tx1, ty0], fill=(210, 214, 220), width=1)
            draw.text((tx0 + 8, ty0 + th // 2 - 6), placeholder_label, fill=(140, 40, 40), font=font)

        # Compact 3-line caption below thumbnail
        name = Path(it.rel_path).name
        line1 = _fit_text(f"#{idx + 1} {name}")
        dims = f"{it.width}x{it.height} | std={it.grayscale_std:.1f}" if it.exists else "missing"
        line2 = _fit_text(dims)
        flags_str = ", ".join(it.flags) if it.flags else "clean"
        line3 = _fit_text(f"[{flags_str}]")

        ly = ty1 + 4
        draw.text((tx0 + 2, ly), line1, fill=(25, 25, 25), font=font)
        draw.text((tx0 + 2, ly + 15), line2, fill=(90, 95, 105), font=font)
        draw.text((tx0 + 2, ly + 30), line3, fill=border_color, font=font)

    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_p.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        sheet.save(out_p, format="JPEG", quality=90)
    else:
        sheet.save(out_p)
    return out_p


def _strip_existing_width_from_alt(alt: str) -> Tuple[str, Optional[int]]:
    """Split `alt|WIDTH` or `alt\\|WIDTH` into `(clean_alt, existing_width)`."""
    m = re.match(r"^(.*?)(?:\\)?\|(\d+)\s*$", alt.strip())
    if m:
        return m.group(1).strip(), int(m.group(2))
    return alt.strip(), None


def _compute_width_for_relpath(
    rel_path: str,
    base_dir: Optional[Path],
    *,
    in_callout: bool = False,
) -> int:
    if base_dir is not None:
        img_path, exists = _resolve_existing_image_path(base_dir, rel_path)
        if exists and img_path.suffix.lower() != ".svg":
            try:
                with Image.open(img_path) as im:
                    im_t = ImageOps.exif_transpose(im)
                    w_px, h_px = im_t.size
                return compute_display_width(w_px, h_px, in_callout=in_callout)
            except _PILLOW_READ_ERRORS:
                pass
    return 420 if in_callout else 500


def _sanitize_alt_text(raw: str) -> str:
    """Keep generated Markdown alt text free of syntax-breaking characters (`[`, `]`, `|`, `$`)."""
    cleaned = re.sub(r"[\[\]|$]+", "", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:80].rstrip(" .,:;")


def _unwrap_caption_title(raw: str, em_open: str, em_mid: str) -> str:
    """Unwrap caption emphasis without ever stripping trailing `**bold**` terms inside the title."""
    title = (raw or "").strip()
    if em_open and not em_mid:
        # Caption wrapper opened before keyword and stayed open through the title (`*Hình 1.1: ...*`)
        if title.endswith(em_open):
            title = title[: -len(em_open)].strip()
    else:
        # Label is already balanced or unemphasized: only unwrap if the ENTIRE title is one emphasis pair
        for marker in ("**", "*"):
            mlen = len(marker)
            if (
                len(title) > 2 * mlen
                and title.startswith(marker)
                and title.endswith(marker)
                and marker not in title[mlen:-mlen]
            ):
                title = title[mlen:-mlen].strip()
                break
    return title


def _extract_caption_title(m_cap: re.Match[str]) -> str:
    """Extract caption title from `_FIG_CAPTION_RE`, preserving trailing `**bold**` terms."""
    return _unwrap_caption_title(
        m_cap.group("title") or "",
        m_cap.group("em_open") or "",
        m_cap.group("em_mid") or "",
    )


def _build_grid_table(
    panels: Sequence[Tuple[str, str, str]],
    fig_num: Optional[str],
    caption_title: str,
    *,
    base_dir: Optional[Path] = None,
    in_callout: bool = False,
    bq_prefix: str = "",
    grid_4_layout: str = "2x2",
) -> str:
    """Build an Obsidian GFM figure grid table using escaped `\\|WIDTH` and `:---:` alignment.

    `panels` is a sequence of `(rel_path, existing_alt, sublabel)` tuples.
    Supports `1x2`, `1x3`, `1x4`, `2x2` (4 panels), `2x3` (5–6 panels), and multi-row grids.
    """
    n = len(panels)
    if n == 4 and grid_4_layout == "2x2":
        cols = 2
        row_groups: List[Sequence[Tuple[str, str, str]]] = [panels[0:2], panels[2:4]]
    elif n <= 4:
        cols = n
        row_groups = [panels]
    elif n in (5, 6):
        cols = 3
        row_groups = [panels[i : i + cols] for i in range(0, n, cols)]
    elif n in (7, 8):
        cols = 4
        row_groups = [panels[i : i + cols] for i in range(0, n, cols)]
    else:
        cols = 3
        row_groups = [panels[i : i + cols] for i in range(0, n, cols)]

    def _cell_img(rel_path: str, existing_alt: str, sublabel: str) -> str:
        clean_alt, existing_w = _strip_existing_width_from_alt(existing_alt)
        sub_short = sublabel.split()[0] if sublabel else ""
        if clean_alt:
            alt_text = clean_alt
        elif fig_num:
            alt_text = f"Hình {fig_num}{sub_short}"
        else:
            alt_text = sub_short or "Hình"
        img_file: Optional[Path] = None
        if base_dir is not None:
            resolved_p, exists = _resolve_existing_image_path(base_dir, rel_path)
            if exists:
                img_file = resolved_p
        width = existing_w or _compute_grid_cell_width(
            img_file, cols, in_callout=in_callout
        )
        rendered_path = f"<{rel_path}>" if " " in rel_path else rel_path
        return f"![{alt_text}\\|{width}]({rendered_path})"

    def _cell_lbl(lbl: str) -> str:
        sanitized, _ = sanitize_math_pipes_in_cell(lbl)
        return sanitized

    def _pad_group(grp: Sequence[Tuple[str, str, str]]) -> Tuple[List[str], List[str]]:
        imgs = [_cell_img(p, a, lbl) for p, a, lbl in grp]
        lbls = [_cell_lbl(lbl) for _, _, lbl in grp]
        while len(imgs) < cols:
            imgs.append("")
            lbls.append("")
        return imgs, lbls

    lines: List[str] = []
    first_imgs, first_lbls = _pad_group(row_groups[0])
    lines.append(f"{bq_prefix}| " + " | ".join(first_imgs) + " |")
    lines.append(f"{bq_prefix}| " + " | ".join(":---:" for _ in range(cols)) + " |")
    lines.append(f"{bq_prefix}| " + " | ".join(first_lbls) + " |")

    for grp in row_groups[1:]:
        g_imgs, g_lbls = _pad_group(grp)
        lines.append(f"{bq_prefix}| " + " | ".join(g_imgs) + " |")
        lines.append(f"{bq_prefix}| " + " | ".join(g_lbls) + " |")

    if fig_num:
        cap_line = (
            f"{bq_prefix}*Hình {fig_num}: {caption_title}*"
            if caption_title
            else f"{bq_prefix}*Hình {fig_num}*"
        )
        sep = bq_prefix.rstrip() if bq_prefix.strip() else ""
        lines.append(sep)
        lines.append(cap_line)

    return "\n".join(lines)


def build_multipart_figure_grids(
    text: str,
    base_dir: Optional[Path] = None,
    *,
    grid_4_layout: str = "2x2",
) -> Tuple[str, int]:
    """Detect consecutive multi-part `(a)/(b)/(c)/(d)/(e)/(f)` sub-figures and format them as GFM grids.

    Supports `1x2`, `1x3`, `1x4`, `2x2` (4 panels), `2x3` (5–6 panels), and multi-row layouts with
    escaped `\\|WIDTH` and `:---:` alignment, followed by `*Hình X.y: ...*`.
    """
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(text)
    lines = masked.split("\n")
    n = len(lines)
    out: List[str] = []
    grids_built = 0

    def _skip_blanks(idx: int, bq_prefix: str) -> int:
        while idx < n:
            s = lines[idx].strip()
            if s == "" or (bq_prefix.strip() and re.fullmatch(r"(?:>[ \t]*)+", s)):
                idx += 1
            else:
                break
        return idx

    i = 0
    while i < n:
        m_img = _STANDALONE_IMG_LINE_RE.match(lines[i])
        if not m_img:
            out.append(lines[i])
            i += 1
            continue

        bq = m_img.group("bq") or ""
        in_callout = ">" in bq

        # Collect a contiguous run of `(image, sublabel)` pairs (up to 12 panels),
        # stopping if a sublabel restarts at `(a)` (new separate figure).
        panels: List[Tuple[str, str, str]] = []
        last_sub_char: Optional[str] = None
        cursor = i
        while cursor < n and len(panels) < 12:
            cur_img = _STANDALONE_IMG_LINE_RE.match(lines[cursor])
            if not cur_img or (cur_img.group("bq") or "") != bq:
                break
            after_img = _skip_blanks(cursor + 1, bq)
            if after_img >= n:
                break
            cur_lbl = _SUBLABEL_RE.match(lines[after_img])
            if not cur_lbl or (cur_lbl.group("bq") or "") != bq:
                break
            lbl_text = cur_lbl.group("label").strip()
            sub_char = lbl_text[1].lower() if len(lbl_text) >= 2 else ""
            if panels and sub_char == "a":
                break
            if last_sub_char and sub_char and ord(sub_char) <= ord(last_sub_char):
                break
            last_sub_char = sub_char
            raw_p = (cur_img.group("path_ab") or cur_img.group("path") or "").strip()
            panels.append(
                (
                    raw_p,
                    cur_img.group("alt").strip(),
                    lbl_text,
                )
            )
            cursor = _skip_blanks(after_img + 1, bq)

        if len(panels) >= 2:
            # Check for trailing figure caption right after the last sublabel
            # (guarded by `_PROSE_FIG_REF_RE` so prose `Hình 10.1 minh họa ...` is untouched!)
            fig_num: Optional[str] = None
            cap_title = ""
            end_idx = cursor
            if cursor < n:
                m_cap = _FIG_CAPTION_RE.match(lines[cursor])
                if m_cap and (m_cap.group("bq") or "") == bq:
                    kw = m_cap.group("kw")
                    em_open = m_cap.group("em_open")
                    sep_punct = m_cap.group("sep_pre") or m_cap.group("sep_post")
                    cand_title = _extract_caption_title(m_cap)
                    is_strict_caption = (
                        kw in ("HÌNH", "FIGURE", "FIG", "FIG.")
                        or bool(em_open)
                        or bool(sep_punct)
                    )
                    if is_strict_caption or (
                        not _PROSE_FIG_REF_RE.match(cand_title) and len(cand_title) <= 160
                    ):
                        fig_num = m_cap.group("num")
                        cap_title = cand_title
                        end_idx = cursor + 1
                        # Merge wrapped continuation caption line if single non-blank non-structural line
                        if end_idx < n and lines[cursor].endswith("  "):
                            nxt_l = lines[end_idx].strip()
                            if nxt_l and not nxt_l.startswith(("#", "!", "|", ">", "-", "*", "$")):
                                cap_title = f"{cap_title} {nxt_l}".strip()
                                end_idx += 1

            grid_md = _build_grid_table(
                panels,
                fig_num=fig_num,
                caption_title=cap_title,
                base_dir=base_dir,
                in_callout=in_callout,
                bq_prefix=bq,
                grid_4_layout=grid_4_layout,
            )
            out.append(grid_md)
            # ALWAYS ensure a blank line after a figure grid block so adjacent tables/images
            # never merge into the grid (since `cursor = _skip_blanks(...)` may have advanced
            # past the original separator blank line).
            if end_idx < n:
                nxt_s = lines[end_idx].strip()
                if in_callout:
                    if nxt_s and not re.fullmatch(r"(?:>[ \t]*)+", nxt_s):
                        out.append(bq.rstrip() if lines[end_idx].lstrip().startswith(">") else "")
                elif nxt_s != "":
                    out.append("")
            grids_built += 1
            i = end_idx
            continue

        out.append(lines[i])
        i += 1

    return masker.unmask("\n".join(out)), grids_built


def normalize_images_and_captions(
    text: str,
    base_dir: Optional[Path] = None,
) -> Tuple[str, Dict[str, int]]:
    """Normalize single image widths (`|WIDTH`) and figure captions (`*Hình X.y: ...*`).

    Handles:
    - `![](images/...)` + blank or hard-break `  \\n` + `HÌNH X.y Title` ->
      `![Hình X.y Title|WIDTH](images/...)\\n\\n*Hình X.y: Title*`
    - Merging broken multi-line captions (e.g. trailing `  ` hard breaks)
    - Standalone ALL-CAPS `HÌNH X.y ...` after code blocks / HTML tables -> `*Hình X.y: ...*`
    """
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(text)
    lines = masked.split("\n")
    n = len(lines)
    out: List[str] = []
    stats = {"images_normalized": 0, "captions_normalized": 0}

    i = 0
    while i < n:
        line = lines[i]
        m_img = _STANDALONE_IMG_LINE_RE.match(line)
        if m_img:
            bq = m_img.group("bq") or ""
            in_callout = ">" in bq
            alt_raw = m_img.group("alt").strip()
            is_ab = m_img.group("path_ab") is not None
            rel_path = (m_img.group("path_ab") or m_img.group("path") or "").strip()
            tail = m_img.group("tail") or ""
            clean_alt, existing_w = _strip_existing_width_from_alt(alt_raw)
            rendered_path = f"<{rel_path}>" if (is_ab or " " in rel_path) else rel_path

            # Look ahead past blank / empty-callout lines for a figure caption
            j = i + 1
            while j < n and (
                lines[j].strip() == ""
                or (in_callout and re.fullmatch(r"(?:>[ \t]*)+", lines[j].strip()))
            ):
                j += 1

            m_cap = _FIG_CAPTION_RE.match(lines[j]) if j < n else None
            if m_cap and (m_cap.group("bq") or "") == bq:
                kw = m_cap.group("kw")
                em_open = m_cap.group("em_open")
                sep_punct = m_cap.group("sep_pre") or m_cap.group("sep_post")
                cand_title = _extract_caption_title(m_cap)
                # Guard against an uncaptioned image (e.g. margin icon) followed by a prose sentence
                # starting with mixed-case `Hình 10.x hiển thị ...`
                is_strict_caption = (
                    kw in ("HÌNH", "FIGURE", "FIG", "FIG.")
                    or bool(em_open)
                    or bool(sep_punct)
                )
                if not is_strict_caption and (
                    _PROSE_FIG_REF_RE.match(cand_title) or len(cand_title) > 160
                ):
                    m_cap = None

            if m_cap and (m_cap.group("bq") or "") == bq:
                fig_num = m_cap.group("num")
                cap_title = _extract_caption_title(m_cap)
                cap_end = j + 1
                # Merge hard-break wrapped caption continuation lines
                while cap_end < n and lines[cap_end - 1].endswith("  "):
                    cont = lines[cap_end].strip()
                    if (
                        not cont
                        or cont.startswith(("#", "!", "|", ">", "-", "*", "$", "<table"))
                        or _FIG_CAPTION_RE.match(lines[cap_end])
                    ):
                        break
                    cap_title = f"{cap_title} {cont}".strip()
                    cap_end += 1

                # Build descriptive alt text (sanitized so slicing never breaks `$...$` or `[...]`)
                if clean_alt:
                    new_alt = clean_alt
                else:
                    short_desc = _sanitize_alt_text(cap_title)
                    new_alt = f"Hình {fig_num} {short_desc}".strip() if short_desc else f"Hình {fig_num}"

                width = existing_w or _compute_width_for_relpath(
                    rel_path, base_dir, in_callout=in_callout
                )
                if in_callout:
                    width = min(width, 620)

                img_out = f"{bq}![{new_alt}|{width}]({rendered_path}{tail})"
                cap_out = (
                    f"{bq}*Hình {fig_num}: {cap_title}*"
                    if cap_title
                    else f"{bq}*Hình {fig_num}*"
                )
                sep = bq.rstrip() if in_callout else ""
                out.append(img_out)
                out.append(sep)
                out.append(cap_out)
                if img_out != line.rstrip():
                    stats["images_normalized"] += 1
                if cap_end > j + 1 or cap_out != lines[j].rstrip():
                    stats["captions_normalized"] += 1
                i = cap_end
                continue

            # Image without an immediately following figure caption: still ensure `|WIDTH`
            width = existing_w or _compute_width_for_relpath(
                rel_path, base_dir, in_callout=in_callout
            )
            if in_callout:
                width = min(width, 620)
            new_alt = clean_alt if clean_alt else _sanitize_alt_text(Path(unquote(rel_path)).stem)
            img_out = f"{bq}![{new_alt}|{width}]({rendered_path}{tail})"
            if img_out != line.rstrip():
                stats["images_normalized"] += 1
            out.append(img_out)
            i += 1
            continue

        # Pre-image figure caption (`Hình X.Y ...` / `Figure X.Y ...` placed directly above a
        # standalone image with 0 or 1 blank line between): move cleanly below the image and
        # italicize as `*Hình X.Y: ...*`, while strictly rejecting prose sentences and avoiding
        # stealing a caption when the image already has its own bottom caption.
        m_pre_cap = _FIG_CAPTION_RE.match(line)
        if m_pre_cap:
            bq = m_pre_cap.group("bq") or ""
            in_callout = ">" in bq
            kw = m_pre_cap.group("kw")
            em_open = m_pre_cap.group("em_open")
            sep_punct = m_pre_cap.group("sep_pre") or m_pre_cap.group("sep_post")
            cand_title = _extract_caption_title(m_pre_cap)
            is_strict_caption = (
                kw in ("HÌNH", "FIGURE", "FIG", "FIG.")
                or bool(em_open)
                or bool(sep_punct)
            )
            is_prose_like = (
                not is_strict_caption
                and (
                    _PROSE_FIG_REF_RE.match(cand_title) is not None
                    or len(cand_title) > 160
                    or (". " in cand_title and cand_title.endswith("."))
                )
            )
            if not is_prose_like:
                # Check if previous non-blank line at same blockquote depth is a media block
                # (table / display math / masked code fence) — if so, this caption belongs above!
                prev_s = ""
                for prev_line in reversed(out):
                    pm = re.match(r"^(?P<pbq>(?:[ \t]*>[ \t]*)*)(?P<prest>.*)$", prev_line)
                    pbq = pm.group("pbq") if pm else ""
                    prest = (pm.group("prest") if pm else prev_line).strip()
                    if not prest:
                        continue
                    if pbq.count(">") == bq.count(">"):
                        prev_s = prest
                    break
                follows_prev_media = bool(
                    prev_s
                    and (
                        (prev_s.startswith("|") and "|" in prev_s[1:])
                        or prev_s.lower().endswith("</table>")
                        or prev_s.endswith("$$")
                        or prev_s.startswith("\uE000")
                    )
                )

                # Collect optional hard-break continuation lines of the pre-image caption
                cap_title = cand_title
                cap_end = i + 1
                while cap_end < n and lines[cap_end - 1].endswith("  "):
                    cont = lines[cap_end].strip()
                    if (
                        not cont
                        or cont.startswith(("#", "!", "|", ">", "-", "*", "$", "<table"))
                        or _FIG_CAPTION_RE.match(lines[cap_end])
                    ):
                        break
                    cap_title = f"{cap_title} {cont}".strip()
                    cap_end += 1

                # Allow at most 1 blank (or empty callout `>`) line between caption and image
                img_idx = cap_end
                blank_gap = 0
                while img_idx < n and (
                    lines[img_idx].strip() == ""
                    or (in_callout and re.fullmatch(r"(?:>[ \t]*)+", lines[img_idx].strip()))
                ):
                    img_idx += 1
                    blank_gap += 1

                m_next_img = (
                    _STANDALONE_IMG_LINE_RE.match(lines[img_idx])
                    if (not follows_prev_media and blank_gap <= 1 and img_idx < n)
                    else None
                )
                if m_next_img and (m_next_img.group("bq") or "") == bq:
                    # Verify the image does NOT already have its own bottom caption (or sublabel)
                    after_img = img_idx + 1
                    while after_img < n and (
                        lines[after_img].strip() == ""
                        or (in_callout and re.fullmatch(r"(?:>[ \t]*)+", lines[after_img].strip()))
                    ):
                        after_img += 1
                    img_has_own_cap = False
                    if after_img < n:
                        m_own = _FIG_CAPTION_RE.match(lines[after_img])
                        if m_own and (m_own.group("bq") or "") == bq:
                            own_kw = m_own.group("kw")
                            own_strict = (
                                own_kw in ("HÌNH", "FIGURE", "FIG", "FIG.")
                                or bool(m_own.group("em_open"))
                                or bool(m_own.group("sep_pre") or m_own.group("sep_post"))
                            )
                            own_title = _extract_caption_title(m_own)
                            if own_strict or (
                                not _PROSE_FIG_REF_RE.match(own_title) and len(own_title) <= 160
                            ):
                                # Check if `lines[after_img]` is actually a pre-image caption
                                # belonging to a *subsequent* uncaptioned standalone image
                                is_next_pre_cap = False
                                if m_own.group("num") != m_pre_cap.group("num"):
                                    p_next = after_img + 1
                                    p_gap = 0
                                    while p_next < n and (
                                        lines[p_next].strip() == ""
                                        or (
                                            in_callout
                                            and re.fullmatch(r"(?:>[ \t]*)+", lines[p_next].strip())
                                        )
                                    ):
                                        p_next += 1
                                        p_gap += 1
                                    m_img2 = (
                                        _STANDALONE_IMG_LINE_RE.match(lines[p_next])
                                        if (p_gap <= 1 and p_next < n)
                                        else None
                                    )
                                    if m_img2 and (m_img2.group("bq") or "") == bq:
                                        after_img2 = p_next + 1
                                        while after_img2 < n and (
                                            lines[after_img2].strip() == ""
                                            or (
                                                in_callout
                                                and re.fullmatch(
                                                    r"(?:>[ \t]*)+", lines[after_img2].strip()
                                                )
                                            )
                                        ):
                                            after_img2 += 1
                                        img2_has_cap = False
                                        if after_img2 < n:
                                            m_cap2 = _FIG_CAPTION_RE.match(lines[after_img2])
                                            if m_cap2 and (m_cap2.group("bq") or "") == bq:
                                                c2_kw = m_cap2.group("kw")
                                                c2_strict = (
                                                    c2_kw in ("HÌNH", "FIGURE", "FIG", "FIG.")
                                                    or bool(m_cap2.group("em_open"))
                                                    or bool(
                                                        m_cap2.group("sep_pre")
                                                        or m_cap2.group("sep_post")
                                                    )
                                                )
                                                c2_title = _extract_caption_title(m_cap2)
                                                if c2_strict or (
                                                    not _PROSE_FIG_REF_RE.match(c2_title)
                                                    and len(c2_title) <= 160
                                                ):
                                                    img2_has_cap = True
                                        if not img2_has_cap:
                                            is_next_pre_cap = True
                                if not is_next_pre_cap:
                                    img_has_own_cap = True
                        elif _SUBLABEL_RE.match(lines[after_img]):
                            img_has_own_cap = True

                    if not img_has_own_cap:
                        fig_num = m_pre_cap.group("num")
                        alt_raw = m_next_img.group("alt").strip()
                        is_ab = m_next_img.group("path_ab") is not None
                        rel_path = (m_next_img.group("path_ab") or m_next_img.group("path") or "").strip()
                        tail = m_next_img.group("tail") or ""
                        clean_alt, existing_w = _strip_existing_width_from_alt(alt_raw)
                        rendered_path = f"<{rel_path}>" if (is_ab or " " in rel_path) else rel_path

                        if clean_alt:
                            new_alt = clean_alt
                        else:
                            short_desc = _sanitize_alt_text(cap_title)
                            new_alt = f"Hình {fig_num} {short_desc}".strip() if short_desc else f"Hình {fig_num}"

                        width = existing_w or _compute_width_for_relpath(
                            rel_path, base_dir, in_callout=in_callout
                        )
                        if in_callout:
                            width = min(width, 620)

                        img_out = f"{bq}![{new_alt}|{width}]({rendered_path}{tail})"
                        cap_out = (
                            f"{bq}*Hình {fig_num}: {cap_title}*"
                            if cap_title
                            else f"{bq}*Hình {fig_num}*"
                        )
                        sep = bq.rstrip() if in_callout else ""
                        out.append(img_out)
                        out.append(sep)
                        out.append(cap_out)
                        if img_out != lines[img_idx].rstrip():
                            stats["images_normalized"] += 1
                        stats["captions_normalized"] += 1
                        i = img_idx + 1
                        continue

        # Standalone ALL-CAPS or explicitly emphasized figure caption
        # (e.g. after fenced code block or HTML table; NEVER plain mixed-case prose `Hình X.y ...`)
        m_cap = _STANDALONE_FIG_CAPTION_RE.match(line)
        if m_cap:
            raw_s = line.lstrip("> ").strip()
            if not (raw_s.startswith("*Hình ") and raw_s.endswith("*")):
                bq = m_cap.group("bq") or ""
                if m_cap.group("num_caps"):
                    fig_num = m_cap.group("num_caps")
                    cap_title = (m_cap.group("title_caps") or "").strip()
                else:
                    fig_num = m_cap.group("num_em")
                    cap_title = _unwrap_caption_title(
                        m_cap.group("title_em") or "",
                        m_cap.group("em_open_s") or "",
                        m_cap.group("em_mid_s") or "",
                    )
                cap_end = i + 1
                while cap_end < n and lines[cap_end - 1].endswith("  "):
                    cont = lines[cap_end].strip()
                    if not cont or cont.startswith(("#", "!", "|", ">", "-", "*", "$")):
                        break
                    cap_title = f"{cap_title} {cont}".strip()
                    cap_end += 1
                formatted = (
                    f"{bq}*Hình {fig_num}: {cap_title}*"
                    if cap_title
                    else f"{bq}*Hình {fig_num}*"
                )
                out.append(formatted)
                stats["captions_normalized"] += 1
                i = cap_end
                continue

        # Plain mixed-case `Hình X.y ...` immediately following a GFM/HTML table or `$$...$$` display math
        # (strictly guarded by `_PROSE_FIG_REF_RE` and length <= 160 so prose references stay prose!)
        m_plain_cap = _FIG_CAPTION_RE.match(line)
        if m_plain_cap:
            bq = m_plain_cap.group("bq") or ""
            in_bq = ">" in bq
            # Find previous non-blank line at the same blockquote depth
            prev_s = ""
            prev_bq_ok = False
            for prev_line in reversed(out):
                pm = re.match(r"^(?P<pbq>(?:[ \t]*>[ \t]*)*)(?P<prest>.*)$", prev_line)
                pbq = pm.group("pbq") if pm else ""
                prest = (pm.group("prest") if pm else prev_line).strip()
                if not prest:
                    continue
                if pbq.count(">") == bq.count(">"):
                    prev_s = prest
                    prev_bq_ok = True
                break
            follows_table_or_math = prev_bq_ok and (
                (prev_s.startswith("|") and "|" in prev_s[1:])
                or prev_s.lower().endswith("</table>")
                or prev_s.endswith("$$")
            )
            if follows_table_or_math:
                cand_title = _extract_caption_title(m_plain_cap)
                raw_s = line.lstrip("> ").strip()
                if (
                    not (raw_s.startswith("*Hình ") and raw_s.endswith("*"))
                    and not _PROSE_FIG_REF_RE.match(cand_title)
                    and len(cand_title) <= 160
                ):
                    fig_num = m_plain_cap.group("num")
                    cap_title = cand_title
                    cap_end = i + 1
                    while cap_end < n and lines[cap_end - 1].endswith("  "):
                        cont = lines[cap_end].strip()
                        if not cont or cont.startswith(("#", "!", "|", ">", "-", "*", "$")):
                            break
                        cap_title = f"{cap_title} {cont}".strip()
                        cap_end += 1
                    formatted = (
                        f"{bq}*Hình {fig_num}: {cap_title}*"
                        if cap_title
                        else f"{bq}*Hình {fig_num}*"
                    )
                    out.append(formatted)
                    stats["captions_normalized"] += 1
                    i = cap_end
                    continue

        out.append(line)
        i += 1

    return masker.unmask("\n".join(out)), stats
