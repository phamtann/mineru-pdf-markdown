"""Smart textbook chapter planning, multi-tier TOC detection, and manifest-based PDF splitting.

Detection tiers in :func:`plan_book_chapters`:
1. **Tier 1 (PDF Outline)**: Uses :func:`analyze_pdf_outline` to clean bookmark titles,
   merge 1-2 page duplicate chapter title stubs (Trap 1: ``9``/``e9``, ``Appendix A``/``eA``,
   ``Appendix C``/``eC\\r``), promote L1 / expand ``Part`` wrappers (Trap 2), and reject
   bogus 1-page-per-bookmark or corrupted outlines (Trap 3).
2. **Tier 2a (Deterministic Text-Layer TOC)**: Scans the first ~35 pages for
   ``Table of Contents`` / ``Contents`` / ``Mục lục``, parses top-level chapter/appendix
   rows, and aligns ``book_page -> pdf_page`` offset by matching chapter titles in body pages.
3. **Tier 2b (Optional LLM TOC Fallback)**: When ``llm_client`` is supplied and Tiers 1/2a
   fail, sends compact TOC text to the LLM expecting strict JSON entries, aligns the PDF page
   offset, and validates monotonic page boundaries.
4. **Tier 3 (Fixed Page Chunks)**: Falls back to ``fallback_pages_per_split`` page chunks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pypdf import PdfReader, PdfWriter

from mineru_md.extract.pdf_ops import (
    _sanitize_slug,
    analyze_pdf_outline,
    clean_bookmark_title,
    open_pdf,
)
from mineru_md.logging_utils import nfc_path, nfc_str, write_json_report

VALID_CHAPTER_KINDS: Tuple[str, ...] = (
    "front_matter",
    "chapter",
    "appendix",
    "back_matter",
)

# --------------------------------------------------------------------------- #
# Classification & Title Parsing Regexes
# --------------------------------------------------------------------------- #
_ROMAN_MAP: Dict[str, int] = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}

_FRONT_MATTER_RE = re.compile(
    r"^(?:"
    r"front[\s_-]*matter|cover|front\s+cover|half[\s_-]*title|title(?:\s+page)?"
    r"|copyright(?:\s+page)?|dedication|dedicated\s+to.*|all\s+rights\s+reserved"
    r"|(?:brief\s+|table\s+of\s+)?contents(?:\s+in\s+detail)?|mục\s+lục|muc\s+luc"
    r"|preface|foreword|lời\s+nói\s+đầu|loi\s+noi\s+dau|tóm\s+tắt|tom\s+tat"
    r"|web\s*site\s+for\s+the\s+book"
    r"|list\s+of\s+(?:figures|tables|illustrations|examples|abbreviations)"
    r"|danh\s+sách\s+(?:hình(?:\s+vẽ)?|bảng)"
    r"|giáo\s+trình(?:\s+kiến\s+trúc.*)?|giới\s+thiệu\s+tổng\s+quan"
    r"|mục\s+tiêu\s+học\s+phần|nội\s+dung\s+học\s+phần"
    r"|inside\s+front\s+cover"
    r")(?:\s*[:.\-–—].*)?$",
    re.IGNORECASE,
)

_BACK_MATTER_RE = re.compile(
    r"^(?:"
    r"back[\s_-]*matter|back\s+cover|inside\s+back\s+cover"
    r"|index|chỉ\s+mục|chi\s+muc|subject\s+index|author\s+index"
    r"|references|bibliography|tài\s+liệu\s+tham\s+khảo|tai\s+lieu\s+tham\s+khao"
    r"|further\s+reading|suggested\s+reading"
    r"|glossary|thuật\s+ngữ|colophon|errata"
    r"|(?:figure\s+|photo\s+|image\s+)?credits"
    r"|solutions?(?:\s+to\s+selected.*)?|answers?(?:\s+to\s+selected.*)?"
    r")(?:\s*[:.\-–—].*)?$",
    re.IGNORECASE,
)

_AMBIGUOUS_MATTER_RE = re.compile(
    r"^(?:acknowledgm?ents?|lời\s+cảm\s+ơn|about\s+the\s+(?:authors?|technical\s+reviewer))(?:\s*[:.\-–—].*)?$",
    re.IGNORECASE,
)

_STRICT_ROMAN_RE = re.compile(
    r"^M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$"
)

_APPENDIX_TITLE_RE = re.compile(
    r"^(?:appendix|app\.|phụ\s*lục|phu\s*luc)(?:\s+([IVXLCDM]+|[A-Za-z]|\d+)(?=\s*[:.\-–—•]|\s|$))?(?:(?:\s*[:.\-–—•]\s*|\s+)(.*)|$)",
    re.IGNORECASE,
)
_APP_SHORT_CASE_RE = re.compile(
    r"^App\s+([IVXLCDM]+|[A-Z]|\d+)(?:(?:\s*[:.\-–—•]\s*|\s+)(.*)|$)"
)
_BARE_LETTER_APPENDIX_RE = re.compile(r"^([A-Z])\s*[:.\-–—]\s+(\S.*)$")

_CHAPTER_TITLE_RE = re.compile(
    r"^(?:chapter|chương|chuong|ch\.?|bài|bai)\s+(\d+|[IVXLCDM]+)(?!\.\d)(?:(?:\s*[:.\-–—•]\s*|\s+)(.*)|$)",
    re.IGNORECASE,
)
_NUMERIC_CHAPTER_TITLE_RE = re.compile(
    r"^(\d{1,2})(?!\.\d)(?:\s*[:.\-–—•]\s*|\s+)(.+)$"
)

_JUNK_META_TITLE_RE = re.compile(
    r"^(?:microsoft\s+powerpoint.*|powerpoint\s+presentation|untitled.*|document\s*\d*|slide\s*\d*|[\w\-]+\.(?:pdf|pptx?|docx?))$",
    re.IGNORECASE,
)

# --------------------------------------------------------------------------- #
# TOC Text-Layer Detection Regexes (Tier 2a)
# --------------------------------------------------------------------------- #
_TOC_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:table\s+of\s+contents|brief\s+contents|contents\s+in\s+detail|contents|mục\s*lục|muc\s*luc)\b",
    re.IGNORECASE,
)
_TOC_STOP_HEADER_RE = re.compile(
    r"^\s*(?:list\s+of\s+(?:figures|tables)|danh\s+sách\s+(?:hình|bảng))\b",
    re.IGNORECASE,
)
_TOC_CHAPTER_LINE_RE = re.compile(
    r"^\s*(?:chapter|chương|chuong|ch\.?|bài|bai)\s+(\d{1,2}|[IVXLCDM]+)(?!\.\d)\s*[:.\-–—•]?\s+(.+?)\s*(?:[.\-–—_·•:]{2,}|\s{2,}|\s+)\s*(\d{1,4})\s*$",
    re.IGNORECASE,
)
_TOC_APPENDIX_LINE_RE = re.compile(
    r"^\s*(?:appendix|app\.|phụ\s*lục|phu\s*luc)\s+([IVXLCDM]+|[A-Z]|\d{1,2})(?:\s*[:.\-–—•]?\s+(.*?))?\s*(?:[.\-–—_·•:]{2,}|\s{2,}|\s+)\s*(\d{1,4})\s*$",
    re.IGNORECASE,
)
_TOC_NUMBERED_CHAPTER_LINE_RE = re.compile(
    r"^\s*(\d{1,2})(?!\.\d)(?:[.:]\s+|\s+)(?![.\-/])([^\n]{3,}?)\s*(?:[.\-–—_·•:]{2,}|\s+[:\-]?\s*)\s*(\d{1,4})\s*$"
)
_TOC_BACK_MATTER_LINE_RE = re.compile(
    r"^\s*(references|bibliography|tài\s+liệu\s+tham\s+khảo|further\s+reading|glossary|index|chỉ\s+mục)\b(?:\s*[.\-–—_·•:]*\s*|\s+)(\d{1,4})\s*$",
    re.IGNORECASE,
)
_TOC_BARE_HEAD_RE = re.compile(
    r"^(?:(?:chapter|chương|chuong|ch\.?|bài|bai)\s+(?:\d{1,2}|[IVXLCDM]+)(?!\.\d)\s*[:.\-–—•]?|(?:appendix|app\.|phụ\s*lục|phu\s*luc)\s+(?:[IVXLCDM]+|[A-Za-z]|\d{1,2})\s*[:.\-–—•]?|\d{1,2}[.:]?)$",
    re.IGNORECASE,
)
_TOC_TWO_LINE_HEAD_RE = re.compile(
    r"^(?:(?:chapter|chương|chuong|ch\.?|bài|bai)\s+(?:\d{1,2}|[IVXLCDM]+)(?!\.\d)(?:\s*[:.\-–—•]?\s*.*)?|(?:appendix|app\.|phụ\s*lục|phu\s*luc)\s+(?:[IVXLCDM]+|[A-Za-z]|\d{1,2})(?:\s*[:.\-–—•]?\s*.*)?|\d{1,2}[.:]?)$",
    re.IGNORECASE,
)
_TOC_TRAILING_PAGE_RE = re.compile(r"\s\d{1,4}\s*$")
_SUBSECTION_LINE_RE = re.compile(r"^\s*(?:\d+\s*[./]\s*\d+|[A-Z]\.\d+)\b")
_TOC_TITLE_VALID_SYMBOLS = frozenset("+/#&()-:,.'’_")


# --------------------------------------------------------------------------- #
# Helper Functions
# --------------------------------------------------------------------------- #
def _roman_to_int(token: str) -> Optional[int]:
    s = (token or "").strip().upper()
    if not s or not _STRICT_ROMAN_RE.match(s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        val = _ROMAN_MAP[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if 1 <= total <= 100 else None


def _is_valid_roman_token(raw_token: str) -> bool:
    """Return True if ``raw_token`` is a canonical uppercase Roman numeral (rejecting words like 'dim')."""
    tok = (raw_token or "").strip()
    if not tok or not tok.isupper():
        return False
    return _roman_to_int(tok) is not None


def _parse_chapter_number_int(number: Optional[str]) -> Optional[int]:
    if number is None:
        return None
    s = str(number).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    return _roman_to_int(s)


def _fold_for_match(text: str) -> str:
    """Accent-fold and lowercase string for fuzzy Vietnamese/English title matching."""
    nfd = unicodedata.normalize("NFD", text or "")
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    stripped = stripped.replace("đ", "d").replace("Đ", "D")
    stripped = re.sub(r"[^a-zA-Z0-9]+", " ", stripped).lower()
    return re.sub(r"\s+", " ", stripped).strip()


def _make_slug(
    kind: str,
    number: Optional[str],
    title: str,
    chapter_seq: int,
    used_slugs: set[str],
) -> str:
    """Generate a clean, Windows-safe, unique filename slug for a :class:`ChapterSpec`."""
    cleaned_for_slug = clean_bookmark_title(title)
    # Strip apostrophes cleanly ("Reader's" -> "Readers") and turn punctuation into spaces
    cleaned_for_slug = re.sub(r"['’`]", "", cleaned_for_slug)
    cleaned_for_slug = re.sub(r"[,;()\[\]{}“”\"—–•·]+", " ", cleaned_for_slug)
    title_part = _sanitize_slug(cleaned_for_slug, max_len=40).lower()
    title_part = re.sub(r"_+", "_", title_part).strip("._-")

    if kind == "front_matter":
        base = "00_front_matter" if title_part in ("", "front_matter") else f"00_{title_part}"
    elif kind == "chapter":
        num_int = _parse_chapter_number_int(number)
        if num_int is not None:
            prefix = f"ch{num_int:02d}"
        elif number:
            prefix = f"ch_{_sanitize_slug(number, max_len=10).lower()}"
        else:
            prefix = f"ch{chapter_seq:02d}"
        # Avoid repeating "chapter_01" inside slug if title was bare "Chapter 1"
        if not title_part or re.fullmatch(r"(?:chapter|ch|chuong|chương)_?\d+", title_part):
            base = prefix
        else:
            base = f"{prefix}_{title_part}"
    elif kind == "appendix":
        if number:
            num_clean = _sanitize_slug(str(number), max_len=8)
            prefix = f"app{num_clean}"
        else:
            prefix = "app"
        if not title_part or re.fullmatch(r"(?:appendix|app|phu_luc|phụ_lục)(?:_[a-z0-9]+)?", title_part):
            base = prefix
        else:
            base = f"{prefix}_{title_part}"
    else:  # back_matter
        base = f"back_{title_part}" if title_part else "back_matter"

    base = base[:56].rstrip("._") or "section"
    candidate = base
    suffix = 2
    while candidate.lower() in used_slugs:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_slugs.add(candidate.lower())
    return candidate


def _normalize_authors(raw_authors: Optional[Union[str, Sequence[str]]]) -> List[str]:
    if raw_authors is None:
        return []
    if isinstance(raw_authors, str):
        cleaned = clean_bookmark_title(raw_authors)
        if not cleaned:
            return []
        # Split on "&", ";", or " and " (avoid breaking "Last, First")
        parts = re.split(r"\s*(?:&|;|\band\b)\s*", cleaned)
        out = [p.strip(" ,;") for p in parts if p.strip(" ,;")]
        return out or [cleaned]
    out_list: List[str] = []
    for item in raw_authors:
        c = clean_bookmark_title(item)
        if c:
            out_list.append(c)
    return out_list


def _infer_book_metadata(
    pdf_path: Path,
    reader: PdfReader,
    book_title: Optional[str],
    authors: Optional[Union[str, Sequence[str]]],
) -> Tuple[str, List[str]]:
    """Infer clean ``(book_title, authors)`` from explicit args, PDF metadata, or filename."""
    meta = reader.metadata or {}
    meta_title = clean_bookmark_title(meta.get("/Title") if isinstance(meta, Mapping) else getattr(meta, "title", None))
    meta_author = clean_bookmark_title(meta.get("/Author") if isinstance(meta, Mapping) else getattr(meta, "author", None))

    stem = nfc_str(pdf_path.stem)
    stem_title = stem
    stem_authors = ""
    if " -- " in stem:
        # Anna's Archive naming convention: "Title -- Authors -- Year -- Source"
        segs = [s.strip() for s in stem.split(" -- ") if s.strip()]
        if segs:
            stem_title = segs[0]
        if len(segs) >= 2 and not re.fullmatch(r"\d{4}", segs[1]):
            stem_authors = segs[1]
    else:
        stem_title = re.sub(r"\s*\(Z-Library\)\s*$", "", stem, flags=re.IGNORECASE).strip()

    resolved_title = clean_bookmark_title(book_title) if book_title else ""
    if not resolved_title:
        if meta_title and not _JUNK_META_TITLE_RE.match(meta_title):
            resolved_title = meta_title
        else:
            resolved_title = stem_title or stem

    if authors is not None:
        resolved_authors = _normalize_authors(authors)
    elif meta_author:
        resolved_authors = _normalize_authors(meta_author)
    elif stem_authors:
        resolved_authors = _normalize_authors(stem_authors)
    else:
        resolved_authors = []

    return resolved_title, resolved_authors


# --------------------------------------------------------------------------- #
# Data Models
# --------------------------------------------------------------------------- #
@dataclass
class ChapterSpec:
    """Metadata and page range for a single planned chapter/section in a textbook."""

    index: int
    kind: str  # "front_matter" | "chapter" | "appendix" | "back_matter"
    number: Optional[str]
    title: str
    start_page_1based: int
    end_page_1based: int
    page_count: int
    slug: str
    pdf_filename: str
    md_filename: str
    html_filename: str

    def __post_init__(self) -> None:
        if self.kind not in VALID_CHAPTER_KINDS:
            raise ValueError(
                f"Invalid chapter kind {self.kind!r}. Must be one of {VALID_CHAPTER_KINDS}."
            )
        if self.start_page_1based < 1 or self.end_page_1based < self.start_page_1based:
            raise ValueError(
                f"Invalid 1-based page range {self.start_page_1based}-{self.end_page_1based}."
            )
        expected_count = self.end_page_1based - self.start_page_1based + 1
        if self.page_count != expected_count:
            self.page_count = expected_count

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "number": self.number,
            "title": self.title,
            "start_page_1based": self.start_page_1based,
            "end_page_1based": self.end_page_1based,
            "page_count": self.page_count,
            "slug": self.slug,
            "pdf_filename": self.pdf_filename,
            "md_filename": self.md_filename,
            "html_filename": self.html_filename,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChapterSpec":
        start = int(data["start_page_1based"])
        end = int(data["end_page_1based"])
        return cls(
            index=int(data["index"]),
            kind=str(data["kind"]),
            number=str(data["number"]) if data.get("number") is not None else None,
            title=nfc_str(str(data["title"])),
            start_page_1based=start,
            end_page_1based=end,
            page_count=int(data.get("page_count", end - start + 1)),
            slug=nfc_str(str(data["slug"])),
            pdf_filename=nfc_str(str(data["pdf_filename"])),
            md_filename=nfc_str(str(data["md_filename"])),
            html_filename=nfc_str(str(data["html_filename"])),
        )


@dataclass
class BookManifest:
    """Planned chapter map for a textbook PDF, serializable to ``book_manifest.json``."""

    pdf_path: Path
    book_title: str
    authors: List[str]
    total_pages: int
    detection_method: str
    chapters: List[ChapterSpec] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pdf_path = nfc_path(self.pdf_path)
        self.book_title = nfc_str(str(self.book_title))
        self.authors = [nfc_str(str(a)) for a in self.authors]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pdf_path": str(self.pdf_path),
            "book_title": self.book_title,
            "authors": list(self.authors),
            "total_pages": self.total_pages,
            "detection_method": self.detection_method,
            "chapters": [c.to_dict() for c in self.chapters],
            "warnings": list(self.warnings),
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Persist this manifest as UTF-8 JSON (creating parent directories if needed)."""
        return write_json_report(path, self.to_dict())

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BookManifest":
        """Load a :class:`BookManifest` from a JSON file created by :meth:`save`."""
        src = nfc_path(path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"Book manifest not found: {src}")
        data = json.loads(src.read_text(encoding="utf-8"))
        return cls(
            pdf_path=nfc_path(data["pdf_path"]),
            book_title=str(data.get("book_title", "")),
            authors=list(data.get("authors", [])),
            total_pages=int(data["total_pages"]),
            detection_method=str(data.get("detection_method", "unknown")),
            chapters=[ChapterSpec.from_dict(item) for item in data.get("chapters", [])],
            warnings=list(data.get("warnings", [])),
        )

    def filter_chapters(
        self,
        spec: Optional[str] = None,
        include_front_matter: bool = False,
        include_appendix: bool = True,
        include_back_matter: bool = False,
    ) -> List[ChapterSpec]:
        """Select chapters by kind flags and optional spec (``'1'``, ``'1-5'``, ``'1,3,7-9'``, ``'all'``).

        Numeric ranges (e.g. ``'1-5'``) match ``kind == 'chapter'`` by chapter number
        (falling back to 1-based ordinal among chapters if unnumbered). Appendix letters
        (e.g. ``'A'``, ``'A-C'``) match ``kind == 'appendix'``.
        """
        raw = (spec or "").strip()

        def _allowed_by_flags(ch: ChapterSpec) -> bool:
            if ch.kind == "chapter":
                return True
            if ch.kind == "front_matter":
                return include_front_matter
            if ch.kind == "appendix":
                return include_appendix
            if ch.kind == "back_matter":
                return include_back_matter
            return False

        if not raw or raw.lower() == "all":
            return [ch for ch in self.chapters if _allowed_by_flags(ch)]

        # Precompute chapter numeric mapping (number -> ChapterSpec) and 1-based chapter ordinals.
        body_chapters = [ch for ch in self.chapters if ch.kind == "chapter"]
        has_numeric_numbers = any(
            _parse_chapter_number_int(ch.number) is not None for ch in body_chapters
        )
        chapter_ordinal: Dict[int, int] = {
            ch.index: idx for idx, ch in enumerate(body_chapters, start=1)
        }

        selected_indices: set[int] = set()

        for raw_token in raw.split(","):
            tok = raw_token.strip()
            if not tok:
                raise ValueError(f"Empty token in chapter spec: {spec!r}")
            low = tok.lower()

            if low == "all":
                for ch in self.chapters:
                    if _allowed_by_flags(ch):
                        selected_indices.add(ch.index)
                continue
            if low in ("front", "front_matter", "front-matter", "fm"):
                for ch in self.chapters:
                    if ch.kind == "front_matter":
                        selected_indices.add(ch.index)
                continue
            if low in ("back", "back_matter", "back-matter", "bm"):
                for ch in self.chapters:
                    if ch.kind == "back_matter":
                        selected_indices.add(ch.index)
                continue
            if low in ("appendix", "appendices", "app"):
                for ch in self.chapters:
                    if ch.kind == "appendix":
                        selected_indices.add(ch.index)
                continue

            # Appendix letter/number or range (e.g. "A", "A-C", "appA", "appendix A", "app1", "app1-3")
            has_app_prefix = bool(re.match(r"^(?:appendix|app)\b|^(?:appendix|app)(?=[A-Za-z0-9])", tok, flags=re.IGNORECASE))
            app_norm = re.sub(r"^(?:appendix|app)\s*", "", tok, flags=re.IGNORECASE).strip()

            # Prefer Roman-numeral chapters (e.g. "I", "II", "IV") when no explicit appendix prefix is given
            # and a chapter in the manifest actually uses that Roman numeral.
            if not has_app_prefix and _roman_to_int(tok) is not None:
                roman_upper = tok.strip().upper()
                matching_roman_chapters = [
                    ch
                    for ch in body_chapters
                    if ch.number and ch.number.strip().upper() == roman_upper
                ]
                if matching_roman_chapters:
                    for ch in matching_roman_chapters:
                        selected_indices.add(ch.index)
                    continue

            m_app_range = re.fullmatch(r"([A-Za-z])\s*-\s*([A-Za-z])", app_norm)
            if m_app_range:
                lo_c, hi_c = m_app_range.group(1).upper(), m_app_range.group(2).upper()
                if lo_c > hi_c:
                    raise ValueError(f"Invalid appendix range {tok!r} in {spec!r}")
                for ch in self.chapters:
                    if ch.kind == "appendix" and ch.number:
                        c = ch.number.strip().upper()
                        if len(c) == 1 and lo_c <= c <= hi_c:
                            selected_indices.add(ch.index)
                continue
            if re.fullmatch(r"[A-Za-z]", app_norm):
                target_c = app_norm.upper()
                for ch in self.chapters:
                    if ch.kind == "appendix" and ch.number and ch.number.strip().upper() == target_c:
                        selected_indices.add(ch.index)
                continue
            if has_app_prefix:
                if _roman_to_int(app_norm) is not None:
                    target_rom = app_norm.upper()
                    matched_rom = False
                    for ch in self.chapters:
                        if ch.kind == "appendix" and ch.number and ch.number.strip().upper() == target_rom:
                            selected_indices.add(ch.index)
                            matched_rom = True
                    if matched_rom:
                        continue
                m_app_num_range = re.fullmatch(r"(\d+)\s*-\s*(\d+)", app_norm)
                if m_app_num_range:
                    lo_n, hi_n = int(m_app_num_range.group(1)), int(m_app_num_range.group(2))
                    if lo_n > hi_n:
                        raise ValueError(f"Invalid appendix range {tok!r} in {spec!r}")
                    for ch in self.chapters:
                        if ch.kind == "appendix" and ch.number:
                            an = _parse_chapter_number_int(ch.number)
                            if an is not None and lo_n <= an <= hi_n:
                                selected_indices.add(ch.index)
                    continue
                if re.fullmatch(r"\d+", app_norm):
                    target_n = int(app_norm)
                    for ch in self.chapters:
                        if ch.kind == "appendix" and ch.number:
                            an = _parse_chapter_number_int(ch.number)
                            if an == target_n:
                                selected_indices.add(ch.index)
                    continue

            # Numeric range or single chapter number (e.g. "1", "1-5", "7-9", "ch1")
            num_tok = re.sub(r"^(?:chapter|ch)\s*", "", tok, flags=re.IGNORECASE).strip()
            if "-" in num_tok:
                parts = num_tok.split("-")
                if len(parts) != 2:
                    raise ValueError(f"Invalid chapter range token {tok!r} in {spec!r}")
                left, right = parts[0].strip(), parts[1].strip()
                try:
                    start_n = int(left) if left else 0
                    end_n = int(right) if right else 10**6
                except ValueError as exc:
                    raise ValueError(
                        f"Non-integer chapter range {tok!r} in {spec!r}"
                    ) from exc
                if start_n > end_n:
                    raise ValueError(f"Descending chapter range {tok!r} in {spec!r}")
                for ch in body_chapters:
                    val = (
                        _parse_chapter_number_int(ch.number)
                        if has_numeric_numbers
                        else chapter_ordinal[ch.index]
                    )
                    if val is not None and start_n <= val <= end_n:
                        selected_indices.add(ch.index)
                continue

            try:
                single_n = int(num_tok)
            except ValueError as exc:
                raise ValueError(f"Invalid chapter selector {tok!r} in {spec!r}") from exc

            for ch in body_chapters:
                val = (
                    _parse_chapter_number_int(ch.number)
                    if has_numeric_numbers
                    else chapter_ordinal[ch.index]
                )
                if val == single_n:
                    selected_indices.add(ch.index)

        # Honor explicit opt-in flags alongside numeric chapter specs.
        if include_front_matter:
            for ch in self.chapters:
                if ch.kind == "front_matter":
                    selected_indices.add(ch.index)
        if include_back_matter:
            for ch in self.chapters:
                if ch.kind == "back_matter":
                    selected_indices.add(ch.index)

        return [ch for ch in self.chapters if ch.index in selected_indices]


# --------------------------------------------------------------------------- #
# Entry Classification & ChapterSpec Construction
# --------------------------------------------------------------------------- #
@dataclass
class _RawEntry:
    kind: str
    number: Optional[str]
    title: str
    start_page_1based: int
    end_page_1based: int


def _classify_outline_title(
    title: str,
    book_title_folded: str,
    seen_chapter: bool,
    near_end: bool,
) -> Tuple[str, Optional[str], str]:
    """Classify an outline heading into ``(kind, number, clean_title)``."""
    cleaned = clean_bookmark_title(title)

    # Explicit front_matter
    if _FRONT_MATTER_RE.match(cleaned):
        return "front_matter", None, cleaned

    # Explicit appendix ("Appendix A Digital System Implementation", "Appendix II: Advanced", "Appendix: OS Support")
    m_app = _APPENDIX_TITLE_RE.match(cleaned) or _APP_SHORT_CASE_RE.match(cleaned)
    if m_app:
        raw_num = m_app.group(1)
        sub = (m_app.group(2) or "").strip()
        num: Optional[str] = None
        if raw_num:
            if raw_num.isdigit() or len(raw_num) == 1 or _is_valid_roman_token(raw_num):
                num = raw_num.upper()
            else:
                # Non-Roman multi-char word after "Appendix" is part of the title, not an ID
                sub = f"{raw_num} {sub}".strip()
        final_title = sub if sub else cleaned
        return "appendix", num, final_title

    # Explicit back_matter
    if _BACK_MATTER_RE.match(cleaned):
        # "Inside Back Cover" at page 1 of a broken PDF is still front matter; at end is back matter
        if not seen_chapter and not near_end:
            return "front_matter", None, cleaned
        return "back_matter", None, cleaned

    # Ambiguous headings like "Acknowledgments" or "About the Authors"
    if _AMBIGUOUS_MATTER_RE.match(cleaned):
        return ("back_matter" if seen_chapter else "front_matter"), None, cleaned

    # Bare letter appendix after chapters (e.g. CSAPP "A: Error Handling")
    if seen_chapter:
        m_bare_app = _BARE_LETTER_APPENDIX_RE.match(cleaned)
        if m_bare_app:
            return "appendix", m_bare_app.group(1).upper(), m_bare_app.group(2).strip()

    # Explicit "Chapter N Title" / "Chương N Title" (guard against lowercase non-Roman words like "dim")
    m_ch = _CHAPTER_TITLE_RE.match(cleaned)
    if m_ch:
        num_cand = m_ch.group(1).strip()
        if num_cand.isdigit() or _is_valid_roman_token(num_cand):
            sub = (m_ch.group(2) or "").strip()
            return "chapter", num_cand, (sub if sub else cleaned)

    # Numbered chapter "1 From Zero to One", "9 Embedded I/O Systems"
    m_num = _NUMERIC_CHAPTER_TITLE_RE.match(cleaned)
    if m_num:
        num = m_num.group(1).strip()
        sub = m_num.group(2).strip()
        return "chapter", num, sub

    # Echo of the book title itself before Chapter 1 (e.g. half-title / title page bookmark)
    if not seen_chapter and book_title_folded:
        folded = _fold_for_match(cleaned)
        if folded and (
            folded == book_title_folded
            or (len(folded) >= 10 and (folded in book_title_folded or book_title_folded in folded))
        ):
            return "front_matter", None, cleaned

    return "chapter", None, cleaned


def _finalize_chapter_specs(
    raw_entries: List[_RawEntry],
    total_pages: int,
) -> List[ChapterSpec]:
    """Coalesce leading front-matter, ensure numeric chapter numbers, and build :class:`ChapterSpec` list."""
    if not raw_entries:
        return []

    # Sort by start page and drop invalid/overlapping zero-length spans
    entries = sorted(raw_entries, key=lambda e: e.start_page_1based)

    # Coalesce contiguous leading front_matter entries (plus any uncovered leading pages before first chapter).
    coalesced: List[_RawEntry] = []
    idx = 0
    if entries[0].kind == "front_matter":
        fm_start = 1
        fm_end = entries[0].end_page_1based
        idx = 1
        while idx < len(entries) and entries[idx].kind == "front_matter":
            fm_end = max(fm_end, entries[idx].end_page_1based)
            idx += 1
        coalesced.append(
            _RawEntry(
                kind="front_matter",
                number=None,
                title="Front Matter",
                start_page_1based=fm_start,
                end_page_1based=fm_end,
            )
        )
    elif entries[0].start_page_1based > 1:
        coalesced.append(
            _RawEntry(
                kind="front_matter",
                number=None,
                title="Front Matter",
                start_page_1based=1,
                end_page_1based=entries[0].start_page_1based - 1,
            )
        )

    coalesced.extend(entries[idx:])

    # If NO chapters have explicit numbers (e.g. "Computer Design and Architecture.pdf"),
    # auto-number chapters 1..N so `--chapters 1-5` works cleanly.
    chapter_items = [e for e in coalesced if e.kind == "chapter"]
    if chapter_items and all(e.number is None for e in chapter_items):
        for seq, item in enumerate(chapter_items, start=1):
            item.number = str(seq)

    # Recompute exact contiguous end pages up to total_pages and build ChapterSpecs.
    specs: List[ChapterSpec] = []
    used_slugs: set[str] = set()
    chapter_seq = 0
    for i, item in enumerate(coalesced):
        start_p = max(1, min(total_pages, item.start_page_1based))
        if i + 1 < len(coalesced):
            next_start = max(start_p, min(total_pages + 1, coalesced[i + 1].start_page_1based))
            end_p = min(total_pages, next_start - 1)
        else:
            end_p = total_pages
        if end_p < start_p:
            continue

        if item.kind == "chapter":
            chapter_seq += 1
        slug = _make_slug(item.kind, item.number, item.title, chapter_seq, used_slugs)
        specs.append(
            ChapterSpec(
                index=len(specs) + 1,
                kind=item.kind,
                number=item.number,
                title=item.title,
                start_page_1based=start_p,
                end_page_1based=end_p,
                page_count=end_p - start_p + 1,
                slug=slug,
                pdf_filename=f"{slug}.pdf",
                md_filename=f"{slug}.md",
                html_filename=f"{slug}.html",
            )
        )
    return specs


def _entries_from_outline_tuples(
    outline_entries: List[Tuple[str, int, int]],
    book_title: str,
    total_pages: int,
) -> List[ChapterSpec]:
    """Convert ``(title, start_0based, end_exclusive)`` tuples into classified :class:`ChapterSpec`s."""
    book_folded = _fold_for_match(book_title)

    # First pass: classify each entry
    raw: List[_RawEntry] = []
    seen_chapter = False
    for idx, (title, start_0, end_excl) in enumerate(outline_entries):
        near_end = start_0 >= int(0.8 * total_pages)
        kind, number, clean_t = _classify_outline_title(
            title,
            book_title_folded=book_folded,
            seen_chapter=seen_chapter,
            near_end=near_end,
        )
        if kind == "chapter":
            seen_chapter = True
        raw.append(
            _RawEntry(
                kind=kind,
                number=number,
                title=clean_t,
                start_page_1based=start_0 + 1,
                end_page_1based=end_excl,
            )
        )

    # Second pass: if an unnumbered non-chapter-looking title appears sandwiched between
    # front_matter entries (before the first numbered chapter), reclassify it as front_matter.
    first_numbered_ch = next(
        (i for i, r in enumerate(raw) if r.kind == "chapter" and r.number is not None),
        None,
    )
    if first_numbered_ch is not None:
        last_fm_before = max(
            (i for i in range(first_numbered_ch) if raw[i].kind == "front_matter"),
            default=-1,
        )
        for i in range(last_fm_before):
            if raw[i].kind == "chapter" and raw[i].number is None:
                # Keep substantive "Introduction" chapters (>= 10 pages), reclassify 1-3 page title stubs.
                span = raw[i].end_page_1based - raw[i].start_page_1based + 1
                if span <= 4:
                    raw[i].kind = "front_matter"

    return _finalize_chapter_specs(raw, total_pages)


# --------------------------------------------------------------------------- #
# Tier 2a: Deterministic Text-Layer TOC Parser & Offset Alignment
# --------------------------------------------------------------------------- #
@dataclass
class _TocCandidate:
    kind: str
    number: Optional[str]
    title: str
    book_page: int
    is_pdf_page: bool = False


def _get_page_text(
    reader: PdfReader,
    page_1based: int,
    cache: Dict[int, str],
) -> str:
    if page_1based in cache:
        return cache[page_1based]
    if page_1based < 1 or page_1based > len(reader.pages):
        return ""
    try:
        txt = reader.pages[page_1based - 1].extract_text() or ""
    except Exception:
        txt = ""
    cache[page_1based] = nfc_str(txt)
    return cache[page_1based]


def _find_toc_pages(
    reader: PdfReader,
    cache: Dict[int, str],
    max_scan_pages: int = 35,
) -> List[int]:
    """Scan first ~35 pages to locate contiguous Table of Contents / Mục lục pages (1-based)."""
    limit = min(max_scan_pages, len(reader.pages))
    toc_start: Optional[int] = None

    for p in range(1, limit + 1):
        txt = _get_page_text(reader, p, cache)
        if not txt.strip():
            continue
        # Only inspect top ~8 lines for the TOC heading to avoid matching "see Table of Contents" in preface prose.
        top_block = "\n".join(txt.splitlines()[:10])
        if _TOC_HEADER_RE.search(top_block):
            toc_start = p
            break

    if toc_start is None:
        return []

    toc_pages: List[int] = [toc_start]
    # Some textbooks omit the "Contents"/"Mục lục" header on the first TOC page and only print
    # it as a running header on page 2 of the TOC. Peek 1 page back if it looks strongly like TOC.
    if toc_start > 1:
        prev_txt = _get_page_text(reader, toc_start - 1, cache)
        prev_lines = [ln.strip() for ln in prev_txt.splitlines() if ln.strip()]
        prev_top = "\n".join(prev_lines[:4])
        prev_num_ending = sum(
            1 for ln in prev_lines if re.search(r"\s(?:\d{1,4}|[ivxlcdm]{1,6})\s*$", ln, re.IGNORECASE)
        )
        if prev_num_ending >= 4 and not _TOC_STOP_HEADER_RE.search(prev_top):
            toc_pages.insert(0, toc_start - 1)

    consecutive_empty = 0
    max_toc_end = min(len(reader.pages), toc_start + 12)

    for p in range(toc_start + 1, max_toc_end + 1):
        txt = _get_page_text(reader, p, cache)
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if not lines:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                break
            continue

        top_lines = "\n".join(lines[:4])
        if _TOC_STOP_HEADER_RE.search(top_lines):
            break

        # A continuation TOC page either repeats "Contents"/"Mục lục" or has >= 2 lines ending with page numbers.
        has_toc_hdr = bool(_TOC_HEADER_RE.search(top_lines))
        num_ending = sum(1 for ln in lines if re.search(r"\s\d{1,4}\s*$", ln))
        if has_toc_hdr or num_ending >= 2:
            toc_pages.append(p)
            consecutive_empty = 0
        else:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                break

    return toc_pages


def _join_two_line_toc_entries(raw_lines: List[str]) -> List[str]:
    """Merge 2-line TOC entries where a chapter/appendix opener wraps onto the next line with the page number."""
    cleaned_lines = [clean_bookmark_title(ln) for ln in raw_lines]
    merged: List[str] = []
    i = 0
    n = len(cleaned_lines)
    while i < n:
        line = cleaned_lines[i]
        if not line:
            i += 1
            continue
        is_two_line_head = bool(_TOC_BARE_HEAD_RE.match(line)) or (
            not _TOC_TRAILING_PAGE_RE.search(line) and bool(_TOC_TWO_LINE_HEAD_RE.match(line))
        )
        if (
            i + 1 < n
            and is_two_line_head
            and not _SUBSECTION_LINE_RE.match(line)
        ):
            nxt = cleaned_lines[i + 1]
            if (
                nxt
                and _TOC_TRAILING_PAGE_RE.search(nxt)
                and not _TOC_BARE_HEAD_RE.match(nxt)
                and not _TOC_STOP_HEADER_RE.match(nxt)
                and not _SUBSECTION_LINE_RE.match(nxt)
                and not _TOC_CHAPTER_LINE_RE.match(nxt)
                and not _TOC_APPENDIX_LINE_RE.match(nxt)
            ):
                merged.append(f"{line} {nxt}")
                i += 2
                continue
        merged.append(line)
        i += 1
    return merged


def _parse_toc_lines(toc_text: str, total_pages: int) -> List[_TocCandidate]:
    """Parse top-level chapter/appendix/back-matter rows from extracted TOC text.

    Allows ``book_page > total_pages`` before offset alignment so Volume 2 / excerpt PDFs
    (with negative ``pdf_offset``) align cleanly in :func:`_align_toc_offset`.
    """
    max_book_page = max(total_pages * 5, 9999)
    candidates: List[_TocCandidate] = []
    for line in _join_two_line_toc_entries(toc_text.splitlines()):
        if not line or len(line) < 4:
            continue
        if _TOC_STOP_HEADER_RE.match(line):
            break
        if _SUBSECTION_LINE_RE.match(line):
            continue

        # 1. Explicit Chapter / Chương / Bài line
        m_ch = _TOC_CHAPTER_LINE_RE.match(line)
        if m_ch:
            num_str = m_ch.group(1).strip()
            if num_str.isdigit() or _is_valid_roman_token(num_str):
                title = re.sub(r"[.\-–—_·•:]+$", "", m_ch.group(2)).strip()
                pg = int(m_ch.group(3))
                if title and 1 <= pg <= max_book_page:
                    candidates.append(_TocCandidate("chapter", num_str, title, pg))
                continue

        # 2. Explicit Appendix / Phụ lục line
        m_app = _TOC_APPENDIX_LINE_RE.match(line)
        if m_app:
            raw_num = m_app.group(1).strip()
            if raw_num.isdigit() or len(raw_num) == 1 or _is_valid_roman_token(raw_num):
                num_str = raw_num.upper()
                sub = re.sub(r"[.\-–—_·•:]+$", "", (m_app.group(2) or "")).strip()
                pg = int(m_app.group(3))
                if 1 <= pg <= max_book_page:
                    candidates.append(
                        _TocCandidate("appendix", num_str, sub or f"Appendix {num_str}", pg)
                    )
                continue

        # 3. Known Back Matter line (References, Bibliography, Index, Tài liệu tham khảo)
        m_bm = _TOC_BACK_MATTER_LINE_RE.match(line)
        if m_bm:
            title = m_bm.group(1).strip()
            pg = int(m_bm.group(2))
            if 1 <= pg <= max_book_page:
                candidates.append(_TocCandidate("back_matter", None, title, pg))
            continue

        # 4. Numbered top-level chapter line ("1. Introduction ... 1", "3 32-bit RISC-V ISA ... 120", "4 C/C++ & x86-64 (ISA) ... 180")
        m_num = _TOC_NUMBERED_CHAPTER_LINE_RE.match(line)
        if m_num:
            num_int = int(m_num.group(1))
            if 0 <= num_int <= 40:
                title = re.sub(r"[.\-–—_·•:]+$", "", m_num.group(2)).strip()
                pg = int(m_num.group(3))
                # Allow alphanumeric + common CS/technical symbols while still rejecting OCR garbage
                valid_count = sum(
                    1
                    for ch in title
                    if ch.isalnum() or ch.isspace() or ch in _TOC_TITLE_VALID_SYMBOLS
                )
                clean_ratio = (valid_count / len(title)) if title else 0.0
                if (
                    title
                    and len(title) >= 3
                    and clean_ratio >= 0.72
                    and re.search(r"[A-Za-zÀ-ỹ]{2,}", title)
                    and 1 <= pg <= max_book_page
                ):
                    candidates.append(_TocCandidate("chapter", str(num_int), title, pg))

    return _filter_monotonic_toc(candidates)


def _filter_single_toc_pass(candidates: List[_TocCandidate]) -> List[_TocCandidate]:
    """Enforce strictly increasing pages & chapter numbers within one TOC pass."""
    filtered: List[_TocCandidate] = []
    back_matter_entries: List[_TocCandidate] = []
    seen_chapter_nums: set[str] = set()
    last_chapter_num_int: Optional[int] = None

    chapter_nums_seq: List[Tuple[int, int]] = [
        (idx, _parse_chapter_number_int(c.number))
        for idx, c in enumerate(candidates)
        if c.kind == "chapter" and c.number is not None and _parse_chapter_number_int(c.number) is not None
    ]

    for idx, cand in enumerate(candidates):
        if cand.kind == "back_matter":
            # Keep back_matter separately so an early "Index ... 500" from Brief Contents
            # never blocks an "Appendix A ... 400" appearing later in Detailed Contents.
            if not any(
                b.book_page == cand.book_page and b.title.lower() == cand.title.lower()
                for b in back_matter_entries
            ):
                back_matter_entries.append(cand)
            continue

        if cand.kind == "chapter" and cand.number is not None:
            if cand.number in seen_chapter_nums:
                continue
            num_int = _parse_chapter_number_int(cand.number)
            if num_int is not None:
                if last_chapter_num_int is None and num_int > 5:
                    following_nums = [n for j, n in chapter_nums_seq if j > idx]
                    has_consecutive_follower = any(
                        n in (num_int + 1, num_int + 2) for n in following_nums
                    )
                    has_low_chapter_later = any(1 <= n <= 5 for n in following_nums)
                    if not (has_consecutive_follower and not has_low_chapter_later):
                        continue
                if last_chapter_num_int is not None and num_int <= last_chapter_num_int:
                    continue
        if filtered and cand.book_page <= filtered[-1].book_page:
            continue
        if cand.kind == "chapter" and cand.number is not None:
            seen_chapter_nums.add(cand.number)
            num_int = _parse_chapter_number_int(cand.number)
            if num_int is not None:
                last_chapter_num_int = num_int
        filtered.append(cand)

    # Re-attach monotonic back_matter entries strictly after the last chapter/appendix page.
    last_body_page = filtered[-1].book_page if filtered else 0
    for bm in sorted(back_matter_entries, key=lambda c: c.book_page):
        if bm.book_page > last_body_page:
            if not filtered or bm.book_page > filtered[-1].book_page:
                filtered.append(bm)
    return filtered


def _filter_monotonic_toc(candidates: List[_TocCandidate]) -> List[_TocCandidate]:
    """Deduplicate and enforce strictly increasing chapter page & chapter numbers.

    Handles textbooks containing both a Brief Contents and a Detailed Contents section
    without letting Brief Contents' trailing ``Index`` drop Detailed Contents' appendices.
    """
    if not candidates:
        return []

    # Split into passes if a previously seen chapter number reappears at an earlier/equal page
    # (classic Brief Contents followed by Detailed Contents).
    passes: List[List[_TocCandidate]] = [[]]
    seen_ch_in_pass: set[str] = set()
    max_page_in_pass = 0
    for cand in candidates:
        if (
            cand.kind == "chapter"
            and cand.number is not None
            and cand.number in seen_ch_in_pass
            and cand.book_page <= max_page_in_pass
        ):
            passes.append([])
            seen_ch_in_pass = set()
            max_page_in_pass = 0
        passes[-1].append(cand)
        if cand.kind == "chapter" and cand.number is not None:
            seen_ch_in_pass.add(cand.number)
        if cand.book_page > max_page_in_pass:
            max_page_in_pass = cand.book_page

    if len(passes) == 1:
        return _filter_single_toc_pass(passes[0])

    filtered_passes = [_filter_single_toc_pass(p) for p in passes]
    # Choose the richest pass (preferring more total entries, then more appendices+chapters)
    best = max(
        filtered_passes,
        key=lambda seq: (
            len(seq),
            sum(1 for c in seq if c.kind in ("chapter", "appendix")),
        ),
    )
    return best


def _title_match_score(page_text: str, cand: _TocCandidate) -> float:
    """Return a [0.0, 2.0] confidence score that ``cand`` starts on ``page_text``."""
    if not page_text.strip():
        return 0.0
    head = page_text[:1000]
    head_folded = _fold_for_match(head)
    title_folded = _fold_for_match(cand.title)
    if not head_folded or not title_folded:
        return 0.0

    score = 0.0
    if title_folded in head_folded:
        score += 1.2
    else:
        words = [w for w in title_folded.split() if len(w) >= 3]
        if words:
            hits = sum(1 for w in words if w in head_folded)
            ratio = hits / len(words)
            if ratio >= 0.65:
                score += ratio

    if score > 0 and cand.number:
        num_l = cand.number.lower()
        if re.search(
            rf"\b(?:chapter|chương|chuong|appendix|phụ\s*lục)?\s*{re.escape(num_l)}(?:\.1)?\b",
            head_folded,
        ):
            score += 0.4
    return score


def _align_toc_offset(
    reader: PdfReader,
    candidates: List[_TocCandidate],
    toc_end_page: int,
    cache: Dict[int, str],
) -> Tuple[Optional[int], List[str]]:
    """Compute integer ``pdf_offset`` such that ``pdf_page_1based = book_page + pdf_offset``."""
    total_pages = len(reader.pages)
    warnings: List[str] = []

    if not candidates:
        return None, warnings

    # If entries already carry explicit PDF page numbers (e.g. from LLM), verify offset=0 directly.
    if all(c.is_pdf_page for c in candidates):
        if all(1 <= c.book_page <= total_pages for c in candidates):
            return 0, warnings
        return None, ["LLM returned out-of-bounds PDF page numbers."]

    anchors = [c for c in candidates if c.kind == "chapter"][:3] or candidates[:3]
    primary = anchors[0]
    body_cands = [c for c in candidates if c.kind == "chapter"] or candidates

    # Search body pages for primary anchor (Chapter 1) strictly after the TOC pages.
    # Allow negative offsets (e.g. excerpt/sliced PDFs where book_page > pdf_page) as well
    # as positive offsets (front matter before book page 1).
    search_start = max(toc_end_page + 1, 1)
    search_end = min(total_pages, max(primary.book_page + 85, toc_end_page + 95))

    best_offset: Optional[int] = None
    best_score = 0.0

    for cand_pdf_page in range(search_start, search_end + 1):
        offset = cand_pdf_page - primary.book_page
        # Require primary + majority of chapter candidates to fit inside [1, total_pages],
        # tolerating trailing back-matter/appendices that may be trimmed in partial PDFs.
        in_bounds_chapters = sum(
            1 for c in body_cands if 1 <= (c.book_page + offset) <= total_pages
        )
        if in_bounds_chapters < max(1, (len(body_cands) + 1) // 2):
            continue
        # Reject offsets that put earlier chapters before page 1
        if any((c.book_page + offset) < 1 for c in anchors):
            continue

        p_text = _get_page_text(reader, cand_pdf_page, cache)
        s = _title_match_score(p_text, primary)
        if s < 0.6:
            continue

        # Multi-anchor verification against Chapter 2 / Chapter 3!
        for extra in anchors[1:]:
            extra_pdf = extra.book_page + offset
            if extra_pdf < 1 or extra_pdf > total_pages:
                continue
            # Allow +-1 page tolerance for chapter opener illustrations
            deltas = [
                _title_match_score(_get_page_text(reader, extra_pdf + delta, cache), extra)
                for delta in (0, -1, 1)
                if 1 <= extra_pdf + delta <= total_pages
            ]
            if deltas:
                s += max(deltas)

        if s > best_score:
            best_score = s
            best_offset = offset

    if best_offset is not None and best_score >= 0.8:
        dropped_trailing = [
            c for c in candidates if (c.book_page + best_offset) > total_pages
        ]
        if dropped_trailing:
            warnings.append(
                f"Skipped {len(dropped_trailing)} trailing TOC entry(ies) beyond PDF page {total_pages}."
            )
        return best_offset, warnings

    # Fallback: if book_page of first chapter is already strictly after TOC pages and within bounds,
    # only accept offset=0 if the body pages have no extractable text layer (scanned body + OCR TOC).
    if primary.book_page > toc_end_page and all(
        1 <= c.book_page <= total_pages for c in candidates
    ):
        sample_body = _get_page_text(reader, primary.book_page, cache).strip()
        if len(sample_body) < 40:
            warnings.append(
                "Could not confirm TOC page offset from empty body text; assuming pdf_offset=0."
            )
            return 0, warnings

    return None, ["Failed to align TOC book page numbers to PDF page indices."]


def _detect_toc_text_chapters(
    reader: PdfReader,
    cache: Dict[int, str],
) -> Tuple[List[ChapterSpec], List[int], List[str]]:
    """Tier 2a: Deterministic text-layer TOC detection. Returns ``(chapters, toc_pages, warnings)``."""
    total_pages = len(reader.pages)
    toc_pages = _find_toc_pages(reader, cache)
    if not toc_pages:
        return [], [], []

    toc_text = "\n".join(_get_page_text(reader, p, cache) for p in toc_pages)
    candidates = _parse_toc_lines(toc_text, total_pages)
    chapter_cands = [c for c in candidates if c.kind == "chapter"]
    if len(chapter_cands) < 2:
        return [], toc_pages, [
            f"Found TOC on page(s) {toc_pages[0]}-{toc_pages[-1]} but parsed only {len(chapter_cands)} chapter row(s)."
        ]

    offset, align_warnings = _align_toc_offset(reader, candidates, toc_pages[-1], cache)
    if offset is None:
        return [], toc_pages, align_warnings

    raw_entries: List[_RawEntry] = []
    in_bounds_cands = [c for c in candidates if 1 <= (c.book_page + offset) <= total_pages]
    for idx, cand in enumerate(in_bounds_cands):
        start_p = cand.book_page + offset
        next_start = (
            in_bounds_cands[idx + 1].book_page + offset
            if idx + 1 < len(in_bounds_cands)
            else total_pages + 1
        )
        end_p = min(total_pages, next_start - 1)
        if 1 <= start_p <= end_p <= total_pages:
            raw_entries.append(
                _RawEntry(
                    kind=cand.kind,
                    number=cand.number,
                    title=cand.title,
                    start_page_1based=start_p,
                    end_page_1based=end_p,
                )
            )

    specs = _finalize_chapter_specs(raw_entries, total_pages)
    warnings = list(align_warnings)
    if offset != 0:
        sign = "+" if offset > 0 else ""
        warnings.append(
            f"Aligned text-layer TOC (pages {toc_pages[0]}-{toc_pages[-1]}) with pdf_offset={sign}{offset}."
        )
    return specs, toc_pages, warnings


# --------------------------------------------------------------------------- #
# Tier 2b: Optional LLM TOC Fallback
# --------------------------------------------------------------------------- #
_LLM_TOC_SYSTEM_PROMPT = (
    "You extract top-level textbook chapter/appendix boundaries from Table of Contents text. "
    "Return ONLY a valid JSON array (no markdown prose, no explanation) where each element is:\n"
    '{"kind": "chapter"|"appendix"|"front_matter"|"back_matter", '
    '"number": "1"|"A"|null, "title": "Chapter Title", "book_page": 1}\n'
    "Rules:\n"
    "- Include ONLY top-level chapters, appendices, and major front/back matter (NEVER subsections like 1.1, 2.3).\n"
    "- `book_page` must be an integer page number printed in the TOC.\n"
    "- Keep titles clean without dot leaders or trailing page numbers.\n"
    "- Preserve book order with strictly increasing `book_page`."
)


def _invoke_llm_client(llm_client: Any, system: str, user: str) -> str:
    """Invoke an :class:`LLMClient` (or compatible mock/callable) and return raw response text."""
    chat_fn = getattr(llm_client, "chat", None)
    if callable(chat_fn):
        try:
            return str(chat_fn(system, user, temperature=0.0))
        except TypeError:
            return str(chat_fn(system, user))

    chat_resp_fn = getattr(llm_client, "chat_response", None)
    if callable(chat_resp_fn):
        try:
            resp = chat_resp_fn(system, user, temperature=0.0)
        except TypeError:
            resp = chat_resp_fn(system, user)
        return str(getattr(resp, "text", resp))

    if callable(llm_client):
        return str(llm_client(system, user))

    raise TypeError(
        "llm_client must provide a .chat(system, user) method or be callable."
    )


def _parse_llm_toc_json(raw_text: str, total_pages: int) -> List[_TocCandidate]:
    """Parse strict JSON array returned by LLM into validated :class:`_TocCandidate` items."""
    text = (raw_text or "").strip()
    if not text:
        return []

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    elif not text.startswith("["):
        start_idx = text.find("[")
        end_idx = text.rfind("]")
        if start_idx != -1 and end_idx > start_idx:
            text = text[start_idx : end_idx + 1]

    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError("LLM TOC output must be a JSON array.")

    candidates: List[_TocCandidate] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            continue
        kind = str(item.get("kind", "chapter")).strip().lower()
        if kind not in VALID_CHAPTER_KINDS:
            kind = "chapter"
        title = clean_bookmark_title(item.get("title", ""))
        if not title:
            continue

        num_val = item.get("number")
        number = clean_bookmark_title(num_val) if num_val is not None else None
        if number == "":
            number = None

        is_pdf_page = False
        raw_pg = item.get("book_page")
        if raw_pg is None and item.get("pdf_page") is not None:
            raw_pg = item.get("pdf_page")
            is_pdf_page = True
        try:
            pg_int = int(raw_pg)
        except (TypeError, ValueError):
            continue
        max_pg = total_pages if is_pdf_page else max(total_pages * 5, 9999)
        if pg_int < 1 or pg_int > max_pg:
            continue

        candidates.append(
            _TocCandidate(
                kind=kind,
                number=number,
                title=title,
                book_page=pg_int,
                is_pdf_page=is_pdf_page,
            )
        )

    return _filter_monotonic_toc(candidates)


def _detect_llm_toc_chapters(
    reader: PdfReader,
    llm_client: Any,
    toc_pages: List[int],
    cache: Dict[int, str],
) -> Tuple[List[ChapterSpec], List[str]]:
    """Tier 2b: Ask ``llm_client`` to parse compact TOC pages, align offset, and validate."""
    total_pages = len(reader.pages)
    target_pages = toc_pages if toc_pages else list(range(1, min(26, total_pages + 1)))

    chunks: List[str] = []
    total_chars = 0
    max_chars = 18_000
    for p in target_pages:
        txt = _get_page_text(reader, p, cache).strip()
        if not txt:
            continue
        block = f"--- PDF Page {p} ---\n{txt}\n"
        if total_chars + len(block) > max_chars:
            remaining = max_chars - total_chars
            if remaining > 200:
                chunks.append(block[:remaining])
            break
        chunks.append(block)
        total_chars += len(block)

    if not chunks:
        return [], ["Skipped LLM TOC fallback: no extractable text in front pages."]

    user_prompt = (
        f"Total PDF pages: {total_pages}.\n"
        "Extract the top-level chapters/appendices from these TOC pages:\n\n"
        + "\n".join(chunks)
    )

    try:
        raw_response = _invoke_llm_client(llm_client, _LLM_TOC_SYSTEM_PROMPT, user_prompt)
        candidates = _parse_llm_toc_json(raw_response, total_pages)
    except Exception as exc:
        return [], [f"LLM TOC parsing failed ({type(exc).__name__}: {exc})."]

    if len(candidates) < 2:
        return [], ["LLM TOC returned fewer than 2 valid monotonic entries."]

    toc_end = toc_pages[-1] if toc_pages else 0
    offset, align_warnings = _align_toc_offset(reader, candidates, toc_end, cache)
    if offset is None:
        return [], align_warnings + ["LLM TOC entries could not be aligned to PDF page numbers."]

    # Validate final monotonic PDF page ranges strictly within [1, total_pages].
    raw_entries: List[_RawEntry] = []
    in_bounds_cands = [c for c in candidates if 1 <= (c.book_page + offset) <= total_pages]
    if len(in_bounds_cands) < 2:
        return [], ["LLM TOC produced fewer than 2 in-bounds PDF chapters."]
    prev_start = 0
    for idx, cand in enumerate(in_bounds_cands):
        start_p = cand.book_page + offset
        if start_p <= prev_start or start_p < 1 or start_p > total_pages:
            return [], ["LLM TOC produced non-monotonic or out-of-bounds PDF pages."]
        prev_start = start_p
        next_start = (
            in_bounds_cands[idx + 1].book_page + offset
            if idx + 1 < len(in_bounds_cands)
            else total_pages + 1
        )
        end_p = min(total_pages, next_start - 1)
        if end_p < start_p:
            return [], ["LLM TOC produced empty chapter page range."]
        raw_entries.append(
            _RawEntry(
                kind=cand.kind,
                number=cand.number,
                title=cand.title,
                start_page_1based=start_p,
                end_page_1based=end_p,
            )
        )

    specs = _finalize_chapter_specs(raw_entries, total_pages)
    warnings = list(align_warnings)
    if offset != 0:
        sign = "+" if offset > 0 else ""
        warnings.append(f"Aligned LLM TOC entries with pdf_offset={sign}{offset}.")
    return specs, warnings


# --------------------------------------------------------------------------- #
# Tier 3: Fixed Page Chunks Fallback
# --------------------------------------------------------------------------- #
def _build_fixed_chunk_specs(total_pages: int, pages_per_split: int) -> List[ChapterSpec]:
    if pages_per_split < 1:
        raise ValueError("fallback_pages_per_split must be >= 1.")
    specs: List[ChapterSpec] = []
    used_slugs: set[str] = set()
    for part_idx, start_p in enumerate(range(1, total_pages + 1, pages_per_split), start=1):
        end_p = min(total_pages, start_p + pages_per_split - 1)
        title = f"Part {part_idx} (Pages {start_p}-{end_p})"
        slug = _make_slug("chapter", str(part_idx), f"part_{part_idx}_p{start_p}-{end_p}", part_idx, used_slugs)
        specs.append(
            ChapterSpec(
                index=part_idx,
                kind="chapter",
                number=str(part_idx),
                title=title,
                start_page_1based=start_p,
                end_page_1based=end_p,
                page_count=end_p - start_p + 1,
                slug=slug,
                pdf_filename=f"{slug}.pdf",
                md_filename=f"{slug}.md",
                html_filename=f"{slug}.html",
            )
        )
    return specs


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def plan_book_chapters(
    pdf_path: Union[str, Path],
    *,
    book_title: Optional[str] = None,
    authors: Optional[Union[str, Sequence[str]]] = None,
    llm_client: Optional[Any] = None,
    password: Optional[str] = None,
    fallback_pages_per_split: int = 100,
) -> BookManifest:
    """Inspect a textbook PDF and produce a clean :class:`BookManifest` chapter plan.

    Runs Tier 1 (smart PDF outline) -> Tier 2a (deterministic text-layer TOC) ->
    Tier 2b (optional ``llm_client`` TOC) -> Tier 3 (fixed page chunks).
    """
    if fallback_pages_per_split < 1:
        raise ValueError("fallback_pages_per_split must be >= 1.")

    resolved_pdf = nfc_path(pdf_path).expanduser().resolve()
    reader = open_pdf(resolved_pdf, password=password)
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError(f"PDF has 0 pages: {resolved_pdf}")

    inferred_title, inferred_authors = _infer_book_metadata(
        resolved_pdf, reader, book_title, authors
    )

    warnings: List[str] = []

    # Tier 1: Smart PDF outline analysis (Traps 1, 2, 3)
    outline_analysis = analyze_pdf_outline(reader)
    warnings.extend(outline_analysis.warnings)

    if outline_analysis.entries:
        chapters = _entries_from_outline_tuples(
            outline_analysis.entries,
            book_title=inferred_title,
            total_pages=total_pages,
        )
        has_substantive_chapter = any(c.kind in ("chapter", "appendix") for c in chapters)
        # Reject trivial 1-entry outlines covering only front/back matter (e.g. "Cover" / "Title Page")
        # so Tier 2a/2b/3 can detect real chapters.
        if chapters and has_substantive_chapter:
            return BookManifest(
                pdf_path=resolved_pdf,
                book_title=inferred_title,
                authors=inferred_authors,
                total_pages=total_pages,
                detection_method=outline_analysis.method,
                chapters=chapters,
                warnings=warnings,
            )
        if chapters and not has_substantive_chapter:
            warnings.append(
                "PDF outline contained only front/back matter bookmarks with no body chapters; "
                "falling back to TOC / chunk detection."
            )

    # Tier 2a: Deterministic text-layer TOC parser (Trap 4)
    page_cache: Dict[int, str] = {}
    toc_chapters, toc_pages, toc_warnings = _detect_toc_text_chapters(reader, page_cache)
    warnings.extend(toc_warnings)
    if toc_chapters:
        return BookManifest(
            pdf_path=resolved_pdf,
            book_title=inferred_title,
            authors=inferred_authors,
            total_pages=total_pages,
            detection_method="toc_text",
            chapters=toc_chapters,
            warnings=warnings,
        )

    # Tier 2b: Optional LLM TOC fallback
    if llm_client is not None:
        llm_chapters, llm_warnings = _detect_llm_toc_chapters(
            reader, llm_client, toc_pages, page_cache
        )
        warnings.extend(llm_warnings)
        if llm_chapters:
            return BookManifest(
                pdf_path=resolved_pdf,
                book_title=inferred_title,
                authors=inferred_authors,
                total_pages=total_pages,
                detection_method="llm_toc",
                chapters=llm_chapters,
                warnings=warnings,
            )

    # Tier 3: Fixed page chunks fallback
    warnings.append(
        f"No usable PDF outline or TOC found; fell back to fixed {fallback_pages_per_split}-page chunks."
    )
    chunk_chapters = _build_fixed_chunk_specs(total_pages, fallback_pages_per_split)
    return BookManifest(
        pdf_path=resolved_pdf,
        book_title=inferred_title,
        authors=inferred_authors,
        total_pages=total_pages,
        detection_method="fixed_chunks",
        chapters=chunk_chapters,
        warnings=warnings,
    )


def split_book_from_manifest(
    manifest: BookManifest,
    out_dir: Union[str, Path],
    *,
    chapters_spec: Optional[str] = None,
    include_front_matter: bool = False,
    include_appendix: bool = True,
    include_back_matter: bool = False,
    password: Optional[str] = None,
) -> List[Tuple[ChapterSpec, Path]]:
    """Split a textbook PDF into per-chapter PDF files according to ``manifest``."""
    selected = manifest.filter_chapters(
        spec=chapters_spec,
        include_front_matter=include_front_matter,
        include_appendix=include_appendix,
        include_back_matter=include_back_matter,
    )
    if not selected:
        return []

    reader = open_pdf(manifest.pdf_path, password=password)
    total_pages = len(reader.pages)

    dest = nfc_path(out_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)

    outputs: List[Tuple[ChapterSpec, Path]] = []
    for ch in selected:
        if ch.start_page_1based < 1 or ch.end_page_1based > total_pages:
            raise ValueError(
                f"Chapter {ch.slug!r} page range {ch.start_page_1based}-{ch.end_page_1based} "
                f"exceeds PDF page count ({total_pages})."
            )
        writer = PdfWriter()
        for page_idx_0 in range(ch.start_page_1based - 1, ch.end_page_1based):
            writer.add_page(reader.pages[page_idx_0])
        safe_name = Path(ch.pdf_filename).name
        if not safe_name or safe_name in (".", ".."):
            raise ValueError(f"Invalid chapter pdf_filename: {ch.pdf_filename!r}")
        out_path = dest / safe_name
        tmp_path = out_path.with_suffix(".pdf.tmp")
        try:
            with open(tmp_path, "wb") as f:
                writer.write(f)
            os.replace(tmp_path, out_path)
        except BaseException:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise
        outputs.append((ch, out_path))

    return outputs


__all__ = [
    "VALID_CHAPTER_KINDS",
    "ChapterSpec",
    "BookManifest",
    "plan_book_chapters",
    "split_book_from_manifest",
]
