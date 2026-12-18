"""PDF operations: splitting, range slicing, outline chapter splitting, merging, and encryption checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any, List, Optional, Tuple

from pypdf import PdfReader, PdfWriter

from mineru_md.logging_utils import log_warn, nfc_path, nfc_str


class EncryptedPdfError(ValueError):
    """Raised when a PDF is encrypted and cannot be decrypted."""


class InvalidPageRangeError(ValueError):
    """Raised when a ``--pages`` range specification is invalid."""


_FORBIDDEN_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_CONTROL_WS_RE = re.compile(r"[\r\n\t\v\f\u00a0\u2000-\u200b\ufeff]+")
_CONTROL_STRIP_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_MAX_OUTLINE_DEPTH = 16

# Trap 2: Part/wrapper nodes at L0 whose L1 children are the real chapters.
_PART_WRAPPER_RE = re.compile(
    r"^(?:"
    r"(?:part|phần|phan|book|volume|vol\.?)\s+(?:[ivxlcdm]+|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b.*"
    r"|(?:appendices|chapters|phụ\s*lục)(?:\s*[:.\-–—].*)?"
    r")$",
    re.IGNORECASE,
)
_OPAQUE_WRAPPER_RE = re.compile(
    r"^(?:"
    r"97[89][-0-9_]+"
    r"|\d+(?:\s*\(\d+\))?"
    r"|(?:download|tải\s*xuống|file|doc|chapter|ch|part|book)[_\s-]*\d*(?:\s*\(\d+\))?"
    r"|cover|front\s*cover|back\s*cover"
    r")$",
    re.IGNORECASE,
)
_SUBSECTION_NUM_RE = re.compile(r"^(?:[A-Z]|\d+)\.\d+(?:\.\d+)*\b")

# Trap 3: Bogus page-level / numeric-only bookmark titles.
_BOGUS_PAGE_TITLE_RE = re.compile(
    r"^(?:(?:page|pg|p|trang|slide|sl|download|scan|img|image|sheet|frame|fig)\.?\s*[-_#]?\s*)?\d+(?:\s*\(\d+\))?$",
    re.IGNORECASE,
)

# Trap 1: Duplicate 1-2 page chapter title stubs (e.g. "9" + "e9", "Appendix A" + "eA", "Appendix C" + "eC\rC Programming").
_EBOOK_STUB_PREFIX_RE = re.compile(
    r"^e(\d+|[A-Za-z])(?:(?:\s*[:.\-–—•]\s*|\s+)(.*)|$)"
)
_CHAPTER_PREFIX_RE = re.compile(
    r"^(?:chapter|chương|chuong|ch\.?|bài|bai)\s*(\d+|[ivxlcdm]+)(?:(?:\s*[:.\-–—•]\s*|\s+)(.*)|$)",
    re.IGNORECASE,
)
_APPENDIX_PREFIX_RE = re.compile(
    r"^(?:appendix|app\.?|phụ\s*lục|phu\s*luc)\s*([A-Za-z]|\d+)(?:(?:\s*[:.\-–—•]\s*|\s+)(.*)|$)",
    re.IGNORECASE,
)
_NUMERIC_PREFIX_RE = re.compile(r"^(\d+)(?:(?:\s*[:.\-–—•]\s*|\s+)(.*)|$)")
_NON_ALNUM_RE = re.compile(r"[^\w]+", re.UNICODE)


@dataclass
class OutlineNode:
    """Single node in a parsed PDF outline hierarchy."""

    title: str
    raw_title: str
    page: Optional[int]
    depth: int
    children: List["OutlineNode"] = field(default_factory=list)


@dataclass
class OutlineAnalysis:
    """Structured result from inspecting and cleaning a PDF's outline tree."""

    entries: List[Tuple[str, int, int]]
    method: str  # "outline" | "outline_l1" | "none" | "bogus"
    warnings: List[str] = field(default_factory=list)
    bogus_reason: Optional[str] = None
    merged_stubs: int = 0


def clean_bookmark_title(raw: Any) -> str:
    """Sanitize a PDF bookmark title: replace CR/LF/tabs, strip NUL/control chars, NFC-normalize."""
    if raw is None:
        return ""
    text = nfc_str(str(raw))
    text = _CONTROL_WS_RE.sub(" ", text)
    text = _CONTROL_STRIP_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _sanitize_slug(title: str, max_len: int = 50) -> str:
    cleaned = clean_bookmark_title(title)
    cleaned = _FORBIDDEN_FILENAME_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    if not cleaned:
        return "section"
    slug = cleaned[:max_len].rstrip("._ ")
    if not slug:
        return "section"
    if slug.upper() in _WINDOWS_RESERVED_NAMES:
        slug = f"_{slug}"
    return slug


def _parse_stub_signature(title: str) -> Tuple[Optional[str], str, bool]:
    """Extract ``(id_token_lower, normalized_body_key, is_ebook_stub)`` for Trap 1 merge matching."""
    cleaned = clean_bookmark_title(title)
    if not cleaned:
        return None, "", False

    is_ebook = False
    id_tok: Optional[str] = None
    rest = cleaned

    m = _EBOOK_STUB_PREFIX_RE.match(cleaned)
    if m:
        # Guard against real English words like "eCommerce" or "embedded":
        # group(1) is either digits (e9) or a single letter followed by separator/end (eA, eC).
        # Also ensure single-letter case isn't a normal word (require uppercase letter OR digits OR exact 2-char "eA"/"eC").
        tok = m.group(1)
        if tok.isdigit() or tok.isupper() or len(cleaned) == 2:
            is_ebook = True
            id_tok = tok.lower()
            rest = (m.group(2) or "").strip()
    if not is_ebook:
        for pat in (_APPENDIX_PREFIX_RE, _CHAPTER_PREFIX_RE, _NUMERIC_PREFIX_RE):
            m2 = pat.match(cleaned)
            if m2:
                id_tok = m2.group(1).lower()
                rest = (m2.group(2) or "").strip()
                break

    norm_body = _NON_ALNUM_RE.sub(" ", rest.lower()).strip()
    return id_tok, norm_body, is_ebook


def _title_quality_score(title: str, raw_title: str) -> int:
    """Higher score = cleaner human-readable chapter/appendix title when merging stubs."""
    score = 0
    id_tok, norm_body, is_ebook = _parse_stub_signature(title)
    if is_ebook:
        score -= 10
    if "\r" in raw_title or "\n" in raw_title or "\x00" in raw_title:
        score -= 3
    if _APPENDIX_PREFIX_RE.match(title) or _CHAPTER_PREFIX_RE.match(title):
        score += 5
    elif _NUMERIC_PREFIX_RE.match(title):
        score += 2
    if norm_body:
        score += 4
    return score


def _choose_merged_title(
    title_a: str,
    raw_a: str,
    title_b: str,
    raw_b: str,
) -> str:
    """Pick the cleaner title when merging adjacent Trap 1 duplicate stub entries."""
    id_a, body_a, ebook_a = _parse_stub_signature(title_a)
    id_b, body_b, ebook_b = _parse_stub_signature(title_b)

    # If one is a bare label stub (e.g. "9" or "Appendix C") and the other has the subtitle
    # (e.g. "e9 Embedded I/O Systems" or "eC C Programming"), combine clean prefix + subtitle.
    if not body_a and body_b and not ebook_a and ebook_b:
        m_b = _EBOOK_STUB_PREFIX_RE.match(title_b)
        subtitle = (m_b.group(2) or "").strip() if m_b else ""
        if subtitle:
            return f"{title_a} {subtitle}".strip()
    if not body_b and body_a and not ebook_b and ebook_a:
        m_a = _EBOOK_STUB_PREFIX_RE.match(title_a)
        subtitle = (m_a.group(2) or "").strip() if m_a else ""
        if subtitle:
            return f"{title_b} {subtitle}".strip()

    score_a = _title_quality_score(title_a, raw_a)
    score_b = _title_quality_score(title_b, raw_b)
    if score_b > score_a:
        return title_b
    return title_a


def _are_duplicate_stub_pair(
    entry_a: Tuple[int, str, str],
    entry_b: Tuple[int, str, str],
) -> bool:
    """Return True if ``entry_a`` (1-2 pages long) and ``entry_b`` are Trap 1 duplicates."""
    page_a, title_a, _ = entry_a
    page_b, title_b, _ = entry_b
    span = page_b - page_a
    if span < 0 or span > 2:
        return False

    id_a, body_a, ebook_a = _parse_stub_signature(title_a)
    id_b, body_b, ebook_b = _parse_stub_signature(title_b)

    # Case 1: Matching non-empty normalized titles (e.g. "9 Embedded I/O Systems" + "e9 Embedded I/O Systems",
    # "Appendix A Digital System Implementation" + "eA Digital System Implementation").
    if body_a and body_b and body_a == body_b and len(body_a) >= 3:
        # Guard against distinct sections sharing identical generic titles like "Exercises" or "Summary"
        # unless their id matches or one is an e-stub.
        if id_a is not None and id_b is not None and id_a != id_b:
            return False
        if id_a == id_b or ebook_a or ebook_b or span == 0:
            return True

    # Case 2: Bare label stub + matching e-stub (e.g. "9" + "e9", "Appendix A" + "eA", "9" + "e9 Title").
    if id_a is not None and id_a == id_b and (ebook_a != ebook_b):
        if not body_a or not body_b or body_a == body_b:
            return True

    return False


def _merge_duplicate_stubs(
    entries: List[Tuple[int, str, str]],
) -> Tuple[List[Tuple[int, str, str]], int]:
    """Merge adjacent Trap 1 duplicate 1-2 page title stubs into single clean chapter entries."""
    if len(entries) < 2:
        return list(entries), 0

    merged: List[Tuple[int, str, str]] = []
    merges = 0
    i = 0
    while i < len(entries):
        cur_page, cur_title, cur_raw = entries[i]
        while i + 1 < len(entries) and _are_duplicate_stub_pair(
            (cur_page, cur_title, cur_raw), entries[i + 1]
        ):
            _, next_title, next_raw = entries[i + 1]
            cur_title = _choose_merged_title(cur_title, cur_raw, next_title, next_raw)
            cur_raw = cur_title
            merges += 1
            i += 1
        merged.append((cur_page, cur_title, cur_raw))
        i += 1
    return merged, merges


def _build_outline_tree(
    reader: PdfReader,
    items: Any,
    total: int,
    depth: int = 0,
    _visited: Optional[set[int]] = None,
) -> List[OutlineNode]:
    """Recursively convert ``reader.outline`` into a clean tree of :class:`OutlineNode`."""
    nodes: List[OutlineNode] = []
    if not items or depth > _MAX_OUTLINE_DEPTH:
        return nodes
    visited = _visited if _visited is not None else set()
    items_id = id(items)
    if items_id in visited:
        return nodes
    visited.add(items_id)

    for item in items:
        if isinstance(item, list):
            children = _build_outline_tree(reader, item, total, depth + 1, visited)
            if nodes:
                nodes[-1].children.extend(children)
            else:
                nodes.extend(children)
            continue

        raw_t = getattr(item, "title", None)
        if raw_t is None and isinstance(item, dict):
            raw_t = item.get("/Title")
        raw_str = str(raw_t) if raw_t is not None else ""
        cleaned = clean_bookmark_title(raw_str)

        page_num: Optional[int] = None
        try:
            dest_page = reader.get_destination_page_number(item)
            if dest_page is not None:
                p_int = int(dest_page)
                if 0 <= p_int < total:
                    page_num = p_int
        except Exception:
            page_num = None

        nodes.append(
            OutlineNode(
                title=cleaned,
                raw_title=raw_str,
                page=page_num,
                depth=depth,
            )
        )
    return nodes


def _looks_like_part_wrapper(node: OutlineNode) -> bool:
    """Return True if ``node`` is a Part/Appendices wrapper whose children are chapters."""
    if not node.children:
        return False
    if not _PART_WRAPPER_RE.match(node.title):
        return False
    valid_children = [c for c in node.children if c.page is not None]
    if not valid_children:
        return False
    # Never expand if children are numbered subsections (e.g. 1.1, 1.2) rather than chapters.
    subsec_hits = sum(1 for c in valid_children if _SUBSECTION_NUM_RE.match(c.title))
    if subsec_hits >= max(2, int(0.5 * len(valid_children))):
        return False
    return True


def _select_outline_level(
    l0_nodes: List[OutlineNode],
) -> Tuple[List[OutlineNode], str, List[str]]:
    """Apply Trap 2 L1 promotion and selective Part wrapper expansion."""
    warnings: List[str] = []
    l1_nodes: List[OutlineNode] = [c for n in l0_nodes for c in n.children]
    l0_distinct_pages = {n.page for n in l0_nodes if n.page is not None}
    l1_distinct_pages = {n.page for n in l1_nodes if n.page is not None}

    promoted = False
    chosen: List[OutlineNode] = l0_nodes

    valid_l1 = [c for c in l1_nodes if c.page is not None]
    l1_subsec_hits = sum(1 for c in valid_l1 if _SUBSECTION_NUM_RE.match(c.title))
    l1_mostly_subsections = bool(
        valid_l1 and l1_subsec_hits >= max(2, int(0.5 * len(valid_l1)))
    )
    l0_opaque_count = sum(1 for n in l0_nodes if _OPAQUE_WRAPPER_RE.match(n.title))
    l0_mostly_opaque = bool(l0_nodes and (l0_opaque_count / len(l0_nodes)) >= 0.60)
    l0_has_distinct_chapters = len(l0_distinct_pages) >= 2 and not l0_mostly_opaque

    # Trap 2a: Tiny top-level L0 (<= 4 nodes or <= 4 distinct pages) wrapping >= 5 distinct L1 chapters.
    # Never promote L1 if L0 already has distinct real chapters and L1 children are numbered subsections (1.1, 1.2).
    if (
        (len(l0_nodes) <= 4 or len(l0_distinct_pages) <= 4)
        and len(l1_distinct_pages) >= 5
        and not (l1_mostly_subsections and l0_has_distinct_chapters)
    ):
        chosen = l1_nodes
        promoted = True
        warnings.append(
            f"Promoted L1 outline ({len(l1_distinct_pages)} distinct pages) over shallow L0 ({len(l0_nodes)} nodes)."
        )
    else:
        # Trap 2b: Mostly opaque/ISBN/wrapper L0 nodes (e.g. Springer "978-3-031-...") wrapping L1 chapters.
        if l0_mostly_opaque and len(l1_distinct_pages) >= 5 and not l1_mostly_subsections:
            chosen = l1_nodes
            promoted = True
            warnings.append(
                f"Promoted L1 outline ({len(l1_distinct_pages)} distinct pages) over opaque L0 wrapper nodes."
            )

    # Trap 2c: Selective expansion of Part I / Part II / APPENDICES wrapper nodes into their L1 children.
    expanded: List[OutlineNode] = []
    part_expansions = 0
    for node in chosen:
        if _looks_like_part_wrapper(node):
            expanded.extend(node.children)
            part_expansions += 1
        else:
            expanded.append(node)
    if part_expansions > 0:
        chosen = expanded
        promoted = True
        warnings.append(
            f"Expanded {part_expansions} Part/Appendices wrapper node(s) into child chapters."
        )

    method = "outline_l1" if promoted else "outline"
    return chosen, method, warnings


def _detect_bogus_outline(
    nodes: List[OutlineNode],
    total_pages: int,
) -> Optional[str]:
    """Return a human-readable reason if the chosen outline level is bogus (Trap 3), else None."""
    if not nodes:
        return "Outline has no entries."

    valid = [n for n in nodes if n.page is not None]
    distinct_pages = {n.page for n in valid if n.page is not None}

    # Check raw density even when pypdf couldn't resolve destinations (e.g. CA-Jan2014v10.pdf 583/584p).
    if total_pages >= 10 and (
        len(nodes) >= 0.65 * total_pages or len(distinct_pages) >= 0.65 * total_pages
    ):
        return (
            f"Bogus page-level outline detected ({len(nodes)} entries / "
            f"{len(distinct_pages)} distinct pages in {total_pages}-page PDF)."
        )

    if not valid:
        return f"Outline has {len(nodes)} entries but none resolve to valid PDF pages."

    # Check generic "Page N" / "download_N" / numeric-only bookmark titles.
    bogus_title_hits = sum(
        1 for n in valid if not n.title or _BOGUS_PAGE_TITLE_RE.match(n.title)
    )
    if len(valid) >= 4 and (bogus_title_hits / len(valid)) >= 0.75:
        return (
            f"Bogus outline titles detected ({bogus_title_hits}/{len(valid)} "
            f"are generic page/numeric stubs)."
        )

    # Check severely broken destination-collision outlines (e.g. >55% of bookmarks pointing to 1 page).
    if len(valid) >= 8:
        counts: dict[int, int] = {}
        for n in valid:
            assert n.page is not None
            counts[n.page] = counts.get(n.page, 0) + 1
        max_freq = max(counts.values())
        if (max_freq / len(valid)) >= 0.55:
            return (
                f"Corrupted outline destinations ({max_freq}/{len(valid)} entries "
                f"collide on the same page)."
            )

    return None


def analyze_pdf_outline(reader: PdfReader) -> OutlineAnalysis:
    """Analyze, normalize, promote, deduplicate, and validate a PDF's outline tree."""
    total = len(reader.pages)
    if total == 0:
        return OutlineAnalysis(entries=[], method="none")

    try:
        outline: Any = reader.outline
    except Exception:
        return OutlineAnalysis(entries=[], method="none")

    if not outline:
        return OutlineAnalysis(entries=[], method="none")

    l0_nodes = _build_outline_tree(reader, outline, total, depth=0)
    if not l0_nodes:
        return OutlineAnalysis(entries=[], method="none")

    selected_nodes, method, warnings = _select_outline_level(l0_nodes)

    bogus_reason = _detect_bogus_outline(selected_nodes, total)
    if bogus_reason is not None:
        return OutlineAnalysis(
            entries=[],
            method="bogus",
            warnings=warnings + [bogus_reason],
            bogus_reason=bogus_reason,
        )

    raw_entries: List[Tuple[int, str, str]] = []
    for idx, node in enumerate(selected_nodes):
        if node.page is None:
            continue
        title = node.title or f"Chapter_{idx + 1}"
        raw_entries.append((node.page, title, node.raw_title))

    if not raw_entries:
        return OutlineAnalysis(entries=[], method="none", warnings=warnings)

    # Sort by start page (stable sort preserves outline order on ties).
    raw_entries.sort(key=lambda item: item[0])

    # Deduplicate entries pointing to the exact same start page, keeping the cleaner/more substantive title.
    _front_wrapper_titles = frozenset(
        {
            "cover",
            "front cover",
            "title",
            "title page",
            "half title",
            "half-title",
            "front matter",
            "front_matter",
        }
    )
    deduped: List[Tuple[int, str, str]] = []
    for page_num, title, raw_title in raw_entries:
        if not deduped or deduped[-1][0] != page_num:
            deduped.append((page_num, title, raw_title))
        else:
            prev_page, prev_title, prev_raw = deduped[-1]
            # If same page and duplicate stub, pick cleaner title.
            if _are_duplicate_stub_pair((prev_page, prev_title, prev_raw), (page_num, title, raw_title)):
                better = _choose_merged_title(prev_title, prev_raw, title, raw_title)
                deduped[-1] = (prev_page, better, better)
            else:
                # Prefer a substantive chapter/appendix title over a generic Cover/wrapper bookmark on the same page.
                prev_is_wrapper = (
                    prev_title.strip().lower() in _front_wrapper_titles
                    or bool(_OPAQUE_WRAPPER_RE.match(prev_title))
                )
                curr_is_wrapper = (
                    title.strip().lower() in _front_wrapper_titles
                    or bool(_OPAQUE_WRAPPER_RE.match(title))
                )
                if prev_is_wrapper and not curr_is_wrapper:
                    deduped[-1] = (page_num, title, raw_title)

    # Trap 1: Merge adjacent 1-2 page duplicate chapter title stubs.
    cleaned_entries, merged_stubs = _merge_duplicate_stubs(deduped)
    if merged_stubs:
        warnings.append(f"Merged {merged_stubs} duplicate 1-2 page chapter title stub(s).")

    chapters: List[Tuple[str, int, int]] = []
    if cleaned_entries[0][0] > 0:
        chapters.append(("Front_Matter", 0, cleaned_entries[0][0]))

    for idx, (start_page, title, _raw) in enumerate(cleaned_entries):
        end_page = cleaned_entries[idx + 1][0] if idx + 1 < len(cleaned_entries) else total
        if end_page > start_page:
            chapters.append((title, start_page, end_page))

    return OutlineAnalysis(
        entries=chapters,
        method=method,
        warnings=warnings,
        merged_stubs=merged_stubs,
    )


def open_pdf(pdf_path: Path, password: Optional[str] = None) -> PdfReader:
    """Open a PDF with pypdf and fail clearly if it is encrypted and locked."""
    p = nfc_path(pdf_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"PDF file not found: {p}")
    reader = PdfReader(str(p))
    if reader.is_encrypted:
        tried = False
        dep_error: Optional[Exception] = None
        for candidate in ([password] if password is not None else []) + [""]:
            try:
                res = reader.decrypt(candidate)
                if res:
                    tried = True
                    break
            except Exception as exc:
                if type(exc).__name__ == "DependencyError" or "cryptography" in str(exc).lower():
                    dep_error = exc
                    break
                continue
        if dep_error is not None:
            raise EncryptedPdfError(
                f"PDF uses AES encryption and requires the 'cryptography' package "
                f"(install with 'pip install cryptography'): {p.name}"
            ) from dep_error
        if not tried:
            raise EncryptedPdfError(
                f"PDF is encrypted and requires a password: {p.name}"
            )
    return reader


def get_pdf_page_count(input_path: Path, password: Optional[str] = None) -> int:
    """Return the total page count of a PDF (validating encryption)."""
    reader = open_pdf(input_path, password=password)
    return len(reader.pages)


def parse_page_ranges(spec: str, total_pages: int) -> List[int]:
    """Parse a 1-based page range spec (e.g. ``'1-10,15,20-'``) into 0-based page indices."""
    if total_pages < 1:
        raise InvalidPageRangeError("PDF contains 0 pages.")
    raw = (spec or "").strip()
    if not raw:
        raise InvalidPageRangeError("Page range specification cannot be empty.")

    indices: List[int] = []
    seen: set[int] = set()

    for token in raw.split(","):
        part = token.strip()
        if not part:
            raise InvalidPageRangeError(f"Empty segment in page spec: {spec!r}")
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2:
                raise InvalidPageRangeError(f"Invalid range token {part!r} in {spec!r}")
            left, right = pieces[0].strip(), pieces[1].strip()
            try:
                start = int(left) if left else 1
                end = int(right) if right else total_pages
            except ValueError as exc:
                raise InvalidPageRangeError(
                    f"Non-integer page number in token {part!r}"
                ) from exc
            if start < 1 or end < 1 or start > end or end > total_pages:
                raise InvalidPageRangeError(
                    f"Page range {start}-{end} is out of bounds for {total_pages}-page PDF."
                )
            for page_1based in range(start, end + 1):
                idx = page_1based - 1
                if idx not in seen:
                    seen.add(idx)
                    indices.append(idx)
        else:
            try:
                page_1based = int(part)
            except ValueError as exc:
                raise InvalidPageRangeError(
                    f"Non-integer page number {part!r} in {spec!r}"
                ) from exc
            if page_1based < 1 or page_1based > total_pages:
                raise InvalidPageRangeError(
                    f"Page {page_1based} is out of bounds for {total_pages}-page PDF."
                )
            idx = page_1based - 1
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)

    if not indices:
        raise InvalidPageRangeError(f"Page range {spec!r} matched no pages.")
    return indices


def slice_pdf(
    input_path: Path,
    page_spec: str,
    output_path: Path,
    password: Optional[str] = None,
) -> Tuple[Path, int]:
    """Extract a 1-based page range from ``input_path`` into a single PDF file."""
    reader = open_pdf(input_path, password=password)
    total = len(reader.pages)
    selected = parse_page_ranges(page_spec, total)

    writer = PdfWriter()
    for idx in selected:
        writer.add_page(reader.pages[idx])

    out = nfc_path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        writer.write(f)
    return out, len(selected)


def get_pdf_chapters(
    input_path: Path,
    password: Optional[str] = None,
) -> List[Tuple[str, int, int]]:
    """Extract cleaned PDF outline chapters as ``(title, start_0based, end_exclusive)``.

    Applies smart normalization (CR/LF/control-char stripping, Trap 1 duplicate
    1-2 page stub merging, Trap 2 L1 promotion & Part expansion, and Trap 3
    bogus page-level outline rejection). Returns ``[]`` if no usable outline exists.
    """
    reader = open_pdf(input_path, password=password)
    analysis = analyze_pdf_outline(reader)
    return analysis.entries


def split_pdf_by_chapters(
    input_path: Path,
    out_dir: Path,
    password: Optional[str] = None,
    *,
    _reader: Optional[PdfReader] = None,
) -> Tuple[List[Path], int]:
    """Split a PDF by its top-level outline bookmarks. Returns ``([], total)`` if no outline."""
    reader = _reader if _reader is not None else open_pdf(input_path, password=password)
    total = len(reader.pages)
    chapters = analyze_pdf_outline(reader).entries
    if not chapters:
        return [], total

    dest = nfc_path(out_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    raw_stem = _sanitize_slug(nfc_str(Path(input_path).stem), max_len=60)
    idx_width = max(2, len(str(len(chapters))))

    parts: List[Path] = []
    for idx, (title, start_p, end_p) in enumerate(chapters, start=1):
        writer = PdfWriter()
        for p in range(start_p, end_p):
            writer.add_page(reader.pages[p])
        slug = _sanitize_slug(title, max_len=50)
        filename = f"{raw_stem}_ch_{idx:0{idx_width}d}_{slug}.pdf"
        out_path = dest / filename
        # Keep filename comfortably within Windows MAX_PATH if destination path is deep.
        if len(str(out_path)) > 240:
            short_stem = raw_stem[:24].rstrip("._ ") or "book"
            short_slug = slug[:24].rstrip("._ ") or "section"
            out_path = dest / f"{short_stem}_ch_{idx:0{idx_width}d}_{short_slug}.pdf"
        with open(out_path, "wb") as f:
            writer.write(f)
        parts.append(out_path)
    return parts, total


def split_pdf(
    input_path: Path,
    pages_per_split: int = 100,
    out_dir: Optional[Path] = None,
    pages: Optional[str] = None,
    by_chapters: bool = False,
    password: Optional[str] = None,
) -> Tuple[List[Path], int]:
    """Split a PDF by fixed page count, optional ``--pages`` range, or ``--by-chapters`` outline.

    Returns ``(list_of_part_paths, total_selected_pages)``.
    """
    if pages_per_split < 1:
        raise ValueError("pages_per_split must be >= 1.")

    in_path = nfc_path(input_path).expanduser()
    dest = (
        nfc_path(out_dir).expanduser()
        if out_dir is not None
        else in_path.parent / f"{in_path.stem}_splits"
    )
    reader = open_pdf(in_path, password=password)
    total = len(reader.pages)
    if total == 0:
        raise ValueError(f"PDF has 0 pages: {in_path}")

    if by_chapters and not pages:
        chapter_parts, ch_total = split_pdf_by_chapters(
            in_path, dest, password=password, _reader=reader
        )
        if chapter_parts:
            return chapter_parts, ch_total
        log_warn(
            f"PDF '{in_path.name}' has no outline bookmarks; falling back to "
            f"{pages_per_split} pages/split."
        )

    if pages:
        page_indices = parse_page_ranges(pages, total)
    else:
        page_indices = list(range(total))

    dest.mkdir(parents=True, exist_ok=True)
    stem = nfc_str(in_path.stem)
    parts: List[Path] = []

    for part_idx, offset in enumerate(range(0, len(page_indices), pages_per_split), start=1):
        chunk = page_indices[offset : offset + pages_per_split]
        writer = PdfWriter()
        for p_idx in chunk:
            writer.add_page(reader.pages[p_idx])
        out_path = dest / f"{stem}_part_{part_idx:03d}.pdf"
        with open(out_path, "wb") as f:
            writer.write(f)
        parts.append(out_path)

    return parts, len(page_indices)


def merge_pdf(
    inputs: List[Path],
    output: Path,
    password: Optional[str] = None,
) -> int:
    """Merge multiple PDF files in order into ``output``. Returns total page count."""
    if not inputs:
        raise ValueError("At least one input PDF is required for merge_pdf().")

    writer = PdfWriter()
    total = 0
    for item in inputs:
        reader = open_pdf(Path(item), password=password)
        for page in reader.pages:
            writer.add_page(page)
            total += 1

    out = nfc_path(output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        writer.write(f)
    return total


def crop_pdf_region(
    pdf_path: Path,
    page_1based: int,
    bbox: Tuple[float, float, float, float],
    output_path: Path,
    *,
    dpi: int = 250,
    normalized: bool = False,
) -> Path:
    """Render a 1-based PDF page via ``pypdfium2`` and crop a region to WebP/PNG/JPEG via Pillow.

    Coordinate modes for ``bbox = (x0, y0, x1, y1)`` (top-left origin):
    - ``normalized=True``: accepts either ``[0..1]`` fractional coordinates or MinerU
      ``[0..1000]`` normalized coordinates (auto-detected when any coordinate exceeds ``1.0``).
    - ``normalized=False``: auto-detects ``[0..1]`` fractional coordinates when all values
      lie in ``[0, 1]``; otherwise treats ``bbox`` as pixel coordinates on the rendered page.
    """
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "pypdfium2 is required for crop-pdf. Install with: uv sync --extra crop"
        ) from exc

    in_path = nfc_path(pdf_path).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {in_path}")
    if dpi <= 0:
        raise ValueError(f"dpi must be > 0, got {dpi!r}")
    if page_1based < 1:
        raise InvalidPageRangeError(f"page_1based must be >= 1, got {page_1based!r}")
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain 4 coordinates (x0, y0, x1, y1), got {bbox!r}")

    x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid bbox (require x1 > x0 and y1 > y0): {bbox!r}")

    doc = pdfium.PdfDocument(str(in_path))
    try:
        total_pages = len(doc)
        if page_1based > total_pages:
            raise InvalidPageRangeError(
                f"Page {page_1based} is out of bounds for {total_pages}-page PDF."
            )
        page = doc[page_1based - 1]
        try:
            scale = float(dpi) / 72.0
            bitmap = page.render(scale=scale)
            try:
                pil_img = bitmap.to_pil()
            finally:
                close_bmp = getattr(bitmap, "close", None)
                if callable(close_bmp):
                    close_bmp()
        finally:
            close_page = getattr(page, "close", None)
            if callable(close_page):
                close_page()
    finally:
        close_doc = getattr(doc, "close", None)
        if callable(close_doc):
            close_doc()

    img_w, img_h = pil_img.size
    if img_w <= 0 or img_h <= 0:
        raise RuntimeError(f"Rendered page {page_1based} has invalid dimensions: {img_w}x{img_h}")

    if normalized:
        if x0 < 0.0 or y0 < 0.0:
            raise ValueError(f"Normalized bbox coordinates must be >= 0: {bbox!r}")
        if x1 <= 1.0 and y1 <= 1.0:
            px0, py0, px1, py1 = x0 * img_w, y0 * img_h, x1 * img_w, y1 * img_h
        elif x1 <= 1000.0 and y1 <= 1000.0:
            px0 = (x0 / 1000.0) * img_w
            py0 = (y0 / 1000.0) * img_h
            px1 = (x1 / 1000.0) * img_w
            py1 = (y1 / 1000.0) * img_h
        else:
            raise ValueError(
                f"Normalized bbox coordinates must lie in [0, 1] or [0, 1000], got {bbox!r}"
            )
    else:
        if 0.0 <= x0 and 0.0 <= y0 and x1 <= 1.0 and y1 <= 1.0:
            px0, py0, px1, py1 = x0 * img_w, y0 * img_h, x1 * img_w, y1 * img_h
        else:
            px0, py0, px1, py1 = x0, y0, x1, y1

    if px1 <= 0.0 or py1 <= 0.0 or px0 >= img_w or py0 >= img_h:
        raise ValueError(
            f"Crop bbox {bbox!r} falls outside rendered page bounds ({img_w}x{img_h})."
        )

    left = max(0, int(round(px0)))
    top = max(0, int(round(py0)))
    right = min(img_w, int(round(px1)))
    bottom = min(img_h, int(round(py1)))
    if right <= left or bottom <= top:
        raise ValueError(
            f"Crop bbox {bbox!r} collapsed to an empty region ({left}, {top}, {right}, {bottom})."
        )

    cropped = pil_img.crop((left, top, right, bottom))
    out = nfc_path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    save_kwargs: dict[str, Any] = {}
    if ext == ".webp":
        save_kwargs = {"format": "WEBP", "quality": 92, "method": 4}
    elif ext in (".jpg", ".jpeg"):
        if cropped.mode in ("RGBA", "LA", "P"):
            cropped = cropped.convert("RGB")
        save_kwargs = {"format": "JPEG", "quality": 95}
    elif ext == ".png" or not ext:
        save_kwargs = {"format": "PNG", "optimize": True}
    cropped.save(out, **save_kwargs)
    return out


__all__ = [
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
    "crop_pdf_region",
]
