"""Unit tests for Stage 1 smart book chapter detection, manifest planning, and splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from mineru_md.extract.book import (
    BookManifest,
    ChapterSpec,
    plan_book_chapters,
    split_book_from_manifest,
)
from mineru_md.extract.pdf_ops import (
    clean_bookmark_title,
    get_pdf_chapters,
    get_pdf_page_count,
)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_text_pdf(
    dest: Path,
    page_texts: List[str],
    *,
    title: Optional[str] = None,
    author: Optional[str] = None,
    password: Optional[str] = None,
) -> Path:
    """Create a real PDF with extractable Helvetica text on each page (pure pypdf)."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for text in page_texts:
        page = writer.add_blank_page(width=595, height=842)
        resources = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
            }
        )
        page[NameObject("/Resources")] = resources

        lines = text.splitlines() or [""]
        ops = ["BT", "/F1 11 Tf", "50 780 Td", "14 TL"]
        for idx, line in enumerate(lines):
            # Keep ASCII-safe for Type1 Helvetica stream
            safe = _pdf_escape(line.encode("latin-1", errors="replace").decode("latin-1"))
            if idx == 0:
                ops.append(f"({safe}) Tj")
            else:
                ops.append(f"T* ({safe}) Tj")
        ops.append("ET")

        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref

    meta: Dict[str, str] = {}
    if title is not None:
        meta["/Title"] = title
    if author is not None:
        meta["/Author"] = author
    if meta:
        writer.add_metadata(meta)
    if password:
        writer.encrypt(password)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        writer.write(f)
    return dest


# --------------------------------------------------------------------------- #
# Trap 1: Bookmark Control Chars & Duplicate 1-2 Page Chapter Stubs
# --------------------------------------------------------------------------- #
def test_trap1_merges_duplicate_stubs_and_cleans_control_chars(tmp_path: Path) -> None:
    writer = PdfWriter()
    for _ in range(100):
        writer.add_blank_page(width=595, height=842)

    outlines = [
        ("Front Cover", 0),
        ("Copyright Page", 2),
        ("Contents", 3),
        ("Preface", 6),
        ("1 From Zero to One\x00\x00\x00", 10),
        ("2 Combinational Logic Design", 22),
        ("9 Embedded I/O Systems", 40),
        ("e9 Embedded I/O Systems", 41),  # 1-page Trap 1 stub!
        ("Appendix A Digital System Implementation", 60),
        ("eA Digital System Implementation", 61),  # 1-page Trap 1 stub!
        ("Appendix B RISC-V Instruction Set Summary", 75),  # legitimate 1-page appendix
        ("Appendix C C Programming", 76),
        ("eC\rC Programming", 77),  # CR control char + 1-page Trap 1 stub!
        ("Further Reading", 90),
        ("Index", 92),
    ]
    for title, pg in outlines:
        writer.add_outline_item(title=title, page_number=pg)
    writer.add_metadata(
        {
            "/Title": "Digital Design and Computer Architecture: RISC-V Edition",
            "/Author": "Sarah Harris & David Harris",
        }
    )
    pdf_path = tmp_path / "harris_riscv_mock.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    # Verify clean_bookmark_title handles CR, LF, NUL
    assert clean_bookmark_title("eC\rC Programming\x00\x00") == "eC C Programming"

    # Verify upgraded get_pdf_chapters() merges all 3 Trap 1 stubs & preserves signature
    legacy = get_pdf_chapters(pdf_path)
    legacy_titles = [t for t, _, _ in legacy]
    assert "9 Embedded I/O Systems" in legacy_titles
    assert "e9 Embedded I/O Systems" not in legacy_titles
    assert "Appendix A Digital System Implementation" in legacy_titles
    assert "eA Digital System Implementation" not in legacy_titles
    assert "Appendix B RISC-V Instruction Set Summary" in legacy_titles
    assert "Appendix C C Programming" in legacy_titles
    assert all("\r" not in t and "\x00" not in t for t in legacy_titles)

    # Verify plan_book_chapters()
    manifest = plan_book_chapters(pdf_path)
    assert manifest.detection_method == "outline"
    assert manifest.book_title == "Digital Design and Computer Architecture: RISC-V Edition"
    assert manifest.authors == ["Sarah Harris", "David Harris"]
    assert manifest.total_pages == 100
    assert any("Merged 3 duplicate" in w for w in manifest.warnings)

    chapters = [c for c in manifest.chapters if c.kind == "chapter"]
    appendices = [c for c in manifest.chapters if c.kind == "appendix"]
    front = [c for c in manifest.chapters if c.kind == "front_matter"]
    back = [c for c in manifest.chapters if c.kind == "back_matter"]

    assert len(front) == 1
    assert (front[0].start_page_1based, front[0].end_page_1based) == (1, 10)

    assert [(c.number, c.title, c.start_page_1based, c.end_page_1based) for c in chapters] == [
        ("1", "From Zero to One", 11, 22),
        ("2", "Combinational Logic Design", 23, 40),
        ("9", "Embedded I/O Systems", 41, 60),
    ]
    assert [(a.number, a.title, a.start_page_1based, a.end_page_1based) for a in appendices] == [
        ("A", "Digital System Implementation", 61, 75),
        ("B", "RISC-V Instruction Set Summary", 76, 76),
        ("C", "C Programming", 77, 90),
    ]
    assert [(b.title, b.start_page_1based, b.end_page_1based) for b in back] == [
        ("Further Reading", 91, 92),
        ("Index", 93, 100),
    ]


def test_trap1_bare_stub_plus_rich_estub_combines_clean_title(tmp_path: Path) -> None:
    writer = PdfWriter()
    for _ in range(40):
        writer.add_blank_page(width=595, height=842)
    writer.add_outline_item(title="1 Intro", page_number=2)
    writer.add_outline_item(title="9", page_number=15)
    writer.add_outline_item(title="e9 Embedded Systems", page_number=16)
    writer.add_outline_item(title="Appendix A", page_number=28)
    writer.add_outline_item(title="eA", page_number=29)
    pdf_path = tmp_path / "bare_stubs.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    manifest = plan_book_chapters(pdf_path)
    ch9 = [c for c in manifest.chapters if c.kind == "chapter" and c.number == "9"]
    app_a = [c for c in manifest.chapters if c.kind == "appendix" and c.number == "A"]
    assert len(ch9) == 1
    assert ch9[0].title == "Embedded Systems"
    assert (ch9[0].start_page_1based, ch9[0].end_page_1based) == (16, 28)
    assert len(app_a) == 1
    assert (app_a[0].start_page_1based, app_a[0].end_page_1based) == (29, 40)


# --------------------------------------------------------------------------- #
# Trap 2: L1 Promotion (Shallow L0) & Selective Part Wrapper Expansion
# --------------------------------------------------------------------------- #
def test_trap2_promotes_l1_when_l0_is_shallow_wrapper(tmp_path: Path) -> None:
    writer = PdfWriter()
    for _ in range(120):
        writer.add_blank_page(width=595, height=842)

    cover = writer.add_outline_item(title="Cover", page_number=0)
    writer.add_outline_item(title="Preface", page_number=3, parent=cover)
    writer.add_outline_item(title="Contents", page_number=6, parent=cover)
    writer.add_outline_item(title="Introduction", page_number=10, parent=cover)
    writer.add_outline_item(title="Combinational Logic", page_number=25, parent=cover)
    writer.add_outline_item(title="Sequential Circuits", page_number=45, parent=cover)
    writer.add_outline_item(title="Memory Systems", page_number=65, parent=cover)
    writer.add_outline_item(title="Processor Design", page_number=85, parent=cover)
    writer.add_outline_item(title="Appendix A", page_number=105, parent=cover)
    writer.add_outline_item(title="Index", page_number=115, parent=cover)
    writer.add_outline_item(title="by Author", page_number=0)

    pdf_path = tmp_path / "l1_nested.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    legacy = get_pdf_chapters(pdf_path)
    assert len(legacy) == 10  # Front_Matter + 9 L1 entries

    manifest = plan_book_chapters(pdf_path)
    assert manifest.detection_method == "outline_l1"
    chapters = [c for c in manifest.chapters if c.kind == "chapter"]
    assert [c.number for c in chapters] == ["1", "2", "3", "4", "5"]
    assert chapters[0].title == "Introduction"
    assert chapters[0].start_page_1based == 11
    assert [a.number for a in manifest.chapters if a.kind == "appendix"] == ["A"]


def test_trap2_expands_part_wrappers_into_l1_chapters(tmp_path: Path) -> None:
    writer = PdfWriter()
    for _ in range(100):
        writer.add_blank_page(width=595, height=842)

    writer.add_outline_item(title="Cover", page_number=0)
    writer.add_outline_item(title="Chapter 0 Reader's Guide", page_number=5)
    p1 = writer.add_outline_item(title="PART ONE OVERVIEW", page_number=10)
    writer.add_outline_item(title="Chapter 1 Introduction", page_number=11, parent=p1)
    writer.add_outline_item(title="Chapter 2 Performance", page_number=30, parent=p1)
    p2 = writer.add_outline_item(title="Part II: CPU Design", page_number=50)
    writer.add_outline_item(title="Chapter 3 Datapath", page_number=51, parent=p2)
    writer.add_outline_item(title="Chapter 4 Pipelining", page_number=72, parent=p2)
    writer.add_outline_item(title="Appendix A Instruction Set", page_number=90)
    writer.add_outline_item(title="Index", page_number=96)

    pdf_path = tmp_path / "part_wrappers.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    manifest = plan_book_chapters(pdf_path)
    assert manifest.detection_method == "outline_l1"
    chapters = [c for c in manifest.chapters if c.kind == "chapter"]
    assert [c.number for c in chapters] == ["0", "1", "2", "3", "4"]
    assert chapters[0].slug == "ch00_readers_guide"
    assert chapters[1].title == "Introduction"
    assert chapters[4].title == "Pipelining"


def test_trap2_promotes_l1_over_opaque_isbn_l0_wrappers(tmp_path: Path) -> None:
    writer = PdfWriter()
    for _ in range(90):
        writer.add_blank_page(width=595, height=842)
    for idx, (pg, ch_title) in enumerate(
        [
            (5, "1 Memory-Mapped I/O"),
            (20, "2 Interrupts"),
            (38, "3 Direct Memory Access"),
            (54, "4 Main Memory"),
            (70, "5 Caches"),
        ],
        start=1,
    ):
        parent = writer.add_outline_item(title=f"978-3-031-58075-8_{idx}", page_number=pg)
        writer.add_outline_item(title=ch_title, page_number=pg, parent=parent)
    pdf_path = tmp_path / "springer_isbn.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    manifest = plan_book_chapters(pdf_path)
    assert manifest.detection_method == "outline_l1"
    chapters = [c for c in manifest.chapters if c.kind == "chapter"]
    assert [(c.number, c.title) for c in chapters] == [
        ("1", "Memory-Mapped I/O"),
        ("2", "Interrupts"),
        ("3", "Direct Memory Access"),
        ("4", "Main Memory"),
        ("5", "Caches"),
    ]


# --------------------------------------------------------------------------- #
# Trap 3: Bogus Page-Level Outlines Rejected
# --------------------------------------------------------------------------- #
def test_trap3_rejects_one_page_per_bookmark_outline(tmp_path: Path) -> None:
    writer = PdfWriter()
    for i in range(30):
        writer.add_blank_page(width=595, height=842)
        writer.add_outline_item(title=f"download_{i + 1}", page_number=i)
    pdf_path = tmp_path / "bogus_pages.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    assert get_pdf_chapters(pdf_path) == []

    manifest = plan_book_chapters(pdf_path, fallback_pages_per_split=12)
    assert manifest.detection_method == "fixed_chunks"
    assert any("Bogus page-level outline" in w for w in manifest.warnings)
    assert [(c.start_page_1based, c.end_page_1based) for c in manifest.chapters] == [
        (1, 12),
        (13, 24),
        (25, 30),
    ]


def test_trap3_rejects_numeric_page_stub_titles(tmp_path: Path) -> None:
    writer = PdfWriter()
    for _ in range(30):
        writer.add_blank_page(width=595, height=842)
    for i in range(6):
        writer.add_outline_item(title=f"Page {i * 5 + 1}", page_number=i * 5)
    pdf_path = tmp_path / "bogus_titles.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    assert get_pdf_chapters(pdf_path) == []
    manifest = plan_book_chapters(pdf_path, fallback_pages_per_split=15)
    assert manifest.detection_method == "fixed_chunks"
    assert any("Bogus outline titles" in w for w in manifest.warnings)


def test_trap3_rejects_corrupted_colliding_outline_destinations(tmp_path: Path) -> None:
    writer = PdfWriter()
    for _ in range(40):
        writer.add_blank_page(width=595, height=842)
    # 7 out of 10 bookmarks point to the exact same page 5 (corrupted export)
    for idx in range(7):
        writer.add_outline_item(title=f"Chapter {idx + 1}", page_number=5)
    writer.add_outline_item(title="Chapter 8", page_number=20)
    writer.add_outline_item(title="Chapter 9", page_number=30)
    writer.add_outline_item(title="Index", page_number=38)
    pdf_path = tmp_path / "colliding_outline.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    assert get_pdf_chapters(pdf_path) == []
    manifest = plan_book_chapters(pdf_path, fallback_pages_per_split=20)
    assert manifest.detection_method == "fixed_chunks"
    assert any("Corrupted outline destinations" in w for w in manifest.warnings)


# --------------------------------------------------------------------------- #
# Trap 4: Tier 2a Deterministic Text-Layer TOC + Offset Alignment
# --------------------------------------------------------------------------- #
def test_trap4_tier2a_text_toc_and_auto_offset_alignment(tmp_path: Path) -> None:
    # 25-page book with NO outline:
    # Pages 1-2: Cover / Preface
    # Page 3: Table of Contents (book pages 1, 7, 13, 18)
    # Page 4-5: More front matter -> pdf_offset = +5 (Book p.1 == PDF p.6)
    pages = [""] * 25
    pages[0] = "MY COMPUTER ARCHITECTURE TEXTBOOK\nBy Jane Doe"
    pages[1] = "Preface\nWelcome to this textbook."
    pages[2] = "\n".join(
        [
            "Table of Contents",
            "Chapter 1: Digital Abstraction ........... 1",
            "1.1 Bits and Gates ....................... 2",
            "Chapter 2: Combinational Circuits ........ 7",
            "2.1 Boolean Algebra ...................... 8",
            "Chapter 3: Sequential Logic .............. 13",
            "Appendix A: Verilog Reference ............ 18",
            "Index .................................... 20",
        ]
    )
    pages[5] = "Chapter 1\nDigital Abstraction\n1.1 Bits and Gates\nModern computers use binary."
    pages[11] = "Chapter 2\nCombinational Circuits\n2.1 Boolean Algebra\nLogic gates combine."
    pages[17] = "Chapter 3\nSequential Logic\nFlip-flops store state."
    pages[22] = "Appendix A\nVerilog Reference\nmodule top();"
    pages[24] = "Index\nALU, 5\nCMOS, 2"

    pdf_path = _make_text_pdf(
        tmp_path / "toc_only.pdf",
        pages,
        title="My Computer Architecture Textbook",
        author="Jane Doe",
    )

    manifest = plan_book_chapters(pdf_path)
    assert manifest.detection_method == "toc_text"
    assert any("pdf_offset=+5" in w for w in manifest.warnings)

    summary = [
        (c.kind, c.number, c.title, c.start_page_1based, c.end_page_1based)
        for c in manifest.chapters
    ]
    assert summary == [
        ("front_matter", None, "Front Matter", 1, 5),
        ("chapter", "1", "Digital Abstraction", 6, 11),
        ("chapter", "2", "Combinational Circuits", 12, 17),
        ("chapter", "3", "Sequential Logic", 18, 22),
        ("appendix", "A", "Verilog Reference", 23, 24),
        ("back_matter", None, "Index", 25, 25),
    ]


# --------------------------------------------------------------------------- #
# Trap 4: Tier 2b Optional LLM TOC Fallback
# --------------------------------------------------------------------------- #
def test_trap4_tier2b_llm_toc_fallback_aligns_and_validates(tmp_path: Path) -> None:
    # Freeform TOC without dot-leaders/numbers parseable by Tier 2a, handled by LLM client.
    pages = [""] * 24
    pages[0] = "RISC-V Architecture Notes"
    pages[1] = "Overview of contents:\nUnit One (starts p1): ISA Basics\nUnit Two (starts p8): Pipeline\nUnit Three (starts p15): Memory"
    pages[4] = "Chapter 1 ISA Basics\nRegisters and instructions."
    pages[11] = "Chapter 2 Pipeline\nFive-stage pipeline hazards."
    pages[18] = "Chapter 3 Memory\nCache hierarchy and virtual memory."

    pdf_path = _make_text_pdf(tmp_path / "llm_toc.pdf", pages)

    captured: List[Tuple[str, str]] = []

    class FakeLLMClient:
        def chat(self, system: str, user: str, *, temperature: float = 0.0) -> str:
            captured.append((system, user))
            payload = [
                {"kind": "chapter", "number": "1", "title": "ISA Basics", "book_page": 1},
                {"kind": "chapter", "number": "2", "title": "Pipeline", "book_page": 8},
                {"kind": "chapter", "number": "3", "title": "Memory", "book_page": 15},
            ]
            return f"```json\n{json.dumps(payload)}\n```"

    manifest = plan_book_chapters(pdf_path, llm_client=FakeLLMClient())
    assert len(captured) == 1
    assert manifest.detection_method == "llm_toc"
    assert [(c.kind, c.number, c.start_page_1based, c.end_page_1based) for c in manifest.chapters] == [
        ("front_matter", None, 1, 4),
        ("chapter", "1", 5, 11),
        ("chapter", "2", 12, 18),
        ("chapter", "3", 19, 24),
    ]


def test_trap4_tier2b_invalid_llm_output_falls_back_to_fixed_chunks(tmp_path: Path) -> None:
    pages = ["Cover", "Random text"] + ["Body"] * 18
    pdf_path = _make_text_pdf(tmp_path / "bad_llm.pdf", pages)

    class BrokenLLMClient:
        def chat(self, system: str, user: str, **kwargs) -> str:
            return "not valid json at all"

    manifest = plan_book_chapters(
        pdf_path, llm_client=BrokenLLMClient(), fallback_pages_per_split=8
    )
    assert manifest.detection_method == "fixed_chunks"
    assert any("LLM TOC parsing failed" in w for w in manifest.warnings)
    assert len(manifest.chapters) == 3
    assert [c.page_count for c in manifest.chapters] == [8, 8, 4]


# --------------------------------------------------------------------------- #
# Manifest Serialization, Filtering & Splitting
# --------------------------------------------------------------------------- #
def test_manifest_save_load_filter_and_split(tmp_path: Path) -> None:
    pages = [f"Page {i + 1}" for i in range(20)]
    pdf_path = _make_text_pdf(tmp_path / "sample_book.pdf", pages, password="pw123")

    chapters = [
        ChapterSpec(1, "front_matter", None, "Front Matter", 1, 2, 2, "00_front_matter", "00_front_matter.pdf", "00_front_matter.md", "00_front_matter.html"),
        ChapterSpec(2, "chapter", "1", "Giới thiệu", 3, 6, 4, "ch01_gioi_thieu", "ch01_gioi_thieu.pdf", "ch01_gioi_thieu.md", "ch01_gioi_thieu.html"),
        ChapterSpec(3, "chapter", "2", "Mạch tổ hợp", 7, 10, 4, "ch02_mach_to_hop", "ch02_mach_to_hop.pdf", "ch02_mach_to_hop.md", "ch02_mach_to_hop.html"),
        ChapterSpec(4, "chapter", "3", "Mạch tuần tự", 11, 14, 4, "ch03_mach_tuan_tu", "ch03_mach_tuan_tu.pdf", "ch03_mach_tuan_tu.md", "ch03_mach_tuan_tu.html"),
        ChapterSpec(5, "appendix", "A", "Phụ lục A", 15, 17, 3, "appA_phu_luc_a", "appA_phu_luc_a.pdf", "appA_phu_luc_a.md", "appA_phu_luc_a.html"),
        ChapterSpec(6, "appendix", "B", "Phụ lục B", 18, 18, 1, "appB_phu_luc_b", "appB_phu_luc_b.pdf", "appB_phu_luc_b.md", "appB_phu_luc_b.html"),
        ChapterSpec(7, "back_matter", None, "Index", 19, 20, 2, "back_index", "back_index.pdf", "back_index.md", "back_index.html"),
    ]
    manifest = BookManifest(
        pdf_path=pdf_path,
        book_title="Kiến trúc máy tính",
        authors=["Tác giả A"],
        total_pages=20,
        detection_method="outline",
        chapters=chapters,
        warnings=["test warning"],
    )

    # Save & Load round-trip
    manifest_path = tmp_path / "manifests" / "book_manifest.json"
    saved = manifest.save(manifest_path)
    assert saved.is_file()
    loaded = BookManifest.load(saved)
    assert loaded.to_dict() == manifest.to_dict()

    # Filter expressions
    assert [c.slug for c in loaded.filter_chapters()] == [
        "ch01_gioi_thieu",
        "ch02_mach_to_hop",
        "ch03_mach_tuan_tu",
        "appA_phu_luc_a",
        "appB_phu_luc_b",
    ]
    assert [c.slug for c in loaded.filter_chapters("all", include_appendix=False)] == [
        "ch01_gioi_thieu",
        "ch02_mach_to_hop",
        "ch03_mach_tuan_tu",
    ]
    assert [c.slug for c in loaded.filter_chapters("1")] == ["ch01_gioi_thieu"]
    assert [c.slug for c in loaded.filter_chapters("1-2")] == [
        "ch01_gioi_thieu",
        "ch02_mach_to_hop",
    ]
    assert [c.slug for c in loaded.filter_chapters("1,3")] == [
        "ch01_gioi_thieu",
        "ch03_mach_tuan_tu",
    ]
    assert [c.slug for c in loaded.filter_chapters("1,A-B")] == [
        "ch01_gioi_thieu",
        "appA_phu_luc_a",
        "appB_phu_luc_b",
    ]
    assert [
        c.slug
        for c in loaded.filter_chapters(
            "2", include_front_matter=True, include_back_matter=True
        )
    ] == ["00_front_matter", "ch02_mach_to_hop", "back_index"]

    with pytest.raises(ValueError):
        loaded.filter_chapters("3-1")
    with pytest.raises(ValueError):
        loaded.filter_chapters("invalid_token")

    # Split from manifest (with password)
    out_dir = tmp_path / "split_chapters"
    split_results = split_book_from_manifest(
        loaded,
        out_dir,
        chapters_spec="1,3",
        include_front_matter=True,
        password="pw123",
    )
    assert [(ch.slug, p.name, get_pdf_page_count(p)) for ch, p in split_results] == [
        ("00_front_matter", "00_front_matter.pdf", 2),
        ("ch01_gioi_thieu", "ch01_gioi_thieu.pdf", 4),
        ("ch03_mach_tuan_tu", "ch03_mach_tuan_tu.pdf", 4),
    ]


# --------------------------------------------------------------------------- #
# P1/P2 Regression Tests: Subsections, Cover-Only Outlines, Trimmed/Vol2 TOC, Numeric Appendix
# --------------------------------------------------------------------------- #
def test_trap2a_does_not_promote_numbered_subsections_on_4_chapter_book(tmp_path: Path) -> None:
    writer = PdfWriter()
    for _ in range(80):
        writer.add_blank_page(width=595, height=842)

    for ch_idx, start_p in enumerate((4, 22, 42, 62), start=1):
        ch = writer.add_outline_item(title=f"Chapter {ch_idx}: Topic {ch_idx}", page_number=start_p)
        writer.add_outline_item(title=f"{ch_idx}.1 Subtopic A", page_number=start_p + 2, parent=ch)
        writer.add_outline_item(title=f"{ch_idx}.2 Subtopic B", page_number=start_p + 8, parent=ch)

    pdf_path = tmp_path / "four_chapters.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    manifest = plan_book_chapters(pdf_path)
    assert manifest.detection_method == "outline"
    chapters = [c for c in manifest.chapters if c.kind == "chapter"]
    assert [c.number for c in chapters] == ["1", "2", "3", "4"]


def test_front_matter_only_outline_falls_through_to_toc_or_chunks(tmp_path: Path) -> None:
    pages = [""] * 20
    pages[0] = "Cover Page"
    pages[2] = "\n".join(
        [
            "Table of Contents",
            "Chapter 1: Basics ............. 1",
            "Chapter 2: Advanced ........... 8",
        ]
    )
    pages[5] = "Chapter 1\nBasics\nBody text."
    pages[12] = "Chapter 2\nAdvanced\nMore body."

    pdf_path = _make_text_pdf(tmp_path / "cover_only_raw.pdf", pages)
    # Re-write with Cover + Title Page bookmarks only
    from pypdf import PdfReader

    r = PdfReader(str(pdf_path))
    w = PdfWriter()
    for pg in r.pages:
        w.add_page(pg)
    w.add_outline_item(title="Cover", page_number=0)
    w.add_outline_item(title="Title Page", page_number=1)
    out_pdf = tmp_path / "cover_only_outline.pdf"
    with open(out_pdf, "wb") as f:
        w.write(f)

    manifest = plan_book_chapters(out_pdf)
    assert manifest.detection_method == "toc_text"
    chapters = [c for c in manifest.chapters if c.kind == "chapter"]
    assert [c.number for c in chapters] == ["1", "2"]


def test_tier2a_handles_trimmed_pdf_and_volume2_chapters(tmp_path: Path) -> None:
    # Volume 2 starting at Chapter 6, and TOC lists Index on book page 40 (beyond 22-page trimmed PDF)
    pages = [""] * 22
    pages[0] = "Volume 2 Textbook"
    pages[1] = "\n".join(
        [
            "Table of Contents",
            "Chapter 6: Pipelines ............ 1",
            "Chapter 7: Caches ............... 8",
            "Chapter 8: Virtual Memory ....... 15",
            "Index ........................... 40",
        ]
    )
    pages[3] = "Chapter 6\nPipelines\nPipeline stages."
    pages[10] = "Chapter 7\nCaches\nCache lines."
    pages[17] = "Chapter 8\nVirtual Memory\nPage tables."

    pdf_path = _make_text_pdf(tmp_path / "vol2_trimmed.pdf", pages)
    manifest = plan_book_chapters(pdf_path)
    assert manifest.detection_method == "toc_text"
    chapters = [c for c in manifest.chapters if c.kind == "chapter"]
    assert [(c.number, c.start_page_1based) for c in chapters] == [
        ("6", 4),
        ("7", 11),
        ("8", 18),
    ]


def test_filter_chapters_supports_numeric_appendices_and_windows_reserved_slugs(tmp_path: Path) -> None:
    from mineru_md.extract.pdf_ops import _sanitize_slug

    assert _sanitize_slug("CON") == "_CON"
    assert _sanitize_slug("nul") == "_nul"
    assert _sanitize_slug("COM1") == "_COM1"
    assert _sanitize_slug("...") == "section"
    assert _sanitize_slug("a" + "_" * 55 + "b", max_len=50) == "a"

    chapters = [
        ChapterSpec(1, "chapter", "1", "Intro", 1, 5, 5, "ch01_intro", "ch01_intro.pdf", "ch01_intro.md", "ch01_intro.html"),
        ChapterSpec(2, "appendix", "1", "Math Review", 6, 8, 3, "app1_math", "app1_math.pdf", "app1_math.md", "app1_math.html"),
        ChapterSpec(3, "appendix", "2", "Tables", 9, 10, 2, "app2_tables", "app2_tables.pdf", "app2_tables.md", "app2_tables.html"),
    ]
    manifest = BookManifest(
        pdf_path=tmp_path / "num_app.pdf",
        book_title="Numeric Appendices",
        authors=[],
        total_pages=10,
        detection_method="outline",
        chapters=chapters,
    )
    assert [c.slug for c in manifest.filter_chapters("app1")] == ["app1_math"]
    assert [c.slug for c in manifest.filter_chapters("app1-2")] == ["app1_math", "app2_tables"]
    assert [c.slug for c in manifest.filter_chapters("1,appendix 2")] == ["ch01_intro", "app2_tables"]


# --------------------------------------------------------------------------- #
# Wave 1 Stage 1 Regression Tests (TOC Regexes, Negative Offset, Brief+Detailed, Outline Dedup)
# --------------------------------------------------------------------------- #
def test_tier2a_numbered_dotted_digit_start_cs_symbols_and_two_line_toc() -> None:
    from mineru_md.extract.book import _parse_toc_lines

    toc1 = "\n".join(
        [
            "1. Introduction ..................... 1",
            "2. Combinational Logic .............. 55",
            "3 32-bit RISC-V ISA ................. 120",
            "4 C/C++ & x86-64 (ISA) .............. 180",
            "5 Memory Systems .................... 240",
        ]
    )
    parsed = _parse_toc_lines(toc1, total_pages=300)
    assert [(c.number, c.title, c.book_page) for c in parsed] == [
        ("1", "Introduction", 1),
        ("2", "Combinational Logic", 55),
        ("3", "32-bit RISC-V ISA", 120),
        ("4", "C/C++ & x86-64 (ISA)", 180),
        ("5", "Memory Systems", 240),
    ]

    # 2-line TOC entries
    toc_2line = "\n".join(
        [
            "Chapter 1",
            "Digital Abstraction ................. 1",
            "Chapter 2:",
            "Sequential Logic .................... 42",
        ]
    )
    parsed_2 = _parse_toc_lines(toc_2line, total_pages=100)
    assert [(c.number, c.title, c.book_page) for c in parsed_2] == [
        ("1", "Digital Abstraction", 1),
        ("2", "Sequential Logic", 42),
    ]


def test_tier2a_volume2_negative_offset_book_page_gt_total_pages(tmp_path: Path) -> None:
    pages = [""] * 25
    pages[0] = "Computer Architecture Volume 2"
    pages[1] = "\n".join(
        [
            "Table of Contents",
            "Chapter 6: Memory Hierarchy ......... 501",
            "Chapter 7: Storage Systems .......... 508",
            "Chapter 8: Multiprocessors .......... 515",
        ]
    )
    pages[3] = "Chapter 6\nMemory Hierarchy\nCaches and DRAM."
    pages[10] = "Chapter 7\nStorage Systems\nDisks and SSDs."
    pages[17] = "Chapter 8\nMultiprocessors\nCoherence protocols."

    pdf_path = _make_text_pdf(tmp_path / "vol2_neg_offset.pdf", pages)
    manifest = plan_book_chapters(pdf_path)
    assert manifest.detection_method == "toc_text"
    chapters = [c for c in manifest.chapters if c.kind == "chapter"]
    assert [(c.number, c.start_page_1based) for c in chapters] == [
        ("6", 4),
        ("7", 11),
        ("8", 18),
    ]
    assert any("pdf_offset=-497" in w for w in manifest.warnings)


def test_filter_monotonic_toc_brief_plus_detailed_preserves_appendices() -> None:
    from mineru_md.extract.book import _parse_toc_lines

    toc_both = "\n".join(
        [
            "Brief Contents",
            "Chapter 1: Intro .................... 1",
            "Chapter 2: Logic .................... 50",
            "Index ............................... 500",
            "Contents in Detail",
            "Chapter 1: Intro .................... 1",
            "Chapter 2: Logic .................... 50",
            "Appendix A: Verilog ................. 400",
            "Appendix B: RISC-V .................. 450",
            "Index ............................... 500",
        ]
    )
    parsed = _parse_toc_lines(toc_both, total_pages=520)
    assert [(c.kind, c.number, c.book_page) for c in parsed] == [
        ("chapter", "1", 1),
        ("chapter", "2", 50),
        ("appendix", "A", 400),
        ("appendix", "B", 450),
        ("back_matter", None, 500),
    ]


def test_outline_classification_appendix_roman_chapter_words_ambiguous_and_same_page_cover(
    tmp_path: Path,
) -> None:
    from mineru_md.extract.book import _classify_outline_title

    # 1) "App Development" must NOT be classified as appendix
    assert _classify_outline_title("App Development", "", seen_chapter=True, near_end=False) == (
        "chapter",
        None,
        "App Development",
    )
    # 2) Multi-char Roman appendix numeral
    assert _classify_outline_title("Appendix II: Advanced", "", seen_chapter=True, near_end=False) == (
        "appendix",
        "II",
        "Advanced",
    )
    # 3) "About the Authors" position-sensitive (front before Ch1, back after Ch1)
    assert _classify_outline_title("About the Authors", "", seen_chapter=False, near_end=False)[0] == "front_matter"
    assert _classify_outline_title("About the Authors", "", seen_chapter=True, near_end=True)[0] == "back_matter"
    # 4) "Chapter dim lighting" must NOT treat 'dim' as a Roman numeral, and "Ch 1.1 Signals" must NOT split 1.1
    assert _classify_outline_title("Chapter dim lighting", "", seen_chapter=False, near_end=False) == (
        "chapter",
        None,
        "Chapter dim lighting",
    )
    assert _classify_outline_title("Ch 1.1 Signals", "", seen_chapter=True, near_end=False) == (
        "chapter",
        None,
        "Ch 1.1 Signals",
    )

    # 5) BookManifest.filter_chapters("I") matches Roman chapter "I", NOT appendix
    chapters = [
        ChapterSpec(1, "chapter", "I", "Foundations", 1, 5, 5, "ch01_foundations", "ch01.pdf", "ch01.md", "ch01.html"),
        ChapterSpec(2, "chapter", "II", "Circuits", 6, 10, 5, "ch02_circuits", "ch02.pdf", "ch02.md", "ch02.html"),
        ChapterSpec(3, "appendix", "I", "Tables", 11, 12, 2, "appI_tables", "appI.pdf", "appI.md", "appI.html"),
    ]
    manifest = BookManifest(
        pdf_path=tmp_path / "roman.pdf",
        book_title="Roman Book",
        authors=[],
        total_pages=12,
        detection_method="outline",
        chapters=chapters,
    )
    assert [c.slug for c in manifest.filter_chapters("I")] == ["ch01_foundations"]
    assert [c.slug for c in manifest.filter_chapters("II")] == ["ch02_circuits"]
    assert [c.slug for c in manifest.filter_chapters("app I")] == ["appI_tables"]

    # 6) Same-page Cover + Chapter 1 dedup preserves Chapter 1 (does not drop it behind Cover!)
    writer = PdfWriter()
    for _ in range(20):
        writer.add_blank_page(width=595, height=842)
    writer.add_outline_item(title="Cover", page_number=0)
    writer.add_outline_item(title="Chapter 1 Introduction", page_number=0)
    writer.add_outline_item(title="Chapter 2 Logic", page_number=10)
    same_pg_pdf = tmp_path / "cover_same_page.pdf"
    with open(same_pg_pdf, "wb") as f:
        writer.write(f)

    entries = get_pdf_chapters(same_pg_pdf)
    assert entries == [
        ("Chapter 1 Introduction", 0, 10),
        ("Chapter 2 Logic", 10, 20),
    ]

    # 7) Atomic split_book_from_manifest leaves zero .pdf.tmp files
    m = plan_book_chapters(same_pg_pdf)
    split_dir = tmp_path / "atomic_split"
    outs = split_book_from_manifest(m, split_dir)
    assert len(outs) == 2
    assert not list(split_dir.glob("*.tmp"))

