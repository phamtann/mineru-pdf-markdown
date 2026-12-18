"""Comprehensive unit tests for Stage 3: Obsidian polish, math/table rules,
YAML frontmatter & vault rename, Pillow image auditor, and optional LLM polish.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pytest
import yaml
from PIL import Image, ImageDraw

from mineru_md.polish import (
    FrontmatterOptions,
    ImageAuditOptions,
    LLMPolishOptions,
    PolishOptions,
    SpanMasker,
    VLMVerdict,
    audit_images,
    build_audit_contact_sheet,
    build_multipart_figure_grids,
    clean_before_toc,
    compute_display_width,
    convert_tables_in_markdown,
    ensure_frontmatter,
    escape_currency_dollars,
    fix_math_and_ocr,
    html_table_to_gfm,
    llm_fix_markdown,
    llm_polish_markdown,
    move_tag_outside_environments,
    normalize_images_and_captions,
    parse_frontmatter,
    polish_markdown,
    safe_rename_with_backlinks,
    validate_chunk_preservation,
)


# --------------------------------------------------------------------------- #
# Helpers for synthetic test images & mock LLM clients
# --------------------------------------------------------------------------- #
def _make_diagram_png(path: Path, size: tuple[int, int] = (600, 360), seed: int = 0) -> Path:
    """Create a realistic high-variance synthetic schematic image (non-blank)."""
    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    w, h = size
    # Draw varied shapes so dHash differs per `seed`
    for k in range(5):
        x0 = int(((k + 1 + seed) * 37) % max(w - 40, 1))
        y0 = int(((k * 53 + seed * 19) % max(h - 40, 1)))
        x1 = min(w - 1, x0 + max(25, w // 5))
        y1 = min(h - 1, y0 + max(20, h // 5))
        color = ((k * 45 + seed * 30) % 200, (k * 70) % 200, 40)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        draw.line([x0, y0, x1, y1], fill=(10, 10, 10), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _make_blank_png(path: Path, size: tuple[int, int] = (400, 300), fill=(255, 255, 255)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, fill).save(path)
    return path


@dataclass
class _MockResponse:
    text: str
    finish_reason: Optional[str] = "stop"


class _MockLLM:
    def __init__(self, responses: List[str], finish_reason: str = "stop") -> None:
        self.model = "mock-model"
        self._responses = list(responses)
        self._finish_reason = finish_reason
        self.calls: List[tuple[str, str]] = []

    def chat(self, system: str, user: str) -> _MockResponse:
        self.calls.append((system, user))
        text = self._responses.pop(0) if self._responses else user
        return _MockResponse(text=text, finish_reason=self._finish_reason)


# --------------------------------------------------------------------------- #
# 1. SpanMasker tests
# --------------------------------------------------------------------------- #
def test_span_masker_protects_yaml_fenced_and_inline_code() -> None:
    src = (
        "---\n"
        "title: \"EQ(1.1) $100\"\n"
        "---\n\n"
        "Prose with EQ(1.1) and `<font color='red'>EQ(1.2)</font>` and ``code ` $100``.\n\n"
        "```spice\n"
        "* EQ(1.3) <font color='blue'>SiO2</font> $100\n"
        "Vdd vdd gnd 1.0\n"
        "```\n\n"
        "~~~\n"
        "tilde fence with ==highlight== and EQ(1.4)\n"
        "~~~\n"
    )
    masker = SpanMasker()
    masked = masker.mask(src)
    assert "Vdd vdd gnd 1.0" not in masked
    assert "tilde fence" not in masked
    assert "<font color='red'>" not in masked
    assert 'title: "EQ(1.1) $100"' not in masked

    # Mutate unmasked prose and restore
    mutated = masked.replace("EQ(1.1)", "Phương trình (1.1)")
    restored = masker.unmask(mutated)
    assert 'title: "EQ(1.1) $100"' in restored
    assert "Prose with Phương trình (1.1)" in restored
    assert "`<font color='red'>EQ(1.2)</font>`" in restored
    assert "* EQ(1.3) <font color='blue'>SiO2</font> $100" in restored
    assert "tilde fence with ==highlight== and EQ(1.4)" in restored


# --------------------------------------------------------------------------- #
# 2. Math & OCR fixer tests
# --------------------------------------------------------------------------- #
def test_move_tag_outside_aligned_cases_array() -> None:
    aligned = (
        "\n\\begin{aligned}\n"
        "a &= b + c \\\\\n"
        "d &= e \\tag {8.4}\n"
        "\\end{aligned}\n"
    )
    out, moved = move_tag_outside_environments(aligned)
    assert moved == 1
    assert "\\end{aligned} \\tag{8.4}" in out
    assert out.index("\\end{aligned}") < out.index("\\tag{8.4}")

    cases = "\\begin{cases} 1 & x > 0 \\\\ 0 & x \\le 0 \\tag{2.3} \\end{cases}"
    out_c, moved_c = move_tag_outside_environments(cases)
    assert moved_c == 1
    assert "\\end{cases} \\tag{2.3}" in out_c

    arr = "\\begin{array}{ll} x & y \\tag{3.1} \\end{array}"
    out_a, moved_a = move_tag_outside_environments(arr)
    assert moved_a == 1
    assert "\\end{array} \\tag{3.1}" in out_a


def test_math_ocr_tokens_units_chemicals_refs_and_punctuation() -> None:
    raw = (
        "Chu kỳ clock là $ T _ {c} $ . Theo EQ(10.1) và Eq. (10.2), ta xét "
        "( $t_{nonoverlap} > 0$ ) với công nghệ 0.25 $\\mu$ m, lớp SiO2, "
        "mạch C $^{2}$ MOS tại 70°C và 0.5 \\mu m.\n\n"
        "$$\n"
        "\\begin{aligned}\n"
        "T _ {c} &\\geq t _ {p c q} + t _ {\\text {  setup  }} + 1 0 ^ {7} \\cdot 0 . 1 \\tag {10.1}\n"
        "\\end{aligned}\n"
        "$$\n\n"
        "Xác suất lỗi $M T B F$ trong code `EQ(9.9)` không bị đổi.\n"
    )
    res = fix_math_and_ocr(raw)
    t = res.text

    assert "$T_{c}$." in t
    assert "Phương trình (10.1)" in t
    assert "Phương trình (10.2)" in t
    assert "($t_{nonoverlap} > 0$)" in t
    assert r"$0.25\ \mu\mathrm{m}$" in t
    assert r"$0.5\ \mu\mathrm{m}$" in t
    assert r"$\mathrm{SiO_2}$" in t
    assert r"$\mathrm{C^2MOS}$" in t
    assert r"$70^\circ\mathrm{C}$" in t
    assert "t_{pcq}" in t
    assert r"t_{\text{setup}}" in t
    assert "10^{7}" in t
    assert "0.1" in t
    assert r"\end{aligned} \tag{10.1}" in t
    assert "$MTBF$" in t
    assert "`EQ(9.9)`" in t


def test_currency_escaping_preserves_inline_math() -> None:
    raw = (
        "Chi phí mặt nạ là $3 triệu và có thể lên tới $10.000 hoặc $100/chip.\n"
        "Giá dao động từ $100 đến $200 trong khi điện áp là $1.0\\ \\mathrm{V}$ và $10^{7}$.\n"
        "| Cột | Giá |\n"
        "| :---: | :---: |\n"
        "| A | $50 |\n"
    )
    out, count = escape_currency_dollars(raw)
    assert count >= 6
    assert r"\$3 triệu" in out
    assert r"\$10.000" in out
    assert r"\$100/chip" in out
    assert r"từ \$100 đến \$200" in out
    assert r"$1.0\ \mathrm{V}$" in out
    assert r"$10^{7}$" in out
    assert r"| A | \$50 |" in out


# --------------------------------------------------------------------------- #
# 3. Table conversion tests
# --------------------------------------------------------------------------- #
def test_html_table_to_gfm_and_math_pipes_and_caption() -> None:
    raw = (
        "BẢNG 10.1 Ký hiệu thời gian của phần tử định trình tự\n\n"
        "<table>"
        "<tr><td>Thuật ngữ</td><td>Giá trị</td><td>Mô tả chi tiết rất dài của tham số</td></tr>"
        "<tr><td><b>Nhóm chính</b></td><td></td><td></td></tr>"
        "<tr><td> $ |V_{tp}| $ </td><td>590 ps</td><td>Độ trễ lan truyền của logic tổ hợp trong mạch CMOS</td></tr>"
        "<tr><td> $t_{pd}$ </td><td>100 ps</td><td>Độ trễ lan truyền cực đại từ ngõ vào tới ngõ ra</td></tr>"
        "</table>\n\n"
        "Bảng GFM sẵn có:\n\n"
        "| Tham số | Công thức |\n"
        "| :---: | :---: |\n"
        "| Ngưỡng | $|V_{tn}| + |V_{tp}|$ |\n"
    )
    res = convert_tables_in_markdown(raw)
    t = res.text

    assert "**Bảng 10.1:** Ký hiệu thời gian của phần tử định trình tự" in t
    assert "<table" not in t
    # Auto-alignment: col 0 & col 1 centered (`:---:`), col 2 left (`:---`)
    assert "| :---: | :---: | :--- |" in t
    # Bold divider row preserved cleanly
    assert "| **Nhóm chính** |  |  |" in t
    # Math pipes converted to \lvert...\rvert in BOTH HTML-converted and pre-existing GFM tables
    assert r"$\lvert V_{tp} \rvert$" in t
    assert r"$\lvert V_{tn} \rvert + \lvert V_{tp} \rvert$" in t
    assert res.stats["html_tables_converted"] == 1
    assert res.stats["table_math_pipes_fixed"] >= 2


def test_html_table_preserves_colspan_rowspan() -> None:
    html = (
        "<table>"
        "<tr><td colspan='2'>Pitch Match Grid</td></tr>"
        "<tr><td>Cell A</td><td>Cell B</td></tr>"
        "</table>"
    )
    rendered, converted, _ = html_table_to_gfm(html)
    assert converted is False
    assert "<table" in rendered
    assert 'colspan="2"' in rendered


# --------------------------------------------------------------------------- #
# 4. YAML frontmatter & vault backlink rename tests
# --------------------------------------------------------------------------- #
def test_frontmatter_builder_canonical_schema() -> None:
    body = "# Chương 10: Thiết kế mạch tuần tự\n\nNội dung chương.\n"
    opts = FrontmatterOptions(
        book="CMOS VLSI Design: A Circuits and Systems Perspective (4th Ed.)",
        authors=["Neil H. E. Weste", "David Money Harris"],
        source_stem="402-455.vi",
        tags=["cmos-vlsi", "vlsi"],
    )
    out, meta = ensure_frontmatter(body, opts)
    parsed, rest = parse_frontmatter(out)

    assert parsed["title"] == "Chương 10: Thiết kế mạch tuần tự"
    assert parsed["chapter"] == 10
    assert parsed["source_pages"] == "402–455 (PDF)"
    assert "402-455.vi" in parsed["aliases"]
    assert "chuong-10" in parsed["tags"]
    assert parsed["cssclasses"] == ["textbook"]
    assert rest.startswith("# Chương 10:")
    # Verify valid YAML round-trip
    raw_yaml = out.split("---\n")[1]
    assert yaml.safe_load(raw_yaml)["chapter"] == 10


def test_safe_rename_with_backlinks_dry_run_and_apply(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    book_dir = vault / "VLSI"
    book_dir.mkdir(parents=True)

    old_file = book_dir / "402-455.vi.md"
    old_file.write_text("# Chương 10: Thiết kế mạch tuần tự\n\nNội dung.\n", encoding="utf-8")

    index_note = vault / "Index.md"
    index_note.write_text(
        "Xem [[402-455.vi]] và [[402-455.vi|Chương 10]] và [[VLSI/402-455.vi#10.1]].\n"
        "Link chuẩn: [Ch10](VLSI/402-455.vi.md#10.2)\n",
        encoding="utf-8",
    )

    # Forbidden colon rejected
    with pytest.raises(ValueError, match="forbidden"):
        safe_rename_with_backlinks(old_file, "Chương 10: Bad Name.md", vault_root=vault, dry_run=True)

    # Dry-run touches nothing on disk
    dry = safe_rename_with_backlinks(
        old_file, "Chương 10 - Thiết kế mạch tuần tự.md", vault_root=vault, dry_run=True
    )
    assert dry.dry_run is True
    assert dry.applied is False
    assert dry.backlink_count == 4
    assert old_file.exists()
    assert not dry.new_path.exists()

    # Apply renames safely with SHA-256 verification and updates all backlinks
    res = safe_rename_with_backlinks(
        old_file, "Chương 10 - Thiết kế mạch tuần tự.md", vault_root=vault, dry_run=False
    )
    assert res.applied is True
    assert res.sha256_verified is True
    assert not old_file.exists()
    assert res.new_path.is_file()

    updated_index = index_note.read_text(encoding="utf-8")
    assert "[[Chương 10 - Thiết kế mạch tuần tự]]" in updated_index
    assert "[[Chương 10 - Thiết kế mạch tuần tự|Chương 10]]" in updated_index
    assert "[[VLSI/Chương 10 - Thiết kế mạch tuần tự#10.1]]" in updated_index
    assert "[Ch10](VLSI/Chương%2010%20-%20Thiết%20kế%20mạch%20tuần%20tự.md#10.2)" in updated_index


# --------------------------------------------------------------------------- #
# 5. Pillow image auditor, display widths, grids, and cross-chapter safety
# --------------------------------------------------------------------------- #
def test_compute_display_width_tiers() -> None:
    # Small: <= 1.35x and <= 420
    w_small = compute_display_width(200, 150)
    assert 200 <= w_small <= int(200 * 1.35)
    assert w_small <= 420

    # Medium: 405–565
    w_med = compute_display_width(500, 350)
    assert 405 <= w_med <= 565

    # Wide: 680–720
    w_wide = compute_display_width(1400, 700)
    assert 680 <= w_wide <= 720

    # Inside callout: capped <= 620
    w_callout = compute_display_width(1400, 700, in_callout=True)
    assert w_callout <= 620


def test_audit_images_flags_and_cross_chapter_protection(tmp_path: Path) -> None:
    imgs = tmp_path / "images"
    normal = _make_diagram_png(imgs / "good.png", (700, 400), seed=1)
    # Exact duplicate of good.png (different filename, identical bytes)
    dup_bytes = imgs / "good_copy.png"
    dup_bytes.write_bytes(normal.read_bytes())
    # Near-duplicate (slightly shifted 1px brightness)
    near_dup = imgs / "good_near.png"
    with Image.open(normal) as im:
        im_copy = im.copy()
        im_copy.putpixel((0, 0), (250, 250, 250))
        im_copy.save(near_dup)
    # Junk candidates
    blank = _make_blank_png(imgs / "blank.png", (300, 200))
    tiny = _make_diagram_png(imgs / "tiny.png", (48, 48), seed=2)
    bar = _make_diagram_png(imgs / "bar.png", (600, 20), seed=3)
    shared_junk = _make_blank_png(imgs / "shared_blank.png", (200, 200))

    ch10 = tmp_path / "ch10.md"
    ch10.write_text(
        "![](images/good.png)\n\n"
        "![](images/good_copy.png)\n\n"
        "![](images/good_near.png)\n\n"
        "![](images/blank.png)\n\n"
        "![](images/tiny.png)\n\n"
        "![](images/bar.png)\n\n"
        "![](images/shared_blank.png)\n\n"
        "![](images/does_not_exist.png)\n",
        encoding="utf-8",
    )

    # Sibling chapter references `shared_blank.png` -> MUST be protected from deletion!
    ch09 = tmp_path / "ch09.md"
    ch09.write_text("Other chapter uses ![](images/shared_blank.png)\n", encoding="utf-8")

    # Dry-run first: nothing deleted
    dry = audit_images(ch10, ImageAuditOptions(vault_root=tmp_path, apply=False, delete_junk=True))
    assert dry.missing_count == 1
    assert len(dry.deleted_files) == 0
    by_name = {Path(it.rel_path).name: it for it in dry.items}
    assert not by_name["good.png"].is_junk_candidate
    assert "exact_duplicate" in by_name["good_copy.png"].flags
    assert "near_duplicate" in by_name["good_near.png"].flags
    assert "blank" in by_name["blank.png"].flags
    assert "tiny_icon" in by_name["tiny.png"].flags
    assert "decorative_bar" in by_name["bar.png"].flags
    assert "missing" in by_name["does_not_exist.png"].flags
    assert by_name["shared_blank.png"].safe_to_delete is False
    assert blank.exists() and tiny.exists() and bar.exists() and shared_junk.exists()

    # Apply with delete_junk=True: deletes unshared junk, PROTECTS shared_blank.png & good.png!
    applied = audit_images(ch10, ImageAuditOptions(vault_root=tmp_path, apply=True, delete_junk=True))
    assert normal.exists()
    assert shared_junk.exists()  # Cross-chapter protected!
    assert shared_junk.resolve() in applied.protected_files
    assert not blank.exists()
    assert not tiny.exists()
    assert not bar.exists()


def test_audit_images_vlm_hook(tmp_path: Path) -> None:
    imgs = tmp_path / "images"
    _make_diagram_png(imgs / "fig1.png", (500, 350), seed=5)
    md = tmp_path / "doc.md"
    md.write_text("![](images/fig1.png)\n", encoding="utf-8")

    class _FakeVLM:
        def classify(self, image_path: Path, context: str = "") -> VLMVerdict:
            return VLMVerdict(is_junk=True, reason="Publisher watermark logo")

    rep = audit_images(
        md,
        ImageAuditOptions(
            vault_root=tmp_path,
            vlm_classifier=_FakeVLM(),
            vlm_only_candidates=False,
        ),
    )
    assert rep.items[0].is_junk_candidate is True
    assert "vlm_junk" in rep.items[0].flags
    assert rep.items[0].vlm_reason == "Publisher watermark logo"


def test_multipart_figure_grid_1x2_and_2x2_and_single_caption(tmp_path: Path) -> None:
    imgs = tmp_path / "images"
    for idx in range(1, 7):
        _make_diagram_png(imgs / f"f{idx}.png", (520, 320), seed=idx)

    raw = (
        "![](images/f1.png)\n\n"
        "(a)\n\n"
        "![](images/f2.png)\n\n"
        "(b)  \n"
        "HÌNH 10.6 Đường tự bỏ qua của ALU\n\n"
        "![](images/f3.png)\n\n"
        "(a)\n\n"
        "![](images/f4.png)\n\n"
        "(b)\n\n"
        "![](images/f5.png)\n\n"
        "(c)\n\n"
        "![](images/f6.png)\n\n"
        "(d)\n"
        "HÌNH 10.7 Bốn cấu hình mạch\n\n"
        "![](images/f1.png)  \n"
        "HÌNH 10.8 Mạch đơn lẻ  \n"
        "dòng tiếp theo của chú thích\n"
    )
    out, grids = build_multipart_figure_grids(raw, base_dir=tmp_path)
    assert grids == 2
    assert r"\|" in out
    assert "| :---: | :---: |" in out
    assert "*Hình 10.6: Đường tự bỏ qua của ALU*" in out
    assert "*Hình 10.7: Bốn cấu hình mạch*" in out
    # 2x2 grid has both `(a) | (b)` and `(c) | (d)` rows
    assert "| (a) | (b) |" in out
    assert "| (c) | (d) |" in out

    out2, img_stats = normalize_images_and_captions(out, base_dir=tmp_path)
    assert img_stats["images_normalized"] >= 1
    assert "*Hình 10.8: Mạch đơn lẻ dòng tiếp theo của chú thích*" in out2
    assert "![Hình 10.8 Mạch đơn lẻ dòng tiếp theo của chú thích|" in out2


def test_prose_starting_with_hinh_never_corrupted_into_caption(tmp_path: Path) -> None:
    """Regression test: mixed-case prose starting with `Hình X.y ...` must stay prose,
    while standalone ALL-CAPS `HÌNH X.y ...` or bold `**Hình X.y:** ...` are normalized."""
    imgs = tmp_path / "images"
    _make_diagram_png(imgs / "icon.png", (104, 95), seed=42)

    raw = (
        "Hình 10.2 minh họa ba phương pháp định trình tự các khối logic tổ hợp.\n\n"
        "Hình 10.17(a) hiển thị một latch động đơn giản với công tắc truyền dẫn.\n\n"
        "Hình 10.22(d) trình bày bộ tạo xung sử dụng cổng NAND.\n\n"
        "![](images/icon.png)\n\n"
        "Hình 10.45 hiển thị sơ đồ mạch đồng bộ hai tầng flip-flop.\n\n"
        "```spice\n"
        "Vin in gnd 1.0\n"
        ".end\n"
        "```\n\n"
        "HÌNH 8.2 SPICE deck cho mạch RC\n\n"
        "**Hình 8.3:** Dạng sóng xung nhịp chuẩn\n"
    )
    out, _ = normalize_images_and_captions(raw, base_dir=tmp_path)

    # Prose paragraphs MUST remain untouched plain text (NOT italic captions!)
    assert "Hình 10.2 minh họa ba phương pháp định trình tự các khối logic tổ hợp." in out
    assert "*Hình 10.2:" not in out
    assert "Hình 10.17(a) hiển thị một latch động đơn giản với công tắc truyền dẫn." in out
    assert "*Hình 10.17:" not in out
    assert "Hình 10.22(d) trình bày bộ tạo xung sử dụng cổng NAND." in out
    assert "*Hình 10.22:" not in out
    assert "Hình 10.45 hiển thị sơ đồ mạch đồng bộ hai tầng flip-flop." in out
    assert "*Hình 10.45:" not in out

    # Genuine standalone ALL-CAPS and bold captions MUST still be normalized!
    assert "*Hình 8.2: SPICE deck cho mạch RC*" in out
    assert "*Hình 8.3: Dạng sóng xung nhịp chuẩn*" in out


# --------------------------------------------------------------------------- #
# 6. Full deterministic `polish_markdown` rule engine tests
# --------------------------------------------------------------------------- #
def test_polish_markdown_end_to_end_rules(tmp_path: Path) -> None:
    imgs = tmp_path / "images"
    _make_diagram_png(imgs / "fig1.png", (640, 360), seed=10)
    _make_diagram_png(imgs / "fig2.png", (400, 260), seed=11)

    raw = (
        "# Thiết kế mạch tuần tự\n\n"
        "# 10\n\n"
        "Trang này được cố ý để trống.\n\n"
        "402\n\n"
        "## 10.1 Giới thiệu\n\n"
        "Đoạn văn có <font color='red'>nhấn đỏ</font>, "
        "<span style='background-color: yellow'>nền vàng</span>, "
        "<mark>đánh dấu</mark> và ==highlight==<sup>1</sup>.\n\n"
        "## 10.2.1 Chi tiết nhỏ\n\n"
        "## Ví dụ 10.1\n\n"
        "Tính chu kỳ clock $T _ {c}$ tối thiểu theo EQ(10.1).\n\n"
        "LỜI GIẢI: Theo EQ(10.1), ta được $T _ {c} = 1152$ ps.\n\n"
        "Phần tiếp theo giải thích khi A = B = 0 và\n\n"
        "![](images/fig2.png)\n\n"
        "HÌNH 10.2 Mạch minh họa\n\n"
        "$A = B = V_{DD}$ .\n\n"
        "## 10.4.6 Mục bị nhảy số\n\n"
        "``` \n"
        "* rc.sp\n"
        ".option post\n"
        "Vin in gnd 1.0\n"
        ".tran 10ps 1ns\n"
        ".end\n"
        "```\n\n"
        "## 10.8 Cạm bẫy và Sai lầm\n\n"
        "## Không kiểm tra hold time\n\n"
        "Lỗi hold time rất nguy hiểm.\n\n"
        "# 10.9 Nghiên cứu điển hình\n\n"
        "Nội dung nghiên cứu.\n\n"
        "## Bài tập\n\n"
        "10.1 Tính độ trễ cực đại.\n\n"
        "a) Flip-flop  \n"
        "b) Latch hai pha\n\n"
        "10.2 Lặp lại bài trên.  \n"
        "10.3 Chứng minh EQ(10.2).\n\n"
        "[^1]: Chú thích hợp lệ.\n"
    )

    res = polish_markdown(
        raw,
        PolishOptions(
            base_dir=tmp_path,
            frontmatter=FrontmatterOptions(source_stem="402-455.vi"),
        ),
    )
    t = res.text

    # YAML frontmatter
    assert t.startswith("---\n")
    assert res.frontmatter["chapter"] == 10
    assert "textbook" in res.frontmatter["cssclasses"]
    # Merged H1 & heading levels
    assert "# Chương 10: Thiết kế mạch tuần tự" in t
    assert "\n# 10\n" not in t
    assert "### 10.2.1 Chi tiết nhỏ" in t
    assert "### Không kiểm tra hold time" in t
    assert "## 10.9 Nghiên cứu điển hình" in t
    # Stripped color tags & blank page notices & standalone page number
    assert "<font" not in t and "<span" not in t and "<mark" not in t and "==highlight==" not in t
    assert "nhấn đỏ" in t and "nền vàng" in t and "đánh dấu" in t and "highlight[^1]" in t
    assert "Trang này được cố ý để trống" not in t
    assert "\n402\n" not in t
    # Callout conversion
    assert "> [!example] Ví dụ 10.1" in t
    assert "> **Lời giải:** Theo Phương trình (10.1)" in t
    # SPICE code fence auto-detected
    assert "```spice\n" in t
    # Exercises formatted & unmerged
    assert "**10.1.** Tính độ trễ cực đại." in t
    assert "- **a)** Flip-flop\n- **b)** Latch hai pha" in t
    assert "**10.2.** Lặp lại bài trên.\n\n**10.3.** Chứng minh Phương trình (10.2)." in t
    # Floating figure & section gap diagnostics emitted
    assert len(res.floating_figures) == 1
    assert any("10.4.6" in w for w in res.warnings)


def test_unclosed_code_fence_is_repaired() -> None:
    raw = "# Chương 1: Test\n\n```verilog\nmodule foo(input a, output y);\nassign y = a;\nendmodule\n"
    res = polish_markdown(raw, PolishOptions(inject_frontmatter=False))
    assert res.text.rstrip().endswith("```")
    assert any("unclosed" in w.lower() for w in res.warnings)


# --------------------------------------------------------------------------- #
# 7. Optional LLM polish & strict no-content-loss guard tests
# --------------------------------------------------------------------------- #
def test_clean_before_toc_llm_heuristic_and_callout_wrap() -> None:
    book = (
        "# Book Cover\n\n"
        "## Copyright 2010\n\n"
        "Preface text here.\n\n"
        "## Table of Contents\n\n"
        "Chapter 1 ... 1\n"
    )
    # 1. Heuristic fallback with llm_client=None
    res_h = clean_before_toc(None, book)
    assert res_h.text.startswith("## Table of Contents")
    assert res_h.marker and "heuristic" in res_h.marker

    # 2. Wrap front matter into collapsible callout with ZERO `##` inside!
    llm = _MockLLM(['{"marker": "## Table of Contents"}'])
    res_w = clean_before_toc(llm, book, wrap_frontmatter_callout=True)
    assert res_w.wrapped_callout is True
    assert res_w.text.startswith("> [!info]- ")
    callout_part = res_w.text.split("## Table of Contents")[0]
    assert "##" not in callout_part
    assert "> **Copyright 2010**" in callout_part


def test_llm_fix_markdown_removes_broken_mermaid_keeps_image() -> None:
    src = (
        "## 1.1 Mạch ví dụ\n\n"
        "![Hình 1.1|400](images/fig1.png)\n\n"
        "*Hình 1.1: Sơ đồ mạch*\n\n"
        "<details><summary>Mermaid</summary>\n\n"
        "```mermaid\ngraph LR\ng2 --> g2\n```\n\n"
        "</details>\n"
    )
    fixed = (
        "## 1.1 Mạch ví dụ\n\n"
        "![Hình 1.1|400](images/fig1.png)\n\n"
        "*Hình 1.1: Sơ đồ mạch*"
    )
    llm = _MockLLM([fixed])
    res = llm_fix_markdown(llm, src)
    assert res.chunks_accepted == 1
    assert res.chunks_rejected == 0
    assert "mermaid" not in res.text
    assert "![Hình 1.1|400](images/fig1.png)" in res.text


def test_llm_polish_no_content_loss_guard_rejects_truncation_and_drops() -> None:
    chunk = (
        "## 10.3 Pulsed Latches\n\n"
        "Đoạn văn dài mô tả hoạt động của latch xung trong mạch CMOS tốc độ cao với nhiều chi tiết.\n\n"
        "![Hình 10.22|500](images/h1022.jpg)\n\n"
        "*Hình 10.22: Pulse generators*\n\n"
        "$$\nT_c \\ge t_{pdq} + t_{pd} \\tag{10.5}\n$$\n"
    )

    # Case A: LLM drops > 15% text and drops image -> MUST reject and keep original
    bad_llm = _MockLLM(["## 10.3 Latch xung\n\nTóm tắt ngắn.\n"])
    res_bad = llm_polish_markdown(bad_llm, chunk, LLMPolishOptions())
    assert res_bad.chunks_rejected == 1
    assert "![Hình 10.22|500](images/h1022.jpg)" in res_bad.text
    assert "Pulse generators" in res_bad.text  # Original preserved safely!

    # Case B: LLM translates English cleanly while preserving image, equation, heading & length -> ACCEPTED
    good_reply = (
        "## 10.3 Latch xung (Pulsed Latches)\n\n"
        "Đoạn văn dài mô tả hoạt động của latch xung trong mạch CMOS tốc độ cao với nhiều chi tiết.\n\n"
        "![Hình 10.22|500](images/h1022.jpg)\n\n"
        "*Hình 10.22: Mạch tạo xung (Pulse generators)*\n\n"
        "$$\nT_c \\ge t_{pdq} + t_{pd} \\tag{10.5}\n$$"
    )
    good_llm = _MockLLM([good_reply])
    res_good = llm_polish_markdown(good_llm, chunk, LLMPolishOptions())
    assert res_good.chunks_accepted == 1
    assert res_good.chunks_rejected == 0
    assert "## 10.3 Latch xung (Pulsed Latches)" in res_good.text

    # Direct guard unit check for dropped equation
    ok, reasons = validate_chunk_preservation(chunk, good_reply.replace("$$", ""))
    assert ok is False
    assert any("equation" in r.lower() for r in reasons)


# --------------------------------------------------------------------------- #
# 8. Regression tests locking down all Stage 3 P0 / P1 / P2 fixes
# --------------------------------------------------------------------------- #
def test_currency_escaping_preserves_math_fractions_si_units_and_table_cells() -> None:
    raw = (
        "Tỷ lệ là $1/2$, $3/4$, $1/f$, $1/RC$ và $0.5/(1+x)$.\n"
        "Nhiệt độ là $300 K$, điện trở $10 M$, từ trường $1 T$.\n"
        "Chi phí thực tế là $100/chip và $3 triệu.\n"
        "| Item | Price1 | Note | Price2 |\n"
        "| --- | --- | --- | --- |\n"
        "| A | $10 | ok | $20 |\n"
        "| $50 and $x$ | ok | $y$ | $30 |\n"
    )
    out, count = escape_currency_dollars(raw)
    # Balanced inline math MUST remain untouched
    assert "$1/2$" in out
    assert "$3/4$" in out
    assert "$1/f$" in out
    assert "$1/RC$" in out
    assert "$0.5/(1+x)$" in out
    assert "$300 K$" in out
    assert "$10 M$" in out
    assert "$1 T$" in out
    # Real currency and GFM cell currency MUST be escaped cleanly
    assert r"\$100/chip" in out
    assert r"\$3 triệu" in out
    assert r"| A | \$10 | ok | \$20 |" in out
    # Per-cell stray `$` must escape `$50`, NOT the closing `$` of `$x$`!
    assert r"| \$50 and $x$ | ok | $y$ | \$30 |" in out
    assert count >= 6


def test_even_backslash_display_and_inline_math_spans() -> None:
    src = (
        "$$\n"
        "a = b \\\\$$\n\n"
        "Đoạn văn tiếng Việt có SiO2 và 1 0 0.\n\n"
        "$$\n"
        "c = d\n"
        "$$\n"
    )
    masker = SpanMasker(mask_display_math=True)
    masked = masker.mask(src)
    # Intervening Vietnamese prose MUST NOT be swallowed into display math
    assert "Đoạn văn tiếng Việt có SiO2 và 1 0 0." in masked
    assert masker.unmask(masked) == src

    fixed = fix_math_and_ocr(src).text
    assert r"Đoạn văn tiếng Việt có $\mathrm{SiO_2}$ và 1 0 0." in fixed


def test_clean_math_preserves_frac_log_mobility_degc_links_and_merges_multiple_tags() -> None:
    raw = (
        r"Phân số $\frac 1 2$, logarit $\log_2 4$, lũy thừa $2^3 5$, "
        r"dòng CMOS $I = \mu W$ và $I = 2 \mu W$, "
        r"chỉ số trái $x = _{2}F_{1}$."
        "\n\n"
        "Nhiệt độ trong math $$T = 70°C$$ và inline $T = 70°C$ còn ngoài prose là 70°C.\n\n"
        "Ảnh ![](images/SiO2.png) và liên kết [[SiO2]] không được đổi.\n\n"
        "$$\n"
        "\\begin{aligned}\n"
        "a &= b \\tag{10.1} \\\\\n"
        "c &= d \\tag{10.2}\n"
        "\\end{aligned}\n"
        "$$\n"
    )
    out = fix_math_and_ocr(raw).text
    assert r"$\frac 1 2$" in out
    assert r"$\log_2 4$" in out
    assert r"$2^3 5$" in out
    assert r"$I = \mu W$" in out
    assert r"$I = 2 \mu W$" in out
    assert r"$x = _{2}F_{1}$" in out
    # Degree C inside math must NOT produce nested `$...$` delimiters
    assert "$$T = 70°C$$" in out
    assert "$T = 70°C$" in out
    assert r"ngoài prose là $70^\circ\mathrm{C}$." in out
    # Image paths & wikilinks containing `SiO2` must stay untouched
    assert "![](images/SiO2.png)" in out
    assert "[[SiO2]]" in out
    # Multiple `\tag` moved outside `aligned` must be merged into a single top-level `\tag`
    assert r"\end{aligned} \tag{10.1, 10.2}" in out
    assert out.count(r"\tag{") == 1


def test_normalize_footnotes_preserves_scientific_exponents() -> None:
    raw = (
        "Giá trị là 10<sup>6</sup>, diện tích m<sup>2</sup>, mạch C<sup>2</sup>MOS, "
        "biểu thức (a+b)<sup>2</sup>, và chữ có chú thích<sup>1</sup>.\n\n"
        "[^1]: Chú thích số 1.\n"
        "[^2]: Chú thích số 2.\n"
    )
    res = polish_markdown(raw, PolishOptions(inject_frontmatter=False))
    t = res.text
    assert "10<sup>6</sup>" in t
    assert "m<sup>2</sup>" in t
    assert "C<sup>2</sup>MOS" in t
    assert "(a+b)<sup>2</sup>" in t
    assert "chú thích[^1]." in t


def test_polish_pass_order_table_in_callout_currency_gfm_and_idempotency() -> None:
    raw = (
        "## 10.1 Giới thiệu\n\n"
        "| Item | Price1 | Note | Price2 |\n"
        "| --- | --- | --- | --- |\n"
        "| A | $10 | ok | $20 |\n\n"
        "## Ví dụ 1.1\n\n"
        "<table>\n"
        "<tr><td>A</td><td>B</td></tr>\n"
        "<tr><td>1</td><td>2</td></tr>\n"
        "</table>\n\n"
        "**Lời giải**: Bước đầu tiên.\n\n"
        "Tiếp theo, ta thay giá trị vào công thức.\n"
    )
    opts = PolishOptions(frontmatter=FrontmatterOptions(title="Chương 10: Test"))
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)

    # 100% idempotent even when input starts with 0 H1 headings + --title
    assert run1.text == run2.text
    assert run1.frontmatter["chapter"] == 10
    assert "chuong-10" in run1.frontmatter["tags"]
    assert "Chương 10 - Test" in run1.frontmatter["aliases"]
    # Currency in GFM table escaped BEFORE table pipe fixer (no `\lvert ok \rvert`!)
    assert r"| A | \$10 | ok | \$20 |" in run1.text
    assert r"\lvert ok \rvert" not in run1.text
    # HTML table inside Example callout converted cleanly with `> ` on EVERY row!
    assert "> [!example] Ví dụ 1.1\n> | A | B |\n> | :---: | :---: |\n> | 1 | 2 |" in run1.text
    assert "> **Lời giải:** Bước đầu tiên." in run1.text
    assert "> Tiếp theo, ta thay giá trị vào công thức." in run1.text


def test_spice_hint_unclosed_fence_html_comments_and_blockquote_close() -> None:
    raw = (
        "<!-- TODO: check $100 and SiO2 and EQ(1.1) -->\n\n"
        "```\n"
        "int a = 1;\n"
        "return a + 2;\n"
        "```\n\n"
        "```markdown\n"
        "Example quote inside fence:\n"
        "> ```\n"
        "Still inside fence: SiO2 EQ(9.9)\n"
        "```\n\n"
        "```python\n"
        "x = 42\n\n"
        "## 10.2 Mục tiếp theo\n\n"
        "Nội dung sau code block unclosed với EQ(10.2).\n"
    )
    res = polish_markdown(raw, PolishOptions(inject_frontmatter=False))
    t = res.text
    # HTML comments protected
    assert "<!-- TODO: check $100 and SiO2 and EQ(1.1) -->" in t
    # C/Python code block NOT mislabeled as SPICE
    assert "```spice" not in t
    assert "```\nint a = 1;\nreturn a + 2;\n```" in t
    # `> ``` ` inside top-level fence did NOT prematurely close the fence
    assert "Still inside fence: SiO2 EQ(9.9)" in t
    # Unclosed fence closed BEFORE `## 10.2`, so remaining section was polished normally!
    assert "```python\nx = 42\n```\n\n## 10.2 Mục tiếp theo" in t
    assert "Phương trình (10.2)" in t


def test_floating_figure_reports_exact_original_line_number() -> None:
    from mineru_md.polish import detect_floating_figures

    src = (
        "---\n"
        "title: T\n"
        "book: B\n"
        "chapter: 1\n"
        "cssclasses:\n"
        "- textbook\n"
        "---\n\n"
        "```python\n"
        "line1\n"
        "line2\n"
        "line3\n"
        "line4\n"
        "line5\n"
        "```\n\n"
        "Câu văn chưa kết thúc hoàn toàn và còn tiếp tục\n\n"
        "![](images/f1.png)\n\n"
        "*Hình 1.1: Test*\n\n"
        "tiếp tục câu ngay sau hình.\n"
    )
    expected_line = [
        idx + 1 for idx, ln in enumerate(src.split("\n")) if "![](images/f1.png)" in ln
    ][0]
    findings = detect_floating_figures(src)
    assert len(findings) == 1
    assert findings[0].line_number == expected_line


def test_tables_inline_code_pipes_nested_abs_array_colspec_and_nested_html() -> None:
    # 1. Inline code pipe escaped per GFM spec
    gfm_code, conv1, _ = html_table_to_gfm(
        "<table><tr><td>Col</td></tr><tr><td><code>a | b</code></td></tr></table>"
    )
    assert conv1 is True
    assert r"`a \| b`" in gfm_code

    # 2. Nested absolute value & LaTeX array column spec (GFM-safe `\|` passes verify-md)
    gfm_math, conv2, _ = html_table_to_gfm(
        "<table><tr><td>Expr</td></tr>"
        "<tr><td>$|a + |b||$</td></tr>"
        "<tr><td>$\\begin{array}{c|c} 1 & 2 \\end{array}$</td></tr>"
        "<tr><td><b>Gate </b>delay and V<sub>0</sub></td></tr>"
        "</table>"
    )
    assert conv2 is True
    assert r"$\lvert a + \lvert b \rvert \rvert$" in gfm_math
    assert r"$\begin{array}{c\|c} 1 & 2 \end{array}$" in gfm_math
    assert "**Gate** delay" in gfm_math
    assert "V<sub>0</sub>" in gfm_math

    # 3a. Simple nested HTML <table> without colspan/rowspan flattens cleanly into GFM (passes verify-md)
    nested_simple_md = (
        "Trước.\n\n"
        "<table><tr><td>Outer <table><tr><td>Inner</td></tr></table> End</td></tr></table>\n\n"
        "Sau.\n"
    )
    res_nested_simple = convert_tables_in_markdown(nested_simple_md)
    assert res_nested_simple.stats["html_tables_converted"] == 1
    assert "<table" not in res_nested_simple.text
    assert "Outer Inner End" in res_nested_simple.text

    # 3b. Nested HTML <table> WITH colspan handled by tag-depth scanner without truncating at inner </table>
    nested_colspan_md = (
        "Trước.\n\n"
        "<table><tr><td colspan='2'>Outer <table><tr><td>Inner</td></tr></table> End</td></tr></table>\n\n"
        "Sau.\n"
    )
    res_nested = convert_tables_in_markdown(nested_colspan_md)
    assert res_nested.stats["html_tables_preserved"] == 1
    assert "Inner" in res_nested.text
    assert "End" in res_nested.text
    assert res_nested.text.count("<table") == 2
    assert res_nested.text.count("</table>") == 2

    # 4. Pre-existing GFM table inside callout & caption ending with `$V^*$`
    callout_tbl = (
        "> BẢNG 10.2 Giá trị $V^*$\n"
        ">\n"
        "> | Param | Formula |\n"
        "> | :---: | :---: |\n"
        "> | Th | $|V_{tp}|$ |\n"
    )
    res_ct = convert_tables_in_markdown(callout_tbl)
    assert "> **Bảng 10.2:** Giá trị $V^*$" in res_ct.text
    assert r"> | Th | $\lvert V_{tp} \rvert$ |" in res_ct.text


def test_frontmatter_appendix_bom_crlf_empty_scalar_and_invalid_yaml() -> None:
    # 1. Appendix chapter label ("A") -> no ValueError, tag `phu-luc-a`
    out_app, meta_app = ensure_frontmatter(
        "# Phụ lục A: Bảng tra cứu\n\nNội dung.\n",
        FrontmatterOptions(chapter="A"),
    )
    assert meta_app["chapter"] == "A"
    assert "phu-luc-a" in meta_app["tags"]

    # 2. UTF-8 BOM + CRLF + scalar YAML fields + legacy `cssclass` -> no duplicate frontmatter, values preserved
    crlf_src = (
        "\ufeff---\r\n"
        "title: Old Title\r\n"
        "cssclasses: custom-wide\r\n"
        "cssclass: legacy-cls\r\n"
        "tags: vlsi\r\n"
        "aliases: OldAlias\r\n"
        "---\r\n\r\n"
        "Body text.\r\n"
    )
    out_crlf, meta_crlf = ensure_frontmatter(crlf_src)
    assert out_crlf.count("---") == 2  # Exactly one YAML block, NOT duplicated!
    assert "custom-wide" in meta_crlf["cssclasses"]
    assert "legacy-cls" in meta_crlf["cssclasses"]
    assert "textbook" in meta_crlf["cssclasses"]
    assert "vlsi" in meta_crlf["tags"]
    assert "OldAlias" in meta_crlf["aliases"]

    # 3. Empty frontmatter `---\n---\n` handled without duplication
    out_empty, meta_empty = ensure_frontmatter("---\n---\n\n# Chương 2: Test\n")
    assert out_empty.count("---") == 2
    assert meta_empty["chapter"] == 2

    # 4. Invalid YAML frontmatter preserved untouched with warning (NOT wiped!)
    bad_yaml = "---\ntitle: [unclosed\n---\n\nBody\n"
    with pytest.warns(UserWarning, match="Invalid YAML"):
        out_bad, meta_bad = ensure_frontmatter(bad_yaml)
    assert out_bad == bad_yaml
    assert meta_bad == {}


def test_safe_rename_folder_isolation_special_links_case_only_and_reserved_names(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    book_a = vault / "BookA"
    book_b = vault / "BookB"
    book_a.mkdir(parents=True)
    book_b.mkdir(parents=True)

    ch1_a = book_a / "ch1.md"
    ch1_b = book_b / "ch1.md"
    ch1_a.write_bytes(b"# Ch1 A\n")
    ch1_b.write_bytes(b"# Ch1 B\n")

    # Non-UTF-8 file in vault must warn, NOT crash
    (vault / "latin1.md").write_bytes(b"\xff\xfe non utf8")

    index = vault / "Index.md"
    index.write_bytes(
        (
            "---\n"
            "ref: \"[[BookA/ch1]]\"\n"
            "---\n\n"
            "A1: [[BookA/ch1]] A2: [[BookA\\ch1]] A3: [[BookA/ch1.md|Alias]]\n"
            "B1: [[BookB/ch1]] B2: [B](BookB/ch1.md)\n"
            "A4: [A](BookA/ch1.md) A5: [Aang](<BookA/ch1.md>)\n"
            "Code: `[[BookA/ch1]]`\n"
            "```\n"
            "[[BookA/ch1]]\n"
            "```\n"
        ).encode("utf-8")
    )

    # Windows reserved device name rejected
    with pytest.raises(ValueError, match="reserved"):
        safe_rename_with_backlinks(ch1_a, "CON.md", vault_root=vault, dry_run=True)

    rep = safe_rename_with_backlinks(
        ch1_a, "Chương 1 - Mở đầu.md", vault_root=vault, dry_run=False
    )
    assert rep.applied is True
    assert any("latin1.md" in w for w in rep.warnings)

    updated_bytes = index.read_bytes()
    # LF newlines preserved (no Windows CRLF rewrite)
    assert b"\r\n" not in updated_bytes
    updated = updated_bytes.decode("utf-8")
    # BookA links updated
    assert "[[BookA/Chương 1 - Mở đầu]]" in updated
    assert "[[BookA\\Chương 1 - Mở đầu]]" in updated
    assert "[[BookA/Chương 1 - Mở đầu.md|Alias]]" in updated
    assert "[A](BookA/Chương%201%20-%20Mở%20đầu.md)" in updated
    assert "[Aang](<BookA/Chương 1 - Mở đầu.md>)" in updated
    # BookB links NEVER touched!
    assert "[[BookB/ch1]]" in updated
    assert "[B](BookB/ch1.md)" in updated
    # YAML frontmatter & code blocks NEVER touched!
    assert 'ref: "[[BookA/ch1]]"' in updated
    assert "Code: `[[BookA/ch1]]`" in updated
    assert "```\n[[BookA/ch1]]\n```" in updated

    # Case-only rename on Windows (`ch1.md` -> `Ch1.md`) works cleanly!
    rep_case = safe_rename_with_backlinks(
        ch1_b, "Ch1.md", vault_root=vault, dry_run=False
    )
    assert rep_case.applied is True
    assert rep_case.sha256_verified is True
    assert (book_b / "Ch1.md").is_file()


def test_audit_images_rgba_svg_exif_safe_delete_md_cleanup_and_to_dict(
    tmp_path: Path,
) -> None:
    imgs = tmp_path / "images"
    imgs.mkdir(parents=True)

    # 1. Black-on-transparent RGBA diagram -> must NOT be flagged `blank`
    rgba_path = imgs / "transparent_diag.png"
    rgba = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle([40, 40, 360, 260], outline=(0, 0, 0, 255), width=6)
    draw.line([40, 40, 360, 260], fill=(0, 0, 0, 255), width=4)
    rgba.save(rgba_path)

    # 2. Valid SVG diagram -> must NOT be flagged `corrupt` or deleted
    svg_path = imgs / "gate.svg"
    svg_path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50"></svg>', encoding="utf-8")

    # 3. EXIF-rotated JPEG (raw 400x200 with Orientation=6 -> transposed 200x400)
    exif_path = imgs / "rotated.jpg"
    j_im = Image.new("RGB", (400, 200), (255, 255, 255))
    j_draw = ImageDraw.Draw(j_im)
    j_draw.rectangle([20, 20, 380, 180], outline=(10, 20, 30), width=5)
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> 200x400
    j_im.save(exif_path, exif=exif)

    # 4. Near-duplicate & badge_icon -> flagged for review, but safe_to_delete=False!
    main_fig = _make_diagram_png(imgs / "main.png", (600, 360), seed=7)
    near_fig = imgs / "main_near.png"
    with Image.open(main_fig) as im:
        im_c = im.copy()
        im_c.putpixel((0, 0), (245, 245, 245))
        im_c.save(near_fig)
    badge = _make_diagram_png(imgs / "badge.png", (120, 50), seed=8)

    # 5. Exact duplicate + confirmed blank junk + spaced image referenced by sibling chapter
    dup_fig = imgs / "main_dup.png"
    dup_fig.write_bytes(main_fig.read_bytes())
    blank_junk = _make_blank_png(imgs / "blank_junk.png", (300, 200))
    spaced_shared = _make_blank_png(imgs / "my shared fig.png", (300, 200))
    sibling_only = _make_diagram_png(imgs / "ch09_only.png", (500, 300), seed=9)

    ch09 = tmp_path / "ch09.md"
    ch09.write_text(
        "![](images/my shared fig.png)\n![](images/ch09_only.png)\n",
        encoding="utf-8",
    )

    ch10 = tmp_path / "ch10.md"
    ch10.write_text(
        "# Chương 10\n\n"
        "![](images/transparent_diag.png)\n\n"
        "![](images/gate.svg)\n\n"
        "![](images/rotated.jpg)\n\n"
        "![](images/main.png)\n\n"
        "![](images/main_near.png)\n\n"
        "![](images/badge.png)\n\n"
        "![](images/main_dup.png)\n\n"
        "![](images/blank_junk.png)\n\n"
        "![](<images/my shared fig.png>)\n",
        encoding="utf-8",
    )

    rep = audit_images(
        ch10, ImageAuditOptions(vault_root=tmp_path, apply=True, delete_junk=True)
    )
    by_name = {Path(it.rel_path).name: it for it in rep.items}

    # Transparent RGBA & SVG are clean and untouched
    assert not by_name["transparent_diag.png"].is_junk_candidate
    assert rgba_path.exists()
    assert not by_name["gate.svg"].is_junk_candidate
    assert "corrupt" not in by_name["gate.svg"].flags
    assert svg_path.exists()

    # EXIF transpose swapped dimensions to 200x400
    assert (by_name["rotated.jpg"].width, by_name["rotated.jpg"].height) == (200, 400)

    # Near-duplicate & badge_icon flagged but NOT auto-deleted
    assert "near_duplicate" in by_name["main_near.png"].flags
    assert by_name["main_near.png"].safe_to_delete is False
    assert near_fig.exists()
    assert "badge_icon" in by_name["badge.png"].flags
    assert by_name["badge.png"].safe_to_delete is False
    assert badge.exists()

    # Spaced shared image protected by ch09; ch09_only NOT listed in unreferenced_files
    assert spaced_shared.exists()
    assert sibling_only.resolve() not in rep.unreferenced_files

    # Blank junk deleted AND its Markdown ref removed; exact duplicate redirected to canonical `main.png`!
    assert not blank_junk.exists()
    assert not dup_fig.exists()
    updated_md = ch10.read_text(encoding="utf-8")
    assert "blank_junk.png" not in updated_md
    assert "main_dup.png" not in updated_md
    assert updated_md.count("images/main.png") == 2

    # Shared JSON report contract includes `junk_candidates` and `duplicates` lists
    d = rep.to_dict()
    assert isinstance(d["junk_candidates"], list)
    assert isinstance(d["duplicates"], list)
    assert d["junk_count"] == len(d["junk_candidates"])
    assert d["duplicate_count"] == len(d["duplicates"])


def test_llm_polish_mermaid_guard_strengthened_checks_and_checkpoint_cleanup(
    tmp_path: Path,
) -> None:
    from mineru_md.polish.llm_polish import _split_chunks_safe

    # 1. Over-greedy `<details>...mermaid` bypass is closed
    orig_details = (
        "<details><summary>Proof</summary>\n\n"
        "Important 500-word proof with ![](images/proof.png) and $$E = mc^2$$\n\n"
        "</details>\n\n"
        "```mermaid\ngraph LR\na --> a\n```\n"
    )
    ok, reasons = validate_chunk_preservation(
        orig_details, "Empty", allow_mermaid_removal=True
    )
    assert ok is False
    assert reasons

    # 2. Strengthened guard catches dropped fenced code, callout, and footnote def
    rich_chunk = (
        "## 1.1 Section\n\n"
        "Intro text with $x + y = z$ and footnote[^1].\n\n"
        "> [!example] Ví dụ 1.1\n"
        "> Nội dung ví dụ.\n\n"
        "```verilog\nmodule m; endmodule\n```\n\n"
        "[^1]: Footnote body.\n"
    )
    ok_code, r_code = validate_chunk_preservation(
        rich_chunk, rich_chunk.replace("```verilog\nmodule m; endmodule\n```", "")
    )
    assert ok_code is False and any("code" in r.lower() for r in r_code)

    ok_call, r_call = validate_chunk_preservation(
        rich_chunk, rich_chunk.replace("> [!example] Ví dụ 1.1\n> Nội dung ví dụ.", "Plain text.")
    )
    assert ok_call is False and any("callout" in r.lower() for r in r_call)

    ok_fn, r_fn = validate_chunk_preservation(
        rich_chunk, rich_chunk.replace("[^1]: Footnote body.", "")
    )
    assert ok_fn is False and any("footnote" in r.lower() for r in r_fn)

    # 3. `_split_chunks_safe` closes `x = y $$` and ignores inline ```` ```foo``` ````
    long_doc = (
        "```foo``` inline code at line start.\n\n"
        "$$\na = b\nc = d $$\n\n"
        + "\n\n".join(f"## Sec {k}\n\n" + ("word " * 80) for k in range(6))
    )
    chunks = _split_chunks_safe(long_doc, max_chars=500)
    assert len(chunks) >= 3

    # 4. `clean_before_toc` preserves YAML frontmatter & falls back to heuristic on LLM exception
    class _FailingLLM:
        def chat(self, system: str, user: str):
            raise RuntimeError("API offline")

    book_with_fm = (
        "---\ntitle: My Book\n---\n\n"
        "# Cover\n\nPreface.\n\n"
        "## Table of Contents\n\nChapter 1\n"
    )
    clean_res = clean_before_toc(_FailingLLM(), book_with_fm)
    assert clean_res.text.startswith("---\ntitle: My Book\n---\n")
    assert "## Table of Contents" in clean_res.text
    assert "# Cover" not in clean_res.text
    assert clean_res.marker and "heuristic" in clean_res.marker

    # 5. Checkpoint file is deleted on clean completion (zero vault pollution!)
    ckpt = tmp_path / ".chapter.md.llm_polish.jsonl"
    chunk = "## 1.1 Intro\n\nNội dung ngắn gọn đầy đủ chi tiết.\n"
    llm = _MockLLM([chunk.strip()])
    lp = llm_polish_markdown(
        llm,
        chunk,
        LLMPolishOptions(checkpoint_path=ckpt),
    )
    assert lp.chunks_accepted == 1
    assert lp.chunks_rejected == 0
    assert not ckpt.exists()


# --------------------------------------------------------------------------- #
# 9. Live-discovered Stage 3 regression tests (Harris & Harris Ch 1-3)
# --------------------------------------------------------------------------- #
def test_ocr_spaced_dot_headings_normalization_and_idempotency() -> None:
    raw = (
        "# Chương 2: Thiết kế Logic Tổ hợp\n\n"
        "## 2 . 1 Giới thiệu\n\n"
        "Nội dung.\n\n"
        "## 2 . 2 Mạch cơ bản\n\n"
        "## 2 . 2 . 1 Cổng logic\n\n"
        "## 2 . 2 . 1 . 1 Cổng NAND\n\n"
        "## 2 . 2 . 1 . 2 . Cổng NOR\n\n"
        "### 2 . 2 . 2 Bảng chân trị\n\n"
        "### 3.3 V Power Supply\n"
    )
    run1 = polish_markdown(raw, PolishOptions(inject_frontmatter=False))
    run2 = polish_markdown(run1.text, PolishOptions(inject_frontmatter=False))

    assert run1.text == run2.text
    assert "## 2.1 Giới thiệu" in run1.text
    assert "## 2.2 Mạch cơ bản" in run1.text
    assert "### 2.2.1 Cổng logic" in run1.text
    assert "#### 2.2.1.1 Cổng NAND" in run1.text
    assert "#### 2.2.1.2 Cổng NOR" in run1.text
    assert "### 2.2.2 Bảng chân trị" in run1.text
    # Voltage unit heading must NOT be mis-promoted to H2
    assert "### 3.3 V Power Supply" in run1.text
    assert not any("gap" in w.lower() for w in run1.warnings)


def test_docvortex_algorithm_div_and_inline_style_stripped(tmp_path: Path) -> None:
    from mineru_md.verify import verify_markdown

    raw = (
        "# Chương 1: Thuật toán\n\n"
        "## 1.1 Cộng nhị phân\n\n"
        '<div class="docvortex-algorithm" style="background-color: #f8f9fa; border: 1px solid #ddd; padding: 8px;">\n'
        "**Thuật toán 1.1:** Cộng hai số nhị phân\n\n"
        "1. Cộng từ bit LSB đến MSB.\n"
        "</div>\n\n"
        '<div class="docvortex-algorithm" style="color: blue"><div style="margin: 4px">Bước lồng nhau</div></div>\n\n'
        '<div class="docvortex-algorithm" style="color: red">Thẻ mở chưa đóng\n\n'
        '<table><tr><td colspan="2" style="text-align: center">Merged</td></tr></table>\n'
    )
    res = polish_markdown(raw, PolishOptions(frontmatter=FrontmatterOptions(title="Chương 1: Thuật toán")))
    t = res.text

    assert "docvortex-algorithm" not in t
    assert "<div" not in t and "</div>" not in t
    assert "Thẻ mở chưa đóng" in t
    assert "background-color" not in t
    assert "margin: 4px" not in t
    assert "color: red" not in t
    assert "text-align" not in t
    assert "**Thuật toán 1.1:** Cộng hai số nhị phân" in t
    assert "Bước lồng nhau" in t
    assert '<td colspan="2">Merged</td>' in t

    md_file = tmp_path / "algo.md"
    md_file.write_text(t, encoding="utf-8")
    gate = verify_markdown(md_file)
    assert gate.passed, f"verify_markdown failed on polished docvortex-algorithm: {gate.errors}"


def test_figure_grid_always_emits_trailing_blank_line(tmp_path: Path) -> None:
    imgs = tmp_path / "images"
    for idx in range(1, 6):
        _make_diagram_png(imgs / f"g{idx}.png", (480, 300), seed=100 + idx)

    raw = (
        "![](images/g1.png)\n\n"
        "(a)\n\n"
        "![](images/g2.png)\n\n"
        "(b)\n\n"
        "| Cột 1 | Cột 2 |\n"
        "| :---: | :---: |\n"
        "| 0 | 1 |\n\n"
        "![](images/g3.png)\n\n"
        "(a)\n\n"
        "![](images/g4.png)\n\n"
        "(b)\n\n"
        "![](images/g5.png)\n\n"
        "> [!example] Ví dụ 2.1\n"
        "> ![](images/g1.png)\n"
        ">\n"
        "> (a)\n"
        ">\n"
        "> ![](images/g2.png)\n"
        ">\n"
        "> (b)\n"
        "> | A | B |\n"
        "> | - | - |\n"
        "> | 1 | 0 |\n"
    )
    out1, grids = build_multipart_figure_grids(raw, base_dir=tmp_path)
    out2, grids2 = build_multipart_figure_grids(out1, base_dir=tmp_path)

    assert grids == 3
    assert grids2 == 0
    assert out1 == out2
    # Blank line separates uncaptioned grid from following GFM table
    assert "| (a) | (b) |\n\n| Cột 1 | Cột 2 |" in out1
    # Blank line separates uncaptioned grid from following standalone image
    assert "| (a) | (b) |\n\n![](images/g5.png)" in out1
    # Callout blank `>` line separates callout grid from following callout table
    assert "> | (a) | (b) |\n>\n> | A | B |" in out1


def test_audit_images_excludes_same_dir_pipeline_siblings_but_protects_real_chapters(
    tmp_path: Path,
) -> None:
    # Layout A: per-chapter directory with pipeline siblings + renamed final chapter
    book = tmp_path / "book"
    ch01_dir = book / "ch01_from_zero_to_one"
    ch02_dir = book / "ch02_combinational"
    imgs = ch01_dir / "images"
    blank_only_ch01 = _make_blank_png(imgs / "only_ch01_blank.png", (300, 200))
    shared_with_ch02 = _make_blank_png(imgs / "shared_blank.png", (300, 200))
    good_fig = _make_diagram_png(imgs / "good.png", (500, 320), seed=55)

    md_body = (
        "![](images/good.png)\n\n"
        "![](images/only_ch01_blank.png)\n\n"
        "![](images/shared_blank.png)\n"
    )
    (ch01_dir / "ch01_from_zero_to_one.md").write_text(md_body, encoding="utf-8")
    (ch01_dir / "ch01_from_zero_to_one.vi.md").write_text(md_body, encoding="utf-8")
    polished = ch01_dir / "ch01_from_zero_to_one.polished.md"
    polished.write_text(md_body, encoding="utf-8")
    renamed = ch01_dir / "Chương 01 - Từ số 0 đến số 1.md"
    renamed.write_text(
        "---\n"
        "title: \"Chương 1: Từ số 0 đến số 1\"\n"
        "aliases:\n"
        "  - ch01_from_zero_to_one.vi\n"
        "cssclasses: [textbook]\n"
        "---\n\n" + md_body,
        encoding="utf-8",
    )

    ch02_dir.mkdir(parents=True)
    (ch02_dir / "ch02_combinational.md").write_text(
        "Other chapter references ![](../ch01_from_zero_to_one/images/shared_blank.png)\n",
        encoding="utf-8",
    )

    # Auditing polished sibling: NOT falsely blocked by `.md` / `.vi.md`, but ch02 still protects shared_blank.png
    rep_pol = audit_images(polished, ImageAuditOptions(vault_root=book, apply=False))
    by_pol = {Path(it.rel_path).name: it for it in rep_pol.items}
    assert by_pol["only_ch01_blank.png"].referenced_by_other_chapters == []
    assert by_pol["only_ch01_blank.png"].safe_to_delete is True
    assert len(by_pol["shared_blank.png"].referenced_by_other_chapters) == 1
    assert "ch02_combinational.md" in by_pol["shared_blank.png"].referenced_by_other_chapters[0]
    assert by_pol["shared_blank.png"].safe_to_delete is False

    # Auditing renamed final chapter inside ch01_from_zero_to_one/: same-dir pipeline siblings excluded
    rep_ren = audit_images(renamed, ImageAuditOptions(vault_root=ch01_dir, apply=False))
    by_ren = {Path(it.rel_path).name: it for it in rep_ren.items}
    assert by_ren["only_ch01_blank.png"].referenced_by_other_chapters == []
    assert by_ren["only_ch01_blank.png"].safe_to_delete is True
    assert good_fig.exists() and blank_only_ch01.exists() and shared_with_ch02.exists()

    # Layout B: flat vault folder with pipeline siblings of ch01 AND distinct ch02.md
    flat = tmp_path / "flat_vault"
    flat_imgs = flat / "images"
    _make_blank_png(flat_imgs / "ch01_junk.png", (300, 200))
    _make_blank_png(flat_imgs / "flat_shared.png", (300, 200))
    flat_body = "![](images/ch01_junk.png)\n\n![](images/flat_shared.png)\n"
    (flat / "ch01.md").write_text(flat_body, encoding="utf-8")
    (flat / "ch01.vi.md").write_text(flat_body, encoding="utf-8")
    flat_pol = flat / "ch01.polished.md"
    flat_pol.write_text(flat_body, encoding="utf-8")
    (flat / "ch02.md").write_text("![](images/flat_shared.png)\n", encoding="utf-8")

    rep_flat = audit_images(flat_pol, ImageAuditOptions(vault_root=flat, apply=False))
    by_flat = {Path(it.rel_path).name: it for it in rep_flat.items}
    assert by_flat["ch01_junk.png"].referenced_by_other_chapters == []
    assert by_flat["ch01_junk.png"].safe_to_delete is True
    assert len(by_flat["flat_shared.png"].referenced_by_other_chapters) == 1
    assert by_flat["flat_shared.png"].safe_to_delete is False


def test_vietnamese_prefixed_exercises_polish_formatting() -> None:
    raw = (
        "# Chương 1: Mở đầu\n\n"
        "## Bài tập\n\n"
        "**Bài tập 1.1** Chuyển đổi số sau sang nhị phân.  \n"
        "**Bài tập 1.2.** Tính giá trị bù 2.\n"
        "**Bài tập 1.3**: Giải thích nguyên lý.\n\n"
        "Bài tập 1.4 Vẽ bảng chân trị.\n\n"
        "**Câu hỏi 1.5** Tại sao dùng hệ cơ số 16?\n\n"
        "a) Ý thứ nhất\n"
        "b) Ý thứ hai\n"
    )
    run1 = polish_markdown(raw, PolishOptions(inject_frontmatter=False))
    run2 = polish_markdown(run1.text, PolishOptions(inject_frontmatter=False))

    assert run1.text == run2.text
    assert "**Bài tập 1.1** Chuyển đổi số sau sang nhị phân.\n\n**Bài tập 1.2.** Tính giá trị bù 2." in run1.text
    assert "**Bài tập 1.3:** Giải thích nguyên lý." in run1.text
    assert "**Bài tập 1.4** Vẽ bảng chân trị." in run1.text
    assert "**Câu hỏi 1.5** Tại sao dùng hệ cơ số 16?" in run1.text
    assert "- **a)** Ý thứ nhất\n- **b)** Ý thứ hai" in run1.text



# --------------------------------------------------------------------------- #
# 10. Wave-1 Audit Regression Suite (P0 / P1 / P2 + Contact Sheet + Flagged)
# --------------------------------------------------------------------------- #
def test_p0_double_equals_preserved_in_prose_gfm_html_code_and_indented_list_code() -> None:
    raw = (
        "# Chương 6: Kiến trúc RISC-V\n\n"
        "| Lệnh | Điều kiện | Mô tả |\n"
        "| --- | --- | --- |\n"
        "| beq | rs1 == rs2 | branch if x[rs1] == x[rs2] |\n\n"
        "Biểu thức SystemVerilog: assign y = (sel == 2'b00) ? a : (sel == 2'b01) ? b : c;\n\n"
        "Biểu thức C gọn: if (a==0 && b==1) return 1;\n\n"
        "Bảng colspan có HTML code:\n\n"
        "<table>"
        "<tr><td colspan=\"2\">Header</td></tr>"
        "<tr><td><code>a == 0</code></td><td><code>b == 1</code></td></tr>"
        "</table>\n\n"
        "- Bước 1:\n\n"
        "    ```c\n"
        "    if (a == 0 && b == 1) {\n\n"
        "        printf(\"EQ(1) SiO2 $100\");\n"
        "    }\n"
        "    ```\n\n"
        "Khối code thụt lề 4 dấu cách:\n\n"
        "    if (x == 0 && y == 1) {\n"
        "        // EQ(2.1) SiO2 $50\n"
        "    }\n\n"
        "Đoạn văn có ==nhấn mạnh thật== và ==highlight==.\n"
    )
    opts = PolishOptions(inject_frontmatter=False)
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)
    t = run1.text

    assert run1.text == run2.text
    assert "| beq | rs1 == rs2 | branch if x[rs1] == x[rs2] |" in t
    assert "assign y = (sel == 2'b00) ? a : (sel == 2'b01) ? b : c;" in t
    assert "if (a==0 && b==1) return 1;" in t
    assert "<code>a == 0</code>" in t
    assert "<code>b == 1</code>" in t
    assert 'printf("EQ(1) SiO2 $100");' in t
    assert "if (a == 0 && b == 1) {" in t
    assert "// EQ(2.1) SiO2 $50" in t
    assert "if (x == 0 && y == 1) {" in t
    assert "==nhấn mạnh thật==" not in t and "nhấn mạnh thật" in t
    assert "==highlight==" not in t and "và highlight." in t


def test_p0_callout_fenced_code_idempotency(tmp_path: Path) -> None:
    from mineru_md.verify import verify_markdown

    raw = (
        "# Chương 4: SystemVerilog\n\n"
        "## Ví dụ 4.1 Bộ cộng\n\n"
        "Xem mô-đun sau:\n\n"
        "```systemverilog\n"
        "module adder(input logic a, input logic b, output logic y);\n\n"
        "  assign y = a + b;\n"
        "endmodule\n"
        "```\n\n"
        "**Lời giải:** Ngõ ra `y` bằng tổng `a + b`.\n"
    )
    opts = PolishOptions(frontmatter=FrontmatterOptions(title="Chương 4: SystemVerilog"))
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)

    assert run1.text == run2.text
    assert "> [!example] Ví dụ 4.1 Bộ cộng\n" in run1.text
    assert (
        "> ```systemverilog\n"
        "> module adder(input logic a, input logic b, output logic y);\n"
        ">\n"
        ">   assign y = a + b;\n"
        "> endmodule\n"
        "> ```\n"
    ) in run1.text
    assert "> **Lời giải:** Ngõ ra `y` bằng tổng `a + b`." in run1.text

    md_file = tmp_path / "callout_code.md"
    md_file.write_text(run1.text, encoding="utf-8")
    gate = verify_markdown(md_file)
    assert gate.passed, f"verify_markdown failed on callout fenced code: {gate.errors}"


def test_p0_currency_vs_math_and_single_line_html_table(tmp_path: Path) -> None:
    from mineru_md.verify import verify_markdown

    raw_math = (
        "Xét số lẻ $2k + 1$ và $2m - 1$ cùng chu kỳ $4t + 1$ hoặc $8b + 4$.\n"
        "Giá trị $2k$ và $3t$ và $4b$ trong vòng lặp.\n"
        "Tổng phân số là $1/2 + 1/4$ và $2/n - 1$.\n"
        "The chip costs $100 and runs at $f = 2$ GHz.\n"
        "Costs <b>$100</b> or <b>$50</b>.\n"
    )
    out, count = escape_currency_dollars(raw_math)
    assert "Xét số lẻ $2k + 1$ và $2m - 1$ cùng chu kỳ $4t + 1$ hoặc $8b + 4$." in out
    assert "Giá trị $2k$ và $3t$ và $4b$ trong vòng lặp." in out
    assert "Tổng phân số là $1/2 + 1/4$ và $2/n - 1$." in out
    assert r"The chip costs \$100 and runs at $f = 2$ GHz." in out
    assert r"Costs <b>\$100</b> or <b>\$50</b>." in out
    assert count == 3

    # Single-line HTML table with currency `$10` and `$20` separated by `x = 1`
    html_tbl_doc = (
        "# Chương 1: Chi phí\n\n"
        "<table><tr><td>Loại</td><td>Thông số</td><td>Giá</td></tr>"
        "<tr><td>$10</td><td>x = 1</td><td>$20</td></tr></table>\n"
    )
    opts = PolishOptions(frontmatter=FrontmatterOptions(title="Chương 1: Chi phí"))
    run1 = polish_markdown(html_tbl_doc, opts)
    run2 = polish_markdown(run1.text, opts)

    assert run1.text == run2.text
    assert r"| \$10 | x = 1 | \$20 |" in run1.text
    assert r"\mid" not in run1.text

    md_file = tmp_path / "single_line_tbl.md"
    md_file.write_text(run1.text, encoding="utf-8")
    gate = verify_markdown(md_file)
    assert gate.passed, f"verify_markdown failed on single-line currency table: {gate.errors}"

    # Direct pre-existing GFM table with unescaped currency must never collapse columns
    raw_gfm = (
        "| Loại | Thông số | Giá |\n"
        "| --- | --- | --- |\n"
        "| $10 | x = 1 | $20 |\n"
    )
    res_gfm = convert_tables_in_markdown(raw_gfm)
    assert "| $10 | x = 1 | $20 |" in res_gfm.text
    assert r"\mid" not in res_gfm.text


def test_p0_safe_rename_unqualified_relative_links_special_names_and_yaml_commas(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    book_a = vault / "BookA"
    book_b = vault / "BookB"
    book_a.mkdir(parents=True)
    book_b.mkdir(parents=True)

    ch1_a = book_a / "ch01.md"
    ch1_b = book_b / "ch01.md"
    ch1_a.write_text("# Ch1 A\n", encoding="utf-8")
    ch1_b.write_text("# Ch1 B\n", encoding="utf-8")

    idx_a = book_a / "Index.md"
    idx_a.write_text(
        "Rel: [Ch1](ch01.md) WikiCI: [[CH01]] WikiExtCI: [[CH01.MD|Alias]]\n",
        encoding="utf-8",
    )
    idx_b = book_b / "Index.md"
    idx_b.write_text(
        "Unrelated rel: [Ch1](ch01.md) Unrelated wiki: [[ch01]]\n",
        encoding="utf-8",
    )

    rep = safe_rename_with_backlinks(ch1_a, "Chương 01.md", vault_root=vault, dry_run=False)
    assert rep.applied is True
    assert idx_a.read_text(encoding="utf-8") == (
        "Rel: [Ch1](Chương%2001.md) WikiCI: [[Chương 01]] WikiExtCI: [[Chương 01.md|Alias]]\n"
    )
    # BookB's unqualified `[Ch1](ch01.md)` and local `[[ch01]]` MUST stay untouched!
    assert idx_b.read_text(encoding="utf-8") == (
        "Unrelated rel: [Ch1](ch01.md) Unrelated wiki: [[ch01]]\n"
    )

    # Parens and apostrophes in filenames
    paren_file = book_a / "Ch1 (Rev 2).md"
    apos_file = book_a / "O'Reilly.md"
    paren_file.write_text("# Rev 2\n", encoding="utf-8")
    apos_file.write_text("# O'Reilly\n", encoding="utf-8")
    refs = book_a / "Refs.md"
    refs.write_text(
        "See [Rev](Ch1 (Rev 2).md) and [Pub](O'Reilly.md \"Title\").\n",
        encoding="utf-8",
    )

    rep_p = safe_rename_with_backlinks(paren_file, "Ch1_Rev2.md", vault_root=vault, dry_run=False)
    assert rep_p.backlink_count == 1
    rep_a = safe_rename_with_backlinks(apos_file, "OReilly.md", vault_root=vault, dry_run=False)
    assert rep_a.backlink_count == 1
    assert refs.read_text(encoding="utf-8") == (
        'See [Rev](Ch1_Rev2.md) and [Pub](OReilly.md "Title").\n'
    )

    # Scalar YAML strings containing commas must NOT be split
    yaml_doc = (
        "---\n"
        'title: "Test"\n'
        'authors: "Smith, Jr."\n'
        'aliases: "Weste, Harris - Ch10"\n'
        "---\n\n"
        "# Test\n"
    )
    _, meta = ensure_frontmatter(yaml_doc)
    assert meta["authors"] == ["Smith, Jr."]
    assert "Weste, Harris - Ch10" in meta["aliases"]
    assert "Weste" not in meta["aliases"]


def test_p1_captions_bold_terms_prose_guards_appendix_and_6panel_grid(tmp_path: Path) -> None:
    imgs = tmp_path / "images"
    for idx in range(1, 7):
        _make_diagram_png(imgs / f"p{idx}.png", (420, 280), seed=20 + idx)

    # 1. Trailing `**bold**` in table & figure captions + Appendix numbers + prose guards
    tbl_src = (
        "**Bảng 10.1:** Độ trễ của **CMOS**\n\n"
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n\n"
        "Bảng 10.2 trình bày các tham số chi tiết.\n\n"
        "| C | D |\n| --- | --- |\n| 3 | 4 |\n\n"
        "BẢNG A.1 Bảng tra cứu phụ lục\n\n"
        "| K | V |\n| --- | --- |\n| x | y |\n"
    )
    res_tbl = convert_tables_in_markdown(tbl_src)
    assert "**Bảng 10.1:** Độ trễ của **CMOS**" in res_tbl.text
    assert "Bảng 10.2 trình bày các tham số chi tiết." in res_tbl.text
    assert "**Bảng 10.2:**" not in res_tbl.text
    assert "**Bảng A.1:** Bảng tra cứu phụ lục" in res_tbl.text

    fig_src = (
        "![](images/p1.png)\n\n"
        "**Hình 10.1:** Sơ đồ mạch **CMOS**\n\n"
        "**Hình 10.2:** Mã nguồn **RISC-V**\n\n"
        "![](images/p2.png)\n\n"
        "HÌNH A.1 Phụ lục sơ đồ\n\n"
        "![](images/p3.png)\n\n"
        "HÌNH e9.1 Phụ lục điện tử\n\n"
        "![](images/p4.png)\n\n"
        "HÌNH eC.2 Sơ đồ mở rộng\n"
    )
    fig_out1, _ = normalize_images_and_captions(fig_src, base_dir=tmp_path)
    fig_out2, _ = normalize_images_and_captions(fig_out1, base_dir=tmp_path)
    assert fig_out1 == fig_out2
    assert "*Hình 10.1: Sơ đồ mạch **CMOS***" in fig_out1
    assert "*Hình 10.2: Mã nguồn **RISC-V***" in fig_out1
    assert "*Hình A.1: Phụ lục sơ đồ*" in fig_out1
    assert "*Hình e9.1: Phụ lục điện tử*" in fig_out1
    assert "*Hình eC.2: Sơ đồ mở rộng*" in fig_out1

    # 2. 6-panel `(a)-(f)` figure builds ONE 2x3 grid + prose guard after uncaptioned grid
    six_panel = (
        "![](images/p1.png)\n\n(a)\n\n"
        "![](images/p2.png)\n\n(b)\n\n"
        "![](images/p3.png)\n\n(c)\n\n"
        "![](images/p4.png)\n\n(d)\n\n"
        "![](images/p5.png)\n\n(e)\n\n"
        "![](images/p6.png)\n\n(f)\n"
        "HÌNH 10.9 Sáu trạng thái mạch\n\n"
        "![](images/p1.png)\n\n(a)\n\n"
        "![](images/p2.png)\n\n(b)\n\n"
        "Hình 10.10 minh họa mối quan hệ giữa hai cấu hình.\n"
    )
    grid_out, n_grids = build_multipart_figure_grids(six_panel, base_dir=tmp_path)
    assert n_grids == 2
    assert "| (a) | (b) | (c) |" in grid_out
    assert "| (d) | (e) | (f) |" in grid_out
    assert "*Hình 10.9: Sáu trạng thái mạch*" in grid_out
    assert "Hình 10.10 minh họa mối quan hệ giữa hai cấu hình." in grid_out
    assert "*Hình 10.10:" not in grid_out


def test_p1_table_math_parallel_display_nested_bq_links_and_21_tag_envs(tmp_path: Path) -> None:
    from mineru_md.verify import verify_markdown

    # 1. Parallel `||`, norm `||x||`, display `$$|x|$$`, `{c|c}`, nested bq, `<a href>`
    raw_tbl = (
        "# Chương 3: Mạch tương tự\n\n"
        "<table>"
        "<tr><td>Mục</td><td>Biểu thức</td><td>Tài liệu</td></tr>"
        "<tr><td>Song song</td><td>$R_1 || R_2$</td><td><a href=\"https://example.com/spec\">Datasheet</a></td></tr>"
        "<tr><td>Chuẩn</td><td>$||x||_2$</td><td>ok</td></tr>"
        "<tr><td>Trị tuyệt đối</td><td>$$|x|$$</td><td>ok</td></tr>"
        "</table>\n\n"
        "> > | Abs | Expr |\n"
        "> > | :---: | :---: |\n"
        "> > | A | $|x|$ |\n"
        "> > | B | $$|y|$$ |\n"
        "> > | C | $\\begin{array}{c|c} a & b \\end{array}$ |\n"
    )
    opts = PolishOptions(frontmatter=FrontmatterOptions(title="Chương 3: Mạch tương tự"))
    run1 = polish_markdown(raw_tbl, opts)
    run2 = polish_markdown(run1.text, opts)
    assert run1.text == run2.text
    assert r"$R_1 \parallel R_2$" in run1.text
    assert r"$\Vert x \Vert_2$" in run1.text
    assert r"$$\lvert x \rvert$$" in run1.text
    assert "[Datasheet](https://example.com/spec)" in run1.text
    assert r"> > | A | $\lvert x \rvert$ |" in run1.text
    assert r"> > | B | $$\lvert y \rvert$$ |" in run1.text
    assert r"> > | C | $\begin{array}{c\|c} a & b \end{array}$ |" in run1.text

    # 2. All 21 KaTeX/Gate-1 banned environments move `\tag` cleanly outside `\end{env}`
    all_21_envs = [
        "aligned", "cases", "dcases", "rcases", "drcases", "array", "align*",
        "gathered", "split", "alignedat", "matrix", "pmatrix", "bmatrix",
        "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix", "subarray", "CD",
        "gather*", "equation*",
    ]
    blocks = []
    for idx, env in enumerate(all_21_envs, start=1):
        colspec = "{cc}" if env == "array" else ""
        body = f"\n\\begin{{{env}}}{colspec}\nx = {idx} \\tag{{{idx}}}\n\\end{{{env}}}\n"
        moved_body, moved_cnt = move_tag_outside_environments(body)
        assert moved_cnt == 1, f"Failed to move \\tag outside {env}"
        assert f"\\end{{{env}}} \\tag{{{idx}}}" in moved_body
        blocks.append(f"$${moved_body}$$")

    # Also verify `\texttt`/`\textsf`/`\mbox`, `<a href="SiO2.html">`, `EQ(0)`, algebraic `$\mu m$`
    math_edge = (
        "$$\n\\texttt{0 1 0 1} + \\textsf{2 3} + \\mbox{4 5}\n$$\n\n"
        'Link <a href="SiO2.html">oxide</a>, bit check EQ(0), friction $\\mu m g$ and Laplace $\\mu s$.\n'
    )
    res_edge = fix_math_and_ocr(math_edge).text
    assert r"\texttt{0 1 0 1}" in res_edge
    assert r"\textsf{2 3}" in res_edge
    assert r"\mbox{4 5}" in res_edge
    assert '<a href="SiO2.html">oxide</a>' in res_edge
    assert "EQ(0)" in res_edge
    assert r"$\mu m g$" in res_edge
    assert r"$\mu s$" in res_edge

    md_file = tmp_path / "tables_and_tags.md"
    md_file.write_text(run1.text + "\n" + "\n\n".join(blocks) + "\n", encoding="utf-8")
    gate = verify_markdown(md_file)
    assert gate.passed, f"verify_markdown failed on tables + 21 tag envs: {gate.errors}"


def test_p1_rules_spans_footnotes_headings_exercises_artifacts_and_floating_figs() -> None:
    from mineru_md.polish import detect_floating_figures, iter_inline_math_spans

    # 1. SpanMasker: display math backticks, `\$$` escaped dollar, CRLF blank line
    disp_quotes = r"$$\text{``hello''} + \text{``world''}$$"
    sm_disp = SpanMasker(mask_display_math=True)
    sm_disp.mask(disp_quotes)
    assert [sp.kind for sp in sm_disp.spans] == ["display_math"]
    sm_code = SpanMasker(mask_display_math=False)
    sm_code.mask(disp_quotes)
    assert sm_code.spans == []

    esc_line = r"Chi phí \$$ T _ {c} $ triệu."
    spans = iter_inline_math_spans(esc_line)
    assert len(spans) == 1
    assert esc_line[spans[0][0] : spans[0][1]] == "$ T _ {c} $"
    assert r"Chi phí \$$T_{c}$ triệu." in fix_math_and_ocr(esc_line).text

    crlf_src = "Unclosed `backtick\r\n\r\nNext para with `code`."
    sm_crlf = SpanMasker()
    masked_crlf = sm_crlf.mask(crlf_src)
    assert "Next para with " in masked_crlf
    assert len(sm_crlf.spans) == 1 and sm_crlf.spans[0].content == "`code`"

    # 2. Footnotes (`## Tài liệu tham khảo`, `V<sup>2</sup>`, `I<sup>2</sup>R`),
    #    headings (`## Problems` under Pitfalls, `### 2.4 Gbps`),
    #    exercises (`3.3 µm`, `A)`), and standalone numbers (`42`, `2024`)
    doc = (
        "# Chương 10: Tổng hợp\n\n"
        "### 2.4 Gbps SerDes Link\n\n"
        "Công suất $P$ tỷ lệ với V<sup>2</sup> và I<sup>2</sup>R, chú thích<sup>1</sup>.\n\n"
        "Đoạn văn trước đáp án:\n\n"
        "42\n\n"
        "Năm xuất bản:\n\n"
        "2024\n\n"
        "Đoạn văn sau năm xuất bản.\n\n"
        "## 10.8 Pitfalls and Fallacies\n\n"
        "## Ignoring Metastability\n\n"
        "Always synchronize async inputs.\n\n"
        "## Problems\n\n"
        "10.1 Tính chiều dài kênh:\n"
        "3.3 µm là giá trị chuẩn trong bài này.\n\n"
        "A) Phương án A\n"
        "B) Phương án B\n\n"
        "## Tài liệu tham khảo\n\n"
        "[1] Weste & Harris, CMOS VLSI Design.\n\n"
        "[^1]: Chú thích hợp lệ.\n"
    )
    res = polish_markdown(doc, PolishOptions(inject_frontmatter=False))
    t = res.text

    assert "### 2.4 Gbps SerDes Link" in t
    assert "V<sup>2</sup>" in t
    assert "I<sup>2</sup>R" in t
    assert "chú thích[^1]." in t
    assert "\n42\n" in t
    assert "\n2024\n" in t
    assert "### Ignoring Metastability" in t
    assert "## Problems" in t and "### Problems" not in t
    assert "**10.1.** Tính chiều dài kênh:" in t
    assert "3.3 µm là giá trị chuẩn trong bài này." in t
    assert "**3.3.**" not in t
    assert "- **A)** Phương án A" in t
    assert "- **B)** Phương án B" in t
    assert "[1] Weste & Harris, CMOS VLSI Design." in t
    assert "[^1]: Weste & Harris" not in t

    # 3. Floating figures: bold lead-in, callout figure, list figure, Appendix caption
    float_doc = (
        "**Lưu ý:** Khi điện áp đầu vào vượt ngưỡng\n\n"
        "![](images/f1.png)\n\n"
        "*Hình A.1: Đặc tuyến phụ lục*\n\n"
        "mạch chuyển sang vùng bão hòa.\n\n"
        "> [!example] Ví dụ 1.1\n"
        "> Ta thấy rằng dòng điện trong nhánh này\n"
        ">\n"
        "> ![](images/f2.png)\n"
        ">\n"
        "> *Hình e9.1: Mạch nhánh*\n"
        ">\n"
        "> tăng tuyến tính theo điện áp.\n\n"
        "- Bước đầu tiên xét trường hợp điện trở nguồn\n\n"
        "- ![](images/f3.png)\n\n"
        "giảm xuống dưới 50 Ohm.\n"
    )
    ff = detect_floating_figures(float_doc)
    assert len(ff) == 3


def test_p1_images_audit_resolved_paths_repeated_refs_fragment_nfd_contact_sheet_and_flagged_only(
    tmp_path: Path,
) -> None:
    import unicodedata

    vault = tmp_path / "vault"
    ch01 = vault / "ch01"
    ch02 = vault / "ch02"

    # Same basename `001.jpg` in two DIFFERENT chapters
    ch01_junk = _make_blank_png(ch01 / "images" / "001.jpg", (300, 200))
    _make_diagram_png(ch02 / "images" / "001.jpg", (500, 320), seed=31)

    good_img = _make_diagram_png(ch01 / "images" / "good.png", (600, 360), seed=32)
    tiny_img = _make_diagram_png(ch01 / "images" / "tiny.png", (48, 48), seed=33)
    badge_img = _make_diagram_png(ch01 / "images" / "badge.png", (120, 50), seed=34)
    svg_img = ch01 / "images" / "diag.svg"
    svg_img.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="60" height="40"></svg>', encoding="utf-8")

    # NFD filename on disk (Windows NTFS stores exact codepoints), referenced in NFC in Markdown
    nfd_name = unicodedata.normalize("NFD", "hình_mạch.png")
    nfc_name = unicodedata.normalize("NFC", "hình_mạch.png")
    _make_diagram_png(ch01 / "images" / nfd_name, (500, 320), seed=35)

    (ch02 / "ch02.md").write_text("![](images/001.jpg)\n", encoding="utf-8")
    ch01_md = ch01 / "ch01.md"
    ch01_md.write_text(
        "![](images/good.png)\n\n"
        "![](images/good.png#dark)\n\n"
        "![](images/good.png?v=2)\n\n"
        f"![](images/{nfc_name})\n\n"
        "![](images/001.jpg)\n\n"
        "![](images/tiny.png)\n\n"
        "![](images/badge.png)\n\n"
        "![](images/diag.svg)\n\n"
        "![](images/missing_fig.png)\n",
        encoding="utf-8",
    )

    rep = audit_images(ch01_md, ImageAuditOptions(vault_root=vault, apply=False))

    # 1. `ch01/images/001.jpg` NOT falsely blocked by unrelated `ch02/images/001.jpg`!
    it_001 = [it for it in rep.items if Path(it.rel_path).name == "001.jpg"][0]
    assert it_001.referenced_by_other_chapters == []
    assert it_001.safe_to_delete is True

    # 2. Repeated refs to `images/good.png` (including `#dark` and `?v=2`) are ALL valid & non-junk!
    good_items = [it for it in rep.items if Path(it.rel_path).name == "good.png"]
    assert len(good_items) == 3
    for gi in good_items:
        assert gi.exists is True
        assert gi.flags == []
        assert gi.is_junk_candidate is False
        assert gi.safe_to_delete is False

    # 3. NFC link resolves NFD file on disk!
    nfd_items = [it for it in rep.items if unicodedata.normalize("NFC", Path(it.rel_path).name) == nfc_name]
    assert len(nfd_items) == 1
    assert nfd_items[0].exists is True

    # 4. `to_dict(flagged_only=True)` vs `to_dict(flagged_only=False)`
    full_d = rep.to_dict(flagged_only=False)
    flagged_d = rep.to_dict(flagged_only=True)
    assert full_d["flagged_only"] is False
    assert flagged_d["flagged_only"] is True
    assert len(full_d["items"]) == 9
    assert len(flagged_d["items"]) == 4  # 001.jpg (blank), tiny.png, badge.png, missing_fig.png
    assert all(it["flags"] for it in flagged_d["items"])

    # 5. `build_audit_contact_sheet` generates valid PNG & JPEG sheets
    sheet_png = build_audit_contact_sheet(
        rep, tmp_path / "out" / "flagged_sheet.png", flagged_only=True, columns=2
    )
    assert sheet_png is not None and sheet_png.is_file()
    with Image.open(sheet_png) as im_png:
        assert im_png.width > 200 and im_png.height > 200

    sheet_jpg = build_audit_contact_sheet(
        rep, tmp_path / "out" / "all_sheet.jpg", flagged_only=False, columns=3
    )
    assert sheet_jpg is not None and sheet_jpg.is_file()
    with Image.open(sheet_jpg) as im_jpg:
        assert im_jpg.format == "JPEG"
        assert im_jpg.width > 300 and im_jpg.height > 200

    # 6. `build_audit_contact_sheet` returns None when zero flagged images exist
    clean_md = ch01 / "clean.md"
    clean_md.write_text("![](images/good.png)\n", encoding="utf-8")
    clean_rep = audit_images(clean_md, ImageAuditOptions(vault_root=vault, apply=False))
    assert build_audit_contact_sheet(clean_rep, tmp_path / "out" / "empty.png", flagged_only=True) is None
    assert not (tmp_path / "out" / "empty.png").exists()
    assert ch01_junk.exists() and good_img.exists() and tiny_img.exists() and badge_img.exists()


# --------------------------------------------------------------------------- #
# 11. Wave-1 Forensic Polish Upgrades (HTML leaks, Footnotes, GFM Alignment,
#     Code Block Normalizer, Uniform Examples/Exercises/Captions, Code-Box Audit)
# --------------------------------------------------------------------------- #
def test_raw_html_inline_tags_small_footnotes_and_thin_spaces_idempotent(tmp_path: Path) -> None:
    from mineru_md.verify import verify_markdown

    raw = (
        "# Chương 2: Thiết kế Logic Tổ hợp\n\n"
        "## 2.1 Khái niệm cơ bản\n\n"
        "Đoạn văn có <strong>đậm</strong>, <em>nghiêng</em>, <u>gạch chân</u>, "
        "khoảng\u2009\u2009mỏng và công thức *t*<em><sub>pd</sub></em> cùng "
        "**funct7**<strong><sub>5</sub></strong> và "
        "***ALUControl***<strong><sub>1</sub></strong>**:0**.\n\n"
        "Mạch này dùng mô phỏng<sup>1</sup> với công suất 10<sup>2</sup> mW "
        "và có tham chiếu<sup>2</sup>.\n\n"
        '<small><span class="docvortex-page-footnote" data-block-type="page_footnote" '
        'style="color:#6b7280"><sup>1</sup>Đèn đen, bánh Twinkie và bia.</span></small>\n\n'
        "<small>2\u2009\u2009Mô phỏng bằng ModelSim phiên bản 10.3c.</small>\n\n"
        "<small>3\u2009\u2009Ghi chú mồ côi không có tham chiếu trong văn bản.</small>\n\n"
        "1. Bước một trong danh sách.\n\n"
        "<small><sup>4</sup>Ghi chú giữa danh sách có tham chiếu.</small>\n\n"
        "2. Bước hai có tham chiếu<sup>4</sup> và giữ nguyên code `<strong>giữ</strong>`.\n\n"
        "<table>\n"
        '<tr><td colspan="2"><strong>Giữ trong bảng HTML</strong></td></tr>\n'
        "<tr><td>A</td><td>B</td></tr>\n"
        "</table>\n"
    )
    opts = PolishOptions(frontmatter=FrontmatterOptions(title="Chương 2: Thiết kế Logic Tổ hợp"))
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)
    t = run1.text

    # 100% 2-pass idempotency
    assert run1.text == run2.text
    # Inline HTML tags converted cleanly outside code & preserved HTML tables
    assert "**đậm**" in t
    assert "*nghiêng*" in t
    assert "gạch chân" in t and "<u>" not in t
    assert "khoảng mỏng" in t
    assert "\u2009" not in t
    assert "$t_{pd}$" in t
    assert "**funct7**<sub>5</sub>" in t
    assert "***ALUControl***<sub>1:0</sub>" in t
    assert "****" not in t
    # Code & preserved HTML table protected
    assert "`<strong>giữ</strong>`" in t
    assert '<td colspan="2"><strong>Giữ trong bảng HTML</strong></td>' in t
    # `<small>` completely eliminated: matched -> `[^N]:` at EOF, orphaned -> blockquote
    assert "<small" not in t.lower() and "</small>" not in t.lower()
    assert "mô phỏng[^1]" in t
    assert "10<sup>2</sup> mW" in t  # scientific exponent preserved!
    assert "tham chiếu[^2]" in t
    assert "tham chiếu[^4]" in t
    assert "[^1]: Đèn đen, bánh Twinkie và bia." in t
    assert "[^2]: Mô phỏng bằng ModelSim phiên bản 10.3c." in t
    assert "[^4]: Ghi chú giữa danh sách có tham chiếu." in t
    assert "> *Ghi chú 3:* Ghi chú mồ côi không có tham chiếu trong văn bản." in t

    md_file = tmp_path / "html_footnotes.md"
    md_file.write_text(t, encoding="utf-8")
    gate = verify_markdown(md_file)
    # Only `no_raw_html_inline_tags` should fail (flagging preserved raw `<sub>`/`<sup>` tags);
    # zero `<small>`/`<strong>`/`<em>`/`<u>` leaks and all other checks must pass.
    failed_errs = {c.name: c for c in gate.checks if not c.passed and c.severity == "error"}
    assert set(failed_errs.keys()) == {"no_raw_html_inline_tags"}
    assert all(
        any(tag in d.lower() for tag in ("<sub>", "</sub>", "<sup>", "</sup>"))
        for d in failed_errs["no_raw_html_inline_tags"].details
    )


def test_gfm_bare_separator_auto_alignment_idempotent() -> None:
    raw = (
        "# Chương 2: Bảng chân trị\n\n"
        "| A | B | Y | Giải thích chi tiết cho trạng thái đầu ra của cổng |\n"
        "| --- | --- | --- | --- |\n"
        "| 0 | 0 | 0 | Cả hai đầu vào đều ở mức thấp nên đầu ra bằng không |\n"
        "| 0 | 1 | 0 | Chỉ một đầu vào ở mức cao nên cổng AND xuất mức thấp |\n"
        "| 1 | 1 | 1 | Cả hai đầu vào đều ở mức cao nên đầu ra bằng một |\n\n"
        "Bảng đã có căn lề tường minh phải giữ nguyên:\n\n"
        "| Col1 | Col2 |\n"
        "| :--- | ---: |\n"
        "| 0 | 1 |\n\n"
        "> [!example] Ví dụ 2.1\n"
        "> | X | Y |\n"
        "> | --- | --- |\n"
        "> | 0 | 1 |\n"
    )
    opts = PolishOptions(inject_frontmatter=False)
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)

    assert run1.text == run2.text
    assert "| :---: | :---: | :---: | :--- |" in run1.text
    assert "| :--- | ---: |" in run1.text
    assert "> | :---: | :---: |" in run1.text
    assert run1.stats.get("gfm_tables_aligned", 0) == 2


def test_horizontal_2col_sv_vhdl_splitter_with_trapped_heading_and_prose() -> None:
    from mineru_md.polish.rules import normalize_code_blocks

    raw = (
        "# Chương 4: HDL\n\n"
        "```vhdl\n"
        "HDL Example 4.19 RESETTABLE ENABLED REGISTER\n"
        " SystemVerilog                                                 VHDL\n"
        " module flopenr(input logic     clk,                           library IEEE; use IEEE.STD_LOGIC_1164.all;\n"
        "               input logic      reset,\n"
        "               input logic      en,                            entity flopenr is\n"
        "               input logic [3:0] d,                             port(clk,\n"
        "               output logic [3:0] q);                                reset,\n"
        "                                                                     en: in \u2009\u2009STD_LOGIC;\n"
        "  // asynchronous reset                                              d: in STD_LOGIC_VECTOR(3 downto 0);\n"
        "  always_ff @(posedge clk, posedge reset)                            q: out STD_LOGIC_VECTOR(3 downto 0));\n"
        "    if     (reset) q <= 4'b0;                                  end;\n"
        "    else if (en)  q <= d;\n"
        " endmodule                                                     architecture asynchronous of flopenr is\n"
        "                                                               –– asynchronous reset\n"
        " Notice that the always_ff block uses a nonblocking            begin\n"
        " assignment for flip-flops. This idiom is standard              process(clk, reset) begin\n"
        " across all synchronous designs in SystemVerilog.                 if reset then\n"
        "                                                                   q <= \"0000\";\n"
        "                                                                  elsif rising_edge(clk) then\n"
        "                                                                    if en then\n"
        "                                                                     q <= d;\n"
        "                                                                    end if;\n"
        "                                                                  end if;\n"
        "                                                                end process;\n"
        "                                                               end;\n"
        "                                                               In VHDL, rising_edge(clk) detects the clock edge\n"
        "                                                               cleanly for synchronous flip-flops.\n"
        "```\n"
    )
    out1, stats1, _ = normalize_code_blocks(raw)
    out2, _, _ = normalize_code_blocks(out1)

    assert out1 == out2
    assert stats1["code_blocks_split"] == 1
    # Trapped heading hoisted OUTSIDE the fence as H4
    assert "#### Ví dụ HDL 4.19: RESETTABLE ENABLED REGISTER\n\n```systemverilog\n" in out1
    assert "```vhdl\nlibrary IEEE; use IEEE.STD_LOGIC_1164.all;" in out1
    # OCR cleaned inside split blocks
    assert "\u2009" not in out1
    assert "-- asynchronous reset" in out1
    assert "\u2013\u2013" not in out1
    # Trailing English prose separated cleanly OUTSIDE both fences
    after_vhdl = out1.rsplit("```", 1)[-1]
    assert "Notice that the always_ff block uses a nonblocking" in after_vhdl
    assert "In VHDL, rising_edge(clk) detects the clock edge" in after_vhdl
    # Full polish 2-pass idempotency
    p1 = polish_markdown(raw, PolishOptions(inject_frontmatter=False))
    p2 = polish_markdown(p1.text, PolishOptions(inject_frontmatter=False))
    assert p1.text == p2.text


def test_vertical_stacked_dual_language_splitter_sv_vhdl_and_c_riscv() -> None:
    raw = (
        "# Chương 5 & 6: Mã nguồn\n\n"
        "## Ví dụ HDL 5.1 Bộ cộng\n\n"
        "```vhdl\n"
        "SystemVerilog\n"
        "module adder #(parameter N = 8)\n"
        "  (input logic [N–1:0] a, b,\n"
        "   output logic [N–1:0] s);\n"
        "  assign s = a + b;\n"
        "endmodule\n\n"
        "VHDL\n"
        "library IEEE; use IEEE.STD_LOGIC_1164.ALL;\n"
        "entity adder is\n"
        "  port(a, b: in STD_LOGIC_VECTOR(N–1 downto 0);\n"
        "       s: out STD_LOGIC_VECTOR(N–1 downto 0));\n"
        "end;\n"
        "```\n\n"
        "## Ví dụ mã 6.15 Câu lệnh if\n\n"
        "```txt\n"
        "High-Level Code\n"
        "if (apples = = oranges)\n"
        "    f = g + h;\n"
        "RISC-V Assembly Code\n"
        "# s0 = apples, s1 = oranges\n"
        "    bne s0, s1, L1\n"
        "    add s2, s3, s4\n"
        "L1:\n"
        "```\n"
    )
    opts = PolishOptions(inject_frontmatter=False)
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)
    t = run1.text

    assert run1.text == run2.text
    assert run1.stats["code_blocks_split"] == 2
    # Headings standardized to H4
    assert "#### Ví dụ HDL 5.1: Bộ cộng" in t
    assert "#### Ví dụ mã 6.15: Câu lệnh if" in t
    # Cleanly split into paired fences without redundant language header lines
    assert "```systemverilog\nmodule adder #(parameter N = 8)" in t
    assert "[N-1:0]" in t
    assert "```vhdl\nlibrary IEEE; use IEEE.STD_LOGIC_1164.ALL;" in t
    assert "(N-1 downto 0)" in t
    assert "```c\nif (apples == oranges)" in t
    assert "```riscv\n# s0 = apples, s1 = oranges" in t
    assert "\nSystemVerilog\n" not in t
    assert "\nHigh-Level Code\n" not in t
    assert "\nRISC-V Assembly Code\n" not in t


def test_code_language_reclassifier_and_ocr_hygiene_preserves_real_languages() -> None:
    raw = (
        "# Chương 7: Reclassify\n\n"
        "```javascript\n"
        "y <= d1 when (s='1') else d0;\n"
        "```\n\n"
        "```javascript\n"
        "y <= a(3) and a(2) and a(1) and a(0);\n"
        "```\n\n"
        "```lisp\n"
        "#include <stdint.h>\n"
        "int main(void) {\n"
        "    uint32_t x = 0;\n"
        "    if (x ! = 1) printf(\"keep = = inside string\");\n"
        "    return 0;\n"
        "}\n"
        "```\n\n"
        "```verilog\n"
        "SystemVerilog\n"
        "module fsm(input logic clk, output logic y);\n"
        "  always_ff @(posedge clk)\n"
        "    y < = (clk = = 1'b1);\n"
        "endmodule\n"
        "```\n\n"
        "```ini\n"
        "slli t2, t0, 1\n"
        "add t1, s0, t2\n"
        "lw t1, 80(t1)\n"
        "```\n\n"
        "```batch\n"
        "gcc -O1 -g prog.c -o prog\n"
        "```\n\n"
        "```vhdl\n"
        "VHDL\n"
        "   – single en-dash comment\n"
        "  –– double en-dash comment\n"
        "  y <= a and b; – trailing comment\n"
        "```\n\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n\n"
        "```javascript\n"
        "const sum = (a, b) => a + b;\n"
        "console.log(sum(1, 2));\n"
        "```\n\n"
        "```matlab\n"
        "function y = square_it(x)\n"
        "  y = linspace(0, x, 10);\n"
        "end\n"
        "```\n"
    )
    opts = PolishOptions(inject_frontmatter=False)
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)
    t = run1.text

    assert run1.text == run2.text
    # Mislabeled blocks re-classified accurately
    assert "```vhdl\ny <= d1 when (s='1') else d0;\n```" in t
    assert "```vhdl\ny <= a(3) and a(2) and a(1) and a(0);\n```" in t
    assert "```c\n#include <stdint.h>" in t
    assert 'if (x != 1) printf("keep = = inside string");' in t
    assert "```systemverilog\nmodule fsm(input logic clk, output logic y);" in t
    assert "y <= (clk == 1'b1);" in t
    assert "```riscv\nslli t2, t0, 1" in t
    assert "```bash\ngcc -O1 -g prog.c -o prog\n```" in t
    # VHDL OCR dash comments repaired & redundant header stripped
    assert "   -- single en-dash comment" in t
    assert "  -- double en-dash comment" in t
    assert "  y <= a and b; -- trailing comment" in t
    # Genuine Python, JS, MATLAB preserved untouched!
    assert "```python\ndef add(a, b):" in t
    assert "```javascript\nconst sum = (a, b) => a + b;" in t
    assert "```matlab\nfunction y = square_it(x)" in t


def test_eprefix_examples_colonless_solution_exercises_and_plain_hinh_after_table_math(
    tmp_path: Path,
) -> None:
    raw = (
        "# Chương 9: Hệ thống IO nhúng\n\n"
        "## Ví dụ e9.14 Điều khiển động cơ bước\n\n"
        "Thiết kế mạch cầu H.\n\n"
        "**Lời giải** Hình e9.40 trình bày sơ đồ kết nối.\n\n"
        "## Ví dụ mã e9.20 Trình điều khiển\n\n"
        "```c\n"
        "int main(void) { return 0; }\n"
        "```\n\n"
        "| A | B | Y |\n"
        "| --- | --- | --- |\n"
        "| 0 | 0 | 0 |\n\n"
        "Hình 2.9 Bảng chân trị của cổng AND\n\n"
        "| A | B | Y |\n"
        "| --- | --- | --- |\n"
        "| 0 | 1 | 1 |\n\n"
        "Hình 2.10 minh họa hoạt động của cổng OR trong mạch.\n\n"
        "$$\n"
        "Y = A + B\n"
        "$$\n\n"
        "Hình 2.11 Biểu thức tổng các tích\n\n"
        "## Bài tập\n\n"
        "e9.1 Tính điện trở kéo lên.\n"
        "Bài tập eA.2 Thiết kế mạch mã hóa.\n"
        "eC.3 Viết hàm đảo chuỗi.\n"
    )
    opts = PolishOptions(base_dir=tmp_path, inject_frontmatter=False)
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)
    t = run1.text

    assert run1.text == run2.text
    # `e9.14` with colon-less `**Lời giải**` converted to callout
    assert "> [!example] Ví dụ e9.14 Điều khiển động cơ bước" in t
    assert "> **Lời giải:** Hình e9.40 trình bày sơ đồ kết nối." in t
    # Code example without solution stays consistent H4
    assert "#### Ví dụ mã e9.20: Trình điều khiển" in t
    # Plain `Hình` captions after GFM table & `$$` normalized, while prose ref untouched!
    assert "*Hình 2.9: Bảng chân trị của cổng AND*" in t
    assert "Hình 2.10 minh họa hoạt động của cổng OR trong mạch." in t
    assert "*Hình 2.10:" not in t
    assert "*Hình 2.11: Biểu thức tổng các tích*" in t
    # `e`-prefixed exercises formatted cleanly
    assert "**e9.1.** Tính điện trở kéo lên." in t
    assert "**Bài tập eA.2** Thiết kế mạch mã hóa." in t
    assert "**eC.3.** Viết hàm đảo chuỗi." in t


def test_audit_images_code_box_screenshot_flag_is_review_only(tmp_path: Path) -> None:
    imgs = tmp_path / "images"
    imgs.mkdir(parents=True)

    # 1. Wide Harris-blue tinted code-box screenshot (>= 900px, >= 30% blue tint + dark text lines)
    blue_box = Image.new("RGB", (1200, 800), (218, 232, 246))
    draw_b = ImageDraw.Draw(blue_box)
    for y in range(40, 760, 28):
        draw_b.line([(40, y), (520, y)], fill=(25, 35, 50), width=4)
        draw_b.line([(620, y), (1120, y)], fill=(25, 35, 50), width=4)
    blue_path = imgs / "hdl_box.png"
    blue_box.save(blue_path)

    # 2. Normal wide white-background circuit schematic (>= 900px, white bg -> NOT flagged!)
    white_fig = _make_diagram_png(imgs / "schematic_wide.png", (1100, 700), seed=77)

    md = tmp_path / "ch04.md"
    md.write_text(
        "![](images/hdl_box.png)\n\n"
        "![](images/schematic_wide.png)\n",
        encoding="utf-8",
    )

    rep = audit_images(md, ImageAuditOptions(vault_root=tmp_path, apply=True, delete_junk=True))
    by_name = {Path(it.rel_path).name: it for it in rep.items}

    assert "code_box_screenshot" in by_name["hdl_box.png"].flags
    assert by_name["hdl_box.png"].safe_to_delete is False
    assert blue_path.exists()  # NEVER auto-deleted!
    assert "code_box_screenshot" not in by_name["schematic_wide.png"].flags
    assert white_fig.exists()


def test_callout_multiline_display_math_unmask_idempotency() -> None:
    """Regression test for `SpanMasker.unmask`: already-quoted multi-line `> $$...$$`
    inside an Obsidian callout must NEVER accumulate extra `> ` prefixes across passes."""
    raw = (
        "# Chương 2: Đại số Boolean\n\n"
        "> [!example] Ví dụ 2.4: Chứng minh định lý\n"
        "> Biến đổi biểu thức sau:\n"
        ">\n"
        "> $$\n"
        "> \\overline{Y} = \\overline{A}\\overline{B} + \\overline{A}B \\tag{2.4}\n"
        "> $$\n"
        ">\n"
        "> **Lời giải:** Áp dụng định lý De Morgan:\n"
        ">\n"
        "> $$\n"
        "> \\begin{aligned}\n"
        "> Y &= (A + B)(A + \\overline{B}) \\tag{2.5}\n"
        "> \\end{aligned}\n"
        "> $$\n"
    )
    opts = PolishOptions(inject_frontmatter=False)
    run1 = polish_markdown(raw, opts)
    run2 = polish_markdown(run1.text, opts)

    assert run1.text == run2.text
    assert "> >" not in run1.text
    assert "> $$\n> \\overline{Y}" in run1.text
    assert "> \\end{aligned} \\tag{2.5}\n> $$" in run1.text


# --------------------------------------------------------------------------- #
# 12. P0 / P1 Hardening Tests (2-Pass Idempotency, Stats, Pre-Image Captions,
#     Appendix Headings, Top-30 H1, Unmasked Floating Figs, US $, Near-Dup)
# --------------------------------------------------------------------------- #
def test_p0_polish_2pass_idempotency_renamed_file_and_accurate_stats(tmp_path: Path) -> None:
    from mineru_md.verify import verify_markdown

    raw = (
        "# Chương 1: Từ số không đến số một\n\n"
        "## 1.1 Tổng quan\n\n"
        "<table>\n"
        '<tr><td colspan="2">Chi phí linh kiện (US $)</td></tr>\n'
        "<tr><td>Chip A</td><td>US $0.10</td></tr>\n"
        "</table>\n"
    )
    opts_pass1 = PolishOptions(
        base_dir=tmp_path,
        frontmatter=FrontmatterOptions(source_stem="ch01_from_zero.vi"),
    )
    run1 = polish_markdown(raw, opts_pass1)
    assert run1.stats["frontmatter_injected"] == 1
    # `html_tables_preserved` must NOT inflate polish fix counts
    assert "html_tables_preserved" not in run1.stats
    # `US $` and `US $0.10` inside preserved raw HTML table escaped cleanly
    assert r"(US \$)" in run1.text
    assert r"US \$0.10" in run1.text

    # Verify verify-md balanced_math_delimiters passes on the preserved HTML table
    md_path = tmp_path / "Chương 01 - Từ số không đến số một.md"
    md_path.write_text(run1.text, encoding="utf-8")
    gate = verify_markdown(md_path)
    assert gate.passed, f"verify_markdown failed: {gate.errors}"

    # Pass 2 on renamed Vietnamese chapter file: 100% 0-byte identical & 0 deterministic fixes!
    opts_pass2 = PolishOptions(
        base_dir=tmp_path,
        frontmatter=FrontmatterOptions(source_stem="Chương 01 - Từ số không đến số một"),
    )
    run2 = polish_markdown(run1.text, opts_pass2)
    assert run2.text == run1.text
    assert run2.stats["frontmatter_injected"] == 0
    assert sum(v for v in run2.stats.values() if isinstance(v, int)) == 0
    assert "Chương 01 - Từ số không đến số một" not in run2.frontmatter["aliases"]

    # Zero-padded alias deduplication even when overwrite=True / explicit opts.aliases
    out_dedupe, meta_dedupe = ensure_frontmatter(
        "# Chương 1: Từ số không đến số một\n\nNội dung.\n",
        FrontmatterOptions(
            aliases=["Chương 01 - Từ số không đến số một"],
            overwrite=True,
        ),
    )
    assert len(meta_dedupe["aliases"]) == 1
    assert meta_dedupe["aliases"][0] == "Chương 01 - Từ số không đến số một"


def test_p0_pre_image_captions_appendix_headings_top_h1_and_unmasked_floating_fig(
    tmp_path: Path,
) -> None:
    imgs = tmp_path / "images"
    _make_diagram_png(imgs / "fig3_2.png", (520, 320), seed=31)
    _make_diagram_png(imgs / "fig3_3.png", (520, 320), seed=32)
    _make_diagram_png(imgs / "fig3_4.png", (520, 320), seed=33)
    _make_diagram_png(imgs / "fig3_5.png", (520, 320), seed=34)

    # 1. Pre-image `Hình X.Y` / `Figure X.Y` captions moved below image & italicized,
    #    while prose references (`Hình 3.4 trình bày...`, `Hình 3.5 đã liệt kê...`) stay untouched!
    raw_caps = (
        "# Chương 3: Mạch tuần tự\n\n"
        "Đoạn văn mở đầu cho sơ đồ mạch.\n\n"
        "Hình 3.2 Sơ đồ cổng AND hai ngõ vào\n"
        "![](images/fig3_2.png)\n\n"
        "Figure 3.3 Control unit block diagram\n\n"
        "![](images/fig3_3.png)\n\n"
        "Hình 3.4 trình bày sơ đồ khối tổng quát của mạch điều khiển.\n\n"
        "![](images/fig3_4.png)\n\n"
        "Hình 3.5 đã liệt kê tất cả các trạng thái chuyển tiếp.\n\n"
        "![](images/fig3_5.png)\n"
    )
    p1 = polish_markdown(raw_caps, PolishOptions(base_dir=tmp_path, inject_frontmatter=False))
    p2 = polish_markdown(p1.text, PolishOptions(base_dir=tmp_path, inject_frontmatter=False))
    assert p1.text == p2.text

    # Pre-image captions moved BELOW their images and italicized
    assert p1.text.index("images/fig3_2.png") < p1.text.index("*Hình 3.2: Sơ đồ cổng AND hai ngõ vào*")
    assert p1.text.index("images/fig3_3.png") < p1.text.index("*Hình 3.3: Control unit block diagram*")
    # Prose references MUST stay plain prose above their images (NOT moved or italicized)
    assert "Hình 3.4 trình bày sơ đồ khối tổng quát của mạch điều khiển." in p1.text
    assert "*Hình 3.4:" not in p1.text
    assert p1.text.index("Hình 3.4 trình bày") < p1.text.index("images/fig3_4.png")
    assert "Hình 3.5 đã liệt kê tất cả các trạng thái chuyển tiếp." in p1.text
    assert "*Hình 3.5:" not in p1.text

    # 2. Appendix spaced-dot headings & section continuity without ValueError
    raw_app = (
        "# Phụ lục A: Cài đặt công cụ\n\n"
        "## A . 2 Tổng quan\n\n"
        "## A . 2 . 1 Cài đặt ban đầu\n\n"
        "## C . 1 . 2 Bảng mã lệnh\n\n"
        "## A . 4 Mục bị bỏ qua A.3\n"
    )
    res_app = polish_markdown(raw_app, PolishOptions(inject_frontmatter=False))
    assert "## A.2 Tổng quan" in res_app.text
    assert "### A.2.1 Cài đặt ban đầu" in res_app.text
    assert "### C.1.2 Bảng mã lệnh" in res_app.text
    assert any("A.3" in w for w in res_app.warnings)

    # 3. `has_h1` restricted to top 30 non-blank lines: mid-file `# comment` does NOT suppress H1 injection
    filler_lines = [f"Đoạn văn thứ {k} cung cấp thông tin nền cho chương." for k in range(1, 36)]
    raw_mid_h1 = "## 5.1 Giới thiệu\n\n" + "\n\n".join(filler_lines) + "\n\n# Ví dụ lạc chỗ ở cuối\n"
    opts_h1 = PolishOptions(frontmatter=FrontmatterOptions(title="Chương 5: Thiết kế khối số"))
    h1_run1 = polish_markdown(raw_mid_h1, opts_h1)
    h1_run2 = polish_markdown(h1_run1.text, opts_h1)
    assert "# Chương 5: Thiết kế khối số" in h1_run1.text
    assert h1_run1.text == h1_run2.text

    # 4. `detect_floating_figures` unmasks internal `\ue000MNRSP...\ue001` tokens in warnings
    raw_float = (
        "# Chương 6: Test\n\n"
        "Mạch này <!-- ghi chú nội bộ --> hoạt động ổn định khi\n\n"
        "![Hình 6.1|400](images/fig3_2.png)\n\n"
        "*Hình 6.1: Sơ đồ mạch*\n\n"
        "điện áp nguồn <!-- ghi chú sau --> đạt mức danh định.\n"
    )
    res_float = polish_markdown(raw_float, PolishOptions(base_dir=tmp_path, inject_frontmatter=False))
    assert len(res_float.floating_figures) == 1
    fw = res_float.floating_figures[0]
    assert "\ue000" not in fw.before_excerpt and "MNRSP" not in fw.before_excerpt
    assert "\ue000" not in fw.after_excerpt and "MNRSP" not in fw.after_excerpt
    assert "\ue000" not in fw.message and "MNRSP" not in fw.message
    assert "<!-- ghi chú nội bộ -->" in fw.before_excerpt
    assert "<!-- ghi chú sau -->" in fw.after_excerpt


def test_p1_audit_images_tight_near_dup_hamming_and_aspect_ratio_guard(tmp_path: Path) -> None:
    assert ImageAuditOptions().near_dup_hamming == 2

    imgs = tmp_path / "images"
    imgs.mkdir(parents=True)

    # Create a horizontal gradient schematic with deterministic dHash
    base = Image.new("RGB", (600, 300), (255, 255, 255))
    draw = ImageDraw.Draw(base)
    for x in range(0, 600, 6):
        shade = int(20 + (x / 600) * 200)
        draw.line([(x, 0), (x, 299)], fill=(shade, shade, shade), width=6)
    p_orig = imgs / "orig.png"
    base.save(p_orig)

    # 1. Near-duplicate with matching aspect ratio (within ±5%, 600x306 -> 2% diff, Hamming <= 2) -> FLAGGED
    p_same_ar = imgs / "same_ar_near.png"
    same_ar = base.resize((600, 306))
    same_ar.putpixel((0, 0), (240, 240, 240))
    same_ar.save(p_same_ar)

    # 2. Stretched image with SAME dHash (Hamming == 0) but DIFFERENT aspect ratio (600x450 -> 33% diff) -> NOT flagged!
    p_diff_ar = imgs / "diff_ar.png"
    diff_ar = base.resize((600, 450))
    diff_ar.save(p_diff_ar)

    md = tmp_path / "ch_dup.md"
    md.write_text(
        "![](images/orig.png)\n\n"
        "![](images/same_ar_near.png)\n\n"
        "![](images/diff_ar.png)\n",
        encoding="utf-8",
    )

    rep = audit_images(md, ImageAuditOptions(vault_root=tmp_path))
    by_name = {Path(it.rel_path).name: it for it in rep.items}
    assert "near_duplicate" not in by_name["orig.png"].flags
    assert "near_duplicate" in by_name["same_ar_near.png"].flags
    assert "near_duplicate" not in by_name["diff_ar.png"].flags



