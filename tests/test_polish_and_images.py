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

    # 2. Nested absolute value & LaTeX array column spec
    gfm_math, conv2, _ = html_table_to_gfm(
        "<table><tr><td>Expr</td></tr>"
        "<tr><td>$|a + |b||$</td></tr>"
        "<tr><td>$\\begin{array}{c|c} 1 & 2 \\end{array}$</td></tr>"
        "<tr><td><b>Gate </b>delay and V<sub>0</sub></td></tr>"
        "</table>"
    )
    assert conv2 is True
    assert r"$\lvert a + \lvert b \rvert \rvert$" in gfm_math
    assert r"$\begin{array}{c|c} 1 & 2 \end{array}$" in gfm_math
    assert "**Gate** delay" in gfm_math
    assert "V<sub>0</sub>" in gfm_math

    # 3. Nested HTML <table> handled by tag-depth scanner without truncating at inner </table>
    nested_md = (
        "Trước.\n\n"
        "<table><tr><td>Outer <table><tr><td>Inner</td></tr></table> End</td></tr></table>\n\n"
        "Sau.\n"
    )
    res_nested = convert_tables_in_markdown(nested_md)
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

    assert '<div class="docvortex-algorithm">Thẻ mở chưa đóng' in t
    assert "docvortex-algorithm" not in t.split('<div class="docvortex-algorithm">Thẻ mở chưa đóng')[0]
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
        "Other chapter references ![](images/shared_blank.png)\n",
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

