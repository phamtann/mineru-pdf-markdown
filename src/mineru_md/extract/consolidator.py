"""Consolidate extracted MinerU Markdown parts with SHA-256 image deduplication."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import unicodedata
import urllib.parse
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mineru_md.logging_utils import log_warn, nfc_path, nfc_str

# Matches Markdown image links: ![alt](target "optional title"), supporting <path with spaces> and balanced ()
_IMG_MD = re.compile(r'(!\[[^\]]*\]\()((?:[^()\n]|\([^()\n]*\))+)(\))')
# Matches HTML <img ... src="path">
_IMG_HTML = re.compile(r'(<img[^>]*?\ssrc=["\'])([^"\']+)(["\'])', re.IGNORECASE)
_NATURAL_NUM_RE = re.compile(r"(\d+)")
_MD_TITLE_SUFFIX_RE = re.compile(r"""^(.*?)(?:\s+("[^"]*"|'[^']*'))\s*$""")
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)(?:(?!\1)(?!\n\n).)+?\1", re.DOTALL)
_CODE_SENTINEL_RE = re.compile(r"\x00MINERU_CONSOL_CODE_(\d+)\x00")
_SKIP_WRAPPER_DIR_NAMES = frozenset({"__macosx", "images"})


def _mask_code_regions(text: str) -> Tuple[str, List[str]]:
    """Temporarily replace fenced code blocks and inline code spans with sentinel tokens."""
    blocks: List[str] = []

    # 1) Mask fenced code blocks (line-by-line state machine handles nested ticks & unclosed EOF fences)
    lines = text.splitlines(keepends=True)
    out_lines: List[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_buf: List[str] = []

    for line in lines:
        stripped_nl = line.rstrip("\r\n")
        if not in_fence:
            m_open = _FENCE_OPEN_RE.match(stripped_nl)
            if m_open:
                marker = m_open.group(1)
                info = m_open.group(2)
                # CommonMark: backtick fence info string cannot contain backticks
                if marker[0] == "`" and "`" in info:
                    out_lines.append(line)
                    continue
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                fence_buf = [line]
                continue
            out_lines.append(line)
        else:
            fence_buf.append(line)
            close_pat = rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$"
            if re.match(close_pat, stripped_nl):
                idx = len(blocks)
                blocks.append("".join(fence_buf))
                out_lines.append(f"\x00MINERU_CONSOL_CODE_{idx}\x00")
                in_fence = False
                fence_buf = []

    if in_fence and fence_buf:
        idx = len(blocks)
        blocks.append("".join(fence_buf))
        out_lines.append(f"\x00MINERU_CONSOL_CODE_{idx}\x00")

    masked = "".join(out_lines)

    # 2) Mask inline code spans (`...`, ``...``)
    def _sub_inline(m: re.Match[str]) -> str:
        idx = len(blocks)
        blocks.append(m.group(0))
        return f"\x00MINERU_CONSOL_CODE_{idx}\x00"

    masked = _INLINE_CODE_RE.sub(_sub_inline, masked)
    return masked, blocks


def _unmask_code_regions(text: str, blocks: List[str]) -> str:
    """Restore masked fenced code blocks and inline code spans verbatim."""
    if not blocks:
        return text
    return _CODE_SENTINEL_RE.sub(lambda m: blocks[int(m.group(1))], text)


def _split_md_image_inner(inner: str) -> Tuple[str, str, bool]:
    """Split Markdown image ``(...)`` inner text into ``(target_path, title_suffix, was_angle_bracketed)``."""
    stripped = inner.strip()
    if not stripped:
        return "", "", False
    if stripped.startswith("<"):
        end_gt = stripped.find(">")
        if end_gt != -1:
            return stripped[1:end_gt].strip(), stripped[end_gt + 1 :], True
    m_title = _MD_TITLE_SUFFIX_RE.match(stripped)
    if m_title:
        return m_title.group(1).strip(), " " + m_title.group(2), False
    return stripped, "", False


@dataclass
class ConsolidateOptions:
    merge: bool = True
    output_stem: Optional[str] = None
    legacy_img_names: bool = False
    dedup_images: bool = True
    images_subdir: str = "images"
    include_part_markers: bool = True


@dataclass
class ConsolidateResult:
    output_dir: Path
    markdown_files: List[Path]
    merged_markdown: Optional[Path]
    images_dir: Path
    parts_count: int
    images_total: int
    images_unique: int
    images_deduplicated: int
    missing_images: List[str] = field(default_factory=list)
    layout_json: Optional[Path] = None


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _natural_sort_key(path: Path) -> List[object]:
    name = nfc_str(path.name).lower()
    return [int(tok) if tok.isdigit() else tok for tok in _NATURAL_NUM_RE.split(name)]


def extract_zip_safe(zip_path: Path, dest_dir: Path) -> Path:
    """Safely extract a ZIP archive, preventing zip-slip traversal on all Python versions."""
    dest = nfc_path(dest_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename
            # Reject POSIX/Windows absolute paths, drive-relative paths (C:foo), and '..' traversal
            member_path = Path(raw_name)
            if (
                member_path.is_absolute()
                or bool(member_path.drive)
                or bool(member_path.anchor)
                or re.match(r"^[A-Za-z]:", raw_name)
                or ".." in member_path.parts
            ):
                raise ValueError(f"Unsafe ZIP member path detected: {raw_name!r}")
            resolved = (dest / member_path).resolve()
            try:
                resolved.relative_to(dest)
            except ValueError as exc:
                raise ValueError(
                    f"ZIP member escapes destination directory: {raw_name!r}"
                ) from exc
        zf.extractall(dest)
    return dest


def find_markdown(part_dir: Path) -> Optional[Path]:
    """Locate the primary Markdown file inside a MinerU output directory (prefers ``full.md``)."""
    root = Path(part_dir)
    if root.is_file() and root.suffix.lower() == ".md":
        return root
    md_files = sorted(root.rglob("*.md"), key=_natural_sort_key)
    if not md_files:
        return None
    for m in md_files:
        if m.name.lower() == "full.md":
            return m
    return max(md_files, key=lambda p: p.stat().st_size)


def _is_layout_json_name(filename: str) -> bool:
    low = nfc_str(filename).lower()
    return low.endswith(".json") and ("content_list" in low or low.endswith("_middle.json"))


def find_layout_jsons(
    part_dir: Path,
    *,
    md_stem: Optional[str] = None,
    single_part: bool = True,
) -> List[Path]:
    """Locate MinerU layout JSON files (``*content_list*.json`` or ``*_middle.json``) in natural order."""
    root = Path(part_dir)
    if not root.is_dir():
        return []

    stem_prefix = f"{nfc_str(md_stem).lower()}_" if (md_stem and not single_part) else None
    matched: List[Tuple[int, List[object], Path]] = []
    for cand in root.rglob("*.json"):
        if not cand.is_file():
            continue
        try:
            rel = cand.relative_to(root)
        except ValueError:
            continue
        if any(seg.startswith(".") or seg.lower() == "__macosx" for seg in rel.parts):
            continue
        if not _is_layout_json_name(cand.name):
            continue
        name_low = nfc_str(cand.name).lower()
        if stem_prefix is not None and not name_low.startswith(stem_prefix):
            continue
        priority = 0 if "content_list" in name_low else 1
        rel_key = [
            int(tok) if tok.isdigit() else tok
            for tok in _NATURAL_NUM_RE.split(nfc_str(rel.as_posix()).lower())
        ]
        matched.append((priority, rel_key, cand))

    matched.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in matched]


def _is_remote_ref(ref: str) -> bool:
    low = ref.lower()
    return low.startswith(("http://", "https://", "data:"))


def _unwrap_single_wrapper_dir(root: Path, max_depth: int = 8) -> Path:
    """Unwrap single nested wrapper directories (e.g. ``mineru_out/part_001/...``) so parts 2..N are never dropped."""
    cur = root
    for _ in range(max_depth):
        if any(cur.glob("*.zip")) or any(cur.glob("*.md")):
            break
        child_dirs = [
            d
            for d in cur.iterdir()
            if d.is_dir()
            and not d.name.startswith(".")
            and d.name.lower() not in _SKIP_WRAPPER_DIR_NAMES
        ]
        if len(child_dirs) != 1:
            break
        only_child = child_dirs[0]
        if not any(only_child.rglob("*.md")) and not any(only_child.rglob("*.zip")):
            break
        cur = only_child
    return cur


def _resolve_local_image(
    ref_clean: str,
    md_dir: Path,
    search_root: Path,
) -> Optional[Path]:
    """Resolve a Markdown/HTML image reference with URL unquote and NFC/NFD fallback."""
    unquoted = urllib.parse.unquote(ref_clean)
    candidate_refs: List[str] = []
    for raw in (ref_clean, unquoted):
        for norm in (raw, nfc_str(raw), unicodedata.normalize("NFD", raw)):
            if norm and norm not in candidate_refs:
                candidate_refs.append(norm)

    for cand in candidate_refs:
        src = (md_dir / cand).resolve()
        try:
            src.relative_to(search_root)
            in_root = True
        except ValueError:
            in_root = False
        if in_root and src.is_file():
            return src

    # Fallback: NFC-normalized exact filename match inside md_dir (avoids glob injection like [1] & NFD mismatch)
    target_names_nfc = {nfc_str(Path(c).name) for c in (ref_clean, unquoted) if Path(c).name}
    if not target_names_nfc:
        return None
    matches = sorted(
        (
            p
            for p in md_dir.rglob("*")
            if p.is_file() and nfc_str(p.name) in target_names_nfc
        ),
        key=_natural_sort_key,
    )
    if matches:
        return matches[0].resolve()
    return None


def consolidate_parts(
    part_entries: List[Tuple[int, Path]],
    out_dir: Path,
    opts: Optional[ConsolidateOptions] = None,
) -> ConsolidateResult:
    """Consolidate ordered ``(part_index, md_path_or_dir)`` items into ``out_dir``.

    Performs cross-part SHA-256 image deduplication, deterministic naming
    (``p{part:03d}_{sha256[:10]}.{ext}`` or legacy ``p{part:03d}_{name}``),
    code-safe Markdown + HTML ``<img>`` link rewriting, case-insensitive collision
    avoidance, and Unicode NFC normalization.
    """
    options = opts or ConsolidateOptions()
    dest_dir = nfc_path(out_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    images_subdir_posix = nfc_str(options.images_subdir).replace("\\", "/").strip("/") or "images"
    images_dir = dest_dir / Path(images_subdir_posix)

    sorted_entries = sorted(part_entries, key=lambda item: item[0])

    # Cross-part deduplication state (case-insensitive used_names_lower prevents Windows overwrites)
    hash_to_name: Dict[str, str] = {}
    path_to_name: Dict[str, str] = {}
    used_names: set[str] = set()
    used_names_lower: set[str] = set()

    images_total = 0
    images_deduplicated = 0
    missing_images: List[str] = []
    part_markdowns: List[Tuple[int, str]] = []
    layout_parts: List[Dict[str, Any]] = []
    seen_layout_paths: set[Path] = set()

    for part_idx, item_path in sorted_entries:
        item_root = Path(item_path).resolve()
        md_path = find_markdown(item_root)
        if md_path is None:
            log_warn(f"Part {part_idx:03d}: no markdown file found in {item_path}")
            continue

        md_dir = md_path.parent.resolve()
        search_root = item_root if item_root.is_dir() else md_dir
        text = nfc_str(md_path.read_text(encoding="utf-8", errors="replace"))

        layout_files = find_layout_jsons(
            search_root,
            md_stem=None if item_root.is_dir() else md_path.stem,
            single_part=(len(sorted_entries) == 1),
        )
        for lf in layout_files:
            resolved_lf = lf.resolve()
            if resolved_lf in seen_layout_paths:
                continue
            seen_layout_paths.add(resolved_lf)
            try:
                parsed_layout = json.loads(
                    resolved_lf.read_text(encoding="utf-8", errors="replace")
                )
            except (OSError, ValueError) as exc:
                log_warn(
                    f"Part {part_idx:03d}: skipping malformed layout JSON {resolved_lf.name}: {exc}"
                )
                continue
            if isinstance(parsed_layout, list):
                items_val: List[Any] = parsed_layout
            elif isinstance(parsed_layout, dict):
                items_val = [parsed_layout]
            else:
                log_warn(
                    f"Part {part_idx:03d}: skipping layout JSON {resolved_lf.name} "
                    f"(unsupported root type {type(parsed_layout).__name__})"
                )
                continue
            try:
                rel_src = resolved_lf.relative_to(search_root).as_posix()
            except ValueError:
                rel_src = nfc_str(resolved_lf.name)
            layout_parts.append(
                {
                    "part_index": part_idx,
                    "source_file": nfc_str(rel_src),
                    "items": items_val,
                }
            )

        def relocate(
            ref: str,
            *,
            _part_idx: int = part_idx,
            _md_dir: Path = md_dir,
            _search_root: Path = search_root,
        ) -> str:
            nonlocal images_total, images_deduplicated
            ref_clean = ref.strip().strip('"').strip("'")
            if not ref_clean or _is_remote_ref(ref_clean):
                return ref

            src = _resolve_local_image(ref_clean, _md_dir, _search_root)
            if src is None:
                missing_images.append(ref_clean)
                log_warn(f"Part {_part_idx:03d}: image not found: {ref_clean}")
                return ref

            images_total += 1
            src_key = str(src)

            if src_key in path_to_name:
                images_deduplicated += 1
                return f"{images_subdir_posix}/{path_to_name[src_key]}"

            digest = sha256_file(src)
            if options.dedup_images and digest in hash_to_name:
                canonical_name = hash_to_name[digest]
                path_to_name[src_key] = canonical_name
                images_deduplicated += 1
                return f"{images_subdir_posix}/{canonical_name}"

            ext = nfc_str(src.suffix).lower() or ".bin"
            if options.legacy_img_names:
                base_name = nfc_str(f"p{_part_idx:03d}_{src.name}")
                new_name = base_name
                if new_name.lower() in used_names_lower:
                    n = 1
                    stem_nfc = nfc_str(src.stem)
                    while nfc_str(f"p{_part_idx:03d}_{stem_nfc}_{n}{ext}").lower() in used_names_lower:
                        n += 1
                    new_name = nfc_str(f"p{_part_idx:03d}_{stem_nfc}_{n}{ext}")
            else:
                new_name = nfc_str(f"p{_part_idx:03d}_{digest[:10]}{ext}")
                if new_name.lower() in used_names_lower:
                    n = 1
                    while nfc_str(f"p{_part_idx:03d}_{digest[:10]}_{n}{ext}").lower() in used_names_lower:
                        n += 1
                    new_name = nfc_str(f"p{_part_idx:03d}_{digest[:10]}_{n}{ext}")

            used_names.add(new_name)
            used_names_lower.add(new_name.lower())
            path_to_name[src_key] = new_name
            if options.dedup_images:
                hash_to_name[digest] = new_name

            images_dir.mkdir(parents=True, exist_ok=True)
            dst = (images_dir / new_name).resolve()
            if src != dst:
                # Overwrite stale/corrupted files on disk rather than silently skipping when dst exists.
                need_copy = True
                if dst.is_file() and not options.legacy_img_names:
                    try:
                        if sha256_file(dst) == digest:
                            need_copy = False
                    except OSError:
                        need_copy = True
                if need_copy:
                    shutil.copy2(src, dst)
            return f"{images_subdir_posix}/{new_name}"

        def sub_md_img(m: re.Match[str]) -> str:
            target, title_suffix, was_angle = _split_md_image_inner(m.group(2))
            if not target:
                return m.group(0)
            new_target = relocate(target)
            if was_angle or " " in new_target:
                formatted = f"<{new_target}>"
            else:
                formatted = new_target
            return f"{m.group(1)}{formatted}{title_suffix}{m.group(3)}"

        def sub_html_img(m: re.Match[str]) -> str:
            return f"{m.group(1)}{relocate(m.group(2))}{m.group(3)}"

        masked_text, code_blocks = _mask_code_regions(text)
        masked_text = _IMG_MD.sub(sub_md_img, masked_text)
        masked_text = _IMG_HTML.sub(sub_html_img, masked_text)
        text = _unmask_code_regions(masked_text, code_blocks)
        part_markdowns.append((part_idx, text))

    if not part_markdowns:
        raise ValueError("No Markdown content could be consolidated from the provided parts.")

    stem = nfc_str(options.output_stem or dest_dir.name)
    markdown_files: List[Path] = []
    merged_markdown: Optional[Path] = None

    if options.merge:
        out_md = dest_dir / f"{stem}.md"
        pieces: List[str] = []
        for idx, txt in part_markdowns:
            body = txt.rstrip()
            if len(part_markdowns) > 1 and options.include_part_markers:
                pieces.append(f"<!-- ===== Phần {idx:03d} ===== -->\n{body}")
            else:
                pieces.append(body)
        out_md.write_text("\n\n".join(pieces) + "\n", encoding="utf-8")
        markdown_files.append(out_md)
        merged_markdown = out_md
    else:
        for idx, txt in part_markdowns:
            out_md = dest_dir / f"{stem}_part_{idx:03d}.md"
            out_md.write_text(txt.rstrip() + "\n", encoding="utf-8")
            markdown_files.append(out_md)

    layout_json_path: Optional[Path] = None
    if layout_parts:
        candidate_layout = dest_dir / f"{stem}.layout.json"
        try:
            candidate_layout.write_text(
                json.dumps({"parts": layout_parts}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            layout_json_path = candidate_layout
        except OSError as exc:
            log_warn(f"Failed to write consolidated layout JSON {candidate_layout}: {exc}")

    return ConsolidateResult(
        output_dir=dest_dir,
        markdown_files=markdown_files,
        merged_markdown=merged_markdown,
        images_dir=images_dir,
        parts_count=len(part_markdowns),
        images_total=images_total,
        images_unique=len(used_names),
        images_deduplicated=images_deduplicated,
        missing_images=missing_images,
        layout_json=layout_json_path,
    )


def consolidate_directory(
    source_dir: Path,
    out_dir: Path,
    opts: Optional[ConsolidateOptions] = None,
) -> ConsolidateResult:
    """Scan a directory of MinerU part folders, ZIPs, or Markdown files and consolidate them."""
    src = nfc_path(source_dir).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source directory not found: {src}")

    options = opts or ConsolidateOptions(output_stem=src.stem)
    if not options.output_stem:
        options = ConsolidateOptions(
            merge=options.merge,
            output_stem=src.stem,
            legacy_img_names=options.legacy_img_names,
            dedup_images=options.dedup_images,
            images_subdir=options.images_subdir,
            include_part_markers=options.include_part_markers,
        )

    scan_root = _unwrap_single_wrapper_dir(src)

    temp_extract_root: Optional[Path] = None
    try:
        entries: List[Tuple[int, Path]] = []

        # 1) Check for ZIP archives inside scan_root
        zips = sorted(scan_root.glob("*.zip"), key=_natural_sort_key)
        if zips:
            temp_extract_root = Path(tempfile.mkdtemp(prefix="mineru_consolidate_"))
            for idx, zp in enumerate(zips, start=1):
                target = temp_extract_root / f"part_{idx:03d}"
                extract_zip_safe(zp, target)
                entries.append((idx, target))
        else:
            # 2) Check child directories containing markdown files
            child_dirs = sorted(
                [
                    d
                    for d in scan_root.iterdir()
                    if d.is_dir()
                    and not d.name.startswith(".")
                    and d.name.lower() != "__macosx"
                    and find_markdown(d) is not None
                ],
                key=_natural_sort_key,
            )
            if child_dirs:
                for idx, d in enumerate(child_dirs, start=1):
                    entries.append((idx, d))
            else:
                # 3) Check markdown files directly inside scan_root
                direct_mds = sorted(scan_root.glob("*.md"), key=_natural_sort_key)
                if direct_mds:
                    full_md = [m for m in direct_mds if m.name.lower() == "full.md"]
                    if full_md:
                        entries.append((1, full_md[0]))
                    else:
                        for idx, md in enumerate(direct_mds, start=1):
                            entries.append((idx, md))

        if not entries:
            raise ValueError(f"No MinerU Markdown files or ZIP archives found in: {src}")

        return consolidate_parts(entries, out_dir, opts=options)
    finally:
        if temp_extract_root is not None:
            shutil.rmtree(temp_extract_root, ignore_errors=True)


def ingest_colab_output(
    source_zip_or_dir: Path,
    out_dir: Path,
    opts: Optional[ConsolidateOptions] = None,
) -> ConsolidateResult:
    """Ingest an exported ZIP archive or extracted directory directly into the consolidator."""
    src = nfc_path(source_zip_or_dir).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Colab output source not found: {src}")

    if src.is_file() and src.suffix.lower() == ".zip":
        temp_dir = Path(tempfile.mkdtemp(prefix="mineru_colab_ingest_"))
        try:
            extract_zip_safe(src, temp_dir)
            con_opts = opts or ConsolidateOptions(output_stem=nfc_str(src.stem))
            if not con_opts.output_stem:
                con_opts = ConsolidateOptions(
                    merge=con_opts.merge,
                    output_stem=nfc_str(src.stem),
                    legacy_img_names=con_opts.legacy_img_names,
                    dedup_images=con_opts.dedup_images,
                    images_subdir=con_opts.images_subdir,
                    include_part_markers=con_opts.include_part_markers,
                )
            return consolidate_directory(temp_dir, out_dir, opts=con_opts)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    if src.is_dir():
        return consolidate_directory(src, out_dir, opts=opts)

    raise ValueError(f"Expected a .zip archive or directory for Colab ingest, got: {src}")


__all__ = [
    "ConsolidateOptions",
    "ConsolidateResult",
    "sha256_file",
    "extract_zip_safe",
    "find_markdown",
    "find_layout_jsons",
    "consolidate_parts",
    "consolidate_directory",
    "ingest_colab_output",
]
