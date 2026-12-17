"""Consolidate extracted MinerU Markdown parts with SHA-256 image deduplication."""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from mineru_md.logging_utils import log_warn, nfc_path, nfc_str

# Matches Markdown image links: ![alt](target "optional title"), supporting <path with spaces> and balanced ()
_IMG_MD = re.compile(r'(!\[[^\]]*\]\()((?:[^()\n]|\([^()\n]*\))+)(\))')
# Matches HTML <img ... src="path">
_IMG_HTML = re.compile(r'(<img[^>]*?\ssrc=["\'])([^"\']+)(["\'])', re.IGNORECASE)
_NATURAL_NUM_RE = re.compile(r"(\d+)")
_MD_TITLE_SUFFIX_RE = re.compile(r"""^(.*?)(?:\s+("[^"]*"|'[^']*'))\s*$""")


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
    md_files = list(root.rglob("*.md"))
    if not md_files:
        return None
    for m in md_files:
        if m.name.lower() == "full.md":
            return m
    return max(md_files, key=lambda p: p.stat().st_size)


def _is_remote_ref(ref: str) -> bool:
    low = ref.lower()
    return low.startswith(("http://", "https://", "data:"))


def consolidate_parts(
    part_entries: List[Tuple[int, Path]],
    out_dir: Path,
    opts: Optional[ConsolidateOptions] = None,
) -> ConsolidateResult:
    """Consolidate ordered ``(part_index, md_path_or_dir)`` items into ``out_dir``.

    Performs cross-part SHA-256 image deduplication, deterministic naming
    (``p{part:03d}_{sha256[:10]}.{ext}`` or legacy ``p{part:03d}_{name}``),
    Markdown + HTML ``<img>`` link rewriting, and Unicode NFC filename normalization.
    """
    options = opts or ConsolidateOptions()
    dest_dir = nfc_path(out_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    images_subdir_posix = nfc_str(options.images_subdir).replace("\\", "/").strip("/") or "images"
    images_dir = dest_dir / Path(images_subdir_posix)

    sorted_entries = sorted(part_entries, key=lambda item: item[0])

    # Cross-part deduplication state
    hash_to_name: Dict[str, str] = {}
    path_to_name: Dict[str, str] = {}
    used_names: set[str] = set()

    images_total = 0
    images_deduplicated = 0
    missing_images: List[str] = []
    part_markdowns: List[Tuple[int, str]] = []

    for part_idx, item_path in sorted_entries:
        item_root = Path(item_path).resolve()
        md_path = find_markdown(item_root)
        if md_path is None:
            log_warn(f"Part {part_idx:03d}: no markdown file found in {item_path}")
            continue

        md_dir = md_path.parent.resolve()
        search_root = item_root if item_root.is_dir() else md_dir
        text = md_path.read_text(encoding="utf-8", errors="replace")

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

            src = (_md_dir / ref_clean).resolve()
            # Guard against path traversal escaping the part root directory
            try:
                src.relative_to(_search_root)
                in_root = True
            except ValueError:
                in_root = False
            if not (in_root and src.is_file()):
                # Fallback: exact filename match inside the part directory (avoids glob-char injection like [1])
                fname = Path(ref_clean).name
                candidates = [
                    p for p in _md_dir.rglob("*") if p.is_file() and p.name == fname
                ]
                if candidates:
                    src = candidates[0].resolve()
                else:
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
                if new_name in used_names:
                    n = 1
                    stem_nfc = nfc_str(src.stem)
                    while nfc_str(f"p{_part_idx:03d}_{stem_nfc}_{n}{ext}") in used_names:
                        n += 1
                    new_name = nfc_str(f"p{_part_idx:03d}_{stem_nfc}_{n}{ext}")
            else:
                new_name = nfc_str(f"p{_part_idx:03d}_{digest[:10]}{ext}")
                if new_name in used_names:
                    n = 1
                    while nfc_str(f"p{_part_idx:03d}_{digest[:10]}_{n}{ext}") in used_names:
                        n += 1
                    new_name = nfc_str(f"p{_part_idx:03d}_{digest[:10]}_{n}{ext}")

            used_names.add(new_name)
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

        text = _IMG_MD.sub(sub_md_img, text)
        text = _IMG_HTML.sub(sub_html_img, text)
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

    temp_extract_root: Optional[Path] = None
    try:
        entries: List[Tuple[int, Path]] = []

        # 1) Check for ZIP archives directly inside source_dir
        zips = sorted(src.glob("*.zip"), key=_natural_sort_key)
        if zips:
            temp_extract_root = Path(tempfile.mkdtemp(prefix="mineru_consolidate_"))
            for idx, zp in enumerate(zips, start=1):
                target = temp_extract_root / f"part_{idx:03d}"
                extract_zip_safe(zp, target)
                entries.append((idx, target))
        else:
            # 2) Check child directories containing markdown files
            child_dirs = sorted(
                [d for d in src.iterdir() if d.is_dir() and find_markdown(d) is not None],
                key=_natural_sort_key,
            )
            if child_dirs:
                for idx, d in enumerate(child_dirs, start=1):
                    entries.append((idx, d))
            else:
                # 3) Check markdown files directly inside source_dir
                direct_mds = sorted(src.glob("*.md"), key=_natural_sort_key)
                if direct_mds:
                    # Prefer full.md as single part if present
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


__all__ = [
    "ConsolidateOptions",
    "ConsolidateResult",
    "sha256_file",
    "extract_zip_safe",
    "find_markdown",
    "consolidate_parts",
    "consolidate_directory",
]
