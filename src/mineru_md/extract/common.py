"""Shared PDF prep/decryption, resume preflight, and ExtractResult helpers for Stage 1 backends."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pypdf import PdfReader, PdfWriter

from mineru_md.extract.base import ExtractOptions, ExtractResult, PartResult
from mineru_md.extract.consolidator import ConsolidateResult
from mineru_md.extract.pdf_ops import open_pdf, slice_pdf, split_pdf
from mineru_md.extract.resume import compute_resume_signature, load_resume_result
from mineru_md.logging_utils import log_info, nfc_path, nfc_str

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    """Strip ANSI terminal escape sequences from ``text``."""
    return ANSI_ESCAPE_RE.sub("", text or "")


def decrypt_pdf_to_file(
    pdf_path: Path,
    out_path: Path,
    *,
    password: Optional[str] = None,
    reader: Optional[PdfReader] = None,
) -> Path:
    """Write a decrypted copy of ``pdf_path`` atomically to ``out_path``."""
    pdf_reader = reader if reader is not None else open_pdf(pdf_path, password=password)
    writer = PdfWriter()
    for page in pdf_reader.pages:
        writer.add_page(page)

    dest = nfc_path(out_path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with open(tmp_path, "wb") as fh:
            writer.write(fh)
        os.replace(tmp_path, dest)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return dest


def ensure_decrypted_pdfs(
    pdf_paths: Sequence[Path],
    tmp_dir: Path,
    *,
    password: Optional[str] = None,
) -> List[Path]:
    """Ensure every PDF in ``pdf_paths`` is readable without encryption before upload/CLI use.

    Unencrypted PDFs are returned as-is. Encrypted PDFs (including empty-owner-password PDFs)
    are decrypted locally into isolated subdirectories under ``tmp_dir`` preserving their basename.
    """
    resolved_list: List[Path] = []
    for idx, pdf in enumerate(pdf_paths):
        p = nfc_path(Path(pdf)).expanduser().resolve()
        reader = open_pdf(p, password=password)
        if reader.is_encrypted:
            dec_out = tmp_dir / f"dec_{idx:03d}" / p.name
            resolved_list.append(decrypt_pdf_to_file(p, dec_out, reader=reader))
        else:
            resolved_list.append(p)
    return resolved_list


@dataclass
class PreparedPdfBatch:
    """Result of preparing a single input PDF (slicing, chapter splitting, or decryption)."""

    upload_pdfs: List[Path]
    selected_pages: int
    total_pages: int
    temp_dir: Optional[Path] = None

    def cleanup(self) -> None:
        if self.temp_dir is not None:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = None


def prepare_pdf_for_extraction(
    in_path: Path,
    options: ExtractOptions,
    *,
    temp_prefix: str = "mineru_prep_",
) -> PreparedPdfBatch:
    """Prepare ``in_path`` for remote GPU extraction (slice, chapter split, or decrypt)."""
    resolved_in = nfc_path(in_path).expanduser().resolve()
    reader = open_pdf(resolved_in, password=options.password)
    total_pages = len(reader.pages)
    prep_tmp: Optional[Path] = None
    upload_pdfs: List[Path] = [resolved_in]
    selected_pages = total_pages

    try:
        if options.pages:
            prep_tmp = Path(tempfile.mkdtemp(prefix=temp_prefix))
            sliced_pdf, selected_pages = slice_pdf(
                resolved_in,
                options.pages,
                prep_tmp / resolved_in.name,
                password=options.password,
            )
            upload_pdfs = [sliced_pdf]
        elif options.by_chapters:
            prep_tmp = Path(tempfile.mkdtemp(prefix=temp_prefix))
            upload_pdfs, selected_pages = split_pdf(
                resolved_in,
                pages_per_split=options.pages_per_split,
                out_dir=prep_tmp,
                by_chapters=True,
                password=options.password,
            )
        elif reader.is_encrypted:
            prep_tmp = Path(tempfile.mkdtemp(prefix=temp_prefix))
            decrypted_pdf = decrypt_pdf_to_file(
                resolved_in,
                prep_tmp / resolved_in.name,
                reader=reader,
            )
            upload_pdfs = [decrypted_pdf]
    except BaseException:
        if prep_tmp is not None:
            shutil.rmtree(prep_tmp, ignore_errors=True)
        raise

    return PreparedPdfBatch(
        upload_pdfs=upload_pdfs,
        selected_pages=selected_pages,
        total_pages=total_pages,
        temp_dir=prep_tmp,
    )


def compute_item_output_dirs(
    pdf_paths: Sequence[Path],
    dest_root: Path,
    *,
    flat_output: bool = False,
) -> Dict[int, Path]:
    """Assign collision-free per-PDF output directories (case-insensitive on Windows)."""
    total = len(pdf_paths)
    use_flat = bool(flat_output and total == 1)
    item_out_dirs: Dict[int, Path] = {}
    used_stems: set[str] = set()

    for idx, pdf in enumerate(pdf_paths):
        stem = nfc_str(Path(pdf).stem)
        if use_flat:
            item_out_dirs[idx] = dest_root
            continue
        dir_stem = stem
        suffix_n = 2
        while dir_stem.lower() in used_stems:
            dir_stem = f"{stem}_{suffix_n:02d}"
            suffix_n += 1
        used_stems.add(dir_stem.lower())
        item_out_dirs[idx] = dest_root / dir_stem

    return item_out_dirs


def preflight_resume_items(
    pdf_paths: Sequence[Path],
    item_out_dirs: Mapping[int, Path],
    *,
    resume: bool,
    tier: Optional[str] = None,
    pages_per_split: Optional[int] = None,
    language: Optional[str] = None,
    merge: Optional[bool] = None,
    log_prefix: str = "[extract]",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[Dict[int, Tuple[Path, ConsolidateResult]], List[int], Dict[int, Dict[str, Any]]]:
    """Validate ``.done`` markers before allocating remote resources.

    Returns ``(completed_by_index, pending_indices, signatures_by_index)``.
    """
    total = len(pdf_paths)
    completed: Dict[int, Tuple[Path, ConsolidateResult]] = {}
    pending: List[int] = []
    signatures: Dict[int, Dict[str, Any]] = {}

    for idx, pdf in enumerate(pdf_paths):
        stem = nfc_str(pdf.stem)
        item_out_dir = item_out_dirs[idx]
        sig = compute_resume_signature(
            pdf,
            tier=tier,
            pages_per_split=pages_per_split,
            language=language,
            merge=merge,
        )
        signatures[idx] = sig

        if resume:
            res = load_resume_result(item_out_dir, stem, expected_signature=sig)
            if res is not None:
                completed[idx] = (pdf, res)
                log_info(
                    f"{log_prefix} Skipping already completed item ({idx + 1}/{total}): {pdf.name}"
                )
                if progress_cb:
                    progress_cb(idx + 1, total, f"skipped (resume): {pdf.name}")
                continue

        pending.append(idx)

    return completed, pending, signatures


def build_extract_result(
    backend_name: str,
    input_path: Path,
    dest_dir: Path,
    items: Sequence[Tuple[Path, ConsolidateResult]],
    *,
    total_pages: int,
    warnings: Sequence[str] = (),
    metadata: Optional[Dict[str, Any]] = None,
) -> ExtractResult:
    """Assemble a truthful :class:`ExtractResult` for single-item or multi-chapter runs.

    For multi-item (``by_chapters=True``) outputs, ``merged_markdown`` is ``None`` (rather
    than falsely pointing to chapter 1), ``images_dir`` points to the real parent ``dest_dir``
    when no shared ``dest_dir/images`` exists, and per-chapter paths are recorded under
    ``metadata["chapter_outputs"]``.
    """
    meta = dict(metadata or {})

    if len(items) == 1:
        _, con_res = items[0]
        return ExtractResult(
            backend=backend_name,
            input_path=input_path,
            output_dir=con_res.output_dir,
            markdown_files=con_res.markdown_files,
            merged_markdown=con_res.merged_markdown,
            images_dir=con_res.images_dir,
            total_pages=total_pages,
            parts=[
                PartResult(index=i, name=p.name, md_path=p, status="done")
                for i, p in enumerate(con_res.markdown_files, start=1)
            ],
            images_total=con_res.images_total,
            images_deduplicated=con_res.images_deduplicated,
            warnings=list(warnings),
            metadata=meta,
        )

    all_mds = [p for _, cr in items for p in cr.markdown_files]
    chapter_outputs = [
        {
            "input": str(src_pdf),
            "output_dir": str(cr.output_dir),
            "markdown_files": [str(p) for p in cr.markdown_files],
            "merged_markdown": str(cr.merged_markdown) if cr.merged_markdown else None,
            "images_dir": str(cr.images_dir),
        }
        for src_pdf, cr in items
    ]
    meta["chapter_outputs"] = chapter_outputs
    meta["images_dirs"] = [str(cr.images_dir) for _, cr in items]

    shared_images = dest_dir / "images"
    images_dir = shared_images if shared_images.is_dir() else dest_dir

    return ExtractResult(
        backend=backend_name,
        input_path=input_path,
        output_dir=dest_dir,
        markdown_files=all_mds,
        merged_markdown=None,
        images_dir=images_dir,
        total_pages=total_pages,
        parts=[
            PartResult(
                index=i,
                name=src_pdf.name,
                md_path=cr.merged_markdown or (cr.markdown_files[0] if cr.markdown_files else None),
                status="done",
                images_count=cr.images_unique,
            )
            for i, (src_pdf, cr) in enumerate(items, start=1)
        ],
        images_total=sum(cr.images_total for _, cr in items),
        images_deduplicated=sum(cr.images_deduplicated for _, cr in items),
        warnings=list(warnings),
        metadata=meta,
    )


__all__ = [
    "ANSI_ESCAPE_RE",
    "strip_ansi",
    "decrypt_pdf_to_file",
    "ensure_decrypted_pdfs",
    "PreparedPdfBatch",
    "prepare_pdf_for_extraction",
    "compute_item_output_dirs",
    "preflight_resume_items",
    "build_extract_result",
]
