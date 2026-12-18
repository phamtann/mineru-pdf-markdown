"""Atomic `.done` resume markers with file-existence and config-signature validation."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from mineru_md.extract.consolidator import ConsolidateResult, sha256_file
from mineru_md.logging_utils import nfc_str

DONE_MARKER_NAME = ".done"
_DONE_MARKER_NAME = DONE_MARKER_NAME


def compute_resume_signature(
    pdf_path: Path,
    *,
    tier: Optional[str] = None,
    pages_per_split: Optional[int] = None,
    language: Optional[str] = None,
    merge: Optional[bool] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute a deterministic resume signature binding input PDF content + extraction config."""
    resolved = Path(pdf_path).expanduser().resolve()
    stat = resolved.stat()
    sig: Dict[str, Any] = {
        "input_name": nfc_str(resolved.name),
        "input_size": stat.st_size,
        "input_sha256": sha256_file(resolved),
    }
    if tier is not None:
        sig["tier"] = str(tier).strip().lower()
    if pages_per_split is not None:
        sig["pages_per_split"] = int(pages_per_split)
    if language is not None:
        sig["language"] = str(language).strip()
    if merge is not None:
        sig["merge"] = bool(merge)
    if extra:
        for k, v in extra.items():
            if v is not None:
                sig[str(k)] = v
    return sig


def _is_nonempty_markdown(path: Path) -> bool:
    """Return True if ``path`` is an existing file with non-whitespace content."""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        return bool(path.read_text(encoding="utf-8", errors="replace").strip())
    except OSError:
        return False


def _signature_matches(
    stored: Any,
    expected: Mapping[str, Any],
) -> bool:
    if not isinstance(stored, Mapping):
        return False
    for key, exp_val in expected.items():
        if exp_val is None:
            continue
        if stored.get(key) != exp_val:
            return False
    return True


def load_resume_result(
    item_out_dir: Path,
    expected_stem: str,
    *,
    expected_signature: Optional[Mapping[str, Any]] = None,
) -> Optional[ConsolidateResult]:
    """Load and validate a completed ``.done`` marker, returning ``None`` if stale or broken.

    Validation rules:
    - ``.done`` file must exist in ``item_out_dir``.
    - If ``expected_signature`` is supplied AND the marker contains a ``signature`` block,
      every expected field (input hash, tier, pages_per_split, etc.) must match.
    - Every referenced Markdown output file (and ``merged_markdown`` when present) must
      exist on disk and contain non-empty text.
    - Legacy plain-text (``"ok"``) or pre-signature JSON markers remain supported as long
      as valid non-empty Markdown files exist in ``item_out_dir``.
    """
    done_file = item_out_dir / DONE_MARKER_NAME
    if not done_file.is_file():
        return None

    try:
        raw_text = done_file.read_text(encoding="utf-8")
    except OSError:
        return None

    parsed: Optional[Dict[str, Any]] = None
    try:
        loaded = json.loads(raw_text)
        if isinstance(loaded, dict):
            parsed = loaded
    except (ValueError, TypeError):
        parsed = None

    if parsed is not None and "output_dir" in parsed:
        if expected_signature is not None and "signature" in parsed:
            if not _signature_matches(parsed.get("signature"), expected_signature):
                return None

        md_files = [Path(p) for p in parsed.get("markdown_files", []) if p]
        merged = Path(parsed["merged_markdown"]) if parsed.get("merged_markdown") else None
        if not md_files:
            return None
        if not all(_is_nonempty_markdown(p) for p in md_files):
            return None
        if merged is not None and not _is_nonempty_markdown(merged):
            return None

        out_dir = Path(parsed["output_dir"])
        if not out_dir.is_dir():
            return None
        images_dir = Path(parsed.get("images_dir", item_out_dir / "images"))
        return ConsolidateResult(
            output_dir=out_dir,
            markdown_files=md_files,
            merged_markdown=merged,
            images_dir=images_dir,
            parts_count=int(parsed.get("parts_count", max(1, len(md_files)))),
            images_total=int(parsed.get("images_total", 0)),
            images_unique=int(parsed.get("images_unique", 0)),
            images_deduplicated=int(parsed.get("images_deduplicated", 0)),
            missing_images=list(parsed.get("missing_images", [])),
        )

    # Legacy plain-text .done marker (e.g. "ok\n"): still require non-empty .md on disk.
    md_files = [p for p in sorted(item_out_dir.glob("*.md")) if _is_nonempty_markdown(p)]
    if not md_files:
        return None
    preferred = item_out_dir / f"{expected_stem}.md"
    merged = preferred if _is_nonempty_markdown(preferred) else md_files[0]
    images_dir = item_out_dir / "images"
    img_count = sum(1 for p in images_dir.iterdir() if p.is_file()) if images_dir.is_dir() else 0
    return ConsolidateResult(
        output_dir=item_out_dir,
        markdown_files=md_files,
        merged_markdown=merged,
        images_dir=images_dir,
        parts_count=max(1, len(md_files)),
        images_total=img_count,
        images_unique=img_count,
        images_deduplicated=0,
    )


def write_resume_marker(
    item_out_dir: Path,
    con_res: ConsolidateResult,
    *,
    signature: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically write ``.done`` metadata (with optional config/input signature) to ``item_out_dir``."""
    item_out_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "version": 2,
        "output_dir": str(con_res.output_dir),
        "markdown_files": [str(p) for p in con_res.markdown_files],
        "merged_markdown": str(con_res.merged_markdown) if con_res.merged_markdown else None,
        "images_dir": str(con_res.images_dir),
        "parts_count": con_res.parts_count,
        "images_total": con_res.images_total,
        "images_unique": con_res.images_unique,
        "images_deduplicated": con_res.images_deduplicated,
        "missing_images": list(con_res.missing_images),
    }
    if signature is not None:
        payload["signature"] = dict(signature)

    done_path = item_out_dir / DONE_MARKER_NAME
    tmp_path = item_out_dir / f"{DONE_MARKER_NAME}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        last_exc: Optional[OSError] = None
        for attempt in range(5):
            try:
                os.replace(tmp_path, done_path)
                return done_path
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.05 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        return done_path
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


__all__ = [
    "DONE_MARKER_NAME",
    "compute_resume_signature",
    "load_resume_result",
    "write_resume_marker",
]
