"""Shared pytest fixtures for mineru-pdf-markdown test suite."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pytest
from pypdf import PdfWriter


@pytest.fixture(autouse=True)
def _isolate_repo_root_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit/integration tests from reading host repo-root `.env` or `mineru-md.toml`."""
    monkeypatch.setattr("mineru_md.config._repo_root", lambda: None)
    try:
        import mineru_md.extract.modal_backend as _mb

        monkeypatch.setattr(_mb, "_repo_root", lambda: None)
    except Exception:
        pass


@pytest.fixture
def make_pdf(tmp_path: Path) -> Callable[..., Path]:
    """Factory fixture creating synthetic PDFs with optional outline bookmarks or encryption."""

    def _factory(
        name: str = "sample.pdf",
        num_pages: int = 5,
        outlines: Optional[List[Tuple[str, int]]] = None,
        password: Optional[str] = None,
        parent: Optional[Path] = None,
    ) -> Path:
        writer = PdfWriter()
        for _ in range(num_pages):
            writer.add_blank_page(width=595, height=842)
        if outlines:
            for title, page_idx in outlines:
                writer.add_outline_item(title=title, page_number=page_idx)
        if password:
            writer.encrypt(password)
        dest_dir = parent or tmp_path
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / name
        with open(out, "wb") as f:
            writer.write(f)
        return out

    return _factory


@pytest.fixture
def make_mineru_zip() -> Callable[..., bytes]:
    """Factory fixture producing in-memory MinerU result ZIP bytes with full.md and images."""

    def _factory(
        md_text: str,
        images: Optional[Dict[str, bytes]] = None,
        md_relpath: str = "full.md",
    ) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(md_relpath, md_text.encode("utf-8"))
            for rel, data in (images or {}).items():
                zf.writestr(rel, data)
        return buf.getvalue()

    return _factory


def is_real_katex_readable() -> bool:
    """Return True if a JS runtime and readable external KaTeX install are accessible."""
    from mineru_md.html import get_katex_cache_dir, is_katex_installed, resolve_js_runtime

    try:
        resolve_js_runtime()
    except Exception:
        return False
    if not is_katex_installed():
        return False
    katex_root = get_katex_cache_dir() / "node_modules" / "katex"
    for rel in ("dist/katex.mjs", "dist/katex.min.js", "dist/katex.js"):
        cand = katex_root / rel
        if cand.is_file():
            try:
                with open(cand, "rb") as f:
                    f.read(16)
                return True
            except OSError:
                return False
    return False

