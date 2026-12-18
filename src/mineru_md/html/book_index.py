"""Offline Book Index HTML Builder (``index.html`` landing page).

Generates an offline, zero-dependency textbook landing page matching the
Catppuccin Dark / Academic Paper Light visual language of
:mod:`mineru_md.html.builder`. Supports both nested pipeline workspaces
(``chapters/<slug>/<chapter>.html``) and flat Obsidian Vault layouts
(``./<percent_encoded_filename>.html`` via ``flat_layout=True``).
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import quote

from mineru_md.html.builder import _GOOGLE_FONTS_HREF, _SHARED_THEME_TOKENS_CSS
from mineru_md.logging_utils import nfc_path

_STYLE_SCRIPT_BLOCK_RE = re.compile(
    r"<(style|script)\b[^>]*>.*?</\1\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_H1_RE = re.compile(r"<h1\b[^>]*>(.*?)</h1>", flags=re.IGNORECASE | re.DOTALL)
_HTML_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", flags=re.IGNORECASE | re.DOTALL)
_HTML_ANNOTATION_RE = re.compile(
    r"<annotation\b[^>]*>.*?</annotation\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_MD_FM_TITLE_RE = re.compile(r"^title:\s*[\"']?(.+?)[\"']?\s*$", flags=re.MULTILINE)
_MD_H1_RE = re.compile(r"^#\s+(.+?)\s*$", flags=re.MULTILINE)


def _chapter_kind_badge(kind: str, number: Optional[str]) -> str:
    if kind == "chapter":
        return f"Chương {number}" if number else "Chương"
    if kind == "appendix":
        return f"Phụ lục {number}" if number else "Phụ lục"
    if kind == "front_matter":
        return "Phần mở đầu"
    if kind == "back_matter":
        return "Phần cuối sách"
    return kind.replace("_", " ").title()


def _clean_extracted_html_text(inner_html: str) -> str:
    """Strip MathML ``<annotation>`` and HTML tags, unescape entities, drop trailing ``#``."""
    no_ann = _HTML_ANNOTATION_RE.sub("", inner_html)
    plain = html_lib.unescape(_HTML_TAG_STRIP_RE.sub("", no_ann))
    plain = re.sub(r"\s+", " ", plain).strip()
    plain = re.sub(r"\s*#\s*$", "", plain).strip()
    return plain


def extract_chapter_display_title(item: Any) -> str:
    """Prefer translated/polished ``<h1>`` title from built HTML or Markdown over raw manifest title.

    Scans past embedded ``<style>...</style>`` and ``<script>...</script>`` blocks (which
    often exceed 45 KB) instead of truncating at 16 KB, so every chapter card displays its
    true chapter ``<h1>`` instead of falling back to ``<title>``.
    """
    html_path = getattr(item, "html_path", None)
    if html_path is not None:
        hp = nfc_path(html_path)
        if hp.is_file():
            try:
                raw_html = hp.read_text(encoding="utf-8", errors="ignore")
                stripped_html = _STYLE_SCRIPT_BLOCK_RE.sub("", raw_html)
                for pat in (_HTML_H1_RE, _HTML_TITLE_RE):
                    m = pat.search(stripped_html)
                    if m:
                        cleaned = _clean_extracted_html_text(m.group(1))
                        if cleaned and cleaned.lower() not in ("ch1", "ch2", "document"):
                            return cleaned
            except OSError:
                pass

    for attr in ("polished_md", "translated_md"):
        md_cand = getattr(item, attr, None)
        if md_cand is not None:
            mp = nfc_path(md_cand)
            if mp.is_file():
                try:
                    head = mp.read_text(encoding="utf-8", errors="ignore")[:8192].lstrip("\ufeff")
                    if head.startswith("---"):
                        end_idx = head.find("\n---", 3)
                        if end_idx != -1:
                            fm_m = _MD_FM_TITLE_RE.search(head[3:end_idx])
                            if fm_m and fm_m.group(1).strip():
                                return fm_m.group(1).strip()
                    h1_m = _MD_H1_RE.search(head)
                    if h1_m and h1_m.group(1).strip():
                        return h1_m.group(1).strip()
                except OSError:
                    pass

    return str(item.chapter.title)


# Backward-compatible private alias for pipeline.py delegation
_extract_chapter_display_title = extract_chapter_display_title


def _compute_book_storage_key(book_title: str) -> str:
    """Hash the full ``book_title`` so editions sharing a 40-char prefix never collide."""
    digest = hashlib.sha256(book_title.encode("utf-8")).hexdigest()[:16]
    return f"mineru-book-index-theme:{digest}"


def _encode_chapter_href(html_path: Path, dest_dir: Path, *, flat_layout: bool) -> str:
    """Build a URL percent-encoded relative ``href`` for nested or flat vault layout."""
    resolved_html = nfc_path(html_path).resolve()
    if flat_layout:
        filename = unicodedata.normalize("NFC", resolved_html.name)
        return f"./{quote(filename, safe='')}"
    try:
        rel = resolved_html.relative_to(dest_dir)
        rel_posix = unicodedata.normalize("NFC", rel.as_posix())
        return quote(rel_posix, safe="/")
    except ValueError:
        abs_posix = unicodedata.normalize("NFC", resolved_html.as_posix())
        return quote(abs_posix, safe="/:")


def build_book_index_html(
    manifest: Any,
    chapter_outcomes: Sequence[Any],
    out_dir: Path | str,
    *,
    theme: str = "dark",
    offline_strict: bool = False,
    flat_layout: bool = False,
) -> Path:
    """Generate an offline ``index.html`` landing page linking all built chapter HTMLs.

    Parameters
    ----------
    manifest:
        Book manifest exposing ``book_title``, ``authors``, ``total_pages``,
        and ``detection_method``.
    chapter_outcomes:
        Sequence of chapter outcomes exposing ``chapter``, ``status``,
        ``html_path``, and optional ``polished_md`` / ``translated_md``.
    out_dir:
        Destination directory where ``index.html`` is written.
    theme:
        Default theme (``"dark"`` or ``"light"``).
    offline_strict:
        When True, omits external Google Fonts links for air-gapped offline HTML.
    flat_layout:
        When True, links each chapter as ``./<percent_encoded_filename>.html``
        for flat Obsidian Vault publishing; when False, links relative to
        ``out_dir`` (typically ``chapters/<slug>/<file>.html``).
    """
    dest_dir = nfc_path(out_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    index_path = dest_dir / "index.html"

    theme_default = "light" if (theme or "").strip().lower() == "light" else "dark"
    book_title = str(manifest.book_title)
    authors_str = ", ".join(str(a) for a in (manifest.authors or ()))
    total_selected_pages = sum(int(c.chapter.page_count) for c in chapter_outcomes)
    ready_count = sum(
        1
        for c in chapter_outcomes
        if getattr(c, "html_path", None) is not None and nfc_path(c.html_path).is_file()
    )
    storage_key = _compute_book_storage_key(book_title)
    storage_key_json = json.dumps(storage_key, ensure_ascii=False).replace("</", "<\\/")

    fonts_block = ""
    if not offline_strict:
        fonts_block = (
            '  <link rel="preconnect" href="https://fonts.googleapis.com">\n'
            '  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
            f'  <link rel="stylesheet" href="{_GOOGLE_FONTS_HREF}">\n'
        )

    cards_html: list[str] = []
    for item in chapter_outcomes:
        ch = item.chapter
        badge = _chapter_kind_badge(ch.kind, ch.number)
        pages_text = f"Trang PDF {ch.start_page_1based}–{ch.end_page_1based} · {ch.page_count} trang"
        href: Optional[str] = None
        if getattr(item, "html_path", None) is not None:
            href = _encode_chapter_href(Path(item.html_path), dest_dir, flat_layout=flat_layout)

        status_cls = f"status-{item.status}"
        status_label = {
            "done": "Sẵn sàng",
            "failed": "Lỗi",
            "skipped": "Bỏ qua",
            "dry-run": "Dự kiến",
        }.get(item.status, str(item.status))

        display_title = extract_chapter_display_title(item)
        title_esc = html_lib.escape(display_title)
        badge_esc = html_lib.escape(badge)
        pages_esc = html_lib.escape(pages_text)
        kind_cls = f"kind-{html_lib.escape(ch.kind)}"
        search_hay = f"{badge} {display_title} {ch.title}".lower()

        inner = (
            f'          <div class="card-top">\n'
            f'            <span class="chapter-badge {kind_cls}">{badge_esc}</span>\n'
            f'            <span class="status-pill {status_cls}">{html_lib.escape(status_label)}</span>\n'
            f'          </div>\n'
            f'          <h2 class="card-title">{title_esc}</h2>\n'
            f'          <div class="card-meta">\n'
            f'            <span>{pages_esc}</span>\n'
            f'            <span class="card-cta">{"Đọc chương →" if href else "Chưa tạo HTML"}</span>\n'
            f'          </div>'
        )
        if href:
            cards_html.append(
                f'        <a class="chapter-card" href="{html_lib.escape(href)}" '
                f'data-search="{html_lib.escape(search_hay)}">\n'
                f"{inner}\n"
                f"        </a>"
            )
        else:
            cards_html.append(
                f'        <div class="chapter-card chapter-card-disabled" '
                f'data-search="{html_lib.escape(search_hay)}">\n'
                f"{inner}\n"
                f"        </div>"
            )

    authors_html = (
        f'        <p class="book-authors">{html_lib.escape(authors_str)}</p>\n' if authors_str else ""
    )

    page_html = f"""<!DOCTYPE html>
<html lang="vi" data-theme="{theme_default}" data-storage-key="{html_lib.escape(storage_key)}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{html_lib.escape(book_title)} — Mục lục sách</title>
  <script>
    (function() {{
      try {{
        var t = localStorage.getItem({storage_key_json});
        if (t === 'light' || t === 'dark') {{
          document.documentElement.setAttribute('data-theme', t);
        }}
      }} catch (e) {{}}
    }})();
  </script>
{fonts_block}  <style>
{_SHARED_THEME_TOKENS_CSS}
    *, *::before, *::after {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: var(--font-sans);
      background: var(--bg-page);
      color: var(--text-primary);
      line-height: 1.6;
      min-height: 100vh;
    }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      padding: 0.75rem 1.5rem;
      background: var(--topbar-bg);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
    }}
    .brand {{ font-weight: 700; color: var(--text-heading); font-size: 0.98rem; }}
    .icon-btn {{
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      padding: 0.42rem 0.85rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg-surface);
      color: var(--text-primary);
      font: inherit;
      font-size: 0.86rem;
      cursor: pointer;
      transition: border-color var(--transition), transform var(--transition);
    }}
    .icon-btn:hover {{ border-color: var(--accent); }}
    .container {{ max-width: 1040px; margin: 0 auto; padding: 2.25rem 1.5rem 4rem; }}
    .hero {{
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 1.85rem 2rem;
      box-shadow: var(--shadow-sm);
      margin-bottom: 1.75rem;
    }}
    .eyebrow {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--accent);
      font-weight: 600;
      margin-bottom: 0.4rem;
    }}
    .hero h1 {{
      margin: 0 0 0.45rem;
      font-size: clamp(1.5rem, 2.8vw, 2.15rem);
      color: var(--text-heading);
      line-height: 1.25;
    }}
    .book-authors {{ margin: 0 0 1rem; color: var(--text-secondary); font-size: 1rem; }}
    .stats-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      margin-bottom: 1.15rem;
    }}
    .stat-chip {{
      font-family: var(--font-mono);
      font-size: 0.8rem;
      padding: 0.3rem 0.7rem;
      border-radius: 999px;
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      color: var(--text-secondary);
    }}
    .filter-input {{
      width: 100%;
      max-width: 420px;
      padding: 0.58rem 0.9rem;
      border-radius: 9px;
      border: 1px solid var(--border);
      background: var(--bg-page);
      color: var(--text-primary);
      font: inherit;
      font-size: 0.92rem;
    }}
    .filter-input:focus {{ outline: 2px solid var(--accent); outline-offset: 1px; }}
    .chapter-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(295px, 1fr));
      gap: 1rem;
    }}
    .chapter-card {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 0.75rem;
      text-decoration: none;
      color: inherit;
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 1.15rem 1.25rem;
      box-shadow: var(--shadow-sm);
      transition: transform var(--transition), border-color var(--transition);
    }}
    a.chapter-card:hover {{
      transform: translateY(-2px);
      border-color: var(--accent);
    }}
    .chapter-card-disabled {{ opacity: 0.68; }}
    .card-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
    }}
    .chapter-badge {{
      font-family: var(--font-mono);
      font-size: 0.76rem;
      font-weight: 600;
      padding: 0.2rem 0.55rem;
      border-radius: 6px;
      background: var(--bg-elevated);
      color: var(--accent);
    }}
    .kind-appendix {{ color: var(--accent-purple); }}
    .kind-front_matter, .kind-back_matter {{ color: var(--text-secondary); }}
    .status-pill {{
      font-size: 0.74rem;
      font-weight: 600;
      padding: 0.16rem 0.5rem;
      border-radius: 999px;
      border: 1px solid var(--border);
    }}
    .status-done {{ color: var(--accent-emerald); }}
    .status-failed {{ color: var(--accent-rose); }}
    .status-dry-run {{ color: var(--accent-amber); }}
    .card-title {{
      margin: 0;
      font-size: 1.02rem;
      color: var(--text-heading);
      line-height: 1.4;
    }}
    .card-meta {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      font-size: 0.82rem;
      color: var(--text-muted);
      border-top: 1px solid var(--border);
      padding-top: 0.65rem;
    }}
    .card-cta {{ color: var(--accent); font-weight: 600; white-space: nowrap; }}
    .footer {{
      margin-top: 2.5rem;
      text-align: center;
      font-size: 0.82rem;
      color: var(--text-muted);
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">{html_lib.escape(book_title)}</div>
    <button type="button" id="theme-toggle" class="icon-btn" aria-label="Chuyển giao diện sáng/tối">
      <span id="theme-label">{'Sáng' if theme_default == 'dark' else 'Tối'}</span>
    </button>
  </header>
  <main class="container">
    <section class="hero">
      <div class="eyebrow">Thư viện giáo trình Offline MathML</div>
      <h1>{html_lib.escape(book_title)}</h1>
{authors_html}      <div class="stats-row">
        <span class="stat-chip">{len(chapter_outcomes)} chương/mục</span>
        <span class="stat-chip">{ready_count} HTML sẵn sàng</span>
        <span class="stat-chip">{total_selected_pages} / {int(manifest.total_pages)} trang PDF</span>
        <span class="stat-chip">Phương pháp: {html_lib.escape(str(manifest.detection_method))}</span>
      </div>
      <input type="search" id="chapter-filter" class="filter-input" placeholder="Lọc theo tên chương hoặc số chương..." aria-label="Lọc chương">
    </section>
    <section class="chapter-grid" id="chapter-grid">
{chr(10).join(cards_html)}
    </section>
    <footer class="footer">
      Tạo bởi <code>mineru-pdf-markdown</code> · 100% HTML5 + MathML ngoại tuyến
    </footer>
  </main>
  <script>
    (function() {{
      var root = document.documentElement;
      var btn = document.getElementById('theme-toggle');
      var lbl = document.getElementById('theme-label');
      function syncLabel() {{
        var cur = root.getAttribute('data-theme') || 'dark';
        if (lbl) lbl.textContent = cur === 'dark' ? 'Sáng' : 'Tối';
      }}
      syncLabel();
      if (btn) {{
        btn.addEventListener('click', function() {{
          var next = (root.getAttribute('data-theme') === 'dark') ? 'light' : 'dark';
          root.setAttribute('data-theme', next);
          try {{ localStorage.setItem({storage_key_json}, next); }} catch (e) {{}}
          syncLabel();
        }});
      }}
      function normalizeVi(str) {{
        return (str || '')
          .replace(/\u0111/g, 'd')
          .replace(/\u0110/g, 'D')
          .normalize('NFD')
          .replace(/[\u0300-\u036f]/g, '')
          .toLowerCase();
      }}
      var input = document.getElementById('chapter-filter');
      var cards = document.querySelectorAll('#chapter-grid .chapter-card');
      if (input) {{
        input.addEventListener('input', function() {{
          var q = normalizeVi((input.value || '').trim());
          cards.forEach(function(card) {{
            var hay = normalizeVi(card.getAttribute('data-search') || '');
            card.style.display = (!q || hay.indexOf(q) !== -1) ? '' : 'none';
          }});
        }});
      }}
    }})();
  </script>
</body>
</html>
"""
    index_path.write_text(page_html, encoding="utf-8", newline="\n")
    return index_path


__all__ = [
    "build_book_index_html",
    "extract_chapter_display_title",
    "_extract_chapter_display_title",
]
