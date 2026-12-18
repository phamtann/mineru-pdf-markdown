"""Stage 4: Offline Static MathML HTML Builder."""

from mineru_md.html.book_index import (
    build_book_index_html,
    extract_chapter_display_title,
)
from mineru_md.html.builder import HtmlBuildOptions, HtmlBuildResult, build_html
from mineru_md.html.katex_runner import (
    JsRuntime,
    KaTeXBatchRenderer,
    KaTeXRenderError,
    check_js_syntax,
    discover_js_runtime,
    ensure_katex,
    extract_latex_tag,
    get_katex_cache_dir,
    install_katex_cache,
    is_katex_installed,
    resolve_js_runtime,
)

__all__ = [
    "HtmlBuildOptions",
    "HtmlBuildResult",
    "JsRuntime",
    "KaTeXBatchRenderer",
    "KaTeXRenderError",
    "build_book_index_html",
    "build_html",
    "check_js_syntax",
    "discover_js_runtime",
    "ensure_katex",
    "extract_chapter_display_title",
    "extract_latex_tag",
    "get_katex_cache_dir",
    "install_katex_cache",
    "is_katex_installed",
    "resolve_js_runtime",
]
