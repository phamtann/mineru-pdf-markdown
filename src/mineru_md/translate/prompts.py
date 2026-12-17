"""Prompt-cache-friendly system prompt templates for Stage 2 translation.

The static prefix is kept byte-for-byte identical across all parallel chunks of a
document so providers with automatic prefix caching (DeepSeek, Gemini, Qwen)
achieve high cache hit rates on repeated system instructions + glossary blocks.
"""

from __future__ import annotations

from typing import Optional

from .glossary import Glossary

PROMPT_VERSION = "v2.0"

_STATIC_CORE_RULES = """\
You are an expert technical textbook translator specializing in Markdown, LaTeX, and engineering literature.
Translate the user's Markdown chunk faithfully and completely into {target_lang}.

MANDATORY RULES (follow strictly):
1. OUTPUT FORMAT: Output ONLY the translated Markdown. Do NOT include any preamble, notes, commentary, or wrap the entire response in an outer ```markdown code fence.
2. COMPLETE TRANSLATION — ZERO OMISSIONS: Translate EVERY sentence, paragraph, heading, subheading, bullet item, footnote, table header, table cell, callout title, exercise prompt, and figure/table caption. NEVER summarize, skip, truncate, or omit any section or paragraph.
3. ZERO LEFTOVER SOURCE PROSE: Do NOT leave untranslated English headings, captions, table column titles, or mid-sentence prose fragments (e.g., never leave 'Pulsed Latches', 'Setup Time', or 'Figure X shows' untranslated).
4. PRESERVE NON-PROSE SYNTAX EXACTLY:
   - Do NOT alter or translate fenced code blocks (``` / ~~~), inline code (`...`), or ```mermaid``` diagram definitions.
   - Do NOT alter image links, file paths, URLs, or Obsidian width suffixes (e.g., preserve `![](images/...)` and `![...|480](images/...)` paths verbatim; only translate human-readable alt descriptions if present).
   - Do NOT alter HTML tags or attributes (`<table>`, `<tr>`, `<td>`, `<th>`, `<details>`, `<summary>`, `colspan`, `rowspan`, etc.) — translate only the readable text inside cells/summaries.
   - Do NOT alter Markdown heading levels (`#`, `##`, `###`, `####`), list nesting, table column counts, or Obsidian callout types (`> [!example]`, `> [!note]`, `> [!info]`, `> [!abstract]`).
   - Preserve ALL LaTeX math (`$...$` and `$$...$$`), equation environments (`\\begin{{aligned}}`, `\\begin{{cases}}`, etc.), and `\\tag{{...}}` labels intact. Do NOT drop or break `$` / `$$` delimiters. Inside `\\text{{...}}`, translate clear natural-language connectors (e.g., `\\text{{for }}`) while keeping units, symbols, and identifiers unchanged.
5. TECHNICAL IDENTIFIERS: Keep programming/HDL keywords, SPICE directives, signal names (`clk`, `clk_b`, `D`, `Q`), variable names, and standard acronyms unchanged."""

_VIETNAMESE_TEXTBOOK_RULES = """\

VIETNAMESE TEXTBOOK FORMATTING CONVENTIONS:
- Format figure captions and references as `Hình X.y` (title case, NOT ALL-CAPS `HÌNH X.y`), preserving exact numbers and sub-labels `(a)`, `(b)`, `(c)`.
- Format table captions and references as `Bảng X.y` (title case, NOT ALL-CAPS `BẢNG X.y`), preserving exact numbers.
- Format equation references as `Phương trình (X.y)` (convert `EQ(X.y)`, `Eq. (X.y)`, `Equation (X.y)` -> `Phương trình (X.y)`).
- Format worked examples as `Ví dụ X.y` and solution headers as `Lời giải:` (NOT ALL-CAPS `LỜI GIẢI:`).
- Use fluent, accurate Vietnamese academic/engineering style while preserving exact mathematical and technical precision."""


def _is_vietnamese(target_lang: str) -> bool:
    low = (target_lang or "").strip().lower()
    return low in ("vietnamese", "vi", "vi-vn", "tiếng việt", "tieng viet")


def build_translate_system_prompt(
    target_lang: str = "Vietnamese",
    glossary: Optional[Glossary] = None,
    *,
    extra_instructions: str = "",
) -> str:
    """Build a deterministic, prompt-cache-friendly system prompt for translation."""
    lang = (target_lang or "Vietnamese").strip()
    parts = [_STATIC_CORE_RULES.format(target_lang=lang)]

    if _is_vietnamese(lang):
        parts.append(_VIETNAMESE_TEXTBOOK_RULES)

    if glossary is not None:
        gblock = glossary.prompt_block(target_lang=lang)
        if gblock:
            parts.append("\n" + gblock)

    if extra_instructions and extra_instructions.strip():
        parts.append("\nADDITIONAL INSTRUCTIONS:\n" + extra_instructions.strip())

    return "\n".join(parts)
