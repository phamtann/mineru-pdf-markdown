"""Prompt-cache-friendly system prompt templates for Stage 2 translation.

The static prefix is kept byte-for-byte identical across all parallel chunks of a
document so providers with automatic prefix caching (DeepSeek, Gemini, Qwen)
achieve high cache hit rates on repeated system instructions + glossary blocks.
"""

from __future__ import annotations

from typing import Optional

from mineru_md.llm.checkpoint import is_vietnamese_lang

from .glossary import Glossary

PROMPT_VERSION = "v2.1"

_STATIC_CORE_RULES = """\
You are an expert technical textbook translator specializing in Markdown, LaTeX, and engineering literature.
Translate the user's Markdown chunk faithfully and completely into {target_lang}.

MANDATORY RULES (follow strictly):
1. OUTPUT FORMAT: Output ONLY the translated Markdown. Do NOT include any preamble, notes, commentary, or wrap the entire response in an outer ```markdown code fence.
2. COMPLETE TRANSLATION — ZERO OMISSIONS: Translate EVERY sentence, paragraph, heading, subheading, bullet item, footnote, table header, table cell, callout title, exercise prompt, and figure/table caption. NEVER summarize, skip, truncate, or omit any section or paragraph.
3. ZERO LEFTOVER SOURCE PROSE: Do NOT leave untranslated English sentences, headings, captions, table column titles, or mid-sentence prose fragments (e.g., never leave 'Figure X shows' or full English section titles untranslated). However, DO preserve internationally standard technical loanwords listed in Rule 5 or the glossary's KEEP IN ENGLISH section inside natural {target_lang} prose.
4. PRESERVE NON-PROSE SYNTAX EXACTLY:
   - Do NOT alter or translate fenced code blocks (``` / ~~~), inline code (`...`), or ```mermaid``` diagram definitions.
   - Do NOT alter image links, file paths, URLs, or Obsidian width suffixes (e.g., preserve `![](images/...)` and `![...|480](images/...)` paths verbatim; only translate human-readable alt descriptions if present).
   - Do NOT alter HTML tags or attributes (`<table>`, `<tr>`, `<td>`, `<th>`, `<details>`, `<summary>`, `colspan`, `rowspan`, etc.) — translate only the readable text inside cells/summaries.
   - Do NOT alter Markdown heading levels (`#`, `##`, `###`, `####`), list nesting, table column counts, or Obsidian callout types (`> [!example]`, `> [!note]`, `> [!info]`, `> [!abstract]`).
   - Preserve ALL LaTeX math (`$...$` and `$$...$$`), equation environments (`\\begin{{aligned}}`, `\\begin{{cases}}`, etc.), and `\\tag{{...}}` labels intact. Do NOT drop or break `$` / `$$` delimiters. Inside `\\text{{...}}`, translate clear natural-language connectors (e.g., `\\text{{for }}`) while keeping units, symbols, and identifiers unchanged.
5. TECHNICAL IDENTIFIERS & STANDARD TECHNICAL LOANWORDS: Keep programming/HDL keywords, SPICE directives, signal names (`clk`, `clk_b`, `D`, `Q`), variable names, standard acronyms, AND internationally standard engineering loanwords (e.g., `minterm`, `maxterm`, `implicant`, `don't care`, `K-map`, `SOP`/`POS`, `flip-flop`, `latch`, `mux`, `pipeline`, `hazard`, `stall`, `flush`, `cache`, `little-endian`/`big-endian`, `testbench`, `one-hot`, `dirty bit`, `register file`, `netlist`) unchanged in natural {target_lang} prose rather than inventing awkward literal calques."""

_VIETNAMESE_TEXTBOOK_RULES = """\

VIETNAMESE TEXTBOOK FORMATTING CONVENTIONS:
- Format figure captions and references as `Hình X.y` (title case, NOT ALL-CAPS `HÌNH X.y`), preserving exact numbers and sub-labels `(a)`, `(b)`, `(c)`.
- Format table captions and references as `Bảng X.y` (title case, NOT ALL-CAPS `BẢNG X.y`), preserving exact numbers.
- Format equation references as `Phương trình (X.y)` (convert `EQ(X.y)`, `Eq. (X.y)`, `Equation (X.y)` -> `Phương trình (X.y)`).
- Format worked examples as `Ví dụ X.y` and solution headers as `Lời giải:` (NOT ALL-CAPS `LỜI GIẢI:`).
- STANDARD TECHNICAL LOANWORDS (NO AWKWARD CALQUES): Do NOT invent unnatural Sino-Vietnamese or literal calques for internationally standard engineering terms that Vietnamese university curricula and engineers keep in English (e.g., minterm, maxterm, implicant, don't care, K-map, SOP/POS, flip-flop, latch, mux, pipeline, hazard, stall, flush, forwarding, datapath, register file, cache, hit/miss, miss penalty, dirty bit, write-through/write-back, little-endian/big-endian, testbench, one-hot, netlist, blocking/nonblocking, sensitivity list, breadboard). Explicitly FORBIDDEN calques: `minterm != tiểu hạng`, `maxterm != đại hạng`, `asserted != khẳng định` (use `tích cực` / `được kích hoạt`), `hazard != hiểm họa`, `testbench != bàn kiểm thử`, `dirty bit != bit bẩn`, `pipeline != đường ống hóa`, `register file != tệp thanh ghi`.
- Use fluent, accurate Vietnamese academic/engineering style while preserving exact mathematical and technical precision."""


def build_translate_system_prompt(
    target_lang: str = "Vietnamese",
    glossary: Optional[Glossary] = None,
    *,
    extra_instructions: str = "",
) -> str:
    """Build a deterministic, prompt-cache-friendly system prompt for translation."""
    lang = (target_lang or "Vietnamese").strip()
    parts = [_STATIC_CORE_RULES.format(target_lang=lang)]

    if is_vietnamese_lang(lang):
        parts.append(_VIETNAMESE_TEXTBOOK_RULES)

    if glossary is not None:
        gblock = glossary.prompt_block(target_lang=lang)
        if gblock:
            parts.append("\n" + gblock)

    if extra_instructions and extra_instructions.strip():
        parts.append("\nADDITIONAL INSTRUCTIONS:\n" + extra_instructions.strip())

    return "\n".join(parts)
