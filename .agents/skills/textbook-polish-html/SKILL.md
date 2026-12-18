---
name: textbook-polish-html
description: Execute Stage 3 (deterministic Obsidian polish, visual image audit, floating-figure repair, safe backlink rename, verify-md) and Stage 4 (offline static MathML build-html + verify-html) on translated textbook chapters using the mineru-md CLI without vault pollution.
---

# Textbook Polish & Offline MathML HTML Skill (Stages 3–4)

Use this skill when the user has a translated Vietnamese textbook Markdown chapter (e.g., `chapter.vi.md` + sibling `images/` produced by Stage 1 Modal Serverless L4 / Colab GPU + Stage 2 Antigravity Hydrogen zero-API-cost translation or standalone LLM APIs) and wants a publication-grade **Obsidian textbook note** (`textbook-layout.css`) plus a **100% offline MathML HTML reader** verified by both quality gates.

## Hard Invariants (NEVER Violate)

1. **Zero Vault Pollution**: NEVER create `node_modules/`, temporary scripts, `*.json` reports, or `.ipynb` files inside the user's Obsidian vault. Write all scratch/report files to a temporary directory outside the vault. KaTeX lives exclusively in the external cache (`%LOCALAPPDATA%\mineru-pdf-markdown\katex` or `MINERU_KATEX_DIR`, checked via `mineru-md doctor`).
2. **CLI-First Execution**: Always invoke the project's local `uv` environment (`.venv\Scripts\mineru-md.exe` or `uv run mineru-md` inside the repository root) for deterministic formatting, image auditing, backlink-safe renaming, KaTeX MathML rendering, and verification. Never hand-write throwaway HTML builders or regex scripts.
3. **Never Trust Unverified Output**: Stage 3 is NOT done until `mineru-md verify-md` exits `0`. Stage 4 is NOT done until `mineru-md verify-html --md` exits `0`.
4. **Zero Content Loss**: Never summarize, abbreviate, or drop paragraphs, equations, examples, or exercises during semantic repairs. Keep all image links intact unless confirmed junk by visual inspection AND not referenced by any other chapter in the vault.
5. **512k Context-Budget Rules (Steps 1–3)**:
   - **JSON-First, Line-Window Reads**: NEVER read an entire multi-thousand-line `.md` file into context. Always inspect `polish_report.json` / `audit_report.json` (generated with `--flagged-only` so 100+ unflagged image entries are omitted) / `verify-md` JSON reports first, then call `read_file` with targeted `StartLine`/`EndLine` windows (±25 lines around `floating_figures`, warnings, or failing lines).
   - **Selective Vision & CLI Contact Sheets**: Restrict multimodal vision `read_file` ONLY to images flagged by `audit-images` (`junk_candidates`, `duplicates`, `near_duplicate`, `badge_icon`, `tiny_icon`, `blank`, `code_box_screenshot`), images adjacent to `floating_figures`, and targeted source chapter PDF pages (`pdfs/<chapter>.pdf`) triggered by **Step 2.5** (`layout_anomalies`, `code_box_screenshot`, `no_broken_boolean_tables`, `no_orphan_p_captions`). Always pass `--flagged-only --contact-sheet <out.jpg>` to `mineru-md audit-images` so the CLI automatically builds a labeled Pillow contact-sheet grid in `$env:TEMP` (instead of reading 100+ raw items or reinventing ad-hoc Pillow scripts).

## Standard Workflow (Stage 3 → Gate 1 → Stage 4 → Gate 2)

Define the CLI binary once from the repository root (portable across machines/reinstalls):
```powershell
$CLI = if (Test-Path ".\.venv\Scripts\mineru-md.exe") { ".\.venv\Scripts\mineru-md.exe" } else { "mineru-md" }
```

### Step 0 — Pre-flight Check (once per session)
```powershell
& $CLI doctor
```
Confirm Node/fnm/Bun and the external KaTeX cache are `OK`. If KaTeX is missing, run `& $CLI doctor --install-katex`.

### Step 1 — Deterministic Obsidian Polish (Free & Repeatable)
Run deterministic `polish` first to inject YAML frontmatter (`cssclasses: [textbook]` matching `.obsidian/snippets/textbook-layout.css`), enforce a single `# Chương X: <Tên chương>` H1, convert HTML `<table>` blocks to GFM and auto-align bare `| --- |` GFM columns (`:---:` for short/numeric/math/truth-table columns, `:---` for prose), strip raw HTML inline tags (`<small>`, `<em>`, `<strong>`, `<u>`) & `U+2009` thin spaces, unify `<small>` page footnotes, split horizontally/vertically mashed dual-language code fences (`systemverilog`+`vhdl`, `c`+`riscv`) with OCR hygiene & language re-classification, normalize plain `Hình` captions after tables/`$$`, assemble multi-part figure grids with escaped `\|WIDTH`, compute Pillow image widths, normalize `\tag{...}` out of `aligned`/`cases`/`array`, format callouts/footnotes/exercises, and emit floating-figure & section-gap alerts:

```powershell
& $CLI polish "<input.vi.md>" `
  -o "<output.polished.md>" `
  --title "Chương <N>: <Tên chương tiếng Việt>" `
  --book "<Tên sách>" `
  --authors "<Tác giả 1, Tác giả 2>" `
  --chapter "<N>" `
  --source-pages "<start>-<end>" `
  --tags "textbook,<domain>" `
  --json-report "<scratch>\polish_report.json"
```

Inspect `<scratch>\polish_report.json` **before** reading any Markdown lines:
- Check `floating_figures`: line numbers where a figure/table splits a sentence in half.
- Check `warnings`: any `section_gap` (missing subsection numbering from LLM truncation) or malformed LaTeX warnings.
- Use `read_file` with `StartLine`/`EndLine` (±25 lines around reported line numbers) instead of loading the full chapter.

### Step 2 — Pillow + Visual Image Audit (Multimodal Neon Inspection)
First run the read-only Pillow auditor (NEVER pass `--apply --delete-junk` blindly):

```powershell
& $CLI audit-images "<output.polished.md>" `
  --vault-root "<obsidian_vault_root>" `
  --flagged-only `
  --contact-sheet "<scratch>\audit_sheet.jpg" `
  --json-report "<scratch>\audit_report.json"
```

Then use your **multimodal vision** (`read_file` on `<scratch>\audit_sheet.jpg` first, zooming into individual image paths only when needed) ONLY on images flagged in `audit_report.json` (`junk_candidates`, `duplicates`, `near_duplicate`, `badge_icon`, `tiny_icon`, `blank`, `code_box_screenshot`) plus images adjacent to `floating_figures`:
- **`code_box_screenshot`** *(review-only, never auto-deleted)*: captures of shaded/blue-box English code listings combined with prose and schematics (e.g., `HDL Example` screenshots). When visually confirmed, transcribe the code into clean paired `systemverilog` + `vhdl` (or `c` + `riscv`) fenced blocks, translate any accompanying prose to Vietnamese, and crop the image to retain **only** the synthesized schematic or waveform.
- **`junk_candidates`** (`tiny_icon` margin icons, `badge_icon` publisher badges, `blank` crops, `decorative_bar` rules, running-header artifacts): visually confirm whether each image is truly decorative junk vs. a real symbol/diagram.
  - Only delete confirmed junk that is NOT listed in `protected_files` (cross-chapter references). Once visually confirmed safe, run `& $CLI audit-images ... --vault-root "<vault>" --apply --delete-junk` (which deletes unshared confirmed junk AND atomically removes their Markdown image references so Gate 1 `verify-md` stays green) — or edit out specific links manually if only a subset should be dropped.
- **`duplicates`**: inspect near-duplicate image pairs (`dHash`) and collapse true duplicates to one canonical `images/<hash>.jpg` reference.
- **Multi-part panels `(a)/(b)/(c)/(d)`, merged multi-figure crops & missing sub-panels**: visually verify panel order matches captions/sub-labels (fixing scrambled panels such as `(a)/(c)/(b)`), check for **merged multi-figure crops** that fuse 2–3 figures and slice through baked English captions (e.g., `2.27–2.29`, `5.4+5.5`), and check for **missing pure-vector sub-panels** (e.g., `Hình 2.14(a)` dropped while only `(b)` was cropped) or complex **proportional bit-field diagrams** (e.g., `Figure 6.26`). Recover these cleanly via **hybrid PDF-crop** from the source chapter PDF page at 200–300 DPI.
- **`missing_count > 0`**: stop and locate the missing image from Stage 1 raw output (or re-crop from the source chapter PDF) before continuing (or if OCR misparsed a simple table as broken LaTeX with no diagram, replace with a clean GFM summary table + missing-image note).

### Step 2.5 — Neon PDF-Grounded Layout Audit (Precision over Speed)
Run a quick pre-edit `verify-md` scan (writing `--json-report "<scratch>\verify_md_pre.json"`) so all structural/layout radars surface **before** Step 3 edits:

- **Universal Non-Destructive Radar Rule**: Deterministic Python (`verify-md` `layout_anomalies` warning + `audit-images` `code_box_screenshot` + `verify-html` `no_orphan_p_captions`) is a **universal, non-destructive radar** designed to be safe across ANY PDF publisher (single-column, IEEE 2-column, margin-column textbooks, datasheets/manuals). It NEVER blindly moves tables, captions, or paragraphs with fragile publisher-specific regexes.
- **Mandatory Trigger → Visual PDF Grounding**: Whenever ANY chapter triggers one or more of:
  - `layout_anomalies` *(warning radar in `verify-md`)*: consecutive captions without media, consecutive data tables missing a caption, out-of-order `Hình`/`Bảng` numbering, detached bit-ruler (`31 30 ... 0`) adjacent to a table, or prose-wedged image+caption;
  - `code_box_screenshot` *(from `audit-images`)*;
  - `no_broken_boolean_tables` *(from `verify-md`)*;
  - `no_orphan_p_captions` *(from `verify-html`)*;
  the **Neon worker MUST inspect the corresponding page(s) in the source chapter PDF (`pdfs/<chapter>.pdf`) directly via `read_file` / visual PDF inspection** — explicitly accepting extra time and tokens for textbook-grade accuracy over speed — in order to:
  1. **Restore exact textbook reading order & caption-to-figure/table pairing** (never guess which caption belongs to which table, equation, or figure).
  2. **Catch subtle OCR digit/symbol/overbar errors** (e.g., `16363` → `16383`, `0 = 1` → `\overline{0} = 1`, dropped negation bars or shifted table columns) that regex cannot know.
  3. **Decide cleanly between Markdown tables vs. image crops**: keep clean GFM tables when Markdown represents the data faithfully, and crop/render cleanly as an image from `pdfs/<chapter>.pdf` at 200–300 DPI (using `<slug>.layout.json` bbox hints + `mineru-md crop-pdf` when `pypdfium2` is installed, or Pillow/WinRT fallback) when a proportional bit-field, vector schematic, or multi-panel diagram cannot be faithfully represented in Markdown.

### Step 3 — Targeted Semantic Polish (Neon-Only High-Value Edits)
Using `edit_file` directly on `<output.polished.md>` (inspecting only targeted ±25-line windows via `read_file` with `StartLine`/`EndLine`, and **NOT** passing `--llm` to `polish` during interactive Step 3 repairs — direct targeted edits avoid extra API cost and prevent overwriting manual fixes), fix ONLY the structural/semantic issues deterministic code cannot solve:
1. **Floating-figure sentence splits** (from `floating_figures` in `polish_report.json`): rejoin the broken sentence cleanly in prose and move the figure block (`![]()` + `*Hình X.Y: ...*`) cleanly between paragraphs (also re-attach captions separated from their image by a wedged prose paragraph).
2. **Terminology & untranslated headings / captions / table headers**: translate leftover English headings or caption prefixes while strictly preserving **Tier A English technical terms** (not just acronyms — keep `minterm`, `maxterm`, `implicant`, `don't care`, `K-map`, `SOP`/`POS`, `pipeline`, `hazard`, `stall`, `forwarding`, `cache`, `latch`, `flip-flop`, `mux`, `testbench`, `dirty bit`, `one-hot`, `register file`, `little-endian`/`big-endian`, `netlist`, `.text`/`.data`, plus acronyms like RISC-V, CMOS, ALU, FSM, RTL, SRAM, DRAM; **never** translate `asserted` as `khẳng định`). Review and fix any `terminology_calques` warnings from `verify-md`.
3. **Gate-flagged structural, code & OCR artifacts**:
   - Fix any `no_broken_boolean_tables` findings (OCR-dropped overbars producing duplicate `A B` / `A + B` truth-table cells or impossible axioms `0 = 1` / `1 = 0`), `no_raw_html_inline_tags` leaks (`<small>`, `<em>`, `<strong>`), and punctuation-flanked raw bold leaks (e.g., `**process(**`).
   - Fix **displaced or missing `Ví dụ HDL` / `Ví dụ mã` headings** (headings placed *after* their code block instead of before, or omitted) and translate any **untrapped English prose** extracted out of mashed 2-column HDL/ISA code fences.
   - Repair garbled equation symbols, split display equations, or mis-leveled sub-headings (`##` vs `###`) without altering mathematical meaning.
4. **Section-gap check**: if `verify-md` or `polish` flags a missing section (e.g., `10.4.1–10.4.5`), compare against the Stage 1 raw English `.md` (`--source`) and re-translate ONLY the missing section instead of re-running the whole chapter.

### Step 4 — Optional Safe Vault Rename (with Backlink Preservation)
If the file needs a clean Vietnamese chapter filename inside the vault, ALWAYS preview dry-run first:
```powershell
& $CLI rename "<output.polished.md>" "Chương <N> - <Tên chương>.md" --vault-root "<obsidian_vault_root>"
# Review affected [[wikilinks]], then apply:
& $CLI rename "<output.polished.md>" "Chương <N> - <Tên chương>.md" --vault-root "<obsidian_vault_root>" --apply
```

### Step 5 — Gate 1: Independent Markdown Quality Gate
```powershell
& $CLI verify-md "<final_chapter.md>" --source "<raw_english.md>" --vault-root "<obsidian_vault_root>"
```
- **Required**: Exit code `0` (all error-severity checks `PASS`).
- If any check fails (broken image, duplicate H1, leftover `<table>`, `no_raw_html_inline_tags`, `no_broken_boolean_tables`, unmatched `$`, mashed/misclassified code fences, section gap, YAML schema error), fix it and re-run until `PASS`.
- **Warning Radars (Review & Ground in PDF)**: Always inspect `layout_anomalies` (non-destructive warning radar for consecutive captions without media, consecutive uncaptioned data tables, out-of-order `Hình`/`Bảng` numbering, detached bit-rulers `31 30 ... 0`, prose-wedged captions) and `code_fence_hygiene` (unbalanced `{`/`}` braces in C/SystemVerilog fences or Unicode `U+2212` minus leaks) and resolve via **Step 2.5** (`pdfs/<chapter>.pdf` inspection) before Stage 4; also resolve actionable `terminology_calques` warnings in Step 3.

### Step 6 — Stage 4: Build Offline Static MathML HTML
```powershell
& $CLI build-html "<final_chapter.md>" `
  -o "<final_chapter.html>" `
  --theme dark `
  --offline-strict
```
*(KaTeX MathML is ALWAYS 100% static/offline with zero CDN scripts. `--offline-strict` is the recommended default so Google Fonts are also omitted and Step 7 passes verbatim for air-gapped zero-network HTML. Omit `--offline-strict` in **both** Step 6 and Step 7 only if you explicitly want Google Fonts `Be Vietnam Pro`/`JetBrains Mono`.)*
- **Automatic Textbook Layout Enhancements**: `build-html` automatically groups consecutive `(systemverilog|verilog, vhdl)` and `(c, riscv|asm)` fences into a responsive **2-column `.code-pair`** grid, applies **100%-offline syntax highlighting** (zero external JS/CDN) with high-contrast elevated slate Dark / tinted Light code surfaces and language pills, renders **auto-centered compact tables** with crisp vertical column borders, and attaches **centered captions** to images, tables, and `$$` display math — intentionally **not** swallowing a 2nd consecutive caption into `$$...$$` math or tables so misplaced captions surface loudly at Gate 2 instead of being silently hidden.

### Step 7 — Gate 2: Independent HTML Parity & Quality Gate
```powershell
& $CLI verify-html "<final_chapter.html>" --md "<final_chapter.md>" --offline-strict
```
*(Matches Step 6 verbatim; omit `--offline-strict` only if Step 6 was intentionally built without it.)*
- **Required**: Exit code `0` — `0` `<merror>`, `0` raw `$$`/LaTeX leaks, `0` leaked placeholders, `0` visibly escaped HTML tags (`no_escaped_html_tags`), `0` unattached `<p>` captions (`no_orphan_p_captions` — note `builder.py` intentionally does **not** swallow a 2nd consecutive caption into `$$...$$` math or tables so misplaced captions fail loudly and trigger **Step 2.5** PDF-grounded inspection rather than hiding a layout bug), valid local `<img>` paths, valid inline JS syntax, `0` external URLs (when `--offline-strict`), and **100% parity** (headings, images, captions, tables, callouts, code blocks including `.code-pair > .code-block` 1:1 count, footnotes, exercises).

## Full-Book Orchestration (Delegated to `book-autopilot`)
This skill covers **Stage 3–4 chapter polish & offline MathML HTML only**. When starting from a full textbook PDF or processing multiple chapters, load and follow `.agents/skills/book-autopilot/SKILL.md` (`book-autopilot`) for:
- Stage 0–2 (`book plan` / `book split` / `book run` using **Modal Serverless L4** primary, or **Colab L4** fallback with 60s retry / opt-in `--fallback-gpu A100` — **NEVER `--gpu T4`**)
- Multi-chapter 512k context-budget batching (1 fresh 0%-context worker per chapter in batches of 3–4 via `/swarm`, or `/compact` every 2–3 chapters)
- Incremental `index.html` rebuilds (`book run --from build-html --to verify-html --offline-strict --build-index`) and clean Obsidian vault publishing (`mineru-md book publish <work_dir> <vault_book_dir> --offline-strict`, Playbook H).

## Concise Completion Report Format
When finished, report in a compact table:
- Final `.md` and `.html` paths (clickable links)
- `verify-md` result (checks passed, image count, warnings)
- `verify-html` result (MathML inline+display counts, `<merror>` = 0, parity 100%, JS valid)
- Visual fixes applied (floating figures rejoined, junk images removed, section gaps recovered)
