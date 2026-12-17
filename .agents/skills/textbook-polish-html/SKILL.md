---
name: textbook-polish-html
description: Execute Stage 3 (deterministic Obsidian polish, visual image audit, floating-figure repair, safe backlink rename, verify-md) and Stage 4 (offline static MathML build-html + verify-html) on translated textbook chapters using the mineru-md CLI without vault pollution.
---

# Textbook Polish & Offline MathML HTML Skill (Stages 3–4)

Use this skill when the user has a translated Vietnamese textbook Markdown chapter (e.g., `chapter.vi.md` + sibling `images/` produced by Stage 1 Colab GPU + Stage 2 DeepSeek translation) and wants a publication-grade **Obsidian textbook note** (`textbook-layout.css`) plus a **100% offline MathML HTML reader** verified by both quality gates.

## Hard Invariants (NEVER Violate)

1. **Zero Vault Pollution**: NEVER create `node_modules/`, temporary scripts, `*.json` reports, or `.ipynb` files inside the user's Obsidian vault. Write all scratch/report files to a temporary directory outside the vault. KaTeX lives exclusively in the external cache (`%LOCALAPPDATA%\mineru-pdf-markdown\katex` or `MINERU_KATEX_DIR`, checked via `mineru-md doctor`).
2. **CLI-First Execution**: Always invoke the project's local `uv` environment (`.venv\Scripts\mineru-md.exe` or `uv run mineru-md` inside the repository root) for deterministic formatting, image auditing, backlink-safe renaming, KaTeX MathML rendering, and verification. Never hand-write throwaway HTML builders or regex scripts.
3. **Never Trust Unverified Output**: Stage 3 is NOT done until `mineru-md verify-md` exits `0`. Stage 4 is NOT done until `mineru-md verify-html --md` exits `0`.
4. **Zero Content Loss**: Never summarize, abbreviate, or drop paragraphs, equations, examples, or exercises during semantic repairs. Keep all image links intact unless confirmed junk by visual inspection AND not referenced by any other chapter in the vault.
5. **512k Context-Budget Rules (Steps 1–3)**:
   - **JSON-First, Line-Window Reads**: NEVER read an entire multi-thousand-line `.md` file into context. Always inspect `polish_report.json` / `audit_report.json` / `verify-md` JSON reports first, then call `read_file` with targeted `StartLine`/`EndLine` windows (±25 lines around `floating_figures`, warnings, or failing lines).
   - **Selective Vision & Contact Sheets**: Restrict multimodal vision `read_file` ONLY to images flagged by `audit-images` (`junk_candidates`, `duplicates`, `near_duplicate`, `badge_icon`, `tiny`) plus images adjacent to `floating_figures`. If >8 images need visual review, generate a Pillow contact-sheet JPEG/PNG in `$env:TEMP` (grid of labeled thumbnails, e.g. 4×4) to inspect 12–16 images per `read_file`.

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
Run deterministic `polish` first to inject YAML frontmatter (`cssclasses: [textbook]` matching `.obsidian/snippets/textbook-layout.css`), enforce a single `# Chương X: <Tên chương>` H1, convert HTML `<table>` blocks to GFM, assemble multi-part figure grids with escaped `\|WIDTH`, compute Pillow image widths, normalize `\tag{...}` out of `aligned`/`cases`/`array`, format callouts/footnotes/exercises, and emit floating-figure & section-gap alerts:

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
  --json-report "<scratch>\audit_report.json"
```

Then use your **multimodal vision** (`read_file` on image paths) ONLY on images flagged in `audit_report.json` (`junk_candidates`, `duplicates`, `near_duplicate`, `badge_icon`, `tiny`) plus images adjacent to `floating_figures` (when >8 images need review, pack labeled thumbnails into a 4×4 Pillow contact sheet in `$env:TEMP` to inspect 12–16 images per `read_file`):
- **`junk_candidates`** (tiny margin icons, publisher badges, blank crops, running-header artifacts): visually confirm whether each image is truly decorative junk vs. a real symbol/diagram.
  - Only delete confirmed junk that is NOT listed in `protected_files` (cross-chapter references). Once visually confirmed safe, run `& $CLI audit-images ... --vault-root "<vault>" --apply --delete-junk` (which deletes unshared confirmed junk AND atomically removes their Markdown image references so Gate 1 `verify-md` stays green) — or edit out specific links manually if only a subset should be dropped.
- **`duplicates`**: inspect near-duplicate image pairs (`dHash`) and collapse true duplicates to one canonical `images/<hash>.jpg` reference.
- **Multi-part panels `(a)/(b)/(c)/(d)`**: visually verify panel order matches captions and sub-labels (fixing scrambled panels such as `(a)/(c)/(b)`).
- **`missing_count > 0`**: stop and locate the missing image from Stage 1 raw output before continuing (or if OCR misparsed a figure as broken LaTeX with no original image, replace with a clean GFM summary table + missing-image note).

### Step 3 — Targeted Semantic Polish (Neon-Only High-Value Edits)
Using `edit_file` directly on `<output.polished.md>` (inspecting only targeted ±25-line windows via `read_file` with `StartLine`/`EndLine`, and **NOT** passing `--llm` to `polish` during interactive Step 3 repairs — direct targeted edits avoid extra API cost and prevent overwriting manual fixes), fix ONLY the structural/semantic issues deterministic code cannot solve:
1. **Floating-figure sentence splits** (from `floating_figures` in `polish_report.json`): rejoin the broken sentence cleanly in prose and move the figure block (`![]()` + `*Hình X.Y: ...*`) cleanly between paragraphs.
2. **Untranslated headings / captions / table headers**: translate leftover English headings or caption prefixes while preserving technical acronyms (RISC-V, CMOS, ALU, Pipeline, FSM, RTL, SRAM, DRAM).
3. **Broken equation / OCR artifacts**: repair garbled symbols, split display equations, or mis-leveled sub-headings (`##` vs `###`) without altering mathematical meaning.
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
- If any check fails (broken image, duplicate H1, leftover `<table>`, unmatched `$`, section gap, YAML schema error), fix it and re-run until `PASS`.

### Step 6 — Stage 4: Build Offline Static MathML HTML
```powershell
& $CLI build-html "<final_chapter.md>" `
  -o "<final_chapter.html>" `
  --theme dark
```
*(KaTeX MathML is ALWAYS 100% static/offline with zero CDN scripts. Add `--offline-strict` if you also want to omit Google Fonts `Be Vietnam Pro`/`JetBrains Mono` for air-gapped zero-network HTML.)*

### Step 7 — Gate 2: Independent HTML Parity & Quality Gate
```powershell
& $CLI verify-html "<final_chapter.html>" --md "<final_chapter.md>" --offline-strict
```
*(Omit `--offline-strict` only if Step 6 was built without `--offline-strict` and intentionally loads Google Fonts.)*
- **Required**: Exit code `0` — `0` `<merror>`, `0` raw `$$`/LaTeX leaks, `0` leaked placeholders, valid local `<img>` paths, valid inline JS syntax, `0` external URLs (when `--offline-strict`), and **100% parity** (headings, images, captions, tables, callouts, code blocks, footnotes, exercises).

## Full-Book Shortcut (When Processing Multiple Chapters)
When starting from a full textbook PDF, recommend the 3-layer workflow:
1. **Plan & Split**: `mineru-md book plan "<book.pdf>" -o book_manifest.json`
2. **Heavy Compute (Colab GPU + DeepSeek parallel)**:
   ```powershell
   mineru-md book run "<book.pdf>" -o ".\work\<slug>" --chapters 1-9 `
     --backend colab --colab-remote --gpu L4 --tier standard `
     --provider deepseek --workers 8 --domain vlsi `
     --to polish
   ```
   *(If Colab L4 returns transient HTTP 503 capacity error, switch `--gpu T4`.)*
3. **Interactive Neon Finish**: Apply Steps 2–7 above per chapter (for ≥3 chapters, spawn 1 fresh 0%-context worker per chapter in batches of 3–4 via `/swarm`, or run `/compact` every 2–3 chapters in single-agent mode), then run `mineru-md book run "<book.pdf>" -o ".\work\<slug>" --from build-html --to verify-html --offline-strict --build-index` to rebuild updated/renamed chapters and refresh the book `index.html` (preserving all previously built chapters).

## Concise Completion Report Format
When finished, report in a compact table:
- Final `.md` and `.html` paths (clickable links)
- `verify-md` result (checks passed, image count, warnings)
- `verify-html` result (MathML inline+display counts, `<merror>` = 0, parity 100%, JS valid)
- Visual fixes applied (floating figures rejoined, junk images removed, section gaps recovered)
