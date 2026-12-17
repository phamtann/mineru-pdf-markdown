---
name: book-autopilot
description: >-
  Full-lifecycle single-input orchestrator for mineru-pdf-markdown on Antigravity.
  Use when the user gives a textbook PDF path, book folder, chapter Markdown, or
  failing HTML/MD file and asks to plan/split chapters, run Colab GPU extraction
  and DeepSeek translation, polish chapters into Obsidian + offline MathML HTML
  (delegating Stage 3-4 chapter polish to sibling skill textbook-polish-html),
  rebuild book index.html, repair failed verification gates, process a single
  paper PDF, or recover the environment after a Windows reinstall.
---

# Book Autopilot Orchestrator (`mineru-pdf-markdown`)

Orchestrate the entire 3-layer textbook pipeline from a **single user input** (one PDF path, one book directory, or one chapter file) with deterministic auto-discovery, cost/approval gates, and zero Obsidian vault pollution.

> **Boundary with sibling skill `textbook-polish-html`:** `book-autopilot` owns Stages 0–2, auto-discovery, multi-chapter orchestration, incremental `index.html`, gate-failure triage, single-PDF `pipeline`, and environment recovery. For Stage 3–4 visual image audit, floating-figure repair, backlink-safe rename, and MathML HTML build on each translated chapter, load and follow `.agents/skills/textbook-polish-html/SKILL.md`.

## CLI Resolution (Portable)

Always run the project's local virtualenv from the repository root:
```powershell
$CLI = if (Test-Path ".\.venv\Scripts\mineru-md.exe") { ".\.venv\Scripts\mineru-md.exe" } else { "mineru-md" }
```

## Hard Safety & Reliability Guardrails (NEVER Violate)

1. **Secrets Hygiene**: NEVER read, print, or commit `.env` or any API key/token.
2. **Approval Before Spend**: ALWAYS present the `book plan` table (and `--dry-run` estimate) and **STOP for explicit user confirmation** before running `book split`, launching any Google Colab GPU VM, or calling paid LLM APIs (`translate`, `--llm-toc`).
3. **Zero Leaked Colab Compute Units**:
   - Run `& $CLI colab status` **before** and **after** every Colab run and confirm `Active VMs: 0`.
   - NEVER pass `--keep-session` unless the user explicitly asks for it.
   - If Colab L4 fails with transient HTTP 503 capacity error, retry with `--gpu T4`.
   - Keep resume enabled by default (only pass `--no-resume` when the user explicitly asks to re-run from scratch).
4. **Zero Obsidian Vault Pollution**:
   - NEVER write `node_modules/`, `*.json` reports, `.ipynb`, or `.pipeline_state.json` inside an Obsidian vault. Always write `--json-report` to `$env:TEMP` (or scratch outside the vault), keep KaTeX in `%LOCALAPPDATA%\mineru-pdf-markdown\katex`, and pass `--state-dir "$env:TEMP\mineru_state"` if needed.
5. **No Redundant LLM Polish**: NEVER pass `--llm` to `polish` during interactive Stage 3 edits — edit directly with `edit_file`.
6. **Mandatory Quality Gates**: Never declare Stage 3 or Stage 4 complete until `verify-md` exits `0` AND `verify-html --md --offline-strict` exits `0`.

## Single-Input Auto-Discovery Rules

Never ask the user to repeat paths or metadata that already exist on disk:

- **Given ONLY `<pdf_path>` (+ optional chapters/domain)**:
  1. Derive a clean ASCII slug from `<pdf_path>` stem and set work directory to `.\out_<slug>` (outside any `.obsidian` vault) unless the user specified `-o`.
  2. Run `book plan "<pdf_path>" -o ".\out_<slug>\book_manifest.json"`.
  3. Read `book_manifest.json` to extract `book_title`, `authors`, chapter/appendix page ranges, and infer `--domain` (`vlsi` for CMOS/VLSI/RISC-V/digital design, `cs` for algorithms/OS/networking/compilers, else `general`).
- **Given ONLY `<chapter_md_path>` or `<book_dir>` (+ optional chapters)**:
  1. Locate `book_manifest.json` in `<book_dir>` or ancestor directories (`..`, `../..`) to auto-fill `--book`, `--authors`, `--chapter`, and `--source-pages`.
  2. Locate Stage 1 raw English `--source` automatically at `<chapter_dir>\<slug>.md` (if distinct from the translated/polished file).
  3. Locate `vault_root` by walking ancestor directories for `.obsidian/`; only pass `--vault-root` when found (or when explicitly given by the user).
  4. Derive the Vietnamese rename target `Chương <N> - <Tên chương tiếng Việt>.md` directly from the chapter's translated H1 heading (sanitizing forbidden Windows chars like `:` → `-`).

## Playbooks

### A. Plan & Split a New Book (Stage 0)
1. Run `& $CLI book plan "<pdf_path>" -o "<work_dir>\book_manifest.json"` (if no bookmarks and deterministic TOC fails, ask user before retrying with `--llm-toc --provider deepseek`).
2. Show the detected chapters/appendices table, page counts, warnings, and inferred `--domain`. **STOP and ask user** which chapters to process (e.g., `1-2` test batch or `1-9 --no-appendix`).
3. After approval, preview and execute:
   ```powershell
   & $CLI book split --manifest "<work_dir>\book_manifest.json" -o "<work_dir>\pdfs" --chapters <spec> --no-appendix --dry-run
   & $CLI book split --manifest "<work_dir>\book_manifest.json" -o "<work_dir>\pdfs" --chapters <spec> --no-appendix
   ```

### B. Extract on Colab GPU & Translate with DeepSeek (Stages 1–2)
1. Pre-flight: `& $CLI colab status` (verify `Authenticated: YES`, sufficient CU, `Active VMs: 0`).
2. Preview without side effects and confirm with user:
   ```powershell
   & $CLI book run --manifest "<work_dir>\book_manifest.json" -o "<work_dir>" `
     --chapters <spec> --no-appendix `
     --backend colab --colab-remote --gpu L4 --tier standard `
     --provider deepseek --workers 8 --domain <domain> --to translate --dry-run
   ```
3. Execute live run (remove `--dry-run`). On transient L4 503, switch to `--gpu T4`.
4. Post-flight: `& $CLI colab status` (confirm `Active VMs: 0`) and report produced `.vi.md` paths.

### C. Polish & Build Offline MathML HTML for 1 Chapter (Stages 3–4)
1. Auto-discover `book_manifest.json` metadata, Stage 1 `--source`, and optional `vault_root`.
2. Load `.agents/skills/textbook-polish-html/SKILL.md` and run Steps 0–7 (deterministic `polish`, Pillow + vision `audit-images`, targeted `edit_file` semantic fixes, dry-run → `--apply` `rename`, Gate 1 `verify-md`, `build-html --theme dark --offline-strict`, Gate 2 `verify-html --md --offline-strict`).

### D. Multi-Chapter Finish & Incremental `index.html`
1. Run **full Playbook C on every requested chapter** in `<work_dir>\chapters\` — including Pillow + multimodal vision image audit (`audit-images`), floating-figure sentence repair, backlink-safe Vietnamese `rename --apply`, zero vault pollution, and both Gate 1 (`verify-md`) & Gate 2 (`verify-html --md --offline-strict`). **NEVER skip visual image audit or floating-figure checks on later chapters in a batch** (recommend `/goal` or `/swarm` when processing 4+ chapters).
2. Rebuild any updated/renamed chapters and refresh the book `index.html` (automatically preserves previously built chapters):
   ```powershell
   & $CLI book run --manifest "<work_dir>\book_manifest.json" -o "<work_dir>" `
     --chapters <spec> --no-appendix `
     --from build-html --to verify-html --offline-strict --build-index
   ```

### E. Repair a Failing `verify-md` or `verify-html` Gate
1. Run the failing gate with `--json-report "$env:TEMP\gate_err.json"`:
   ```powershell
   & $CLI verify-md "<chapter.md>" --source "<raw.md>" --json-report "$env:TEMP\gate_md.json"
   & $CLI verify-html "<chapter.html>" --md "<chapter.md>" --offline-strict --json-report "$env:TEMP\gate_html.json"
   ```
2. Inspect every `passed: false` check, fix root causes in `<chapter.md>` with `edit_file` (never summarize/drop content), rebuild HTML via `build-html --offline-strict` if needed, and re-run until both gates exit `0`.

### F. Single PDF / Technical Paper End-to-End
1. Pre-flight (`& $CLI colab status` if using Colab).
2. Run Stages 1–2:
   ```powershell
   & $CLI pipeline "<paper.pdf>" -o ".\out_<slug>" `
     --backend colab --colab-remote --gpu L4 --tier standard `
     --provider deepseek --workers 8 --domain <domain> --to translate --fail-fast
   ```
   *(Or `--backend cloud` if the user prefers MinerU Cloud API.)*
3. Post-flight `& $CLI colab status` (`Active VMs: 0`), then finish Stage 3–4 with Playbook C.

### G. Post-Windows-Reinstall Environment Recovery
1. Run automated checks/installs (NO `.env` reads, NO Colab VM launches):
   ```powershell
   uv sync --extra dev --extra colab
   uv lock --check --offline --no-cache
   & $CLI doctor --install-katex
   .\.venv\Scripts\pytest.exe -v
   ```
2. Report results concisely plus the 3 manual steps for the user: (1) restore `.env`, (2) run `.\.venv\Scripts\colab.exe usage` for OAuth2 login, and (3) copy `assets\obsidian\textbook-layout.css` to `<vault>\.obsidian\snippets\textbook-layout.css`.
