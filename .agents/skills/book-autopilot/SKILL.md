---
name: book-autopilot
description: >-
  Full-lifecycle single-input orchestrator for mineru-pdf-markdown on Antigravity.
  Use when the user gives a textbook PDF path, book folder, chapter Markdown, or
  failing HTML/MD file and asks to plan/split chapters, run Modal Serverless L4
  or Colab GPU extraction and DeepSeek translation, polish chapters into Obsidian
  + offline MathML HTML (delegating Stage 3-4 chapter polish to sibling skill
  textbook-polish-html), rebuild book index.html, publish clean deliverables to an
  Obsidian vault, repair failed verification gates, process a single paper PDF, or
  recover the environment after a Windows reinstall.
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
2. **Approval Before Spend**: ALWAYS present the `book plan` table (and `--dry-run` estimate) and **STOP for explicit user confirmation** before running `book split`, deploying/invoking Modal Serverless L4 (`--backend modal`), launching any Google Colab GPU VM (`--backend colab`), or calling paid LLM APIs (`translate`, `--llm-toc`).
3. **Zero Leaked GPU Spend (Modal & Colab)**:
   - **Modal Serverless L4 (Recommended Fast Parallel Stage 1)**:
     - Pre-flight: `& $CLI modal status --check-deployed` (verify SDK installed, auth configured via `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` in `.env` or `~/.modal.toml`, and `mineru-pdf-markdown` deployed; 1-time setup is `uv sync --extra modal` + `& $CLI modal deploy`).
     - **$30/mo Starter Credit & 3 Mandatory Cost Rules**: (1) ALWAYS use `@app.function` (`mineru_worker.py`) — NEVER Modal Sandbox; (2) NEVER pass `region=` (avoids regional surcharge); (3) advise the user to set a monthly Spend Limit in the Modal Dashboard. Containers auto-scale to 0 (`scaledown_window=90s`), so idle cost is `$0`.
     - Use `--modal-max-parallel 4` (Starter-safe) and keep `.done` resume enabled (compatible with Colab `.done` markers).
   - **Google Colab GPU (Fallback / Alternative)**:
     - Run `& $CLI colab status` **before** and **after** every Colab run and confirm `Active VMs: 0`.
     - NEVER pass `--keep-session` unless the user explicitly asks for it.
     - **Strict GPU Provisioning Policy**: **ALWAYS use `--gpu L4`**; NEVER downgrade to `--gpu T4`. On transient HTTP 503 / capacity unavailable errors, `mineru-md` automatically waits 60s (`--provision-retry-interval 60`) and retries indefinitely until L4 is allocated (or pass `--fallback-gpu A100` to allow A100 fallback).
     - Keep resume enabled by default (only pass `--no-resume` when the user explicitly asks to re-run from scratch).
4. **Zero Obsidian Vault Pollution**:
   - NEVER write `node_modules/`, `*.json` reports, `.ipynb`, or `.pipeline_state.json` inside an Obsidian vault. Always write `--json-report` to `$env:TEMP` (or scratch outside the vault), keep KaTeX in `%LOCALAPPDATA%\mineru-pdf-markdown\katex`, and pass `--state-dir "$env:TEMP\mineru_state"` if needed.
5. **No Redundant LLM Polish**: NEVER pass `--llm` to `polish` during interactive Stage 3 edits — edit directly with `edit_file`.
6. **Mandatory Quality Gates**: Never declare Stage 3 or Stage 4 complete until `verify-md` exits `0` AND `verify-html --md --offline-strict` exits `0`.
7. **512k Context-Budget Protection**:
   - **Stage 1–2 (`book split` + `book run --to translate`)**: Run in a single CLI worker that NEVER reads chapter `.md` files or images into context.
   - **Stage 3–4 with ≥3 chapters**: NEVER process all chapters sequentially inside one agent/worker. Spawn **1 fresh 0%-context worker/subagent per chapter** (in parallel batches of 3–4) and terminate/kill each worker immediately after it posts a concise 5-line completion summary. In single-agent mode (without `/swarm`), recommend `/compact` every 2–3 chapters.
   - **Targeted Line-Window Reads**: Inside every Stage 3–4 chapter worker, NEVER read an entire multi-thousand-line `.md` file; read `polish` / `verify-md` JSON reports first and use `read_file` with targeted `StartLine`/`EndLine` windows (±25 lines around `floating_figures` or failing lines).
   - **Selective Vision Audit**: ONLY inspect images flagged by `audit-images` (`junk_candidates`, `duplicates`, `near_duplicate`, `badge_icon`, `tiny`) plus images adjacent to `floating_figures`. If >8 images need visual inspection, generate a Pillow contact-sheet JPEG/PNG in `$env:TEMP` (grid of labeled thumbnails, e.g. 4×4) to inspect 12–16 images per `read_file`.

## Single-Input Auto-Discovery Rules

Never ask the user to repeat paths or metadata that already exist on disk:

- **Given ONLY `<pdf_path>` (+ optional chapters/domain)**:
  1. Derive a clean ASCII slug from `<pdf_path>` stem and set work directory to `.\work\<slug>` (gitignored, inside repo workspace, strictly outside any `.obsidian` vault) unless the user specified `-o`.
  2. Run `book plan "<pdf_path>" -o ".\work\<slug>\book_manifest.json"`.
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

### B. Extract on Modal Serverless L4 (Recommended) or Colab GPU + Translate with DeepSeek (Stages 1–2)

**Option 1 — Modal Serverless L4 (Recommended: fast parallel L4, no Colab 503 queue, $30/mo Starter credit):**
1. Pre-flight: `& $CLI modal status --check-deployed` (if not deployed yet, ask user and run 1-time `& $CLI modal deploy` after `uv sync --extra modal` and setting `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` in `.env`).
2. Preview without side effects and confirm with user:
   ```powershell
   & $CLI book run --manifest "<work_dir>\book_manifest.json" -o "<work_dir>" `
     --chapters <spec> --no-appendix `
     --backend modal --tier standard --modal-max-parallel 4 `
     --provider deepseek --workers 8 --domain <domain> --to translate --dry-run
   ```
3. Execute live run (remove `--dry-run`). Modal fans out up to 4 L4 containers in parallel, writes `.done` per chapter immediately (compatible with Colab `.done` markers), and auto-scales containers to 0 after 90s idle.

**Option 2 — Google Colab GPU (Alternative: 1 shared L4 VM with 60s retry / A100 fallback):**
1. Pre-flight: `& $CLI colab status` (verify `Authenticated: YES`, sufficient CU, `Active VMs: 0`).
2. Preview without side effects and confirm with user:
   ```powershell
   & $CLI book run --manifest "<work_dir>\book_manifest.json" -o "<work_dir>" `
     --chapters <spec> --no-appendix `
     --backend colab --colab-remote --gpu L4 --tier standard `
     --provider deepseek --workers 8 --domain <domain> --to translate --dry-run
   ```
3. Execute live run (remove `--dry-run`). **ALWAYS use `--gpu L4`** — on HTTP 503, `mineru-md` automatically waits 60s and retries indefinitely until L4 is allocated (or pass `--fallback-gpu A100` to allow A100 fallback; **NEVER downgrade to `--gpu T4`**).
4. Post-flight: `& $CLI colab status` (confirm `Active VMs: 0`) and report produced `.vi.md` paths.

### C. Polish & Build Offline MathML HTML for 1 Chapter (Stages 3–4)
1. Auto-discover `book_manifest.json` metadata, Stage 1 `--source`, and optional `vault_root`.
2. Load `.agents/skills/textbook-polish-html/SKILL.md` and run Steps 0–7 (deterministic `polish`, Pillow + vision `audit-images`, targeted `edit_file` semantic fixes, dry-run → `--apply` `rename`, Gate 1 `verify-md`, `build-html --theme dark --offline-strict`, Gate 2 `verify-html --md --offline-strict`).

### D. Multi-Chapter Finish & Incremental `index.html`
1. Follow **Guardrail #7 (512k Context-Budget Protection)**: for **≥3 chapters**, spawn **1 fresh 0%-context worker/subagent per chapter** in parallel batches of 3–4 (killing each worker right after its 5-line completion summary), or recommend `/compact` every 2–3 chapters in single-agent mode (use `/goal` or `/swarm` for 4+ chapters).
2. Run **full Playbook C on every requested chapter** in `<work_dir>\chapters\` — including targeted JSON-first reads, selective Pillow + multimodal vision image audit (`audit-images`), floating-figure sentence repair, backlink-safe Vietnamese `rename --apply`, zero vault pollution, and both Gate 1 (`verify-md`) & Gate 2 (`verify-html --md --offline-strict`). **NEVER skip visual image audit or floating-figure checks on later chapters in a batch.**
3. Rebuild any updated/renamed chapters and refresh the book `index.html` (automatically preserves previously built chapters):
   ```powershell
   & $CLI book run --manifest "<work_dir>\book_manifest.json" -o "<work_dir>" `
     --chapters <spec> --no-appendix `
     --from build-html --to verify-html --offline-strict --build-index
   ```
4. When ready to deliver into the user's Obsidian vault, run **Playbook H**.

### E. Repair a Failing `verify-md` or `verify-html` Gate
1. Run the failing gate with `--json-report "$env:TEMP\gate_err.json"`:
   ```powershell
   & $CLI verify-md "<chapter.md>" --source "<raw.md>" --json-report "$env:TEMP\gate_md.json"
   & $CLI verify-html "<chapter.html>" --md "<chapter.md>" --offline-strict --json-report "$env:TEMP\gate_html.json"
   ```
2. Inspect every `passed: false` check, fix root causes in `<chapter.md>` with `edit_file` (never summarize/drop content), rebuild HTML via `build-html --offline-strict` if needed, and re-run until both gates exit `0`.

### F. Single PDF / Technical Paper End-to-End
1. Pre-flight (`& $CLI modal status --check-deployed` for Modal, or `& $CLI colab status` for Colab).
2. Run Stages 1–2:
   ```powershell
   # Recommended (Modal Serverless L4):
   & $CLI pipeline "<paper.pdf>" -o ".\work\<slug>" `
     --backend modal --tier standard --modal-max-parallel 4 `
     --provider deepseek --workers 8 --domain <domain> --to translate --fail-fast

   # Alternative (Colab L4 or MinerU Cloud):
   & $CLI pipeline "<paper.pdf>" -o ".\work\<slug>" `
     --backend colab --colab-remote --gpu L4 --tier standard `
     --provider deepseek --workers 8 --domain <domain> --to translate --fail-fast
   ```
   *(Or `--backend cloud` if the user prefers MinerU Cloud API.)*
3. Post-flight `& $CLI colab status` (`Active VMs: 0` if Colab was used), then finish Stage 3–4 with Playbook C.

### G. Post-Windows-Reinstall Environment Recovery
1. Run automated checks/installs (NO `.env` reads, NO Modal deploy / Colab VM launches):
   ```powershell
   uv sync --extra dev --extra colab --extra modal
   uv lock --check --offline --no-cache
   & $CLI doctor --install-katex
   .\.venv\Scripts\pytest.exe -v
   ```
2. Report results concisely plus the manual steps for the user: (1) restore `.env` (including `DEEPSEEK_API_KEY` and `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`), (2) run `& $CLI modal deploy` once if Modal app isn't deployed yet (and optionally `.\.venv\Scripts\colab.exe usage` for Colab OAuth2), and (3) copy `assets\obsidian\textbook-layout.css` to `<vault>\.obsidian\snippets\textbook-layout.css`.

### H. Clean Publish to Obsidian Vault (`<vault-dir>\Sách\<Category>\<Book Title>\`)
1. **Precondition**: ONLY run after ALL selected chapters in `.\work\<slug>` have passed **both** `verify-md` (exit `0`) AND `verify-html --md --offline-strict` (exit `0`).
2. **Copy ONLY clean deliverables** into the flat target book folder (`<vault-dir>\Sách\<Category>\<Book Title>\` or the user-specified vault directory):
   - Final renamed `Chương NN - ....md` / `Phụ lục X - ....md` files
   - Corresponding `.html` files
   - Merged `images/` directory — verify no filename collision with differing SHA-256 hashes, and copy ONLY images referenced by the final `.md` files (never copy unreferenced junk)
   - A flat-linked `index.html` whose chapter links point to `./Chương NN - ....html` (rather than `chapters/<slug>/...`)
3. **Strict Exclusion**: NEVER copy `.done`, `.pipeline_state.json`, `.*.jsonl`, `book_manifest.json`, `pdfs/`, or raw pre-polish `.md` files into the vault.
4. **Post-Publish Verification**: Re-run `verify-md` and `verify-html --md --offline-strict` on every published file inside the target vault folder (writing any `--json-report` to `$env:TEMP`) and confirm 100% PASS with zero broken image links.
