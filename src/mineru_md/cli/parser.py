"""Argument parser construction for ``mineru-md`` (modularized by command group)."""

from __future__ import annotations

import argparse

from mineru_md import __version__
from mineru_md.extract import (
    DEFAULT_MODAL_APP_NAME,
    DEFAULT_MODAL_WORKER_PATH,
    VALID_COLAB_GPUS,
    VALID_COLAB_TIERS,
    VALID_LOCAL_MODES,
    VALID_REMOTE_COLAB_GPUS,
    get_backend_names,
)
from mineru_md.pipeline import PIPELINE_STAGES
from mineru_md.polish import CLEAN_HEAD_CHARS

from .book_cmds import cmd_book_plan, cmd_book_publish, cmd_book_run, cmd_book_split
from .common import (
    FALLBACK_COLAB_GPU_CHOICES,
    add_llm_common_args,
    cmd_doctor,
    parse_gpu_choice,
    parse_stage_choice,
)
from .extract_cmds import (
    cmd_colab_generate,
    cmd_colab_ingest,
    cmd_colab_run,
    cmd_colab_status,
    cmd_convert,
    cmd_crop_pdf,
    cmd_merge,
    cmd_modal_deploy,
    cmd_modal_run,
    cmd_modal_status,
    cmd_split,
)
from .stage_cmds import (
    cmd_audit_images,
    cmd_build_html,
    cmd_clean,
    cmd_fix,
    cmd_models_list,
    cmd_models_show,
    cmd_pipeline,
    cmd_polish,
    cmd_process,
    cmd_rename,
    cmd_translate,
    cmd_translate_agent_merge,
    cmd_translate_agent_prepare,
    cmd_translate_agent_validate,
    cmd_verify_html,
    cmd_verify_md,
)


def _add_extract_parsers(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    backend_choices = get_backend_names()

    # convert
    p_conv = sub.add_parser("convert", help="Stage 1: Extract PDF to Markdown + deduplicated images/.")
    p_conv.add_argument("input", help="Input PDF path.")
    p_conv.add_argument("-o", "--output-dir", default=None, help="Output directory (default: <stem>_mineru).")
    p_conv.add_argument("--backend", choices=backend_choices, default=None, help="Extraction backend.")
    p_conv.add_argument("--pages-per-split", type=int, default=None, help="Max pages per PDF part (default from config/backend).")
    p_conv.add_argument("--pages", default=None, help="Page range spec, e.g. '1-50,100-120'.")
    p_conv.add_argument("--by-chapters", action="store_true", help="Split PDF by top-level outline bookmarks.")
    mg = p_conv.add_mutually_exclusive_group()
    mg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge parts into one .md (default).")
    mg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep per-part .md files separate.")
    p_conv.add_argument("--model", dest="mineru_model", default=None, help="MinerU model version (vlm|pipeline|MinerU-HTML).")
    p_conv.add_argument("--lang", default=None, help="Document language hint (ch|en|...).")
    p_conv.add_argument("--ocr", action="store_true", help="Force OCR on pages.")
    p_conv.add_argument("--no-formula", action="store_true", help="Disable formula recognition.")
    p_conv.add_argument("--no-table", action="store_true", help="Disable table recognition.")
    p_conv.add_argument("--local-mode", choices=VALID_LOCAL_MODES, default=None, help="Local MinerU 4.4+ parsing mode.")
    p_conv.add_argument("--local-url", default=None, help="Local MinerU HTTP server URL.")
    p_conv.add_argument("--timeout", type=int, default=None, help="Polling timeout in seconds.")
    p_conv.add_argument("--poll-interval", type=int, default=None, help="Polling interval in seconds.")
    p_conv.add_argument("--workers", type=int, default=None, help="Concurrent upload/download workers.")
    p_conv.add_argument("--no-resume", action="store_true", help="Ignore saved .convert_state.json checkpoint.")
    p_conv.add_argument("--keep-temp", action="store_true", help="Keep temporary split PDFs and downloaded ZIPs.")
    p_conv.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_conv.add_argument("--api-key", default=None, help="Override MINERU_API_KEY.")
    p_conv.add_argument("--base-url", default=None, help="Override MINERU_BASE_URL.")
    p_conv.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_conv.add_argument("--remote", "--colab-remote", dest="remote", action="store_true", help="With --backend colab, run MinerU remotely on Colab GPU.")
    p_conv.add_argument("--gpu", choices=VALID_REMOTE_COLAB_GPUS, default="L4", help="Colab GPU for --backend colab --remote (default: L4).")
    p_conv.add_argument("--fallback-gpu", type=parse_gpu_choice, choices=FALLBACK_COLAB_GPU_CHOICES, default=None, help="Optional fallback Colab GPU on HTTP 503 (e.g. A100; default: None — retry primary GPU, never downgrade to T4).")
    p_conv.add_argument("--provision-retry-interval", type=int, default=60, help="Seconds between Colab GPU HTTP 503 provisioning retries (default: 60).")
    p_conv.add_argument("--provision-max-wait", type=int, default=0, help="Max total seconds to wait for Colab GPU provisioning (0 = unlimited).")
    p_conv.add_argument("--tier", choices=VALID_COLAB_TIERS, default=None, help="MinerU 4.4+ tier for remote Colab or Modal (standard|advanced|basic|flash).")
    p_conv.add_argument("--session", dest="colab_session", default=None, help="Optional Colab session name to create/reuse.")
    p_conv.add_argument("--keep-session", action="store_true", help="Keep Colab VM running after extraction finishes.")
    p_conv.add_argument("--modal-app", default=None, help=f"Modal app name for --backend modal (default from config: {DEFAULT_MODAL_APP_NAME}).")
    p_conv.add_argument("--modal-function", default=None, help="Modal worker function name (default from config: parse_pdf_part).")
    p_conv.add_argument("--modal-max-parallel", type=int, default=None, help="Max concurrent Modal L4 containers (default from config: 4).")
    p_conv.add_argument("--modal-profile", default=None, help="Modal profile name from ~/.modal.toml for --backend modal (overrides .env tokens; use 'env' to force .env tokens).")
    p_conv.add_argument("--json-report", default=None, help="Write extraction summary JSON report.")
    p_conv.set_defaults(func=cmd_convert)

    # split
    p_split = sub.add_parser("split", help="Split a PDF by page count, page ranges, or chapter bookmarks.")
    p_split.add_argument("input", help="Input PDF path.")
    p_split.add_argument("--pages-per-split", type=int, default=100, help="Pages per split part (default: 100).")
    p_split.add_argument("--pages", default=None, help="Page range spec (e.g. '1-30,45-60').")
    p_split.add_argument("--by-chapters", action="store_true", help="Split by PDF outline chapters.")
    p_split.add_argument("-o", "--output-dir", default=None, help="Output directory for split PDFs.")
    p_split.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_split.set_defaults(func=cmd_split)

    # merge
    p_merge = sub.add_parser("merge", help="Merge multiple PDF files into a single PDF in order.")
    p_merge.add_argument("inputs", nargs="+", help="Input PDF paths in merge order.")
    p_merge.add_argument("-o", "--output", required=True, help="Output merged PDF path.")
    p_merge.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_merge.set_defaults(func=cmd_merge)

    # crop-pdf
    p_crop = sub.add_parser("crop-pdf", help="Render and crop a PDF page bbox into a crisp WebP/PNG figure (requires pypdfium2).")
    p_crop.add_argument("pdf", help="Input PDF file path.")
    p_crop.add_argument("--page", type=int, required=True, help="1-based page number to crop.")
    p_crop.add_argument("--bbox", required=True, help="Bounding box 'x0,y0,x1,y1' (pixels, normalized 0..1, or MinerU 0..1000).")
    p_crop.add_argument("-o", "--output", required=True, help="Output image path (.webp/.png/.jpg).")
    p_crop.add_argument("--dpi", type=int, default=250, help="Render DPI (default: 250).")
    p_crop.add_argument("--normalized", action="store_true", help="Treat bbox explicitly as normalized [0..1] or MinerU [0..1000] coordinates.")
    p_crop.add_argument("--json-report", default=None, help="Write crop summary JSON report.")
    p_crop.set_defaults(func=cmd_crop_pdf)

    # colab (generate | ingest | run | status)
    p_colab = sub.add_parser("colab", help="Google Colab GPU helpers (generate notebook / ingest ZIP / automated remote run / status).")
    colab_sub = p_colab.add_subparsers(dest="colab_command", required=True)

    p_cgen = colab_sub.add_parser("generate", help="Generate a ready-to-run MinerU 4.4+ Colab .ipynb notebook.")
    p_cgen.add_argument("-o", "--output", default="mineru_colab.ipynb", help="Output .ipynb path.")
    p_cgen.add_argument("--gpu", choices=VALID_COLAB_GPUS, default="L4", help="Target Colab GPU (default: L4).")
    p_cgen.add_argument("--tier", choices=VALID_COLAB_TIERS, default="standard", help="MinerU 4.4+ parsing tier.")
    p_cgen.add_argument("--drive-input", default="/content/drive/MyDrive/mineru_in", help="Google Drive input folder.")
    p_cgen.add_argument("--drive-output", default="/content/drive/MyDrive/mineru_out", help="Google Drive output folder.")
    p_cgen.add_argument("--lang", default="ch", help="Document language hint (default: ch).")
    p_cgen.add_argument("--pages-per-split", type=int, default=25, help="Pages per split inside notebook (default: 25).")
    p_cgen.set_defaults(func=cmd_colab_generate)

    p_cing = colab_sub.add_parser("ingest", help="Ingest a Colab output ZIP or directory into consolidated Markdown + images/.")
    p_cing.add_argument("source", help="Path to Colab output .zip or extracted directory.")
    p_cing.add_argument("-o", "--output-dir", default=None, help="Output directory (default: <stem>_mineru).")
    cmg = p_cing.add_mutually_exclusive_group()
    cmg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge parts into one .md (default).")
    cmg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep per-part .md files separate.")
    p_cing.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_cing.add_argument("--json-report", default=None, help="Write consolidation JSON report.")
    p_cing.set_defaults(func=cmd_colab_ingest)

    p_crun = colab_sub.add_parser("run", help="Run MinerU 4.4+ remotely on a Google Colab GPU VM via google-colab-cli.")
    p_crun.add_argument("inputs", nargs="+", help="One or more PDF files or directories containing PDFs.")
    p_crun.add_argument("-o", "--output-dir", required=True, help="Output directory for consolidated per-PDF Markdown + images/.")
    p_crun.add_argument("--gpu", choices=VALID_REMOTE_COLAB_GPUS, default="L4", help="Colab GPU runtime (default: L4).")
    p_crun.add_argument("--fallback-gpu", type=parse_gpu_choice, choices=FALLBACK_COLAB_GPU_CHOICES, default=None, help="Optional fallback Colab GPU on HTTP 503 (e.g. A100; default: None — retry primary GPU, never downgrade to T4).")
    p_crun.add_argument("--provision-retry-interval", type=int, default=60, help="Seconds between Colab GPU HTTP 503 provisioning retries (default: 60).")
    p_crun.add_argument("--provision-max-wait", type=int, default=0, help="Max total seconds to wait for Colab GPU provisioning (0 = unlimited).")
    p_crun.add_argument("--tier", choices=VALID_COLAB_TIERS, default="standard", help="MinerU 4.4+ parsing tier (default: standard).")
    p_crun.add_argument("--lang", default="en", help="Document language hint (default: en).")
    p_crun.add_argument("--session", dest="session_name", default=None, help="Colab session name to create or reuse.")
    p_crun.add_argument("--keep-session", action="store_true", help="Keep Colab VM alive after completion (default: always stop).")
    p_crun.add_argument("--pages-per-split", type=int, default=25, help="Max pages per remote MinerU split (default: 25).")
    crmg = p_crun.add_mutually_exclusive_group()
    crmg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge parts into one .md (default).")
    crmg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep per-part .md files separate.")
    p_crun.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_crun.add_argument("--timeout", "--timeout-per-part", dest="timeout", type=int, default=600, help="Timeout per PDF part in seconds (default: 600).")
    p_crun.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_crun.add_argument("--no-resume", action="store_true", help="Ignore existing .done markers and re-extract all PDFs.")
    p_crun.add_argument("--json-report", default=None, help="Write remote Colab run JSON report.")
    p_crun.set_defaults(func=cmd_colab_run)

    p_cst = colab_sub.add_parser("status", help="Check google-colab-cli installation, OAuth login, CU balance, and active VMs.")
    p_cst.add_argument("--json-report", default=None, help="Write Colab status JSON report.")
    p_cst.set_defaults(func=cmd_colab_status)

    # modal (status | deploy | run)
    p_modal = sub.add_parser("modal", help="Modal Serverless L4 GPU helpers (status / deploy worker / parallel run).")
    modal_sub = p_modal.add_subparsers(dest="modal_command", required=True)

    p_mst = modal_sub.add_parser("status", help="Check Modal SDK installation, token/config auth, and optional deployed worker.")
    p_mst.add_argument("--profile", "--modal-profile", dest="modal_profile", default=None, help="Modal profile name from ~/.modal.toml (overrides .env tokens; use 'env' to force .env tokens).")
    p_mst.add_argument("--check-deployed", action="store_true", help="Probe Modal remotely to verify the deployed worker function exists.")
    p_mst.add_argument("--modal-app", default=None, help=f"Modal app name to inspect (default from config: {DEFAULT_MODAL_APP_NAME}).")
    p_mst.add_argument("--modal-function", default=None, help="Modal worker function name (default from config: parse_pdf_part).")
    p_mst.add_argument("--json", dest="json_stdout", action="store_true", help="Print status as JSON to stdout (tokens always redacted).")
    p_mst.add_argument("--json-report", default=None, help="Write Modal status JSON report to path.")
    p_mst.set_defaults(func=cmd_modal_status)

    p_mdep = modal_sub.add_parser("deploy", help="Deploy the Modal Serverless L4 MinerU worker app (1-time setup).")
    p_mdep.add_argument("--profile", "--modal-profile", dest="modal_profile", default=None, help="Modal profile name from ~/.modal.toml to deploy to (overrides .env tokens; use 'env' to force .env tokens).")
    p_mdep.add_argument("--worker", default=None, help=f"Path to Modal worker script (default: {DEFAULT_MODAL_WORKER_PATH.name}).")
    p_mdep.add_argument("--timeout", type=int, default=900, help="Deployment timeout in seconds (default: 900).")
    p_mdep.set_defaults(func=cmd_modal_deploy)

    p_mrun = modal_sub.add_parser("run", help="Run MinerU 4.4+ in parallel on Modal Serverless L4 GPUs.")
    p_mrun.add_argument("inputs", nargs="+", help="One or more PDF files or directories containing PDFs.")
    p_mrun.add_argument("-o", "--output-dir", required=True, help="Output directory for consolidated per-PDF Markdown + images/.")
    p_mrun.add_argument("--profile", "--modal-profile", dest="modal_profile", default=None, help="Modal profile name from ~/.modal.toml (overrides .env tokens; use 'env' to force .env tokens).")
    p_mrun.add_argument("--tier", choices=VALID_COLAB_TIERS, default=None, help="MinerU 4.4+ parsing tier (default from config/env: standard).")
    p_mrun.add_argument("--lang", default="en", help="Document language hint (default: en).")
    p_mrun.add_argument("--pages-per-split", type=int, default=None, help="Max pages per remote MinerU split (default from config/env: 64).")
    p_mrun.add_argument("--max-parallel", type=int, default=None, help="Max concurrent Modal L4 containers (default from config/env: 4).")
    p_mrun.add_argument("--modal-app", default=None, help=f"Modal app name (default from config: {DEFAULT_MODAL_APP_NAME}).")
    p_mrun.add_argument("--modal-function", default=None, help="Modal worker function name (default from config: parse_pdf_part).")
    mrmg = p_mrun.add_mutually_exclusive_group()
    mrmg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge parts into one .md (default).")
    mrmg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep per-part .md files separate.")
    p_mrun.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_mrun.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_mrun.add_argument("--no-resume", action="store_true", help="Ignore existing .done markers and re-extract all PDFs.")
    p_mrun.add_argument("--json-report", default=None, help="Write Modal parallel run JSON report.")
    p_mrun.set_defaults(func=cmd_modal_run)


def _add_book_parsers(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    backend_choices = get_backend_names()

    p_book = sub.add_parser("book", help="Smart textbook chapter planner, manifest splitter, multi-chapter pipeline, and vault publisher.")
    book_sub = p_book.add_subparsers(dest="book_command", required=True)

    p_bplan = book_sub.add_parser("plan", help="Detect textbook chapters (outline / TOC / optional LLM) and preview or save book_manifest.json.")
    p_bplan.add_argument("pdf", help="Input textbook PDF path.")
    p_bplan.add_argument("-o", "--output", default=None, help="Optional output path to save book_manifest.json.")
    p_bplan.add_argument("--book-title", default=None, help="Override inferred book title.")
    p_bplan.add_argument("--authors", action="append", default=None, help="Override inferred authors (comma-separated or repeatable).")
    p_bplan.add_argument("--chapters", default=None, help="Filter chapter selection preview, e.g. '1-9', '1,3,5', 'all'.")
    p_bplan.add_argument("--include-front-matter", action="store_true", help="Include front matter in filtered view.")
    p_bplan.add_argument("--no-appendix", action="store_true", help="Exclude appendices from filtered view.")
    p_bplan.add_argument("--include-back-matter", action="store_true", help="Include back matter in filtered view.")
    p_bplan.add_argument("--llm-toc", action="store_true", help="Enable LLM TOC fallback when PDF outline & deterministic TOC fail.")
    add_llm_common_args(p_bplan, include_translate_args=False, include_chunk_args=False)
    p_bplan.add_argument("--fallback-pages-per-split", type=int, default=100, help="Fallback chunk size when no TOC exists (default: 100).")
    p_bplan.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_bplan.add_argument("--json-report", default=None, help="Write plan summary JSON report.")
    p_bplan.set_defaults(func=cmd_book_plan)

    p_bsplit = book_sub.add_parser("split", help="Split selected textbook chapters into clean per-chapter PDFs.")
    p_bsplit.add_argument("pdf", nargs="?", default=None, help="Input textbook PDF path (optional when --manifest is provided).")
    p_bsplit.add_argument("-o", "--output-dir", required=True, help="Output directory for per-chapter PDFs.")
    p_bsplit.add_argument("--manifest", default=None, help="Existing book_manifest.json to split from.")
    p_bsplit.add_argument("--book-title", default=None, help="Override inferred book title.")
    p_bsplit.add_argument("--authors", action="append", default=None, help="Override inferred authors.")
    p_bsplit.add_argument("--chapters", default=None, help="Chapter selection, e.g. '1-9', '1,3,5', 'all'.")
    p_bsplit.add_argument("--include-front-matter", action="store_true", help="Include front matter PDF.")
    p_bsplit.add_argument("--no-appendix", action="store_true", help="Exclude appendix PDFs.")
    p_bsplit.add_argument("--include-back-matter", action="store_true", help="Include back matter PDFs.")
    p_bsplit.add_argument("--llm-toc", action="store_true", help="Enable LLM TOC fallback if planning fresh.")
    add_llm_common_args(p_bsplit, include_translate_args=False, include_chunk_args=False)
    p_bsplit.add_argument("--fallback-pages-per-split", type=int, default=100, help="Fallback chunk size when no TOC exists.")
    p_bsplit.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    p_bsplit.add_argument("--dry-run", action="store_true", help="Preview chapters that would be split without writing PDF files.")
    p_bsplit.add_argument("--json-report", default=None, help="Write split summary JSON report.")
    p_bsplit.set_defaults(func=cmd_book_split)

    p_brun = book_sub.add_parser("run", help="Orchestrate chapter-by-chapter textbook pipeline (Modal Serverless L4 / Colab GPU -> DeepSeek -> Polish -> HTML + index).")
    p_brun.add_argument("pdf", nargs="?", default=None, help="Input textbook PDF path (optional when --manifest is provided).")
    p_brun.add_argument("-o", "--output-dir", required=True, help="Output directory for manifest, split PDFs, chapters/, and optional index.html.")
    p_brun.add_argument("--manifest", default=None, help="Existing book_manifest.json to reuse.")
    p_brun.add_argument("--book-title", default=None, help="Override inferred book title.")
    p_brun.add_argument("--authors", action="append", default=None, help="Override inferred authors.")
    p_brun.add_argument("--chapters", default=None, help="Chapter selection, e.g. '1-9', '1,3,5', 'all'.")
    p_brun.add_argument("--include-front-matter", action="store_true", help="Include front matter.")
    p_brun.add_argument("--no-appendix", action="store_true", help="Exclude appendices.")
    p_brun.add_argument("--include-back-matter", action="store_true", help="Include back matter.")
    p_brun.add_argument("--llm-toc", action="store_true", help="Enable LLM TOC fallback when outline/TOC detection fails.")
    p_brun.add_argument("--fallback-pages-per-split", type=int, default=100, help="Fallback chunk size when no TOC exists.")
    p_brun.add_argument("--backend", choices=backend_choices, default=None, help="Stage 1 extraction backend.")
    p_brun.add_argument("--colab-remote", "--remote", dest="colab_remote", action="store_true", help="With --backend colab, reuse ONE remote Colab GPU VM for all chapters.")
    p_brun.add_argument("--gpu", choices=VALID_REMOTE_COLAB_GPUS, default="L4", help="Colab GPU for --colab-remote (default: L4).")
    p_brun.add_argument("--fallback-gpu", type=parse_gpu_choice, choices=FALLBACK_COLAB_GPU_CHOICES, default=None, help="Optional fallback Colab GPU on HTTP 503 (e.g. A100; default: None — retry primary GPU, never downgrade to T4).")
    p_brun.add_argument("--provision-retry-interval", type=int, default=60, help="Seconds between Colab GPU HTTP 503 provisioning retries (default: 60).")
    p_brun.add_argument("--provision-max-wait", type=int, default=0, help="Max total seconds to wait for Colab GPU provisioning (0 = unlimited).")
    p_brun.add_argument("--tier", choices=VALID_COLAB_TIERS, default=None, help="MinerU 4.4+ parsing tier (default from config/env: standard).")
    p_brun.add_argument("--session", dest="session_name", default=None, help="Optional Colab session name to create or reuse.")
    p_brun.add_argument("--keep-session", action="store_true", help="Keep Colab VM running after extraction finishes.")
    p_brun.add_argument("--modal-app", default=None, help=f"Modal app name for --backend modal (default from config: {DEFAULT_MODAL_APP_NAME}).")
    p_brun.add_argument("--modal-function", default=None, help="Modal worker function name (default from config: parse_pdf_part).")
    p_brun.add_argument("--modal-max-parallel", type=int, default=None, help="Max concurrent Modal L4 containers for --backend modal (default from config: 4).")
    p_brun.add_argument("--modal-profile", default=None, help="Modal profile name from ~/.modal.toml for --backend modal (overrides .env tokens; use 'env' to force .env tokens).")
    p_brun.add_argument("--pages-per-split", type=int, default=None, help="Max pages per split part (default: 64 for Modal, 25 for Colab remote, 100 otherwise).")
    p_brun.add_argument("--lang", default="en", help="MinerU document language hint (default: en).")
    p_brun.add_argument("--mineru-model", default=None, help="MinerU model version (vlm|pipeline).")
    p_brun.add_argument("--ocr", action="store_true", help="Enable OCR in MinerU.")
    p_brun.add_argument("--no-formula", action="store_true", help="Disable formula recognition.")
    p_brun.add_argument("--no-table", action="store_true", help="Disable table recognition.")
    p_brun.add_argument("--local-mode", choices=VALID_LOCAL_MODES, default=None, help="Local MinerU 4.4+ mode.")
    p_brun.add_argument("--local-url", default=None, help="Local MinerU HTTP server URL.")
    p_brun.add_argument("--timeout", type=int, default=None, help="Stage 1 timeout in seconds.")
    p_brun.add_argument("--poll-interval", type=int, default=None, help="Stage 1 cloud polling interval in seconds.")
    p_brun.add_argument("--convert-workers", type=int, default=None, help="Stage 1 concurrent upload/download workers.")
    p_brun.add_argument("--mineru-api-key", default=None, help="Override MINERU_API_KEY.")
    p_brun.add_argument("--mineru-base-url", default=None, help="Override MINERU_BASE_URL.")
    p_brun.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_brun.add_argument("--keep-temp", action="store_true", help="Keep Stage 1 temp files.")
    p_brun.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    add_llm_common_args(p_brun, include_translate_args=True)
    p_brun.add_argument("--from", dest="from_stage", type=parse_stage_choice, choices=PIPELINE_STAGES, default=None, help="Start stage (default: convert; alias: extract).")
    p_brun.add_argument("--to", dest="to_stage", type=parse_stage_choice, choices=PIPELINE_STAGES, default=None, help="End stage (default: verify-html; alias: extract).")
    p_brun.add_argument("--skip", dest="skip_stages", action="append", type=parse_stage_choice, choices=PIPELINE_STAGES, default=[], help="Stage to skip (repeatable; alias: extract).")
    p_brun.add_argument("--tags", action="append", default=None, help="YAML tags applied to chapters.")
    p_brun.add_argument("--grid-4", choices=("2x2", "1x4"), default="2x2", help="4-panel figure grid layout.")
    p_brun.add_argument("--llm-polish", action="store_true", help="Run optional LLM semantic polish in Stage 3.")
    p_brun.add_argument("--no-frontmatter", action="store_true", help="Skip YAML frontmatter injection.")
    p_brun.add_argument("--vault-root", default=None, help="Vault root for audit-images and verify-md.")
    p_brun.add_argument("--audit-apply", action="store_true", help="Apply destructive image audit changes.")
    p_brun.add_argument("--audit-delete-junk", action="store_true", help="Delete safe junk images during audit.")
    p_brun.add_argument("--theme", choices=("dark", "light"), default=None, help="Default HTML reader theme (default from config: dark).")
    p_brun.add_argument("--offline-strict", action="store_true", help="Strict offline HTML (no external font link).")
    p_brun.add_argument("--katex-dir", default=None, help="Override external KaTeX cache directory.")
    p_brun.add_argument("--no-auto-katex", action="store_true", help="Disable automatic KaTeX installation.")
    p_brun.add_argument("--build-index", action="store_true", help="Generate offline index.html linking all chapter HTMLs.")
    p_brun.add_argument("--state-dir", default=None, help="External directory for pipeline state files (keeps vaults clean).")
    p_brun.add_argument("--fail-fast", action="store_true", help="Stop immediately when a chapter or quality gate fails.")
    p_brun.add_argument("--dry-run", action="store_true", help="Preview multi-chapter plan without writing files or launching VMs.")
    p_brun.add_argument("--json-report", default=None, help="Write BookPipelineResult JSON report.")
    p_brun.set_defaults(func=cmd_book_run)

    p_bpub = book_sub.add_parser("publish", help="Publish finished chapters (.md, .html, images/, flat index.html) cleanly into an Obsidian vault folder.")
    p_bpub.add_argument("work_dir", help="Book workspace directory containing book_manifest.json and chapters/.")
    p_bpub.add_argument("vault_book_dir", help="Flat destination folder (e.g. inside your Obsidian vault).")
    p_bpub.add_argument("--theme", choices=("dark", "light"), default=None, help="Default HTML reader theme for index.html / rebuilt HTML (default from config: dark).")
    p_bpub.add_argument("--offline-strict", action="store_true", help="Strict offline HTML (no external font link) for index.html and rebuilt HTML.")
    p_bpub.add_argument("--dry-run", action="store_true", help="Preview publish plan, image collisions, and warnings without writing files.")
    p_bpub.add_argument("--skip-verify", action="store_true", help="Skip post-publish verify-md and verify-html --offline-strict quality gates.")
    p_bpub.add_argument("--katex-dir", default=None, help="Override external KaTeX cache directory (used if HTML is rebuilt after image collision).")
    p_bpub.add_argument("--no-auto-katex", action="store_true", help="Disable automatic KaTeX installation during HTML rebuild.")
    p_bpub.add_argument("--json-report", default=None, help="Write PublishResult JSON report.")
    p_bpub.set_defaults(func=cmd_book_publish)


def _add_stage_parsers(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    # translate
    p_tr = sub.add_parser("translate", help="Stage 2: High-concurrency LLM Markdown translation with checkpoint/resume.")
    p_tr.add_argument("input", help="Input Markdown file.")
    p_tr.add_argument("-o", "--output", default=None, help="Output translated Markdown file.")
    add_llm_common_args(p_tr, include_translate_args=True)
    p_tr.add_argument("--dry-run", action="store_true", help="Estimate chunks, tokens, and cost without calling any API.")
    p_tr.add_argument("--json-report", default=None, help="Write translation metrics/estimate JSON report.")
    p_tr.set_defaults(func=cmd_translate)

    # translate-agent (prepare | validate | merge) — Zero-API-Cost 512k-Safe Antigravity Stage 2
    p_ta = sub.add_parser("translate-agent", help="Stage 2 (Antigravity Zero-API-Cost): 512k-safe chunk prepare / validate / merge for Hydrogen or any configured model.")
    ta_sub = p_ta.add_subparsers(dest="translate_agent_command", required=True)

    p_tap = ta_sub.add_parser("prepare", help="Split Markdown into deterministic chunks and 512k-safe worker slices.")
    p_tap.add_argument("input", help="Input raw Stage 1 Markdown file.")
    p_tap.add_argument("-o", "--output-dir", required=True, help="Scratch directory for system_prompt.md, chunk_NNN.en.md, and manifest.json.")
    p_tap.add_argument("--domain", default="digital", help="Built-in terminology domain glossary (digital|vlsi|cs|general; default: digital).")
    p_tap.add_argument("--target-lang", default=None, help="Target language (default from config: Vietnamese).")
    p_tap.add_argument("--glossary", default=None, help="Optional custom glossary path.")
    p_tap.add_argument("--model", default=None, help="Override configured Antigravity translate model (alias or full ID).")
    p_tap.add_argument("--max-chunk-chars", type=int, default=None, help="Max chars per chunk (default from registry: 20000).")
    p_tap.add_argument("--max-worker-chars", type=int, default=None, help="Max source chars per 512k-safe worker slice (default from registry: 60000).")
    p_tap.add_argument("--context-window-tokens", type=int, default=None, help="Model context window budget in tokens (default: 512000).")
    p_tap.add_argument("--no-resume", action="store_true", help="Mark all chunks pending even if valid .vi.md chunk files exist.")
    p_tap.add_argument("--json", dest="json_stdout", action="store_true", help="Print plan manifest JSON to stdout.")
    p_tap.add_argument("--json-report", default=None, help="Write plan summary JSON report.")
    p_tap.set_defaults(func=cmd_translate_agent_prepare)

    p_tav = ta_sub.add_parser("validate", help="Validate a single translated chunk against its source chunk.")
    p_tav.add_argument("en_chunk", help="Source chunk_NNN.en.md path.")
    p_tav.add_argument("vi_chunk", help="Translated chunk_NNN.vi.md path.")
    p_tav.add_argument("--target-lang", default="Vietnamese", help="Target language (default: Vietnamese).")
    p_tav.add_argument("--json", dest="json_stdout", action="store_true", help="Print validation JSON to stdout.")
    p_tav.add_argument("--json-report", default=None, help="Write validation JSON report.")
    p_tav.set_defaults(func=cmd_translate_agent_validate)

    p_tam = ta_sub.add_parser("merge", help="Validate and atomically merge translated chunks into <chapter>.vi.md + update .pipeline_state.json.")
    p_tam.add_argument("plan_dir", help="Prepared chunk directory containing manifest.json and chunk_NNN.vi.md.")
    p_tam.add_argument("-o", "--output", required=True, help="Output merged translated Markdown path (e.g. <slug>.vi.md).")
    p_tam.add_argument("--allow-warnings", action="store_true", help="Merge chunks even if non-fatal validation warnings occur.")
    p_tam.add_argument("--no-state-update", action="store_true", help="Do not update sibling .pipeline_state.json.")
    p_tam.add_argument("--json", dest="json_stdout", action="store_true", help="Print merge summary JSON to stdout.")
    p_tam.add_argument("--json-report", default=None, help="Write merge summary JSON report.")
    p_tam.set_defaults(func=cmd_translate_agent_merge)

    # models (list | show) — Modular Model Registry
    p_mod = sub.add_parser("models", help="Inspect modular model registry (Antigravity Hydrogen/Neon roles & API provider presets).")
    mod_sub = p_mod.add_subparsers(dest="models_command", required=True)

    p_ml = mod_sub.add_parser("list", help="List configured pipeline role models and registered API presets.")
    p_ml.add_argument("--json", dest="json_stdout", action="store_true", help="Print catalog JSON to stdout.")
    p_ml.add_argument("--json-report", default=None, help="Write catalog JSON report.")
    p_ml.set_defaults(func=cmd_models_list)

    p_ms = mod_sub.add_parser("show", help="Resolve and show exact model + 512k context budget for a role (translate|polish|audit|api:<provider>).")
    p_ms.add_argument("role", help="Role name: translate | polish | audit | api:<provider>.")
    p_ms.add_argument("--model", default=None, help="Optional model override (alias or raw model ID).")
    p_ms.add_argument("--backend", choices=("antigravity", "api"), default=None, help="Optional backend override.")
    p_ms.add_argument("--json", dest="json_stdout", action="store_true", help="Print resolved spec JSON to stdout.")
    p_ms.add_argument("--json-report", default=None, help="Write resolved spec JSON report.")
    p_ms.set_defaults(func=cmd_models_show)

    # clean
    p_clean = sub.add_parser("clean", help="Trim front-matter before Table of Contents (or wrap in collapsible callout).")
    p_clean.add_argument("input", help="Input Markdown file.")
    p_clean.add_argument("-o", "--output", default=None, help="Output Markdown path (default: <stem>.cleaned.md).")
    p_clean.add_argument(
        "--wrap-callout",
        action="store_true",
        help="Wrap front-matter in a collapsible > [!info]- callout instead of deleting it.",
    )
    p_clean.add_argument(
        "--callout-title",
        default="Thông tin xuất bản & Phần mở đầu",
        help="Title for --wrap-callout block.",
    )
    p_clean.add_argument(
        "--head-chars",
        type=int,
        default=CLEAN_HEAD_CHARS,
        help=f"Leading characters scanned for TOC boundary (default: {CLEAN_HEAD_CHARS}).",
    )
    p_clean.add_argument("--no-llm", action="store_true", help="Use heuristic TOC detection without calling an LLM.")
    add_llm_common_args(p_clean, include_translate_args=False, include_chunk_args=False)
    p_clean.set_defaults(func=cmd_clean)

    # fix
    p_fix = sub.add_parser("fix", help="LLM formatting & broken-Mermaid fixer (preserves images/code/prose).")
    p_fix.add_argument("input", help="Input Markdown file.")
    p_fix.add_argument("-o", "--output", default=None, help="Output Markdown path (default: <stem>.fixed.md).")
    add_llm_common_args(p_fix, include_translate_args=False, default_max_chars=10000)
    p_fix.add_argument("--json-report", default=None, help="Write fix metrics JSON report.")
    p_fix.set_defaults(func=cmd_fix)

    # polish
    p_pol = sub.add_parser("polish", help="Stage 3: Deterministic Obsidian textbook polish (+ optional --llm semantic pass).")
    p_pol.add_argument("input", help="Input Markdown file.")
    p_pol.add_argument("-o", "--output", default=None, help="Output Markdown path (default: <stem>.polished.md).")
    p_pol.add_argument("--title", default=None, help="YAML frontmatter title.")
    p_pol.add_argument("--book", default=None, help="YAML frontmatter book name.")
    p_pol.add_argument("--authors", action="append", default=None, help="Authors (comma-separated or repeatable).")
    p_pol.add_argument("--chapter", default=None, help="Chapter number/label.")
    p_pol.add_argument("--source-pages", default=None, help="Source PDF page range (e.g. '402-455').")
    p_pol.add_argument("--tags", action="append", default=None, help="YAML tags (comma-separated or repeatable).")
    p_pol.add_argument("--grid-4", choices=("2x2", "1x4"), default="2x2", help="Layout for 4-panel figure grids.")
    p_pol.add_argument("--llm", action="store_true", help="Run optional semantic LLM polish pass with no-loss guard.")
    p_pol.add_argument("--no-frontmatter", action="store_true", help="Skip YAML frontmatter injection.")
    p_pol.add_argument("--target-lang", default=None, help="Target language for --llm polish (default from config: Vietnamese).")
    add_llm_common_args(p_pol, include_translate_args=False)
    p_pol.add_argument("--json-report", default=None, help="Write polish report JSON.")
    p_pol.set_defaults(func=cmd_polish)

    # audit-images
    p_aud = sub.add_parser("audit-images", help="Pillow image audit: missing refs, junk candidates, near-duplicates, sizing.")
    p_aud.add_argument("md_path", help="Markdown file to audit.")
    p_aud.add_argument("--vault-root", default=None, help="Vault root scanned to protect cross-chapter image refs.")
    p_aud.add_argument("--apply", action="store_true", help="Allow destructive actions (required with --delete-junk).")
    p_aud.add_argument("--delete-junk", action="store_true", help="Delete safe junk images (only when --apply is also set).")
    p_aud.add_argument("--flagged-only", action="store_true", help="Limit JSON report items and contact sheet strictly to flagged images.")
    p_aud.add_argument("--contact-sheet", default=None, help="Render a Pillow thumbnail contact sheet JPEG/PNG to this path.")
    p_aud.add_argument("--json-report", default=None, help="Write image audit JSON report.")
    p_aud.set_defaults(func=cmd_audit_images)

    # rename
    p_ren = sub.add_parser("rename", help="Safely rename a Markdown chapter & update vault [[wikilinks]] (dry-run by default).")
    p_ren.add_argument("md_path", help="Current Markdown file path.")
    p_ren.add_argument("new_name", help="New filename (e.g. 'Chương 10 - Tên chương.md').")
    p_ren.add_argument("--vault-root", default=None, help="Vault root to scan for [[wikilinks]] (defaults to parent dir).")
    p_ren.add_argument("--apply", action="store_true", help="Execute rename and backlink updates (default is dry-run).")
    p_ren.add_argument("--json-report", default=None, help="Write rename plan/result JSON report.")
    p_ren.set_defaults(func=cmd_rename)

    # verify-md
    p_vmd = sub.add_parser("verify-md", help="Independent Markdown quality gate (non-zero exit code on failure).")
    p_vmd.add_argument("md_path", help="Markdown file to verify.")
    p_vmd.add_argument("--source", default=None, help="Optional pre-translation source .md for structural parity checks.")
    p_vmd.add_argument("--vault-root", default=None, help="Optional vault root for link verification.")
    p_vmd.add_argument("--json-report", default=None, help="Write GateReport JSON.")
    p_vmd.set_defaults(func=cmd_verify_md)

    # build-html
    p_bhtml = sub.add_parser("build-html", help="Stage 4: Build offline standalone MathML HTML textbook reader.")
    p_bhtml.add_argument("md_path", help="Polished Markdown file.")
    p_bhtml.add_argument("-o", "--output", default=None, help="Output HTML path (default: <stem>.html).")
    p_bhtml.add_argument("--theme", choices=("dark", "light"), default=None, help="Default reader theme (default from config: dark).")
    p_bhtml.add_argument("--offline-strict", action="store_true", help="Omit Google Fonts link for air-gapped offline HTML.")
    p_bhtml.add_argument("--katex-dir", default=None, help="Override external KaTeX cache directory.")
    p_bhtml.add_argument("--no-auto-katex", action="store_true", help="Do not auto-install KaTeX if missing.")
    p_bhtml.add_argument("--json-report", default=None, help="Write HtmlBuildResult JSON report.")
    p_bhtml.set_defaults(func=cmd_build_html)

    # verify-html
    p_vhtml = sub.add_parser("verify-html", help="Independent offline HTML quality & parity gate (non-zero exit on fail).")
    p_vhtml.add_argument("html_path", help="Built HTML file to verify.")
    p_vhtml.add_argument("--md", default=None, help="Optional source Markdown file for 100%% parity checks.")
    p_vhtml.add_argument("--offline-strict", action="store_true", help="Fail if any external http(s):// or // URLs are present.")
    p_vhtml.add_argument("--json-report", default=None, help="Write GateReport JSON.")
    p_vhtml.set_defaults(func=cmd_verify_html)

    # process
    p_proc = sub.add_parser(
        "process",
        help="Backward-compatible clean -> fix -> translate workflow (+ optional --polish and --build-html).",
    )
    p_proc.add_argument("input", help="Input Markdown file.")
    p_proc.add_argument("-o", "--output", default=None, help="Output Markdown file (default: <stem>.processed.md).")
    p_proc.add_argument("--no-clean", action="store_true", help="Skip clean step.")
    p_proc.add_argument("--no-fix", action="store_true", help="Skip LLM fix step.")
    p_proc.add_argument("--no-translate", action="store_true", help="Skip translation step.")
    p_proc.add_argument("--wrap-callout", action="store_true", help="Wrap front-matter in callout during clean.")
    p_proc.add_argument("--head-chars", type=int, default=CLEAN_HEAD_CHARS, help="Head chars for TOC scan.")
    add_llm_common_args(p_proc, include_translate_args=True)
    p_proc.add_argument("--polish", action="store_true", help="Run Stage 3 deterministic Obsidian polish after translate.")
    p_proc.add_argument("--build-html", action="store_true", help="Run Stage 4 offline MathML HTML build at the end.")
    p_proc.add_argument("--theme", choices=("dark", "light"), default=None, help="Theme for --build-html (default from config: dark).")
    p_proc.add_argument("--offline-strict", action="store_true", help="Strict offline mode for --build-html.")
    p_proc.add_argument("--json-report", default=None, help="Write process summary JSON report.")
    p_proc.set_defaults(func=cmd_process)


def _add_pipeline_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    backend_choices = get_backend_names()

    p_pipe = sub.add_parser(
        "pipeline",
        help="End-to-end runner: convert -> translate -> polish -> audit-images -> verify-md -> build-html -> verify-html.",
    )
    p_pipe.add_argument("input", nargs="?", default=None, help="Input PDF, Markdown, or HTML file (optional with --from-colab-zip).")
    p_pipe.add_argument("-o", "--output-dir", default=None, help="Output directory.")
    p_pipe.add_argument("--from", dest="from_stage", type=parse_stage_choice, choices=PIPELINE_STAGES, default=None, help="Start pipeline at stage (alias: extract).")
    p_pipe.add_argument("--to", dest="to_stage", type=parse_stage_choice, choices=PIPELINE_STAGES, default=None, help="Stop pipeline after stage (alias: extract).")
    p_pipe.add_argument(
        "--skip",
        dest="skip_stages",
        action="append",
        type=parse_stage_choice,
        choices=PIPELINE_STAGES,
        default=[],
        help="Stage to skip (repeatable; alias: extract).",
    )
    p_pipe.add_argument("--from-colab-zip", default=None, help="Ingest Colab output ZIP/dir as Stage 1 convert input.")

    # Stage 1 pipeline args
    p_pipe.add_argument("--backend", choices=backend_choices, default=None, help="Extraction backend.")
    p_pipe.add_argument("--pages-per-split", type=int, default=None, help="Pages per split for PDF extraction (default: 64 for Modal, 25 for Colab remote, 100 otherwise).")
    p_pipe.add_argument("--pages", default=None, help="Page range spec for PDF extraction.")
    p_pipe.add_argument("--by-chapters", action="store_true", help="Split PDF by chapter bookmarks.")
    pmg = p_pipe.add_mutually_exclusive_group()
    pmg.add_argument("--merge", dest="merge", action="store_true", default=True, help="Merge extracted parts (default).")
    pmg.add_argument("--no-merge", dest="merge", action="store_false", help="Keep extracted parts separate.")
    p_pipe.add_argument("--mineru-model", default=None, help="MinerU model version (vlm|pipeline).")
    p_pipe.add_argument("--lang", default=None, help="MinerU document language.")
    p_pipe.add_argument("--ocr", action="store_true", help="Enable OCR in MinerU.")
    p_pipe.add_argument("--no-formula", action="store_true", help="Disable formula recognition in MinerU.")
    p_pipe.add_argument("--no-table", action="store_true", help="Disable table recognition in MinerU.")
    p_pipe.add_argument("--local-mode", choices=VALID_LOCAL_MODES, default=None, help="Local MinerU 4.4+ mode.")
    p_pipe.add_argument("--local-url", default=None, help="Local MinerU server URL.")
    p_pipe.add_argument("--timeout", type=int, default=None, help="Stage 1 timeout in seconds.")
    p_pipe.add_argument("--poll-interval", type=int, default=None, help="Stage 1 cloud polling interval in seconds.")
    p_pipe.add_argument("--convert-workers", type=int, default=None, help="Stage 1 concurrent upload/download workers.")
    p_pipe.add_argument("--mineru-api-key", default=None, help="Override MINERU_API_KEY.")
    p_pipe.add_argument("--mineru-base-url", default=None, help="Override MINERU_BASE_URL.")
    p_pipe.add_argument("--legacy-img-names", action="store_true", help="Use legacy pNNN_<name> image naming.")
    p_pipe.add_argument("--keep-temp", action="store_true", help="Keep Stage 1 temp files.")
    p_pipe.add_argument("--password", default=None, help="Password for encrypted PDF.")
    p_pipe.add_argument("--colab-remote", "--remote", dest="colab_remote", action="store_true", help="With --backend colab, run MinerU remotely on Colab GPU.")
    p_pipe.add_argument("--gpu", choices=VALID_REMOTE_COLAB_GPUS, default="L4", help="Colab GPU for --colab-remote (default: L4).")
    p_pipe.add_argument("--fallback-gpu", type=parse_gpu_choice, choices=FALLBACK_COLAB_GPU_CHOICES, default=None, help="Optional fallback Colab GPU on HTTP 503 (e.g. A100; default: None — retry primary GPU, never downgrade to T4).")
    p_pipe.add_argument("--provision-retry-interval", type=int, default=60, help="Seconds between Colab GPU HTTP 503 provisioning retries (default: 60).")
    p_pipe.add_argument("--provision-max-wait", type=int, default=0, help="Max total seconds to wait for Colab GPU provisioning (0 = unlimited).")
    p_pipe.add_argument("--tier", choices=VALID_COLAB_TIERS, default=None, help="MinerU 4.4+ tier for remote Colab or Modal.")
    p_pipe.add_argument("--session", dest="colab_session", default=None, help="Optional Colab session name to create/reuse.")
    p_pipe.add_argument("--keep-session", action="store_true", help="Keep Colab VM alive after extraction finishes.")
    p_pipe.add_argument("--modal-app", default=None, help=f"Modal app name for --backend modal (default from config: {DEFAULT_MODAL_APP_NAME}).")
    p_pipe.add_argument("--modal-function", default=None, help="Modal worker function name (default from config: parse_pdf_part).")
    p_pipe.add_argument("--modal-max-parallel", type=int, default=None, help="Max concurrent Modal L4 containers for --backend modal (default from config: 4).")
    p_pipe.add_argument("--modal-profile", default=None, help="Modal profile name from ~/.modal.toml for --backend modal (overrides .env tokens; use 'env' to force .env tokens).")

    # Stage 2 pipeline args
    add_llm_common_args(p_pipe, include_translate_args=True)

    # Stage 3 pipeline args
    p_pipe.add_argument("--title", default=None, help="YAML frontmatter title.")
    p_pipe.add_argument("--book", default=None, help="YAML frontmatter book name.")
    p_pipe.add_argument("--authors", action="append", default=None, help="YAML authors.")
    p_pipe.add_argument("--chapter", default=None, help="YAML chapter label.")
    p_pipe.add_argument("--source-pages", default=None, help="YAML source_pages.")
    p_pipe.add_argument("--tags", action="append", default=None, help="YAML tags.")
    p_pipe.add_argument("--grid-4", choices=("2x2", "1x4"), default="2x2", help="4-panel figure grid layout.")
    p_pipe.add_argument("--llm-polish", action="store_true", help="Run optional LLM semantic polish in Stage 3.")
    p_pipe.add_argument("--no-frontmatter", action="store_true", help="Skip YAML frontmatter injection.")
    p_pipe.add_argument("--vault-root", default=None, help="Vault root for audit-images and verify-md.")
    p_pipe.add_argument("--audit-apply", action="store_true", help="Apply destructive image audit changes.")
    p_pipe.add_argument("--audit-delete-junk", action="store_true", help="Delete safe junk images during audit.")
    p_pipe.add_argument("--source", default=None, help="Original pre-translation Markdown for verify-md parity.")

    # Stage 4 pipeline args
    p_pipe.add_argument("--theme", choices=("dark", "light"), default=None, help="Default HTML reader theme (default from config: dark).")
    p_pipe.add_argument("--offline-strict", action="store_true", help="Strict offline HTML (no external font link).")
    p_pipe.add_argument("--katex-dir", default=None, help="Override external KaTeX cache directory.")
    p_pipe.add_argument("--no-auto-katex", action="store_true", help="Disable automatic KaTeX installation.")

    # Control flags
    p_pipe.add_argument("--state-dir", default=None, help="External directory for pipeline state file (keeps vaults clean).")
    p_pipe.add_argument("--fail-fast", action="store_true", help="Stop immediately when verify-md or verify-html fails.")
    p_pipe.add_argument("--dry-run", action="store_true", help="Preview pipeline plan & cost without executing stages.")
    p_pipe.add_argument("--json-report", default=None, help="Write PipelineResult JSON report.")
    p_pipe.set_defaults(func=cmd_pipeline)


def build_parser() -> argparse.ArgumentParser:
    """Construct and return the top-level CLI :class:`argparse.ArgumentParser`."""
    parser = argparse.ArgumentParser(
        prog="mineru-md",
        description=(
            "End-to-end PDF -> Markdown -> Translated Obsidian Textbook -> "
            "Offline MathML HTML pipeline powered by MinerU."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", dest="config_file", default=None, help="Path to optional mineru-md.toml.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors in terminal output.")
    parser.add_argument("--quiet", action="store_true", help="Suppress non-error informational output.")
    parser.add_argument("--debug", action="store_true", help="Show full tracebacks on unexpected errors.")

    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check Python/venv, JS runtime, KaTeX cache, GPU VRAM, MinerU, and API keys.")
    p_doc.add_argument("--check-network", action="store_true", help="Probe remote MinerU / LLM endpoints.")
    p_doc.add_argument("--install-katex", action="store_true", help="Install/bootstrap KaTeX into external cache.")
    p_doc.add_argument("--json-report", default=None, help="Write diagnostics JSON report to path.")
    p_doc.set_defaults(func=cmd_doctor)

    _add_extract_parsers(sub)
    _add_book_parsers(sub)
    _add_stage_parsers(sub)
    _add_pipeline_parser(sub)

    return parser
