"""Stage 1 Local Backend: MinerU 4.4+ local CLI (mineru-kit / mineru) and local HTTP server."""

from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from mineru_md.config import AppConfig
from mineru_md.doctor import MIN_RECOMMENDED_VRAM_MIB, probe_gpu_vram
from mineru_md.extract.base import (
    ExtractOptions,
    ExtractionBackend,
    ExtractResult,
    PartResult,
    VALID_MINERU_TIERS,
    build_mineru_cli_command,
)
from mineru_md.extract.bisect_core import run_subprocess_bounded
from mineru_md.extract.common import decrypt_pdf_to_file
from mineru_md.extract.consolidator import (
    ConsolidateOptions,
    consolidate_parts,
    extract_zip_safe,
    find_markdown,
)
from mineru_md.extract.pdf_ops import open_pdf, split_pdf
from mineru_md.logging_utils import log_info, log_warn, nfc_path, nfc_str

VALID_LOCAL_MODES = VALID_MINERU_TIERS
LOCAL_STATE_FILENAME = ".local_convert_state.json"
_ORIG_SUBPROCESS_RUN = subprocess.run


class LocalMinerUError(RuntimeError):
    """Raised when local MinerU CLI or HTTP server extraction fails."""


def _load_local_state(
    state_path: Path,
    signature: Dict[str, Any],
    *,
    resume: bool,
) -> Dict[str, Any]:
    if resume and state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                isinstance(loaded, dict)
                and loaded.get("signature") == signature
                and isinstance(loaded.get("parts"), dict)
            ):
                return loaded
        except (OSError, ValueError):
            pass
    return {"version": 1, "signature": signature, "parts": {}}


def _save_local_state(state_path: Path, data: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


class LocalExtractionBackend(ExtractionBackend):
    """Stage 1 backend wrapping MinerU 4.4+ local CLI or local HTTP server (``--local-url``)."""

    name = "local"

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        super().__init__(config)
        self._transport = transport

    def _discover_local_cli(self) -> Optional[Tuple[str, str]]:
        """Discover ``mineru-kit`` or ``mineru`` binary. Returns ``(kind, path)``."""
        configured = self.config.mineru.local_bin
        if configured:
            p = shutil.which(configured) or (configured if Path(configured).is_file() else None)
            if p:
                kind = "mineru-kit" if "mineru-kit" in Path(p).name.lower() else "mineru"
                return kind, str(p)
        for name in ("mineru-kit", "mineru"):
            found = shutil.which(name)
            if found:
                return name, found
        return None

    def _preflight_vram_warning(self) -> Optional[str]:
        gpu = probe_gpu_vram()
        if gpu and gpu["vram_mib"] < MIN_RECOMMENDED_VRAM_MIB:
            msg = (
                f"Detected {gpu['name']} with {gpu['vram_mib']} MiB ({gpu['vram_gb']} GB) VRAM, "
                f"which is below the 8 GB minimum recommended for local MinerU 4.4+ VLM/hybrid models. "
                "Consider '--backend modal', '--backend cloud', or '--backend colab' if extraction OOMs or is slow."
            )
            log_warn(msg)
            return msg
        return None

    def _extract_part_via_http(
        self,
        part_pdf: Path,
        part_out_dir: Path,
        server_url: str,
        options: ExtractOptions,
    ) -> Path:
        part_out_dir.mkdir(parents=True, exist_ok=True)
        base = server_url.rstrip("/")
        endpoint = base if base.endswith(("/file_parse", "/parse")) else f"{base}/file_parse"

        form_data = {
            "mode": options.local_mode,
            "tier": options.local_mode,
            "lang": options.language,
            "is_ocr": str(options.ocr).lower(),
            "formula_enable": str(options.enable_formula).lower(),
            "table_enable": str(options.enable_table).lower(),
            "return_md": "true",
            "return_images": "true",
        }
        try:
            with httpx.Client(
                timeout=float(options.timeout),
                transport=self._transport,
                follow_redirects=True,
            ) as client:
                with open(part_pdf, "rb") as f:
                    files = {"files": (part_pdf.name, f, "application/pdf")}
                    resp = client.post(endpoint, data=form_data, files=files)
        except httpx.HTTPError as exc:
            raise LocalMinerUError(
                f"Local MinerU HTTP server request failed ({endpoint}): {type(exc).__name__}: {exc}"
            ) from exc

        if resp.status_code != 200:
            raise LocalMinerUError(
                f"Local MinerU server returned HTTP {resp.status_code}: {resp.text[:300]}"
            )

        content_type = resp.headers.get("content-type", "").lower()
        if "application/zip" in content_type or resp.content[:4] == b"PK\x03\x04":
            zip_path = part_out_dir / f"{part_pdf.stem}.zip"
            zip_path.write_bytes(resp.content)
            extract_zip_safe(zip_path, part_out_dir)
            return part_out_dir

        try:
            payload = resp.json()
        except ValueError as exc:
            raise LocalMinerUError(
                f"Unexpected non-JSON/non-ZIP response from local MinerU server: {resp.text[:300]}"
            ) from exc

        # Support both flat {"md_content": ..., "images": {...}} and nested {"results": {...}} shapes
        md_content = payload.get("md_content")
        images_map = payload.get("images") or {}
        if md_content is None and isinstance(payload.get("results"), dict):
            first = next(iter(payload["results"].values()), {})
            if isinstance(first, dict):
                md_content = first.get("md_content")
                images_map = first.get("images") or {}

        if not isinstance(md_content, str):
            raise LocalMinerUError(
                f"Local MinerU server response missing 'md_content': {list(payload.keys())}"
            )

        if isinstance(images_map, dict) and images_map:
            img_dir = part_out_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            for img_name, b64_data in images_map.items():
                if not isinstance(b64_data, str):
                    continue
                safe_name = Path(str(img_name)).name
                if not safe_name or safe_name in (".", ".."):
                    continue
                raw_b64 = b64_data.split(",", 1)[1] if "," in b64_data else b64_data
                try:
                    decoded = base64.b64decode(raw_b64)
                except (binascii.Error, ValueError):
                    log_warn(f"Skipping invalid base64 image payload from local MinerU: {safe_name}")
                    continue
                (img_dir / safe_name).write_bytes(decoded)

        (part_out_dir / "full.md").write_text(md_content, encoding="utf-8")
        return part_out_dir

    def _build_cli_command(
        self,
        cli_kind: str,
        cli_path: str,
        part_pdf: Path,
        part_out_dir: Path,
        options: ExtractOptions,
    ) -> List[str]:
        return build_mineru_cli_command(
            cli_kind,
            cli_path,
            part_pdf,
            part_out_dir,
            tier=options.local_mode,
            language=options.language,
            ocr=options.ocr,
            enable_formula=options.enable_formula,
            enable_table=options.enable_table,
        )

    def _extract_part_via_cli(
        self,
        cli_kind: str,
        cli_path: str,
        part_pdf: Path,
        part_out_dir: Path,
        options: ExtractOptions,
    ) -> Path:
        part_out_dir.mkdir(parents=True, exist_ok=True)
        cmd = self._build_cli_command(cli_kind, cli_path, part_pdf, part_out_dir, options)
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        log_info(f"Running local MinerU ({options.local_mode}): {' '.join(cmd)}")
        try:
            if subprocess.run is _ORIG_SUBPROCESS_RUN:
                proc = run_subprocess_bounded(
                    cmd,
                    timeout=float(options.timeout),
                    env=env,
                    capture_output=True,
                )
            else:
                proc = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    timeout=options.timeout,
                    check=False,
                )
        except subprocess.TimeoutExpired as exc:
            raise LocalMinerUError(
                f"Local MinerU CLI timed out after {options.timeout}s for {part_pdf.name}"
            ) from exc
        except OSError as exc:
            raise LocalMinerUError(f"Failed to launch local MinerU CLI: {exc}") from exc
        if proc.returncode != 0:
            raise LocalMinerUError(
                f"Local MinerU CLI failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout)[:400]}"
            )
        # If mineru-kit emitted a ZIP bundle inside part_out_dir and no .md yet, extract it.
        if find_markdown(part_out_dir) is None:
            for zp in sorted(part_out_dir.glob("*.zip")):
                extract_zip_safe(zp, part_out_dir)
                break
        return part_out_dir

    def extract(
        self,
        pdf_path: Path,
        out_dir: Path,
        opts: Optional[ExtractOptions] = None,
    ) -> ExtractResult:
        options = opts or ExtractOptions(
            pages_per_split=self.config.mineru.pages_per_split,
            language=self.config.mineru.language,
            enable_formula=self.config.mineru.enable_formula,
            enable_table=self.config.mineru.enable_table,
            timeout=self.config.mineru.timeout,
            local_mode=self.config.mineru.local_mode,
            local_url=self.config.mineru.local_url,
        )

        mode = (options.local_mode or self.config.mineru.local_mode or "standard").strip().lower()
        if mode not in VALID_LOCAL_MODES:
            raise ValueError(
                f"Invalid local MinerU mode {mode!r}. Expected one of: {', '.join(VALID_LOCAL_MODES)}."
            )
        options.local_mode = mode

        local_url = options.local_url or self.config.mineru.local_url
        cli_info = None if local_url else self._discover_local_cli()
        if not local_url and cli_info is None:
            raise LocalMinerUError(
                "Local MinerU backend requires either '--local-url' pointing to a running "
                "MinerU 4.4+ HTTP server or 'mineru-kit' / 'mineru' installed on PATH. "
                "Alternatively, use '--backend modal', '--backend cloud', or '--backend colab'."
            )

        in_path = nfc_path(pdf_path).expanduser().resolve()
        if not in_path.is_file():
            raise FileNotFoundError(f"Input PDF not found: {in_path}")

        dest_dir = nfc_path(out_dir).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)

        warnings: List[str] = []
        if not local_url:
            vram_warn = self._preflight_vram_warning()
            if vram_warn:
                warnings.append(vram_warn)

        use_checkpoint_dir = bool(options.resume)
        if use_checkpoint_dir:
            work_dir = dest_dir / ".mineru_local_work"
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            work_dir = Path(tempfile.mkdtemp(prefix="mineru_local_"))

        succeeded = False
        try:
            reader = open_pdf(in_path, password=options.password)
            total_pages = len(reader.pages)
            need_split = (
                total_pages > options.pages_per_split
                or bool(options.pages)
                or bool(options.by_chapters)
            )
            if not need_split:
                if reader.is_encrypted:
                    decrypted_pdf = decrypt_pdf_to_file(
                        in_path,
                        work_dir / "decrypted" / in_path.name,
                        reader=reader,
                    )
                    parts = [decrypted_pdf]
                else:
                    parts = [in_path]
                selected_pages = total_pages
            else:
                parts, selected_pages = split_pdf(
                    in_path,
                    pages_per_split=options.pages_per_split,
                    out_dir=work_dir / "splits",
                    pages=options.pages,
                    by_chapters=options.by_chapters,
                    password=options.password,
                )

            stat = in_path.stat()
            signature = {
                "input_name": nfc_str(in_path.name),
                "input_size": stat.st_size,
                "input_mtime_ns": stat.st_mtime_ns,
                "local_mode": options.local_mode,
                "language": options.language,
                "ocr": options.ocr,
                "enable_formula": options.enable_formula,
                "enable_table": options.enable_table,
                "pages_per_split": options.pages_per_split,
                "pages": options.pages,
                "by_chapters": options.by_chapters,
                "parts_count": len(parts),
            }
            state_path = work_dir / LOCAL_STATE_FILENAME
            state = _load_local_state(state_path, signature, resume=options.resume)

            part_entries: List[Tuple[int, Path]] = []
            part_results: List[PartResult] = []
            for idx, part_pdf in enumerate(parts, start=1):
                part_id = f"part_{idx:03d}"
                part_out = work_dir / "results" / part_id
                saved = state.get("parts", {}).get(part_id, {})
                saved_dir_str = saved.get("extracted_dir")
                if (
                    options.resume
                    and saved.get("status") == "done"
                    and saved_dir_str
                    and Path(saved_dir_str).is_dir()
                    and find_markdown(Path(saved_dir_str)) is not None
                ):
                    resumed_dir = Path(saved_dir_str)
                    resumed_md = find_markdown(resumed_dir)
                    log_info(f"[local] Resuming completed {part_id} ({part_pdf.name})")
                    part_entries.append((idx, resumed_dir))
                    part_results.append(
                        PartResult(index=idx, name=part_pdf.name, md_path=resumed_md, status="done")
                    )
                    continue

                if part_out.exists():
                    shutil.rmtree(part_out, ignore_errors=True)
                if local_url:
                    self._extract_part_via_http(part_pdf, part_out, local_url, options)
                else:
                    assert cli_info is not None
                    self._extract_part_via_cli(cli_info[0], cli_info[1], part_pdf, part_out, options)
                md = find_markdown(part_out)
                if md is None:
                    raise LocalMinerUError(
                        f"Local MinerU produced no Markdown file for part {idx:03d} ({part_pdf.name})"
                    )
                if use_checkpoint_dir:
                    state.setdefault("parts", {})[part_id] = {
                        "status": "done",
                        "extracted_dir": str(part_out),
                    }
                    _save_local_state(state_path, state)

                part_entries.append((idx, part_out))
                part_results.append(
                    PartResult(index=idx, name=part_pdf.name, md_path=md, status="done")
                )

            con_result = consolidate_parts(
                part_entries,
                dest_dir,
                opts=ConsolidateOptions(
                    merge=options.merge,
                    output_stem=nfc_str(in_path.stem),
                    legacy_img_names=options.legacy_img_names,
                    dedup_images=options.dedup_images,
                ),
            )
            succeeded = True
            return ExtractResult(
                backend=self.name,
                input_path=in_path,
                output_dir=dest_dir,
                markdown_files=con_result.markdown_files,
                merged_markdown=con_result.merged_markdown,
                images_dir=con_result.images_dir,
                total_pages=selected_pages,
                parts=part_results,
                images_total=con_result.images_total,
                images_deduplicated=con_result.images_deduplicated,
                warnings=warnings,
                metadata={
                    "mode": options.local_mode,
                    "transport": "http" if local_url else "cli",
                    "local_url": local_url,
                    "cli": cli_info[1] if cli_info else None,
                },
            )
        finally:
            if not options.keep_temp and (succeeded or not use_checkpoint_dir):
                shutil.rmtree(work_dir, ignore_errors=True)


__all__ = [
    "VALID_LOCAL_MODES",
    "LOCAL_STATE_FILENAME",
    "LocalMinerUError",
    "LocalExtractionBackend",
]
