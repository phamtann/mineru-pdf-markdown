"""Stage 1 Cloud Backend: MinerU v4 API (302.AI & mineru.net) with checkpoint/resume, auto-batching, and concurrent I/O."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from mineru_md.config import AppConfig, DEFAULT_MINERU_BASE_URL, MINERU_NET_BASE_URL
from mineru_md.extract.base import (
    ExtractOptions,
    ExtractionBackend,
    ExtractResult,
    PartResult,
)
from mineru_md.extract.common import decrypt_pdf_to_file
from mineru_md.extract.consolidator import (
    ConsolidateOptions,
    consolidate_parts,
    extract_zip_safe,
    find_markdown,
)
from mineru_md.extract.pdf_ops import open_pdf, split_pdf
from mineru_md.logging_utils import log_info, log_warn, nfc_path, nfc_str

MAX_FILES_PER_BATCH = 200
STATE_FILENAME = ".convert_state.json"
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}


class MinerUApiError(RuntimeError):
    """Raised on MinerU Cloud API failure."""


def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    raw = header_val.strip()
    try:
        secs = float(raw)
        return max(0.0, secs)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        delay = dt.timestamp() - time.time()
        return max(0.0, delay)
    except Exception:
        return None


def _backoff_delay(attempt: int, retry_after: Optional[str] = None, base: float = 1.5) -> float:
    parsed = _parse_retry_after(retry_after)
    if parsed is not None:
        return min(parsed, 120.0)
    return min(base * (2 ** (attempt - 1)), 60.0)


@dataclass
class ConvertState:
    """Thread-safe persistent per-part state stored in ``.convert_state.json``."""

    path: Path
    data: Dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def load(
        cls,
        state_path: Path,
        input_signature: Dict[str, Any],
        resume: bool = True,
    ) -> "ConvertState":
        p = nfc_path(state_path)
        if resume and p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if (
                    isinstance(loaded, dict)
                    and loaded.get("signature") == input_signature
                    and isinstance(loaded.get("parts"), dict)
                ):
                    return cls(path=p, data=loaded)
            except (OSError, ValueError):
                pass
        return cls(
            path=p,
            data={
                "version": 2,
                "signature": input_signature,
                "parts": {},
            },
        )

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            last_exc: Optional[OSError] = None
            for attempt in range(5):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError as exc:
                    # Windows antivirus/indexer transient lock on destination file.
                    last_exc = exc
                    time.sleep(0.05 * (attempt + 1))
            if last_exc is not None:
                raise last_exc

    def get_part(self, part_id: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self.data.setdefault("parts", {}).get(part_id, {}))

    def update_part(self, part_id: str, **fields: Any) -> None:
        with self._lock:
            parts = self.data.setdefault("parts", {})
            entry = parts.setdefault(part_id, {})
            entry.update(fields)
        self.save()

    def cleanup(self) -> None:
        try:
            if self.path.exists():
                self.path.unlink()
        except OSError:
            pass


class MinerUCloudClient:
    """HTTPX-based MinerU v4 Cloud API client (supports 302.AI and mineru.net)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_MINERU_BASE_URL,
        request_timeout: float = 60.0,
        transfer_timeout: float = 600.0,
        max_retries: int = 4,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not api_key:
            raise MinerUApiError(
                "Missing MinerU API key. Set MINERU_API_KEY in .env or pass --api-key."
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout
        self.transfer_timeout = transfer_timeout
        self.max_retries = max_retries
        self._transport = transport
        self._sleep = sleep_fn
        self._clock = clock
        self._local = threading.local()
        self._clients_lock = threading.Lock()
        self._clients: List[httpx.Client] = []
        self._closed = False

    def _register_client(self, client: httpx.Client) -> httpx.Client:
        with self._clients_lock:
            if self._closed:
                client.close()
                raise MinerUApiError("MinerUCloudClient has been closed.")
            self._clients.append(client)
        return client

    def close(self) -> None:
        """Close all thread-local httpx.Client instances created by this client."""
        with self._clients_lock:
            self._closed = True
            clients = list(self._clients)
            self._clients.clear()
        for c in clients:
            try:
                c.close()
            except Exception:
                pass

    def __enter__(self) -> "MinerUCloudClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _api_client(self) -> httpx.Client:
        if self._closed:
            raise MinerUApiError("MinerUCloudClient has been closed.")
        client = getattr(self._local, "api_client", None)
        if client is None or client.is_closed:
            client = httpx.Client(
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self.request_timeout,
                transport=self._transport,
                follow_redirects=True,
            )
            self._register_client(client)
            self._local.api_client = client
        return client

    def _transfer_client(self) -> httpx.Client:
        """Separate client WITHOUT Authorization or default Content-Type for OSS PUT/GET."""
        if self._closed:
            raise MinerUApiError("MinerUCloudClient has been closed.")
        client = getattr(self._local, "transfer_client", None)
        if client is None or client.is_closed:
            client = httpx.Client(
                timeout=self.transfer_timeout,
                transport=self._transport,
                follow_redirects=True,
            )
            self._register_client(client)
            self._local.transfer_client = client
        return client

    @staticmethod
    def _validate_api_json(resp: httpx.Response) -> dict:
        try:
            data = resp.json()
        except ValueError as exc:
            raise MinerUApiError(
                f"Non-JSON API response (HTTP {resp.status_code}): {resp.text[:300]}"
            ) from exc
        code = data.get("code")
        ok_code = code is None or str(code) == "0"
        if resp.status_code != 200 or not ok_code:
            raise MinerUApiError(f"MinerU API error (HTTP {resp.status_code}): {data}")
        return data

    def request_upload_urls(
        self,
        files_meta: List[dict],
        model_version: str = "vlm",
        enable_formula: bool = True,
        enable_table: bool = True,
        language: str = "ch",
    ) -> Tuple[str, List[str]]:
        """Step 1: POST ``/file-urls/batch`` to get ``(batch_id, signed_upload_urls)``."""
        url = f"{self.base_url}/file-urls/batch"
        body = {
            "model_version": model_version,
            "enable_formula": enable_formula,
            "enable_table": enable_table,
            "language": language,
            "files": files_meta,
        }
        last_err: Optional[str] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._api_client().post(url, json=body)
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    delay = _backoff_delay(attempt, resp.headers.get("Retry-After"))
                    log_warn(
                        f"file-urls/batch HTTP {resp.status_code} (attempt {attempt}/{self.max_retries}), "
                        f"retrying in {delay:.1f}s..."
                    )
                    self._sleep(delay)
                    continue
                data = self._validate_api_json(resp)
                payload = data.get("data", {})
                batch_id = payload.get("batch_id")
                file_urls = payload.get("file_urls", [])
                if not batch_id or len(file_urls) != len(files_meta):
                    raise MinerUApiError(f"Invalid file-urls/batch response: {data}")
                return str(batch_id), list(file_urls)
            except httpx.HTTPError as exc:
                last_err = str(exc)
                if attempt < self.max_retries:
                    delay = _backoff_delay(attempt)
                    log_warn(
                        f"file-urls/batch network error (attempt {attempt}/{self.max_retries}): "
                        f"{exc} — retrying in {delay:.1f}s..."
                    )
                    self._sleep(delay)
                    continue
                raise MinerUApiError(f"file-urls/batch failed: {last_err}") from exc
        raise MinerUApiError(f"file-urls/batch failed: {last_err}")

    def upload_file(self, file_path: Path, upload_url: str, retries: Optional[int] = None) -> None:
        """Step 2: PUT raw PDF bytes to OSS signed URL WITHOUT Authorization or Content-Type."""
        max_attempts = retries or self.max_retries
        last_err: Optional[str] = None
        src_path = Path(file_path)
        file_size = src_path.stat().st_size

        for attempt in range(1, max_attempts + 1):
            try:
                # Explicitly omit Authorization and Content-Type per MinerU/OSS signed URL contract.
                with open(src_path, "rb") as fh:
                    req = self._transfer_client().build_request(
                        "PUT",
                        upload_url,
                        content=fh,
                        headers={"Content-Length": str(file_size)},
                    )
                    req.headers.pop("content-type", None)
                    req.headers.pop("authorization", None)
                    resp = self._transfer_client().send(req)
                if resp.status_code in (200, 201, 204):
                    return
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in RETRYABLE_STATUS_CODES and resp.status_code < 500:
                    raise MinerUApiError(f"Failed to upload {src_path.name}: {last_err}")
                retry_after = resp.headers.get("Retry-After")
            except httpx.HTTPError as exc:
                last_err = str(exc)
                retry_after = None

            if attempt < max_attempts:
                delay = _backoff_delay(attempt, retry_after)
                log_warn(
                    f"Upload failed for {src_path.name} ({attempt}/{max_attempts}): "
                    f"{last_err} — retrying in {delay:.1f}s..."
                )
                self._sleep(delay)

        raise MinerUApiError(f"Failed to upload {src_path.name}: {last_err}")

    def poll_batch(
        self,
        batch_id: str,
        expected: int,
        timeout: int = 1800,
        interval: int = 5,
        max_transient: int = 5,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, dict]:
        """Step 3: Poll ``/extract-results/batch/{batch_id}`` until all parts reach done/failed."""
        url = f"{self.base_url}/extract-results/batch/{batch_id}"
        deadline = self._clock() + max(0.0, float(timeout))
        transient = 0
        partial_terminal_polls = 0
        results: Dict[str, dict] = {}

        while True:
            try:
                resp = self._api_client().get(url)
                if resp.status_code in (401, 403):
                    raise MinerUApiError(
                        f"Authentication/authorization failed polling batch {batch_id} "
                        f"(HTTP {resp.status_code}): {resp.text[:300]}"
                    )
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    transient += 1
                    if transient > max_transient:
                        raise MinerUApiError(
                            f"Persistent HTTP {resp.status_code} while polling batch {batch_id}"
                        )
                    delay = _backoff_delay(transient, resp.headers.get("Retry-After"), base=float(interval))
                    log_warn(
                        f"Transient poll HTTP {resp.status_code} ({transient}/{max_transient}) — "
                        f"retrying in {delay:.1f}s..."
                    )
                    if self._clock() >= deadline:
                        break
                    self._sleep(delay)
                    continue
                data = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                transient += 1
                if transient > max_transient:
                    raise MinerUApiError(
                        f"Persistent error while polling batch {batch_id}: {exc}"
                    ) from exc
                log_warn(f"Transient poll error ({transient}/{max_transient}): {exc}")
                if self._clock() >= deadline:
                    break
                self._sleep(interval)
                continue

            code = data.get("code") if isinstance(data, dict) else None
            ok_code = isinstance(data, dict) and (code is None or str(code) == "0")
            if resp.status_code != 200 or not ok_code:
                transient += 1
                if transient > max_transient:
                    raise MinerUApiError(
                        f"Persistent API error polling batch {batch_id} (HTTP {resp.status_code}): {data}"
                    )
                log_warn(
                    f"Transient API error polling batch {batch_id} ({transient}/{max_transient})"
                )
                if self._clock() >= deadline:
                    break
                self._sleep(interval)
                continue

            transient = 0
            entries = (data.get("data") or {}).get("extract_result", []) or []
            done = 0
            for e in entries:
                for key in (e.get("data_id"), e.get("file_name")):
                    if key:
                        results[str(key)] = e
                if e.get("state") in ("done", "failed", "error", "cancelled"):
                    done += 1

            summary = ", ".join(
                f"{(e.get('data_id') or e.get('file_name'))}={e.get('state')}"
                for e in entries[:8]
            )
            if len(entries) > 8:
                summary += f", ... (+{len(entries) - 8} more)"
            if progress_cb:
                progress_cb(done, expected, summary)
            else:
                log_info(f"   ... [{done}/{expected}] {summary}")

            if entries and done >= len(entries):
                if len(entries) >= expected:
                    return results
                partial_terminal_polls += 1
                if partial_terminal_polls >= 3:
                    log_warn(
                        f"Batch {batch_id} has {len(entries)}/{expected} terminal entries after "
                        f"{partial_terminal_polls} consecutive polls; returning available results."
                    )
                    return results
            else:
                partial_terminal_polls = 0

            if self._clock() >= deadline:
                break
            self._sleep(interval)

        raise MinerUApiError(f"Timed out after {timeout}s polling batch {batch_id}.")

    def download_file(
        self,
        url: str,
        dest: Path,
        retries: Optional[int] = None,
    ) -> Path:
        """Step 4: Stream-download a ZIP archive to disk atomically with retry + Retry-After."""
        max_attempts = retries or self.max_retries
        target = nfc_path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        last_err: Optional[str] = None

        for attempt in range(1, max_attempts + 1):
            try:
                with self._transfer_client().stream("GET", url) as resp:
                    if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
                        delay = _backoff_delay(attempt, resp.headers.get("Retry-After"))
                        log_warn(
                            f"Download HTTP {resp.status_code} ({attempt}/{max_attempts}), "
                            f"retrying in {delay:.1f}s..."
                        )
                        self._sleep(delay)
                        continue
                    resp.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1 << 16):
                            if chunk:
                                f.write(chunk)
                os.replace(tmp, target)
                return target
            except httpx.HTTPError as exc:
                last_err = str(exc)
                if attempt < max_attempts:
                    delay = _backoff_delay(attempt)
                    log_warn(
                        f"Download error ({attempt}/{max_attempts}): {exc} — retrying in {delay:.1f}s..."
                    )
                    self._sleep(delay)

        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise MinerUApiError(f"Failed to download {url}: {last_err}")


class CloudExtractionBackend(ExtractionBackend):
    """MinerU Cloud API v4 backend (302.AI & mineru.net)."""

    name = "cloud"

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        client: Optional[MinerUCloudClient] = None,
        max_files_per_batch: int = MAX_FILES_PER_BATCH,
    ) -> None:
        super().__init__(config)
        self._injected_client = client
        self.max_files_per_batch = max(1, int(max_files_per_batch))

    def _get_client(self) -> MinerUCloudClient:
        if self._injected_client is not None:
            return self._injected_client
        return MinerUCloudClient(
            api_key=self.config.mineru.api_key,
            base_url=self.config.mineru.base_url or DEFAULT_MINERU_BASE_URL,
        )

    def extract(
        self,
        pdf_path: Path,
        out_dir: Path,
        opts: Optional[ExtractOptions] = None,
    ) -> ExtractResult:
        options = opts or ExtractOptions(
            pages_per_split=self.config.mineru.pages_per_split,
            model_version=self.config.mineru.model_version,
            language=self.config.mineru.language,
            ocr=self.config.mineru.ocr,
            enable_formula=self.config.mineru.enable_formula,
            enable_table=self.config.mineru.enable_table,
            timeout=self.config.mineru.timeout,
            poll_interval=self.config.mineru.poll_interval,
            max_workers=self.config.mineru.max_workers,
        )

        in_path = nfc_path(pdf_path).expanduser().resolve()
        if not in_path.is_file():
            raise FileNotFoundError(f"Input PDF not found: {in_path}")

        dest_dir = nfc_path(out_dir).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        work_dir = dest_dir / ".mineru_work"
        split_dir = work_dir / "splits"
        results_dir = work_dir / "results"
        warnings: List[str] = []

        if options.model_version == "MinerU-HTML":
            warnings.append(
                "Model 'MinerU-HTML' is intended for HTML input, not PDF; results may vary."
            )
            log_warn(warnings[-1])

        owned_client = self._injected_client is None
        client = self._get_client()

        try:
            # 1) Inspect & split PDF
            reader = open_pdf(in_path, password=options.password)
            total_pdf_pages = len(reader.pages)
            need_split = (
                total_pdf_pages > options.pages_per_split
                or bool(options.pages)
                or bool(options.by_chapters)
            )
            if not need_split:
                if reader.is_encrypted:
                    decrypted_pdf = decrypt_pdf_to_file(
                        in_path,
                        split_dir / in_path.name,
                        reader=reader,
                    )
                    parts = [decrypted_pdf]
                else:
                    parts = [in_path]
                selected_pages = total_pdf_pages
                log_info(f"PDF has {total_pdf_pages} pages (<= {options.pages_per_split}) — uploading as 1 part.")
            else:
                parts, selected_pages = split_pdf(
                    in_path,
                    pages_per_split=options.pages_per_split,
                    out_dir=split_dir,
                    pages=options.pages,
                    by_chapters=options.by_chapters,
                    password=options.password,
                )
                log_info(f"Split PDF ({selected_pages} selected pages) into {len(parts)} parts.")

            # 2) Load persistent checkpoint state (.convert_state.json)
            stat = in_path.stat()
            signature = {
                "input_name": nfc_str(in_path.name),
                "input_size": stat.st_size,
                "input_mtime_ns": stat.st_mtime_ns,
                "model_version": options.model_version,
                "language": options.language,
                "ocr": options.ocr,
                "enable_formula": options.enable_formula,
                "enable_table": options.enable_table,
                "pages_per_split": options.pages_per_split,
                "pages": options.pages,
                "by_chapters": options.by_chapters,
                "parts_count": len(parts),
            }
            state = ConvertState.load(dest_dir / STATE_FILENAME, signature, resume=options.resume)

            # Identify completed parts, already-uploaded batches to poll without re-uploading, and pending parts
            pending_items: List[Tuple[int, str, Path]] = []
            resumed_uploaded_batches: Dict[str, List[Tuple[int, str, Path]]] = {}
            completed_entries: Dict[int, Path] = {}
            part_results: Dict[int, PartResult] = {}

            for idx, part_path in enumerate(parts, start=1):
                part_id = f"part_{idx:03d}"
                saved = state.get_part(part_id)
                extracted_str = saved.get("extracted_dir")
                if (
                    options.resume
                    and saved.get("status") == "done"
                    and extracted_str
                    and Path(extracted_str).is_dir()
                    and find_markdown(Path(extracted_str)) is not None
                ):
                    extracted_path = Path(extracted_str)
                    completed_entries[idx] = extracted_path
                    part_results[idx] = PartResult(
                        index=idx,
                        name=part_path.name,
                        md_path=find_markdown(extracted_path),
                        status="done",
                    )
                elif (
                    options.resume
                    and saved.get("status") == "uploaded"
                    and saved.get("batch_id")
                ):
                    saved_bid = str(saved["batch_id"])
                    resumed_uploaded_batches.setdefault(saved_bid, []).append(
                        (idx, part_id, part_path)
                    )
                else:
                    pending_items.append((idx, part_id, part_path))

            if completed_entries or resumed_uploaded_batches:
                resumed_up_count = sum(len(b) for b in resumed_uploaded_batches.values())
                log_info(
                    f"Resuming from checkpoint: {len(completed_entries)}/{len(parts)} done, "
                    f"{resumed_up_count} already uploaded (polling saved batch), "
                    f"{len(pending_items)} pending upload."
                )

            max_workers = max(1, options.max_workers)
            results_dir.mkdir(parents=True, exist_ok=True)
            batch_ids: List[str] = []

            def _process_polled_batch(
                batch_id: str,
                batch: List[Tuple[int, str, Path]],
                poll_results: Dict[str, dict],
                *,
                requeue_on_missing: bool = False,
            ) -> List[Tuple[int, str, Path]]:
                unrecovered: List[Tuple[int, str, Path]] = []
                download_jobs: List[Tuple[int, str, Path, str]] = []
                for idx, part_id, part_path in batch:
                    entry = poll_results.get(part_id) or poll_results.get(part_path.name)
                    if entry is None:
                        if requeue_on_missing:
                            unrecovered.append((idx, part_id, part_path))
                            continue
                        err = f"Missing result for {part_id} ({part_path.name})"
                        warnings.append(err)
                        state.update_part(part_id, status="failed", error=err)
                        part_results[idx] = PartResult(index=idx, name=part_path.name, status="failed", error=err)
                        continue
                    if entry.get("state") != "done":
                        if requeue_on_missing:
                            unrecovered.append((idx, part_id, part_path))
                            continue
                        err = f"state={entry.get('state')} err={entry.get('err_msg')}"
                        warnings.append(f"{part_id}: {err}")
                        state.update_part(part_id, status="failed", error=err)
                        part_results[idx] = PartResult(index=idx, name=part_path.name, status="failed", error=err)
                        continue
                    zip_url = entry.get("full_zip_url")
                    if not zip_url:
                        if requeue_on_missing:
                            unrecovered.append((idx, part_id, part_path))
                            continue
                        err = f"{part_id} completed without full_zip_url"
                        warnings.append(err)
                        state.update_part(part_id, status="failed", error=err)
                        part_results[idx] = PartResult(index=idx, name=part_path.name, status="failed", error=err)
                        continue
                    download_jobs.append((idx, part_id, part_path, str(zip_url)))

                def _do_download_and_extract(
                    job: Tuple[int, str, Path, str]
                ) -> Tuple[int, str, Path, Optional[Path], Optional[str]]:
                    idx, part_id, part_path, zip_url = job
                    zip_path = results_dir / f"{part_id}.zip"
                    part_extract = results_dir / part_id
                    try:
                        client.download_file(zip_url, zip_path)
                        extract_zip_safe(zip_path, part_extract)
                        md = find_markdown(part_extract)
                    except Exception as exc:
                        err = f"Download/extract failed for {part_id}: {type(exc).__name__}: {exc}"
                        state.update_part(part_id, status="failed", zip_url=zip_url, error=err)
                        return idx, part_id, part_extract, None, err
                    if md is None:
                        err = f"No .md file found inside {part_id}.zip"
                        state.update_part(part_id, status="failed", zip_url=zip_url, error=err)
                        return idx, part_id, part_extract, None, err
                    state.update_part(
                        part_id,
                        status="done",
                        batch_id=batch_id,
                        zip_url=zip_url,
                        extracted_dir=str(part_extract),
                        error=None,
                    )
                    return idx, part_id, part_extract, md, None

                if download_jobs:
                    with ThreadPoolExecutor(max_workers=min(max_workers, len(download_jobs))) as pool:
                        futs = [pool.submit(_do_download_and_extract, job) for job in download_jobs]
                        for fut in as_completed(futs):
                            idx, part_id, part_extract, md, dl_err = fut.result()
                            part_name = parts[idx - 1].name
                            if md is None:
                                err = dl_err or f"No .md file found inside {part_id}.zip"
                                warnings.append(err)
                                part_results[idx] = PartResult(
                                    index=idx, name=part_name, status="failed", error=err
                                )
                            else:
                                completed_entries[idx] = part_extract
                                part_results[idx] = PartResult(
                                    index=idx, name=part_name, md_path=md, status="done"
                                )
                return unrecovered

            # 2b) Reuse saved batch_id for previously uploaded parts (prevents double billing!)
            for saved_bid, saved_batch in resumed_uploaded_batches.items():
                log_info(
                    f"Reusing saved batch_id={saved_bid} for {len(saved_batch)} already-uploaded part(s)..."
                )
                batch_ids.append(saved_bid)
                try:
                    polled = client.poll_batch(
                        batch_id=saved_bid,
                        expected=len(saved_batch),
                        timeout=options.timeout,
                        interval=options.poll_interval,
                    )
                    unrecovered = _process_polled_batch(
                        saved_bid,
                        saved_batch,
                        polled,
                        requeue_on_missing=True,
                    )
                    pending_items.extend(unrecovered)
                except MinerUApiError as exc:
                    if "HTTP 401" in str(exc) or "HTTP 403" in str(exc):
                        raise
                    warn_msg = (
                        f"Saved batch {saved_bid} could not be resumed ({exc}); "
                        f"re-queueing {len(saved_batch)} part(s) for fresh upload."
                    )
                    warnings.append(warn_msg)
                    log_warn(warn_msg)
                    pending_items.extend(saved_batch)

            pending_items.sort(key=lambda item: item[0])

            # 3) Auto-batch pending parts (max 200 per MinerU batch)
            batches: List[List[Tuple[int, str, Path]]] = [
                pending_items[i : i + self.max_files_per_batch]
                for i in range(0, len(pending_items), self.max_files_per_batch)
            ]
            if len(batches) > 1:
                log_info(
                    f"Auto-batching {len(pending_items)} parts into {len(batches)} batches "
                    f"(limit {self.max_files_per_batch} files/batch)."
                )

            for batch_num, batch in enumerate(batches, start=1):
                log_info(
                    f"Batch {batch_num}/{len(batches)}: requesting upload URLs for {len(batch)} parts..."
                )
                files_meta = [
                    {"name": p.name, "data_id": part_id, "is_ocr": options.ocr}
                    for _, part_id, p in batch
                ]
                batch_id, upload_urls = client.request_upload_urls(
                    files_meta=files_meta,
                    model_version=options.model_version,
                    enable_formula=options.enable_formula,
                    enable_table=options.enable_table,
                    language=options.language,
                )
                batch_ids.append(batch_id)
                log_info(f"Batch {batch_num}/{len(batches)} id = {batch_id}")

                # Concurrent uploads
                def _do_upload(item: Tuple[int, str, Path], url: str) -> str:
                    idx, part_id, part_path = item
                    client.upload_file(part_path, url)
                    state.update_part(
                        part_id,
                        index=idx,
                        pdf_name=part_path.name,
                        batch_id=batch_id,
                        status="uploaded",
                    )
                    return part_id

                with ThreadPoolExecutor(max_workers=min(max_workers, len(batch))) as pool:
                    futs = [pool.submit(_do_upload, item, url) for item, url in zip(batch, upload_urls)]
                    for fut in as_completed(futs):
                        fut.result()

                # Poll batch until done
                poll_results = client.poll_batch(
                    batch_id=batch_id,
                    expected=len(batch),
                    timeout=options.timeout,
                    interval=options.poll_interval,
                )
                _process_polled_batch(batch_id, batch, poll_results)
        finally:
            if owned_client:
                client.close()

        if not completed_entries:
            raise MinerUApiError("No Markdown content was successfully extracted from MinerU Cloud.")

        # 4) Consolidate parts with SHA-256 image deduplication
        ordered_entries = sorted(completed_entries.items(), key=lambda x: x[0])
        con_result = consolidate_parts(
            ordered_entries,
            dest_dir,
            opts=ConsolidateOptions(
                merge=options.merge,
                output_stem=nfc_str(in_path.stem),
                legacy_img_names=options.legacy_img_names,
                dedup_images=options.dedup_images,
            ),
        )

        # Clean up work dir and state ONLY if all parts succeeded and keep_temp is False
        all_succeeded = len(completed_entries) == len(parts)
        if all_succeeded and not options.keep_temp:
            state.cleanup()
            shutil.rmtree(work_dir, ignore_errors=True)
        elif not all_succeeded:
            warnings.append(
                f"Only {len(completed_entries)}/{len(parts)} parts succeeded; "
                f"checkpoint retained at {state.path} for resume."
            )

        ordered_part_results = [part_results[i] for i in sorted(part_results)]

        return ExtractResult(
            backend=self.name,
            input_path=in_path,
            output_dir=dest_dir,
            markdown_files=con_result.markdown_files,
            merged_markdown=con_result.merged_markdown,
            images_dir=con_result.images_dir,
            total_pages=selected_pages,
            parts=ordered_part_results,
            images_total=con_result.images_total,
            images_deduplicated=con_result.images_deduplicated,
            warnings=warnings,
            metadata={
                "base_url": client.base_url,
                "batch_ids": batch_ids,
                "batches_count": len(batches),
                "all_succeeded": all_succeeded,
            },
        )


__all__ = [
    "DEFAULT_MINERU_BASE_URL",
    "MINERU_NET_BASE_URL",
    "MAX_FILES_PER_BATCH",
    "STATE_FILENAME",
    "MinerUApiError",
    "ConvertState",
    "MinerUCloudClient",
    "CloudExtractionBackend",
]
