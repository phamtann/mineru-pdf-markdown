#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mineru_tool.py - Công cụ chuyển PDF -> Markdown dùng MinerU API (qua 302.AI).

Tính năng:
  - convert : PDF -> Markdown (tự động tách PDF theo số trang, gửi từng phần lên
              MinerU, tải kết quả, gộp ảnh vào thư mục images/ và viết lại link.
              Hỗ trợ ghép thành 1 file .md hoàn thiện HOẶC giữ riêng từng phần).
  - split   : chỉ tách 1 PDF thành nhiều file PDF nhỏ theo số trang.
  - merge   : chỉ ghép nhiều file PDF thành 1 file.

Luồng API MinerU (file upload) được proxy qua 302.AI:
  1) POST {BASE}/file-urls/batch  -> nhận batch_id + danh sách signed upload URL
  2) PUT file lên signed URL (KHÔNG set Content-Type, KHÔNG gửi Authorization)
  3) GET {BASE}/extract-results/batch/{batch_id} -> poll tới khi state=done
  4) Tải full_zip_url (ZIP gồm markdown + images + json)

Yêu cầu: Python 3.9+, các package trong requirements.txt
  pip install requests pypdf python-dotenv

Cấu hình trong file .env (xem .env.example):
  MINERU_API_KEY=sk-xxxxxxxx           # API key lấy từ https://302.ai
  MINERU_BASE_URL=https://api.302.ai/mineru/api/v4   # (mặc định, có thể đổi)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import requests
except ImportError:
    sys.exit("Thiếu package 'requests'. Cài: pip install requests")

try:
    from pypdf import PdfReader, PdfWriter
except ImportError:
    sys.exit("Thiếu package 'pypdf'. Cài: pip install pypdf")

# python-dotenv là tùy chọn; nếu không có vẫn đọc được biến môi trường hệ thống.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


DEFAULT_BASE_URL = "https://api.302.ai/mineru/api/v4"

# Số ký tự đầu tài liệu dùng để dò điểm bắt đầu Mục lục (lệnh clean/process).
CLEAN_HEAD_CHARS = 12000

# Regex bắt link ảnh trong markdown:  ![alt](path "title")  và  <img src="path">
_IMG_MD = re.compile(r'(!\[[^\]]*\]\()\s*([^)\s]+)([^)]*\))')
_IMG_HTML = re.compile(r'(<img[^>]*?\ssrc=["\'])([^"\']+)(["\'])', re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Tiện ích log
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(msg, flush=True)


def fail(msg: str) -> "None":
    sys.exit(f"[LỖI] {msg}")


# --------------------------------------------------------------------------- #
# PDF: tách & ghép
# --------------------------------------------------------------------------- #
def split_pdf(input_path: Path, pages_per_split: int, out_dir: Path) -> Tuple[List[Path], int]:
    """Tách PDF thành các file con, mỗi file tối đa `pages_per_split` trang.

    Trả về (danh sách file PDF con, tổng số trang).
    """
    if pages_per_split < 1:
        fail("--pages-per-split phải >= 1.")
    reader = PdfReader(str(input_path))
    total = len(reader.pages)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts: List[Path] = []
    idx = 0
    for start in range(0, total, pages_per_split):
        idx += 1
        writer = PdfWriter()
        for p in range(start, min(start + pages_per_split, total)):
            writer.add_page(reader.pages[p])
        out_path = out_dir / f"{input_path.stem}_part_{idx:03d}.pdf"
        with open(out_path, "wb") as f:
            writer.write(f)
        parts.append(out_path)
    return parts, total


def merge_pdf(inputs: List[Path], output: Path) -> int:
    """Ghép nhiều PDF (theo đúng thứ tự đầu vào) thành 1 file. Trả về tổng số trang."""
    writer = PdfWriter()
    total = 0
    for p in inputs:
        reader = PdfReader(str(p))
        for page in reader.pages:
            writer.add_page(page)
            total += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as f:
        writer.write(f)
    return total


# --------------------------------------------------------------------------- #
# MinerU API client (qua 302.AI)
# --------------------------------------------------------------------------- #
class MinerUClient:
    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL):
        if not api_key:
            fail("Chưa có API key. Đặt MINERU_API_KEY trong .env hoặc dùng --api-key.")
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        )

    def _check(self, resp: requests.Response) -> dict:
        try:
            data = resp.json()
        except ValueError:
            fail(f"Phản hồi không phải JSON (HTTP {resp.status_code}): {resp.text[:300]}")
        # MinerU/302.AI có thể trả code dạng số 0 hoặc chuỗi "0"; None khi không có key.
        code = data.get("code")
        ok_code = code is None or str(code) == "0"
        if resp.status_code != 200 or not ok_code:
            fail(f"API trả lỗi (HTTP {resp.status_code}): {data}")
        return data

    def request_upload_urls(
        self,
        files_meta: List[dict],
        model_version: str,
        enable_formula: bool,
        enable_table: bool,
        language: str,
    ) -> Tuple[str, List[str]]:
        """Bước 1: xin signed upload URL cho danh sách file.

        files_meta: list các dict {"name": str, "data_id": str, "is_ocr": bool}
        Trả về (batch_id, file_urls) - file_urls cùng thứ tự với files_meta.
        """
        url = f"{self.base_url}/file-urls/batch"
        body = {
            "model_version": model_version,
            "enable_formula": enable_formula,
            "enable_table": enable_table,
            "language": language,
            "files": files_meta,
        }
        resp = self.session.post(url, json=body, timeout=60)
        data = self._check(resp)
        d = data.get("data", {})
        batch_id = d.get("batch_id")
        file_urls = d.get("file_urls", [])
        if not batch_id or len(file_urls) != len(files_meta):
            fail(f"Phản hồi file-urls/batch không hợp lệ: {data}")
        return batch_id, file_urls

    @staticmethod
    def upload_file(file_path: Path, upload_url: str, retries: int = 3) -> None:
        """Bước 2: PUT file lên signed URL.
        Lưu ý: KHÔNG gửi Authorization, KHÔNG set Content-Type (theo yêu cầu của MinerU/OSS).
        """
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                with open(file_path, "rb") as f:
                    # requests không tự thêm Content-Type khi data là file object.
                    r = requests.put(upload_url, data=f, timeout=600)
                if r.status_code in (200, 201, 204):
                    return
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
            except requests.RequestException as e:
                last_err = str(e)
            if attempt < retries:
                log(f"   ! upload thất bại (lần {attempt}/{retries}): {last_err} - thử lại...")
                time.sleep(2 * attempt)
        fail(f"Không upload được {file_path.name}: {last_err}")

    def poll_batch(
        self, batch_id: str, expected: int, timeout: int = 1800, interval: int = 5
    ) -> Dict[str, dict]:
        """Bước 3: poll kết quả theo batch_id tới khi tất cả file done/failed.

        Trả về dict: (data_id VÀ file_name) -> result entry (state, full_zip_url, err_msg...).
        Lỗi mạng/HTTP/API tạm thời khi poll được THỬ LẠI (không thoát ngay) để một trục trặc
        thoáng qua không giết cả tiến trình sau khi đã upload xong toàn bộ phần.
        """
        url = f"{self.base_url}/extract-results/batch/{batch_id}"
        waited = 0
        results: Dict[str, dict] = {}
        transient = 0          # số lần lỗi tạm thời liên tiếp
        max_transient = 5      # vượt ngưỡng này mới chịu thua
        while waited <= timeout:
            try:
                resp = self.session.get(url, timeout=60)
                data = resp.json()
            except (requests.RequestException, ValueError) as e:
                transient += 1
                if transient > max_transient:
                    fail(f"Lỗi liên tục khi poll batch {batch_id}: {e}")
                log(f"   ! lỗi khi poll ({transient}/{max_transient}): {e} - thử lại...")
                time.sleep(interval)
                waited += interval
                continue

            code = data.get("code")
            ok_code = code is None or str(code) == "0"
            if resp.status_code != 200 or not ok_code:
                transient += 1
                if transient > max_transient:
                    fail(f"API trả lỗi liên tục khi poll (HTTP {resp.status_code}): {data}")
                log(f"   ! API lỗi tạm thời khi poll ({transient}/{max_transient}, "
                    f"HTTP {resp.status_code}) - thử lại...")
                time.sleep(interval)
                waited += interval
                continue
            transient = 0  # đã có phản hồi hợp lệ -> reset bộ đếm

            entries = data.get("data", {}).get("extract_result", []) or []
            done = 0
            for e in entries:
                # Lưu entry theo CẢ data_id lẫn file_name để khâu lấy kết quả không phụ thuộc
                # vào việc backend (proxy) có echo lại data_id hay không.
                for key in (e.get("data_id"), e.get("file_name")):
                    if key:
                        results[key] = e
                state = e.get("state")
                if state in ("done", "failed"):
                    done += 1

            states = ", ".join(
                f"{(e.get('data_id') or e.get('file_name'))}={e.get('state')}" for e in entries
            )
            log(f"   ... [{done}/{expected}] {states}")

            if entries and done >= len(entries) and len(entries) >= expected:
                return results

            time.sleep(interval)
            waited += interval

        fail(f"Hết thời gian chờ ({timeout}s) khi poll batch {batch_id}.")
        return results  # không bao giờ tới đây


# --------------------------------------------------------------------------- #
# Xử lý kết quả ZIP -> markdown + ảnh
# --------------------------------------------------------------------------- #
def download_file(url: str, dest: Path, retries: int = 3) -> None:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
            return
        except requests.RequestException as e:
            last_err = str(e)
            if attempt < retries:
                log(f"   ! tải thất bại (lần {attempt}/{retries}): {e} - thử lại...")
                time.sleep(2 * attempt)
    fail(f"Không tải được: {url} ({last_err})")


def extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        try:
            # Python 3.12+: lọc đường dẫn nguy hiểm (zip-slip / symlink) bằng filter "data".
            z.extractall(dest_dir, filter="data")
        except TypeError:
            # Python cũ hơn: extractall đã tự loại bỏ thành phần '..' từ 3.6.2.
            z.extractall(dest_dir)
    return dest_dir


def find_markdown(part_dir: Path) -> Optional[Path]:
    """Tìm file .md trong thư mục đã giải nén. Ưu tiên 'full.md'."""
    md_files = list(part_dir.rglob("*.md"))
    if not md_files:
        return None
    for m in md_files:
        if m.name.lower() == "full.md":
            return m
    # Nếu không có full.md, chọn file .md lớn nhất (thường là nội dung chính).
    return max(md_files, key=lambda p: p.stat().st_size)


def consolidate_markdown(
    md_path: Path,
    out_images_dir: Path,
    prefix: str,
) -> str:
    """Đọc markdown của 1 phần, copy ảnh sang out_images_dir (đổi tên theo prefix),
    viết lại đường dẫn ảnh trong markdown, trả về nội dung markdown đã sửa.
    """
    md_dir = md_path.parent
    text = md_path.read_text(encoding="utf-8", errors="replace")
    out_images_dir.mkdir(parents=True, exist_ok=True)

    # Theo dõi ảnh đã copy để: (1) không copy lại ảnh được tham chiếu nhiều lần,
    # (2) tránh trùng tên giữa hai ảnh KHÁC nhau trong cùng một phần.
    copied: Dict[str, str] = {}   # đường dẫn nguồn tuyệt đối -> tên file đích
    used_names: set = set()

    def is_remote(p: str) -> bool:
        return p.startswith(("http://", "https://", "data:"))

    def relocate(ref: str) -> str:
        ref_clean = ref.strip().strip('"').strip("'")
        if is_remote(ref_clean):
            return ref  # ảnh ngoài, giữ nguyên
        # Giải nghĩa đường dẫn tương đối so với vị trí file .md
        src = (md_dir / ref_clean).resolve()
        if not src.exists():
            # thử tìm theo tên file trong thư mục phần
            candidates = list(md_dir.rglob(Path(ref_clean).name))
            if candidates:
                src = candidates[0].resolve()
            else:
                log(f"   ! không tìm thấy ảnh: {ref_clean} (giữ nguyên link)")
                return ref
        key = str(src)
        if key in copied:
            return f"images/{copied[key]}"  # cùng một ảnh -> dùng lại tên đã gán
        # Sinh tên đích; thêm hậu tố _N nếu trùng với ảnh KHÁC trong cùng phần.
        new_name = f"{prefix}{src.name}"
        if new_name in used_names:
            n = 1
            while f"{prefix}{src.stem}_{n}{src.suffix}" in used_names:
                n += 1
            new_name = f"{prefix}{src.stem}_{n}{src.suffix}"
        used_names.add(new_name)
        copied[key] = new_name
        dst = out_images_dir / new_name
        if not dst.exists():
            shutil.copy2(src, dst)
        return f"images/{new_name}"

    def sub_img(m: re.Match) -> str:
        # group(1)=prefix, group(2)=đường dẫn ảnh, group(3)=hậu tố — dùng chung cho cả 2 regex.
        return f"{m.group(1)}{relocate(m.group(2))}{m.group(3)}"

    text = _IMG_MD.sub(sub_img, text)
    text = _IMG_HTML.sub(sub_img, text)
    return text


# --------------------------------------------------------------------------- #
# Lệnh: convert
# --------------------------------------------------------------------------- #
def cmd_convert(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        fail(f"Không thấy file đầu vào: {input_path}")
    if input_path.suffix.lower() != ".pdf":
        log(f"[CẢNH BÁO] '{input_path.name}' không có đuôi .pdf, vẫn thử xử lý...")

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir \
        else input_path.parent / f"{input_path.stem}_mineru"
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"

    if args.model == "MinerU-HTML":
        log("[CẢNH BÁO] model 'MinerU-HTML' dành cho ĐẦU VÀO HTML, không phải PDF. "
            "Tool này tách trang bằng pypdf (tối ưu cho PDF); kết quả có thể không như mong đợi.")

    api_key = args.api_key or os.environ.get("MINERU_API_KEY", "")
    base_url = args.base_url or os.environ.get("MINERU_BASE_URL", DEFAULT_BASE_URL)
    client = MinerUClient(api_key, base_url)

    # Thư mục tạm cho việc tách PDF và giải nén kết quả
    work_dir = Path(tempfile.mkdtemp(prefix="mineru_"))
    split_dir = work_dir / "splits"
    results_dir = work_dir / "results"

    try:
        # 1) Tách PDF (nếu cần)
        reader = PdfReader(str(input_path))
        total_pages = len(reader.pages)
        if total_pages <= args.pages_per_split:
            log(f"PDF có {total_pages} trang (<= {args.pages_per_split}) -> xử lý nguyên file.")
            parts = [input_path]
        else:
            log(f"PDF có {total_pages} trang -> tách theo {args.pages_per_split} trang/phần...")
            parts, _ = split_pdf(input_path, args.pages_per_split, split_dir)
            log(f"Đã tách thành {len(parts)} phần.")

        if len(parts) > 200:
            log(f"[CẢNH BÁO] Batch có {len(parts)} file — có thể vượt giới hạn số file/batch "
                "của MinerU. Cân nhắc tăng --pages-per-split để giảm số phần.")

        # 2) Xin upload URL (1 batch cho tất cả các phần)
        files_meta = [
            {"name": p.name, "data_id": f"part_{i + 1:03d}", "is_ocr": args.ocr}
            for i, p in enumerate(parts)
        ]
        log("Đang xin signed upload URL từ MinerU...")
        batch_id, file_urls = client.request_upload_urls(
            files_meta=files_meta,
            model_version=args.model,
            enable_formula=not args.no_formula,
            enable_table=not args.no_table,
            language=args.lang,
        )
        log(f"batch_id = {batch_id}")

        # 3) Upload từng phần
        for i, (part, url) in enumerate(zip(parts, file_urls), start=1):
            log(f"Upload phần {i}/{len(parts)}: {part.name}")
            client.upload_file(part, url)

        # 4) Poll kết quả
        log("Đang chờ MinerU xử lý...")
        results = client.poll_batch(
            batch_id, expected=len(parts), timeout=args.timeout, interval=args.poll_interval
        )

        # 5) Tải ZIP, giải nén, lấy markdown theo đúng thứ tự phần
        results_dir.mkdir(parents=True, exist_ok=True)
        part_markdowns: List[Tuple[int, str]] = []
        for i in range(1, len(parts) + 1):
            data_id = f"part_{i:03d}"
            # Ưu tiên khớp theo data_id; nếu backend không echo data_id thì khớp theo tên file đã upload.
            entry = results.get(data_id) or results.get(parts[i - 1].name)
            if entry is None:
                log(f"   ! thiếu kết quả cho {data_id} ({parts[i - 1].name}), bỏ qua.")
                continue
            if entry.get("state") != "done":
                log(f"   ! {data_id} state={entry.get('state')} err={entry.get('err_msg')} - bỏ qua.")
                continue
            zip_url = entry.get("full_zip_url")
            if not zip_url:
                log(f"   ! {data_id} không có full_zip_url, bỏ qua.")
                continue

            zip_path = results_dir / f"{data_id}.zip"
            log(f"Tải kết quả {data_id}...")
            download_file(zip_url, zip_path)
            part_extract = results_dir / data_id
            extract_zip(zip_path, part_extract)

            md_path = find_markdown(part_extract)
            if md_path is None:
                log(f"   ! không tìm thấy .md trong {data_id}, bỏ qua.")
                continue

            md_text = consolidate_markdown(md_path, images_dir, prefix=f"p{i:03d}_")
            part_markdowns.append((i, md_text))

        if not part_markdowns:
            fail("Không thu được markdown nào từ MinerU.")

        part_markdowns.sort(key=lambda x: x[0])

        # 6) Ghi ra file: ghép hoặc giữ riêng
        if args.merge:
            out_md = out_dir / f"{input_path.stem}.md"
            sep = "\n\n"
            pieces = []
            for i, txt in part_markdowns:
                if len(part_markdowns) > 1:
                    pieces.append(f"<!-- ===== Phần {i:03d} ===== -->\n{txt.rstrip()}")
                else:
                    pieces.append(txt.rstrip())
            out_md.write_text(sep.join(pieces) + "\n", encoding="utf-8")
            log(f"\n✅ Hoàn tất! File ghép: {out_md}")
        else:
            written = []
            for i, txt in part_markdowns:
                out_md = out_dir / f"{input_path.stem}_part_{i:03d}.md"
                out_md.write_text(txt.rstrip() + "\n", encoding="utf-8")
                written.append(out_md)
            log(f"\n✅ Hoàn tất! {len(written)} file markdown trong: {out_dir}")
            for w in written:
                log(f"   - {w.name}")

        if images_dir.exists() and any(images_dir.iterdir()):
            log(f"🖼  Ảnh nằm trong: {images_dir}")

    finally:
        if args.keep_temp:
            log(f"(Giữ lại thư mục tạm: {work_dir})")
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Lệnh: split
# --------------------------------------------------------------------------- #
def cmd_split(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        fail(f"Không thấy file đầu vào: {input_path}")
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir \
        else input_path.parent / f"{input_path.stem}_splits"
    parts, total = split_pdf(input_path, args.pages_per_split, out_dir)
    log(f"✅ Đã tách {total} trang thành {len(parts)} file ({args.pages_per_split} trang/phần):")
    for p in parts:
        log(f"   - {p}")


# --------------------------------------------------------------------------- #
# Lệnh: merge
# --------------------------------------------------------------------------- #
def cmd_merge(args: argparse.Namespace) -> None:
    inputs = [Path(p).expanduser().resolve() for p in args.inputs]
    for p in inputs:
        if not p.is_file():
            fail(f"Không thấy file: {p}")
    output = Path(args.output).expanduser().resolve()
    total = merge_pdf(inputs, output)
    log(f"✅ Đã ghép {len(inputs)} file ({total} trang) -> {output}")


# =========================================================================== #
# PHẦN AI: dịch + sửa trình bày + xóa nội dung trước mục lục (dùng OpenAI API)
# =========================================================================== #
class LLMClient:
    """Client gọi LLM theo chuẩn OpenAI (Chat Completions)."""

    def __init__(self, api_key: str, model: str,
                 base_url: str = "https://api.openai.com/v1", temperature: float = 0.5,
                 max_tokens: Optional[int] = None):
        if not api_key:
            fail("Chưa có OPENAI_API_KEY. Đặt trong .env hoặc dùng --openai-key.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens  # None = không gửi, để model tự quyết
        self.last_finish_reason: Optional[str] = None  # finish_reason của lượt chat() gần nhất
        self.session = requests.Session()
        self.session.headers.update(
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        )

    def chat(self, system: str, user: str, max_retries: int = 4) -> str:
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = self.session.post(url, json=body, timeout=300)
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    # Ghi lại finish_reason để bên gọi biết output có bị cắt cụt không.
                    # Nếu "length", chunk sẽ được chia nhỏ & gọi lại (không cache bản cụt).
                    self.last_finish_reason = choice.get("finish_reason")
                    return choice["message"]["content"]
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            except requests.RequestException as e:
                last_err = str(e)
            if attempt < max_retries:
                wait = 3 * attempt
                log(f"   ! LLM lỗi (lần {attempt}/{max_retries}): {last_err} - chờ {wait}s rồi thử lại...")
                time.sleep(wait)
        fail(f"Gọi LLM thất bại: {last_err}")
        return ""  # không tới đây


_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s")


def split_markdown_chunks(text: str, max_chars: int = 10000) -> List[str]:
    """Chia Markdown thành các chunk vừa giới hạn AI, KHÔNG cắt giữa:
    - khối code/mermaid (``` hoặc ~~~)
    - khối HTML <table>...</table> hoặc <details>...</details>
    Ưu tiên cắt tại ranh giới heading; nếu quá dài thì cắt tại dòng trống.
    """
    lines = text.split("\n")
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    in_fence = False
    fence_marker = ""
    html_depth = 0

    def can_break() -> bool:
        return (not in_fence) and html_depth <= 0

    for line in lines:
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
        elif in_fence and stripped.startswith(fence_marker):
            in_fence = False
            fence_marker = ""

        if not in_fence:
            low = line.lower()
            html_depth += low.count("<table") + low.count("<details")
            html_depth -= low.count("</table") + low.count("</details")
            if html_depth < 0:
                html_depth = 0

        is_heading = can_break() and bool(_HEADING_RE.match(line))
        if is_heading and cur_len >= max_chars and cur:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0

        cur.append(line)
        cur_len += len(line) + 1

        # Ép cắt khi chunk phình quá to (≈2x giới hạn) tại bất kỳ dòng nào có thể cắt
        # (ngoài code/HTML), kể cả khi không gặp heading/dòng trống — tránh tạo chunk
        # khổng lồ vốn rất dễ bị model cắt cụt (finish_reason=length).
        if can_break() and cur and cur_len >= max_chars * 2:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0

    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if c.strip()]


def strip_outer_fence(text: str) -> str:
    """Gỡ fence bao quanh TOÀN BỘ output nếu AI lỡ bọc (```markdown / ```md / ``` trơn).

    Với fence trơn (không gắn ngôn ngữ), chỉ gỡ khi nội dung bên trong rõ ràng là Markdown
    (có heading/ảnh/bảng) để tránh nuốt nhầm một chunk vốn là khối code hợp lệ.
    """
    t = text.strip()
    lines = t.split("\n")
    if len(lines) < 2 or lines[-1].strip() != "```":
        return text
    m = re.match(r"^```(\w*)\s*$", lines[0].strip())
    if not m:
        return text
    lang = m.group(1).lower()
    inner = "\n".join(lines[1:-1])
    if lang in ("markdown", "md"):
        return inner.strip("\n")
    if lang == "" and re.search(r"(?m)^\s{0,3}#{1,6}\s|!\[[^\]]*\]\(|^\s*\|.*\|\s*$", inner):
        return inner.strip("\n")
    return text


def _translate_system(lang_name: str) -> str:
    return (
        "You are a professional technical translator. Translate the user's Markdown into "
        + lang_name + ". Follow these rules strictly:\n"
        "- Output ONLY the translated Markdown — no explanations, no commentary, do NOT wrap the whole answer in a code fence.\n"
        "- Preserve ALL Markdown/HTML structure exactly: headings, lists, tables (including <table> HTML), <details>/<summary>, blockquotes, and line breaks.\n"
        "- DO NOT translate or alter: fenced code blocks (```), inline code (`), the contents of ```mermaid``` blocks, image links like ![](images/...), URLs, file paths, and HTML tags/attributes.\n"
        "- Keep programming identifiers and hardware/Verilog keywords unchanged (e.g., module, always, assign, reg32, mux32, SystemVerilog). Translate only the surrounding prose.\n"
        "- Keep figure/table labels with their numbers (e.g., 'Figure 2-2', 'Table 1-1'); you may translate the words 'Figure'/'Table' but keep the numbering.\n"
        "- Do not omit, summarize, or reorder any content."
    )


FIX_SYSTEM = (
    "You are a careful Markdown formatting fixer for documents extracted from PDF/OCR. "
    "Improve formatting WITHOUT changing meaning. Rules:\n"
    "- Output ONLY the corrected Markdown — no explanations, do NOT wrap the whole answer in a code fence.\n"
    "- Fix presentation problems only: misaligned/malformed tables, wrong or broken heading levels, stray/duplicated spaces, broken bullet/numbered lists, bad line breaks.\n"
    "- DO NOT translate. DO NOT change the wording of prose. DO NOT modify fenced code blocks (```), inline code, image links ![](...), URLs, or file paths.\n"
    "- ```mermaid``` blocks: if a diagram has obvious errors (self-loops like 'g2 --> g2', duplicate/undefined nodes, invalid syntax), fix it minimally. If it is irreparable or clearly nonsensical, REMOVE that ```mermaid``` block together with its wrapping <details>...</details>, but KEEP the associated image and caption.\n"
    "- Never delete textual content, captions, tables, or images."
)


CLEAN_SYSTEM = (
    "You are given the BEGINNING of a book that was converted to Markdown from a PDF. "
    "Identify where the front matter (cover, title page, copyright, dedication, foreword/preface, blank pages, etc.) ENDS and the Table of Contents BEGINS. "
    'Return a JSON object exactly like {"marker": "<verbatim text of the line where the Table of Contents starts>"}. '
    "The marker MUST be copied verbatim from a single line in the input (for example a heading line such as 'Table of Contents' or 'Contents'; if there is no such heading, use the first table-of-contents entry line). "
    "Choose the EARLIEST line that marks the start of the Table of Contents. Return ONLY the JSON object, nothing else."
)


def _parse_marker(res: str) -> str:
    res = strip_outer_fence(res).strip()
    try:
        obj = json.loads(res)
        return (obj.get("marker") or "").strip()
    except Exception:
        m = re.search(r'"marker"\s*:\s*"([^"]+)"', res)
        if m:
            return m.group(1).strip()
    return ""


def _find_marker_pos(text: str, marker: str) -> int:
    marker = (marker or "").strip()
    if not marker:
        return -1
    idx = text.find(marker)
    if idx != -1:
        return idx
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
    nmk = norm(marker)
    if not nmk:
        return -1
    offset = 0
    for line in text.split("\n"):
        if nmk in norm(line):
            return offset
        offset += len(line) + 1
    return -1


def ai_clean_before_toc(llm: "LLMClient", text: str,
                        head_chars: int = CLEAN_HEAD_CHARS) -> Tuple[str, Optional[str]]:
    """Dùng AI tìm điểm bắt đầu mục lục, cắt bỏ mọi thứ phía trước. Có fallback heuristic.

    head_chars: số ký tự đầu tài liệu gửi cho AI để dò mục lục (tăng nếu front matter dài).
    """
    head = text[:head_chars]
    res = llm.chat(CLEAN_SYSTEM, head)
    marker = _parse_marker(res)
    pos = _find_marker_pos(text, marker) if marker else -1
    if pos <= 0:
        hm = re.search(r"(?im)^\s{0,3}#{0,6}\s*(table of contents|contents|mục lục)\s*$", text)
        if hm:
            pos = hm.start()
            marker = "(heuristic) " + hm.group(0).strip()
    if pos <= 0:
        log("   ! Không xác định được vị trí mục lục — giữ nguyên file.")
        return text, None
    return text[pos:], marker


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def _safe_unlink(p: Optional[Path]) -> None:
    try:
        if p and Path(p).exists():
            Path(p).unlink()
    except OSError:
        pass


def _load_chunk_cache(path: Optional[Path]) -> Dict[str, str]:
    """Đọc checkpoint JSONL -> dict {hash_chunk: kết_quả}. Bỏ qua dòng hỏng (vd bị cắt khi đứt)."""
    cache: Dict[str, str] = {}
    if path and Path(path).exists():
        try:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    cache[obj["hash"]] = obj["result"]
                except (ValueError, KeyError):
                    continue
        except OSError:
            pass
    return cache


def _append_chunk_cache(path: Optional[Path], i: int, h: str, result: str) -> None:
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"i": i, "hash": h, "result": result}, ensure_ascii=False) + "\n")
        f.flush()


# Kích thước tối thiểu của một chunk trước khi ngừng chia nhỏ (chặn đệ quy vô hạn
# khi gặp khối code/bảng lớn không thể tách).
MIN_CHUNK_CHARS = 1200


def _chunk_key(salt: str, chunk: str) -> str:
    """Khóa cache của 1 chunk = hash(salt + nội dung).

    `salt` mã hóa NGỮ CẢNH (model + thao tác + ngôn ngữ đích) để khi đổi model hoặc
    --target-lang thì checkpoint cũ KHÔNG bị tái dùng nhầm cho ngữ cảnh khác.
    """
    return _sha1(salt + "\x00" + chunk)


def _run_chunk(llm: "LLMClient", system: str, chunk: str, max_chars: int,
               depth: int = 0) -> Tuple[str, bool]:
    """Gọi LLM cho 1 chunk. Nếu model cắt cụt (finish_reason=length), CHIA NHỎ chunk
    rồi gọi lại để không mất nội dung. Trả về (text, complete) — complete=False nghĩa là
    vẫn bị cắt cụt và KHÔNG nên cache (để lần chạy sau thử lại)."""
    res = strip_outer_fence(llm.chat(system, chunk)).rstrip()
    if llm.last_finish_reason != "length":
        return res, True

    # Bị cắt cụt -> thử chia nhỏ và làm lại (nếu còn chia được).
    smaller = max(max_chars // 2, MIN_CHUNK_CHARS)
    subs = split_markdown_chunks(chunk, smaller) if len(chunk) > MIN_CHUNK_CHARS else [chunk]
    if depth >= 4 or len(subs) <= 1:
        log("   ⚠ Output bị cắt cụt và không thể chia nhỏ thêm (khối code/bảng quá lớn?). "
            "Giữ phần thu được; cân nhắc giảm --max-chars rồi chạy lại.")
        return res, False

    log(f"   ↳ chunk bị cắt cụt → chia thành {len(subs)} phần nhỏ (~{smaller} ký tự) rồi làm lại.")
    parts: List[str] = []
    complete = True
    for s in subs:
        r, ok = _run_chunk(llm, system, s, smaller, depth + 1)
        parts.append(r)
        complete = complete and ok
    return "\n\n".join(parts), complete


def _process_in_chunks(llm: "LLMClient", text: str, system: str, max_chars: int,
                       label: str, checkpoint_path: Optional[Path] = None,
                       salt: str = "") -> str:
    chunks = split_markdown_chunks(text, max_chars)
    cache = _load_chunk_cache(checkpoint_path)
    keys = [_chunk_key(salt, c) for c in chunks]
    done0 = sum(1 for k in keys if k in cache)
    if checkpoint_path and done0:
        log(f"{label}: ▶ tiếp tục từ checkpoint — đã có {done0}/{len(chunks)} chunk, chỉ làm phần còn lại.")
    log(f"{label}: {len(chunks)} chunk (~{max_chars} ký tự/chunk) → cần gọi AI {len(chunks) - done0} lượt.")
    out: List[str] = []
    for i, (ch, h) in enumerate(zip(chunks, keys), 1):
        if h in cache:
            out.append(cache[h].rstrip())
            continue
        log(f"   - {label} chunk {i}/{len(chunks)} ({len(ch)} ký tự)")
        res, complete = _run_chunk(llm, system, ch, max_chars)
        if complete:
            # Chỉ cache khi chunk hoàn chỉnh -> bản cụt sẽ được làm lại ở lần chạy sau.
            _append_chunk_cache(checkpoint_path, i, h, res)
            cache[h] = res
        out.append(res)
    return "\n\n".join(out) + "\n"


def ai_fix_markdown(llm: "LLMClient", text: str, max_chars: int,
                    checkpoint_path: Optional[Path] = None) -> str:
    salt = f"fix|{llm.model}"
    return _process_in_chunks(llm, text, FIX_SYSTEM, max_chars, "Sửa", checkpoint_path, salt)


def ai_translate_markdown(llm: "LLMClient", text: str, lang_name: str, max_chars: int,
                          checkpoint_path: Optional[Path] = None) -> str:
    salt = f"translate|{lang_name}|{llm.model}"
    return _process_in_chunks(llm, text, _translate_system(lang_name), max_chars, "Dịch", checkpoint_path, salt)


def _resolve_max_tokens(cli_val: Optional[int]) -> Optional[int]:
    """Ưu tiên --max-tokens (CLI), rồi OPENAI_MAX_TOKENS (.env). Trả None nếu không đặt/không hợp lệ."""
    if cli_val is not None:
        return cli_val if cli_val > 0 else None
    env = os.environ.get("OPENAI_MAX_TOKENS", "").strip()
    if not env:
        return None
    try:
        v = int(env)
    except ValueError:
        log(f"[CẢNH BÁO] OPENAI_MAX_TOKENS không hợp lệ ({env!r}) — bỏ qua, để model tự quyết.")
        return None
    return v if v > 0 else None


def make_llm(args: argparse.Namespace) -> "LLMClient":
    key = getattr(args, "openai_key", None) or os.environ.get("OPENAI_API_KEY", "")
    model = getattr(args, "model", None) or os.environ.get("OPENAI_MODEL", "gpt-4o")
    base = getattr(args, "openai_base_url", None) or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    max_tokens = _resolve_max_tokens(getattr(args, "max_tokens", None))
    return LLMClient(key, model, base, max_tokens=max_tokens)


def _read_md(path_str: str) -> Tuple[Path, str]:
    p = Path(path_str).expanduser().resolve()
    if not p.is_file():
        fail(f"Không thấy file: {p}")
    return p, p.read_text(encoding="utf-8", errors="replace")


def _write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    log(f"✅ Đã ghi: {path}  ({len(text)} ký tự)")


# --------------------------------------------------------------------------- #
# Lệnh: clean / fix / translate / process
# --------------------------------------------------------------------------- #
def cmd_clean(args: argparse.Namespace) -> None:
    inp, text = _read_md(args.input)
    llm = make_llm(args)
    cleaned, marker = ai_clean_before_toc(llm, text, getattr(args, "head_chars", CLEAN_HEAD_CHARS))
    out = Path(args.output).expanduser().resolve() if args.output else inp.parent / f"{inp.stem}.cleaned.md"
    _write_md(out, cleaned)
    log(f"   Marker mục lục: {marker!r}  | đã cắt {len(text) - len(cleaned)} ký tự đầu.")


def _ckpt(out: Path, tag: str) -> Path:
    """Đường dẫn file checkpoint/cache (ẩn, cạnh file output)."""
    return out.parent / f".{out.name}.{tag}"


def cmd_fix(args: argparse.Namespace) -> None:
    inp, text = _read_md(args.input)
    out = Path(args.output).expanduser().resolve() if args.output else inp.parent / f"{inp.stem}.fixed.md"
    ckpt = _ckpt(out, "fix.jsonl")
    if getattr(args, "no_resume", False):
        _safe_unlink(ckpt)
    llm = make_llm(args)
    fixed = ai_fix_markdown(llm, text, args.max_chars, ckpt)
    _write_md(out, fixed)
    _safe_unlink(ckpt)  # hoàn tất -> dọn checkpoint


def cmd_translate(args: argparse.Namespace) -> None:
    inp, text = _read_md(args.input)
    out = Path(args.output).expanduser().resolve() if args.output else inp.parent / f"{inp.stem}.vi.md"
    ckpt = _ckpt(out, "translate.jsonl")
    if getattr(args, "no_resume", False):
        _safe_unlink(ckpt)
    llm = make_llm(args)
    translated = ai_translate_markdown(llm, text, args.target_lang, args.max_chars, ckpt)
    _write_md(out, translated)
    _safe_unlink(ckpt)


def cmd_process(args: argparse.Namespace) -> None:
    inp, text = _read_md(args.input)
    out = Path(args.output).expanduser().resolve() if args.output else inp.parent / f"{inp.stem}.processed.md"

    clean_cache = _ckpt(out, "clean.md")     # cache văn bản sau bước clean
    fix_cache = _ckpt(out, "fix.md")         # cache văn bản sau bước fix
    fix_ckpt = _ckpt(out, "fix.jsonl")       # checkpoint từng chunk của fix
    tr_ckpt = _ckpt(out, "translate.jsonl")  # checkpoint từng chunk của translate

    if getattr(args, "no_resume", False):
        for f in (clean_cache, fix_cache, fix_ckpt, tr_ckpt):
            _safe_unlink(f)

    llm = make_llm(args)

    # [1/3] clean — cache cả văn bản để các bước sau ổn định khi resume
    if not args.no_clean:
        if clean_cache.exists():
            text = clean_cache.read_text(encoding="utf-8")
            log("[1/3] ▶ (resume) dùng kết quả clean đã lưu.")
        else:
            text, marker = ai_clean_before_toc(llm, text, getattr(args, "head_chars", CLEAN_HEAD_CHARS))
            clean_cache.write_text(text, encoding="utf-8")
            log(f"[1/3] Đã xóa phần trước mục lục (marker: {marker!r}).")
    else:
        log("[1/3] Bỏ qua bước xóa trước mục lục.")

    # [2/3] fix — checkpoint từng chunk, xong thì cache cả văn bản
    if not args.no_fix:
        if fix_cache.exists():
            text = fix_cache.read_text(encoding="utf-8")
            log("[2/3] ▶ (resume) dùng kết quả fix đã lưu.")
        else:
            text = ai_fix_markdown(llm, text, args.max_chars, fix_ckpt)
            fix_cache.write_text(text, encoding="utf-8")
            _safe_unlink(fix_ckpt)
            log("[2/3] Đã sửa trình bày + chart.")
    else:
        log("[2/3] Bỏ qua bước sửa.")

    # [3/3] translate — checkpoint từng chunk
    if not args.no_translate:
        text = ai_translate_markdown(llm, text, args.target_lang, args.max_chars, tr_ckpt)
        log("[3/3] Đã dịch.")
    else:
        log("[3/3] Bỏ qua bước dịch.")

    _write_md(out, text)
    # hoàn tất toàn bộ -> dọn mọi file cache/checkpoint
    for f in (clean_cache, fix_cache, fix_ckpt, tr_ckpt):
        _safe_unlink(f)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Công cụ PDF -> Markdown dùng MinerU API (qua 302.AI), kèm tách/ghép PDF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # convert
    c = sub.add_parser("convert", help="Chuyển PDF -> Markdown (tách -> gọi API -> ghép/giữ riêng).")
    c.add_argument("input", help="Đường dẫn file PDF đầu vào.")
    c.add_argument("-o", "--output-dir", default=None,
                   help="Thư mục kết quả (mặc định: <tên>_mineru cạnh file gốc).")
    c.add_argument("--pages-per-split", type=int, default=100,
                   help="Số trang mỗi phần khi tách (nên <= giới hạn MinerU, tối đa 200).")
    merge_group = c.add_mutually_exclusive_group()
    merge_group.add_argument("--merge", dest="merge", action="store_true",
                             help="Ghép tất cả thành 1 file .md hoàn thiện (mặc định).")
    merge_group.add_argument("--no-merge", dest="merge", action="store_false",
                             help="Giữ riêng từng phần thành nhiều file .md.")
    c.set_defaults(merge=True)
    c.add_argument("--model", default="vlm", choices=["pipeline", "vlm", "MinerU-HTML"],
                   help="Model MinerU: pipeline (nhanh), vlm (chính xác), MinerU-HTML (file html).")
    c.add_argument("--lang", default="ch",
                   help="Ngôn ngữ tài liệu (vd: ch, en). Chỉ ảnh hưởng pipeline/vlm.")
    c.add_argument("--ocr", action="store_true", help="Bật OCR (cho PDF scan/ảnh).")
    c.add_argument("--no-formula", action="store_true", help="Tắt nhận diện công thức.")
    c.add_argument("--no-table", action="store_true", help="Tắt nhận diện bảng.")
    c.add_argument("--timeout", type=int, default=1800, help="Thời gian chờ tối đa (giây).")
    c.add_argument("--poll-interval", type=int, default=5, help="Chu kỳ poll kết quả (giây).")
    c.add_argument("--keep-temp", action="store_true", help="Giữ lại thư mục tạm để kiểm tra.")
    c.add_argument("--api-key", default=None, help="Ghi đè API key (mặc định lấy từ .env).")
    c.add_argument("--base-url", default=None, help=f"Ghi đè base URL (mặc định {DEFAULT_BASE_URL}).")
    c.set_defaults(func=cmd_convert)

    # split
    s = sub.add_parser("split", help="Chỉ tách 1 PDF thành nhiều file nhỏ theo số trang.")
    s.add_argument("input", help="Đường dẫn file PDF đầu vào.")
    s.add_argument("-o", "--output-dir", default=None,
                   help="Thư mục chứa các phần (mặc định: <tên>_splits).")
    s.add_argument("--pages-per-split", type=int, default=100, help="Số trang mỗi phần.")
    s.set_defaults(func=cmd_split)

    # merge
    m = sub.add_parser("merge", help="Chỉ ghép nhiều file PDF thành 1 file.")
    m.add_argument("inputs", nargs="+", help="Danh sách file PDF (theo thứ tự ghép).")
    m.add_argument("-o", "--output", required=True, help="File PDF đầu ra.")
    m.set_defaults(func=cmd_merge)

    # ---- Các lệnh AI (dùng OpenAI API) ----
    def add_llm_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("input", help="File .md đầu vào.")
        sp.add_argument("-o", "--output", default=None,
                        help="File .md đầu ra (mặc định tạo tên mới cạnh file gốc, cùng thư mục để giữ link images/).")
        sp.add_argument("--model", default=None,
                        help="Model LLM (mặc định lấy OPENAI_MODEL hoặc 'gpt-4o').")
        sp.add_argument("--max-chars", type=int, default=10000,
                        help="Kích thước mỗi chunk gửi cho AI (ký tự). Lớn hơn = ít lượt gọi hơn nhưng rủi ro cắt nội dung.")
        sp.add_argument("--max-tokens", type=int, default=None,
                        help="Giới hạn token OUTPUT mỗi lượt gọi LLM (ghi đè OPENAI_MAX_TOKENS). "
                             "Bỏ trống = để model tự quyết.")
        sp.add_argument("--openai-key", default=None, help="Ghi đè OPENAI_API_KEY.")
        sp.add_argument("--openai-base-url", default=None,
                        help="Ghi đè base URL (mặc định https://api.openai.com/v1).")
        sp.add_argument("--no-resume", action="store_true",
                        help="Bỏ qua checkpoint cũ, xóa tiến độ và chạy lại từ đầu.")

    cl = sub.add_parser("clean", help="AI xóa toàn bộ nội dung trước phần mục lục.")
    add_llm_args(cl)
    cl.add_argument("--head-chars", type=int, default=CLEAN_HEAD_CHARS,
                    help="Số ký tự đầu tài liệu gửi cho AI để dò mục lục (tăng nếu front matter dài).")
    cl.set_defaults(func=cmd_clean)

    fx = sub.add_parser("fix", help="AI sửa trình bày + dọn/sửa chart mermaid lỗi (giữ nguyên ảnh/code/text).")
    add_llm_args(fx)
    fx.set_defaults(func=cmd_fix)

    tr = sub.add_parser("translate", help="AI dịch Markdown (mặc định sang tiếng Việt), giữ nguyên code/ảnh/thuật ngữ.")
    add_llm_args(tr)
    tr.add_argument("--target-lang", default="Vietnamese", help="Ngôn ngữ đích (mặc định Vietnamese).")
    tr.set_defaults(func=cmd_translate)

    pr = sub.add_parser("process", help="Chuỗi đầy đủ: clean -> fix -> translate (bật/tắt từng bước).")
    add_llm_args(pr)
    pr.add_argument("--target-lang", default="Vietnamese", help="Ngôn ngữ đích cho bước dịch (mặc định Vietnamese).")
    pr.add_argument("--head-chars", type=int, default=CLEAN_HEAD_CHARS,
                    help="Số ký tự đầu tài liệu gửi cho AI để dò mục lục (tăng nếu front matter dài).")
    pr.add_argument("--no-clean", action="store_true", help="Bỏ bước xóa nội dung trước mục lục.")
    pr.add_argument("--no-fix", action="store_true", help="Bỏ bước AI sửa trình bày/chart.")
    pr.add_argument("--no-translate", action="store_true", help="Bỏ bước dịch.")
    pr.set_defaults(func=cmd_process)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command in ("convert", "split") and args.pages_per_split < 1:
        fail("--pages-per-split phải >= 1.")
    if args.command == "convert" and args.pages_per_split > 200:
        log("[CẢNH BÁO] MinerU giới hạn ~200 trang/file. Khuyến nghị --pages-per-split <= 200.")
    args.func(args)


if __name__ == "__main__":
    main()
