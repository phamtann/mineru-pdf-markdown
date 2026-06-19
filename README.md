# MinerU PDF → Markdown Tool

Công cụ dòng lệnh (CLI) chuyển **PDF → Markdown** dùng **MinerU API** (qua **302.AI**),
kèm khả năng **tách** một PDF lớn thành nhiều phần nhỏ theo số trang và **ghép** lại.

> File chính: `mineru_tool.py` · Chạy được trên **Windows / macOS / Linux** · Python 3.9+

---

## Mục lục
1. [Tính năng](#1-tính-năng)
2. [Cách hoạt động](#2-cách-hoạt-động)
3. [Yêu cầu hệ thống](#3-yêu-cầu-hệ-thống)
4. [Cài đặt (Windows chi tiết)](#4-cài-đặt-windows-chi-tiết)
5. [Lấy API key 302.AI](#5-lấy-api-key-302ai)
6. [Cấu hình `.env`](#6-cấu-hình-env)
7. [Sử dụng](#7-sử-dụng)
   - [Lệnh `convert`](#71-lệnh-convert--pdf--markdown)
   - [Lệnh `split`](#72-lệnh-split--chỉ-tách-pdf)
   - [Lệnh `merge`](#73-lệnh-merge--chỉ-ghép-pdf)
8. [Bảng tham số đầy đủ](#8-bảng-tham-số-đầy-đủ-convert)
9. [Cấu trúc thư mục kết quả](#9-cấu-trúc-thư-mục-kết-quả)
10. [Giới hạn của MinerU](#10-giới-hạn-của-mineru)
11. [Xử lý lỗi thường gặp](#11-xử-lý-lỗi-thường-gặp)
12. [Câu hỏi thường gặp (FAQ)](#12-câu-hỏi-thường-gặp-faq)
13. [Mẹo & lưu ý](#13-mẹo--lưu-ý)

---

## 1. Tính năng

- **`convert`**: PDF → Markdown. Tự động:
  - Tách PDF theo số trang quy định (để vừa giới hạn của MinerU).
  - Gửi từng phần lên MinerU, chờ xử lý, tải kết quả.
  - **Gộp ảnh** của tất cả các phần vào một thư mục `images/` và **viết lại đường dẫn** trong file `.md`.
  - **Ghép** thành 1 file `.md` hoàn thiện **HOẶC** giữ riêng từng phần (`--no-merge`).
- **`split`**: chỉ tách 1 PDF thành nhiều file nhỏ theo số trang.
- **`merge`**: chỉ ghép nhiều file PDF thành 1 file (theo đúng thứ tự).

---

## 2. Cách hoạt động

Lệnh `convert` thực hiện theo các bước (theo đúng tài liệu API MinerU – luồng *file upload*):

```
PDF gốc
  │  ① Tách theo --pages-per-split (pypdf)
  ▼
part_001.pdf, part_002.pdf, ...
  │  ② POST /file-urls/batch  →  nhận batch_id + signed upload URL
  │  ③ PUT từng part lên signed URL (không set Content-Type/Authorization)
  │  ④ GET /extract-results/batch/{batch_id}  → poll tới khi state = done
  ▼
ZIP kết quả mỗi phần (markdown + images + json)
  │  ⑤ Giải nén, lấy .md, copy ảnh vào images/ + viết lại link
  ▼
  ⑥ Ghép theo thứ tự → 1 file .md   (hoặc giữ riêng từng .md nếu --no-merge)
```

---

## 3. Yêu cầu hệ thống

- **Python 3.9 trở lên**.
- Thư viện Python:
  - `requests` – gọi HTTP API
  - `pypdf` – tách/ghép PDF
  - `python-dotenv` – đọc file `.env`
- Một **API key 302.AI** (xem [mục 5](#5-lấy-api-key-302ai)).
- Kết nối Internet.

---

## 4. Cài đặt (Windows chi tiết)

### 4.1. Cài Python
Tải tại <https://www.python.org/downloads/windows/>. Khi cài, **tích chọn “Add Python to PATH”**.

Kiểm tra:
```powershell
python --version
```

### 4.2. Lấy mã nguồn
Đặt 3 file vào cùng một thư mục, ví dụ `C:\tools\mineru\`:
```
mineru_tool.py
requirements.txt
.env            (tạo từ .env.example)
```

### 4.3. (Khuyến nghị) Tạo môi trường ảo
```powershell
cd C:\tools\mineru
python -m venv .venv
.\.venv\Scripts\activate
```
> Mỗi lần mở terminal mới, chạy lại `.\.venv\Scripts\activate` để kích hoạt venv.

### 4.4. Cài thư viện
```powershell
pip install -r requirements.txt
```

### 4.5. Kiểm tra cài đặt
```powershell
python mineru_tool.py --help
python mineru_tool.py convert --help
```

---

## 5. Lấy API key 302.AI

1. Đăng ký / đăng nhập tại <https://302.ai>.
2. Vào **Console → API Keys** (Quản lý API Key).
3. Tạo key mới, sao chép chuỗi dạng `sk-xxxxxxxx...`.
4. Nạp tiền hoặc dùng quota miễn phí (302.AI tính **pay-as-you-go**).

> **Ghi chú:** Bạn KHÔNG cần xin token của MinerU.net. Dùng thẳng key của 302.AI.

---

## 6. Cấu hình `.env`

Tạo file tên `.env` (không có phần mở rộng) trong thư mục chứa tool, nội dung:

```dotenv
# API key lấy từ https://302.ai
MINERU_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx

# Base URL (mặc định dùng 302.AI). Có thể đổi sang MinerU.net gốc nếu cần:
#   https://mineru.net/api/v4
MINERU_BASE_URL=https://api.302.ai/mineru/api/v4
```

> Có thể bỏ qua `.env` và truyền trực tiếp `--api-key` / `--base-url` khi chạy lệnh,
> nhưng dùng `.env` an toàn hơn (không lộ key trong lịch sử lệnh).

> ⚠️ **Bảo mật:** **KHÔNG** commit/chia sẻ file `.env` (chứa API key thật). Dự án đã kèm
> `.gitignore` để loại trừ `.env`, `.venv/` và các file checkpoint `.*.jsonl`. Nếu key từng
> bị lộ (gửi kèm thư mục, đẩy lên git…), hãy **thu hồi và tạo key mới** ngay.

---

## 7. Sử dụng

Cú pháp tổng quát:
```powershell
python mineru_tool.py <lệnh> [tham số...]
```
Ba lệnh: `convert`, `split`, `merge`.

### 7.1. Lệnh `convert` – PDF → Markdown

**Cơ bản** (mặc định: ghép thành 1 file `.md`, model `vlm`, 100 trang/phần):
```powershell
python mineru_tool.py convert "C:\tai_lieu\bao_cao.pdf"
```

**Giữ riêng từng phần** (không ghép):
```powershell
python mineru_tool.py convert "bao_cao.pdf" --no-merge
```

**Chỉ định thư mục kết quả, số trang mỗi phần, model, OCR:**
```powershell
python mineru_tool.py convert "bao_cao.pdf" `
  -o "C:\ket_qua\bao_cao_md" `
  --pages-per-split 100 `
  --model vlm `
  --ocr `
  --lang ch
```
> Trong PowerShell, dấu `` ` `` (backtick) để xuống dòng. Nếu dùng `cmd.exe`, viết lệnh trên một dòng hoặc dùng `^`.

**Tài liệu scan / nhiều công thức / nhiều bảng:**
```powershell
python mineru_tool.py convert "scan.pdf" --model vlm --ocr
```

**Tắt nhận diện công thức/bảng để chạy nhanh hơn:**
```powershell
python mineru_tool.py convert "vanban.pdf" --no-formula --no-table
```

### 7.2. Lệnh `split` – chỉ tách PDF

```powershell
python mineru_tool.py split "bao_cao.pdf" --pages-per-split 50 -o "phan_tach"
```
Kết quả: `phan_tach\bao_cao_part_001.pdf`, `..._part_002.pdf`, …

### 7.3. Lệnh `merge` – chỉ ghép PDF

```powershell
python mineru_tool.py merge part_001.pdf part_002.pdf part_003.pdf -o "full.pdf"
```
Các file được ghép theo **đúng thứ tự** bạn liệt kê.

---

## 7B. Các lệnh AI: `clean` · `fix` · `translate` · `process`

> Các lệnh này chạy trên **file `.md` đã có** (kết quả của `convert`) và dùng **OpenAI API**.
> Cần khai báo `OPENAI_API_KEY` (và tùy chọn `OPENAI_MODEL` mặc định `gpt-4o`, `OPENAI_MAX_TOKENS`) trong `.env`.
> **Quan trọng:** xuất file ra **cùng thư mục** với file gốc để link `images/...` vẫn hoạt động.

### Nguyên tắc an toàn của các lệnh AI
- **Giữ nguyên**: code block (```), inline code, **link ảnh** `![](images/...)`, URL, thuật ngữ kỹ thuật.
- Văn bản được xử lý theo **từng chunk** (chia nhỏ tự động, không cắt giữa code/mermaid/bảng).
- ⚠️ Tài liệu lớn (vài trăm KB→MB) sẽ tốn **nhiều token** và chạy lâu (nhiều lượt gọi API).

### `clean` — xóa nội dung trước mục lục
AI tự tìm điểm bắt đầu **Table of Contents / Mục lục** rồi cắt bỏ bìa, trang bản quyền, lời nói đầu…
```powershell
python mineru_tool.py clean "RTL Modeling with SystemVerilog.md"
# -> RTL Modeling with SystemVerilog.cleaned.md
```

### `fix` — AI sửa trình bày + chart mermaid lỗi
Sửa bảng lệch, heading sai, khoảng trắng; **sửa hoặc xóa** block `mermaid` bị lỗi (giữ ảnh gốc).
Không dịch, không đổi text/code/link ảnh.
```powershell
python mineru_tool.py fix "RTL Modeling with SystemVerilog.md"
# -> RTL Modeling with SystemVerilog.fixed.md
```

### `translate` — dịch sang tiếng Việt
Dịch phần văn xuôi sang tiếng Việt, **giữ nguyên** code/ảnh/thuật ngữ và đánh số Figure/Table.
```powershell
python mineru_tool.py translate "RTL Modeling with SystemVerilog.md"
# -> RTL Modeling with SystemVerilog.vi.md

# Dịch sang ngôn ngữ khác:
python mineru_tool.py translate "input.md" --target-lang Japanese
```

### `process` — chạy cả chuỗi clean → fix → translate
```powershell
python mineru_tool.py process "RTL Modeling with SystemVerilog.md"
# -> RTL Modeling with SystemVerilog.processed.md  (đã cắt đầu + sửa + dịch)

# Bỏ bớt bước nếu muốn:
python mineru_tool.py process "input.md" --no-clean          # chỉ fix + translate
python mineru_tool.py process "input.md" --no-translate      # chỉ clean + fix
```

### Tham số chung của lệnh AI
| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `input` *(bắt buộc)* | – | File `.md` đầu vào. |
| `-o`, `--output` | tên mới cạnh file gốc | File `.md` đầu ra. |
| `--model` | `OPENAI_MODEL` / `gpt-4o` | Model LLM. |
| `--max-chars` | `10000` | Kích thước mỗi chunk (ký tự). Lớn hơn = ít lượt gọi hơn. Nếu một chunk bị model **cắt cụt** (`finish_reason=length`), tool **tự chia nhỏ chunk đó rồi gọi lại** để không mất nội dung — bạn chỉ cần giảm trị này khi thấy cảnh báo "không thể chia nhỏ thêm" (khối code/bảng quá lớn). |
| `--max-tokens` | `OPENAI_MAX_TOKENS` / *(trống)* | Giới hạn token **output** mỗi lượt gọi LLM. Bỏ trống = để model tự quyết (khuyến nghị). Đặt số nếu muốn ép giới hạn; **quá nhỏ sẽ cắt cụt output**. Có thể đặt cố định trong `.env` (`OPENAI_MAX_TOKENS=`) cho dễ chỉnh. |
| `--head-chars` | `12000` | (chỉ `clean`/`process`) số ký tự đầu tài liệu gửi cho AI để dò điểm bắt đầu Mục lục. Tăng nếu phần đầu sách (bìa, lời nói đầu…) dài hơn mức này. |
| `--target-lang` | `Vietnamese` | (chỉ `translate`/`process`) ngôn ngữ đích. |
| `--openai-key` | từ `.env` | Ghi đè `OPENAI_API_KEY`. |
| `--openai-base-url` | `https://api.openai.com/v1` | Ghi đè endpoint. |
| `--no-resume` | *(tắt)* | Xóa checkpoint cũ và chạy lại từ đầu. |

### Checkpoint & Resume (chống mất tiến độ)
`fix`, `translate`, `process` tự **lưu tiến độ từng chunk** vào file checkpoint ẩn cạnh file output
(vd `.RTL....vi.md.translate.jsonl`). Nhờ vậy:
- **Đứt giữa chừng** (Ctrl+C, lỗi mạng, mất điện) → chạy lại lệnh y hệt sẽ **bỏ qua các chunk đã xong**,
  chỉ làm phần còn lại → **không tốn lại token**.
- **File `.md` gốc không bao giờ bị sửa**; file output chỉ ghi 1 lần ở cuối.
- Chạy **hoàn tất** xong, các file checkpoint được **tự xóa**.
- Với `process`, mỗi bước (clean/fix/translate) được cache riêng nên resume nối tiếp đúng chỗ.

> Lưu ý: checkpoint được khóa theo **nội dung input + `--max-chars` + model + ngôn ngữ đích**.
> Nhờ vậy khi bạn **đổi `--model` hoặc `--target-lang`**, tool sẽ **không tái dùng nhầm** kết quả cũ
> (tự chạy lại từ đầu cho ngữ cảnh mới). Muốn làm mới hoàn toàn thì thêm `--no-resume`
> (hoặc xóa các file `.*.jsonl` / `.*.md` ẩn cạnh output).
>
> Ngoài ra, một chunk bị **cắt cụt** sẽ **không được lưu checkpoint** — lần chạy sau sẽ làm lại
> chunk đó (không bao giờ "đóng băng" nội dung thiếu).

```powershell
# Lần đầu chạy, lỡ bị đứt ở chunk 60/90...
python ...\mineru_tool.py translate "RTL Modeling with SystemVerilog.md" --max-chars 20000
# ...chạy lại đúng lệnh đó -> tiếp tục từ chunk 61, không dịch lại 60 chunk đầu
python ...\mineru_tool.py translate "RTL Modeling with SystemVerilog.md" --max-chars 20000
```

### Quy trình khuyến nghị cho cuốn sách của bạn
```powershell
# 1) Convert PDF -> MD (đã làm)
python mineru_tool.py convert "RTL Modeling with SystemVerilog.pdf" -o "D:\MinerU\RTL Modeling with SystemVerilog" --pages-per-split 200 --model vlm

# 2) Xóa phần đầu trước mục lục, sửa trình bày, rồi dịch — một phát:
cd "D:\MinerU\RTL Modeling with SystemVerilog"
python <đường_dẫn>\mineru_tool.py process "RTL Modeling with SystemVerilog.md"
```

---

## 8. Bảng tham số đầy đủ (`convert`)

| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `input` *(bắt buộc)* | – | Đường dẫn file PDF đầu vào. |
| `-o`, `--output-dir` | `<tên>_mineru` | Thư mục chứa kết quả. |
| `--pages-per-split` | `100` | Số trang mỗi phần khi tách. Nên ≤ 200 (giới hạn MinerU). |
| `--merge` | *(bật)* | Ghép tất cả thành 1 file `.md`. |
| `--no-merge` | – | Giữ riêng từng phần thành nhiều file `.md`. |
| `--model` | `vlm` | `pipeline` (nhanh) · `vlm` (chính xác) · `MinerU-HTML` (file HTML). |
| `--lang` | `ch` | Ngôn ngữ tài liệu (vd `ch`, `en`). Chỉ ảnh hưởng `pipeline`/`vlm`. |
| `--ocr` | *(tắt)* | Bật OCR cho PDF scan/ảnh. |
| `--no-formula` | *(tắt)* | Tắt nhận diện công thức toán. |
| `--no-table` | *(tắt)* | Tắt nhận diện bảng. |
| `--timeout` | `1800` | Thời gian chờ tối đa (giây) khi poll kết quả. |
| `--poll-interval` | `5` | Chu kỳ hỏi trạng thái (giây). |
| `--keep-temp` | *(tắt)* | Giữ lại thư mục tạm để kiểm tra/debug. |
| `--api-key` | từ `.env` | Ghi đè API key. |
| `--base-url` | từ `.env` | Ghi đè base URL API. |

> **`pipeline` vs `vlm`:** `pipeline` nhanh, hợp văn bản đơn giản; `vlm` chính xác hơn
> với bố cục phức tạp, bảng, công thức. Cờ `--ocr` (per-file `is_ocr`) chủ yếu có ý nghĩa
> với `pipeline`; model `vlm` thường tự xử lý OCR.
>
> **`MinerU-HTML`** là `model_version` dành cho **đầu vào HTML**, không phải PDF — khi dùng
> nó các cờ `--ocr/--no-formula/--no-table/--lang` gần như không tác dụng. Tool này tách trang
> bằng `pypdf` nên tối ưu cho PDF; với HTML hãy chuyển sang PDF trước hoặc dùng đúng nguồn HTML.

---

## 9. Cấu trúc thư mục kết quả

**Khi ghép (`--merge`, mặc định):**
```
bao_cao_mineru/
├── bao_cao.md          ← file Markdown hoàn thiện
└── images/
    ├── p001_xxx.jpg
    ├── p002_yyy.png
    └── ...
```

**Khi giữ riêng (`--no-merge`):**
```
bao_cao_mineru/
├── bao_cao_part_001.md
├── bao_cao_part_002.md
├── ...
└── images/             ← ảnh dùng chung, đặt tiền tố pNNN_ tránh trùng
```

> Ảnh được đổi tên theo tiền tố `pNNN_` (NNN = số thứ tự phần) để không bị trùng khi gộp.
> Đường dẫn ảnh trong `.md` đã được sửa thành `images/pNNN_<tên>`.

---

## 10. Giới hạn của MinerU

| Hạng mục | Giá trị |
|----------|---------|
| Kích thước file tối đa | 200 MB / phần |
| Số trang tối đa | ~200–600 trang / phần (đặt `--pages-per-split` ≤ 200 cho an toàn) |
| Định dạng hỗ trợ | PDF, ảnh (png/jpg/jpeg/...), Doc/Docx, Ppt/Pptx, HTML |
| Quota | Tùy gói 302.AI (pay-as-you-go / quota miễn phí giới hạn ngày) |

> **Lưu ý URL nước ngoài:** Nếu nguồn file là URL GitHub/AWS có thể bị timeout. Tool này
> upload trực tiếp file local nên không gặp vấn đề này.

---

## 11. Xử lý lỗi thường gặp

### ❗ Lỗi ở bước "xin signed upload URL" (`file-urls/batch`)
Trang sản phẩm 302.AI chỉ ghi rõ endpoint `/extract/task` (theo URL). Tool dùng luồng
upload file `/file-urls/batch` (luồng chuẩn MinerU). **Nếu 302.AI chưa proxy endpoint này**,
bạn sẽ thấy lỗi `API trả lỗi` hoặc `404`. Cách xử lý:
1. **Đổi sang MinerU.net gốc** trong `.env`:
   ```dotenv
   MINERU_BASE_URL=https://mineru.net/api/v4
   MINERU_API_KEY=<token MinerU.net>
   ```
   (luồng upload chắc chắn được hỗ trợ ở MinerU.net).
2. Hoặc liên hệ để tool dùng `/extract/task` theo URL công khai (cần tự host file PDF).

### `Chưa có API key`
Chưa đặt `MINERU_API_KEY` trong `.env`, hoặc chưa truyền `--api-key`. Kiểm tra file `.env`
nằm đúng thư mục đang chạy lệnh.

### `Thiếu package 'pypdf'` / `'requests'`
Chưa cài thư viện. Chạy `pip install -r requirements.txt` (nhớ kích hoạt venv nếu dùng).

### `Hết thời gian chờ ... khi poll batch`
Tài liệu lớn xử lý lâu. Tăng `--timeout` (vd `--timeout 3600`).

### `state=failed`
MinerU xử lý phần đó lỗi (file hỏng, mật khẩu, định dạng lạ). Xem `err_msg` in ra,
thử bật/tắt `--ocr`, hoặc giảm `--pages-per-split`.

### Lỗi mã hóa khi mở file `.md` trên Windows
File luôn được ghi **UTF-8**. Mở bằng VS Code / Notepad++ và chọn encoding UTF-8 nếu cần.

### Tài liệu có mật khẩu
`pypdf` không tách được PDF mã hóa. Hãy gỡ mật khẩu trước khi xử lý.

---

## 12. Câu hỏi thường gặp (FAQ)

**Q: Tôi có bắt buộc phải tách file không?**
A: Không. Nếu PDF có số trang ≤ `--pages-per-split`, tool xử lý nguyên file (không tách).

**Q: Ảnh trong Markdown có hiển thị được không?**
A: Có. Ảnh được gộp vào `images/` và link đã được sửa tương đối, chỉ cần giữ file `.md`
cùng thư mục `images/`.

**Q: Tôi muốn vừa có file ghép, vừa có từng phần?**
A: Chạy 2 lần: một lần mặc định (`--merge`), một lần `--no-merge` với `-o` khác nhau.

**Q: Dùng được cho file Word/PPT không?**
A: MinerU hỗ trợ Doc/Docx/Ppt/Pptx, nhưng tool này tách trang bằng `pypdf` nên tối ưu cho
**PDF**. Với Office, hãy chuyển sang PDF trước.

**Q: Chi phí thế nào?**
A: Theo bảng giá 302.AI (pay-as-you-go, có gói/quota miễn phí giới hạn). Kiểm tra trong console.

---

## 13. Mẹo & lưu ý

- **Chọn `--pages-per-split` hợp lý:** phần càng nhỏ → nhiều request hơn nhưng an toàn quota
  và dễ thử lại khi lỗi. 50–150 trang/phần thường ổn.
- **`--keep-temp`** hữu ích khi debug: giữ lại PDF đã tách và ZIP kết quả gốc.
- **Tài liệu scan** nhớ thêm `--ocr`.
- **Tài liệu tiếng Anh:** đặt `--lang en` cho kết quả tốt hơn (mặc định `ch`).
- **Tự động hóa:** vì là CLI, có thể gọi từ script `.bat`/PowerShell để xử lý hàng loạt.

---

## Phụ lục: tham chiếu API MinerU đã dùng

| Bước | Method & Endpoint | Mô tả |
|------|-------------------|-------|
| Xin upload URL | `POST {BASE}/file-urls/batch` | Trả `batch_id` + danh sách `file_urls` |
| Upload file | `PUT <signed_url>` | Body = nội dung file; **không** set `Content-Type`/`Authorization` |
| Poll kết quả | `GET {BASE}/extract-results/batch/{batch_id}` | Trả `state` & `full_zip_url` mỗi file |

Trong đó `{BASE}` = `https://api.302.ai/mineru/api/v4` (mặc định) hoặc `https://mineru.net/api/v4`.

Header xác thực: `Authorization: Bearer <API_KEY>`.
