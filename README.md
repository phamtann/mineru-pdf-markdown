# MinerU PDF → Markdown → Obsidian Textbook → Offline MathML HTML

Hệ thống CLI end-to-end (v2.0) chuyển đổi **nguyên cuốn sách giáo khoa / tài liệu kỹ thuật PDF** thành bộ ghi chú **Obsidian (`textbook-layout.css`)** và **thư viện trình đọc HTML 100% MathML ngoại tuyến** theo **kiến trúc 3 tầng tối ưu chi phí & chất lượng**:

1. **Tầng 1 — Tách chương thông minh & GPU Serverless Modal L4 / Google Colab (`book` + `modal` / `colab`)**:
   - Tự động phát hiện mục lục chương vượt qua mọi bẫy PDF thực tế (bẫy 1-page stub `9`/`e9`, `Appendix A`/`eA`, lồng mục lục L1 dưới `Part`, mục lục giả 1-trang-1-bookmark, hoặc PDF không có bookmark) → sinh `book_manifest.json`.
   - **Modal Serverless L4 (Khuyến nghị — nhanh & song song):** chạy **MinerU 4.4+ song song tối đa 4 container L4** (`mineru-md modal run` / `mineru-md book run --backend modal --tier standard --modal-max-parallel 4`), dùng `@app.function` (KHÔNG Sandbox, KHÔNG `region=`), cache model trên `modal.Volume`, tự tắt về 0 sau 90s idle, tận dụng **$30/tháng tín dụng Starter miễn phí**, marker `.done` tương thích chéo với Colab.
   - **Google Colab GPU (Dự phòng / thay thế):** chạy **MinerU 4.4+ trên GPU L4** (tự retry mỗi 60s khi gặp HTTP 503 hoặc `--fallback-gpu A100`) qua `google-colab-cli`, tái sử dụng 1 VM cho toàn bộ chương và luôn tự động `colab stop` trong khối `finally`.
2. **Tầng 2 — Dịch thuật kỹ thuật mô-đun (Mặc định Antigravity Hydrogen `$0` phí API | Dự phòng LLM API đa luồng)**:
   - **Chế độ Antigravity gốc (Mặc định — `$0` phí API):** dùng **Model Registry mô-đun** (`mineru-md models list|show`, mặc định **Gemini 4 Hydrogen** `gemini-4-hydrogen-medium`, đổi sang bất kỳ model mới nhanh/mạnh nào sau này chỉ bằng 1 dòng trong `mineru-md.toml` hoặc `.env`, **0 sửa code/skill**). Tích hợp cầu nối **`mineru-md translate-agent prepare|validate|merge`** chia lát cắt `<= 60,000` ký tự nguồn (~1–3 chunk/worker 0%-context) để luôn an toàn tuyệt đối dưới giới hạn **512k context** của Antigravity, giữ nguyên thuật ngữ 3 tầng (`digital | vlsi | cs | general`, `PROMPT_VERSION v2.1`).
   - **Chế độ API độc lập (Dự phòng CLI):** hỗ trợ `deepseek`, `gemini`, `gemini-lite`, `qwen`, `glm`, `custom`, và đăng ký thêm bất kỳ provider OpenAI-compatible mới nào ngay trong `mineru-md.toml` (`[models.providers.<name>]`) không cần sửa code; dự toán `--dry-run` tiếng Việt đã hiệu chuẩn theo thực tế.
3. **Tầng 3 — Antigravity Skill + Kiểm định độc lập (`textbook-polish-html`, `polish`, `verify-md`, `build-html`, `verify-html`, `book publish`)**:
   - Chuẩn hóa tất định (YAML frontmatter, 1 H1 duy nhất, bảng GFM tự căn giữa cột số/chân trị + kẻ dọc sắc nét, lưới ảnh `.fig-row` / `.fig-group-grid` / `.fig-group-grid-4`, tách & định danh code song ngữ `SystemVerilog`/`VHDL` và `C`/`RISC-V` thành bố cục 2 cột `.code-pair` kèm tô màu cú pháp 100% ngoại tuyến, gắn cờ `code_box_screenshot` khi kiểm toán ảnh, đo kích thước ảnh Pillow, `\tag{...}`, callout, footnote, bài tập).
   - Kèm **Antigravity Skill tái sử dụng** ([`.agents/skills/textbook-polish-html/SKILL.md`](.agents/skills/textbook-polish-html/SKILL.md)) tối ưu cho **Gemini 4 Neon** thực hiện kiểm tra ảnh trực quan (multimodal), ghép câu bị hình nổi cắt ngang, đổi tên giữ backlink, xuất **HTML ngoại tuyến 100% MathML** (kèm trang mục lục `index.html`), và xác minh qua **2 cổng kiểm định độc lập** (`verify-md` & `verify-html`).

> Entrypoint chính: `mineru-md` (hoặc `mineru-pdf-markdown`, `python -m mineru_md`) · Giữ **tương thích ngược hoàn toàn** với `python mineru_tool.py` · Hỗ trợ **Windows (UTF-8 chuẩn, không lỗi CP437) / macOS / Linux** · Python `>=3.10` (`>=3.12` cho extra `colab`).

---

## Mục lục

1. [Kiến trúc 3 tầng & 4 giai đoạn](#1-kiến-trúc-3-tầng--4-giai-đoạn)
2. [Cài đặt nhanh (`uv` & `pip`)](#2-cài-đặt-nhanh-uv--pip)
3. [Kiểm tra môi trường với `doctor`, `modal status` & `colab status`](#3-kiểm-tra-môi-trường-với-doctor-modal-status--colab-status)
4. [Cấu hình `.env` & `mineru-md.toml`](#4-cấu-hình-env--mineru-mdtoml)
5. [Quy trình nguyên cuốn sách (`book plan` / `book split` / `book run` / `book publish`)](#5-quy-trình-nguyên-cuốn-sách-book-plan--book-split--book-run--book-publish)
6. [Quy trình Modal Serverless L4 (`modal deploy`/`run`) & Google Colab GPU (`colab run`/`generate`/`ingest`)](#6-quy-trình-modal-serverless-l4-modal-deployrun--google-colab-gpu-colab-rungenerateingest)
7. [Antigravity Skill tái sử dụng cho Gemini 4 Neon (Stage 3–4)](#7-antigravity-skill-tái-sử-dụng-cho-gemini-4-neon-stage-34)
8. [Tham chiếu đầy đủ 18 nhóm lệnh CLI](#8-tham-chiếu-đầy-đủ-18-nhóm-lệnh-cli)
9. [Tích hợp Obsidian, HTML Offline MathML & Cổng kiểm định](#9-tích-hợp-obsidian-html-offline-mathml--cổng-kiểm-định)
10. [Tương thích ngược & Xử lý lỗi thường gặp](#10-tương-thích-ngược--xử-lý-lỗi-thường-gặp)

---

## 1. Kiến trúc 3 tầng & 4 giai đoạn

```
Sách giáo khoa PDF (700+ trang)
  │
  ├─► [Book Planner] mineru-md book plan / book split
  │     • 4 tầng nhận diện chương: Outline chuẩn hóa (gộp stub 9/e9, nâng cấp L1, loại outline giả)
  │       → TOC text-layer tự căn offset PDF → tùy chọn --llm-toc → fixed_chunks fallback
  │     • Sinh book_manifest.json + tách gọn từng chương PDF (pdfs/ch01_*.pdf ... ch09_*.pdf)
  ▼
  ├─► [Tầng 1 / Stage 1] Modal Serverless L4 (khuyến nghị) hoặc Google Colab GPU
  │     • Modal (--backend modal): chạy song song tối đa 4 container L4 (@app.function, không region=),
  │       cache model trên modal.Volume, tự scale-to-0 sau 90s, $30/tháng Starter credit
  │     • Colab (--backend colab --colab-remote): 1 VM L4 dùng chung (tự retry 60s khi 503 / --fallback-gpu A100),
  │       ALWAYS gọi `colab stop` trong khối finally
  │     • Marker .done tương thích chéo giữa Modal & Colab; vẫn hỗ trợ Cloud API v4 & Local MinerU 4.4+
  ▼
raw.md + images/ (chống trùng SHA-256)
  │
  ├─► [Tầng 2 / Stage 2] Modular Translation — Antigravity Hydrogen ($0 API) hoặc API đa luồng
  │     • Model Registry mô-đun (`mineru-md models list|show`, cấu hình tập trung tại `mineru-md.toml` / `.env`)
  │     • Mặc định Antigravity Hydrogen (`translate-agent prepare|validate|merge`): cắt lát <=60k ký tự/worker an toàn dưới 512k context, $0 phí API, đổi model tương lai không cần sửa code
  │     • Dự phòng API CLI (`translate`): DeepSeek, Gemini, Qwen, GLM, Custom hoặc `[models.providers.*]` trong TOML
  │     • Từ điển Digital/VLSI/CS/General (bảo toàn thuật ngữ 3 tầng, v2.1) + checkpoint/resume + tự chia nhỏ chunk nếu phát hiện cắt cụt
  ▼
chapter.vi.md
  │
  ├─► [Tầng 3 / Stage 3 + Gate 1] Obsidian Polish + Antigravity Neon Skill + verify-md
  │     • polish: YAML frontmatter, 1 H1 duy nhất, HTML table → GFM tự căn giữa, tách/chuẩn hóa code song ngữ (SV+VHDL, C+RISC-V), lưới ảnh bảng GFM, Pillow sizing
  │     • audit-images (--flagged-only --contact-sheet) + Neon Vision: soi ảnh rác/trùng & code_box_screenshot bằng contact sheet, bảo vệ link chéo vault
  │     • Neon PDF-Grounded Layout Audit (Step 2.5) + Semantic Repair: khi radar layout_anomalies / code_box_screenshot / no_orphan_p_captions báo động, mở thẳng trang pdfs/<chapter>.pdf để đối chiếu bố cục gốc, nối câu bị hình nổi, vá mục thiếu, sửa lỗi OCR tinh vi, khôi phục ảnh phức tạp bằng PDF-crop, rename cập nhật [[wikilinks]]
  │     • verify-md: cổng kiểm định độc lập (exit code != 0 nếu lỗi; kèm radar cảnh báo phổ quát layout_anomalies, terminology_calques & kiểm tra bảng Boolean/HTML thô)
  ▼
chapter.polished.md
  │
  └─► [Tầng 3 / Stage 4 + Gate 2] Offline MathML HTML + index.html + verify-html + book publish
        • build-html: KaTeX MathML ngoại tuyến + bố cục 2 cột .code-pair & tô màu cú pháp 100% offline + bảng/chú thích tự căn giữa
        • --build-index: sinh trang mục lục index.html (Dark/Light + tìm kiếm tiếng Việt không dấu) liên kết mọi chương HTML
        • verify-html --md --offline-strict: kiểm định 0 <merror>, 0 LaTeX thô, 0 thẻ HTML bị escape, 0 chú thích <p> mồ côi, JS hợp lệ, 100% parity với Markdown nguồn
        • book publish: xuất sạch phẳng (.md, .html, images/ chống trùng SHA-256, index.html) sang Obsidian Vault + hậu kiểm 2 gate
```

---

## 2. Cài đặt nhanh (`uv` & `pip`)

### Cách 1: Dùng `uv` (khuyến nghị — chuẩn khôi phục Windows từ `uv.lock`)

```powershell
cd <repo-dir>
uv sync --extra dev --extra modal
# (Thêm --extra colab nếu muốn dùng thêm Google Colab GPU dự phòng:)
# uv sync --extra dev --extra modal --extra colab
```

*(Các gói phụ thuộc được khóa chuẩn trong `pyproject.toml` + `uv.lock`. Hoặc nếu dùng `uv venv` + `uv pip`:)*
```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -e ".[dev,modal]"
```

Thiết lập 1 lần cho Modal Serverless L4 (khuyến nghị — điền `MODAL_TOKEN_ID` và `MODAL_TOKEN_SECRET` vào `.env` trước):
```powershell
.\.venv\Scripts\mineru-md.exe modal deploy
.\.venv\Scripts\mineru-md.exe modal status --check-deployed
```

*(Tùy chọn)* Đăng nhập Google Colab CLI một lần (OAuth2 tự động mở trình duyệt khi chạy `colab usage`):
```powershell
.\.venv\Scripts\colab.exe usage
.\.venv\Scripts\mineru-md.exe colab status
```

### Cách 2: Dùng `python -m venv` + `pip`

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev,modal,colab]"
```

### Extras tùy chọn (`pyproject.toml`)
- `modal` — cài `modal>=0.73` để chạy Stage 1 song song trên Modal Serverless L4 (`modal status`, `modal deploy`, `modal run`, `--backend modal`, mặc định `pages_per_split=64` kèm cold-init timeout & bảo toàn `<slug>.layout.json`).
- `crop` — cài `pypdfium2>=4.30` để cắt hình PDF theo tọa độ bbox bằng lệnh `mineru-md crop-pdf`.
- `colab` — cài `google-colab-cli` (Python `>=3.12`) để chạy `colab status`, `colab run`, `book run --backend colab --colab-remote`.
- `dev` — cài `pytest`, `pytest-mock` để chạy bộ kiểm thử.
- `local-mineru` — cài gói `mineru` nếu muốn chạy Stage 1 local (yêu cầu GPU `>= 8 GB VRAM`).
- `playwright` — phục vụ kiểm tra trình duyệt tự động khi cần.

---

## 3. Kiểm tra môi trường với `doctor`, `modal status` & `colab status`

```powershell
# Kiểm tra toàn diện (Python, deps, Node/fnm/Bun, KaTeX cache, GPU VRAM, API keys, Modal & Colab auth)
mineru-md doctor

# Tự động cài KaTeX vào cache ngoài vault (%LOCALAPPDATA%\mineru-pdf-markdown\katex)
mineru-md doctor --install-katex

# Kiểm tra trạng thái Modal SDK, token auth & worker đã deploy hay chưa
mineru-md modal status --check-deployed

# Kiểm tra riêng trạng thái Google Colab CLI (Compute Units còn lại & số VM đang chạy)
mineru-md colab status
```

> **Cam kết sạch Vault:** KaTeX luôn cài tập trung tại `%LOCALAPPDATA%\mineru-pdf-markdown\katex` (hoặc `~/.cache/mineru-pdf-markdown/katex`) — **tuyệt đối không tạo `node_modules` trong Obsidian vault**.

---

## 4. Cấu hình `.env` & `mineru-md.toml`

Thứ tự ưu tiên cấu hình:
> **Tham số CLI (`--...`) > Biến môi trường & file `.env` > File `mineru-md.toml` > Giá trị mặc định**

Sao chép `.env.example` thành `.env` tại thư mục gốc dự án và điền API key:

```dotenv
# Stage 1: Modal Serverless L4 (khuyến nghị — Starter $30/tháng miễn phí)
MODAL_TOKEN_ID=
MODAL_TOKEN_SECRET=
# Đổi nhiều tài khoản Modal qua profile trong ~/.modal.toml (ghi đè token .env; dùng env để ép về .env):
# MODAL_PROFILE=
# MODAL_APP_NAME=mineru-pdf-markdown
# MODAL_MAX_PARALLEL=4

# Stage 1: MinerU Cloud API (nếu không dùng Modal / Colab GPU)
MINERU_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
MINERU_BASE_URL=https://api.302.ai/mineru/api/v4
MINERU_BACKEND=cloud

# Stage 2 & 3: LLM Translation (mặc định DeepSeek)
LLM_PROVIDER=deepseek
LLM_WORKERS=8
LLM_TEMPERATURE=0.2
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx

# Các provider tùy chọn khác:
# GEMINI_API_KEY=AIzaSyxxxxxxxxxxxxxxxxxxxxxxxx
# QWEN_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
# GLM_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxx
```

### Bảng Preset Provider LLM tích hợp sẵn

| `--provider` | Model mặc định | Biến API Key | Ghi chú |
|---|---|---|---|
| `deepseek` *(mặc định)* | `deepseek-flash` *(tự chuẩn hóa alias cũ `deepseek-v4.1-flash-1214` → `deepseek-flash`; cũng hỗ trợ model riêng `deepseek-chat` và `deepseek-v4-pro` qua `--model` hoặc `--provider`)* | `DEEPSEEK_API_KEY` | Mặc định `deepseek-flash` (DeepSeek-V4.1-Flash, max output 65536); `deepseek-chat` (cap 8192) & `deepseek-v4-pro` có bảng giá riêng |
| `gemini` | `gemini-4-hydrogen` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Chất lượng cao, hỗ trợ `--thinking-level minimal\|low\|medium\|high` |
| `gemini-lite` | `gemini-3.1-flash-lite` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Nhanh, rẻ, hỗ trợ `--thinking-level` |
| `qwen` | `qwen3.8-flash` | `QWEN_API_KEY` / `DASHSCOPE_API_KEY` | DashScope OpenAI-compatible |
| `glm` | `glm-5.3-flash` | `GLM_API_KEY` / `ZHIPU_API_KEY` | Zhipu BigModel OpenAI-compatible |
| `custom` | `LLM_MODEL` / `OPENAI_MODEL` | `LLM_API_KEY` / `OPENAI_API_KEY` | Bất kỳ endpoint OpenAI-compatible nào |

> ⚠️ **Bảo mật:** `.gitignore` đã loại trừ `.env`, `.env.*` (trừ `.env.example`), `.venv/`, `.convert_state.json`, `.pipeline_state.json`, `.done` và checkpoint `.*.jsonl`. Không bao giờ commit `.env`.

---

## 5. Quy trình nguyên cuốn sách (`book plan` / `book split` / `book run` / `book publish`)

### Bước 1 — Quét cấu trúc sách & lưu `book_manifest.json` (`book plan`)
```powershell
# Quét và in bảng chương phát hiện được (tự xử lý stub 9/e9, nâng L1, loại outline giả)
mineru-md book plan "<books-dir>\Digital Design and Computer Architecture - RISC-V Edition.pdf" `
  -o ".\ddca_riscv\book_manifest.json"

# Xem trước riêng Chương 1–9 (bỏ phụ lục)
mineru-md book plan "book.pdf" --chapters 1-9 --no-appendix

# Với sách không có PDF bookmark và TOC phức tạp, bật LLM hỗ trợ đọc mục lục:
mineru-md book plan "scanned_toc_book.pdf" --llm-toc --provider deepseek -o book_manifest.json
```

### Bước 2 — Tách PDF theo từng chương sạch sẽ (`book split`)
```powershell
mineru-md book split "book.pdf" -o ".\ddca_riscv\pdfs" `
  --manifest ".\ddca_riscv\book_manifest.json" `
  --chapters 1-9
```

### Bước 3 — Chạy trọn gói nguyên cuốn sách (`book run`)
```powershell
# 1. Xem trước kế hoạch không tốn tiền (--dry-run):
mineru-md book run "book.pdf" -o ".\ddca_riscv" `
  --chapters 1-9 --backend modal --tier standard --modal-max-parallel 4 `
  --provider deepseek --workers 8 --domain digital --offline-strict --build-index --dry-run

# 2. Chạy thật (Khuyến nghị — Modal Serverless L4 song song 4 container -> DeepSeek 8 luồng -> Polish -> HTML + index.html):
mineru-md book run "book.pdf" -o ".\ddca_riscv" `
  --chapters 1-9 `
  --backend modal --tier standard --modal-max-parallel 4 `
  --provider deepseek --workers 8 --domain digital `
  --offline-strict --build-index

# Hoặc dùng Google Colab GPU (1 VM L4 dùng chung, tự retry 60s khi gặp 503 hoặc --fallback-gpu A100; --remote là alias của --colab-remote):
mineru-md book run "book.pdf" -o ".\ddca_riscv" `
  --chapters 1-9 `
  --backend colab --colab-remote --gpu L4 --tier standard `
  --provider deepseek --workers 8 --domain digital --max-cost-usd 5.0 `
  --offline-strict --build-index
```

### Bước 4 — Xuất sạch thành phẩm sang Obsidian Vault (`book publish`)
Sau khi mọi chương trong `.\work\<slug>` đã qua cả 2 cổng `verify-md` và `verify-html --md --offline-strict`, dùng lệnh `book publish` thay vì copy thủ công:

```powershell
# 1. Xem trước kế hoạch xuất (0 ghi file):
mineru-md book publish ".\work\ddca_riscv" "<vault>\Sách\Kỹ thuật máy tính\DDCA RISC-V" `
  --theme dark --offline-strict --dry-run

# 2. Xuất sạch phẳng (.md, .html, images/, index.html phẳng) + tự động kiểm định lại 2 gate:
mineru-md book publish ".\work\ddca_riscv" "<vault>\Sách\Kỹ thuật máy tính\DDCA RISC-V" `
  --theme dark --offline-strict --json-report "$env:TEMP\publish_report.json"
```
- **Tự xử lý xung đột tên ảnh khác SHA-256:** nếu 2 chương trùng tên file ảnh nhưng khác nội dung SHA-256, `book publish` tự đổi tên thành `<chapter_slug>_<name>`, cập nhật link trong `.md` và dựng lại `.html`.
- **Sinh `index.html` phẳng (`./<encoded>.html`), kiểm tra `<vault>\.obsidian\snippets\textbook-layout.css`**, cảnh báo file chương cũ/thừa trong thư mục đích, và tự chạy hậu kiểm `verify-md --source` + `verify-html --md --offline-strict`.

Cấu trúc thư mục kết quả do `book run` tạo ra:
```text
ddca_riscv/
├── book_manifest.json         # Manifest chuẩn hóa (method, số trang, slug)
├── index.html                 # Trang mục lục sách Dark/Light liên kết toàn bộ chương HTML
├── pdfs/                      # Các file PDF đã tách sạch theo chương
│   ├── ch01_from_zero_to_one.pdf
│   └── ...
└── chapters/                  # Từng chương có checkpoint độc lập (.done / .pipeline_state.json)
    ├── ch01_from_zero_to_one/
    │   ├── images/
    │   ├── ch01_from_zero_to_one.md
    │   ├── ch01_from_zero_to_one.vi.md
    │   ├── ch01_from_zero_to_one.vi.polished.md
    │   └── ch01_from_zero_to_one.vi.polished.html
    └── ...
```

---

## 6. Quy trình Modal Serverless L4 (`modal deploy`/`run`) & Google Colab GPU (`colab run`/`generate`/`ingest`)

### Modal Serverless L4 (Khuyến nghị — song song nhanh, không kẹt 503)
```powershell
# 1. Cài SDK & cấu hình MODAL_TOKEN_ID / MODAL_TOKEN_SECRET trong .env
uv sync --extra modal

# 2. Deploy worker 1 lần duy nhất (GPU L4, cache model trên modal.Volume, scale-to-0 sau 90s)
mineru-md modal deploy
mineru-md modal status --check-deployed

# 3. Chạy song song tối đa 4 container L4 cho 1 PDF hoặc cả thư mục PDF (thêm --password nếu PDF có mật khẩu):
mineru-md modal run ".\ddca_riscv\pdfs" -o ".\ddca_riscv\chapters" `
  --tier standard --lang en --pages-per-split 25 --max-parallel 4

# 4. Hoặc dùng trực tiếp qua lệnh convert / pipeline / book run:
mineru-md convert "chapter_01.pdf" -o ".\ch01_out" --backend modal --tier standard --lang en

# 5. Đổi nhanh nhiều tài khoản Modal (--profile / --modal-profile / MODAL_PROFILE, không cần sửa token .env):
#    (Mỗi tài khoản Modal mới cần deploy worker 1 lần duy nhất trước khi chạy!)
mineru-md modal deploy --profile <profile-name>
mineru-md modal status --profile <profile-name> --check-deployed
mineru-md book run "book.pdf" -o ".\ddca_riscv" --backend modal --modal-profile <profile-name>
# (Hoặc đặt MODAL_PROFILE=<profile-name> trong .env; truyền --profile env để quay lại token .env.)
```
- **Gói Starter ($30/tháng miễn phí) & 3 quy tắc kiểm soát chi phí:**
  1. **Dùng `@app.function`, KHÔNG dùng Modal Sandbox** (tự động scale-to-0 sau 90s, chi phí idle = `$0`).
  2. **KHÔNG dùng `region=`** trong decorator (tránh phụ phí chọn vùng).
  3. **Đặt Spend Limit** (ví dụ `$25–$30/tháng`) trên Modal Dashboard để tránh vượt tín dụng miễn phí.
- **Tự động Resume tương thích chéo:** mỗi PDF hoàn tất ghi marker `.done` giống hệt Colab — bạn có thể chuyển giữa `--backend modal` và `--backend colab` trên cùng thư mục sách mà không mất chương đã trích xuất.

### Google Colab GPU tự động qua `google-colab-cli` (Dự phòng / thay thế)
```powershell
# 1. Kiểm tra đăng nhập & số Compute Units còn lại
mineru-md colab status

# 2. Chạy MinerU 4.4+ trực tiếp trên Colab L4 cho 1 file, nhiều file, hoặc cả thư mục PDF (hỗ trợ --password cho PDF mã hóa):
mineru-md colab run ".\ddca_riscv\pdfs" -o ".\ddca_riscv\chapters" `
  --gpu L4 --tier standard --lang en
# (Khi gặp HTTP 503, tự chờ 60s retry liên tục; có thể thêm --fallback-gpu A100; không hạ xuống T4)

# 3. Hoặc dùng trực tiếp qua lệnh convert (--colab-remote và --remote đều được hỗ trợ đồng nhất trên convert / pipeline / book run):
mineru-md convert "chapter_01.pdf" -o ".\ch01_out" --backend colab --colab-remote --gpu L4 --tier standard --lang en
```
- **An toàn Compute Units:** `colab run` luôn gọi `colab stop -s <session>` trong khối `finally` ngay cả khi lỗi hoặc `Ctrl+C` (chỉ giữ lại VM nếu bạn chủ động truyền `--keep-session`).
- **Tự động Resume:** Mỗi PDF hoàn tất ghi marker `.done` — chạy lại lệnh sẽ tự bỏ qua các chương đã xong.

### Thủ công qua `.ipynb` + Google Drive (khi không cài `google-colab-cli`)
```powershell
mineru-md colab generate -o mineru_l4.ipynb --gpu L4 --tier standard --lang en
# Chạy trên Colab, tải mineru_output.zip về, rồi nạp vào hệ thống:
mineru-md colab ingest mineru_output.zip -o .\ch01_mineru
```

---

## 7. Antigravity Skill tái sử dụng cho Gemini 4 Neon (Stage 3–4)

Thay vì dán prompt khổng lồ lặp lại mỗi chương, repo cung cấp sẵn **2 Antigravity Skill** và **cheatsheet thực chiến**:
- **Full-lifecycle Autopilot (Stage 0–4, nhập 1 đường dẫn duy nhất):** [`.agents/skills/book-autopilot/SKILL.md`](.agents/skills/book-autopilot/SKILL.md)
- **Stage 3–4 Polish & Offline MathML HTML:** [`.agents/skills/textbook-polish-html/SKILL.md`](.agents/skills/textbook-polish-html/SKILL.md)
- **Hướng dẫn nhanh thực chiến + Bộ Prompt mẫu "nhập 1 lần":** [`HUONG_DAN_NHANH.md`](HUONG_DAN_NHANH.md)

Quy trình phối hợp 3 tầng chuẩn mực:
1. Chạy `book run ... --to translate` (hoặc `--to polish`) để Modal Serverless L4 (hoặc Colab GPU) + DeepSeek làm toàn bộ công việc nặng với chi phí tối thiểu (có thể giới hạn ngân sách bằng `--max-cost-usd`).
2. Gọi **Gemini 4 Neon** với skill `textbook-polish-html` để:
   - Chạy `mineru-md audit-images <md> --flagged-only --contact-sheet "$env:TEMP\audit_sheet.jpg" --json-report "$env:TEMP\audit.json"` rồi soi thị giác (vision) trực tiếp các ảnh gắn cờ (`junk_candidates`, `duplicates`, `near_duplicate`, `badge_icon`, `tiny_icon`, `blank`, `code_box_screenshot`),
   - **Neon PDF-Grounded Layout Audit (Step 2.5 — Ưu tiên độ chính xác hơn tốc độ):** bất cứ khi nào chương kích hoạt radar cảnh báo phổ quát `layout_anomalies` (chú thích liên tiếp không có hình/bảng, bảng liên tiếp thiếu chú thích, lệch thứ tự `Hình`/`Bảng`, thước bit `31 30 ... 0` tách rời cạnh bảng, văn xuôi kẹp giữa ảnh và chú thích), `code_box_screenshot`, `no_broken_boolean_tables` hoặc `no_orphan_p_captions`, Neon mở trực tiếp trang tương ứng trong `pdfs/<chapter>.pdf` để đối chiếu bố cục sách gốc (bố cục 1 cột, 2 cột IEEE hay cột lề), khôi phục đúng thứ tự đọc & cặp hình–chú thích, sửa lỗi OCR chữ số/dấu gạch ngang phủ định, và chọn chính xác giữa bảng GFM hay ảnh PDF-crop,
   - Nối câu bị hình nổi (`floating_figures`) cắt ngang & vá mục bị thiếu nếu có,
   - Đổi tên chương an toàn trong vault bằng `rename --apply`,
   - Chạy **Gate 1 (`verify-md`) → `build-html --offline-strict` → Gate 2 (`verify-html --md --offline-strict`)**, sau đó xuất sạch sang Obsidian Vault bằng `mineru-md book publish <work_dir> <vault_book_dir> --offline-strict`.

---

## 8. Tham chiếu đầy đủ 18 nhóm lệnh CLI

| # | Lệnh | Vai trò | Tùy chọn nổi bật |
|---|---|---|---|
| 1 | `doctor` | Chẩn đoán môi trường, Modal & Colab auth | `--check-network`, `--install-katex`, `--json-report` |
| 2 | `book` | Quản lý nguyên cuốn sách | `book plan` (`-o`, `--chapters`, `--llm-toc`) · `book split` (`-o`, `--manifest`, `--chapters`, `--dry-run`) · `book run` (`--backend modal\|colab\|cloud\|local`, `--modal-profile`, `--modal-app`, `--modal-function`, `--modal-max-parallel`, `--colab-remote`/`--remote`, `--gpu`, `--fallback-gpu`, `--provision-max-wait`, `--tier`, `--password`, `--workers`, `--domain`, `--max-cost-usd`, `--build-index`, `--dry-run`) · `book publish` (`<work_dir> <vault_book_dir>`, `--theme`, `--offline-strict`, `--dry-run`, `--skip-verify`, `--json-report`) |
| 3 | `modal` | Modal Serverless L4 song song | `modal status` (`--profile`/`--modal-profile`, `--check-deployed`, `--json`) · `modal deploy` (`--profile`/`--modal-profile`, `--worker`) · `modal run` (`<pdfs/dirs> -o --profile/--modal-profile --tier --lang --pages-per-split --max-parallel --modal-app --modal-function --password --no-resume --json-report`) |
| 4 | `colab` | Google Colab GPU tự động & thủ công | `colab status` · `colab run (<pdfs/dirs> -o --gpu --fallback-gpu --provision-retry-interval --provision-max-wait --tier --lang --password --session --keep-session --no-resume)` · `colab generate` · `colab ingest` |
| 5 | `convert` | Stage 1: PDF → Markdown + `images/` | `--backend cloud\|local\|colab\|modal`, `--modal-profile`, `--modal-app`, `--modal-function`, `--modal-max-parallel`, `--colab-remote`/`--remote` (với `colab`), `--gpu`, `--tier`, `--pages-per-split`, `--pages`, `--by-chapters`, `--merge/--no-merge`, `--lang`, `--ocr`, `--password` |
| 6 | `split` | Tách PDF theo trang hoặc bookmark | `--pages-per-split`, `--pages "1-50,100-120"`, `--by-chapters`, `-o` |
| 7 | `merge` | Ghép nhiều file PDF theo thứ tự | `inputs...`, `-o` |
| 8 | `translate` | Stage 2: Dịch đa luồng + checkpoint | `--provider`, `--model`, `--target-lang`, `--workers`, `--rpm`, `--thinking-level`, `--domain digital\|vlsi\|cs\|general`, `--glossary`, `--max-cost-usd`, `--dry-run`, `--no-resume` |
| 9 | `clean` | Cắt phần mở đầu trước Mục lục | `--wrap-callout`, `--head-chars`, `--no-llm`, `--provider` |
| 10 | `fix` | Sửa trình bày & block Mermaid lỗi bằng LLM | `--provider`, `--model`, `--workers`, `--rpm`, `--thinking-level`, `--max-chars`, `--max-cost-usd`, `--no-resume`, `--json-report` |
| 11 | `polish` | Stage 3: Chuẩn hóa giáo trình Obsidian | `--title`, `--book`, `--authors`, `--chapter`, `--source-pages`, `--tags`, `--grid-4 2x2\|1x4`, `--llm`, `--workers`, `--rpm`, `--thinking-level`, `--max-cost-usd`, `--no-frontmatter`, `--json-report` |
| 12 | `audit-images` | Kiểm toán ảnh bằng Pillow (dry-run mặc định) | `--vault-root`, `--flagged-only`, `--contact-sheet <out.jpg>`, `--apply`, `--delete-junk`, `--json-report` |
| 13 | `rename` | Đổi tên chương & cập nhật `[[wikilinks]]` vault | `md_path new_name`, `--vault-root`, `--apply` *(dry-run mặc định!)* |
| 14 | `verify-md` | Cổng kiểm định Markdown độc lập | `--source`, `--vault-root`, `--json-report` *(exit code `!= 0` nếu FAIL)* |
| 15 | `build-html` | Stage 4: Xuất trình đọc HTML offline MathML | `-o`, `--theme dark\|light`, `--offline-strict`, `--katex-dir`, `--no-auto-katex` |
| 16 | `verify-html` | Cổng kiểm định HTML & parity độc lập | `--md`, `--offline-strict`, `--json-report` *(exit code `!= 0` nếu FAIL)* |
| 17 | `process` | Luồng cũ `clean → fix → translate` | `--no-clean`, `--no-fix`, `--no-translate`, `--polish`, `--build-html` |
| 18 | `pipeline` | Chạy trọn gói 7 bước cho 1 file/chương | `--from`, `--to`, `--skip`, `--backend cloud\|local\|colab\|modal`, `--modal-profile`, `--modal-app`, `--modal-function`, `--modal-max-parallel`, `--from-colab-zip`, `--colab-remote`/`--remote`, `--gpu`, `--tier`, `--password`, `--timeout`, `--poll-interval`, `--convert-workers`, `--max-cost-usd`, `--offline-strict`, `--fail-fast`, `--dry-run` |

---

## 9. Tích hợp Obsidian, HTML Offline MathML & Cổng kiểm định

- **Từ điển 3 tầng thuật ngữ (`digital | vlsi | cs | general`)**: Phân tách rõ `digital` (Thiết kế số, HDL/SystemVerilog/VHDL, Kiến trúc máy tính/RISC-V, Bộ nhớ, Nhúng) với `vlsi` (CMOS mức transistor), `cs` (Hệ điều hành/Thuật toán/Mạng) và `general`; giữ nguyên thuật ngữ kỹ thuật quốc tế Tier A (`minterm`, `maxterm`, `pipeline`, `hazard`, `cache`, `latch`, `flip-flop`, `testbench`, `dirty bit`, `register file`, ...) và chặn dịch máy gượng ép (như dịch `asserted` thành `khẳng định`).
- **Obsidian (`textbook-layout.css`)**: YAML frontmatter chuẩn, đúng 1 H1 duy nhất, HTML `<table>` → GFM tự căn giữa cột số/bảng chân trị, tự tách & gán nhãn code song ngữ (`systemverilog`+`vhdl`, `c`+`riscv`), lưới ảnh đa khung bằng bảng GFM chuẩn trong Obsidian Markdown (tự động render thành `.fig-row` / `.fig-group-grid` / `.fig-group-grid-4` trong HTML), đo kích thước Pillow tự động & gắn cờ `code_box_screenshot`, chuẩn hóa `\tag{...}` ngoài `aligned`, callout `> [!example]`, footnote & bài tập. Khi cài lại Windows, sao chép file mẫu [`assets/obsidian/textbook-layout.css`](assets/obsidian/textbook-layout.css) vào `<vault>/.obsidian/snippets/textbook-layout.css` và bật trong Obsidian Settings → Appearance → CSS snippets.
- **Offline MathML HTML (`build-html`)**: Render toàn bộ công thức 1 lần duy nhất tại build-time bằng KaTeX (`output: "mathml", throwOnError: true`) qua Node/fnm/Bun ngoài vault → nhúng thẳng `<math>` HTML5, tự động ghép cặp code song ngữ thành lưới 2 cột `.code-pair` kèm **tô màu cú pháp 100% ngoại tuyến** (nền slate dễ đọc ở Dark mode & nền xanh nhạt ở Light mode), **bảng & chú thích tự căn giữa** có kẻ dọc cột sắc nét, mục lục theo cuộn, tìm kiếm, lightbox ảnh, in ấn (`@media print`), và `--offline-strict` 0 request mạng.
- **2 cổng kiểm định độc lập (`verify-md` & `verify-html`)**: Chặn mọi lỗi gãy ảnh, thiếu mục (`section gap`), bảng Boolean mất gạch ngang phủ định (`no_broken_boolean_tables`), thẻ HTML rò rỉ/bị escape (`no_raw_html_inline_tags`, `no_escaped_html_tags`), chú thích `<p>` mồ côi (`no_orphan_p_captions` — `build-html` cố ý không nuốt chú thích thứ 2 vào `$$...$$` hay bảng để chú thích đặt nhầm luôn lộ rõ thay vì bị che giấu), radar cảnh báo bất thường bố cục không phá hủy (`layout_anomalies` trong Gate 1 `verify-md` — kích hoạt **Neon PDF-Grounded Layout Audit** trên `pdfs/<chapter>.pdf` cho các sách nhiều cột/cột lề khó), cảnh báo dịch máy sai thuật ngữ (`terminology_calques`), lỗi KaTeX `<merror>`, rò LaTeX thô `$$`, lỗi cú pháp JS, và kiểm tra **100% parity** giữa Markdown và HTML.

---

## 10. Tương thích ngược & Xử lý lỗi thường gặp

`mineru_tool.py` vẫn được giữ nguyên làm thin wrapper trỏ vào `mineru_md.cli:main` — mọi câu lệnh cũ đều chạy bình thường.

| Tình huống | Nguyên nhân & Cách xử lý |
|---|---|
| `google-colab-cli ('colab') is not installed` | Cài bằng `uv sync --extra dev --extra colab` (Python `>=3.12`), rồi chạy `.\.venv\Scripts\colab.exe usage` để đăng nhập OAuth2 và kiểm tra bằng `mineru-md colab status`. |
| Quên dừng VM Colab sau `--keep-session` | Chạy `mineru-md colab status` để xem `Active VMs`, rồi dừng bằng `.venv\Scripts\colab.exe stop -s <session>`. Mặc định không truyền `--keep-session` sẽ luôn tự dừng VM. |
| `Chưa cấu hình API key` | Tạo `.env` từ `.env.example`, điền `DEEPSEEK_API_KEY` (Stage 2) và `MINERU_API_KEY` (nếu dùng Cloud Stage 1), rồi chạy `mineru-md doctor`. |
| Thiếu KaTeX khi chạy `build-html` | Chạy `mineru-md doctor --install-katex` (cài ngoài vault vào `%LOCALAPPDATA%\mineru-pdf-markdown\katex`). |
| Dịch bị gián đoạn giữa chừng | Chạy lại đúng lệnh vừa rồi — hệ thống tự đọc JSONL checkpoint và bỏ qua chunk đã xong. Muốn dịch lại từ đầu thì thêm `--no-resume`. |
| `verify-md` báo lỗi thiếu mục (`section gap`) | Chạy lại `translate` (engine tự chia nhỏ chunk khi cắt cụt) hoặc dùng Antigravity Skill để đối chiếu với `--source` và bổ sung đúng phần thiếu. |
