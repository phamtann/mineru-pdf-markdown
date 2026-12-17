# Hướng Dẫn Nhanh Thực Chiến — `mineru-pdf-markdown`

Tài liệu tra cứu nhanh (copy-paste PowerShell) cho quy trình 3 tầng: **Modal Serverless L4 / Colab GPU (`book` / `modal` / `colab`) → DeepSeek (`translate`) → Antigravity Neon Skill (`textbook-polish-html`) + Offline MathML HTML**.

> Mở PowerShell tại `<repo-dir>` và đặt biến CLI một lần cho cả phiên:
> ```powershell
> $CLI = ".\.venv\Scripts\mineru-md.exe"
> ```

---

## 1. Checklist 5 Bước Khôi Phục Sau Khi Cài Lại Windows

Yêu cầu sẵn trên máy: `git`, `uv`, và `node` (qua `fnm`/PATH) hoặc `bun`.

1. **Clone repo & đồng bộ môi trường ảo (`uv.lock` + Python 3.13):**
   ```powershell
   git clone <repo-url> mineru-pdf-markdown
   cd mineru-pdf-markdown
   uv sync --extra dev --extra colab --extra modal
   ```
2. **Khôi phục API key:** copy file `.env` đã sao lưu (hoặc tạo từ `.env.example` và điền `DEEPSEEK_API_KEY`, `MODAL_TOKEN_ID` + `MODAL_TOKEN_SECRET` cho Modal L4, tùy chọn `MINERU_API_KEY` / `GEMINI_API_KEY`).
3. **Cài KaTeX ngoại tuyến (ngoài Obsidian Vault):**
   ```powershell
   .\.venv\Scripts\mineru-md.exe doctor --install-katex
   ```
4. **Thiết lập GPU Stage 1 — Modal Serverless L4 (khuyến nghị, deploy 1 lần) &/hoặc Colab CLI:**
   ```powershell
   # Modal Serverless L4 (Starter miễn phí $30/tháng — deploy 1 lần duy nhất):
   .\.venv\Scripts\mineru-md.exe modal deploy
   .\.venv\Scripts\mineru-md.exe modal status --check-deployed

   # (Tùy chọn) Đăng nhập OAuth2 Google Colab CLI (dùng `usage`, KHÔNG dùng `login`):
   .\.venv\Scripts\colab.exe usage
   .\.venv\Scripts\mineru-md.exe colab status
   ```
5. **Khôi phục giao diện Obsidian:** copy `assets\obsidian\textbook-layout.css` vào `<vault>\.obsidian\snippets\textbook-layout.css` → bật trong **Settings → Appearance → CSS snippets**.

---

## 2. Quy Trình Thực Chiến 5 Bước Cho 1 Cuốn Sách Mới

### Bước 0 — Kiểm tra môi trường & GPU Backend (Modal / Colab)
```powershell
& $CLI doctor
& $CLI modal status --check-deployed
# (Nếu dùng Colab dự phòng:)
& $CLI colab status
```
Xác nhận `js-runtime: OK`, `katex-cache: OK`, và `modal` đã `Auth Configured: YES` + `Worker Deployed: YES` (hoặc Colab `Authenticated: YES`, `Active VMs: 0`).

### Bước 1 — Lập kế hoạch chương & tách PDF (`book plan` → `book split`)
*(Dùng thư mục chuẩn `.\work\<slug>` đã được `.gitignore` bỏ qua để không làm bẩn `git status`.)*
```powershell
# 1. Quét mục lục (outline / TOC text / --llm-toc) -> book_manifest.json
& $CLI book plan "<books-dir>\<ten-sach>.pdf" -o ".\work\<slug>\book_manifest.json"
# (Nếu PDF không có bookmark và TOC phức tạp, thêm: --llm-toc --provider deepseek)

# 2. Mở .\work\<slug>\book_manifest.json rà số trang, rồi preview tách thử (--dry-run):
& $CLI book split --manifest ".\work\<slug>\book_manifest.json" `
  -o ".\work\<slug>\pdfs" --chapters 1-9 --no-appendix --dry-run

# 3. Tách thật từng chương sạch sẽ:
& $CLI book split --manifest ".\work\<slug>\book_manifest.json" `
  -o ".\work\<slug>\pdfs" --chapters 1-9 --no-appendix
```

### Bước 2 — Trích xuất Modal Serverless L4 (Khuyến nghị) / Colab GPU + Dịch song song DeepSeek (Tầng 1–2)
Luôn chạy `--dry-run` trước và thử 1–2 chương đầu (`--chapters 1-2`) để kiểm soát chất lượng & chi phí:

**Cách A — Modal Serverless L4 (Khuyến nghị: chạy song song tối đa 4 container L4, không bị hàng chờ HTTP 503, có $30/tháng tín dụng Starter):**
```powershell
# Preview kế hoạch (không gọi Modal, không tốn tiền):
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-2 --no-appendix `
  --backend modal --tier standard --modal-max-parallel 4 `
  --provider deepseek --workers 8 --domain vlsi --to translate --dry-run

# Chạy thật (tối đa 4 container L4 song song, tự về 0 sau 90s idle -> DeepSeek 8 luồng):
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-2 --no-appendix `
  --backend modal --tier standard --modal-max-parallel 4 `
  --provider deepseek --workers 8 --domain vlsi --to translate
```
- **3 quy tắc tiết kiệm chi phí Modal ($30/tháng Starter):** (1) Worker dùng `@app.function` (KHÔNG dùng Sandbox); (2) KHÔNG truyền `region=` (tránh phụ phí vùng); (3) đặt **Spend Limit** (ví dụ `$25–$30/tháng`) trên Modal Dashboard. Container tự tắt sau 90s (`scaledown_window=90`), không tốn tiền khi rảnh.

**Cách B — Google Colab GPU (Dự phòng: 1 VM L4 dùng chung, tự retry 60s khi 503 hoặc fallback A100):**
```powershell
# Preview kế hoạch (không mở VM, không tốn tiền):
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-2 --no-appendix `
  --backend colab --colab-remote --gpu L4 --tier standard `
  --provider deepseek --workers 8 --domain vlsi --to translate --dry-run

# Chạy thật (1 VM L4 dùng chung -> tự động stop trong finally -> DeepSeek 8 luồng):
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-2 --no-appendix `
  --backend colab --colab-remote --gpu L4 --tier standard `
  --provider deepseek --workers 8 --domain vlsi --to translate
```
- **Tự động Resume:** mỗi chương có `.done` (tương thích chéo 100% giữa Modal và Colab!) và JSONL checkpoint (DeepSeek) — rớt mạng chỉ cần chạy lại đúng lệnh trên.
- **Chạy lại từ đầu (bỏ qua cache):** thêm `--no-resume`.
- **Chính sách GPU Colab khi gặp HTTP 503:** **LUÔN dùng `--gpu L4`** — khi bị HTTP 503 / thiếu capacity, `mineru-md` tự động chờ 60 giây (`--provision-retry-interval 60`) và thử lại liên tục cho đến khi cấp phát được L4 (hoặc thêm `--fallback-gpu A100` nếu muốn tự chuyển sang A100; **TUYỆT ĐỐI KHÔNG hạ xuống `--gpu T4`**).
- **Domain có sẵn:** `vlsi` | `cs` | `general` (hoặc thêm `--glossary "<file>.yaml"`).

### Bước 3 — Làm sạch trực quan & đổi tên với Antigravity Neon (Tầng 3)
Mở chat Antigravity (model **Gemini 4 Neon** tự nhận skill `textbook-polish-html`) và dùng **Prompt 3** (cho 1 chương) hoặc **Prompt 4** (cho nhiều chương) ở **Mục 5** bên dưới.
*(Bảo vệ ngữ cảnh 512k: với **≥3 chương**, dùng `/swarm` để mỗi chương chạy trên 1 worker mới 0%-context theo batch 3–4 chương; nếu chạy đơn agent thì gõ `/compact` sau mỗi 2–3 chương.)*

### Bước 4 — Build HTML MathML Offline, `index.html` & Gate 2 cho toàn sách
Sau khi Neon chỉnh sửa/đổi tên từng chương, chạy lệnh sau để dựng/cập nhật HTML (tự nhận file đã đổi tên `Chương N - ...md` và tự vô hiệu cache nếu bạn vừa sửa tay) + cập nhật `index.html` **mà không xóa các chương đã dựng trước đó**:

```powershell
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-9 --no-appendix `
  --from build-html --to verify-html --offline-strict --build-index
```

---

## 3. Bảng Tra Cứu Nhanh Các Lệnh Lẻ Hay Dùng

| Mục đích | Lệnh PowerShell |
|---|---|
| **Kiểm tra & Deploy Modal L4 (1 lần)** | `& $CLI modal status --check-deployed` · `& $CLI modal deploy` |
| **Chạy Modal L4 song song cho 1 PDF / thư mục** | `& $CLI modal run ".\pdfs" -o ".\chapters" --tier standard --lang en --max-parallel 4` |
| **Convert 1 PDF lẻ trên Modal L4** | `& $CLI convert "ch01.pdf" -o ".\ch01" --backend modal --tier standard --lang en` |
| **Chạy Colab GPU cho 1 PDF / thư mục** | `& $CLI colab run ".\pdfs" -o ".\chapters" --gpu L4 --tier standard --lang en` |
| **Convert 1 PDF lẻ trên Colab GPU** | `& $CLI convert "ch01.pdf" -o ".\ch01" --backend colab --colab-remote --gpu L4 --tier standard --lang en` |
| **Ước lượng chi phí dịch (0 API call)** | `& $CLI translate "ch01.md" --provider deepseek --domain vlsi --dry-run` |
| **Dịch 1 chương lẻ** | `& $CLI translate "ch01.md" -o "ch01.vi.md" --provider deepseek --workers 8 --domain vlsi` |
| **Polish tất định (miễn phí, lặp lại được)** | `& $CLI polish "ch01.vi.md" -o "ch01.polished.md" --title "Chương 1: ..." --chapter 1 --json-report "$env:TEMP\polish.json"` |
| **Kiểm toán ảnh (dry-run an toàn)** | `& $CLI audit-images "ch01.polished.md" --vault-root "<vault>" --json-report "$env:TEMP\audit.json"` |
| **Xóa ảnh rác đã soi mắt + gỡ link trong `.md`** | `& $CLI audit-images "ch01.polished.md" --vault-root "<vault>" --apply --delete-junk` |
| **Đổi tên giữ `[[wikilinks]]` (xem trước → áp dụng)** | `& $CLI rename "ch01.polished.md" "Chương 01 - Tên.md" --vault-root "<vault>"` *(thêm `--apply` để chạy thật)* |
| **Gate 1: Kiểm định Markdown** | `& $CLI verify-md "Chương 01 - Tên.md" --source "ch01.md" --vault-root "<vault>"` |
| **Stage 4: Xuất HTML MathML offline tuyệt đối** | `& $CLI build-html "Chương 01 - Tên.md" -o "Chương 01 - Tên.html" --theme dark --offline-strict` |
| **Gate 2: Kiểm định HTML & 100% parity** | `& $CLI verify-html "Chương 01 - Tên.html" --md "Chương 01 - Tên.md" --offline-strict` |
| **Pipeline 1 chương (từ `polish` → `verify-html`)** | `& $CLI pipeline "ch01.vi.md" -o ".\work\<slug>" --from polish --to verify-html --offline-strict --fail-fast` |
| **Kiểm tra / Tắt khẩn cấp mọi VM Colab** | `& $CLI colab status` · `.\.venv\Scripts\colab.exe sessions` · `.\.venv\Scripts\colab.exe stop --all` |

---

## 4. Checklist An Toàn & Xử Lý Sự Cố Nhanh

- **Không rò rỉ Compute Units (CU):**
  - Mặc định `colab run` / `book run` **luôn tự `colab stop`** kể cả khi lỗi hoặc nhấn `Ctrl+C` (chỉ giữ VM khi bạn cố tình truyền `--keep-session`).
  - Sau mỗi phiên chạy Colab, kiểm tra lại `& $CLI colab status` (`Active VMs` phải là `0`). Nếu còn VM treo → `.\.venv\Scripts\colab.exe stop --all`.
- **Giữ sạch 100% Obsidian Vault:**
  - KaTeX luôn nằm ở `%LOCALAPPDATA%\mineru-pdf-markdown\katex` — **không bao giờ tạo `node_modules` trong vault**.
  - Mọi `--json-report` luôn ghi ra `$env:TEMP\...` (ngoài vault). Khi chạy `pipeline` trên file nằm trong vault (có `.obsidian`), `.pipeline_state.json` tự động chuyển ra cache ngoài vault (hoặc chỉ định `--state-dir "$env:TEMP\state"`).
  - Không commit `.env` hoặc thư mục dựng sách tạm (`.gitignore` đã chặn `.env`, `.env.*`, `.venv/`, `work/`, `.pipeline_state.json`, `.done`, `.*.jsonl`).
- **Bảo vệ giới hạn ngữ cảnh 512k (Context-Budget):**
  - Với sách **≥3 chương**, luôn dùng `/swarm` (1 worker mới 0%-context cho từng chương, chạy song song từng batch 3–4 chương và kết thúc ngay sau khi xong) thay vì xử lý tuần tự trong một phiên duy nhất; nếu chạy đơn agent thì gõ `/compact` sau mỗi 2–3 chương.
  - Chỉ đọc JSON report và cửa sổ dòng (±25 dòng) quanh vị trí lỗi/hình nổi, và chỉ soi vision các ảnh bị `audit-images` gắn cờ (gom contact-sheet nếu >8 ảnh).
- **Xử lý sự cố thường gặp:**
  - *Rớt mạng / cắt cụt giữa chừng khi dịch:* chạy lại đúng lệnh `translate` hoặc `book run` (không dùng `--no-resume`) — hệ thống giữ checkpoint các chunk đã đạt chuẩn và chỉ dịch lại phần thiếu/lỗi.
  - *Sửa tay `.md` xong build HTML lại:* chỉ cần chạy lại `build-html` hoặc `book run --from build-html --to verify-html` — SHA-256 thay đổi sẽ tự động bỏ cache cũ và dựng HTML mới.
  - *`verify-md` báo thiếu mục (`section_continuity`) hoặc thiếu ảnh:* đối chiếu với `--source` (bản tiếng Anh Stage 1), bổ sung phần thiếu rồi chạy lại `verify-md` đến khi `PASS` (exit code `0`) mới sang `build-html`.

---

## 5. Bộ Prompt Mẫu "Nhập 1 Lần" Trên Antigravity (Zero-Repeat)

Mở workspace `<repo-dir>` trên Antigravity — 2 skill **`book-autopilot`** (điều phối toàn vòng đời) và **`textbook-polish-html`** (làm sạch trực quan Stage 3–4) được nạp tự động. Bạn chỉ cần dán **đúng 1 đường dẫn** — Antigravity tự suy luận `book_manifest.json`, bản gốc `--source`, `vault_root`, metadata frontmatter, kiểm tra `Active VMs: 0`, và luôn dừng hỏi xác nhận trước khi mở VM Colab / gọi API tốn tiền.

### 1. Lập kế hoạch & tách chương sách mới (Stage 0)
```text
Dùng skill book-autopilot lập kế hoạch (book plan) cho file: "<books-dir>\<ten-sach>.pdf"
Tự suy luận thư mục làm việc & domain, kiểm tra bẫy bookmark/phụ lục và cho tôi duyệt bảng chương trước khi tách PDF.
```

### 2. Trích xuất Modal L4 (hoặc Colab GPU) + Dịch DeepSeek (Tầng 1–2)
```text
Dùng skill book-autopilot chạy Stage 1 (Modal Serverless L4, --modal-max-parallel 4) + Stage 2 (DeepSeek) cho thư mục ".\work\<slug>", chương 1-2 (bỏ phụ lục).
Kiểm tra modal status --check-deployed và chạy --dry-run cho tôi xác nhận trước khi chạy thật.
```
*(Muốn dùng Colab dự phòng chỉ cần đổi `Modal Serverless L4` → `Colab L4` — marker `.done` dùng chung hoàn toàn; chạy tiếp đổi `chương 1-2` → `chương 3-9` — tự resume.)*

### 3. Hoàn thiện trực quan & xuất HTML cho 1 chương (Tầng 3)
```text
Dùng skill book-autopilot + textbook-polish-html hoàn thiện chương: ".\work\<slug>\chapters\<ch-slug>\<ch-slug>.vi.md"
Tự lấy metadata & --source từ manifest, soi ảnh rác bằng vision, nối câu bị hình nổi, đổi tên tiếng Việt, không để rác vào vault và vượt đủ 2 gate verify-md & verify-html --offline-strict.
```
*(Nếu lưu trong Obsidian Vault khác thư mục hiện tại, chỉ cần thêm 1 dòng: `Vault: "<vault-dir>"`.)*

### 4. Hoàn thiện nhiều chương, dựng `index.html` & xuất sạch sang Obsidian Vault
*(Bảo vệ ngữ cảnh 512k: với **≥3 chương**, dùng `/swarm` để mỗi chương chạy trên 1 worker mới 0%-context theo batch 3–4 chương; nếu chạy đơn agent thì gõ `/compact` sau mỗi 2–3 chương hoặc thêm `/goal` để chạy bền bỉ.)*
```text
Dùng skill book-autopilot + textbook-polish-html hoàn thiện từng chương 1-9 trong ".\work\<slug>": tự lấy metadata & --source từ manifest, soi ảnh rác bằng vision, nối câu bị hình nổi, đổi tên tiếng Việt, không để rác vào vault và vượt đủ 2 gate verify-md & verify-html --offline-strict.
Sau đó dựng HTML offline, cập nhật index.html toàn sách (không làm mất chương cũ) và xuất sạch thành phẩm (.md, .html, images/, index.html phẳng — tuyệt đối không copy file tạm/JSON/PDF) vào "<vault-dir>\Sách\<Category>\<Book Title>", rồi chạy lại verify-md & verify-html --offline-strict kiểm chứng.
```
*(Thay `<vault-dir>\Sách\<Category>\<Book Title>` bằng thư mục sách đích trong Obsidian Vault của bạn; bỏ đoạn xuất sang vault nếu chỉ muốn giữ trong `.\work\<slug>`.)*

### 5. Tự sửa lỗi khi chương bị FAIL `verify-md` hoặc `verify-html`
```text
Dùng skill book-autopilot sửa toàn bộ lỗi gate cho file: "<path\to\chapter.md hoặc .html>"
Sửa đúng nguyên nhân gốc (không xóa hay tóm tắt nội dung), build lại HTML nếu cần, đến khi cả verify-md & verify-html --offline-strict đều PASS 100%.
```

### 6. Xử lý nhanh 1 file PDF lẻ / bài báo kỹ thuật (End-to-End)
```text
Dùng skill book-autopilot chuyển trọn gói file PDF lẻ: "<path\to\paper.pdf>" sang Markdown Obsidian + HTML MathML offline.
Hỏi tôi trước khi mở Colab VM, đảm bảo Active VMs: 0 sau khi xong, soi ảnh rác bằng vision và vượt đủ 2 gate verify-md & verify-html --offline-strict.
```

### 7. Khôi phục & kiểm tra môi trường sau khi cài lại Windows
```text
Dùng skill book-autopilot chạy khôi phục môi trường sau khi cài lại Windows (uv sync, doctor --install-katex, pytest).
Không đọc/in .env và không bật Colab VM; cuối cùng liệt kê ngắn gọn các bước thủ công tôi cần tự làm.
```
