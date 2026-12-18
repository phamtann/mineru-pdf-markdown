# Hướng Dẫn Nhanh Thực Chiến — `mineru-pdf-markdown`

Tài liệu tra cứu nhanh (copy-paste PowerShell) cho quy trình 3 tầng: **Modal Serverless L4 / Colab GPU (`book` / `modal` / `colab`) → Dịch mô-đun Antigravity Hydrogen (`$0` API, an toàn 512k via `translate-agent`) hoặc API (`translate`) → Antigravity Neon Skill (`textbook-polish-html`) + Offline MathML HTML**.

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
   uv sync --extra dev --extra modal
   # (Thêm --extra colab nếu muốn dùng thêm Google Colab GPU dự phòng:)
   # uv sync --extra dev --extra modal --extra colab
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

### Bước 2 — Trích xuất Modal Serverless L4 (64p/split) + Dịch mô-đun Antigravity Hydrogen (`$0` API) hoặc API (Tầng 1–2)
Luôn chạy `--dry-run` trước và thử 1–2 chương đầu (`--chapters 1-2`) để kiểm soát chất lượng & chi phí:

**Bước 2a — Trích xuất Stage 1 trên Modal Serverless L4 (mặc định `pages_per_split=64`, tự lưu `<slug>.layout.json`, nhận cả `--to convert` hoặc `--to extract`):**
```powershell
# Preview kế hoạch (không gọi Modal, không tốn tiền):
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-2 --no-appendix `
  --backend modal --tier standard --modal-max-parallel 4 `
  --to extract --dry-run

# Chạy thật (tối đa 4 container L4 song song, tự về 0 sau 90s idle):
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-2 --no-appendix `
  --backend modal --tier standard --modal-max-parallel 4 `
  --to extract
```

**Bước 2b — Dịch Stage 2 không tốn phí API với Antigravity Hydrogen (Mặc định, mô-đun hóa model, chống tràn 512k context):**
```powershell
# 1. Xem model dịch & giới hạn lát cắt 512k đang cấu hình (đổi model mới trong mineru-md.toml hoặc .env, KHÔNG cần sửa code):
& $CLI models list
& $CLI models show translate --json

# 2. Cắt chương thành các lát cắt an toàn <= 60,000 ký tự nguồn (~1-3 chunk / worker 0%-context <25% ngưỡng 512k):
& $CLI translate-agent prepare ".\work\<slug>\chapters\<ch>\<ch>.md" `
  -o "$env:TEMP\mineru_tr_<ch>" --domain digital

# 3. Mỗi lát cắt giao 1 worker Antigravity mới (pin đúng model từ `models show translate`), dịch & kiểm định từng chunk:
& $CLI translate-agent validate "$env:TEMP\mineru_tr_<ch>\chunk_001.en.md" "$env:TEMP\mineru_tr_<ch>\chunk_001.vi.md"

# 4. Gộp sạch vào <ch>.vi.md và cập nhật .pipeline_state.json ($0.00):
& $CLI translate-agent merge "$env:TEMP\mineru_tr_<ch>" -o ".\work\<slug>\chapters\<ch>\<ch>.vi.md"
```

*(Hoặc nếu chạy CLI độc lập ngoài Antigravity bằng API trả phí `deepseek`/`gemini`/`qwen`/`glm`/`<custom-toml>`, chạy `--from translate --to translate --provider deepseek --workers 8 --domain digital --max-cost-usd 5.0 --dry-run` trước khi bỏ `--dry-run`.)*
- **3 quy tắc tiết kiệm chi phí Modal ($30/tháng Starter):** (1) Worker dùng `@app.function` (KHÔNG dùng Sandbox); (2) KHÔNG truyền `region=` (tránh phụ phí vùng); (3) đặt **Spend Limit** (ví dụ `$25–$30/tháng`) trên Modal Dashboard. Container tự tắt sau 90s (`scaledown_window=90`), không tốn tiền khi rảnh.
- **Xoay vòng nhiều tài khoản Modal (`--profile` / `--modal-profile` / `MODAL_PROFILE`):** không cần sửa/xóa token trong `.env` — thêm profile vào `~/.modal.toml` (`modal token set --profile <name>`), **deploy worker 1 lần cho mỗi tài khoản mới** (`& $CLI modal deploy --profile <name>`), rồi truyền `--profile <name>` (trên `modal status|deploy|run`) hoặc `--modal-profile <name>` (trên `convert|pipeline|book run`) hoặc đặt `MODAL_PROFILE=<name>` trong `.env` (dùng `--profile env` để ép quay lại token `.env`).

**Cách B — Google Colab GPU (Dự phòng: 1 VM L4 dùng chung, tự retry 60s khi 503 hoặc fallback A100):**
```powershell
# Preview kế hoạch (không mở VM, không tốn tiền):
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-2 --no-appendix `
  --backend colab --colab-remote --gpu L4 --tier standard `
  --provider deepseek --workers 8 --domain digital --to translate --dry-run

# Chạy thật (1 VM L4 dùng chung -> tự động stop trong finally -> DeepSeek 8 luồng):
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-2 --no-appendix `
  --backend colab --colab-remote --gpu L4 --tier standard `
  --provider deepseek --workers 8 --domain digital --to translate
```
- **Tự động Resume:** mỗi chương có `.done` (tương thích chéo 100% giữa Modal và Colab!) và JSONL checkpoint (DeepSeek) — rớt mạng chỉ cần chạy lại đúng lệnh trên.
- **Giới hạn ngân sách & PDF có mật khẩu:** thêm `--max-cost-usd <usd>` để chặn chi phí LLM vượt ngưỡng; thêm `--password <pw>` cho PDF mã hóa (hỗ trợ trên `modal run`, `colab run`, `convert`, `pipeline`, `book run`).
- **Cờ Colab remote thống nhất:** `--colab-remote` và alias `--remote` đều dùng được đồng nhất trên `convert`, `pipeline`, và `book run`.
- **Chạy lại từ đầu (bỏ qua cache):** thêm `--no-resume`.
- **Chính sách GPU Colab khi gặp HTTP 503:** **LUÔN dùng `--gpu L4`** — khi bị HTTP 503 / thiếu capacity, `mineru-md` tự động chờ 60 giây (`--provision-retry-interval 60`) và thử lại liên tục cho đến khi cấp phát được L4 (hoặc thêm `--fallback-gpu A100` nếu muốn tự chuyển sang A100; **TUYỆT ĐỐI KHÔNG hạ xuống `--gpu T4`**).
- **Domain có sẵn (kèm bảo toàn thuật ngữ 3 tầng):** `digital` *(Thiết kế số, HDL/SystemVerilog/VHDL, Kiến trúc máy tính, RISC-V, Bộ nhớ, Nhúng — như DDCA)* | `vlsi` *(CMOS mức transistor)* | `cs` *(Hệ điều hành, thuật toán, mạng)* | `general` *(tổng quát)* — giữ nguyên thuật ngữ quốc tế Tier A (`minterm`, `pipeline`, `hazard`, `cache`, `latch`, `flip-flop`, `testbench`, ...) và tránh dịch máy gượng ép (có thể bổ sung `--glossary "<file>.yaml"`).

### Bước 3 — Làm sạch trực quan, đối chiếu PDF gốc & đổi tên với Antigravity Neon (Tầng 3)
Mở chat Antigravity (model **Gemini 4 Neon** tự nhận skill `textbook-polish-html`) và dùng **Prompt 3** (cho 1 chương) hoặc **Prompt 4** (cho nhiều chương) ở **Mục 5** bên dưới.
*(Luôn ghép kèm `pdfs\<chapter>.pdf` cho mỗi chương để Neon thực hiện **Neon PDF-Grounded Layout Audit — Step 2.5** mỗi khi radar `layout_anomalies` / `code_box_screenshot` / `no_broken_boolean_tables` / `no_orphan_p_captions` báo động, ưu tiên độ chính xác chuẩn giáo trình hơn tốc độ token. Bảo vệ ngữ cảnh 512k: với **≥3 chương**, dùng `/swarm` để mỗi chương chạy trên 1 worker mới 0%-context theo batch 3–4 chương; nếu chạy đơn agent thì gõ `/compact` sau mỗi 2–3 chương.)*

### Bước 4 — Build HTML MathML Offline, `index.html` & Gate 2 cho toàn sách
Sau khi Neon chỉnh sửa/đổi tên từng chương, chạy lệnh sau để dựng/cập nhật HTML (tự nhận file đã đổi tên `Chương N - ...md` và tự vô hiệu cache nếu bạn vừa sửa tay) + cập nhật `index.html` **mà không xóa các chương đã dựng trước đó**:

```powershell
& $CLI book run --manifest ".\work\<slug>\book_manifest.json" -o ".\work\<slug>" `
  --chapters 1-9 --no-appendix `
  --from build-html --to verify-html --offline-strict --build-index
```

### Bước 5 — Xuất sạch sang Obsidian Vault (`book publish` — Playbook H)
Khi toàn bộ chương trong `.\work\<slug>` đã vượt 2 gate, xuất sạch phẳng (`.md`, `.html`, `images/` tự xử lý trùng tên khác SHA-256, `index.html` phẳng `./<encoded>.html`, kiểm tra snippet CSS + tự hậu kiểm `verify-md --source` & `verify-html --md --offline-strict`):

```powershell
# Xem trước (0 ghi file):
& $CLI book publish ".\work\<slug>" "<vault-dir>\Sách\<Category>\<Book Title>" `
  --theme dark --offline-strict --dry-run

# Chạy thật:
& $CLI book publish ".\work\<slug>" "<vault-dir>\Sách\<Category>\<Book Title>" `
  --theme dark --offline-strict --json-report "$env:TEMP\publish_report.json"
```

---

## 3. Bảng Tra Cứu Nhanh Các Lệnh Lẻ Hay Dùng

| Mục đích | Lệnh PowerShell |
|---|---|
| **Kiểm tra & Deploy Modal L4 (1 lần / mỗi tài khoản)** | `& $CLI modal status --check-deployed` · `& $CLI modal deploy` *(thêm `--profile <name>` để chọn tài khoản trong `~/.modal.toml`)* |
| **Chạy Modal L4 song song cho 1 PDF / thư mục** | `& $CLI modal run ".\pdfs" -o ".\chapters" --tier standard --lang en --max-parallel 4` *(thêm `--profile <name>` nếu xoay tài khoản)* |
| **Convert 1 PDF lẻ trên Modal L4** | `& $CLI convert "ch01.pdf" -o ".\ch01" --backend modal --tier standard --lang en` *(thêm `--modal-profile <name>` nếu cần)* |
| **Chạy Colab GPU cho 1 PDF / thư mục** | `& $CLI colab run ".\pdfs" -o ".\chapters" --gpu L4 --tier standard --lang en` |
| **Convert 1 PDF lẻ trên Colab GPU** | `& $CLI convert "ch01.pdf" -o ".\ch01" --backend colab --colab-remote --gpu L4 --tier standard --lang en` *(alias `--remote`)* |
| **Ước lượng chi phí dịch (0 API call)** | `& $CLI translate "ch01.md" --provider deepseek --domain digital --dry-run` *(domain: `digital\|vlsi\|cs\|general`)* |
| **Dịch 1 chương lẻ (kèm trần chi phí)** | `& $CLI translate "ch01.md" -o "ch01.vi.md" --provider deepseek --workers 8 --domain digital --max-cost-usd 2.0` |
| **Polish tất định (miễn phí, lặp lại được)** | `& $CLI polish "ch01.vi.md" -o "ch01.polished.md" --title "Chương 1: ..." --chapter 1 --json-report "$env:TEMP\polish.json"` |
| **Kiểm toán ảnh gọn + Contact Sheet (dry-run)** | `& $CLI audit-images "ch01.polished.md" --vault-root "<vault>" --flagged-only --contact-sheet "$env:TEMP\audit_sheet.jpg" --json-report "$env:TEMP\audit.json"` *(gồm cờ `code_box_screenshot`)* |
| **Xóa ảnh rác đã soi mắt + gỡ link trong `.md`** | `& $CLI audit-images "ch01.polished.md" --vault-root "<vault>" --apply --delete-junk` |
| **Đổi tên giữ `[[wikilinks]]` (xem trước → áp dụng)** | `& $CLI rename "ch01.polished.md" "Chương 01 - Tên.md" --vault-root "<vault>"` *(thêm `--apply` để chạy thật)* |
| **Gate 1: Kiểm định Markdown** | `& $CLI verify-md "Chương 01 - Tên.md" --source "ch01.md" --vault-root "<vault>"` *(kèm radar cảnh báo `layout_anomalies` & `terminology_calques`)* |
| **Stage 4: Xuất HTML MathML offline tuyệt đối** | `& $CLI build-html "Chương 01 - Tên.md" -o "Chương 01 - Tên.html" --theme dark --offline-strict` *(tự ghép 2 cột `.code-pair` + highlight ngoại tuyến + căn giữa bảng/chú thích)* |
| **Gate 2: Kiểm định HTML & 100% parity** | `& $CLI verify-html "Chương 01 - Tên.html" --md "Chương 01 - Tên.md" --offline-strict` |
| **Xuất sạch toàn sách sang Obsidian Vault** | `& $CLI book publish ".\work\<slug>" "<vault_book_dir>" --theme dark --offline-strict` *(thêm `--dry-run` để xem trước)* |
| **Pipeline 1 chương (từ `polish` → `verify-html`)** | `& $CLI pipeline "ch01.vi.md" -o ".\work\<slug>" --from polish --to verify-html --offline-strict --fail-fast` |
| **Kiểm tra / Tắt khẩn cấp mọi VM Colab** | `& $CLI colab status` · `.\.venv\Scripts\colab.exe sessions` · `.\.venv\Scripts\colab.exe stop --all` |

---

## 4. Checklist An Toàn & Xử Lý Sự Cố Nhanh

- **Không rò rỉ Compute Units (CU):**
  - Mặc định `colab run` / `book run` **luôn tự `colab stop`** kể cả khi lỗi hoặc nhấn `Ctrl+C` (chỉ giữ VM khi bạn cố tình truyền `--keep-session`).
  - Sau mỗi phiên chạy Colab, kiểm tra lại `& $CLI colab status` (`Active VMs` phải là `0`). Nếu còn VM treo → `.\.venv\Scripts\colab.exe stop --all`.
- **Giữ sạch 100% Obsidian Vault:**
  - KaTeX luôn nằm ở `%LOCALAPPDATA%\mineru-pdf-markdown\katex` — **không bao giờ tạo `node_modules` trong vault**.
  - Mọi `--json-report` và `--contact-sheet` luôn ghi ra `$env:TEMP\...` (ngoài vault). Khi chạy trên file nằm trong vault (có `.obsidian`), cả `.pipeline_state.json` lẫn checkpoint `.*.jsonl` (`.translate.jsonl`/`.fix.jsonl`/`.llm_polish.jsonl`) tự động chuyển ra cache ngoài vault (hoặc chỉ định `--state-dir "$env:TEMP\state"`).
  - Không commit `.env` hoặc thư mục dựng sách tạm (`.gitignore` đã chặn `.env`, `.env.*`, `.venv/`, `work/`, `.pipeline_state.json`, `.done`, `.*.jsonl`).
- **Bảo vệ giới hạn ngữ cảnh 512k (Context-Budget):**
  - Với sách **≥3 chương**, luôn dùng `/swarm` (1 worker mới 0%-context cho từng chương, chạy song song từng batch 3–4 chương và kết thúc ngay sau khi xong) thay vì xử lý tuần tự trong một phiên duy nhất; nếu chạy đơn agent thì gõ `/compact` sau mỗi 2–3 chương.
  - Chỉ đọc JSON report gọn (`audit-images --flagged-only --contact-sheet "$env:TEMP\audit_sheet.jpg"`) và cửa sổ dòng (±25 dòng) quanh vị trí lỗi/hình nổi, rồi soi vision trực tiếp contact sheet các ảnh gắn cờ (`tiny_icon`, `blank`, `badge_icon`, `near_duplicate`, `junk_candidates`, `code_box_screenshot`).
- **Tối ưu hiển thị & kiểm định mới (HTML/Code/Bảng & PDF-Grounded Layout Audit):**
  - `build-html` tự động ghép cặp code song ngữ (`systemverilog`+`vhdl`, `c`+`riscv`) thành bố cục 2 cột `.code-pair` kèm tô màu cú pháp 100% ngoại tuyến, tự căn giữa bảng gọn + kẻ dọc cột và căn giữa chú thích (cố ý không nuốt chú thích thứ 2 vào `$$...$$` hay bảng để chú thích đặt nhầm luôn lộ rõ ở Gate 2).
  - Hai cổng kiểm định tự bắt lỗi thẻ HTML rò rỉ/bị escape (`no_raw_html_inline_tags`, `no_escaped_html_tags`), chú thích `<p>` mồ côi (`no_orphan_p_captions`), bảng Boolean mất dấu phủ định (`no_broken_boolean_tables`), cảnh báo dịch máy sai thuật ngữ (`terminology_calques`), và radar cảnh báo bố cục không phá hủy **`layout_anomalies`** (Gate 1 `verify-md`: chú thích liên tiếp thiếu ảnh/bảng, bảng liên tiếp thiếu chú thích, lệch thứ tự `Hình`/`Bảng`, thước bit `31 30 ... 0` tách rời, văn xuôi kẹp giữa ảnh và chú thích).
  - **Neon PDF-Grounded Layout Audit (Step 2.5):** khi `layout_anomalies`, `code_box_screenshot`, `no_broken_boolean_tables` hoặc `no_orphan_p_captions` báo động trên các sách nhiều cột/cột lề phức tạp, Neon mở trực tiếp trang tương ứng trong `pdfs/<chapter>.pdf` để khôi phục đúng thứ tự đọc, sửa lỗi OCR chữ số/dấu gạch ngang phủ định, và quyết định giữ bảng GFM hay cắt ảnh PDF-crop.
- **Xử lý sự cố thường gặp:**
  - *Rớt mạng / cắt cụt giữa chừng khi dịch:* chạy lại đúng lệnh `translate` hoặc `book run` (không dùng `--no-resume`) — hệ thống giữ checkpoint các chunk đã đạt chuẩn và chỉ dịch lại phần thiếu/lỗi.
  - *Sửa tay `.md` xong build HTML lại:* chỉ cần chạy lại `build-html` hoặc `book run --from build-html --to verify-html` — SHA-256 thay đổi sẽ tự động bỏ cache cũ và dựng HTML mới.
  - *`verify-md` báo thiếu mục (`section_continuity`) hoặc thiếu ảnh:* đối chiếu với `--source` (bản tiếng Anh Stage 1), bổ sung phần thiếu rồi chạy lại `verify-md` đến khi `PASS` (exit code `0`) mới sang `build-html`.

---

## 5. Bộ Prompt Mẫu "Nhập 1 Lần" Trên Antigravity (Zero-Repeat)

Mở workspace `<repo-dir>` trên Antigravity — 2 skill **`book-autopilot`** (điều phối toàn vòng đời) và **`textbook-polish-html`** (làm sạch trực quan Stage 3–4) được nạp tự động. Bạn chỉ cần dán **đúng 1 đường dẫn** — Antigravity tự suy luận `book_manifest.json`, bản gốc `--source`, `vault_root`, metadata frontmatter, kiểm tra trạng thái Modal (`modal status`) / Colab (`Active VMs: 0`), và luôn dừng hỏi xác nhận trước khi gọi Modal L4 / mở VM Colab / gọi API tốn tiền.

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
Sau đó dựng HTML offline, cập nhật index.html toàn sách (không làm mất chương cũ) và xuất sạch sang "<vault-dir>\Sách\<Category>\<Book Title>" bằng lệnh `mineru-md book publish` (--offline-strict, tự xử lý trùng ảnh SHA-256, sinh index.html phẳng, kiểm tra snippet CSS và hậu kiểm verify-md --source + verify-html --md --offline-strict).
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
Hỏi tôi xác nhận trước khi chạy Modal Serverless L4 (hoặc mở Colab L4 VM, đảm bảo Active VMs: 0 sau khi xong), soi ảnh rác bằng vision (audit-images --flagged-only --contact-sheet) và vượt đủ 2 gate verify-md & verify-html --offline-strict.
```

### 7. Khôi phục & kiểm tra môi trường sau khi cài lại Windows
```text
Dùng skill book-autopilot chạy khôi phục môi trường sau khi cài lại Windows (uv sync --extra dev --extra modal, doctor --install-katex, pytest).
Không đọc/in .env, không deploy/gọi Modal L4 và không bật Colab VM; cuối cùng liệt kê ngắn gọn các bước thủ công tôi cần tự làm.
```
