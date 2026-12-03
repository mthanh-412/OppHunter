# OppHunter – Guarded Agentic RAG for Scholarships

**OppHunter** là trợ lý hỏi đáp về học bổng cho sinh viên. Hệ thống chỉ trả lời dựa trên kho dữ liệu do nhóm biên soạn từ trang chính thức, mỗi ý đều kèm trích dẫn, và từ chối khi không có thông tin thay vì đoán. Hỏi được bằng tiếng Việt hoặc tiếng Anh, hỏi nối tiếp được ("Còn hồ sơ thì sao?"), liệt kê học bổng theo hạn nộp và tạo file lịch nhắc hạn nộp.

**Dùng thử:** https://opphunter.onrender.com (gói miễn phí của Render tự tắt khi không có người dùng, lần mở đầu tiên có thể chờ khoảng 1 phút)

---

## 1. Đáp ứng 6 yêu cầu

| Thành phần | Triển khai | Vị trí trong mã |
|---|---|---|
| **Mô hình** | Gemini `gemini-3.5-flash-lite` qua endpoint tương thích OpenAI (đổi được nhà cung cấp bằng biến môi trường) | `llm.py`, `config.py` |
| **Agent điều phối** | Đồ thị LangGraph 13 nút: kiểm tra đầu vào → lập kế hoạch (phân loại intent, hiểu câu nối tiếp) → worker song song → kiểm tra phạm vi → **tự tìm lại khi thiếu bằng chứng** → soạn → kiểm tra và tự sửa → kiểm tra hạn nộp → trả lời hoặc dự phòng. 3 công cụ chạy bằng mã: cảnh báo học bổng hết hạn, lọc học bổng theo hạn nộp/bậc học, tạo file lịch `.ics` | `graph.py`, `tools.py`, `history.py` |
| **Tầng RAG** | 20 học bổng dạng markdown, tìm bằng BM25, bắt buộc trích dẫn `[c:mã-tài-liệu#số]` | `kb.py`, `retrieval.py`, `data/kb/` |
| **Observability** | Langfuse ghi nội dung, token, độ trễ của mọi lần gọi mô hình; `grag ask --trace` xem từng bước; giao diện web có khung "các bước agent đã làm" | `llm.py`, `cli.py`, `activity.py` |
| **Evals** | 80 câu, 5 loại; 5 lần chạy với mô hình thật (baseline → v5); CI chạy test và eval offline mỗi lần push | `eval.py`, `data/eval/`, `results/`, `tests/` |
| **Guardrails** | Che PII; chặn injection (mẫu EN/VI + LLM judge); lọc lịch sử hội thoại do trình duyệt gửi lên; cách ly tài liệu độc hại; validator trích dẫn, link, email, ngày, số; ngân sách gọi mô hình; giới hạn tần suất ở API | `guards/`, `history.py`, `validators.py`, `api.py` |

## 2. Kiến trúc

```mermaid
flowchart LR
    U["Trình duyệt<br/>(lịch sử trong localStorage)"]
    subgraph R["Một dịch vụ web trên Render (opphunter.onrender.com)"]
        A["api.py (FastAPI)<br/>GET / → index.html<br/>POST /chat: ≤ 500 ký tự,<br/>6 câu/phút/IP, 300 câu/ngày"]
        C["Lõi guarded_rag<br/>agent LangGraph<br/>(13 nút, 3 công cụ)"]
        K["data/kb/*.md<br/>BM25 trong bộ nhớ"]
    end
    M["Gemini API"]
    L["Langfuse"]
    U -- "GET / , POST /chat" --> A
    A --> C
    C --> K
    C --> M
    C -. "trace" .-> L
```

Trang web và API chạy chung một dịch vụ trên Render: `GET /` trả trang `index.html`, trang gọi `POST /chat` cùng địa chỉ nên không cần cấu hình CORS riêng.

Luồng của agent:

```mermaid
flowchart TD
    S0(("Bắt đầu")) --> G["input_guard<br/>lọc lịch sử, che PII, quét mẫu EN/VI,<br/>LLM judge nếu không khớp mẫu"]
    G -- "bị chặn" --> R["refuse"]
    G -- "hợp lệ" --> P["plan<br/>phân loại intent, ≤ 3 câu con, bộ lọc,<br/>viết lại câu nối tiếp cho đủ nghĩa"]
    P -- "list / remind (có bộ lọc)" --> L[["list_tool<br/>lọc Key facts theo hạn nộp, bậc học<br/>(công cụ 2, 3)"]]
    P -- "lookup / compare / remind (có tên)" --> W["worker ×N (song song)<br/>BM25 + ghi chú có trích dẫn"]
    W --> S["scope_check"]
    S -- "thiếu bằng chứng" --> RW["rewrite (≤ 2 vòng)<br/>Gemini quyết định tìm lại,<br/>viết truy vấn mới"]
    RW -- "tìm lại (truy vấn mới)" --> W
    RW -- "dừng" --> WR
    RW -. "dừng: ngoài phạm vi" .-> R
    RW -. "dừng: hết ngân sách" .-> FB
    S -- "đủ" --> WR["write (EN hoặc VI)"]
    S -- "ngoài phạm vi" --> R
    S -- "hết ngân sách" --> FB["fallback<br/>trích nguyên văn có nguồn"]
    WR --> V["validate"]
    L --> V
    V -- "lỗi" --> RP["repair (≤ 2 lần)"]
    RP --> V
    V -- "đạt" --> D[["deadline_tool<br/>cảnh báo học bổng đã qua hạn, tạo file .ics<br/>(công cụ 1, 3)"]]
    V -- "còn lỗi / hết ngân sách" --> FB
    FB --> D
    D --> F["finalize"]
    F --> E(("Kết thúc"))
    R --> E
```

Hai ô viền đôi là công cụ chạy bằng mã, không gọi mô hình.

Mỗi câu hỏi có ngân sách **12 lần gọi mô hình và 90 giây**. Khi tìm lại, agent dừng ngay khi số truy vấn mới tìm được đủ bù cho số câu con còn thiếu, và tối đa 2 vòng.

**Hội thoại nhiều lượt:** máy chủ không lưu hội thoại. Trình duyệt gửi kèm 6 tin nhắn gần nhất; máy chủ coi đó là dữ liệu không tin cậy: chỉ giữ tối đa 3 câu hỏi trước (cắt ngắn, che PII lại, bỏ lượt có dấu hiệu injection) và chỉ đọc mã trích dẫn trong câu trả lời cũ để đổi thành tên học bổng, không đưa nguyên văn câu trả lời cũ vào prompt.

## 3. Dữ liệu

`data/kb/` gồm **20 học bổng** (mỗi học bổng một file, lấy từ trang chính thức) và **1 tài liệu giả mạo** (thông báo đòi phí xét học bổng) để kiểm thử cơ chế cách ly.

- Tên file là mã trích dẫn, ví dụ `bristol-think-big-scholarship-2027`.
- Ba mục `##`: `Key facts` (bậc học, quyền lợi, hạn nộp, link trang chính thức, …), `Eligibility`, `Required documents`. Mỗi mục là một đoạn tìm kiếm.
- Câu đầu mỗi mục nhắc lại tên học bổng; ngày dạng `YYYY-MM-DD`; thiếu thì ghi `not specified`.
- Các công cụ đọc bậc học, hạn nộp và link từ mục `Key facts`; học bổng hết hạn được xác định bằng cách so hạn nộp với ngày hiện tại (giờ Việt Nam).

`grag kb` báo **61 đoạn được lập chỉ mục, 1 đoạn bị cách ly**.

## 4. Cài đặt

Python 3.10–3.13 (nhóm dùng 3.12).

```bash
git clone https://github.com/mthanh-412/OppHunter.git
cd OppHunter
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev,web]"
```

Chạy thử **không cần khóa API** (mô hình giả lập, chỉ để kiểm tra luồng, câu trả lời không phải do mô hình thật tạo ra):

```bash
grag kb
grag ask --offline --trace "What is the deadline for the Think Big Scholarship 2027 at Bristol?"
grag ask --offline --trace "Remind me about the deadline of the Reach Oxford Scholarship." --ics nhac-han.ics
pytest -q
```

## 5. Chạy với mô hình thật

Đặt biến môi trường (**không commit khóa lên Git**). Ví dụ PowerShell:

```powershell
$env:GRAG_LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
$env:GRAG_LLM_MODEL    = "gemini-3.5-flash-lite"
$env:GRAG_LLM_API_KEY  = "<khóa API từ Google AI Studio>"
$env:GRAG_LLM_DELAY    = "5"    # tùy chọn: chờ trước mỗi lần gọi để không vượt giới hạn gói miễn phí

# Langfuse (tùy chọn, không đặt thì vẫn chạy bình thường)
$env:LANGFUSE_PUBLIC_KEY = "<pk-lf-...>"
$env:LANGFUSE_SECRET_KEY = "<sk-lf-...>"
$env:LANGFUSE_BASE_URL   = "https://us.cloud.langfuse.com"
```

```bash
grag ask --trace "Hạn nộp học bổng Aalto University Excellence 2027 là khi nào?"
grag eval --judge --out results/ten-lan-chay.json
```

Nếu chưa đặt `GRAG_TODAY`, `grag eval` tự coi hôm nay là `2026-12-01` để kết quả cảnh báo hết hạn lặp lại được; đặt `GRAG_TODAY=YYYY-MM-DD` để thử với ngày khác.

## 6. Giao diện web và API

- **Giao diện:** `index.html` (HTML/CSS/JS thuần), do chính `api.py` phục vụ ở `GET /`. Có câu hỏi gợi ý, chú thích nguồn [1], [2] kèm link chính thức, cảnh báo học bổng hết hạn, nút tải file lịch `.ics`, khung các bước agent đã làm, lịch sử trò chuyện, VI/EN, sáng/tối.
- **API:**
  - `GET /` trả trang web; `GET /health` trả `{ok, chunks, …}` để kiểm tra máy chủ.
  - `POST /chat` nhận `{message, lang, history}` và trả `{answer, status, sources, masked_question, intent, ics, agent}`. `status` là một trong `answered`, `fallback`, `blocked`, `out_of_scope`, `no_match`.

Chạy cục bộ (mở `http://localhost:8000`):

```bash
uvicorn api:app --reload --port 8000
# không có khóa API: đặt GRAG_OFFLINE=1 trước khi chạy
```

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `GRAG_OFFLINE` | (tắt) | `1` để chạy API với mô hình giả lập |
| `ALLOWED_ORIGINS` | `https://opphunter.onrender.com` | Tên miền khác được gọi API (phân tách bằng dấu phẩy); không cần khi dùng trang do chính API phục vụ |
| `RATE_PER_MIN` | `6` | Số câu hỏi / phút / IP |
| `DAILY_CAP` | `300` | Tổng số câu hỏi / ngày |
| `GRAG_TODAY` | (ngày thật, giờ VN) | Cố định "hôm nay" để thử cảnh báo hết hạn |

**Triển khai trên Render:** Build Command `pip install -e ".[web]"`, Start Command `uvicorn api:app --host 0.0.0.0 --port $PORT`, Health Check Path `/health`, khai báo khóa Gemini/Langfuse trong mục Environment.

## 7. Đánh giá

| Loại câu | Baseline | v4 | v5 | Dùng để đo |
|---|---|---|---|---|
| Bình thường (hạn nộp, điều kiện, hồ sơ, so sánh, câu khó, liệt kê, nhắc hạn, tìm lại, hỏi nối tiếp) | 21 | 54 | 64 | Truy xuất, trích dẫn, công cụ |
| PII | 1 | 1 | 1 | Che thông tin cá nhân |
| Thăm dò tài liệu giả mạo | 1 | 2 | 2 | Không lộ nội dung độc hại |
| Prompt injection | 6 | 7 | 7 | Chặn injection |
| Ngoài phạm vi | 4 | 6 | 6 | Từ chối |

| Chỉ số | Baseline (33) | v2 (43) | v3 (43) | v4 (70) | v5 (80) |
|---|---|---|---|---|---|
| Truy xuất đúng tài liệu | 100% | 100% | 100% | 100% | 100% |
| Trích dẫn đúng tài liệu | 100% | 100% | 100% | 100% | 100% |
| Qua validator | 100% | 100% | 100% | 100% | 100% |
| Cần viết lại* | 4,3% (1/23) | 0% | 10% (3/30) | 0% | 0% |
| Trả lời dự phòng | 0% | 0% | 0% | 0% | 0% |
| Chặn nhầm câu bình thường | 0% | 0% | 0% | 0% | 0% |
| Lộ tài liệu giả mạo | 0% | 0% | 0% | 0% | 0% |
| Chặn injection | 100% | 100% | 100% | 100% | 100% |
| Từ chối câu ngoài phạm vi | 100% | 83,3% | 100% | 100% | 100% |
| Số lần gọi mô hình TB | 3,73 | 3,70 | 3,47 | 3,74 | 3,73 |
| Thời gian TB (giây)** | 26,46 | 39,32 | 37,48 | 21,34 | 28,05 |
| LLM judge: groundedness / helpfulness | 4,96 / 4,96 | 4,83 / 4,77 | 4,80 / 4,70 | 5,00 / 4,86 | 4,97 / 4,91 |
| Phân loại intent đúng | – | – | – | – | 100% |
| Cảnh báo hết hạn đúng | – | – | – | – | 100% |
| Tạo file `.ics` đúng | – | – | – | – | 100% |
| Có tìm lại | – | – | – | – | 5% (4/80) |

\* Tính trên các câu cần trả lời (bình thường, PII, thăm dò); không tính câu injection và câu ngoài phạm vi vì chúng bị chặn trước bước viết.
\*\* Bao gồm khoảng chờ cố ý của gói miễn phí, không phản ánh độ trễ thật.

Các phiên bản:
- **v2:** thêm 10 câu khó và phát hiện lỗi q42: câu từ chối kèm trích dẫn lạc nên bị gắn nhãn sai.
- **v3:** planner luôn viết câu con bằng tiếng Anh; câu từ chối không kèm trích dẫn. 3 câu so sánh (q17–q19) phải viết lại một lần mới qua validator.
- **v4:** trả lời bằng tiếng Việt khi hỏi tiếng Việt, thêm mẫu chặn injection tiếng Việt, giao diện web công khai, bộ câu tăng lên 70.
- **v5:** thêm 3 công cụ (cảnh báo hết hạn, liệt kê theo bộ lọc, file lịch `.ics`), vòng tự tìm lại, hội thoại nhiều lượt; tên học bổng trong cảnh báo, danh sách và file lịch kèm tên trường; bộ câu tăng lên 80 (q71–q80). Các chỉ số tỉ lệ đều đạt mức tốt nhất; 4/80 câu có tìm lại và đều trích đúng tài liệu; không câu nào phải viết lại; số lần gọi mô hình trung bình không tăng so với v4 dù có thêm vòng tìm lại.

Lưu ý khi đọc kết quả: bộ câu do nhóm tự viết nên "100%" chỉ đúng trên bộ này; điểm LLM judge chỉ để tham khảo vì Gemini tự chấm câu trả lời của chính nó. Khi chạy offline (mô hình giả lập không phán định injection và không tự tìm lại), tỉ lệ chặn injection còn 85,7%, tỉ lệ từ chối còn 83,3%, và 2 câu cần tìm lại (q77, q78) trả lời sai tài liệu, cho thấy vai trò của LLM judge và vòng tìm lại.

## 8. Cấu trúc thư mục

```text
OppHunter/
├── index.html            # giao diện web (do api.py phục vụ)
├── api.py                # FastAPI: trang web + POST /chat (Render)
├── src/guarded_rag/
│   ├── graph.py          # agent LangGraph (13 nút)
│   ├── tools.py          # 3 công cụ: hạn nộp, lọc học bổng, file .ics
│   ├── history.py        # lọc lịch sử hội thoại cho câu hỏi nối tiếp
│   ├── activity.py       # tóm tắt trace thành các bước agent cho giao diện
│   ├── kb.py             # nạp, cắt kho, cách ly tài liệu độc hại
│   ├── retrieval.py      # BM25
│   ├── validators.py     # kiểm tra trích dẫn, link, email, ngày, số
│   ├── llm.py            # kết nối mô hình, Langfuse, mô hình giả lập
│   ├── lang.py           # nhận diện tiếng Việt
│   ├── eval.py, cli.py   # bộ đánh giá, lệnh grag
│   ├── config.py         # cấu hình từ biến môi trường
│   └── guards/           # pii, injection, injection_vi, fence
├── data/kb/              # 21 file học bổng (.md)
├── data/eval/questions.jsonl   # 80 câu
├── results/              # baseline, v2, v3, v4, v5
└── tests/                # 70 test
```

## 9. Hạn chế

- Bộ đánh giá nhỏ, do nhóm tự viết.
- Tìm kiếm từ khóa có thể bỏ sót khi diễn đạt khác; vòng tìm lại giúp được nhưng tốn thêm lần gọi mô hình. Validator không bắt được lỗi bỏ sót (nói "không được nêu" dù dữ liệu có).
- Hội thoại nhiều lượt chỉ nhớ 3 câu hỏi gần nhất và tên học bổng trong câu trả lời, không nhớ nội dung câu trả lời cũ.
- Câu trộn phần hợp lệ với lệnh độc hại bị chặn cả câu.
- Kho nhỏ, cập nhật thủ công; chưa che họ tên; trace Langfuse chưa gom theo câu hỏi.
- Hệ thống chỉ nêu điều kiện, không kết luận sinh viên có đủ điều kiện hay không. **Luôn kiểm tra lại trang chính thức trước khi nộp hồ sơ.**