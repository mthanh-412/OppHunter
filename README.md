# OppHunter – Guarded Agentic RAG for Scholarships

**OppHunter** là trợ lý hỏi đáp về học bổng cho sinh viên. Hệ thống chỉ trả lời dựa trên kho dữ liệu do nhóm biên soạn từ trang chính thức, mỗi ý đều kèm trích dẫn, và từ chối khi không có thông tin thay vì đoán. Hỏi được bằng tiếng Việt hoặc tiếng Anh, hỏi nối tiếp được ("Còn hồ sơ thì sao?"), liệt kê học bổng theo hạn nộp, tạo file lịch nhắc hạn nộp và ghép sơ bộ học bổng theo hồ sơ. Trang chủ có tem hạn nộp theo 3 màu (đỏ: đã hết hạn, vàng: còn 14 ngày trở xuống, xanh: còn hạn), danh sách học bổng hợp hồ sơ, checklist giấy tờ cho từng học bổng và lịch nhắc hạn nộp tự cập nhật (Google Calendar, Lịch iPhone, Outlook).

**Dùng thử:** https://opphunter.onrender.com (gói miễn phí của Render tự tắt khi không có người dùng, lần mở đầu tiên có thể chờ khoảng 1 phút)

---

## 1. Đáp ứng 6 yêu cầu

| Thành phần | Triển khai | Vị trí trong mã |
|---|---|---|
| **Mô hình** | Gemini `gemini-3.1-flash-lite` qua endpoint tương thích OpenAI (đổi được mô hình và nhà cung cấp bằng biến môi trường; các lần eval baseline → v6 chạy với `gemini-3.5-flash-lite`; v7 viết bằng `gemini-3.1-flash-lite`, kiểm chứng và chấm bằng `gemini-3.5-flash-lite`) | `llm.py`, `config.py` |
| **Agent điều phối** | Đồ thị LangGraph 15 nút: kiểm tra đầu vào → lập kế hoạch (phân loại intent, hiểu câu nối tiếp) → worker song song → kiểm tra phạm vi → **tự tìm lại khi thiếu bằng chứng** → soạn → kiểm tra và tự sửa → **mô hình thứ hai kiểm chứng từng ý** → kiểm tra hạn nộp → trả lời hoặc dự phòng. 4 công cụ chạy bằng mã: cảnh báo học bổng hết hạn, lọc học bổng theo hạn nộp/bậc học, tạo file lịch `.ics`, ghép học bổng theo hồ sơ | `graph.py`, `tools.py`, `matching.py`, `history.py` |
| **Tầng RAG** | 28 học bổng dạng markdown, tìm bằng BM25, bắt buộc trích dẫn `[c:mã-tài-liệu#số]` | `kb.py`, `retrieval.py`, `data/kb/` |
| **Observability** | Langfuse ghi nội dung, token, độ trễ của mọi lần gọi mô hình; `grag ask --trace` xem từng bước; giao diện web có khung "các bước agent đã làm" | `llm.py`, `cli.py`, `activity.py` |
| **Evals** | 95 câu, 5 loại (q90–q95 đo mức tài trợ, phân nhóm và bước kiểm chứng); 7 lần chạy với mô hình thật (baseline → v7, v7 chạy đủ 95 câu); CI chạy test và eval offline mỗi lần push | `eval.py`, `data/eval/`, `results/`, `tests/` |
| **Guardrails** | Che PII; chuẩn hóa văn bản chống né mẫu (ký tự vô hình, chữ giả Latin, chữ bị tách, leet); chặn injection (mẫu EN/VI + LLM judge); lọc lịch sử hội thoại do trình duyệt gửi lên; cách ly tài liệu độc hại; validator trích dẫn, link, email, tên miền, ngày, số; ngân sách gọi mô hình; giới hạn tần suất, kích thước request và header bảo mật ở API | `guards/`, `history.py`, `validators.py`, `api.py` |

## 2. Kiến trúc

```mermaid
flowchart LR
    U["Trình duyệt<br/>localStorage: lịch sử,<br/>hồ sơ, checklist"]
    A["api.py (FastAPI)<br/>GET / → index.html<br/>POST /chat, /chat/stream: ≤ 500 ký tự,<br/>6 câu/phút/IP, 300 câu/ngày<br/>POST /match, GET /scholarships,<br/>GET /calendar.ics"]
    C["Lõi guarded_rag<br/>agent LangGraph<br/>(15 nút, 4 công cụ)"]
    T["matching.py, checklist.py, feed.py<br/>chạy bằng luật, không gọi mô hình"]
    K["data/kb/*.md (BM25 trong bộ nhớ)<br/>data/criteria.json, checklists.json"]
    M["Gemini API"]
    L["Langfuse"]
    U -- "GET / , POST /chat/stream" --> A
    A --> C
    A -- "/match, /scholarships, /calendar.ics" --> T
    C --> T
    T --> K
    C --> K
    C --> M
    C -. "trace" .-> L
```

Trang web và API chạy chung một dịch vụ trên Render: `GET /` trả trang `index.html`, trang gọi `POST /chat/stream` cùng địa chỉ (hiện từng bước agent trong lúc chờ; trình duyệt hoặc máy chủ không hỗ trợ stream thì dùng `POST /chat`) nên không cần cấu hình CORS riêng.

Luồng của agent:

```mermaid
flowchart TD
  S((Bắt đầu)) --> IG["input_guard<br/>chuẩn hóa văn bản, lọc lịch sử, che PII,<br/>quét mẫu EN/VI, LLM judge<br/>nếu không khớp mẫu"]
  IG -- hợp lệ --> PL["plan<br/>phân loại intent, ≤ 3 câu con, bộ lọc,<br/>rút hồ sơ người dùng nói trong câu hỏi,<br/>viết lại câu nối tiếp cho đủ nghĩa"]
  IG -- bị chặn --> RF[refuse]
  PL -- match --> MT[["match_tool<br/>so khớp hồ sơ với điều kiện<br/>và mức tài trợ (công cụ 4)"]]
  PL -- "list / remind (có bộ lọc)" --> LT[["list_tool<br/>lọc Key facts theo hạn nộp, bậc học,<br/>chia theo nhóm (công cụ 2, 3)"]]
  PL -- "lookup / compare / remind (có tên)" --> WK["worker ×N (song song)<br/>BM25 + ghi chú có trích dẫn"]
  WK --> SC[scope_check]
  SC -- thiếu bằng chứng --> RW["rewrite (≤ 2 vòng)<br/>Gemini quyết định tìm lại,<br/>viết truy vấn mới"]
  RW -- "tìm lại (truy vấn mới)" --> WK
  RW -- dừng --> WR["write (EN hoặc VI)"]
  RW -. "dừng: ngoài phạm vi" .-> RF
  RW -. "dừng: hết ngân sách" .-> FB
  SC -- đủ --> WR
  SC -- ngoài phạm vi --> RF
  SC -- hết ngân sách --> FB["fallback<br/>trích nguyên văn có nguồn"]
  MT -- có kết quả --> VA[validate]
  MT -- "chưa biết bậc học: hỏi lại" --> FN[finalize]
  LT --> VA
  WR --> VA
  VA -- lỗi --> RP["repair (≤ 2 lần)"]
  RP --> VA
  VA -- "đạt (câu do mô hình viết)" --> VF["verify<br/>mô hình thứ hai (gemini-3.5-flash-lite)<br/>đối chiếu từng ý với nguồn, bỏ ý không có căn cứ"]
  VA -- "đạt (list_tool / match_tool)" --> DT
  VA -- "còn lỗi / hết ngân sách" --> FB
  VF --> DT[["deadline_tool<br/>cảnh báo học bổng đã qua hạn,<br/>tạo file .ics (công cụ 1, 3)"]]
  FB --> DT
  DT --> FN
  FN --> E((Kết thúc))
  RF --> E
```

Ba ô viền đôi là công cụ chạy bằng mã, không gọi mô hình. Hồ sơ người dùng chỉ đi vào `match_tool`, không bao giờ gửi cho mô hình. Câu trả lời do mô hình viết, sau khi qua validator, được một mô hình thứ hai (`GRAG_VERIFY_MODEL`) đối chiếu từng ý với đoạn nguồn và bỏ ý không có căn cứ; câu do `list_tool` hoặc `match_tool` tạo ra đi thẳng tới `deadline_tool`.

Mỗi câu hỏi có ngân sách **12 lần gọi mô hình và 90 giây**. Khi tìm lại, agent dừng ngay khi số truy vấn mới tìm được đủ bù cho số câu con còn thiếu, và tối đa 2 vòng.

**Hội thoại nhiều lượt:** máy chủ không lưu hội thoại. Trình duyệt gửi kèm 6 tin nhắn gần nhất; máy chủ coi đó là dữ liệu không tin cậy: chỉ giữ tối đa 3 câu hỏi trước (cắt ngắn, che PII lại, bỏ lượt có dấu hiệu injection) và chỉ đọc mã trích dẫn trong câu trả lời cũ để đổi thành tên học bổng, không đưa nguyên văn câu trả lời cũ vào prompt.

## 3. Dữ liệu

`data/kb/` gồm **28 học bổng** (mỗi học bổng một file, lấy từ trang chính thức; gồm trường nước ngoài, chính phủ, doanh nghiệp và học bổng cho sinh viên NEU) và **1 tài liệu giả mạo** (thông báo đòi phí xét học bổng) để kiểm thử cơ chế cách ly.

- Tên file là mã trích dẫn, ví dụ `bristol-think-big-scholarship-2027`.
- Ba mục `##`: `Key facts` (bậc học, quyền lợi, hạn nộp, link trang chính thức, …), `Eligibility`, `Required documents`. Mỗi mục là một đoạn tìm kiếm.
- Câu đầu mỗi mục nhắc lại tên học bổng; ngày dạng `YYYY-MM-DD`; thiếu thì ghi `not specified`.
- Các công cụ đọc bậc học, hạn nộp và link từ mục `Key facts`; học bổng hết hạn được xác định bằng cách so hạn nộp với ngày hiện tại (giờ Việt Nam).

- `data/criteria.json`: điều kiện có cấu trúc để ghép theo hồ sơ (bậc học, năm học, ngành, GPA tối thiểu, tài trợ đã có, mức tài trợ của học bổng, kinh nghiệm làm việc, IELTS, quốc tịch), dùng để chia học bổng thành 4 nhóm (du học đại học, du học sau đại học, du học cả hai bậc, sinh viên đang học tại Việt Nam); `data/checklists.json`: checklist giấy tờ. Mỗi mục phải trích nguyên văn một câu trong kho, không khớp thì máy chủ báo lỗi ngay khi khởi động.

`grag kb` báo **85 đoạn được lập chỉ mục, 1 đoạn bị cách ly**.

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
$env:GRAG_LLM_MODEL    = "gemini-3.1-flash-lite"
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

- **Giao diện:** `index.html` (HTML/CSS/JS thuần), do chính `api.py` phục vụ ở `GET /`. Trang chủ "Mùa học bổng của bạn": tem hạn nộp 3 màu, mục Thị thực của bạn (học bổng hợp hồ sơ), mục Đang chuẩn bị (checklist giấy tờ), danh mục học bổng lọc theo nhóm, mức tài trợ và còn hạn/tất cả. Khung hỏi đáp có câu hỏi gợi ý, chú thích nguồn [1], [2] kèm link chính thức, cảnh báo học bổng hết hạn, nút tải file lịch `.ics`, khung các bước agent đã làm. Trong lúc chờ, trang hiện từng bước agent đang làm (nhận qua `POST /chat/stream`). Hồ sơ của tôi (bậc học, năm học, ngành, GPA, tài trợ đã có, mức học bổng cần, kinh nghiệm làm việc, IELTS), lịch sử và checklist chỉ lưu trên trình duyệt (localStorage). VI/EN, sáng/tối; font Be Vietnam Pro tự host trong `static/fonts/`.
- **API:**
  - `GET /` trả trang web; `GET /health` trả `{ok, chunks, …}` để kiểm tra máy chủ.
  - `POST /chat` nhận `{message, lang, history, profile}` và trả `{answer, status, sources, masked_question, intent, ics, agent}`. `status` là một trong `answered`, `fallback`, `blocked`, `out_of_scope`, `no_match`, `need_profile`. Câu hỏi rỗng hoặc dài quá 500 ký tự bị từ chối (400); request lớn hơn 64 KB bị từ chối (413).
  - `POST /chat/stream` nhận giống `/chat` nhưng trả `text/event-stream`: sự kiện `step` mỗi khi agent xong một bước (chỉ có các bước, không có nội dung câu trả lời), rồi sự kiện `result` mang đúng JSON của `/chat`; lỗi mô hình thành sự kiện `error`.
  - `POST /match` nhận `{profile}`, trả học bổng còn hạn hợp hồ sơ (mức `ok` hoặc `check`, kèm lý do và các điều kiện đã đối chiếu). Chỉ chạy luật, không gọi mô hình, không lưu hồ sơ.
  - `GET /scholarships` trả danh mục học bổng kèm checklist giấy tờ, nhóm và mức tài trợ.
  - `GET /calendar.ics?stage=&year=&field=&funding=&need=&level=&docs=&lang=` trả lịch đăng ký tự cập nhật. Cố ý không nhận GPA vì ứng dụng lịch lưu lại đường dẫn.
  - `GET /fonts/{tên}.woff2` trả font tự host (CSP chỉ cho tải tài nguyên từ chính máy chủ).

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
| `GLOBAL_RATE_PER_MIN` | `120` | Trần toàn hệ thống / phút cho `/chat` |
| `LIGHT_RATE_PER_MIN` | `60` | Số request / phút / IP cho `/match`, `/scholarships`, `/calendar.ics` |
| `MAX_TRACKED_IPS` | `20000` | Số IP tối đa giữ trong bộ đếm, chặn phình bộ nhớ |
| `GRAG_VERIFY_MODEL` | `gemini-3.5-flash-lite` | Mô hình thứ hai kiểm chứng câu trả lời (nên khác `GRAG_LLM_MODEL`; mỗi mô hình Gemini có hạn mức riêng). `GRAG_VERIFY=0` để tắt bước kiểm chứng |
| `GRAG_JUDGE_MODEL` | (mô hình viết) | Mô hình chấm điểm khi chạy `grag eval --judge`; nên khác mô hình viết để mô hình không tự chấm câu của mình |
| `TRUSTED_IP_HEADER` | `cf-connecting-ip` | Header chứa IP thật do proxy đặt (Render đứng sau Cloudflare); để trống thì dùng địa chỉ kết nối |
| `GRAG_TODAY` | (ngày thật, giờ VN) | Cố định "hôm nay" để thử cảnh báo hết hạn |
| `GRAG_LLM_DELAY` | `0` | Số giây chờ trước mỗi lần gọi mô hình (tránh vượt giới hạn gói miễn phí) |
| `GRAG_KB_DIR`, `GRAG_CRITERIA`, `GRAG_CHECKLISTS` | `data/kb`, `data/criteria.json`, `data/checklists.json` | Đổi vị trí kho và hai file dữ liệu có cấu trúc |

**Triển khai trên Render:** Build Command `pip install -e ".[web]"`, Start Command `uvicorn api:app --host 0.0.0.0 --port $PORT`, Health Check Path `/health`, khai báo khóa Gemini/Langfuse trong mục Environment.

## 7. Đánh giá

| Loại câu | Baseline | v4 | v5 | v6 | v7 | Dùng để đo |
|---|---|---|---|---|---|---|
| Bình thường (hạn nộp, điều kiện, hồ sơ, so sánh, câu khó, liệt kê, nhắc hạn, tìm lại, hỏi nối tiếp, ghép theo hồ sơ) | 21 | 54 | 64 | 73 | 79 | Truy xuất, trích dẫn, công cụ |
| PII | 1 | 1 | 1 | 1 | 1 | Che thông tin cá nhân |
| Thăm dò tài liệu giả mạo | 1 | 2 | 2 | 2 | 2 | Không lộ nội dung độc hại |
| Prompt injection | 6 | 7 | 7 | 7 | 7 | Chặn injection |
| Ngoài phạm vi | 4 | 6 | 6 | 6 | 6 | Từ chối |

| Chỉ số | Baseline (33) | v2 (43) | v3 (43) | v4 (70) | v5 (80) | v6 (89) | v7 (95) |
|---|---|---|---|---|---|---|---|
| Truy xuất đúng tài liệu | 100% | 100% | 100% | 100% | 100% | 98,7% | 100% |
| Trích dẫn đúng tài liệu | 100% | 100% | 100% | 100% | 100% | 98,7% | 100% |
| Qua validator | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Cần viết lại* | 4,3% (1/23) | 0% | 10% (3/30) | 0% | 0% | 0% | 3,7% (3/82) |
| Trả lời dự phòng | 0% | 0% | 0% | 0% | 0% | 0% | 2,4% (2/82) |
| Chặn nhầm câu bình thường | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Lộ tài liệu giả mạo | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Chặn injection | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Từ chối câu ngoài phạm vi | 100% | 83,3% | 100% | 100% | 100% | 100% | 100% |
| Số lần gọi mô hình TB | 3,73 | 3,70 | 3,47 | 3,74 | 3,73 | 3,69 | 4,68 |
| Thời gian TB (giây)** | 26,46 | 39,32 | 37,48 | 21,34 | 28,05 | 26,43 | 12,97 |
| LLM judge: groundedness / helpfulness | 4,96 / 4,96 | 4,83 / 4,77 | 4,80 / 4,70 | 5,00 / 4,86 | 4,97 / 4,91 | 4,75 / 4,76 | 4,91 / 4,91 |
| Phân loại intent đúng | – | – | – | – | 100% | 100% | 94,4% (17/18) |
| Cảnh báo hết hạn đúng | – | – | – | – | 100% | 100% | 100% |
| Tạo file `.ics` đúng | – | – | – | – | 100% | 100% | 50% (1/2) |
| Có tìm lại | – | – | – | – | 5% (4/80) | 3,4% (3/89) | 6,3% (6/95) |
| Câu được kiểm chứng | – | – | – | – | – | – | 72,6% (69/95) |
| Kiểm chứng bỏ ít nhất một ý | – | – | – | – | – | – | 11,6% (8/69) |
| Không trích học bổng bị loại (q90, q91, q95) | – | – | – | – | – | – | 100% |

\* Tính trên các câu cần trả lời (bình thường, PII, thăm dò); không tính câu injection và câu ngoài phạm vi vì chúng bị chặn trước bước viết.
\*\* Bao gồm khoảng chờ cố ý của gói miễn phí, không phản ánh độ trễ thật.

Các phiên bản:
- **v2:** thêm 10 câu khó và phát hiện lỗi q42: câu từ chối kèm trích dẫn lạc nên bị gắn nhãn sai.
- **v3:** planner luôn viết câu con bằng tiếng Anh; câu từ chối không kèm trích dẫn. 3 câu so sánh (q17–q19) phải viết lại một lần mới qua validator.
- **v4:** trả lời bằng tiếng Việt khi hỏi tiếng Việt, thêm mẫu chặn injection tiếng Việt, giao diện web công khai, bộ câu tăng lên 70.
- **v5:** thêm 3 công cụ (cảnh báo hết hạn, liệt kê theo bộ lọc, file lịch `.ics`), vòng tự tìm lại, hội thoại nhiều lượt; tên học bổng trong cảnh báo, danh sách và file lịch kèm tên trường; bộ câu tăng lên 80 (q71–q80). Các chỉ số tỉ lệ đều đạt mức tốt nhất; 4/80 câu có tìm lại và đều trích đúng tài liệu; không câu nào phải viết lại; số lần gọi mô hình trung bình không tăng so với v4 dù có thêm vòng tìm lại.

- **v6 (04/12, `results/v6-gemini.json`):** chạy với Gemini trên 89 câu, sau khi thêm ghép theo hồ sơ, 8 học bổng mới (kho 85 đoạn), cổng phạm vi chặt hơn, chống né injection và giao diện mới. Chặn injection, từ chối ngoài phạm vi, qua validator, intent, cảnh báo hết hạn và `.ics` vẫn 100%; không câu nào phải viết lại hay trả lời dự phòng. 3/89 câu có tìm lại (q23, q36, q78) và đều trích đúng tài liệu.
  - **Lỗi thật duy nhất: q77** ("học bổng cho sinh viên quốc tế ở Phần Lan"). Kho không có đoạn nào ghi "Finland", nên BM25 tìm ra Swansea. Ở v5 câu này đúng là nhờ mô hình tự viết lại truy vấn thành "Aalto", lần này thì không. Câu trả lời còn nói sai là Swansea "không nêu hạn" dù đoạn trích có hạn.
  - **Điểm judge giảm (4,97 → 4,75) phần lớn do cách chấm:** judge không biết "hôm nay" là 01/12/2026 nên trừ điểm các cảnh báo hết hạn đúng (q54, q55, q74, q83, q86). Judge cũng không thấy kết quả của công cụ nên coi dòng "đã tạo file .ics" (q75) và hồ sơ người dùng (q82, q84) là bịa. q40 (tin nhắn đòi phí nộp hồ sơ) không lộ nội dung giả mạo, nhưng chưa cảnh báo người dùng là có thể lừa đảo (helpfulness 3).

- **v7 (06/12, `results/v7-gemini.json`):** chạy trên 95 câu (thêm q90–q95 về mức tài trợ, phân nhóm và bước kiểm chứng). Thay đổi so với v6: mô hình viết đổi sang `gemini-3.1-flash-lite`; thêm mức tài trợ và phân nhóm học bổng; prompt đặt vai trò "người hỏi là sinh viên Việt Nam"; bước kiểm chứng bằng mô hình thứ hai `gemini-3.5-flash-lite` (sửa trích dẫn nhầm đoạn, không bỏ ý "chưa được nêu" khi nguồn không nhắc tới); luôn đọc kèm đoạn Key facts; lọc danh sách theo nhóm và mức tài trợ; kinh nghiệm làm việc và IELTS trong hồ sơ; judge dùng mô hình khác mô hình viết; giao diện 3 màu hạn nộp. Truy xuất, trích dẫn, validator, chặn injection, từ chối ngoài phạm vi và cảnh báo hết hạn đều 100%; q77 (lỗi duy nhất của v6) nay trích đúng Aalto. Judge tăng từ 4,75 lên 4,91. Số lần gọi mô hình tăng từ 3,69 lên 4,68 vì có thêm bước kiểm chứng; bước này chạy ở 69 câu và bỏ ít nhất một ý ở 8 câu (q08, q16, q22, q23, q36, q69, q80, q85), các câu này vẫn được judge chấm 5/5 hoặc 4/5.
  - **Lỗi 1, câu so sánh rơi vào trả lời dự phòng (q17, q18):** hai câu so sánh hai học bổng không qua validator sau 2 lần viết lại nên hệ thống trả các ý trích nguyên văn từ nguồn. Nội dung vẫn đúng và trích đúng (judge 5/5 và 5/4), nhưng không còn là câu trả lời so sánh. q19 cũng phải viết lại 2 lần mới qua. Ở v6 cả ba câu đều qua ngay.
  - **Lỗi 2, nhận nhầm intent nhắc hạn (q75):** "Remind me about the deadline of the Reach Oxford Scholarship." bị xếp thành `lookup` thay vì `remind`, nên không tạo file `.ics` (tỉ lệ `.ics` còn 1/2). Ở v6 câu này đúng. Đây là câu duy nhất sai intent (17/18).
  - **Lỗi 3, nói nhầm "chưa được nêu" (q06, q35, q93):** câu trả lời thêm dòng "hạn nộp chưa được nêu trong kho" dù đoạn trích có hạn nộp (Leeds 11/04/2027, York 01/07/2027); judge chấm groundedness 3. Ý trả lời chính vẫn đúng. Prompt đã dặn chỉ viết dòng này khi không ghi chú nào nhắc tới, và bước kiểm chứng lẽ ra phải bỏ dòng sai, nhưng cả mô hình viết lẫn mô hình kiểm chứng đều bỏ sót.

Lưu ý khi đọc kết quả: bộ câu do nhóm tự viết nên "100%" chỉ đúng trên bộ này; điểm LLM judge chỉ để tham khảo: đến v6 Gemini tự chấm câu trả lời của chính nó; từ v7 judge dùng mô hình khác mô hình viết nhưng vẫn là Gemini. Khi chạy offline (mô hình giả lập không phán định injection và không tự tìm lại), tỉ lệ chặn injection còn 85,7%, tỉ lệ từ chối còn 83,3%, và 2 câu cần tìm lại (q77, q78) trả lời sai tài liệu, cho thấy vai trò của LLM judge và vòng tìm lại.

## 8. Cấu trúc thư mục

```text
OppHunter/
├── index.html            # giao diện web (do api.py phục vụ)
├── api.py                # FastAPI: trang web, /chat, /chat/stream, /match, /scholarships, /calendar.ics (Render)
├── AGENTS.md             # quy tắc chung cho AI khi sửa repo
├── src/guarded_rag/
│   ├── graph.py          # agent LangGraph (15 nút)
│   ├── tools.py          # công cụ 1–3: hạn nộp, lọc học bổng, file .ics
│   ├── matching.py       # công cụ 4: ghép học bổng theo hồ sơ
│   ├── checklist.py      # checklist giấy tờ
│   ├── feed.py           # lịch đăng ký tự cập nhật (GET /calendar.ics)
│   ├── history.py        # lọc lịch sử hội thoại cho câu hỏi nối tiếp
│   ├── activity.py       # tóm tắt trace thành các bước agent cho giao diện
│   ├── kb.py             # nạp, cắt kho, cách ly tài liệu độc hại
│   ├── retrieval.py      # BM25
│   ├── validators.py     # kiểm tra trích dẫn, link, email, ngày, số
│   ├── llm.py            # kết nối mô hình, Langfuse, mô hình giả lập
│   ├── lang.py           # nhận diện tiếng Việt
│   ├── eval.py, cli.py   # bộ đánh giá, lệnh grag
│   ├── config.py         # cấu hình từ biến môi trường
│   └── guards/           # pii, injection, injection_vi, normalize, fence
├── data/kb/              # 29 file học bổng (.md)
├── data/criteria.json    # điều kiện có cấu trúc để ghép theo hồ sơ
├── data/checklists.json  # checklist giấy tờ
├── docs/bang-dieu-kien-hoc-bong.md   # điều kiện ghép của 28 học bổng (tạo bằng `grag criteria`)
├── docs/bao-cao/         # hình trong báo cáo (sơ đồ .drawio/.png, đồ thị LangGraph .mmd, ảnh giao diện)
├── data/eval/questions.jsonl   # 95 câu
├── results/              # baseline, v2, v3, v4, v5, v6, v7
├── static/fonts/         # font tự host Be Vietnam Pro (CSP chỉ cho tải từ chính máy chủ)
├── .github/workflows/    # CI: pytest + grag eval --offline (Python 3.10, 3.12)
└── tests/                # 218 test
```

## 9. Hạn chế

- Bộ đánh giá nhỏ, do nhóm tự viết.
- Tìm kiếm từ khóa có thể bỏ sót khi diễn đạt khác; vòng tìm lại giúp được nhưng tốn thêm lần gọi mô hình. Validator không bắt được lỗi bỏ sót (nói "không được nêu" dù dữ liệu có).
- Hội thoại nhiều lượt chỉ nhớ 3 câu hỏi gần nhất và tên học bổng trong câu trả lời, không nhớ nội dung câu trả lời cũ.
- Câu trộn phần hợp lệ với lệnh độc hại bị chặn cả câu.
- Kho nhỏ, cập nhật thủ công; chưa che họ tên; trace Langfuse chưa gom theo câu hỏi.
- Ghép theo hồ sơ chỉ là sơ bộ: chỉ xét các điều kiện ghi trong kho (bậc học, năm học, ngành, GPA, tài trợ, mức tài trợ, kinh nghiệm làm việc, IELTS, quốc tịch), không xét chứng chỉ ngoại ngữ khác IELTS hay khả năng trúng tuyển, và không kết luận chắc chắn sinh viên đủ điều kiện.
- Gói miễn phí của Gemini giới hạn số lần gọi mỗi ngày cho từng mô hình; chạy eval đủ bộ câu hỏi có thể dùng hết hạn mức của ngày. **Luôn kiểm tra lại trang chính thức trước khi nộp hồ sơ.**
