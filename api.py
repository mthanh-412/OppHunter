"""
Chạy thử:  uvicorn api:app --reload --port 8000
Triển khai: uvicorn api:app --host 0.0.0.0 --port $PORT
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import json
import re
import time
from collections import defaultdict, deque

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from guarded_rag.activity import agent_activity
from guarded_rag.config import Settings
from guarded_rag.graph import answer, answer_stream
from guarded_rag.guards.pii import mask
from guarded_rag.kb import load_kb
from guarded_rag.llm import OpenAICompatLLM, ScriptedLLM

settings = Settings()
kb = load_kb(settings.kb_dir)  # nạp 1 lần lúc khởi động

OFFLINE = os.getenv("GRAG_OFFLINE") == "1"                 # =1 để test không cần model
ORIGINS = [
    o.strip().rstrip("/")
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "https://opphunter.onrender.com"
    ).split(",")
    if o.strip()
]
PER_MIN = int(os.getenv("RATE_PER_MIN", "6"))              # số câu hỏi / phút / người dùng (gọi mô hình)
DAILY_CAP = int(os.getenv("DAILY_CAP", "300"))             # tổng số câu hỏi / ngày (bảo vệ quota API key)
GLOBAL_PER_MIN = int(os.getenv("GLOBAL_RATE_PER_MIN", "120"))  # trần toàn hệ thống / phút: chặn kẻ giả IP đốt sạch quota ngày
LIGHT_PER_MIN = int(os.getenv("LIGHT_RATE_PER_MIN", "60"))     # trần cho endpoint chạy bằng mã (/match, /scholarships, /calendar.ics)
MAX_TRACKED_IPS = int(os.getenv("MAX_TRACKED_IPS", "20000"))   # chặn phình bộ nhớ khi có nhiều IP (kể cả IP giả)
# Header chứa IP thật do proxy phía trước đặt. Mặc định cf-connecting-ip: Cloudflare LUÔN tự đặt và ghi đè nó,
# nên client không giả được. KHÔNG mặc định tin true-client-ip (chỉ có ở gói Cloudflare Enterprise; ở gói thường
# Cloudflare không đặt cũng không xóa, nên client gửi header này là giả được và qua mặt giới hạn tần suất).
TRUSTED_IP_HEADER = os.getenv("TRUSTED_IP_HEADER", "cf-connecting-ip").lower().strip()
MAX_LEN = 500                                              # độ dài tối đa của câu hỏi

LINK: dict[str, str] = {}
from guarded_rag import checklist, feed, matching, tools
from guarded_rag.tools import display_names
NAME = display_names(kb)   # tên học bổng kèm trường, giống danh sách và file .ics
for c in kb.chunks:
    doc = c.id.split("#")[0]
    m = re.search(r"Official page:\s*(https?://\S+?)\.?(?:\s|$)", c.text)
    if m and doc not in LINK:
        LINK[doc] = m.group(1)

app = FastAPI(title="OppHunter API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_BODY = 64 * 1024   # 64 KB: đủ cho câu hỏi 500 ký tự và 12 tin nhắn lịch sử; chặn gửi request khổng lồ làm tốn bộ nhớ
SECURITY_HEADERS = {
    # trang chỉ dùng script/style viết sẵn trong index.html, không tải gì từ nơi khác
    "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                               "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Frame-Options": "DENY",                 # chống nhúng trang vào iframe để lừa bấm (clickjacking)
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",          # không gửi địa chỉ trang sang trang học bổng khi người dùng bấm link nguồn
}


@app.middleware("http")
async def guard_requests(request: Request, call_next):
    size = request.headers.get("content-length")
    if request.method == "POST" and (size is None or not size.isdigit() or int(size) > MAX_BODY):
        return JSONResponse({"detail": "request too large"}, status_code=413)
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    return response


_hits: dict[str, deque] = {}       # IP -> thời điểm các request gọi mô hình (cửa sổ 60s)
_light: dict[str, deque] = {}      # IP -> thời điểm request vào endpoint chạy bằng mã
_global: deque = deque()           # mọi request gọi mô hình, để áp trần toàn hệ thống
_day = {"d": "", "n": 0}


def _prune(store: dict[str, deque]) -> None:
    """Bỏ các deque rỗng và, nếu vượt trần, bỏ bớt IP cũ nhất. Chặn kẻ giả nhiều IP làm phình bộ nhớ."""
    for ip in [ip for ip, q in store.items() if not q]:
        del store[ip]
    if len(store) > MAX_TRACKED_IPS:
        for ip in sorted(store, key=lambda ip: store[ip][-1])[: len(store) - MAX_TRACKED_IPS]:
            del store[ip]


def _window(store: dict[str, deque], ip: str, limit: int, now: float, detail: str) -> None:
    q = store.get(ip)
    if q is None:
        q = store[ip] = deque()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, detail)
    q.append(now)
    _prune(store)


def _check_rate(ip: str) -> None:
    """Giới hạn cho /chat (có gọi mô hình): theo IP, trần toàn hệ thống/phút và trần theo ngày."""
    now = time.time()
    while _global and now - _global[0] > 60:
        _global.popleft()
    if len(_global) >= GLOBAL_PER_MIN:      # kể cả khi IP bị giả, trần này chặn đốt sạch quota ngày trong một đợt
        raise HTTPException(429, "server busy")
    _window(_hits, ip, PER_MIN, now, "rate limit")
    today = time.strftime("%Y-%m-%d")
    if _day["d"] != today:
        _day["d"], _day["n"] = today, 0
    if _day["n"] >= DAILY_CAP:
        raise HTTPException(429, "daily cap")
    _global.append(now)
    _day["n"] += 1


def _check_light_rate(ip: str) -> None:
    """Giới hạn nhẹ cho endpoint chạy bằng mã, không gọi mô hình (/match, /scholarships, /calendar.ics)."""
    _window(_light, ip, LIGHT_PER_MIN, time.time(), "rate limit")


def client_ip(request: Request) -> str:
    """IP thật của người dùng để giới hạn tần suất.
    Chỉ tin header do proxy phía trước đặt (TRUSTED_IP_HEADER, mặc định cf-connecting-ip mà Cloudflare luôn ghi đè).
    KHÔNG tin header client tự gửi như true-client-ip (gói Cloudflare thường) hay phần tử đầu của X-Forwarded-For,
    vì giả được để qua mặt giới hạn tần suất. Chạy ở máy (không có proxy) thì dùng địa chỉ kết nối thật."""
    if TRUSTED_IP_HEADER:
        v = request.headers.get(TRUSTED_IP_HEADER, "").split(",")[0].strip()
        if v:
            return v
    return request.client.host if request.client else "?"


class Req(BaseModel):
    message: str
    lang: str = "vi"
    history: Any = []   # do trình duyệt gửi, không tin cậy; history.prepare_history tự bỏ qua dữ liệu sai định dạng
    profile: Any = None  # hồ sơ lưu trên trình duyệt, không tin cậy; matching.parse_profile chỉ giữ giá trị hợp lệ, không lưu, không gửi cho mô hình


INDEX = Path(__file__).resolve().parent / "index.html"
FONTS = Path(__file__).resolve().parent / "static" / "fonts"
FONT_NAME = re.compile(r"[a-z0-9-]{1,80}\.woff2")


def _page() -> str:
    """index.html; nếu thiếu file SVN Gilroy trong static/fonts thì bỏ khai báo và preload của font đó
    (trang dùng Be Vietnam Pro), để trình duyệt không gọi file không tồn tại."""
    html = INDEX.read_text(encoding="utf-8")
    if not any(FONTS.glob("svn-gilroy-*.woff2")):
        html = re.sub(r'@font-face\{font-family:"SVN Gilroy";[^}]*\}\n?', "", html)
        html = re.sub(r'<link rel="preload" href="/fonts/svn-gilroy-[^>]*>\n?', "", html)
    return html


PAGE = _page()


@app.get("/")
def home():
    """Giao diện web, phục vụ từ cùng máy chủ với API nên không cần trang tĩnh riêng."""
    return Response(PAGE, media_type="text/html; charset=utf-8")


@app.get("/fonts/{name}")
def font(name: str):
    """Font tự host (CSP chỉ cho tải tài nguyên từ chính máy chủ). Chỉ nhận tên file .woff2 hợp lệ, không có ../"""
    path = FONTS / name
    if not FONT_NAME.fullmatch(name) or not path.is_file():
        raise HTTPException(404, "font not found")
    return FileResponse(path, media_type="font/woff2", headers={"Cache-Control": "public, max-age=604800"})


@app.get("/health")
def health():
    return {"ok": True, "chunks": len(kb.chunks), "offline": OFFLINE}


FACTS = tools.load_facts(kb)
CRITERIA = matching.load_criteria(kb, settings.criteria_path)
CATALOG = checklist.catalog(FACTS, checklist.load_checklists(kb, settings.checklists_path))
for _row in CATALOG:   # nhóm và mức tài trợ cho bộ lọc ở trang chủ
    if _row["id"] in CRITERIA:
        _row["group"] = matching.group_of(CRITERIA[_row["id"]])
        _row["coverage"] = CRITERIA[_row["id"]]["coverage"]["level"]


@app.get("/scholarships")
def scholarships(request: Request):
    """Danh mục học bổng kèm checklist giấy tờ, cho phần Đang chuẩn bị trên giao diện. Dữ liệu tĩnh từ kho, không gọi mô hình."""
    _check_light_rate(client_ip(request))
    return {"today": tools.today().isoformat(), "scholarships": CATALOG}


class MatchReq(BaseModel):
    profile: Any = None


@app.post("/match")
def match_profile(r: MatchReq, request: Request):
    """Học bổng hợp với hồ sơ, cho mục "Thị thực của bạn" ở trang chủ. Chỉ chạy luật so khớp, không gọi mô hình,
    không lưu hồ sơ. Trả về cả học bổng cần kiểm tra thêm; bỏ học bổng không hợp và đã hết hạn."""
    _check_light_rate(client_ip(request))
    p = matching.parse_profile(r.profile)
    if not p.get("stage"):
        return {"today": tools.today().isoformat(), "matches": []}
    ms = matching.match(p, FACTS, CRITERIA, tools.today())
    return {"today": tools.today().isoformat(),
            "matches": [{"id": m.facts.doc, "status": m.status, "reasons": m.reasons, "reasons_en": m.reasons_en,
                         "checks": m.checks}
                        for m in ms if m.status != "fail" and not m.expired]}


@app.get("/calendar.ics")
def calendar(request: Request, stage: str | None = None, year: str | None = None, field: str | None = None,
             funding: str | None = None, need: str | None = None, level: str | None = None, lang: str = "vi",
             docs: str | None = None):
    """Lịch đăng ký tự cập nhật. Chỉ nhận thông tin thô; GPA cố ý không có ở đây vì ứng dụng lịch lưu lại đường dẫn."""
    _check_light_rate(client_ip(request))
    profile = matching.parse_profile({"stage": stage, "year": year, "field": field, "funding": funding, "need": need})
    tracked = [d for d in (docs or "").split(",")[:30] if d in FACTS]   # chỉ nhận mã học bổng có thật
    ics = feed.calendar_feed(FACTS, CRITERIA, tools.today(), profile, level if level in tools.LEVELS else None,
                             vi=lang != "en", docs=tracked or None)
    return Response(ics, media_type="text/calendar; charset=utf-8",
                    headers={"Cache-Control": "public, max-age=3600",
                             "Content-Disposition": 'inline; filename="opphunter-han-nop.ics"'})


_VISIBLE = re.compile(r"[\s\u00ad\u200b-\u200f\u2028-\u202f\u2060-\u2064\ufeff]+")


def _accept(r: Req, request: Request) -> str:
    """Kiểm tra chung cho /chat và /chat/stream; lỗi trả mã HTTP như cũ, trước khi gọi mô hình."""
    msg = r.message.strip()
    if not _VISIBLE.sub("", msg):   # chỉ có khoảng trắng hoặc ký tự vô hình (U+200B…): không gọi mô hình
        raise HTTPException(400, "empty message")
    if len(msg) > MAX_LEN:
        raise HTTPException(400, "message too long")
    _check_rate(client_ip(request))
    return msg


def _llm():
    return ScriptedLLM() if OFFLINE else OpenAICompatLLM(settings.llm_base_url, settings.llm_model, settings.llm_api_key)


def _args(r: Req) -> dict:
    return {"use_llm_judge": not OFFLINE, "lang": r.lang, "history": r.history[-12:] if isinstance(r.history, list) else [],
            "profile": r.profile}


def _payload(res, msg: str) -> dict:
    sources, seen = [], set()
    for cid in res.citations:
        doc = cid.split("#")[0]
        if doc in seen:
            continue
        seen.add(doc)
        sources.append({"id": doc, "title": NAME.get(doc, doc.replace("-", " ").title()), "link": LINK.get(doc)})
    masked_q, _ = mask(msg)
    return {"answer": res.answer, "status": res.status, "sources": sources, "masked_question": masked_q,
            "intent": res.intent, "ics": res.ics, "agent": agent_activity(res, kb)}


@app.post("/chat")
def chat(r: Req, request: Request):
    msg = _accept(r, request)
    try:
        res = answer(msg, _llm(), kb, settings, **_args(r))
    except Exception as e:  # lỗi gọi model, hết quota...
        raise HTTPException(502, f"model error: {type(e).__name__}")
    return _payload(res, msg)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
def chat_stream(r: Req, request: Request):
    """Như /chat nhưng trả text/event-stream: sự kiện "step" mỗi khi agent xong một bước (chỉ có các bước, không có
    nội dung câu trả lời), rồi sự kiện "result" mang đúng JSON của /chat sau khi câu trả lời đã qua kiểm tra.
    Lỗi mô hình giữa chừng thành sự kiện "error" (status 502), vì mã HTTP đã gửi đi từ đầu."""
    msg = _accept(r, request)
    llm, args = _llm(), _args(r)

    def events():
        try:
            for kind, res in answer_stream(msg, llm, kb, settings, **args):
                if kind == "progress":
                    a = agent_activity(res, kb)
                    yield _sse("step", {"steps": a["steps"], "llm_calls": a["llm_calls"], "seconds": a["seconds"]})
                else:
                    yield _sse("result", _payload(res, msg))
        except Exception as e:  # lỗi gọi model, hết quota...
            yield _sse("error", {"status": 502, "detail": f"model error: {type(e).__name__}"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})