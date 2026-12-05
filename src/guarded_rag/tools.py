"""Công cụ chạy bằng mã (không gọi model): đọc dòng Key facts, kiểm tra hạn nộp, lọc học bổng, tạo file lịch .ics.

Mọi dữ liệu lấy từ đoạn "Key facts" đã có trong kho, nên kết quả tất định và trích dẫn được.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

VN_TZ = timezone(timedelta(hours=7))   # Việt Nam không đổi giờ theo mùa nên dùng độ lệch cố định UTC+7

from .kb import KnowledgeBase

INTENTS = ("lookup", "compare", "list", "remind", "match")
LEVELS = ("undergraduate", "postgraduate")
_POSTGRAD = re.compile(r"master|postgraduate|phd|doctoral", re.I)
_UNDERGRAD = re.compile(r"undergraduate|bachelor", re.I)


@dataclass(frozen=True)
class Facts:
    doc: str
    name: str
    chunk_id: str          # id đoạn Key facts, dùng để trích dẫn [c:...]
    level: str             # nguyên văn dòng "Level: ..."
    deadline: date | None  # None nếu "not specified"
    url: str | None


def today() -> date:
    """Ngày hiện tại theo giờ Việt Nam; đặt GRAG_TODAY=YYYY-MM-DD để cố định khi chạy test/eval."""
    fixed = os.environ.get("GRAG_TODAY")
    if fixed:
        return date.fromisoformat(fixed)
    return datetime.now(VN_TZ).date()


def parse_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except (TypeError, ValueError):
        return None


# "… is offered by / awarded by / listed by / provided by <đơn vị> to …" hoặc "… is an award from <đơn vị> for …"
_PROVIDER = re.compile(r"\b(?:offered|awarded|listed|provided) by (?:the )?(.+?)(?= to | for | in |\.)"
                       r"|\ban award from (?:the )?(.+?)(?= for | to | in |\.)", re.I)
# từ chung, không giúp nhận ra đơn vị nào
_STOP = {"university", "of", "the", "and", "in", "for", "international", "development", "cooperation",
         "fund", "joint", "stock", "commercial", "bank", "program", "programme", "mentoring", "college", "school"}


def display_name(title: str, key_facts: str) -> str:
    """Tên hiển thị của học bổng: tiêu đề file, ghép thêm tên trường/đơn vị nếu tiêu đề chưa có.

    Nhiều tiêu đề không có tên trường (3 học bổng cùng tên "International Undergraduate Scholarship"),
    nên cảnh báo hết hạn, danh sách, file .ics, lịch sử hội thoại và danh mục cho bước rewrite đều dùng tên này.
    """
    first = key_facts.split("\n", 1)[0]
    m = _PROVIDER.search(first)
    if not m:
        return title
    provider = (m.group(1) or m.group(2)).strip()
    for t in re.findall(r"[A-Za-z]+", provider):
        if t.lower() in _STOP:
            continue
        # từ dài: chỉ cần nằm trong tiêu đề (VPBank ⊂ VPBanker, Taiwan ⊂ TaiwanICDF); từ ngắn: phải là một từ riêng (KLE)
        if (len(t) >= 5 and t.lower() in title.lower()) or re.search(rf"\b{re.escape(t)}\b", title, re.I):
            return title
    return f"{title} ({provider})"


def display_names(kb: KnowledgeBase) -> dict[str, str]:
    """Tên hiển thị cho mọi tài liệu trong kho (tài liệu không có mục Key facts giữ nguyên tiêu đề)."""
    names = {c.doc: c.title.split(" > ")[0] for c in kb.chunks}
    for c in kb.chunks:
        if c.title.endswith("> Key facts"):
            names[c.doc] = display_name(names[c.doc], c.text)
    return names


def load_facts(kb: KnowledgeBase) -> dict[str, Facts]:
    out: dict[str, Facts] = {}
    names = display_names(kb)
    for c in kb.chunks:
        if not c.title.endswith("> Key facts"):
            continue
        level = re.search(r"Level:\s*([^\n]+?)\.\s", c.text + " ")
        deadline = re.search(r"Application deadline:\s*(\d{4}-\d{2}-\d{2})", c.text)
        url = re.search(r"https?://\S+?(?=[.,;]?(?:\s|$))", c.text)
        out[c.doc] = Facts(doc=c.doc, name=names[c.doc], chunk_id=c.id,
                           level=level.group(1).strip() if level else "not specified",
                           deadline=parse_date(deadline.group(1)) if deadline else None,
                           url=url.group(0) if url else None)
    return out


def matches_level(f: Facts, level: str | None) -> bool:
    if level == "undergraduate":
        return bool(_UNDERGRAD.search(f.level))
    if level == "postgraduate":
        return bool(_POSTGRAD.search(f.level))
    return True


# ── công cụ 1: kiểm tra hạn nộp ───────────────────────────────────────────────
def expired(facts: dict[str, Facts], docs, on: date) -> list[Facts]:
    return [facts[d] for d in dict.fromkeys(docs) if d in facts and facts[d].deadline and facts[d].deadline < on]


# ── công cụ 2: lọc và liệt kê ────────────────────────────────────────────────
def filter_scholarships(facts: dict[str, Facts], on: date, level: str | None = None,
                        before: date | None = None, after: date | None = None) -> list[Facts]:
    """Học bổng còn hạn (hạn nộp >= hôm nay), lọc theo bậc học và khoảng hạn nộp, sắp theo hạn nộp."""
    rows = [f for f in facts.values()
            if f.deadline and f.deadline >= on and matches_level(f, level)
            and (before is None or f.deadline <= before) and (after is None or f.deadline >= after)]
    return sorted(rows, key=lambda f: (f.deadline, f.name))


LIST_CHARS = 1650   # dưới giới hạn 1.800 ký tự của validator


def format_list(rows: list[Facts], vi: bool, groups: dict[str, str] | None = None,
                coverage: dict[str, tuple[str, str]] | None = None, titles: dict[str, tuple[str, str]] | None = None) -> str:
    """Mỗi dòng một học bổng, kèm trích dẫn đoạn Key facts (chứa hạn nộp và mức tài trợ) để validator kiểm tra được.
    Có groups thì chia thành từng nhóm theo thứ tự của titles; trong nhóm vẫn sắp theo hạn nộp."""
    grouped = bool(groups and titles)

    def line(f: Facts) -> str:
        cov = (coverage or {}).get(f.doc)
        if vi:
            lvl = "" if grouped else f"; bậc học: {f.level}"     # đã chia nhóm thì tiêu đề nhóm nói bậc học
            extra = f"; mức tài trợ: {cov[0]}" if cov else ""
            return f"- {f.name}: hạn nộp {f.deadline.isoformat()}{lvl}{extra} [c:{f.chunk_id}]"
        lvl = "" if grouped else f"; level: {f.level}"
        extra = f"; funding: {cov[1]}" if cov else ""
        return f"- {f.name}: deadline {f.deadline.isoformat()}{lvl}{extra} [c:{f.chunk_id}]"

    if not grouped:
        return "\n".join(line(f) for f in rows)
    sections = [(t_vi if vi else t_en, [f for f in rows if groups.get(f.doc) == key]) for key, (t_vi, t_en) in titles.items()]
    sections.append(("", [f for f in rows if groups.get(f.doc) not in titles]))
    # chọn lần lượt mỗi nhóm một học bổng (hạn gần trước) cho tới khi hết chỗ, để nhóm nào cũng có mặt;
    # graph báo số học bổng còn lại
    keep, used, r, stop = set(), 0, 0, set()
    while any(r < len(part) for _, part in sections):
        for i, (title, part) in enumerate(sections):
            if r < len(part) and i not in stop:
                cost = len(line(part[r])) + 1 + (len(title) + 2 if r == 0 else 0)
                if used + cost <= LIST_CHARS:
                    keep.add(part[r].doc)
                    used += cost
                else:
                    stop.add(i)   # giữ đúng thứ tự hạn nộp trong nhóm: không nhảy cóc sang học bổng ngắn hơn
        r += 1
    blocks = []
    for title, part in sections:
        lines = [line(f) for f in part if f.doc in keep]
        if lines:
            blocks.append("\n".join(([title] if title else []) + lines))
    return "\n\n".join(blocks)


# ── công cụ 3: tạo file lịch nhắc hạn nộp ────────────────────────────────────
def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def make_ics(rows: list[Facts], on: date, remind_days: tuple[int, ...] = (7, 1)) -> str | None:
    """File iCalendar: một sự kiện cả ngày cho mỗi hạn nộp còn hiệu lực, nhắc trước 7 ngày và 1 ngày."""
    rows = [f for f in rows if f.deadline and f.deadline >= on]
    if not rows:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//OppHunter//Scholarship deadlines//VI", "CALSCALE:GREGORIAN"]
    for f in rows:
        d = f.deadline
        lines += ["BEGIN:VEVENT", f"UID:{f.doc}-{d.isoformat()}@opphunter", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{d.strftime('%Y%m%d')}",
                  f"DTEND;VALUE=DATE:{(d + timedelta(days=1)).strftime('%Y%m%d')}",
                  f"SUMMARY:{_esc('Hạn nộp: ' + f.name)}",
                  f"DESCRIPTION:{_esc('Kiểm tra lại trên trang chính thức trước khi nộp.')}"]
        if f.url:
            lines.append(f"URL:{f.url}")
        for n in remind_days:
            lines += ["BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_esc(f'Còn {n} ngày: ' + f.name)}",
                      f"TRIGGER:-P{n}D", "END:VALARM"]
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


# ── Cảnh báo lừa đảo: người dùng kể có người nhắn, gọi hoặc email đòi đóng tiền để được học bổng ──
def _plain(text: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt, để bắt được cả câu gõ không dấu."""
    import unicodedata
    t = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(ch for ch in t if unicodedata.category(ch) != "Mn")


_MONEY = re.compile(r"\b(?:pay|paying|paid|payment|fee|fees|transfer|deposit|send (?:them )?money|"
                    r"phi|le phi|chuyen khoan|chuyen tien|nop tien|dong tien|dat coc|tien coc)\b")
_CONTACT = re.compile(r"\b(?:message|messaged|text|texted|sms|email|e-mail|call|called|phone|whatsapp|zalo|facebook|"
                      r"someone|somebody|agent|asked me|asking me|told me|"
                      r"tin nhan|nhan tin|goi dien|cuoc goi|nguoi la|co nguoi|ai do|moi gioi|bao minh|bao toi|bao em|"
                      r"(?:yeu cau|doi) (?:minh|toi|em|chuyen|dong|nop))\b")


def fee_request(question: str) -> bool:
    """Câu hỏi kể việc bị một người, tin nhắn hay cuộc gọi đòi đóng tiền (phí, chuyển khoản, đặt cọc)."""
    t = _plain(question)
    return bool(_MONEY.search(t) and _CONTACT.search(t))


def scam_note(vi: bool) -> str:
    return ("Lưu ý: Tin nhắn, email hay cuộc gọi đòi chuyển tiền để được xét hoặc giữ học bổng có thể là lừa đảo. "
            "Đừng chuyển khoản theo tin nhắn và đừng gửi mật khẩu hay mã OTP. Nếu trường có thu phí, chỉ nộp trên "
            "cổng tuyển sinh của trường; hãy tự liên hệ trường qua địa chỉ trên trang chính thức để xác minh."
            if vi else
            "Note: A message, email or call asking you to pay money to be considered for or to keep a scholarship may "
            "be a scam. Do not transfer money from such a message and never share passwords or OTP codes. If the "
            "university charges a fee, pay it only on its own application portal; contact the university through its "
            "official website to check.")

