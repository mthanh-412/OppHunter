"""Lịch đăng ký tự cập nhật (GET /calendar.ics).

Khác file .ics tải một lần: người dùng *đăng ký* đường dẫn này trong Google Calendar, Lịch iPhone hay Outlook,
ứng dụng lịch tự tải lại định kỳ. Khi nhóm sửa hạn nộp trong kho hoặc thêm học bổng mới, lịch của người dùng tự đổi theo.

- Không lưu gì trên máy chủ: lịch được dựng lại từ kho mỗi lần ứng dụng lịch gọi tới.
- Đường dẫn chỉ chứa thông tin thô (bậc học, năm, ngành, tài chính); không nhận GPA, vì ứng dụng lịch lưu lại đường dẫn này.
- UID cố định theo học bổng, nên hạn nộp đổi thì sự kiện cũ được cập nhật chứ không bị nhân đôi.
- Lịch đăng ký thường bỏ qua chuông nhắc (VALARM) trong file, nên mỗi học bổng có thêm sự kiện "Còn 7 ngày" để mốc nhắc
  vẫn hiện trong lịch dù chuông bị tắt.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from . import matching
from .tools import Facts, filter_scholarships

REMIND_BEFORE = 7


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> list[str]:
    """RFC 5545: mỗi dòng tối đa 75 byte, dòng tiếp theo bắt đầu bằng một dấu cách. Không cắt giữa ký tự UTF-8."""
    out, cur, size = [], "", 0
    for ch in line:
        n = len(ch.encode("utf-8"))
        if size + n > (75 if not out else 74):
            out.append(cur)
            cur, size = "", 0
        cur += ch
        size += n
    out.append(cur)
    return [out[0]] + [" " + x for x in out[1:]]


def _rows(facts: dict[str, Facts], criteria: dict[str, dict], on: date, profile: dict, level: str | None,
          docs: list[str] | None = None):
    """[(Facts, dòng mô tả trạng thái)] của các học bổng còn hạn, có ghi hạn nộp."""
    if docs:   # danh sách người dùng đang theo dõi: chỉ những học bổng này
        rows = [facts[d] for d in dict.fromkeys(docs) if d in facts]
        return [(f, None) for f in sorted(rows, key=lambda f: (f.deadline or date.max, f.name)) if f.deadline and f.deadline >= on]
    if profile.get("stage"):
        ms = matching.match(profile, facts, criteria, on)
        return [(m.facts, m) for m in ms if m.status != "fail" and not m.expired and m.facts.deadline]
    return [(f, None) for f in filter_scholarships(facts, on, level)]


def calendar_feed(facts: dict[str, Facts], criteria: dict[str, dict], on: date, profile: dict | None = None,
                  level: str | None = None, vi: bool = True, docs: list[str] | None = None) -> str:
    profile = profile or {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = "OppHunter – hạn nộp học bổng" if vi else "OppHunter – scholarship deadlines"
    if docs:
        about = "Các học bổng bạn đang theo dõi." if vi else "The scholarships you are tracking."
    else:
        about = (matching.describe_profile(profile, True) if profile.get("stage") else "Mọi học bổng còn hạn trong cơ sở dữ liệu.") if vi else \
                (matching.describe_profile(profile, False) if profile.get("stage") else "All open scholarships in the database.")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//OppHunter//Scholarship deadlines//VI", "CALSCALE:GREGORIAN",
             "METHOD:PUBLISH", f"X-WR-CALNAME:{_esc(name)}", f"X-WR-CALDESC:{_esc(about)}", "X-WR-TIMEZONE:Asia/Ho_Chi_Minh",
             "REFRESH-INTERVAL;VALUE=DURATION:PT12H", "X-PUBLISHED-TTL:PT12H"]
    for f, m in _rows(facts, criteria, on, profile, level, docs):
        d = f.deadline
        if m is None:
            status = ""
        elif m.status == "ok":
            status = "Phù hợp sơ bộ với hồ sơ của bạn." if vi else "Likely match for your profile."
        else:
            status = ("Cần kiểm tra: " + "; ".join(m.reasons) + ".") if vi else ("Needs checking: " + "; ".join(m.reasons_en) + ".")
        check = "Kiểm tra lại trên trang chính thức trước khi nộp." if vi else "Verify on the official page before applying."
        desc = "\n".join(x for x in (status, (("Trang chính thức: " if vi else "Official page: ") + f.url) if f.url else "", check) if x)
        title = ("Hạn nộp: " if vi else "Deadline: ") + f.name
        event = ["BEGIN:VEVENT", f"UID:{f.doc}@opphunter", f"DTSTAMP:{stamp}",
                 f"DTSTART;VALUE=DATE:{d.strftime('%Y%m%d')}", f"DTEND;VALUE=DATE:{(d + timedelta(days=1)).strftime('%Y%m%d')}",
                 f"SUMMARY:{_esc(title)}", f"DESCRIPTION:{_esc(desc)}", "TRANSP:TRANSPARENT"]
        if f.url:
            event.append(f"URL:{f.url}")
        for n in (REMIND_BEFORE, 1):
            alarm = (f"Còn {n} ngày: " if vi else f"{n} day(s) left: ") + f.name
            event += ["BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_esc(alarm)}", f"TRIGGER:-P{n}D", "END:VALARM"]
        event.append("END:VEVENT")
        lines += event
        early = d - timedelta(days=REMIND_BEFORE)
        if early >= on:   # mốc nhắc trước, vẫn hiện trong lịch khi ứng dụng bỏ qua chuông nhắc
            soon = (f"Còn {REMIND_BEFORE} ngày: hạn nộp " if vi else f"{REMIND_BEFORE} days left: ") + f.name
            lines += ["BEGIN:VEVENT", f"UID:{f.doc}-nhac-truoc@opphunter", f"DTSTAMP:{stamp}",
                      f"DTSTART;VALUE=DATE:{early.strftime('%Y%m%d')}",
                      f"DTEND;VALUE=DATE:{(early + timedelta(days=1)).strftime('%Y%m%d')}",
                      f"SUMMARY:{_esc(soon)}", f"DESCRIPTION:{_esc(desc)}", "TRANSP:TRANSPARENT", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(x for line in lines for x in _fold(line)) + "\r\n"
