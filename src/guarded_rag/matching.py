"""Công cụ 4: so khớp hồ sơ người dùng với điều kiện học bổng (chạy bằng mã, không gọi mô hình).

Điều kiện lấy từ data/criteria.json; mỗi điều kiện có câu trích nguyên văn trong kho nên mọi kết luận đều trích dẫn được.
Kết quả chỉ là SƠ BỘ, theo ba mức:
  ok    – hồ sơ khớp mọi điều kiện kho ghi rõ
  check – có điều kiện hồ sơ chưa nêu hoặc kho không ghi rõ, cần người dùng tự kiểm tra
  fail  – có ít nhất một điều kiện kho ghi rõ mà hồ sơ không đáp ứng
Hệ thống không kết luận "chắc chắn đủ điều kiện": điểm, ngoại ngữ và xét tuyển do từng trường quyết định.

Hồ sơ người dùng (do giao diện gửi lên hoặc rút từ câu hỏi) không được gửi cho mô hình và không lưu trên máy chủ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .kb import KnowledgeBase
from .tools import Facts

STAGES = ("high_school", "university", "graduated")
FIELDS = ("economics", "finance", "accounting", "banking", "insurance", "business", "marketing", "law",
          "it", "data", "engineering", "medicine", "education", "languages", "other")
FUNDING = ("self", "partial", "full")          # nguồn tài trợ người dùng ĐÃ CÓ từ nơi khác (không phải mức học bổng cần)
NEEDS = ("full", "tuition", "any")             # mức học bổng người dùng CẦN: toàn phần / ít nhất miễn học phí / một phần cũng được
COVERAGE = ("full", "tuition", "partial", "varies", "cash")
GPA_SCALES = (4, 10)
_RANK = {"ok": 2, "check": 1, "fail": 0}

FIELD_VI = {"economics": "Kinh tế", "finance": "Tài chính", "accounting": "Kế toán – Kiểm toán", "banking": "Ngân hàng",
            "insurance": "Bảo hiểm", "business": "Quản trị kinh doanh", "marketing": "Marketing", "law": "Luật",
            "it": "Công nghệ thông tin", "data": "Khoa học dữ liệu", "engineering": "Kỹ thuật", "medicine": "Y – Dược",
            "education": "Sư phạm", "languages": "Ngôn ngữ", "other": "ngành khác"}


# ── hồ sơ ────────────────────────────────────────────────────────────────────
def parse_profile(raw) -> dict:
    """Chỉ nhận giá trị trong danh sách cho phép; sai định dạng thì bỏ qua (dữ liệu từ trình duyệt là không tin cậy)."""
    p: dict = {}
    if not isinstance(raw, dict):
        return p
    if raw.get("stage") in STAGES:
        p["stage"] = raw["stage"]
    try:
        year = int(raw.get("year"))
        if 1 <= year <= 6:
            p["year"] = year
    except (TypeError, ValueError):
        pass
    if raw.get("field") in FIELDS:
        p["field"] = raw["field"]
    if raw.get("funding") in FUNDING:
        p["funding"] = raw["funding"]
    if raw.get("need") in NEEDS:
        p["need"] = raw["need"]
    try:
        scale = int(raw.get("gpa_scale"))
        gpa = float(raw.get("gpa"))
        if scale in GPA_SCALES and 0 <= gpa <= scale:
            p["gpa"], p["gpa_scale"] = gpa, scale
    except (TypeError, ValueError):
        pass
    try:
        w = float(raw.get("work_years"))
        if 0 <= w <= 40:
            p["work_years"] = round(w * 2) / 2      # nửa năm là đủ chi tiết
    except (TypeError, ValueError):
        pass
    try:
        ielts = float(raw.get("ielts"))
        if 1 <= ielts <= 9:
            p["ielts"] = round(ielts * 2) / 2
    except (TypeError, ValueError):
        pass
    if p.get("stage") != "university":
        p.pop("year", None)
    return p


def merge_profiles(saved: dict, stated: dict) -> dict:
    """Thông tin nói trong câu hỏi ghi đè hồ sơ đã lưu."""
    out = {**saved, **stated}
    return parse_profile(out)


# ── dữ liệu điều kiện ────────────────────────────────────────────────────────
def _squash(text: str) -> str:
    return " ".join(text.split())


@dataclass
class Rule:
    status: str               # ok | check | fail
    reason: str = ""          # lý do (tiếng Việt / tiếng Anh) khi không phải ok
    reason_en: str = ""
    cites: list[str] = field(default_factory=list)
    key: str = ""             # điều kiện được đối chiếu (stage, coverage, work, english, gpa, field, funding, nationality)


# tên điều kiện hiển thị trong bảng đối chiếu của từng học bổng
CHECK_LABELS = {"stage": ("bậc học", "study level"), "coverage": ("mức tài trợ", "funding level"),
                "work": ("kinh nghiệm làm việc", "work experience"), "english": ("tiếng Anh", "English"),
                "gpa": ("GPA", "GPA"), "field": ("ngành", "field"), "funding": ("tài trợ đã có", "existing sponsorship"),
                "nationality": ("quốc tịch", "nationality")}


@dataclass
class Match:
    facts: Facts
    status: str
    reasons: list[str]
    reasons_en: list[str]
    cites: list[str]
    expired: bool
    checks: list[tuple[str, str]] = field(default_factory=list)   # (điều kiện, ok|check|fail) đã đối chiếu


def load_criteria(kb: KnowledgeBase, path: Path) -> dict[str, dict]:
    """doc -> điều kiện; mỗi câu trích được gắn với id đoạn chứa nó. Câu trích không có trong kho thì báo lỗi ngay."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for s in data["scholarships"]:
        doc = s["doc"]
        chunks = [c for c in kb.chunks if c.doc == doc]

        def cite(quote: str) -> str:
            for c in chunks:
                if quote in _squash(c.text):
                    return c.id
            raise ValueError(f"criteria quote not found in {doc}: {quote!r}")

        s = dict(s)
        s["_tracks"] = {t: cite(q) for t, q in s["tracks"].items()}
        for key in ("coverage", "nationality", "funding", "fields", "excluded_fields", "min_gpa", "already_studying",
                    "work_experience", "english"):
            if key in s:
                s[key] = {**s[key], "cite": cite(s[key]["quote"])}
        out[doc] = s
    return out


# ── phân nhóm (góp ý buổi demo 05/12: mỗi nhóm sinh viên có nhu cầu khác nhau) ──
GROUPS = ("ug", "pg", "both", "vn")   # du học đại học / du học sau đại học / du học cả hai bậc / sinh viên đang học tại Việt Nam
GROUP_TITLES = {
    "ug": ("Du học bậc đại học:", "Study abroad, undergraduate:"),
    "pg": ("Du học sau đại học:", "Study abroad, postgraduate:"),
    "both": ("Du học, nhận cả đại học và sau đại học:", "Study abroad, undergraduate and postgraduate:"),
    "vn": ("Học bổng doanh nghiệp cho sinh viên đang học tại Việt Nam:", "Corporate awards for students studying in Vietnam:"),
}
COVERAGE_LABELS = {"full": ("toàn phần", "full"), "tuition": ("miễn học phí", "full tuition waiver"),
                   "partial": ("một phần", "partial"), "varies": ("tùy hồ sơ", "varies by applicant"),
                   "cash": ("tiền thưởng", "cash award")}


def group_of(c: dict) -> str:
    """Nhóm suy ra từ các diện xét đã có trong criteria.json, không cần thêm dữ liệu."""
    t = set(c["tracks"])
    if "enrolled_vn" in t:
        return "vn"
    if {"undergraduate_entry", "postgraduate"} <= t:
        return "both"
    return "pg" if "postgraduate" in t else "ug"


# ── so khớp ──────────────────────────────────────────────────────────────────
def _track(track: str, cite: str, c: dict, p: dict) -> Rule:
    stage, year = p.get("stage"), p.get("year")
    if stage is None:
        return Rule("check", "hồ sơ chưa nêu bạn đang học ở bậc nào", "your profile does not say your current stage", [cite])
    if track == "undergraduate_entry":
        if stage == "high_school":
            return Rule("ok", cites=[cite])
        if "already_studying" in c:
            a = c["already_studying"]
            return Rule("fail", "không dành cho người đã học sau phổ thông", "not open to students already in post-secondary education",
                        [a["cite"]])
        # người đang học hoặc đã tốt nghiệp đại học thì phải học lại từ đầu: không phải học bổng dành cho giai đoạn của họ
        return Rule("fail", "dành cho người bắt đầu chương trình đại học", "for students starting an undergraduate degree", [cite])
    if track == "postgraduate":
        if stage == "graduated":
            return Rule("ok", cites=[cite])
        if stage == "university" and (year is None or year >= 3):   # sinh viên năm cuối thường nộp hồ sơ thạc sĩ trước khi tốt nghiệp
            return Rule("check", "dành cho bậc sau đại học, cần tốt nghiệp trước khi nhập học",
                        "postgraduate level: you need to graduate before enrolling", [cite])
        return Rule("fail", "dành cho bậc sau đại học", "postgraduate level only", [cite])
    if track == "enrolled_vn":
        years = c.get("years") or []
        if stage != "university":
            return Rule("fail", "dành cho sinh viên đang học đại học", "for current university students", [cite])
        if year is None:
            return Rule("check", "hồ sơ chưa nêu bạn là sinh viên năm mấy", "your profile does not say your year of study", [cite])
        if year in years:
            return Rule("ok", cites=[cite])
        return Rule("fail", "không đúng năm học được nhận", "not open to your year of study", [cite])
    return Rule("check", cites=[cite])


def _extra_rules(c: dict, p: dict) -> list[Rule]:
    rules: list[Rule] = []
    nat = c.get("nationality")
    if nat and nat["status"] == "check":
        rules.append(Rule("check", "cần xem Việt Nam có trong danh sách quốc gia được nhận không",
                          "check whether Vietnam is an eligible country", [nat["cite"]], "nationality"))
    cov = c.get("coverage")
    need = p.get("need")
    if cov and need in ("full", "tuition"):
        lv = cov["level"]
        if lv == "varies":
            rules.append(Rule("check", "mức tài trợ xét theo từng hồ sơ, chưa chắc đủ mức bạn cần",
                              "the award level depends on each applicant and may be below what you need", [cov["cite"]], "coverage"))
        elif need == "full" and lv != "full":
            why = {"tuition": ("chỉ miễn học phí, không trả sinh hoạt phí", "covers tuition only, not living costs"),
                   "partial": ("chỉ tài trợ một phần chi phí", "covers only part of the costs"),
                   "cash": ("là khoản tiền thưởng, không trả toàn bộ chi phí học", "a cash award, not full funding")}[lv]
            rules.append(Rule("fail", why[0], why[1], [cov["cite"]], "coverage"))
        elif need == "tuition" and lv in ("partial", "cash"):
            why = {"partial": ("chỉ giảm một phần học phí hoặc chi phí", "covers only part of the fees"),
                   "cash": ("là khoản tiền thưởng, không miễn học phí", "a cash award, not a tuition waiver")}[lv]
            rules.append(Rule("fail", why[0], why[1], [cov["cite"]], "coverage"))
        else:
            rules.append(Rule("ok", cites=[cov["cite"]], key="coverage"))
    work = c.get("work_experience")
    if work:
        w, stage = p.get("work_years"), p.get("stage")
        need_vi, need_en = work["label_vi"], work["label_en"]
        if work.get("after_degree") and stage in ("high_school", "university"):
            rules.append(Rule("fail", f"cần kinh nghiệm làm việc {need_vi}", f"needs work experience: {need_en}",
                              [work["cite"]], "work"))
        elif w is None:
            rules.append(Rule("check", f"yêu cầu kinh nghiệm làm việc {need_vi}, hồ sơ chưa nêu số năm",
                              f"requires work experience ({need_en}); your profile has no years", [work["cite"]], "work"))
        elif w < work["years"]:
            rules.append(Rule("fail", f"kinh nghiệm làm việc chưa đủ ({need_vi})", f"not enough work experience ({need_en})",
                              [work["cite"]], "work"))
        else:
            rules.append(Rule("ok", cites=[work["cite"]], key="work"))
    eng = c.get("english")
    if eng:
        sc = p.get("ielts")
        if sc is None:
            rules.append(Rule("check", f"yêu cầu tiếng Anh {eng['label_vi']}, hồ sơ chưa nêu IELTS",
                              f"requires English: {eng['label_en']}; your profile has no IELTS", [eng["cite"]], "english"))
        elif sc < eng["min_ielts"]:
            rules.append(Rule("fail", f"IELTS thấp hơn yêu cầu ({eng['label_vi']})", f"IELTS below the requirement ({eng['label_en']})",
                              [eng["cite"]], "english"))
        elif sc < eng["ielts"]:
            rules.append(Rule("check", f"IELTS có thể chưa đủ: {eng['label_vi']}", f"IELTS may not be enough: {eng['label_en']}",
                              [eng["cite"]], "english"))
        else:
            rules.append(Rule("ok", cites=[eng["cite"]], key="english"))
    fund = c.get("funding")
    if fund:
        f = p.get("funding")
        if f == "full":
            rules.append(Rule("fail", "không nhận người đã có tài trợ toàn phần", "not open to fully sponsored students", [fund["cite"]], "funding"))
        elif fund["rule"] == "self_funded" and f != "self":
            rules.append(Rule("check", "yêu cầu tự túc tài chính", "requires self-funded applicants", [fund["cite"]], "funding"))
        elif f:
            rules.append(Rule("ok", cites=[fund["cite"]], key="funding"))
    flds = c.get("fields")
    if flds:
        f = p.get("field")
        if f is None:
            rules.append(Rule("check", "chỉ nhận một số ngành, hồ sơ chưa nêu ngành", "limited to some fields; your profile has no field",
                              [flds["cite"]], "field"))
        elif f not in flds["allowed"]:
            rules.append(Rule(flds["others"], "ngành của bạn không nằm trong danh sách ngành được nêu",
                              "your field is not among the listed fields", [flds["cite"]], "field"))
        else:
            rules.append(Rule("ok", cites=[flds["cite"]], key="field"))
    excl = c.get("excluded_fields")
    if excl and p.get("field") in excl["fields"]:
        rules.append(Rule("fail", "ngành của bạn bị loại trừ", "your field is excluded", [excl["cite"]], "field"))
    gpa = c.get("min_gpa")
    if gpa:
        if p.get("gpa") is None:
            rules.append(Rule("check", "có yêu cầu GPA tối thiểu, hồ sơ chưa nêu GPA", "has a minimum GPA; your profile has no GPA",
                              [gpa["cite"]], "gpa"))
        elif p.get("gpa_scale") != gpa["scale"]:
            rules.append(Rule("check", "ngưỡng GPA tính theo thang điểm khác với thang của bạn",
                              "the GPA threshold uses a different scale from yours", [gpa["cite"]], "gpa"))
        elif p["gpa"] < gpa["value"]:
            rules.append(Rule("fail", "GPA thấp hơn mức tối thiểu", "GPA below the minimum", [gpa["cite"]], "gpa"))
        else:
            rules.append(Rule("ok", cites=[gpa["cite"]], key="gpa"))
    return rules


def match(profile: dict, facts: dict[str, Facts], criteria: dict[str, dict], on: date) -> list[Match]:
    out: list[Match] = []
    for doc, c in criteria.items():
        f = facts.get(doc)
        if not f:
            continue
        tracks = [_track(t, cid, c, profile) for t, cid in c["_tracks"].items()]
        best = max(tracks, key=lambda r: _RANK[r.status])
        best.key = "stage"
        rules = [best] + _extra_rules(c, profile)
        status = min((r.status for r in rules), key=lambda s: _RANK[s])
        shown = [r for r in rules if r.status == status and r.reason] if status != "ok" else []
        cites = list(dict.fromkeys([f.chunk_id] + [x for r in rules for x in r.cites]))
        # bảng đối chiếu: mỗi điều kiện lấy kết quả xấu nhất (ví dụ ngành vừa khớp danh sách vừa bị loại trừ)
        checks: dict[str, str] = {}
        for r in rules:
            if r.key and (r.key not in checks or _RANK[r.status] < _RANK[checks[r.key]]):
                checks[r.key] = r.status
        out.append(Match(f, status, [r.reason for r in shown], [r.reason_en for r in shown], cites,
                         bool(f.deadline and f.deadline < on), list(checks.items())))
    order = {"ok": 0, "check": 1, "fail": 2}
    return sorted(out, key=lambda m: (m.expired, order[m.status], m.facts.deadline or date.max, m.facts.name))


# ── định dạng câu trả lời ────────────────────────────────────────────────────
LIMITS = {"ok": 7, "check": 4, "expired": 3}
MAX_ANSWER_CHARS = 1700   # dưới giới hạn 1.800 ký tự của validator


def _line(m: Match, vi: bool, with_reason: bool) -> str:
    # đoạn Key facts chứa hạn nộp; dòng có lý do thì trích thêm đoạn chứa điều kiện đó
    cites = m.cites if with_reason and m.reasons else m.cites[:1]
    cite = "".join(f"[c:{c}]" for c in cites)
    if m.facts.deadline:
        when = (f"hạn nộp {m.facts.deadline.isoformat()}" if vi else f"deadline {m.facts.deadline.isoformat()}")
    else:
        when = "hạn nộp chưa nêu" if vi else "deadline not stated"
    why = ""
    if with_reason and m.reasons:
        why = " – " + "; ".join(m.reasons if vi else m.reasons_en)
    elif m.status == "ok":
        # ghi các điều kiện đã đối chiếu và khớp, để người dùng thấy vì sao học bổng này được gợi ý
        oks = [CHECK_LABELS[k][0 if vi else 1] for k, st in m.checks if st == "ok"]
        if oks:
            why = (" – khớp: " if vi else " – matched: ") + ", ".join(oks)
    return f"- {m.facts.name}: {when}{why} {cite}"


def format_matches(ms: list[Match], vi: bool, profile: dict | None = None) -> tuple[str, list[str]]:
    """(câu trả lời có trích dẫn, ghi chú không cần trích dẫn do mã tạo ra)."""
    groups = {
        "ok": [m for m in ms if not m.expired and m.status == "ok"],
        "check": [m for m in ms if not m.expired and m.status == "check"],
        "expired": [m for m in ms if m.expired and m.status != "fail"],
    }
    titles = ({"ok": "Phù hợp sơ bộ, còn hạn nộp:", "check": "Có thể phù hợp, cần kiểm tra thêm:",
               "expired": "Phù hợp nhưng đã hết hạn đợt này (theo dõi đợt sau):"} if vi else
              {"ok": "Likely match, still open:", "check": "Possible match, needs checking:",
               "expired": "Match but closed for this round (watch the next round):"})
    lines: list[str] = []
    hidden = 0
    budget = MAX_ANSWER_CHARS
    for key in ("ok", "check", "expired"):
        rows = groups[key][: LIMITS[key]]
        hidden += len(groups[key]) - len(rows)
        block = [titles[key]]
        for m in rows:
            line = _line(m, vi, with_reason=key == "check")
            if sum(len(x) + 1 for x in lines + block) + len(line) > budget:
                hidden += 1          # hết chỗ: phần còn lại tóm tắt trong ghi chú
                continue
            block.append(line)
        if len(block) > 1:
            lines += block + [""]
    fails = sum(1 for m in ms if m.status == "fail")
    # lý do chưa phù hợp, đếm theo điều kiện: người dùng thấy ngay điều kiện nào loại nhiều học bổng nhất để kiểm tra lại hồ sơ
    why_fail: dict[str, int] = {}
    for m in ms:
        if m.status == "fail":
            for k, st in m.checks:
                if st == "fail":
                    why_fail[k] = why_fail.get(k, 0) + 1
    top = sorted(why_fail.items(), key=lambda kv: -kv[1])[:4]
    notes = []
    if vi:
        notes.append(f"(So khớp sơ bộ theo hồ sơ của bạn với điều kiện ghi trong kho: {sum(len(g) for g in groups.values())} học bổng "
                     f"có thể phù hợp, {fails} chưa phù hợp. Điểm, ngoại ngữ và xét tuyển do từng trường quyết định; "
                     "hãy kiểm tra trang chính thức trước khi nộp.)")
        if hidden:
            notes.append(f"Còn {hidden} học bổng khác cũng có thể phù hợp; hỏi riêng theo tên hoặc bậc học để xem thêm.")
        if top:
            notes.append("Học bổng chưa phù hợp chủ yếu vì: " + ", ".join(f"{CHECK_LABELS[k][0]} ({n})" for k, n in top)
                         + ". Nếu hồ sơ ghi sai điều kiện nào, hãy sửa ở mục Hồ sơ của tôi.")
        if (profile or {}).get("ielts") is not None:
            notes.append("Chỉ Fulbright và Australia Awards ghi mức IELTS riêng; các học bổng khác áp dụng yêu cầu tiếng Anh của từng khóa học.")
    else:
        notes.append(f"(Preliminary match of your profile against the conditions in the database: "
                     f"{sum(len(g) for g in groups.values())} possible, {fails} not matching. Grades, language scores and "
                     "admission are decided by each university; check the official page before applying.)")
        if hidden:
            notes.append(f"{hidden} more scholarships may also match; ask by name or study level to see them.")
        if top:
            notes.append("Scholarships not matching, mainly because of: " + ", ".join(f"{CHECK_LABELS[k][1]} ({n})" for k, n in top)
                         + ". If your profile is wrong on any of these, update it in My profile.")
        if (profile or {}).get("ielts") is not None:
            notes.append("Only Fulbright and Australia Awards state their own IELTS level; the others use each course's English requirement.")
    return "\n".join(lines).strip(), notes


def describe_profile(p: dict, vi: bool) -> str:
    """Một dòng tóm tắt hồ sơ đã dùng, để người dùng biết hệ thống hiểu mình thế nào."""
    if vi:
        stage = {"high_school": "học sinh THPT", "university": "sinh viên đại học", "graduated": "đã tốt nghiệp đại học"}.get(p.get("stage"), "chưa rõ bậc học")
        parts = [stage + (f" năm {p['year']}" if p.get("year") else "")]
        if p.get("field"):
            parts.append(FIELD_VI[p["field"]] if p["field"] == "other" else "ngành " + FIELD_VI[p["field"]])
        if p.get("gpa") is not None:
            parts.append(f"GPA {p['gpa']:g}/{p['gpa_scale']}")
        if p.get("work_years") is not None:
            parts.append(f"{p['work_years']:g} năm kinh nghiệm làm việc")
        if p.get("ielts") is not None:
            parts.append(f"IELTS {p['ielts']:.1f}")
        if p.get("funding"):
            parts.append({"self": "chưa có tài trợ nào khác", "partial": "đã có tài trợ một phần từ nơi khác",
                          "full": "đã có tài trợ toàn phần từ nơi khác"}[p["funding"]])
        if p.get("need"):
            parts.append({"full": "cần học bổng toàn phần", "tuition": "cần học bổng toàn bộ học phí",
                          "any": "hỗ trợ một phần cũng được"}[p["need"]])
        return "Hồ sơ đã dùng: " + ", ".join(parts) + "."
    stage = {"high_school": "high-school student", "university": "university student", "graduated": "university graduate"}.get(p.get("stage"), "stage unknown")
    parts = [stage + (f", year {p['year']}" if p.get("year") else "")]
    if p.get("field"):
        parts.append("field: " + p["field"])
    if p.get("gpa") is not None:
        parts.append(f"GPA {p['gpa']:g}/{p['gpa_scale']}")
    if p.get("work_years") is not None:
        parts.append(f"{p['work_years']:g} years of work experience")
    if p.get("ielts") is not None:
        parts.append(f"IELTS {p['ielts']:.1f}")
    if p.get("funding"):
        parts.append({"self": "no other sponsor", "partial": "already partly sponsored elsewhere",
                      "full": "already fully sponsored elsewhere"}[p["funding"]])
    if p.get("need"):
        parts.append({"full": "needs full funding", "tuition": "needs full tuition",
                      "any": "partial support is fine"}[p["need"]])
    return "Profile used: " + "; ".join(parts) + "."


# ── bảng điều kiện để đối chiếu (grag criteria) ──────────────────────────────
TRACK_VI = {"undergraduate_entry": "vào đại học", "postgraduate": "sau đại học", "enrolled_vn": "SV đang học ở VN"}


def criteria_table(facts: dict[str, Facts], criteria: dict[str, dict]) -> list[list[str]]:
    """Mỗi học bổng một dòng: điều kiện hệ thống dùng để ghép, kèm mã đoạn nguồn. Dùng để nhóm và giảng viên đối chiếu."""
    rows = [["Học bổng", "Nhóm", "Bậc học", "Mức tài trợ", "Kinh nghiệm", "Tiếng Anh", "Điều kiện khác", "Hạn nộp"]]
    grp = {"ug": "Du học đại học", "pg": "Du học sau đại học", "both": "Du học, cả hai bậc", "vn": "Doanh nghiệp (SV ở VN)"}
    for doc, c in sorted(criteria.items(), key=lambda kv: (group_of(kv[1]), facts[kv[0]].name)):
        f = facts[doc]
        other = []
        if c.get("fields"):
            other.append("chỉ một số ngành")
        if c.get("excluded_fields"):
            other.append("loại trừ ngành: " + ", ".join(FIELD_VI[x] for x in c["excluded_fields"]["fields"]))
        if c.get("min_gpa"):
            other.append(f"GPA tối thiểu {c['min_gpa']['value']:g}/{c['min_gpa']['scale']}")
        if c.get("nationality", {}).get("status") == "check":
            other.append("cần kiểm tra quốc tịch")
        if c.get("funding"):
            other.append("không nhận người đã có tài trợ toàn phần" if c["funding"]["rule"] != "self_funded" else "yêu cầu tự túc")
        if c.get("years"):
            other.append("năm học: " + ", ".join(str(y) for y in c["years"]))
        rows.append([f.name, grp[group_of(c)], ", ".join(TRACK_VI[t] for t in c["tracks"]),
                     COVERAGE_LABELS[c["coverage"]["level"]][0],
                     c["work_experience"]["label_vi"] if c.get("work_experience") else "không yêu cầu",
                     c["english"]["label_vi"] if c.get("english") else
                     ("không nêu" if group_of(c) == "vn" else "theo yêu cầu khóa học"),
                     "; ".join(other) or "không", f.deadline.strftime("%d/%m/%Y") if f.deadline else "chưa nêu"])
    return rows
