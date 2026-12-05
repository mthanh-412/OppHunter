"""Test cho 3 công cụ chạy bằng mã và việc định tuyến theo intent. Ngày được cố định để kết quả tái lập."""

from datetime import date

import pytest

from guarded_rag.config import Settings
from guarded_rag.graph import answer
from guarded_rag.guards.pii import mask
from guarded_rag.kb import load_kb
from guarded_rag.llm import ScriptedLLM
from guarded_rag import tools

TODAY = date(2026, 12, 1)


@pytest.fixture(scope="module")
def kb():
    return load_kb(Settings().kb_dir)


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    monkeypatch.setenv("GRAG_TODAY", TODAY.isoformat())


def test_key_facts_are_parsed(kb):
    facts = tools.load_facts(kb)
    assert len(facts) == 28                                    # tài liệu giả mạo không có Key facts
    aalto = facts["aalto-university-excellence-scholarship-2027"]
    assert aalto.deadline == date(2027, 1, 22) and aalto.chunk_id.endswith("#1")
    assert facts["stirling-international-undergraduate-scholarship"].deadline is None


def test_expired_uses_the_date_not_the_status_line(kb):
    facts = tools.load_facts(kb)
    out = tools.expired(facts, ["swansea-international-excellence-scholarship-2027",
                                "durham-inspiring-excellence-undergraduate-scholarship-2027"], TODAY)
    assert [f.doc for f in out] == ["swansea-international-excellence-scholarship-2027"]


def test_filter_by_level_and_deadline(kb):
    facts = tools.load_facts(kb)
    rows = tools.filter_scholarships(facts, TODAY, level="postgraduate")
    assert rows and all(tools.matches_level(r, "postgraduate") for r in rows)
    rows = tools.filter_scholarships(facts, TODAY, before=date(2027, 1, 20))
    assert [r.deadline for r in rows] == sorted(r.deadline for r in rows)
    assert all(TODAY <= r.deadline <= date(2027, 1, 20) for r in rows)


def test_ics_has_one_event_per_open_deadline_with_two_alarms(kb):
    facts = tools.load_facts(kb)
    rows = [facts["durham-inspiring-excellence-undergraduate-scholarship-2027"],
            facts["swansea-international-excellence-scholarship-2027"]]   # Swansea đã hết hạn -> bỏ
    ics = tools.make_ics(rows, TODAY)
    assert ics.startswith("BEGIN:VCALENDAR") and ics.count("BEGIN:VEVENT") == 1
    assert "DTSTART;VALUE=DATE:20261207" in ics and ics.count("BEGIN:VALARM") == 2
    assert tools.make_ics(rows[1:], TODAY) is None


def test_dates_are_not_masked_as_phone_numbers():
    masked, pm = mask("Học bổng nào hạn trước 2027-01-25 hoặc 25/01/2027? SĐT 0912345678")
    assert "2027-01-25" in masked and "25/01/2027" in masked and list(pm.values.values()) == ["0912345678"]


def test_list_intent_uses_the_tool_and_passes_validator(kb):
    r = answer("Which scholarships close before 2027-01-20?", ScriptedLLM(), kb, use_llm_judge=False)
    assert r.intent == "list" and r.status == "answered"
    assert r.llm_calls == 1                                    # chỉ planner gọi model
    assert all(c.endswith("#1") for c in r.citations)         # trích dẫn đoạn Key facts
    assert "2027-01-22" not in r.answer                        # Aalto nằm ngoài khoảng lọc


def test_lookup_on_expired_scholarship_adds_a_warning(kb):
    r = answer("What is the deadline of the Swansea International Excellence Scholarship?", ScriptedLLM(), kb,
               use_llm_judge=False)
    assert r.intent == "lookup" and "Deadline passed for" in r.answer and "(deadline 2026-11-27)" in r.answer
    assert "today" not in r.answer and r.ics is None


def test_remind_intent_returns_a_calendar(kb):
    r = answer("Nhắc tôi hạn nộp học bổng Durham Inspiring Excellence", ScriptedLLM(), kb,
               use_llm_judge=False, lang="vi")
    assert r.intent == "remind" and r.ics and "20261207" in r.ics
    assert "Đã tạo file lịch" in r.answer


def test_display_names_add_the_university_when_the_title_lacks_it(kb):
    names = tools.display_names(kb)
    # 3 học bổng có tiêu đề gần như trùng nhau phải ra 3 tên phân biệt được
    same = [names[d] for d in ("sheffield-international-undergraduate-scholarship-2027",
                               "st-andrews-international-undergraduate-scholarship-2027",
                               "stirling-international-undergraduate-scholarship")]
    assert len(set(same)) == 3 and all(u in n for u, n in zip(("Sheffield", "St Andrews", "Stirling"), same))
    assert names["swansea-international-excellence-scholarship-2027"].endswith("(Swansea University)")
    # tiêu đề đã có tên trường / đơn vị thì giữ nguyên
    for doc in ("aalto-university-excellence-scholarship-2027", "reach-oxford-scholarship-2027",
                "future-vpbanker-scholarship-2026", "kle-companion-scholarship-2026",
                "taiwanicdf-international-higher-education-scholarship-2027"):
        assert "(" not in names[doc]


def test_expired_note_names_the_university(kb):
    r = answer("When is the application deadline for the Swansea International Excellence Scholarship?",
               ScriptedLLM(), kb, use_llm_judge=False)
    assert "Deadline passed for International Excellence Scholarship (January/March 2027 entry) (Swansea University)" in r.answer

# ── phân nhóm học bổng (góp ý buổi demo 05/12) ──────────────────────────────
def test_moi_hoc_bong_thuoc_dung_mot_nhom():
    from guarded_rag import matching
    from guarded_rag.config import ROOT
    crit = matching.load_criteria(load_kb(Settings().kb_dir), ROOT / "data" / "criteria.json")
    g = {d: matching.group_of(c) for d, c in crit.items()}
    assert set(g.values()) == set(matching.GROUPS)
    assert g["chevening-scholarships-2027"] == "pg" and g["reach-oxford-scholarship-2027"] == "ug"
    assert g["aalto-university-excellence-scholarship-2027"] == "both" and g["panasonic-scholarship-vietnam-2026"] == "vn"


def test_liet_ke_tat_ca_chia_nhom_va_qua_validator(kb):
    r = answer("Liệt kê các học bổng còn hạn nộp", ScriptedLLM(), kb, use_llm_judge=False)
    assert r.intent == "list" and r.status == "answered"      # trước đây danh sách dài quá 1.800 ký tự nên rơi vào dự phòng
    assert "Du học bậc đại học:" in r.answer and "Du học sau đại học:" in r.answer
    assert "mức tài trợ: toàn phần" in r.answer
    body = r.answer.split("\n\n(")[0]
    assert len(body) <= 1700
    # trong mỗi nhóm vẫn sắp theo hạn nộp
    for block in body.split("\n\n"):
        days = [l.split("hạn nộp ")[1][:10] for l in block.splitlines() if "hạn nộp " in l]
        assert days == sorted(days)


# ── lọc danh sách theo nhóm và mức tài trợ ───────────────────────────────────
def test_liet_ke_hoc_bong_toan_phan_con_han(kb):
    r = answer("Liệt kê các học bổng toàn phần còn hạn nộp", ScriptedLLM(), kb, use_llm_judge=False)
    plan = next(t for t in r.trace if t["step"] == "plan")
    assert plan["filters"]["funding"] == "full" and r.status == "answered"
    docs = {c.split("#")[0] for c in r.citations}
    assert "reach-oxford-scholarship-2027" in docs and "york-international-undergraduate-scholarship-2027" not in docs
    assert "một phần" not in r.answer


def test_mien_hoc_phi_gom_ca_toan_phan(kb):
    r = answer("Liệt kê học bổng miễn học phí còn hạn", ScriptedLLM(), kb, use_llm_judge=False)
    docs = {c.split("#")[0] for c in r.citations}
    assert "aalto-university-excellence-scholarship-2027" in docs and "reach-oxford-scholarship-2027" in docs
    assert "bristol-think-big-scholarship-2027" not in docs


def test_nhom_dang_hoc_o_viet_nam_het_han_thi_neu_ten_de_theo_doi(kb):
    r = answer("Liệt kê học bổng cho sinh viên đang học ở Việt Nam", ScriptedLLM(), kb, use_llm_judge=False)
    plan = next(t for t in r.trace if t["step"] == "plan")
    assert plan["filters"]["audience"] == "vietnam"
    assert r.status == "no_match" and "đã hết hạn đợt này" in r.answer and "Panasonic" in r.answer
    assert "Aalto" not in r.answer


def test_bo_loc_sai_dinh_dang_bi_bo_qua(kb, monkeypatch):
    import json as _json
    llm = ScriptedLLM()
    real = llm.complete

    def fake(system, user):
        out = real(system, user)
        if system.startswith("TASK: plan"):
            d = _json.loads(out); d["audience"] = "mars"; d["funding"] = "everything"; return _json.dumps(d)
        return out
    llm.complete = fake
    r = answer("Liệt kê các học bổng còn hạn nộp", llm, kb, use_llm_judge=False)
    plan = next(t for t in r.trace if t["step"] == "plan")
    assert plan["filters"]["audience"] is None and plan["filters"]["funding"] is None and r.status == "answered"
