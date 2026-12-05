"""Công cụ 4: so khớp hồ sơ với điều kiện học bổng."""

import itertools
import json
from datetime import date

import pytest

from guarded_rag import matching, tools
from guarded_rag.config import ROOT, Settings
from guarded_rag.graph import answer
from guarded_rag.kb import load_kb
from guarded_rag.llm import ScriptedLLM
from guarded_rag.validators import validate

ON = date(2026, 12, 3)


@pytest.fixture(scope="module")
def kb():
    return load_kb(Settings().kb_dir)


@pytest.fixture(scope="module")
def data(kb):
    return tools.load_facts(kb), matching.load_criteria(kb, ROOT / "data" / "criteria.json")


def status(data, profile, doc):
    facts, crit = data
    return next(m for m in matching.match(matching.parse_profile(profile), facts, crit, ON) if m.facts.doc == doc)


def test_moi_dieu_kien_deu_trich_nguyen_van_tu_kho(kb, data):
    # load_criteria báo lỗi nếu câu trích không có trong kho; ở đây kiểm tra thêm là phủ đủ 20 học bổng
    facts, crit = data
    assert set(crit) == set(facts) and len(crit) == 28


def test_cau_trich_khong_co_trong_kho_bi_bao_loi(kb, tmp_path):
    bad = {"scholarships": [{"doc": "reach-oxford-scholarship-2027", "tracks": {"undergraduate_entry": "câu không có trong kho"}}]}
    path = tmp_path / "criteria.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        matching.load_criteria(kb, path)


def test_ho_so_chi_nhan_gia_tri_hop_le():
    p = matching.parse_profile({"stage": "hacker", "year": "99", "field": "<script>", "gpa": 11, "gpa_scale": 10, "funding": "x"})
    assert p == {}
    p = matching.parse_profile({"stage": "university", "year": "3", "field": "finance", "gpa": "8.5", "gpa_scale": "10"})
    assert p == {"stage": "university", "year": 3, "field": "finance", "gpa": 8.5, "gpa_scale": 10}
    assert matching.parse_profile({"stage": "high_school", "year": 2}) == {"stage": "high_school"}   # năm học chỉ dùng cho sinh viên
    assert matching.parse_profile("not a dict") == {}


def test_dieu_noi_trong_cau_hoi_ghi_de_ho_so_da_luu():
    saved = {"stage": "high_school", "funding": "self"}
    assert matching.merge_profiles(saved, {"stage": "graduated"}) == {"stage": "graduated", "funding": "self"}


@pytest.mark.parametrize("profile, doc, expected", [
    ({"stage": "high_school"}, "durham-inspiring-excellence-undergraduate-scholarship-2027", "ok"),
    ({"stage": "university", "year": 2}, "durham-inspiring-excellence-undergraduate-scholarship-2027", "fail"),
    ({"stage": "university", "year": 2}, "lester-b-pearson-international-scholarship", "fail"),
    ({"stage": "graduated"}, "bristol-think-big-scholarship-2027", "ok"),
    ({"stage": "university", "year": 4}, "bristol-think-big-scholarship-2027", "check"),
    ({"stage": "high_school"}, "taiwanicdf-international-higher-education-scholarship-2027", "check"),   # quốc gia chưa rõ
    ({"stage": "university", "year": 3, "field": "finance", "gpa": 8.5, "gpa_scale": 10}, "future-vpbanker-scholarship-2026", "ok"),
    ({"stage": "university", "year": 3, "field": "finance", "gpa": 7.5, "gpa_scale": 10}, "future-vpbanker-scholarship-2026", "fail"),
    ({"stage": "university", "year": 3, "field": "finance", "gpa": 3.5, "gpa_scale": 4}, "future-vpbanker-scholarship-2026", "check"),
    ({"stage": "university", "year": 1, "field": "finance"}, "future-vpbanker-scholarship-2026", "fail"),
    ({"stage": "university", "year": 1, "field": "accounting"}, "kle-companion-scholarship-2026", "ok"),
    ({"stage": "high_school", "funding": "full"}, "york-international-undergraduate-scholarship-2027", "fail"),
    ({"stage": "high_school", "funding": "self", "field": "economics"}, "exeter-undergraduate-scholarship-vietnam-2027", "ok"),
    ({"stage": "high_school", "funding": "partial", "field": "economics"}, "exeter-undergraduate-scholarship-vietnam-2027", "check"),
    ({"stage": "high_school", "field": "medicine"}, "reach-oxford-scholarship-2027", "fail"),
])
def test_ket_qua_so_khop(data, profile, doc, expected):
    assert status(data, profile, doc).status == expected


def test_hoc_bong_het_han_duoc_tach_rieng(data):
    m = status(data, {"stage": "university", "year": 1, "field": "accounting"}, "kle-companion-scholarship-2026")
    assert m.expired


def test_moi_to_hop_ho_so_deu_qua_validator(kb, data):
    facts, crit = data
    chunks = kb.by_id()
    for stage, year, fld, fund, need, vi in itertools.product([None, "high_school", "university", "graduated"], [None, 1, 3],
                                                       [None, "finance", "medicine"], [None, "self", "full"], [None, "full", "tuition"],
                                                       [True, False]):
        p = matching.parse_profile({"stage": stage, "year": year, "field": fld, "funding": fund, "need": need,
                                    "gpa": 8.5, "gpa_scale": 10})
        ms = matching.match(p, facts, crit, ON)
        text, _ = matching.format_matches(ms, vi)
        evidence = {c: chunks[c].text for m in ms for c in m.cites}
        assert len(text) <= 1700
        assert validate(text, evidence) == [], (p, vi)


def test_hoi_lai_khi_chua_biet_ho_so(kb):
    r = answer("Học bổng nào phù hợp với tôi?", ScriptedLLM(), kb, use_llm_judge=False)
    assert r.status == "need_profile" and r.intent == "match" and not r.citations


def test_dung_ho_so_tu_giao_dien(kb, monkeypatch):
    monkeypatch.setenv("GRAG_TODAY", "2026-12-03")
    r = answer("Học bổng nào phù hợp với tôi?", ScriptedLLM(), kb, use_llm_judge=False,
               profile={"stage": "graduated", "field": "business"})
    assert r.status == "answered" and r.intent == "match"
    assert "bristol-think-big-scholarship-2027#1" in r.citations
    assert "Hồ sơ đã dùng: đã tốt nghiệp đại học" in r.answer


class RecordingLLM(ScriptedLLM):
    """Ghi lại phần dữ liệu (không tính prompt hệ thống cố định) gửi cho mô hình."""

    def __init__(self):
        super().__init__()
        self.sent = []

    def complete(self, system, user):
        self.sent.append(user)
        return super().complete(system, user)


def test_ho_so_tren_giao_dien_khong_bao_gio_gui_cho_mo_hinh(kb):
    llm = RecordingLLM()
    answer("Học bổng nào phù hợp với tôi?", llm, kb, use_llm_judge=False,
           profile={"stage": "university", "year": 3, "field": "finance", "gpa": 8.75, "gpa_scale": 10})
    assert llm.sent and not any("8.75" in x or "finance" in x for x in llm.sent)


# ── mức học bổng cần (góp ý buổi demo 05/12: "có tài trợ một phần" bị hiểu nhầm là mức học bổng cần) ──
def test_moi_hoc_bong_co_muc_tai_tro_trich_tu_kho(data):
    _, crit = data
    assert all(c["coverage"]["level"] in matching.COVERAGE and c["coverage"]["cite"] for c in crit.values())


@pytest.mark.parametrize("need,doc,expected", [
    ("full", "chevening-scholarships-2027", "ok"),                        # học phí và sinh hoạt phí
    ("full", "aalto-university-excellence-scholarship-2027", "fail"),     # chỉ miễn học phí
    ("full", "york-international-undergraduate-scholarship-2027", "fail"),  # GBP 5,000 mỗi năm
    ("full", "apu-tuition-reduction-scholarship-international-students", "check"),  # 30–100% tùy hồ sơ
    ("tuition", "aalto-university-excellence-scholarship-2027", "ok"),
    ("tuition", "york-international-undergraduate-scholarship-2027", "fail"),
    ("any", "york-international-undergraduate-scholarship-2027", "ok"),
    (None, "york-international-undergraduate-scholarship-2027", "ok"),   # không nêu thì không lọc
])
def test_loc_theo_muc_hoc_bong_can(data, need, doc, expected):
    stage = "graduated" if doc == "chevening-scholarships-2027" else "high_school"
    m = status(data, {"stage": stage, "need": need}, doc)
    assert m.status == expected
    if expected == "fail":
        assert any("học phí" in r or "một phần" in r for r in m.reasons)


def test_tai_tro_da_co_khac_muc_hoc_bong_can(data):
    # "đã có tài trợ một phần" không làm học bổng một phần bị loại; chỉ "cần toàn phần" mới loại
    assert status(data, {"stage": "high_school", "funding": "partial"}, "york-international-undergraduate-scholarship-2027").status == "ok"
    assert status(data, {"stage": "high_school", "need": "full"}, "york-international-undergraduate-scholarship-2027").status == "fail"


def test_muc_can_sai_dinh_dang_bi_bo_qua():
    assert "need" not in matching.parse_profile({"stage": "high_school", "need": "everything"})


def test_ho_so_mo_ta_ro_hai_y_tai_chinh():
    s = matching.describe_profile({"stage": "high_school", "funding": "partial", "need": "full"}, vi=True)
    assert "đã có tài trợ một phần từ nơi khác" in s and "cần học bổng toàn phần" in s
