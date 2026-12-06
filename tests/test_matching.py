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
    m = status(data, {"stage": stage, "need": need, "work_years": 3}, doc)   # Chevening còn yêu cầu 2 năm kinh nghiệm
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



# ── kinh nghiệm làm việc và IELTS (góp ý của Thanh 06/12) ─────────────────────
@pytest.mark.parametrize("prof,doc,expected", [
    ({"stage": "graduated"}, "chevening-scholarships-2027", "check"),                       # chưa nêu kinh nghiệm
    ({"stage": "graduated", "work_years": 1}, "chevening-scholarships-2027", "fail"),       # cần 2 năm
    ({"stage": "graduated", "work_years": 2}, "chevening-scholarships-2027", "ok"),
    ({"stage": "university", "year": 4}, "chevening-scholarships-2027", "fail"),           # kinh nghiệm phải sau khi tốt nghiệp
    ({"stage": "graduated", "field": "it", "work_years": 1.5}, "si-scholarship-global-professionals-2027", "ok"),   # 3.000 giờ
    ({"stage": "graduated", "work_years": 1}, "si-scholarship-global-professionals-2027", "fail"),
    ({"stage": "graduated", "work_years": 3}, "fulbright-masters-scholarship-vietnam-2028", "check"),  # chưa nêu IELTS
    ({"stage": "graduated", "work_years": 3, "ielts": 6.5}, "fulbright-masters-scholarship-vietnam-2028", "ok"),
    ({"stage": "graduated", "work_years": 3, "ielts": 6.0}, "fulbright-masters-scholarship-vietnam-2028", "fail"),
    ({"stage": "graduated", "work_years": 3, "ielts": 6.0}, "australia-awards-scholarships-vietnam-2027", "check"),  # 6.0 hay 6.5 tùy khu vực
    ({"stage": "graduated", "work_years": 3, "ielts": 4.5}, "australia-awards-scholarships-vietnam-2027", "fail"),
    ({"stage": "graduated", "work_years": 3, "ielts": 7.0}, "australia-awards-scholarships-vietnam-2027", "ok"),
])
def test_kinh_nghiem_va_ielts(data, prof, doc, expected):
    assert status(data, prof, doc).status == expected


def test_bang_doi_chieu_ghi_tung_dieu_kien(data):
    m = status(data, {"stage": "graduated", "need": "full", "work_years": 1, "ielts": 7}, "chevening-scholarships-2027")
    checks = dict(m.checks)
    assert checks == {"stage": "ok", "coverage": "ok", "work": "fail"}
    assert any("kinh nghiệm" in r for r in m.reasons)


def test_hoc_bong_khong_yeu_cau_thi_khong_doi_chieu(data):
    m = status(data, {"stage": "high_school", "work_years": 0, "ielts": 5}, "reach-oxford-scholarship-2027")
    assert "work" not in dict(m.checks) and "english" not in dict(m.checks) and m.status == "ok"


def test_ho_so_kinh_nghiem_ielts_sai_dinh_dang_bi_bo_qua():
    p = matching.parse_profile({"stage": "graduated", "work_years": "nhiều", "ielts": 12})
    assert "work_years" not in p and "ielts" not in p
    assert matching.parse_profile({"stage": "graduated", "work_years": "2.3", "ielts": "6.7"}) == {
        "stage": "graduated", "work_years": 2.5, "ielts": 6.5}


def test_cau_tra_loi_ghi_dieu_kien_da_khop_va_qua_validator(kb):
    from guarded_rag.graph import answer
    from guarded_rag.llm import ScriptedLLM
    r = answer("Mình phù hợp với học bổng nào?", ScriptedLLM(), kb, use_llm_judge=False,
               profile={"stage": "graduated", "need": "full", "work_years": 2, "ielts": 6.5})
    assert r.status == "answered" and r.intent == "match"
    line = next(l for l in r.answer.splitlines() if l.startswith("- Fulbright"))
    assert "khớp: bậc học, mức tài trợ, kinh nghiệm làm việc, tiếng Anh" in line
    assert "IELTS 6.5" in r.answer and "Chỉ Fulbright và Australia Awards" in r.answer


def test_ghi_chu_dem_ly_do_chua_phu_hop():
    from guarded_rag.matching import format_matches, match
    from guarded_rag.config import ROOT, Settings
    from guarded_rag.kb import load_kb
    from guarded_rag import tools, matching as mt
    kb = load_kb(Settings().kb_dir)
    crit = mt.load_criteria(kb, ROOT / "data" / "criteria.json")
    facts = tools.load_facts(kb)
    ms = match({"stage": "graduated", "work_years": 1, "need": "full"}, facts, crit, ON)
    _, notes = format_matches(ms, True, {"stage": "graduated"})
    line = next(n for n in notes if n.startswith("Học bổng chưa phù hợp chủ yếu vì"))
    assert "bậc học" in line and "kinh nghiệm làm việc" in line


def test_bang_dieu_kien_du_28_hoc_bong_va_khop_file_trong_docs():
    from guarded_rag import tools, matching as mt
    from guarded_rag.config import ROOT, Settings
    from guarded_rag.kb import load_kb
    kb = load_kb(Settings().kb_dir)
    rows = mt.criteria_table(tools.load_facts(kb), mt.load_criteria(kb, ROOT / "data" / "criteria.json"))
    assert len(rows) == 29 and len(set(len(r) for r in rows)) == 1
    doc = (ROOT / "docs" / "bang-dieu-kien-hoc-bong.md").read_text(encoding="utf-8")
    assert all(r[0] in doc for r in rows[1:])     # nhắc chạy lại `grag criteria` khi sửa criteria.json
