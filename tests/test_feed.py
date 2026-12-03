"""Lịch đăng ký tự cập nhật (GET /calendar.ics)."""

from datetime import date

import pytest

from guarded_rag import feed, matching, tools
from guarded_rag.config import ROOT, Settings
from guarded_rag.kb import load_kb

ON = date(2026, 12, 3)


@pytest.fixture(scope="module")
def data():
    kb = load_kb(Settings().kb_dir)
    return tools.load_facts(kb), matching.load_criteria(kb, ROOT / "data" / "criteria.json")


def events(ics: str) -> list[str]:
    return ics.split("BEGIN:VEVENT")[1:]


def test_lich_dung_chuan_va_dong_khong_qua_75_byte(data):
    ics = feed.calendar_feed(*data, ON, {"stage": "high_school", "funding": "self"})
    assert ics.startswith("BEGIN:VCALENDAR\r\n") and ics.endswith("END:VCALENDAR\r\n")
    assert "REFRESH-INTERVAL;VALUE=DURATION:PT12H" in ics
    assert max(len(line.encode("utf-8")) for line in ics.split("\r\n")) <= 75


def test_uid_co_dinh_theo_hoc_bong_va_khong_trung(data):
    ics = feed.calendar_feed(*data, ON)
    uids = [line for line in ics.replace("\r\n ", "").split("\r\n") if line.startswith("UID:")]
    assert len(uids) == len(set(uids))
    assert "UID:reach-oxford-scholarship-2027@opphunter" in uids   # không gắn ngày: hạn nộp đổi thì sự kiện được cập nhật


def test_chi_gom_hoc_bong_con_han_va_hop_ho_so(data):
    ics = feed.calendar_feed(*data, ON, {"stage": "university", "year": 3, "field": "finance"})
    assert "future-vpbanker" not in ics                              # đã hết hạn
    assert "durham-inspiring" not in ics                              # chưa phù hợp: dành cho người bắt đầu đại học
    assert "bristol-think-big-scholarship-2027@opphunter" in ics      # thạc sĩ, cần kiểm tra
    assert "Cần kiểm tra" in ics.replace("\r\n ", "")


def test_moc_nhac_truoc_7_ngay_chi_khi_chua_qua(data):
    ics = feed.calendar_feed(*data, ON).replace("\r\n ", "")
    assert "UID:reading-undergraduate-excellence-scholarship-2027-nhac-truoc@opphunter" in ics   # hạn 31/12 → mốc 24/12
    assert "DTSTART;VALUE=DATE:20261224" in ics
    assert "durham-inspiring-excellence-undergraduate-scholarship-2027-nhac-truoc" not in ics   # hạn 7/12 → mốc 30/11 đã qua


def test_khong_con_hoc_bong_nao_van_tra_lich_hop_le(data):
    ics = feed.calendar_feed(*data, date(2028, 1, 1))
    assert events(ics) == [] and ics.endswith("END:VCALENDAR\r\n")


def test_api_lich_khong_nhan_gpa_va_bo_qua_tham_so_rac(monkeypatch):
    pytest.importorskip("fastapi")
    import importlib

    from fastapi.testclient import TestClient
    monkeypatch.setenv("GRAG_OFFLINE", "1")
    monkeypatch.setenv("GRAG_TODAY", "2026-12-03")
    import api
    api = importlib.reload(api)
    c = TestClient(api.app)
    base = c.get("/calendar.ics", params={"stage": "university", "year": "3", "field": "finance"})
    assert base.status_code == 200 and base.headers["content-type"].startswith("text/calendar")
    with_gpa = c.get("/calendar.ics", params={"stage": "university", "year": "3", "field": "finance", "gpa": "1", "gpa_scale": "10"})
    uids = lambda t: sorted(x for x in t.replace("\r\n ", "").split("\r\n") if x.startswith("UID:"))
    assert uids(with_gpa.text) == uids(base.text)   # GPA trên đường dẫn bị bỏ qua hoàn toàn
    junk = c.get("/calendar.ics", params={"stage": "<script>", "level": "x", "lang": "zz"})
    assert junk.status_code == 200 and "<script>" not in junk.text
