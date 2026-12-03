"""Công cụ 5: checklist giấy tờ và danh sách học bổng đang theo dõi."""

import importlib
import json
from datetime import date

import pytest

from guarded_rag import checklist, feed, matching, tools
from guarded_rag.config import ROOT, Settings
from guarded_rag.kb import load_kb


@pytest.fixture(scope="module")
def kb():
    return load_kb(Settings().kb_dir)


@pytest.fixture(scope="module")
def lists(kb):
    return checklist.load_checklists(kb, ROOT / "data" / "checklists.json")


def test_moi_hoc_bong_deu_co_checklist_trich_tu_kho(kb, lists):
    facts = tools.load_facts(kb)
    assert set(lists) == set(facts)
    for doc, c in lists.items():
        assert c["cite"] == f"{doc}#3"                                   # đoạn Required documents
        assert any(i["type"] == "task" for i in c["items"]), doc
        assert all(i["vi"].strip() and i["en"].strip() for i in c["items"])


def test_danh_muc_chua_day_du_duoc_danh_dau(lists):
    assert lists["future-vpbanker-scholarship-2026"]["incomplete"]
    assert not lists["reach-oxford-scholarship-2027"]["incomplete"]
    assert sum(c["incomplete"] for c in lists.values()) == 13


def test_cau_trich_bia_bi_bao_loi(kb, tmp_path):
    data = json.loads((ROOT / "data" / "checklists.json").read_text(encoding="utf-8"))
    data["scholarships"][0]["items"].append({"id": "m99", "type": "task", "vi": "Giấy khám sức khỏe", "en": "Health certificate",
                                             "quote": "health certificate"})
    path = tmp_path / "checklists.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        checklist.load_checklists(kb, path)


def test_id_muc_khong_trung(kb, tmp_path):
    data = json.loads((ROOT / "data" / "checklists.json").read_text(encoding="utf-8"))
    items = data["scholarships"][0]["items"]
    items.append(dict(items[0]))
    path = tmp_path / "checklists.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        checklist.load_checklists(kb, path)


def test_lich_theo_danh_sach_theo_doi(kb):
    facts = tools.load_facts(kb)
    crit = matching.load_criteria(kb, ROOT / "data" / "criteria.json")
    ics = feed.calendar_feed(facts, crit, date(2026, 12, 3), docs=["reach-oxford-scholarship-2027", "future-vpbanker-scholarship-2026"])
    assert "reach-oxford-scholarship-2027@opphunter" in ics
    assert "vpbanker" not in ics                                          # đã hết hạn
    assert "Các học bổng bạn đang theo dõi" in ics.replace("\r\n ", "")


def test_api_danh_muc_va_lich_theo_doi(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    monkeypatch.setenv("GRAG_OFFLINE", "1")
    monkeypatch.setenv("GRAG_TODAY", "2026-12-03")
    import api
    api = importlib.reload(api)
    c = TestClient(api.app)
    j = c.get("/scholarships").json()
    assert j["today"] == "2026-12-03" and len(j["scholarships"]) == 28
    assert "quote" not in json.dumps(j)                                   # giao diện không cần câu trích, gửi gọn
    ics = c.get("/calendar.ics", params={"docs": "reach-oxford-scholarship-2027,khong-co-that,<script>"}).text
    assert ics.count("BEGIN:VEVENT") == 2 and "<script>" not in ics and "khong-co-that" not in ics


def test_ten_ngan_tren_tem():
    from guarded_rag.checklist import short_name
    assert short_name("Undergraduate Excellence Scholarship 2027 (University of Reading)") == "Reading"
    assert short_name("Inspiring Excellence Undergraduate Scholarship 2027 (Durham University)") == "Durham"
    assert short_name("SI Scholarship for Global Professionals 2027/28 (Swedish Institute)") == "SI"
    assert short_name("APU Tuition Reduction Scholarship for International Students (Ritsumeikan Asia Pacific University)") == "APU"
    assert short_name("Fulbright Master's Scholarship for Vietnam 2028-2029") == "Fulbright"
