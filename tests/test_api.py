"""Test máy chủ API chạy offline: trang web, /health và status no_match."""

import importlib

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def api(monkeypatch):
    monkeypatch.setenv("GRAG_OFFLINE", "1")
    monkeypatch.setenv("GRAG_TODAY", "2026-12-01")
    import api as module
    return importlib.reload(module)   # đọc lại biến môi trường, bộ đếm bắt đầu từ 0


def test_home_serves_the_web_page_and_health_reports_the_kb(api):
    c = TestClient(api.app)
    r = c.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert c.get("/health").json()["chunks"] == 85


def test_list_with_no_match_reports_no_match(api):
    c = TestClient(api.app)
    r = c.post("/chat", json={"message": "Which scholarships for master's students close before 2026-12-05?", "lang": "en"}).json()
    assert r["status"] == "no_match" and r["intent"] == "list"

def test_request_qua_lon_bi_tu_choi_va_co_header_bao_mat(api):
    c = TestClient(api.app)
    big = {"message": "Aalto deadline?", "history": [{"role": "user", "text": "a" * 70_000}]}
    assert c.post("/chat", json=big).status_code == 413
    home = c.get("/")
    assert "frame-ancestors 'none'" in home.headers["content-security-policy"]
    assert home.headers["x-frame-options"] == "DENY"


def test_ho_so_gui_kem_cau_hoi(api):
    c = TestClient(api.app)
    r = c.post("/chat", json={"message": "Which scholarships suit me?", "lang": "en",
                              "profile": {"stage": "graduated", "field": "business", "gpa": "abc"}}).json()
    assert r["intent"] == "match" and r["status"] == "answered"
    steps = [s["step"] for s in r["agent"]["steps"]]
    assert "match_tool" in steps
    assert c.post("/chat", json={"message": "Which scholarships suit me?", "profile": "junk"}).json()["status"] == "need_profile"


def test_ghep_ho_so_cho_trang_chu_chi_chay_luat(api):
    c = TestClient(api.app)
    assert c.post("/match", json={"profile": None}).json()["matches"] == []
    ms = c.post("/match", json={"profile": {"stage": "high_school", "field": "business"}}).json()["matches"]
    ids = {m["id"] for m in ms}
    assert "durham-inspiring-excellence-undergraduate-scholarship-2027" in ids
    assert all(m["status"] in ("ok", "check") for m in ms)
    # hồ sơ sai định dạng bị bỏ qua, không lỗi
    assert c.post("/match", json={"profile": {"stage": "<script>", "gpa": "abc"}}).status_code == 200


def test_font_tu_host_va_chan_duong_dan_la(api):
    c = TestClient(api.app)
    r = c.get("/fonts/be-vietnam-pro-vietnamese-400-normal.woff2")
    assert r.status_code == 200 and r.headers["content-type"] == "font/woff2"
    for bad in ("/fonts/..%2Fapi.py", "/fonts/api.py", "/fonts/khong-co.woff2"):
        assert c.get(bad).status_code == 404


def test_font_svn_gilroy_tai_tu_may_chu(api):
    html = TestClient(api.app).get("/").text
    for name in ("regular", "semibold", "bold", "extrabold"):
        assert f"/fonts/svn-gilroy-{name}.woff2" in html
        assert TestClient(api.app).get(f"/fonts/svn-gilroy-{name}.woff2").status_code == 200
    assert "local(" not in html   # không dùng bản cài trên máy người xem, để mọi thiết bị hiển thị giống nhau


def test_thieu_file_gilroy_thi_trang_khong_goi_toi(api, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "FONTS", tmp_path)
    html = api._page()
    assert "/fonts/svn-gilroy-" not in html and '"SVN Gilroy"' in html   # vẫn còn trong danh sách font, chỉ bỏ file
