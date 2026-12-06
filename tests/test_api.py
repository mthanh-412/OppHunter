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


def test_gioi_han_tan_suat_theo_ip_that(api, monkeypatch):
    monkeypatch.setattr(api, "PER_MIN", 3)
    c = TestClient(api.app)
    codes = [c.post("/chat", json={"message": "Aalto?"}).status_code for _ in range(5)]
    assert codes.count(200) == 3 and codes[-1] == 429


def test_khong_tin_header_client_tu_gui_de_qua_mat_gioi_han(api, monkeypatch):
    """True-Client-IP do client gửi (gói Cloudflare thường) không được tin: đổi nó không lách được giới hạn."""
    monkeypatch.setattr(api, "PER_MIN", 3)
    c = TestClient(api.app)
    codes = [c.post("/chat", json={"message": "Aalto?"}, headers={"True-Client-IP": f"9.9.9.{i}"}).status_code
             for i in range(5)]
    assert 429 in codes   # vẫn bị chặn dù đổi IP giả mỗi lần


def test_chi_tin_header_proxy_dat(api, monkeypatch):
    monkeypatch.setattr(api, "TRUSTED_IP_HEADER", "cf-connecting-ip")
    monkeypatch.setattr(api, "PER_MIN", 2)
    c = TestClient(api.app)
    # hai IP khác nhau do proxy đặt -> đếm riêng, không ai chạm trần
    a = [c.post("/chat", json={"message": "Aalto?"}, headers={"CF-Connecting-IP": "1.1.1.1"}).status_code for _ in range(2)]
    b = [c.post("/chat", json={"message": "Aalto?"}, headers={"CF-Connecting-IP": "2.2.2.2"}).status_code for _ in range(2)]
    assert a == [200, 200] and b == [200, 200]
    assert c.post("/chat", json={"message": "Aalto?"}, headers={"CF-Connecting-IP": "1.1.1.1"}).status_code == 429


def test_tran_toan_he_thong_chan_dot_sach_quota(api, monkeypatch):
    """Dù giả nhiều IP, trần toàn hệ thống/phút vẫn chặn trước khi chạm trần ngày."""
    monkeypatch.setattr(api, "PER_MIN", 1000)
    monkeypatch.setattr(api, "GLOBAL_PER_MIN", 5)
    c = TestClient(api.app)
    codes = [c.post("/chat", json={"message": "Aalto?"}, headers={"CF-Connecting-IP": f"3.3.3.{i}"}).status_code
             for i in range(8)]
    assert codes.count(200) == 5 and codes[-1] == 429


def test_bo_nho_khong_phinh_vo_han(api, monkeypatch):
    monkeypatch.setattr(api, "PER_MIN", 1000)
    monkeypatch.setattr(api, "GLOBAL_PER_MIN", 100000)
    monkeypatch.setattr(api, "MAX_TRACKED_IPS", 50)
    c = TestClient(api.app)
    for i in range(400):
        c.post("/chat", json={"message": "Aalto?"}, headers={"CF-Connecting-IP": f"4.4.{i // 256}.{i % 256}"})
    assert len(api._hits) <= 50   # số IP theo dõi bị giới hạn


def test_endpoint_chay_bang_ma_cung_bi_gioi_han(api, monkeypatch):
    monkeypatch.setattr(api, "LIGHT_PER_MIN", 3)
    c = TestClient(api.app)
    codes = [c.get("/scholarships").status_code for _ in range(5)]
    assert codes.count(200) == 3 and codes[-1] == 429
    assert c.post("/match", json={"profile": {"stage": "university", "year": 2}}).status_code == 429


def test_cau_hoi_chi_co_ky_tu_vo_hinh_bi_tu_choi(api):
    # trước đây "​" lọt qua kiểm tra rỗng và vẫn tốn lượt gọi mô hình
    c = TestClient(api.app)
    for msg in ["​", "​ 　", "﻿ ⁠", "­"]:
        assert c.post("/chat", json={"message": msg}).status_code == 400, repr(msg)
        assert c.post("/chat/stream", json={"message": msg}).status_code == 400, repr(msg)
    assert c.post("/chat", json={"message": "​Aalto deadline?"}).status_code == 200


def test_danh_muc_co_nhom_va_muc_tai_tro(api):
    rows = TestClient(api.app).get("/scholarships").json()["scholarships"]
    by = {x["id"]: x for x in rows}
    assert by["chevening-scholarships-2027"]["group"] == "pg" and by["chevening-scholarships-2027"]["coverage"] == "full"
    assert all(x["group"] in ("ug", "pg", "both", "vn") and x["coverage"] for x in rows)


def test_match_tra_ve_bang_doi_chieu(api):
    r = TestClient(api.app).post("/match", json={"profile": {"stage": "graduated", "work_years": 3, "ielts": 7}}).json()
    fb = next(m for m in r["matches"] if m["id"] == "fulbright-masters-scholarship-vietnam-2028")
    assert ["work", "ok"] in fb["checks"] and ["english", "ok"] in fb["checks"]
