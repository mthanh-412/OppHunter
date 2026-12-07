"""Mô hình chậm hoặc quá tải (Gemini trả 429 / hết thời gian chờ): agent phải trả lời dự phòng trong thời gian
cho phép và nói rõ lý do, không treo request hay trả lỗi 502."""
import time

import pytest

from guarded_rag.config import Settings
from guarded_rag.graph import BUSY_VI, WRITE_SYSTEM, WRITE_SYSTEM_VI, answer
from guarded_rag.kb import load_kb
from guarded_rag.llm import OpenAICompatLLM, ScriptedLLM

S = Settings()
KB = load_kb(S.kb_dir)
Q_VI = "So sánh học bổng Reach Oxford và Durham"


class Overloaded(Exception):
    pass


class WriterDown(ScriptedLLM):
    """Các bước khác chạy bình thường, riêng lượt viết câu trả lời thì mô hình báo quá tải."""

    def complete(self, system, user):
        if system in (WRITE_SYSTEM, WRITE_SYSTEM_VI):
            self.calls += 1
            raise Overloaded("429 RESOURCE_EXHAUSTED")
        return super().complete(system, user)


class AllDown(ScriptedLLM):
    def complete(self, system, user):
        self.calls += 1
        raise Overloaded("timeout")


def steps(r):
    return [t["step"] for t in r.trace]


def test_mo_hinh_loi_khi_viet_thi_tra_loi_du_phong_va_noi_ro_ly_do():
    r = answer(Q_VI, WriterDown(), KB, S)
    assert r.status == "fallback" and r.citations
    assert r.answer.startswith("Mô hình AI đang phản hồi chậm")
    assert "repair" not in steps(r) and "verify" not in steps(r)
    assert any(t.get("reason") == "model_slow" for t in r.trace)


def test_mo_hinh_loi_hoan_toan_khong_gui_cau_hoi_chua_kiem_tra():
    # bộ lọc LLM judge không chạy được: không cho câu hỏi đi tiếp tới các bước gọi mô hình
    llm = AllDown()
    r = answer(Q_VI, llm, KB, S)
    assert r.status == "fallback" and r.answer == BUSY_VI
    assert "plan" not in steps(r) and "write" not in steps(r)
    assert llm.calls == 1


def test_het_thoi_gian_thi_bao_mo_hinh_cham():
    r = answer(Q_VI, ScriptedLLM(), KB, Settings(deadline_s=0.0))
    assert r.status == "fallback"
    assert r.answer.startswith("Mô hình AI đang phản hồi chậm") or r.answer == BUSY_VI


def test_het_ngan_sach_so_lan_goi_van_giu_thong_bao_cu():
    r = answer("Hạn nộp học bổng Reach Oxford là khi nào?", ScriptedLLM(sabotage_first_write=True), KB,
               Settings(llm_call_budget=2))
    assert r.answer.startswith("Mình chưa soạn được câu trả lời hoàn chỉnh")


def test_thoi_gian_cho_moi_lan_goi_bi_cat_theo_thoi_gian_con_lai():
    llm = OpenAICompatLLM("http://127.0.0.1:9/v1", "m", timeout=30, max_retries=2)
    assert llm.call_limits() == (30, 2)          # chưa gắn vào câu hỏi nào
    now = time.monotonic()
    llm.deadline = now + 80
    assert llm.call_limits(now) == (30, 2)       # còn nhiều thời gian
    llm.deadline = now + 40
    assert llm.call_limits(now) == (30, 0)       # không đủ cho thêm một lượt chờ: không thử lại
    llm.deadline = now + 12
    assert llm.call_limits(now) == (12, 0)
    llm.deadline = now - 1
    assert llm.call_limits(now) == (5.0, 0)      # đã quá hạn: chỉ chờ tối thiểu


def test_mac_dinh_khong_con_thu_lai_6_lan_moi_lan_120_giay(monkeypatch):
    monkeypatch.delenv("GRAG_LLM_TIMEOUT", raising=False)
    monkeypatch.delenv("GRAG_LLM_RETRIES", raising=False)
    llm = OpenAICompatLLM("http://127.0.0.1:9/v1", "m")
    assert (llm.timeout, llm.max_retries) == (30.0, 2)
    monkeypatch.setenv("GRAG_LLM_TIMEOUT", "20")
    monkeypatch.setenv("GRAG_LLM_RETRIES", "1")
    llm = OpenAICompatLLM("http://127.0.0.1:9/v1", "m")
    assert (llm.timeout, llm.max_retries) == (20.0, 1)


def test_ngan_sach_doc_tu_bien_moi_truong(monkeypatch):
    monkeypatch.setenv("GRAG_DEADLINE_S", "120")
    monkeypatch.setenv("GRAG_LLM_BUDGET", "14")
    s = Settings()
    assert (s.deadline_s, s.llm_call_budget) == (120.0, 14)


@pytest.mark.parametrize("q", [Q_VI, "Hạn nộp học bổng Reach Oxford là khi nào?"])
def test_mo_hinh_binh_thuong_khong_doi_hanh_vi(q):
    r = answer(q, ScriptedLLM(), KB, S)
    assert r.status == "answered"
