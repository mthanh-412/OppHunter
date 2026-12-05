"""Bước kiểm chứng bằng mô hình thứ hai (góp ý buổi demo 05/12: một AI tra cứu, một AI kiểm chứng lại)."""

import json

import pytest

from guarded_rag.config import Settings
from guarded_rag.graph import answer, build_graph
from guarded_rag.kb import load_kb
from guarded_rag.llm import OpenAICompatLLM, ScriptedLLM, make_verifier

Q = "What is the deadline of the Chevening scholarship?"


@pytest.fixture(scope="module")
def kb():
    return load_kb(Settings().kb_dir)


@pytest.fixture(autouse=True)
def today(monkeypatch):
    monkeypatch.setenv("GRAG_TODAY", "2026-12-01")


class Checker:
    """Mô hình kiểm chứng giả: đánh dấu các ý theo số thứ tự, hoặc báo lỗi."""
    model = "checker"

    def __init__(self, bad=(), fail=False):
        self.bad, self.fail, self.calls, self.seen = list(bad), fail, 0, []

    def complete(self, system, user):
        self.calls += 1
        self.seen.append((system, user))
        if self.fail:
            raise TimeoutError("slow")
        return json.dumps({"unsupported": [{"n": n, "reason": "not in source"} for n in self.bad]})


def run(kb, question, checker):
    llm = ScriptedLLM()
    graph = build_graph(llm, kb, Settings(), use_llm_judge=False, verifier=checker)
    import time
    from guarded_rag import matching
    state = {"question": question, "lang_hint": None, "history": [], "t0": time.monotonic(), "c0": 0,
             "profile": matching.parse_profile(None), "evidence": [], "notes": [], "trace": [], "tool_notes": [],
             "gaps": [], "rounds": 0}
    return graph.invoke(state), llm


def step(out, name):
    return [t for t in out["trace"] if t["step"] == name]


def test_cau_tra_loi_hop_le_duoc_kiem_chung_va_giu_nguyen(kb):
    c = Checker()
    out, llm = run(kb, Q, c)
    v = step(out, "verify")[0]
    assert c.calls == 1 and v["removed"] == 0 and v["claims"] >= 1 and out["status"] == "answered"
    system, user = c.seen[0]
    assert system.startswith("TASK: verify") and "<source id=" in user and "CLAIMS:" in user
    assert llm.calls == sum(t.get("calls", 0) for t in out["trace"])     # lần gọi kiểm chứng được tính vào ngân sách


def test_y_khong_co_can_cu_bi_bo(kb):
    full, _ = run(kb, Q, Checker())
    n = len([l for l in full["answer"].splitlines() if "[c:" in l])
    assert n >= 2
    out, _ = run(kb, Q, Checker(bad=[1]))
    kept = [l for l in out["answer"].splitlines() if "[c:" in l]
    assert len(kept) == n - 1 and step(out, "verify")[0]["removed"] == 1


def test_bo_het_y_thi_tra_loi_khong_tim_thay(kb):
    full, _ = run(kb, Q, Checker())
    n = len([l for l in full["answer"].splitlines() if "[c:" in l])
    out, _ = run(kb, Q, Checker(bad=range(1, n + 1)))
    assert out["status"] == "out_of_scope" and "[c:" not in out["answer"]


def test_mo_hinh_kiem_chung_loi_thi_giu_cau_tra_loi_da_qua_validator(kb):
    out, _ = run(kb, Q, Checker(fail=True))
    assert out["status"] == "answered" and "[c:" in out["answer"]
    assert step(out, "verify")[0]["error"] == "TimeoutError"


def test_cong_cu_chay_bang_ma_khong_can_kiem_chung(kb):
    c = Checker()
    out, _ = run(kb, "Which scholarships close before 2027-01-20?", c)
    assert c.calls == 0 and not step(out, "verify")


def test_chon_mo_hinh_kiem_chung(monkeypatch):
    llm = OpenAICompatLLM("http://localhost:1/v1", "gemini-3.1-flash-lite")
    monkeypatch.setenv("GRAG_VERIFY_MODEL", "gemini-3.5-flash-lite")
    v = make_verifier(llm, Settings())
    assert v is not llm and v.model == "gemini-3.5-flash-lite"          # mô hình khác mô hình viết
    monkeypatch.setenv("GRAG_VERIFY", "0")
    assert make_verifier(llm, Settings()) is None
    assert make_verifier(ScriptedLLM(), Settings()) is None
    monkeypatch.setenv("GRAG_VERIFY", "1")
    s = ScriptedLLM()
    assert make_verifier(s, Settings()) is s                              # offline: bản giả lập tự kiểm chứng


def test_answer_mac_dinh_co_buoc_kiem_chung(kb):
    r = answer(Q, ScriptedLLM(), kb, use_llm_judge=False)
    assert any(t["step"] == "verify" for t in r.trace) and r.status == "answered"
