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


class Reciter(Checker):
    """Báo ý 1 đúng nhưng trích nhầm đoạn, đưa id đoạn đúng."""

    def __init__(self, cite):
        super().__init__()
        self.cite = cite

    def complete(self, system, user):
        self.calls += 1
        self.seen.append((system, user))
        return json.dumps({"unsupported": [{"n": 1, "cite": self.cite}]})


def test_y_dung_nhung_trich_nham_doan_thi_sua_trich_dan(kb):
    # câu trả lời giả lập: ý 1 trích chevening#3 (có ngày 2027-07-08), ý 2 trích chevening#1
    full, _ = run(kb, Q, Checker())
    assert "[c:chevening-scholarships-2027#3]" in full["answer"].splitlines()[0]
    c = Reciter("chevening-scholarships-2027#3")
    out, _ = run(kb, Q, c)
    assert '<source id="chevening-scholarships-2027#2">' in c.seen[0][1]   # đoạn khác của cùng học bổng cũng được đưa vào
    v = step(out, "verify")[0]
    assert v["recited"] == 1 and v["removed"] == 0 and out["status"] == "answered"


def test_sua_trich_dan_khong_qua_validator_thi_bo_y(kb):
    # chevening#2 không có ngày 2027-07-08 nên trích dẫn mới không qua validator: ý bị bỏ, không giữ trích dẫn sai
    out, _ = run(kb, Q, Reciter("chevening-scholarships-2027#2"))
    v = step(out, "verify")[0]
    assert v["removed"] == 1 and v["recited"] == 0 and "2027-07-08" not in out["answer"]


def test_trich_dan_la_bi_coi_nhu_khong_co_can_cu(kb):
    out, _ = run(kb, Q, Reciter("khong-co#9"))
    assert step(out, "verify")[0]["removed"] == 1


class NotStated(Checker):
    def complete(self, system, user):
        self.calls += 1
        self.seen.append((system, user))
        if self.calls == 1 and self.bad == ["junk"]:
            return "not json at all"
        return json.dumps({"unsupported": [{"n": 1, "cite": "chevening-scholarships-2027#1"}]})


def test_y_chua_duoc_neu_ma_nguon_khac_co_thi_bo_y_khong_sua_trich_dan(kb, monkeypatch):
    import guarded_rag.graph as g
    out, _ = run(kb, Q, Checker())
    line = out["answer"].splitlines()[0]
    assert not g.NOT_STATED.search(line)
    assert g.NOT_STATED.search("Thông tin về mức tài trợ chưa được nêu trong cơ sở dữ liệu. [c:x#3]")
    assert g.NOT_STATED.search("The deadline is not stated in the knowledge base. [c:x#3]")
    for ln in ("The provided information does not mention an application fee [c:x#1].",
               "It requires an online application, but no application fee is specified [c:x#3].",
               "Mức phí nộp hồ sơ không có thông tin trong nguồn [c:x#1]."):
        assert g.NOT_STATED.search(ln)
    assert not g.NOT_STATED.search("The scholarship provides GBP 5,000 per year [c:x#1].")


def test_tra_loi_khong_phai_json_thi_hoi_lai_mot_lan(kb):
    c = NotStated(bad=["junk"])
    out, llm = run(kb, Q, c)
    v = step(out, "verify")[0]
    assert c.calls == 2 and v["calls"] == 2 and "error" not in v
    assert llm.calls == sum(t.get("calls", 0) for t in out["trace"])


class FlagAll(Checker):
    """Mô hình kiểm chứng hiểu ngược: đánh dấu ý "chưa được nêu" là không có căn cứ vì nguồn không nhắc tới."""

    def __init__(self, with_cite=None):
        super().__init__()
        self.with_cite = with_cite

    def complete(self, system, user):
        self.calls += 1
        n = user.split("CLAIMS:")[1].count("\n") + 1
        item = lambda k: {"n": k, "cite": self.with_cite} if self.with_cite else {"n": k, "reason": "source does not mention it"}
        return json.dumps({"unsupported": [item(k) for k in range(1, n + 1)]})


def test_y_chua_duoc_neu_khong_bi_bo_khi_nguon_khong_nhac_toi(kb, monkeypatch):
    import guarded_rag.graph as g
    llm = ScriptedLLM()
    real = llm.complete

    def writer(system, user):
        if system.startswith("TASK: write"):
            return "The application fee is not stated in the scholarship database. [c:chevening-scholarships-2027#1]"
        return real(system, user)
    llm.complete = writer
    graph = g.build_graph(llm, kb, Settings(), use_llm_judge=False, verifier=FlagAll())
    import time
    from guarded_rag import matching
    out = graph.invoke({"question": "What is the application fee for Chevening?", "lang_hint": None, "history": [],
                        "t0": time.monotonic(), "c0": 0, "profile": matching.parse_profile(None), "evidence": [],
                        "notes": [], "trace": [], "tool_notes": [], "gaps": [], "rounds": 0})
    v = step(out, "verify")[0]
    assert v["removed"] == 0 and "not stated" in out["answer"]

    graph = g.build_graph(llm, kb, Settings(), use_llm_judge=False, verifier=FlagAll("chevening-scholarships-2027#1"))
    out = graph.invoke({"question": "What is the application fee for Chevening?", "lang_hint": None, "history": [],
                        "t0": time.monotonic(), "c0": 0, "profile": matching.parse_profile(None), "evidence": [],
                        "notes": [], "trace": [], "tool_notes": [], "gaps": [], "rounds": 0})
    assert step(out, "verify")[0]["removed"] == 1      # có đoạn nguồn nêu thông tin: ý "chưa được nêu" mới bị bỏ
