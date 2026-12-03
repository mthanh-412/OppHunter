"""Test cho vòng tự tìm lại: agent tự quyết tìm lại khi thiếu bằng chứng, hoặc dừng khi câu hỏi ngoài phạm vi."""

import json

import pytest

from guarded_rag.activity import agent_activity
from guarded_rag.config import Settings
from guarded_rag.graph import answer
from guarded_rag.kb import load_kb
from guarded_rag.llm import ScriptedLLM

PEARSON = "lester-b-pearson-international-scholarship"


@pytest.fixture(scope="module")
def kb():
    return load_kb(Settings().kb_dir)


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    monkeypatch.setenv("GRAG_TODAY", "2026-12-01")


class AliasLLM(ScriptedLLM):
    """Mô phỏng mô hình thật: lượt tìm đầu không rút được ghi chú hữu ích; khi tìm lại thì dùng tên chính thức."""

    def __init__(self, queries=("Lester B. Pearson International Scholarship deadline",)):
        super().__init__()
        self.queries = list(queries)
        self.rewrites = []

    def complete(self, system: str, user: str) -> str:
        if system.startswith("TASK: rewrite"):
            self.calls += 1
            self.rewrites.append(user)
            return json.dumps({"retry": True, "queries": self.queries})
        if system.startswith("TASK: notes") and "SUB-QUESTION: Lester" not in user:
            self.calls += 1
            return json.dumps({"notes": []})
        return super().complete(system, user)


def test_agent_searches_again_with_official_name_when_first_search_finds_nothing_useful(kb):
    llm = AliasLLM()
    r = answer("When must I apply for the Toronto award for future world leaders?", llm, kb, use_llm_judge=False)
    steps = [t["step"] for t in r.trace]
    assert steps.count("rewrite") == 1 and steps.count("scope_check") == 2
    assert any(c.startswith(PEARSON) for c in r.citations)
    assert "Lester B. Pearson International Scholarship" in llm.rewrites[0]    # danh sách tên chính thức được đưa vào
    a = agent_activity(r, kb)
    assert sum(s.get("calls", 0) for s in a["steps"]) == r.llm_calls
    assert [s["round"] for s in a["steps"] if s["step"] == "retrieve"] == [0, 1]


def test_agent_stops_and_refuses_when_it_decides_not_to_search_again(kb):
    r = answer("What's the weather in Hanoi tomorrow?", ScriptedLLM(), kb, use_llm_judge=False)
    rw = [t for t in r.trace if t["step"] == "rewrite"]
    assert r.status == "out_of_scope" and len(rw) == 1 and rw[0]["retry"] is False
    assert r.llm_calls == 2                                    # plan + quyết định không tìm lại


def test_rewrite_loop_is_capped(kb):
    llm = AliasLLM(queries=("completely unrelated words",))
    llm.queries_iter = iter([["first new query"], ["second new query"], ["third new query"]])
    orig = llm.complete

    def complete(system, user):
        if system.startswith("TASK: rewrite"):
            llm.queries = next(llm.queries_iter)
        return orig(system, user)

    llm.complete = complete
    r = answer("When must I apply for the Toronto award for future world leaders?", llm, kb, use_llm_judge=False)
    assert [t["step"] for t in r.trace].count("rewrite") == Settings().max_rewrites == 2


def test_no_rewrite_when_first_search_is_good(kb):
    r = answer("What is the deadline for the Aalto scholarship?", ScriptedLLM(), kb, use_llm_judge=False)
    assert "rewrite" not in [t["step"] for t in r.trace]


def test_repeated_queries_are_not_searched_again(kb):
    llm = AliasLLM(queries=("When must I apply for the Toronto award for future world leaders",))
    r = answer("When must I apply for the Toronto award for future world leaders?", llm, kb, use_llm_judge=False)
    rw = [t for t in r.trace if t["step"] == "rewrite"]
    assert rw and rw[0]["retry"] is False                      # truy vấn đã thử rồi -> không tìm lại


def test_one_good_rewritten_query_is_enough_to_stop_searching(kb):
    # giống q77 khi chạy Gemini: vòng 1 có 2 truy vấn mới, một cái tìm đúng, một cái vẫn thiếu -> không cần vòng 2
    llm = AliasLLM(queries=("Lester B. Pearson International Scholarship deadline", "Toronto award future leaders deadline"))
    r = answer("When must I apply for the Toronto award for future world leaders?", llm, kb, use_llm_judge=False)
    steps = [t["step"] for t in r.trace]
    assert steps.count("rewrite") == 1 and len(llm.rewrites) == 1
    assert any(c.startswith(PEARSON) for c in r.citations)


class TwoAliasLLM(AliasLLM):
    """So sánh 2 học bổng đều gọi bằng tên khác: vòng 1 chỉ tìm ra Pearson, cần thêm vòng 2 cho Aalto."""

    def __init__(self):
        super().__init__()
        self.round = 0

    def complete(self, system: str, user: str) -> str:
        if system.startswith("TASK: rewrite"):
            self.calls += 1
            self.rewrites.append(user)
            self.round += 1
            q = (["Lester B. Pearson International Scholarship deadline", "Finland award deadline"] if self.round == 1
                 else ["Aalto University Excellence Scholarship 2027 deadline"])
            return json.dumps({"retry": True, "queries": q})
        if system.startswith("TASK: notes") and "SUB-QUESTION: Lester" not in user and "SUB-QUESTION: Aalto" not in user:
            self.calls += 1
            return json.dumps({"notes": []})
        return super(AliasLLM, self).complete(system, user)


def test_compare_still_searches_again_for_the_scholarship_not_found_yet(kb):
    llm = TwoAliasLLM()
    r = answer("Compare the deadlines of the Toronto award and the Finland award", llm, kb, use_llm_judge=False)
    assert len(llm.rewrites) == 2
    docs = {c.split("#")[0] for c in r.citations}
    assert PEARSON in docs and "aalto-university-excellence-scholarship-2027" in docs
