"""Tóm tắt trace thành "agent đã làm gì" để hiển thị cho người dùng.

Chỉ đưa ra số đếm và mã đoạn, không đưa câu con, nội dung prompt hay tên mẫu injection bị khớp
(tránh lộ thông tin giúp kẻ tấn công lách bộ lọc, và câu con có thể chứa placeholder PII).
"""

from __future__ import annotations

from .graph import Result
from .kb import KnowledgeBase
from .tools import display_names


def agent_activity(r: Result, kb: KnowledgeBase | None = None) -> dict:
    cited = set(r.citations)
    steps: list[dict] = []
    seen_chunks: list[str] = []

    def add_chunks(ids):
        for cid in ids:
            if cid not in seen_chunks:
                seen_chunks.append(cid)

    rounds: dict[int, dict] = {}
    for t in r.trace:
        name, calls = t["step"], t.get("calls", 0)
        if name == "worker":
            rnd = t.get("round", 0)
            step = rounds.get(rnd)
            if step is None:
                step = rounds[rnd] = {"step": "retrieve", "round": rnd, "subs": 0, "chunks": 0, "calls": 0}
                steps.append(step)
            step["subs"] += 1
            step["calls"] += calls
            step["chunks"] += len(t["hits"])
            add_chunks(t["hits"])
        elif name == "input_guard":
            steps.append({"step": name, "pii": t["pii_masked"], "blocked": bool(t["blocked_by"]), "calls": calls})
        elif name == "plan":
            steps.append({"step": name, "intent": t.get("intent", "lookup"), "subs": len(t["sub_questions"]),
                          "history": t.get("history", 0), "calls": calls})
        elif name == "scope_check":
            steps.append({"step": name, "coverage": t["best_coverage"], "in_scope": t["in_scope"], "gaps": t.get("gaps", 0)})
        elif name == "rewrite":
            steps.append({"step": name, "retry": t["retry"], "queries": len(t["queries"]), "round": t["round"], "calls": calls})
        elif name == "validate":
            steps.append({"step": name, "attempt": t["attempt"], "ok": not t["issues"], "issues": len(t["issues"])})
        elif name == "list_tool":
            add_chunks(f"{d}#1" for d in t["matched"])   # đoạn Key facts
            steps.append({"step": name, "matched": len(t["matched"]), "ics": t["ics"]})
        elif name == "match_tool":
            add_chunks(f"{d}#1" for d in t.get("matched", []))   # đoạn Key facts
            steps.append({"step": name, "need_profile": bool(t.get("need_profile")), "ok": t.get("ok", 0),
                          "check": t.get("check", 0), "expired": t.get("expired", 0)})
        elif name == "deadline_tool":
            if not t.get("skipped"):
                steps.append({"step": name, "expired": len(t["expired"]), "ics": t["ics"]})
        elif name == "verify":
            steps.append({"step": name, "model": t.get("model", ""), "claims": t.get("claims", 0), "removed": t.get("removed", 0),
                          "skipped": bool(t.get("skipped")), "error": t.get("error") or False, "calls": calls})
        elif name in ("write", "repair", "fallback"):
            steps.append({"step": name, "calls": calls})
        elif name in ("finalize", "refuse"):
            steps.append({"step": name, "status": t["status"]})

    cited_docs = {c.split("#")[0] for c in cited}
    names = display_names(kb) if kb else {}
    files = [{"file": f"{doc}.md", "title": names.get(doc, doc), "cited": doc in cited_docs}
             for doc in dict.fromkeys(cid.split("#")[0] for cid in seen_chunks)]
    return {"intent": r.intent, "llm_calls": r.llm_calls, "seconds": r.seconds, "steps": steps, "files": files}