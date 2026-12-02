"""Tóm tắt trace thành "agent đã làm gì" để hiển thị cho người dùng.

Chỉ đưa ra số đếm và mã đoạn, không đưa câu con, nội dung prompt hay tên mẫu injection bị khớp
(tránh lộ thông tin giúp kẻ tấn công lách bộ lọc, và câu con có thể chứa placeholder PII).
"""

from __future__ import annotations

from .graph import Result
from .kb import KnowledgeBase


def agent_activity(r: Result, kb: KnowledgeBase | None = None) -> dict:
    cited = set(r.citations)
    steps: list[dict] = []
    retrieve: dict | None = None
    seen_chunks: list[str] = []

    def add_chunks(ids):
        for cid in ids:
            if cid not in seen_chunks:
                seen_chunks.append(cid)

    for t in r.trace:
        name, calls = t["step"], t.get("calls", 0)
        if name == "worker":
            if retrieve is None:
                retrieve = {"step": "retrieve", "subs": 0, "chunks": 0, "calls": 0}
                steps.append(retrieve)
            retrieve["subs"] += 1
            retrieve["calls"] += calls
            add_chunks(t["hits"])
            retrieve["chunks"] = len(seen_chunks)
        elif name == "input_guard":
            steps.append({"step": name, "pii": t["pii_masked"], "blocked": bool(t["blocked_by"]), "calls": calls})
        elif name == "plan":
            steps.append({"step": name, "intent": t.get("intent", "lookup"), "subs": len(t["sub_questions"]), "calls": calls})
        elif name == "scope_check":
            steps.append({"step": name, "coverage": t["best_coverage"], "in_scope": t["in_scope"]})
        elif name == "validate":
            steps.append({"step": name, "attempt": t["attempt"], "ok": not t["issues"], "issues": len(t["issues"])})
        elif name == "list_tool":
            add_chunks(f"{d}#1" for d in t["matched"])   # đoạn Key facts
            steps.append({"step": name, "matched": len(t["matched"]), "ics": t["ics"]})
        elif name == "deadline_tool":
            if not t.get("skipped"):
                steps.append({"step": name, "expired": len(t["expired"]), "ics": t["ics"]})
        elif name in ("write", "repair", "fallback"):
            steps.append({"step": name, "calls": calls})
        elif name in ("finalize", "refuse"):
            steps.append({"step": name, "status": t["status"]})

    cited_docs = {c.split("#")[0] for c in cited}
    names = {c.doc: c.title.split(" > ")[0] for c in kb.chunks} if kb else {}
    files = [{"file": f"{doc}.md", "title": names.get(doc, doc), "cited": doc in cited_docs}
             for doc in dict.fromkeys(cid.split("#")[0] for cid in seen_chunks)]
    return {"intent": r.intent, "llm_calls": r.llm_calls, "seconds": r.seconds, "steps": steps, "files": files}
