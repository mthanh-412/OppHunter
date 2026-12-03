"""Công cụ 5: checklist giấy tờ cho từng học bổng (dữ liệu tĩnh, không gọi mô hình).

Mỗi mục trong data/checklists.json phải là đoạn nguyên văn trong mục "Required documents" của học bổng đó;
load_checklists báo lỗi ngay nếu không khớp, nên checklist không thể "bịa" thêm giấy tờ.
Trạng thái đã tick do trình duyệt của người dùng lưu; máy chủ không lưu gì.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .kb import KnowledgeBase
from .tools import Facts


def _squash(text: str) -> str:
    return " ".join(text.split())


def load_checklists(kb: KnowledgeBase, path: Path) -> dict[str, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for s in data["scholarships"]:
        doc = s["doc"]
        chunk = next((c for c in kb.chunks if c.doc == doc and c.title.endswith("> Required documents")), None)
        if chunk is None:
            raise ValueError(f"no Required documents section for {doc}")
        text = _squash(chunk.text)
        quotes = [i["quote"] for i in s["items"]] + ([s["incomplete"]["quote"]] if "incomplete" in s else [])
        for q in quotes:
            if q not in text:
                raise ValueError(f"checklist quote not found in {doc}: {q!r}")
        ids = [i["id"] for i in s["items"]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate checklist item id in {doc}")
        out[doc] = {"items": s["items"], "incomplete": "incomplete" in s, "cite": chunk.id}
    return out


# từ chung chung bỏ đi khi rút gọn tên học bổng để in lên con tem hạn nộp
_GENERIC = {"university", "excellence", "international", "undergraduate", "scholarship", "scholarships", "global",
            "the", "of", "for", "best", "tuition", "reduction", "students", "inspiring", "master's", "season",
            "companion", "future", "futures", "leaders", "sustainability", "higher", "education", "awards",
            "vietnam", "think", "big", "dream", "leader", "reach", "chasing", "professionals", "intake"}


def short_name(name: str) -> str:
    """Tên ngắn cho con tem: "… (University of Reading)" -> "Reading", "SI Scholarship … (Swedish Institute)" -> "SI"."""
    m = re.search(r"\(([^)]*)\)\s*$", name)
    if m:
        u = re.match(r"University of (.+)$", m.group(1)) or re.match(r"(\S+) University$", m.group(1))
        if u:
            return u.group(1)
    base = re.sub(r"\s*\([^)]*\)", "", name)
    base = re.sub(r"\b\d{4}(?:[/-]\d{2,4})?\b", "", base)
    words = [w for w in base.split() if w.lower() not in _GENERIC]
    return " ".join(words[:2]) or name


def catalog(facts: dict[str, Facts], checklists: dict[str, dict]) -> list[dict]:
    """Danh mục học bổng cho giao diện: tên, hạn nộp, bậc học, link chính thức, checklist (không có câu trích để gọn)."""
    rows = []
    for doc, f in facts.items():
        c = checklists.get(doc, {"items": [], "incomplete": True, "cite": None})
        rows.append({"id": doc, "name": f.name, "short": short_name(f.name), "deadline": f.deadline.isoformat() if f.deadline else None, "level": f.level,
                     "link": f.url, "cite": c["cite"], "incomplete": c["incomplete"],
                     "items": [{"id": i["id"], "type": i["type"], "vi": i["vi"], "en": i["en"]} for i in c["items"]]})
    return sorted(rows, key=lambda r: (r["deadline"] is None, r["deadline"] or "", r["name"]))
