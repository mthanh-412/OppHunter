"""Chuẩn bị lịch sử hội thoại (do trình duyệt gửi lên) để planner hiểu câu hỏi nối tiếp.

Lịch sử là dữ liệu KHÔNG tin cậy: ai cũng có thể gửi lên một "lịch sử" giả. Vì vậy:
- chỉ giữ câu hỏi của người dùng ở vài lượt gần nhất, cắt ngắn, che PII lại lần nữa và thay bằng <REDACTED>;
- bỏ hẳn lượt nào có dấu hiệu prompt injection (không chặn câu hỏi hiện tại vì lượt cũ);
- KHÔNG đưa nguyên văn câu trả lời cũ vào prompt: chỉ đọc mã trích dẫn [c:...] trong đó rồi đổi sang tên học bổng
  có thật trong kho (danh sách trắng), nên câu trả lời giả không chèn được chữ vào prompt.
"""

from __future__ import annotations

import re

from .guards.injection import scan_text
from .guards.injection_vi import scan_vi
from .guards.pii import mask
from .kb import KnowledgeBase
from .tools import display_names

MAX_CHARS = 300
_CITE = re.compile(r"\[c:([a-z0-9-]+)#\d+\]")
_PLACEHOLDER = re.compile(r"<[A-Z]+_\d+>")


def prepare_history(items, kb: KnowledgeBase, max_turns: int = 3) -> list[dict]:
    """[{role, text}, ...] -> [{"q": câu hỏi đã che, "scholarships": [tên học bổng được trích ở câu trả lời sau đó]}]"""
    names = display_names(kb)   # tên kèm trường, tránh nhầm các học bổng trùng tên
    turns: list[dict] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        role, text = item.get("role"), item["text"]
        if role == "user":
            q = " ".join(text.split())[:MAX_CHARS]
            masked, _ = mask(q)
            masked = _PLACEHOLDER.sub("<REDACTED>", masked)
            if q and not list(scan_text(masked)) and not scan_vi(masked):
                turns.append({"q": masked, "scholarships": []})
            else:
                turns.append({"q": None, "scholarships": []})   # giữ chỗ để câu trả lời sau không gắn nhầm lượt
        elif role in ("bot", "assistant") and turns:
            docs = dict.fromkeys(m.group(1) for m in _CITE.finditer(text))
            turns[-1]["scholarships"] = [names[d] for d in docs if d in names][:3]
    return [t for t in turns if t["q"]][-max_turns:]


def format_history(turns: list[dict]) -> str:
    lines = []
    for i, t in enumerate(turns, 1):
        sch = "; ".join(t["scholarships"]) or "none"
        lines.append(f"{i}. Q: {t['q']} | scholarships in the answer: {sch}")
    return "\n".join(lines)
