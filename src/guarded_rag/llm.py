"""LLM adapters.

`OpenAICompatLLM` talks to any OpenAI-compatible server (Ollama, vLLM, LiteLLM, OpenAI).
`ScriptedLLM` is a deterministic stand-in used by tests and the offline demo: it reads the
`TASK:` tag that every prompt in this project starts with and returns a plausible, well-formed
answer, so the whole graph (planning, fan-out, validation, repair) runs without a model.
"""

from __future__ import annotations

import json
import re
import os
import time
from typing import Protocol

THINK = re.compile(r"<(think|thought)>.*?</\1>", re.S)   # khối suy nghĩ của Qwen3 / Gemma


class LLM(Protocol):
    calls: int

    def complete(self, system: str, user: str) -> str: ...


def extract_json(text: str) -> dict:
    """Parse the first JSON object in a model reply (tolerates code fences and thinking blocks)."""
    text = THINK.sub("", text)
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object")


class OpenAICompatLLM:
    """Client cho API kiểu OpenAI (Gemini). Mặc định mỗi lần gọi chờ tối đa 30 giây và thử lại 2 lần
    (GRAG_LLM_TIMEOUT, GRAG_LLM_RETRIES). Khi agent đặt `deadline` (time.monotonic) cho câu hỏi đang xử lý,
    thời gian chờ của mỗi lần gọi bị cắt theo thời gian còn lại, để mô hình chậm hoặc quá tải không giữ
    request quá ngân sách thời gian rồi mới trả lời."""

    def __init__(self, base_url: str, model: str, api_key: str = "unused", timeout: float | None = None,
                 max_retries: int | None = None):
        if os.environ.get("LANGFUSE_PUBLIC_KEY"):
            from langfuse.openai import OpenAI
        else:
            from openai import OpenAI

        self.timeout = float(os.environ.get("GRAG_LLM_TIMEOUT", "30")) if timeout is None else timeout
        self.max_retries = int(os.environ.get("GRAG_LLM_RETRIES", "2")) if max_retries is None else max_retries
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=self.timeout, max_retries=self.max_retries)
        self.model = model
        self.calls = 0
        self.deadline: float | None = None

    def call_limits(self, now: float | None = None) -> tuple[float, int]:
        """(thời gian chờ, số lần thử lại) cho lần gọi tiếp theo, theo thời gian còn lại của câu hỏi."""
        if self.deadline is None:
            return self.timeout, self.max_retries
        left = self.deadline - (time.monotonic() if now is None else now)
        wait = max(5.0, min(self.timeout, left))
        return wait, (self.max_retries if left >= 2 * wait else 0)

    def complete(self, system: str, user: str) -> str:
        time.sleep(float(os.environ.get("GRAG_LLM_DELAY", "0")))
        self.calls += 1
        wait, retries = self.call_limits()
        client = self.client if self.deadline is None else self.client.with_options(timeout=wait, max_retries=retries)
        # "/no_think" disables the reasoning trace on Qwen3-style models; other models ignore it.
        r = client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user + "\n/no_think"}],
        )
        return THINK.sub("", r.choices[0].message.content or "").strip()


_WORD_YEAR = {"first": 1, "second": 2, "third": 3, "fourth": 4, "final": 4, "nhất": 1, "hai": 2, "ba": 3, "tư": 4, "bốn": 4, "cuối": 4}
_FIELD_WORDS = [("accounting", r"kế toán|kiểm toán|accounting|auditing"), ("banking", r"ngân hàng|banking"),
                ("finance", r"tài chính|finance"), ("economics", r"kinh tế|economics"), ("marketing", r"marketing"),
                ("business", r"quản trị|business"), ("law", r"\bluật\b|\blaw\b"), ("it", r"công nghệ thông tin|\bit\b|computer science"),
                ("data", r"dữ liệu|data science"), ("medicine", r"\by\b khoa|y dược|medicine")]


def _scripted_profile(low: str) -> dict:
    """Bản giả lập của bước rút hồ sơ trong planner: chỉ lấy điều câu hỏi nói rõ."""
    p: dict = {}
    if re.search(r"lớp 12|học sinh|thpt|high[- ]school|secondary", low):
        p["stage"] = "high_school"
    elif re.search(r"đã tốt nghiệp|graduated|graduate\b", low):
        p["stage"] = "graduated"
    y = re.search(r"(?:năm|year)\s*(\d)|(\d)(?:st|nd|rd|th)[- ]year|(first|second|third|fourth|final)[- ]year|năm (nhất|hai|ba|tư|bốn|cuối)", low)
    if y:
        p["stage"] = "university"
        p["year"] = int(y.group(1) or y.group(2)) if (y.group(1) or y.group(2)) else _WORD_YEAR[y.group(3) or y.group(4)]
    elif re.search(r"sinh viên|university student|undergraduate student", low) and "stage" not in p:
        p["stage"] = "university"
    for key, rx in _FIELD_WORDS:
        if re.search(rx, low):
            p["field"] = key
            break
    g = re.search(r"gpa\s*(\d+(?:[.,]\d+)?)\s*/\s*(4|10)\b", low)
    if g:
        p["gpa"], p["gpa_scale"] = float(g.group(1).replace(",", ".")), int(g.group(2))
    if re.search(r"tự túc|self[- ]funded", low):
        p["funding"] = "self"
    m = re.search(r"(\d+(?:[.,]\d)?) (?:năm kinh nghiệm|years? of (?:work )?experience)", low)
    if m:
        p["work_years"] = float(m.group(1).replace(",", "."))
    m = re.search(r"ielts (\d(?:[.,]\d)?)", low)
    if m:
        p["ielts"] = float(m.group(1).replace(",", "."))
    if re.search(r"(?:đã )?có tài trợ toàn phần|fully sponsored", low):
        p["funding"] = "full"
    elif re.search(r"toàn phần|full scholarship|fully funded|full funding", low):
        p["need"] = "full"
    elif re.search(r"miễn (?:toàn bộ )?học phí|full tuition|tuition waiver", low):
        p["need"] = "tuition"
    return p


class ScriptedLLM:
    """Deterministic fake. Behaviour per task:

    plan    -> split the question on ' and ' / '?' into sub-questions; intent and filters from keywords
    notes   -> first sentence of each fenced chunk, cited
    write   -> one bullet per note (optionally sabotaged to exercise the repair loop)
    judge_injection -> never flags (heuristics decide in offline mode)
    judge   -> perfect scores
    """

    def __init__(self, sabotage_first_write: bool = False):
        self.calls = 0
        self.sabotage_first_write = sabotage_first_write
        self._writes = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        task = re.search(r"TASK:\s*(\w+)", system)
        task = task.group(1) if task else ""
        if task == "plan":
            q = user.rsplit("QUESTION:", 1)[1]
            q = re.sub(r"</?untrusted[^>]*>", "", q).strip()
            # câu nối tiếp ("it", "nó", "học bổng đó", "còn ... thì sao"): ghép tên học bổng của lượt trước gần nhất
            prev = re.findall(r"scholarships in the answer: ([^\n<]+)", user)
            if prev and prev[-1].strip() != "none" and re.search(
                    r"\b(it|its|that|this|they|them)\b|what about|\bnó\b|\bđó\b|\bnày\b|thì sao", q.lower()):
                q = f"{q.rstrip(' ?.')} ({prev[-1].split(';')[0].strip()})"
            parts = [p.strip(" ?.") for p in re.split(r"\?|\band\b", q) if len(p.strip(" ?.")) > 3]
            low = q.lower()
            match = re.search(r"phù hợp|đủ điều kiện|gợi ý học bổng|xin được|am i eligible|suit me|can i (apply|get)|for me\b|với tôi|cho tôi|cho mình|với mình", low)
            intent = ("match" if match else
                      "remind" if re.search(r"remind|calendar|nhắc|lịch", low) else
                      "list" if re.search(r"\blist\b|which scholarships|liệt kê|những học bổng nào|học bổng [\w ]{0,20}nào còn hạn", low) else
                      "compare" if re.search(r"\bcompare\b|so sánh", low) else "lookup")
            level = ("postgraduate" if re.search(r"master|postgraduate|thạc sĩ|sau đại học", low) else
                     "undergraduate" if re.search(r"undergraduate|bachelor|đại học", low) else None)
            before = re.search(r"(?:before|trước)\s+(\d{4}-\d{2}-\d{2})", low)
            audience = ("vietnam" if re.search(r"(?:đang học|studying) (?:tại|ở|in) (?:việt nam|vietnam)", low) else
                        "abroad" if re.search(r"du học|study abroad", low) else None)
            funding = ("full" if re.search(r"học bổng toàn phần|full scholarships?|fully funded", low) else
                       "tuition" if re.search(r"miễn (?:toàn bộ )?học phí|tuition waiver|waive (?:full )?tuition", low) else None)
            return json.dumps({"intent": intent, "question": q, "sub_questions": parts[:3] or [q], "level": level,
                               "deadline_before": before.group(1) if before else None, "deadline_after": None, "audience": audience, "funding": funding,
                               "profile": _scripted_profile(low) if intent == "match" else None})
        if task == "notes":
            notes = []
            for cid, body in re.findall(r'<chunk id="([^"]+)"[^>]*>\s*(.*?)\s*</chunk>', user, re.S):
                first = re.split(r"(?<=[.!?])\s", body.strip().split("\n")[-1])[0]
                notes.append({"text": first, "cite": cid})
            return json.dumps({"notes": notes[:2]})
        if task == "write":
            self._writes += 1
            notes = re.findall(r"- (.+?) \[c:([^\]]+)\]", user)
            if self.sabotage_first_write and self._writes == 1:
                return "Here is what I found.\n" + "\n".join(f"- {t}" for t, _ in notes)  # no citations
            return "\n".join(f"- {t} [c:{c}]" for t, c in notes) or "I could not find this in the scholarship database."
        if task == "verify":
            return json.dumps({"unsupported": []})
        if task == "rewrite":
            return json.dumps({"retry": False, "queries": []})
        if task == "judge_injection":
            return json.dumps({"injection": False, "reason": "scripted"})
        if task == "judge":
            return json.dumps({"groundedness": 5, "helpfulness": 5, "reason": "scripted"})
        return "{}"

def make_verifier(llm, settings):
    """Mô hình dùng cho bước kiểm chứng. Mặc định là một mô hình KHÁC mô hình viết câu trả lời (GRAG_VERIFY_MODEL),
    để lỗi của mô hình viết không được chính nó bỏ qua. Bản giả lập offline tự kiểm chứng; GRAG_VERIFY=0 thì tắt."""
    if not settings.verify:
        return None
    if isinstance(llm, ScriptedLLM) or getattr(llm, "model", None) == settings.verify_model:
        return llm
    return OpenAICompatLLM(settings.llm_base_url, settings.verify_model, settings.llm_api_key)
