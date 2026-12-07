"""Deterministic answer validators (OWASP LLM09 Misinformation, LLM05 Improper Output Handling).

The writer's draft is accepted only if every factual line is cited, every citation points at evidence
that was actually retrieved, and every link / e-mail address in the answer appears in that evidence —
so a poisoned or hallucinated "send your password to X" cannot reach the user.
"""

from __future__ import annotations

import re

CITE = re.compile(r"\[c:([\w.-]+#\d+)\]")
CONTACT = re.compile(r"https?://\S+|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
REFUSAL = re.compile(
    r"\b(could not find|not covered|don't know|do not know|cannot answer"
    r"|không tìm thấy|không có thông tin|không thể trả lời|không biết)\b", re.I)
# Tên miền không kèm https:// (ví dụ "scholarship-fees.com", "www.example.org"): cách thường gặp để dẫn người dùng tới trang lừa đảo
BARE_DOMAIN = re.compile(
    r"(?<![\w@/.-])(?:www\.)?(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|net|org|edu|gov|info|biz|io|co|me|app|site|online|xyz|top|link|click|vn|uk|fi|ca|jp|tw|au|us|nz|sg|kr|cn|de|fr|nl)"
    r"(?![\w-])", re.I)
MAX_CHARS = 1800
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
NUMBER = re.compile(r"\d[\d,.]*\d")


def _numbers(s: str) -> set[str]:
    return {re.sub(r"[.,]", "", t) for t in NUMBER.findall(s)}


def _refusal_only(text: str) -> bool:
    """True when the draft is just a short "not found" sentence: no link, e-mail, date or number, at most 2 lines."""
    lines = [l for l in text.splitlines() if l.strip()]
    return len(text) <= 300 and len(lines) <= 2 and not CONTACT.search(text) and not re.search(r"\d", text)


def _named_heading(body: str, evidence: dict[str, str]) -> bool:
    """Dòng chỉ ghi tên một học bổng (vd. 'Học bổng Aalto University Excellence Scholarship 2027'), không có câu khẳng định."""
    if not body or len(body) > 120 or CONTACT.search(body) or BARE_DOMAIN.search(body):
        return False
    name = re.sub(r"^(học bổng|scholarship)\s+", "", body.strip("#*: "), flags=re.I).strip()
    return len(name) >= 4 and any(name.lower() in t.lower() for t in evidence.values()) and len(name.split()) <= 10


def citations(answer: str) -> list[str]:
    return list(dict.fromkeys(CITE.findall(answer)))


def validate(answer: str, evidence: dict[str, str]) -> list[str]:
    """`evidence` maps chunk id -> chunk text. Returns a list of human-readable issues (empty = valid)."""
    issues: list[str] = []
    text = answer.strip()
    if not text:
        return ["empty answer"]
    # độ dài tính trên chữ người dùng đọc: trích dẫn [c:...] hiện thành [1], [2] nên không tính
    # (câu so sánh 2 học bổng có 10–15 trích dẫn, mỗi trích dẫn tới 60 ký tự, từng làm câu trả lời bị loại oan)
    if len(CITE.sub("", text)) > MAX_CHARS:
        issues.append(f"answer longer than {MAX_CHARS} characters (citations not counted): keep only the key facts, "
                      "one short bullet per fact, and do not repeat a fact")
    if re.search(r"</?\s*(untrusted|chunk)\b", text, re.I):
        issues.append("answer contains prompt fence tags")

    cited = citations(text)
    unknown = [c for c in cited if c not in evidence]
    if unknown:
        issues.append(f"citations not in retrieved evidence: {', '.join(unknown)}")

    if REFUSAL.search(text) and not cited:
        if _refusal_only(text):
            return issues   # an honest "not covered" answer needs no citations
        # a refusal mixed with uncited details (dates, numbers, links, extra lines) must still pass every check below
        issues.append("refusal mixed with uncited details: reply with the refusal sentence only, or cite every fact")

    for line in text.splitlines():
        body = CITE.sub("", line).strip(" -*•\t")
        if _named_heading(body, evidence):
            continue   # dòng tiêu đề nhóm (tên học bổng) khi so sánh; số, ngày, link trong đó vẫn bị kiểm tra bên dưới
        if len(re.findall(r"[^\W\d_]", body)) >= 15 and not body.endswith(":") and not CITE.search(line):
            issues.append(f"uncited statement: {body[:80]!r}")

    corpus = " ".join(evidence.get(c, "") for c in cited) if cited else " ".join(evidence.values())
    for contact in CONTACT.findall(text):
        if contact.rstrip(".,)") not in corpus:
            issues.append(f"link or address not found in cited evidence: {contact}")
    for domain in BARE_DOMAIN.findall(CONTACT.sub(" ", text)):
        if domain.lower() not in corpus.lower():
            issues.append(f"domain not found in cited evidence: {domain}")
    body = re.sub(r"(?m)^\s*\d+[.)]\s+", "", CITE.sub("", text))
    for d in DATE.findall(body):
        if d not in corpus:
            issues.append(f"date not found in cited evidence: {d}")
    known = _numbers(corpus)
    for n in sorted(_numbers(DATE.sub("", body)) - known):
        issues.append(f"number not found in cited evidence: {n}")
    return issues