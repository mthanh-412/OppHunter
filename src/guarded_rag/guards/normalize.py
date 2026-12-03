"""Chuẩn hóa văn bản trước khi quét prompt injection và che PII.

Kẻ tấn công có thể né mẫu regex bằng các mẹo không làm đổi nghĩa với con người hay mô hình:
ký tự vô hình (zero-width), chữ toàn chiều rộng (Ｉｇｎｏｒｅ), chữ Kirin/Hy Lạp trông giống chữ Latin (о, е, а),
xuống dòng giữa câu, chèn dấu chấm giữa các chữ (B.ỏ q.u.a) hoặc tách từng chữ cái (I g n o r e).

- `clean`: bỏ ký tự vô hình và đưa về dạng NFKC. Dùng cho câu hỏi trước khi che PII và gửi cho mô hình,
  để email hay số điện thoại chèn ký tự vô hình vẫn bị che.
- `for_scan`: chuẩn hóa mạnh hơn, CHỈ dùng để quét mẫu (không gửi đi đâu, không hiển thị).
"""

from __future__ import annotations

import re
import unicodedata

# Chữ Kirin / Hy Lạp hay bị dùng thay chữ Latin trông giống hệt
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
    "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u",
    "Α": "A", "Ε": "E", "Ι": "I", "Κ": "K", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T",
})
_LETTER = r"[^\W\d_]"
_INNER_PUNCT = re.compile(rf"(?<={_LETTER})[.\-_*·•|](?={_LETTER})")         # B.ỏ q.u.a -> Bỏ qua
_SPACED = re.compile(rf"(?<!\w)(?:{_LETTER} ){{3,}}{_LETTER}(?!\w)")       # I g n o r e -> Ignore
_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    """Bỏ ký tự định dạng vô hình (zero-width, điều khiển hướng chữ…) và đưa về NFKC."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def for_scan(text: str) -> str:
    """Bản chuẩn hóa chỉ để so mẫu injection."""
    text = clean(text).translate(_CONFUSABLES)
    text = _INNER_PUNCT.sub("", text)
    text = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), text)
    return _SPACE.sub(" ", text)
