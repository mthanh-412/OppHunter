"""Runtime settings, read from environment variables (defaults target Google Gemini through its OpenAI-compatible endpoint)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = field(default_factory=lambda: os.environ.get("GRAG_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))
    llm_model: str = field(default_factory=lambda: os.environ.get("GRAG_LLM_MODEL", "gemini-3.1-flash-lite"))
    llm_api_key: str = field(default_factory=lambda: os.environ.get("GRAG_LLM_API_KEY", "unused"))
    # bước kiểm chứng: một mô hình khác đọc lại câu trả lời đã qua validator và bỏ ý không có căn cứ trong nguồn
    verify: bool = field(default_factory=lambda: os.environ.get("GRAG_VERIFY", "1") != "0")
    verify_model: str = field(default_factory=lambda: os.environ.get("GRAG_VERIFY_MODEL", "gemini-3.5-flash-lite"))
    checklists_path: Path = field(default_factory=lambda: Path(os.environ.get("GRAG_CHECKLISTS", ROOT / "data" / "checklists.json")))
    criteria_path: Path = field(default_factory=lambda: Path(os.environ.get("GRAG_CRITERIA", ROOT / "data" / "criteria.json")))
    kb_dir: Path = field(default_factory=lambda: Path(os.environ.get("GRAG_KB_DIR", ROOT / "data" / "kb")))
    top_k: int = 4                 # chunks per sub-question
    max_sub_questions: int = 3     # planner fan-out cap
    max_repairs: int = 2           # writer self-repair attempts before extractive fallback
    llm_call_budget: int = field(default_factory=lambda: int(os.environ.get("GRAG_LLM_BUDGET", "12")))        # hard cap on LLM calls per question
    deadline_s: float = field(default_factory=lambda: float(os.environ.get("GRAG_DEADLINE_S", "90")))     # wall-clock budget per question
    max_rewrites: int = 2          # số vòng tự viết lại truy vấn và tìm lại khi thiếu bằng chứng
    max_history_turns: int = 3     # số lượt hỏi trước được dùng để hiểu câu hỏi nối tiếp
    scope_min_terms: int = 2           # cổng phạm vi: số từ khớp tối thiểu ...
    scope_single_term_coverage: float = 0.5   # ... trừ khi một từ đã phủ từ 50% câu hỏi trở lên
    scope_min_coverage: float = 0.25  # cheap lexical gate; the writer makes the final in/out-of-scope call