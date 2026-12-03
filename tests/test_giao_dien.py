"""Kiểm tra tĩnh index.html."""

import re
from pathlib import Path

CSS = Path(__file__).resolve().parents[1].joinpath("index.html").read_text(encoding="utf-8")
CSS = CSS[CSS.find("<style>"):CSS.find("</style>")]


def _rules(prefix: str) -> dict[str, str]:
    return {m.group(1).strip(): m.group(2).strip()
            for m in re.finditer(re.escape(prefix) + r"\s*([^{]+?)\s*\{([^}]*)\}", CSS)}


def test_che_do_toi_theo_he_thong_co_du_mau_nhu_khi_bam_nut():
    """Mỗi màu riêng của chế độ tối khi bấm nút phải có bản giống hệt khi máy để chế độ tối sẵn,
    nếu không chữ màu --cover (gần đen) sẽ nằm trên nền tối và không đọc được (lỗi link nguồn, nút Theo dõi)."""
    bam_nut = _rules(':root[data-theme="dark"]')
    he_thong = _rules(':root:not([data-theme="light"])')
    assert bam_nut, "không tìm thấy quy tắc chế độ tối"
    thieu = {sel: decl for sel, decl in bam_nut.items() if he_thong.get(sel) != decl}
    assert not thieu, f"thiếu bản theo hệ thống cho: {sorted(thieu)}"
