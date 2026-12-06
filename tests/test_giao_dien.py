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


def _chay_fmt(txt: str, src: list[dict]) -> str:
    """Chạy hàm fmt() của index.html bằng Node (bỏ qua nếu máy không có Node)."""
    import json
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if not node:
        pytest.skip("không có Node")
    html = Path(__file__).resolve().parents[1].joinpath("index.html").read_text(encoding="utf-8")

    def ham(ten: str) -> str:
        i = html.find("function " + ten + "(")
        j = html.find("\nfunction ", i + 1)
        return html[i:j]

    js = ham("esc") + "\n" + ham("fmt") + f"\nprocess.stdout.write(fmt({json.dumps(txt)},{json.dumps(src)}));"
    return subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout


def test_chu_dam_markdown_hien_thanh_in_dam_khong_con_dau_sao():
    """Bạn Thanh báo: câu so sánh hai học bổng hiện nguyên '**Tên học bổng**' thay vì in đậm."""
    src = [{"id": "aalto"}]
    h = _chay_fmt("**Aalto University Excellence Scholarship 2027** [c:aalto#1]\n- **Hạn nộp**: 2027-01-22", src)
    assert "<b>Aalto University Excellence Scholarship 2027</b>" in h
    assert "<b>Hạn nộp</b>" in h
    assert "**" not in h
    assert '<div class="li">' in h  # dòng gạch đầu dòng vẫn là danh sách


def test_dau_sao_le_bi_bo_va_dau_nhan_khong_doi():
    h = _chay_fmt("Điểm 3*4 và **chưa đóng", [])
    assert "**" not in h and "3*4" in h


def test_mau_vang_sap_het_han_tuoi_va_chu_thich_viet_hoa():
    """Màu vàng 'sắp hết hạn' phải tách hẳn khỏi màu đỏ 'đã hết hạn'; chú thích viết hoa chữ đầu."""
    assert "--soon:#D99A00" in CSS and "--soon:#A86200" not in CSS
    html = Path(__file__).resolve().parents[1].joinpath("index.html").read_text(encoding="utf-8")
    assert 'legS:"Vàng: hạn nộp' in html and 'legL:"Đỏ: đã hết hạn"' in html
