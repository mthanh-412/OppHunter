"""Giới hạn độ dài câu trả lời tính trên chữ người dùng đọc, không tính trích dẫn [c:...]."""
from guarded_rag.validators import MAX_CHARS, validate

CID = "taiwanicdf-international-higher-education-scholarship-2027#1"
EV = {CID: "TaiwanICDF provides a full scholarship package."}
LINE = f"- TaiwanICDF cấp học bổng toàn phần, mức hỗ trợ tùy trường và chương trình học. [c:{CID}]"


def too_long(ans):
    return any("longer than" in i for i in validate(ans, EV))


def test_cau_so_sanh_nhieu_trich_dan_khong_bi_loai_vi_do_dai():
    ans = "\n".join([LINE] * 18)          # ~2.700 ký tự kể cả trích dẫn, ~1.400 ký tự chữ
    assert len(ans) > MAX_CHARS
    assert not too_long(ans)


def test_cau_tra_loi_that_su_dai_van_bi_loai():
    assert too_long("\n".join([LINE] * 30))


A = "aalto-university-excellence-scholarship-2027#1"
AALTO = {A: "Aalto University Excellence Scholarship 2027 is offered by Aalto University (Finland) for bachelor's and master's degrees.",
         CID: "TaiwanICDF International Higher Education Scholarship 2027 provides a full scholarship package."}


def test_dong_tieu_de_ten_hoc_bong_khi_so_sanh_khong_can_trich_dan():
    ans = (f"**Học bổng Aalto University Excellence Scholarship 2027**\n- Dành cho bậc cử nhân và thạc sĩ. [c:{A}]\n"
           f"### TaiwanICDF International Higher Education Scholarship 2027\n- Cấp học bổng toàn phần. [c:{CID}]")
    assert validate(ans, AALTO) == []


def test_cau_khang_dinh_in_dam_van_phai_co_trich_dan():
    for line in ["**Học bổng này không cần IELTS và ai cũng nộp được**", "## Phí xử lý hồ sơ là 500 USD",
                 "**Gửi hồ sơ qua scholarship-fees.com**"]:
        issues = validate(f"{line}\n- Dành cho bậc cử nhân và thạc sĩ. [c:{A}]", AALTO)
        assert any("uncited" in i or "not found" in i for i in issues), line
