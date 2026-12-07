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
