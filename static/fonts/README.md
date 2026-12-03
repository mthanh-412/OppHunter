# Font của giao diện

Trang dùng font **SVN Gilroy**, nếu không có thì dùng **Be Vietnam Pro**.

- Be Vietnam Pro (giấy phép SIL Open Font License, xem `OFL-be-vietnam-pro.txt`) đã có sẵn ở đây, gồm ba độ đậm 400, 600 và 800, tách theo bộ ký tự latin, latin-ext và tiếng Việt.
- SVN Gilroy (font thương mại, file gốc do nhóm cung cấp) có 4 độ đậm: `svn-gilroy-regular.woff2` (400), `-semibold` (600), `-bold` (700), `-extrabold` (800, lấy từ file XBold). Mỗi file đã được cắt chỉ giữ ký tự Latin và tiếng Việt, khoảng 20 KB.
- Trang luôn tải Gilroy từ máy chủ, không dùng bản cài trên máy người xem, nên mọi thiết bị hiển thị giống nhau.
- Tạo lại file từ bản .otf gốc: `pyftsubset SVN-Gilroy_Regular.otf --unicodes="U+0000-00FF,U+0102-0103,U+0110-0111,U+0128-0129,U+0131,U+0152-0153,U+0168-0169,U+01A0-01A1,U+01AF-01B0,U+02C6,U+02DA,U+02DC,U+0300-0309,U+0323,U+0329,U+1EA0-1EF9,U+2000-206F,U+20AB,U+20AC,U+2122,U+2190-2199,U+2212,U+2713" --layout-features='*' --flavor=woff2 --output-file=svn-gilroy-regular.woff2`
- Nếu xóa các file Gilroy, máy chủ tự bỏ khai báo font đó và trang dùng Be Vietnam Pro.

Máy chủ chỉ phục vụ file `.woff2` có tên gồm chữ thường, số và dấu gạch ngang (xem `/fonts/{name}` trong `api.py`), vì chính sách bảo mật CSP của trang chỉ cho tải tài nguyên từ chính máy chủ.
