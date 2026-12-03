# Font của giao diện

Trang dùng font **SVN Gilroy**, nếu không có thì dùng **Be Vietnam Pro**.

- Be Vietnam Pro (giấy phép SIL Open Font License, xem `OFL-be-vietnam-pro.txt`) đã có sẵn ở đây, gồm ba độ đậm 400, 600 và 800, tách theo bộ ký tự latin, latin-ext và tiếng Việt.
- SVN Gilroy là font thương mại, **chưa đưa vào repo**. Máy nào đã cài SVN Gilroy thì trang tự dùng font đó. Muốn mọi người xem đều thấy SVN Gilroy, hãy chép ba file sau vào thư mục này, nhưng chỉ khi giấy phép của nhóm cho phép dùng font trên web:
  - `svn-gilroy-regular.woff2`
  - `svn-gilroy-semibold.woff2`
  - `svn-gilroy-extrabold.woff2`

  Khi máy chủ thấy các file này, trang sẽ tự tải chúng; không cần sửa code.

Máy chủ chỉ phục vụ file `.woff2` có tên gồm chữ thường, số và dấu gạch ngang (xem `/fonts/{name}` trong `api.py`), vì chính sách bảo mật CSP của trang chỉ cho tải tài nguyên từ chính máy chủ.
