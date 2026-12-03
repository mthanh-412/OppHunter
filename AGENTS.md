# Quy tắc cho AI làm việc trên repo OppHunter

Repo này do nhiều thành viên Nhóm 04 cùng sửa, và mỗi người có thể dùng AI riêng (Claude, Codex, Cursor, Copilot…). Mọi AI làm việc trên repo **phải đọc và làm theo** các quy tắc dưới đây, để các thay đổi không xung đột hay làm hỏng bài của nhóm. Người dùng có thể nới quy tắc cho từng việc cụ thể, nhưng phải nói rõ.

## 1. Nhánh và pull request

- **Không push thẳng vào `main`.** Mỗi thay đổi làm trên một nhánh riêng, tên nhánh mô tả việc làm (ví dụ `sua-loi-chan-nham-dan`), rồi mở pull request vào `main`.
- **Merge do người bấm**, chỉ khi CI trên GitHub đã xanh. AI không tự merge.
- **Không force-push**, không viết lại lịch sử `main`, không xóa nhánh của người khác.
- Mỗi pull request **chỉ làm một việc**. Không kèm đổi định dạng, đổi tên hay sắp xếp lại code hàng loạt mà không ai yêu cầu.

## 2. Tránh xung đột với người khác

- Trước khi bắt đầu, và lần nữa trước khi push: lấy `main` mới nhất (`git fetch origin main`) rồi rebase nhánh của mình lên đó.
- Nếu rebase báo xung đột ở phần người khác vừa sửa: **dừng lại và hỏi người dùng**. Không tự chọn giữ bản nào, không xóa thay đổi của người khác.
- Có pull request khác đang mở sửa cùng file thì nói cho người dùng biết trước khi làm tiếp.

## 3. Những thứ không được tự ý sửa

Chỉ sửa khi người dùng yêu cầu rõ ràng, và phải ghi lý do trong mô tả pull request:

- `results/*.json`: kết quả eval đã chốt, đang được dẫn trong báo cáo. Lần chạy mới thì lưu thành **file mới**, không ghi đè file cũ.
- `data/eval/questions.jsonl`: **chỉ thêm câu mới** ở cuối. Không sửa, không xóa câu đã có, vì như vậy số liệu các phiên bản trước sẽ không còn so sánh được.
- `data/kb/*.md`: dữ liệu học bổng. Mọi thay đổi phải có nguồn chính thức và cập nhật ngày kiểm tra.
- Cấu hình triển khai và bảo mật: `ALLOWED_ORIGINS`, giới hạn tần suất và giới hạn ngày trong `api.py`, `.github/workflows/`, biến môi trường trên Render.
- Ngưỡng và ngân sách trong `src/guarded_rag/config.py`.

## 4. Kiểm tra bắt buộc trước khi mở pull request

1. `pytest -q` đạt toàn bộ.
2. `grag eval --offline` **không làm giảm chỉ số nào** so với `main`. Nếu có chỉ số giảm, ghi rõ trong mô tả và giải thích vì sao chấp nhận được.
3. Sửa logic thì phải thêm hoặc sửa test cho đúng trường hợp đó.
4. Mô tả pull request viết bằng tiếng Việt: sửa gì, vì sao, đã kiểm tra thế nào, kèm số liệu của bước 1 và 2.

## 5. Bí mật

- Không đưa khóa API, mật khẩu, token hay file `.env` vào code hoặc commit. Khóa chỉ nằm trong biến môi trường.
- Không dán khóa vào mô tả pull request, issue hay log.
