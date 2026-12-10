# Tool chấm điểm bản dịch (Giai đoạn 2)

Web tool nhỏ chạy trên máy của bạn (localhost) để các thành viên nhóm chấm điểm bản dịch Việt → Anh trên thang 0–100. Điểm được ghi ra file CSV trong `annotations/`, sau đó notebook `02_phase2_phomt_vi_en.ipynb` (mục 4) đọc lại để tính IAA, `r_hum` và MC.

- **Không cần model, GPU hay thư viện ngoài.** Chỉ cần Python ≥ 3.7, vì tool chỉ dùng thư viện chuẩn.
- **Không cần internet.** Giao diện là một file HTML thuần.
- **Mỗi người chấm có một file riêng**, nên nhiều người chấm cùng lúc không ghi đè lên nhau.

```
annotation_tool/
├── server.py          # server + API lưu điểm
├── static/index.html  # giao diện chấm
└── README.md          # file này
```

---

## 1. Chuẩn bị: file danh sách câu

Tool đọc danh sách câu cần chấm từ `data/phase2_items.csv`. Notebook 02 tạo file này khi bạn chạy **tới hết mục 2** (lấy mẫu PhoMT, rồi dịch và gán hệ thống cho từng câu).

File phải có ít nhất 4 cột:

| Cột | Ý nghĩa |
|---|---|
| `item_id` | Mã câu (số nguyên, không trùng) |
| `src` | Câu nguồn tiếng Việt |
| `ref` | Câu đích tham khảo (tiếng Anh) |
| `mt` | Bản dịch cần chấm |

Các cột khác (vd `system`) bị bỏ qua, và người chấm **không thấy** tên hệ thống dịch.

> ⚠ Sau khi đã bắt đầu chấm, **không tạo lại** file này: không xoá nó, không dịch lại. Điểm được ghép với bản dịch qua `item_id`. Nếu nội dung file thay đổi thì điểm cũ sẽ bị ghép sai câu.

---

## 2. Khởi động tool

Mở terminal tại **thư mục gốc của repo**:

```bash
python annotation_tool/server.py
```

Terminal sẽ in ra:

```
Tool chấm điểm: 120 câu | ghi vào /…/annotations
Mở trình duyệt: http://127.0.0.1:8765
```

Mở trình duyệt và vào `http://127.0.0.1:8765`. Bấm `Ctrl + C` trong terminal để tắt tool. Điểm đã lưu không bị mất.

### Các tuỳ chọn

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--items PATH` | `data/phase2_items.csv` | File danh sách câu |
| `--out DIR` | `annotations/` | Thư mục ghi kết quả |
| `--port N` | `8765` | Cổng web (đổi nếu bị trùng) |
| `--host H` | `127.0.0.1` | `0.0.0.0` để máy khác trong mạng LAN truy cập |
| `--hide-reference` | *(tắt)* | Ẩn câu đích, chỉ chấm dựa trên câu nguồn |

Ví dụ:

```bash
python annotation_tool/server.py --port 9000 --out annotations_test
```

---

## 3. Các cách tổ chức chấm trong nhóm

### Cách A: Mọi người chấm trên một máy

Chạy tool như mục 2. Lần lượt từng người vào chấm bằng **tên riêng** của mình.

### Cách B: Một máy làm server, cả nhóm vào qua mạng LAN

Trên máy chạy notebook:

```bash
python annotation_tool/server.py --host 0.0.0.0
```

Xem IP của máy này (Linux: `hostname -I`, Windows: `ipconfig`). Các thành viên cùng mạng Wi-Fi/LAN mở `http://<IP-máy-đó>:8765`.

> ⚠ Tool không có đăng nhập: ai vào được địa chỉ đó đều chấm được. Chỉ dùng trong mạng tin cậy, chấm xong thì tắt tool.

### Cách C: Mỗi người chấm trên máy riêng

1. Gửi cho mỗi người thư mục `annotation_tool/` và file `data/phase2_items.csv` (đúng file mà notebook đang dùng).
2. Mỗi người chạy trên máy mình:
   ```bash
   python annotation_tool/server.py --items phase2_items.csv --out ket_qua
   ```
3. Chấm xong, gửi lại file `ket_qua/phase2_<tên>.csv`. Nếu được thì gửi kèm `log_<tên>.jsonl`.
4. Người chạy notebook bỏ các file đó vào thư mục `annotations/` của repo.

---

## 4. Chấm điểm

### Bước 1: Nhập tên

Nhập **tên riêng**, chỉ gồm chữ không dấu, số, `_` hoặc `-`, tối đa 32 ký tự (vd: `an`, `binh_nguyen`). Mỗi người dùng **một tên cố định** trong suốt quá trình. Nhập lại đúng tên đó là chấm tiếp được phần đang dở.

Màn hình đăng nhập cũng hiển thị tiến độ của mọi người (vd `an 120/120 · binh 87/120`).

### Bước 2: Chấm từng câu

Mỗi câu hiển thị 3 khung:

1. **Câu nguồn (tiếng Việt)**: mốc để đánh giá nghĩa.
2. **Câu đích tham khảo (tiếng Anh)**: chỉ để tham khảo.
3. **Bản dịch cần chấm**.

Chọn điểm bằng **thanh trượt**, **ô nhập số**, hoặc **nút chọn nhanh** (0, 20, 33, 50, 66, 80, 90, 100). Ô ghi chú là tuỳ chọn. Bấm **Lưu & tiếp** hoặc phím `Enter`.

### Hướng dẫn chấm (thang 0–100)

| Điểm | Mô tả |
|---|---|
| 0 | Vô nghĩa / không liên quan / sai hoàn toàn |
| 33 | Giữ được vài ý, nhưng có lỗi nghĩa nghiêm trọng hoặc thiếu ý lớn |
| 66 | Đa số ý đúng, có lỗi ngữ pháp / dùng từ hoặc lỗi nghĩa nhỏ |
| 100 | Nghĩa hoàn hảo, ngữ pháp tự nhiên như người bản xứ |

Quy tắc:

- Chấm **bản dịch so với nghĩa của câu nguồn**. Câu đích chỉ giúp hiểu câu nguồn.
- Bản dịch **khác chữ nhưng đúng nghĩa** vẫn được điểm cao. Không trừ điểm chỉ vì khác câu đích.
- Ưu tiên **độ chính xác về nghĩa** hơn độ trôi chảy. Dùng **toàn bộ thang điểm**, không chỉ quanh 50–80.
- Chấm **độc lập**: không bàn bạc, không xem điểm của người khác. Nếu không, chỉ số IAA sẽ mất ý nghĩa.
- Nếu thấy chính **câu đích sai hoặc lệch nghĩa** so với câu nguồn, ghi `REF_SAI` vào ô ghi chú. Notebook có tuỳ chọn loại các câu này khỏi phân tích.

### Điều hướng và phím tắt

| Thao tác | Cách làm |
|---|---|
| Lưu và sang câu chưa chấm kế tiếp | `Enter` hoặc nút **Lưu & tiếp** (khi đang gõ ghi chú: `Ctrl + Enter`) |
| Câu trước / câu sau | `←` / `→` hoặc nút **← Trước** / **Sau →** |
| Nhảy tới câu chưa chấm | `N` hoặc nút **Câu chưa chấm** |
| Nhảy tới câu bất kỳ | Mở **Danh sách câu** ở cuối trang và bấm số (ô tô màu là câu đã chấm) |
| Sửa điểm đã chấm | Quay lại câu đó, chọn điểm mới, rồi lưu |
| Đổi người chấm | Nút **Đổi người chấm** |

Trạng thái lưu hiển thị cạnh nút Lưu: **Đã lưu** (xanh), **Chưa lưu** (cam), hoặc lỗi (đỏ). Chuyển câu khi có thay đổi chưa lưu thì tool tự lưu. Đóng tab khi còn thay đổi chưa lưu thì trình duyệt sẽ hỏi lại.

Thứ tự câu được **xáo riêng cho mỗi người** nhưng cố định theo tên. Bạn có thể đóng trình duyệt, tắt tool, mở lại hôm sau và chấm tiếp đúng chỗ cũ.

---

## 5. Kết quả được ghi ra đâu

Mỗi lần bấm Lưu, tool ghi ngay ra 2 file trong thư mục `--out` (mặc định `annotations/`):

| File | Nội dung |
|---|---|
| `phase2_<tên>.csv` | Phiếu chấm: `item_id, source_vi, reference_en, translation_en, score_0_100, comment, updated_at` |
| `log_<tên>.jsonl` | Nhật ký mọi lần lưu, kể cả khi sửa điểm, để truy vết |

Ví dụ `phase2_an.csv`:

```csv
item_id,source_vi,reference_en,translation_en,score_0_100,comment,updated_at
44,Sự hỗ trợ cho công trình tăng lên mỗi ngày.,Support for the project grows every day.,Support for the project grows,66,thiếu "mỗi ngày",2026-12-10T09:02:47+00:00
```

- File CSV được lưu dạng UTF-8 (có BOM), nên Excel mở được tiếng Việt. File được ghi theo kiểu nguyên tử: kể cả khi tool bị tắt đột ngột, file không bao giờ bị hỏng nửa chừng.
- **Không nên sửa tay** file CSV. Nếu buộc phải sửa thì giữ nguyên cột `item_id`. Notebook vẫn đọc được file lưu bằng Excel (dấu `;`, dấu phẩy thập phân).

---

## 6. Đưa điểm vào notebook

Trong `02_phase2_phomt_vi_en.ipynb`:

1. **Mục 3**: chạy ô *xem tiến độ* để kiểm tra mỗi người đã chấm bao nhiêu câu.
2. **Mục 4**: chạy lại từ đây. `mp.load_annotations()` đọc mọi file `annotations/phase2_*.csv`, rồi:
   - ghép điểm theo `item_id` thành bảng `wide` (mỗi cột là một người chấm);
   - tính IAA (Krippendorff α, ICC, Spearman từng cặp);
   - liệt kê các câu bị ghi `REF_SAI`. Đặt `EXCLUDE_REF_BAD = True` để loại các câu đó;
   - gộp điểm người = trung bình sau khi chuẩn hoá z-score theo từng người, rồi dùng để tính `r_hum` và MC.

Các cấu hình liên quan (ô cấu hình đầu notebook):

| Biến | Ý nghĩa |
|---|---|
| `ANNOTATORS = None` | Đọc mọi người có file. Hoặc liệt kê, vd `["an", "binh", "chi"]` |
| `MIN_SCORED = 1` | Bỏ qua người chấm có ít hơn số câu này |

Cần **ít nhất 2 người chấm**. Chưa chấm xong hết vẫn chạy được: Krippendorff α xử lý được dữ liệu thiếu, còn ICC chỉ dùng các câu đủ điểm. Tuy vậy, kết quả báo cáo nên dùng khi mọi người đã chấm đủ.

---

## 7. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `Không thấy data/phase2_items.csv` | Chạy notebook 02 tới hết mục 2, hoặc chỉ đường dẫn bằng `--items` |
| `OSError: [Errno 98] Address already in use` | Cổng 8765 đang bị dùng (có thể tool đang chạy ở terminal khác). Tắt tool cũ hoặc dùng `--port 9000` |
| Báo lỗi tên người chấm | Chỉ dùng chữ không dấu, số, `_`, `-` (vd `nguyen_an`, không dùng `Nguyễn An`) |
| Máy khác không vào được | Phải chạy với `--host 0.0.0.0`, hai máy cùng mạng, và tường lửa cho phép cổng 8765 |
| Notebook không thấy điểm của ai đó | Kiểm tra file nằm đúng trong `annotations/` và tên file có dạng `phase2_<tên>.csv` |
| Lỡ chấm nhầm | Quay lại câu đó, chấm lại, rồi lưu. Điểm mới ghi đè điểm cũ, nhật ký vẫn giữ lịch sử |
