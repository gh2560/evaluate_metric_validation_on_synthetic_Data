# Hướng dẫn chấm điểm bản dịch Việt → Anh

Tài liệu này dành cho **các thành viên chấm điểm**. Bạn không cần biết code, không cần GPU và không cần cài thư viện nào. Chỉ cần máy tính có Python và một trình duyệt.

**Bạn sẽ làm gì:** đọc lần lượt từng câu tiếng Việt cùng bản dịch tiếng Anh của máy, rồi cho điểm **0–100** theo mức độ dịch đúng. Điểm của bạn được lưu tự động vào một file CSV. Chấm xong, bạn gửi file đó cho người phụ trách.

**Mục lục**

1. [Chuẩn bị (làm 1 lần)](#1-chuẩn-bị-làm-1-lần)
2. [Mở tool](#2-mở-tool)
3. [Nhập tên](#3-nhập-tên)
4. [Màn hình chấm](#4-màn-hình-chấm)
5. [Cách cho điểm (quan trọng nhất)](#5-cách-cho-điểm-quan-trọng-nhất)
6. [Ví dụ chấm mẫu](#6-ví-dụ-chấm-mẫu)
7. [Phím tắt và điều hướng](#7-phím-tắt-và-điều-hướng)
8. [Nghỉ giữa chừng và chấm tiếp](#8-nghỉ-giữa-chừng-và-chấm-tiếp)
9. [Chấm xong: gửi kết quả](#9-chấm-xong-gửi-kết-quả)
10. [Gặp lỗi?](#10-gặp-lỗi)
11. [Dành cho người phụ trách](#11-dành-cho-người-phụ-trách)

---

## 1. Chuẩn bị (làm 1 lần)

### 1.1. Kiểm tra Python

Mở **Terminal** (macOS/Linux) hoặc **Command Prompt / PowerShell** (Windows) và gõ:

```bash
python --version
```

Nếu thấy `Python 3.x` (từ 3.7 trở lên) là được. Nếu lệnh báo lỗi: trên macOS/Linux thử `python3 --version`, trên Windows thử `py --version`, và ở các bước sau dùng `python3` hoặc `py` thay cho `python`. Nếu chưa có Python, tải tại https://www.python.org/downloads/ (khi cài trên Windows, tick ô **"Add Python to PATH"**).

> Tool **không chạy trên Google Colab**, vì cần mở giao diện web trên chính máy của bạn. Hãy dùng máy tính cá nhân.

### 1.2. Nhận thư mục chấm điểm

Người phụ trách gửi bạn một thư mục (hoặc file zip, giải nén ra), có cấu trúc **đúng như sau**:

```
cham_diem/
├── annotation_tool/
│   ├── server.py
│   ├── static/index.html
│   └── README.md          ← file bạn đang đọc
└── data/
    └── phase2_items.csv   ← danh sách câu cần chấm
```

Đừng đổi tên hay di chuyển các file bên trong. Bạn **không sửa** file `phase2_items.csv`.

---

## 2. Mở tool

1. Mở Terminal và đi vào thư mục `cham_diem`. Ví dụ, nếu thư mục nằm ở `Downloads`:
   ```bash
   cd Downloads/cham_diem
   ```
2. Chạy:
   ```bash
   python annotation_tool/server.py
   ```
3. Terminal in ra (số câu có thể khác):
   ```
   Tool chấm điểm: 1000 câu | ghi vào /.../cham_diem/annotations
   Mở trình duyệt: http://127.0.0.1:8765
   ```
4. Mở trình duyệt (Chrome, Firefox, Edge…) và vào địa chỉ **http://127.0.0.1:8765**

**Giữ cửa sổ Terminal mở** trong suốt lúc chấm. Đóng Terminal là tool tắt. Muốn tắt tool, bấm `Ctrl + C` trong Terminal. Điểm đã lưu không bị mất.

---

## 3. Nhập tên

Nhập **tên chấm điểm** của bạn rồi bấm **Bắt đầu chấm**.

- Chỉ dùng **chữ không dấu, số, `_` hoặc `-`**, tối đa 32 ký tự. Ví dụ: `an`, `binh_nguyen`, `chi-le`. **Không** dùng `Nguyễn An` (có dấu, có khoảng trắng).
- **Dùng đúng một tên cho cả quá trình.** Lần sau nhập lại đúng tên đó là chấm tiếp được phần đang dở. Nếu gõ tên khác (vd `An` thay vì `an`), tool coi là một người mới và bạn phải chấm lại từ đầu.
- Nên thống nhất tên với người phụ trách từ trước.

---

## 4. Màn hình chấm

Mỗi câu hiển thị 3 khung:

| Khung | Nội dung | Dùng để |
|---|---|---|
| **Câu nguồn (tiếng Việt)** | Câu gốc | **Mốc chính** để xét nghĩa |
| **Câu đích tham khảo (tiếng Anh)** | Một bản dịch đúng do người viết | Chỉ để tham khảo, giúp hiểu câu nguồn |
| **Bản dịch cần chấm** | Bản dịch của máy | **Đây là thứ bạn chấm** |

Bên dưới là:
- **Thanh trượt**, **ô nhập số** và các **nút chọn nhanh** (0, 20, 33, 50, 66, 80, 90, 100) để chọn điểm. Dùng cách nào cũng được, có thể chọn bất kỳ số nào từ 0 đến 100.
- **Ô ghi chú** (không bắt buộc): ghi ngắn lý do nếu muốn, vd `sai số liệu`, `thiếu ý cuối`.
- Nút **Lưu & tiếp**: lưu điểm và chuyển sang câu chưa chấm tiếp theo.
- **Thanh tiến độ** cho biết bạn đã chấm bao nhiêu câu.

Bạn **không** biết bản dịch đến từ hệ thống nào. Điều này là cố ý, để bạn chấm khách quan.

---

## 5. Cách cho điểm (quan trọng nhất)

### 5.1. Thang điểm

| Điểm | Khi nào cho |
|---|---|
| **90–100** | Đúng hoàn toàn nghĩa, tiếng Anh tự nhiên. 100 = không có lỗi gì |
| **70–89** | Đúng hết ý chính, chỉ có lỗi nhỏ: ngữ pháp, chọn từ hơi lạ, thiếu mạo từ… Người đọc vẫn hiểu đúng hoàn toàn |
| **50–69** | Đa số ý đúng, nhưng có 1 lỗi nghĩa rõ ràng **hoặc** nhiều lỗi nhỏ làm câu khó đọc |
| **30–49** | Giữ được vài ý, nhưng có lỗi nghĩa nghiêm trọng (sai số, sai người, đảo nghĩa) hoặc thiếu ý lớn |
| **1–29** | Sai gần hết, chỉ còn đúng chủ đề hoặc vài từ |
| **0** | Vô nghĩa, không liên quan, hoặc trống |

### 5.2. Quy tắc

1. **Chấm nghĩa so với câu nguồn tiếng Việt.** Câu đích tiếng Anh chỉ để tham khảo.
2. **Khác chữ nhưng đúng nghĩa thì vẫn được điểm cao.** Đừng trừ điểm chỉ vì bản dịch không giống câu đích từng chữ.
3. **Nghĩa quan trọng hơn độ trôi chảy.** Một câu trôi chảy nhưng sai số liệu phải bị điểm thấp hơn một câu hơi vụng nhưng đúng nghĩa.
4. **Dùng cả thang điểm.** Đừng chỉ cho quanh 60–80. Câu hoàn hảo thì cho 95–100, câu sai hẳn thì cho dưới 20.
5. **Chấm độc lập.** Không bàn với người khác, không xem điểm của nhau. Nhóm cần đo mức độ đồng thuận giữa những người chấm (IAA). Nếu bàn nhau, con số này mất ý nghĩa.
6. **Giữ một tiêu chuẩn từ đầu đến cuối.** Nếu thấy mệt, hãy nghỉ (xem mục 8) thay vì chấm vội.
7. **Câu tiếng Việt viết thường là bình thường.** Một số câu nguồn được viết thường toàn bộ và thiếu dấu câu (vd `tôi không còn là một đứa trẻ nữa`). Đó là đặc điểm của dữ liệu gốc. **Không** trừ điểm bản dịch vì chuyện này. Bản dịch có viết hoa đầu câu hay không cũng không ảnh hưởng điểm.

### 5.3. Khi câu đích bị sai: ghi `REF_SAI`

Thỉnh thoảng chính **câu đích tham khảo** dịch sai hoặc lệch nghĩa so với câu nguồn tiếng Việt. Khi đó:
- vẫn chấm bản dịch **dựa trên câu nguồn tiếng Việt** như bình thường;
- gõ **`REF_SAI`** vào ô ghi chú (đúng chữ in hoa như vậy).

Nhóm sẽ xem xét loại những câu này khỏi phân tích.

---

## 6. Ví dụ chấm mẫu

Các ví dụ dưới đây chỉ để minh hoạ cách nghĩ. Điểm cụ thể là gợi ý, không phải đáp án bắt buộc.

**Câu nguồn:** *Đừng quên tắt đèn trước khi ra khỏi phòng.*
**Câu đích:** *Don't forget to turn off the lights before you leave the room.*

| Bản dịch cần chấm | Điểm gợi ý | Lý do |
|---|---|---|
| Remember to switch off the lights before leaving the room. | **95–100** | Khác chữ nhưng đúng nghĩa hoàn toàn, tự nhiên |
| Don't forget to turn off light before leave the room. | **75–85** | Đúng nghĩa, có lỗi ngữ pháp nhỏ |
| Don't forget to turn off the lights. | **55–65** | Đúng phần chính, thiếu ý "trước khi ra khỏi phòng" |
| Don't forget to turn on the lights before you leave the room. | **25–40** | Trôi chảy nhưng **đảo nghĩa** (bật thay vì tắt) |
| Forget the room and the lights. | **5–15** | Sai gần hết |

**Câu nguồn:** *Chính phủ dự kiến tăng lương tối thiểu thêm 6% từ tháng Bảy năm sau.*
**Câu đích:** *The government plans to raise the minimum wage by 6% from July next year.*

| Bản dịch cần chấm | Điểm gợi ý | Lý do |
|---|---|---|
| The government plans to raise the minimum wage by 6% from July next year. | **100** | Hoàn hảo |
| The government expects to increase minimal salary 6% from next July. | **75–85** | Đúng nghĩa, dùng từ hơi lạ, thiếu "by" |
| The government plans to raise the minimum wage by 16% from July next year. | **35–50** | Sai số liệu: lỗi nghĩa nghiêm trọng dù chỉ khác một chữ số |
| The company cut the maximum salary this July. | **5–15** | Sai chủ thể, sai hành động, sai thời gian |

---

## 7. Phím tắt và điều hướng

| Muốn làm | Cách làm |
|---|---|
| Lưu và sang câu chưa chấm kế tiếp | `Enter`, hoặc nút **Lưu & tiếp**. Khi đang gõ trong ô ghi chú thì dùng `Ctrl + Enter` |
| Câu trước / câu sau | Phím `←` / `→`, hoặc nút **← Trước** / **Sau →** |
| Nhảy tới câu chưa chấm | Phím `N`, hoặc nút **Câu chưa chấm** |
| Nhảy tới câu bất kỳ | Mở **Danh sách câu** ở cuối trang và bấm vào số. Ô tô màu là câu đã chấm |
| Sửa điểm một câu đã chấm | Quay lại câu đó, chọn điểm mới, bấm **Lưu & tiếp**. Điểm mới thay điểm cũ |
| Đổi người chấm | Nút **Đổi người chấm** ở cuối trang (dùng khi nhiều người chấm chung một máy) |

**Trạng thái lưu** hiện cạnh nút Lưu:
- **Đã lưu** (xanh): điểm đã được ghi vào file;
- **Chưa lưu** (cam): bạn vừa thay đổi nhưng chưa lưu;
- **chữ đỏ**: lỗi, thường do Terminal đã bị tắt. Mở lại tool (mục 2) rồi lưu lại.

Chuyển sang câu khác khi còn thay đổi chưa lưu thì tool tự lưu giúp bạn.

---

## 8. Nghỉ giữa chừng và chấm tiếp

Danh sách có thể dài (vd 1000 câu, khoảng **3–5 giờ** nếu mỗi câu mất 10–20 giây). **Không cần chấm một lèo.** Nên chia thành nhiều buổi, mỗi buổi khoảng 30–60 phút, để giữ tiêu chuẩn chấm ổn định.

- **Mỗi lần bấm Lưu là điểm được ghi ngay vào file.** Có thể đóng trình duyệt, tắt Terminal, tắt máy bất cứ lúc nào.
- Lần sau: mở lại tool (mục 2), nhập **đúng tên cũ**, rồi bấm `N` để nhảy tới câu chưa chấm.
- Thứ tự câu được xáo riêng cho mỗi người nhưng **cố định theo tên**, nên bạn luôn thấy đúng thứ tự cũ.

---

## 9. Chấm xong: gửi kết quả

Kết quả nằm trong thư mục `cham_diem/annotations/`:

| File | Nội dung |
|---|---|
| `phase2_<tên>.csv` | **Phiếu chấm của bạn.** Đây là file cần gửi |
| `log_<tên>.jsonl` | Nhật ký mọi lần lưu. Gửi kèm nếu được |

Ví dụ, bạn dùng tên `an` thì gửi `phase2_an.csv` và `log_an.jsonl` cho người phụ trách.

- Thanh tiến độ phải đủ (vd `1000/1000`) trước khi gửi, trừ khi nhóm đã thống nhất chấm một phần.
- **Không sửa tay** file CSV. Muốn sửa điểm thì mở lại tool và sửa trong đó (mục 7).
- File mở được bằng Excel nếu bạn muốn xem lại. Đừng bấm lưu đè trong Excel.

---

## 10. Gặp lỗi?

| Hiện tượng | Cách xử lý |
|---|---|
| `python: command not found` hoặc `'python' is not recognized` | Thử `python3` (macOS/Linux) hoặc `py` (Windows). Nếu vẫn lỗi thì cài Python (mục 1.1) |
| `Không thấy .../data/phase2_items.csv` | File `phase2_items.csv` không nằm trong `cham_diem/data/`. Kiểm tra lại cấu trúc ở mục 1.2 |
| `Address already in use` | Tool đã đang chạy ở một cửa sổ Terminal khác: dùng luôn cửa sổ đó, hoặc tắt nó. Hoặc chạy cổng khác: `python annotation_tool/server.py --port 9000` rồi mở `http://127.0.0.1:9000` |
| Trình duyệt báo "không kết nối được" | Terminal chạy tool đã bị đóng. Mở lại tool (mục 2) |
| Báo lỗi tên người chấm | Chỉ dùng chữ không dấu, số, `_`, `-` (mục 3) |
| Nhập tên xong thấy tiến độ về 0 | Bạn gõ khác tên cũ (kể cả khác chữ hoa/thường). Bấm **Đổi người chấm** và nhập lại đúng tên cũ |
| Lỡ chấm sai | Quay lại câu đó (`←` hoặc **Danh sách câu**), chấm lại, lưu. Điểm mới thay điểm cũ |

Vẫn không được? Chụp màn hình Terminal và trình duyệt rồi gửi người phụ trách.

---

## 11. Dành cho người phụ trách

Phần này cho người chạy notebook `02_phase2_phomt_vi_en.ipynb`.

### 11.1. Tạo danh sách câu

Chạy notebook 02 **tới hết mục 2**. Notebook sẽ tạo `data/phase2_items.csv` với các cột `item_id, src, ref, mt, system, dataset`. Tool chỉ dùng `item_id, src, ref, mt`; người chấm không thấy `system`.

> ⚠ **Chốt file này trước khi gửi cho nhóm.** Sau khi có người bắt đầu chấm thì không tạo lại file, không dịch lại, không đổi `DATASET`, `N_SENT`, `SEED`. Điểm được ghép với bản dịch qua `item_id`; nếu nội dung file đổi thì điểm sẽ bị ghép sai câu. Notebook có bước chặn nếu cấu hình bị đổi.

### 11.2. Gửi cho người chấm

Tạo thư mục `cham_diem/` theo đúng cấu trúc ở mục 1.2. Từ thư mục gốc của repo:

```bash
mkdir -p cham_diem/data && cp -r annotation_tool cham_diem/ && cp data/phase2_items.csv cham_diem/data/
```

Nén `cham_diem/` thành zip rồi gửi cho mọi người. **Mọi người phải nhận cùng một file `phase2_items.csv`.**

Các cách tổ chức khác:
- **Chấm chung một máy:** chạy `python annotation_tool/server.py` trong repo, từng người vào bằng tên riêng (dùng nút **Đổi người chấm**).
- **Một máy làm server cho cả nhóm cùng mạng Wi-Fi/LAN:** chạy `python annotation_tool/server.py --host 0.0.0.0`, xem IP máy (`hostname -I` hoặc `ipconfig`), mọi người mở `http://<IP>:8765`. Tool không có đăng nhập: chỉ dùng trong mạng tin cậy, chấm xong thì tắt.

### 11.3. Thu kết quả

Bỏ các file `phase2_<tên>.csv` (và `log_<tên>.jsonl`) nhận được vào thư mục `annotations/` của repo, rồi trong notebook 02:

1. **Mục 3:** chạy ô xem tiến độ để kiểm tra mỗi người đã chấm bao nhiêu câu.
2. **Mục 4 trở đi:** `mp.load_annotations()` đọc mọi file `annotations/phase2_*.csv`, ghép theo `item_id`, tính IAA (Krippendorff α, ICC, Spearman từng cặp), liệt kê các câu `REF_SAI` (đặt `EXCLUDE_REF_BAD = True` để loại), rồi gộp điểm (z-score theo từng người, lấy trung bình) để tính `r_hum` và MC.

Cấu hình liên quan trong ô đầu notebook: `ANNOTATORS = None` (đọc mọi người có file, hoặc liệt kê vd `["an", "binh"]`) và `MIN_SCORED` (bỏ người chấm có ít hơn số câu này). Cần **ít nhất 2 người chấm**. Chưa chấm đủ vẫn chạy được, nhưng kết quả báo cáo nên lấy khi mọi người đã chấm xong.

### 11.4. Tuỳ chọn của `server.py`

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--items PATH` | `data/phase2_items.csv` (cạnh thư mục `annotation_tool/`) | File danh sách câu |
| `--out DIR` | `annotations/` (cạnh thư mục `annotation_tool/`) | Thư mục ghi kết quả |
| `--port N` | `8765` | Cổng web |
| `--host H` | `127.0.0.1` | `0.0.0.0` để máy khác trong mạng truy cập |
| `--hide-reference` | tắt | Ẩn câu đích, người chấm chỉ dựa vào câu nguồn |

Đường dẫn mặc định tính theo vị trí của `server.py`, nên chạy lệnh từ thư mục nào cũng được.

### 11.5. Định dạng file kết quả

`phase2_<tên>.csv` có các cột `item_id, source_vi, reference_en, translation_en, score_0_100, comment, updated_at`, mã hoá UTF-8 có BOM (Excel đọc được tiếng Việt). File được ghi kiểu nguyên tử nên không bao giờ hỏng nửa chừng kể cả khi tool bị tắt đột ngột. Notebook đọc được cả file đã lưu lại bằng Excel (dấu `;`, dấu phẩy thập phân).
