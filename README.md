# Kiểm chứng metric dịch máy bằng dữ liệu tổng hợp (Meta-Correlation)

Dự án kiểm tra xem **dữ liệu lỗi do LLM tạo ra** có thay được **điểm chấm của con người** khi đánh giá các metric dịch máy hay không.

```
(câu nguồn, bản dịch, câu đích, điểm người) ──► 14 metric ──► r_hum = Spearman(metric, điểm người)
              │
              └─► LLM làm hỏng câu đích theo 6 mức (0 → 5) ──► 14 metric ──► r_syn = Spearman(metric, −mức)

MC = Spearman( vector r_hum , vector r_syn )      ← mỗi phần tử của vector là 1 metric
```

- **MC cao**: thứ hạng metric theo dữ liệu tổng hợp (rẻ) khớp với thứ hạng theo điểm người (đắt).
- **14 metric**: BLEU, chrF, chrF++, −TER, ROUGE-1/2/4/L, METEOR (lexical) · BERTScore P/R/F1 (embedding) · COMET, BLEURT (model-based).
- Muốn hiểu bên trong mỗi bước làm gì: xem [mục 11](#11-pipeline-hoạt-động-chi-tiết-từng-bước).

| Giai đoạn | Notebook | Dữ liệu | Điểm người | Làm hỏng câu |
|---|---|---|---|---|
| **1. Kiểm chứng code** | `01_phase1_wmt24_validation.ipynb` | WMT24 en→de, 200 câu | MQM chuyên gia (có sẵn) | zero-shot |
| **2. Việt → Anh** | `02_phase2_phomt_vi_en.ipynb` | PhoMT và/hoặc Kaggle en–vi, 1000 câu | Nhóm tự chấm bằng tool, có tính IAA | zero-shot **và** few-shot |
| **3. Đánh giá metric** | `03_metric_analysis.ipynb` | Đọc lại kết quả đã lưu của 01 và 02 (mọi LLM trong `results/backup/`) | — | — (không gọi LLM, không tính lại metric) |

---

## Mục lục

1. [Cấu trúc thư mục](#1-cấu-trúc-thư-mục)
2. [Cài đặt (làm 1 lần)](#2-cài-đặt-làm-1-lần)
3. [Cấu hình LLM (mặc định: Ollama)](#3-cấu-hình-llm-mặc-định-ollama-chạy-local)
4. [Chạy thử không tốn tiền (DRY_RUN)](#4-chạy-thử-không-tốn-tiền-dry_run)
5. [Giai đoạn 1 — WMT24](#5-giai-đoạn-1--wmt24)
6. [Giai đoạn 2 — PhoMT Việt → Anh](#6-giai-đoạn-2--phomt-việt--anh)
7. [Kết quả được lưu ở đâu](#7-kết-quả-được-lưu-ở-đâu)
8. [Sửa code / tuỳ chỉnh](#8-sửa-code--tuỳ-chỉnh)
9. [Xử lý sự cố](#9-xử-lý-sự-cố)
10. [Checklist trước khi viết báo cáo](#10-checklist-trước-khi-viết-báo-cáo)
11. [Pipeline hoạt động chi tiết từng bước](#11-pipeline-hoạt-động-chi-tiết-từng-bước)

---

## 1. Cấu trúc thư mục

```
.
├── 01_phase1_wmt24_validation.ipynb   # Giai đoạn 1
├── 02_phase2_phomt_vi_en.ipynb        # Giai đoạn 2
├── 03_metric_analysis.ipynb           # Đánh giá metric: CI từng metric, nhóm ý nghĩa, xếp lệch, độ nhạy theo mức
├── mc_pipeline.py                     # Code dùng chung: metric, r_hum, r_syn, MC, LLM, IAA, vẽ biểu đồ
├── requirements.txt
├── prompts/
│   └── fewshot_vi_en.json             # Câu hỏng mẫu few-shot — BẠN TỰ VIẾT (GĐ2)
├── annotation_tool/                   # Web tool chấm điểm trên localhost (GĐ2)
│   ├── server.py
│   ├── static/index.html
│   └── README.md                      # Hướng dẫn chi tiết cho người chấm
├── tools/
│   └── build_notebooks.py             # Script sinh ra 3 notebook
│
│   # Các thư mục dưới đây được TẠO RA khi chạy:
├── data/          # mẫu câu, bản dịch, dữ liệu tổng hợp              (.gitignore)
├── cache/         # cache gọi LLM, file tải từ HuggingFace            (.gitignore)
├── results/       # bảng tương quan, MC, biểu đồ                      (.gitignore)
├── annotations/   # phiếu chấm điểm của từng thành viên               (NÊN commit)
└── .env           # API key                                            (.gitignore — KHÔNG commit)
```

---

## 2. Cài đặt (làm 1 lần)

Yêu cầu: Python ≥ 3.10. Có GPU thì COMET, BERTScore, BLEURT và các model dịch chạy nhanh hơn nhiều; không có GPU vẫn chạy được nhưng chậm. Môi trường có sẵn thư viện (vd Colab) có thể bỏ qua các bước đã có.

### 2.1. Tạo môi trường riêng (khuyến nghị)

Dự án ghim một số phiên bản (vd `transformers<5`, `huggingface-hub<1`, `setuptools<81`) để COMET/BLEURT chạy được. Cài chung vào môi trường đang dùng cho việc khác có thể làm hỏng các gói khác (vd `gradio`), nên tạo môi trường riêng.

```bash
conda create -n mcval python=3.11 -y
```

```bash
conda activate mcval
```

### 2.2. Cài PyTorch

Cài bản PyTorch phù hợp với máy của bạn theo hướng dẫn tại https://pytorch.org/get-started/locally/ (chọn đúng phiên bản CUDA, hoặc bản CPU). Nếu môi trường đã có sẵn torch thì bỏ qua bước này.

### 2.3. Cài các thư viện còn lại

```bash
pip install -r requirements.txt
```

```bash
pip install jupyterlab ipykernel
```

### 2.4. Kiểm tra cài đặt

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

```bash
python -c "import mc_pipeline as mp; mp.self_test()"
```

Lệnh thứ hai phải in ra `✓ self_test passed`. Đây là bài kiểm tra các công thức `r_hum`, `r_syn`, MC, Krippendorff α và ICC trên dữ liệu đã biết trước đáp án.

> Lần đầu tính metric, các model (COMET, BERTScore, BLEURT, các model dịch) sẽ tự tải về từ HuggingFace, nên cần kết nối mạng.

---

## 3. Cấu hình LLM (mặc định: Ollama chạy local)

LLM được dùng để **làm hỏng câu** (cả 2 giai đoạn) và để **dịch** (một trong các hệ thống dịch ở GĐ2). Mặc định dự án dùng **Ollama** chạy ngay trên máy: miễn phí, không cần API key, dữ liệu không gửi ra ngoài.

### 3.1. Cài Ollama và tải model (1 lần)

Linux:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Windows/macOS: tải bộ cài ở https://ollama.com.

Tải model mặc định:

```bash
ollama pull qwen2.5:7b
```

Kiểm tra Ollama đang chạy và đã có model:

```bash
ollama list
```

Nếu lệnh báo không kết nối được, khởi động Ollama bằng `ollama serve` (để terminal đó mở). Notebook tự kiểm tra kết nối và báo lỗi rõ ràng nếu Ollama chưa chạy hoặc chưa có model.

### 3.2. Đổi model Ollama (tuỳ chọn)

Không cần file `.env` nếu dùng mặc định `qwen2.5:7b`. Muốn dùng model khác, `ollama pull <tên>` rồi tạo file `.env` ở thư mục gốc:

```bash
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:14b
```

Ví dụ một số model: `qwen2.5:7b` *(mặc định)*, `llama3.1:8b`, `qwen2.5:14b`. Model lớn hơn thường cho chất lượng tốt hơn nhưng chạy chậm hơn. Chọn theo cấu hình máy của bạn.

Lưu ý khi dùng Ollama:

- **Bộ nhớ GPU**: Ollama và COMET/BERTScore/BLEURT dùng chung GPU. Notebook tự gọi `mp.ollama_unload()` sau mỗi bước dùng LLM để giải phóng VRAM trước khi tính metric.
- **Tốc độ**: tuỳ cấu hình máy. Notebook chỉ chạy 2 luồng song song với Ollama (`max_workers=2`); có thể chỉnh trong ô cấu hình LLM.
- **Chất lượng**: model 7B đôi khi trả về sai định dạng JSON. Các câu đó được thử lại 3 lần, nếu vẫn hỏng thì bị loại kèm cảnh báo. Nếu bị loại nhiều, hãy dùng model lớn hơn.

### 3.3. Dùng API trả phí thay cho Ollama (không bắt buộc)

Code vẫn hỗ trợ API nếu nhóm muốn so sánh hoặc máy yếu. Đặt **một** trong các cấu hình sau vào `.env`. File này đã nằm trong `.gitignore`, **tuyệt đối không commit** API key.

```bash
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-...
```

```bash
LLM_PROVIDER=anthropic
LLM_MODEL=claude-haiku-5-5
ANTHROPIC_API_KEY=sk-ant-...
```

```bash
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
GEMINI_API_KEY=...
```

### 3.4. Số lần gọi LLM và cache

Mỗi lần gọi trả về cả 6 mức của một câu:

| Bước | Số lần gọi |
|---|---|
| GĐ1 làm hỏng câu (zero) | ~200 |
| GĐ2 dịch bằng LLM | ~`N_SENT` (1000) |
| GĐ2 làm hỏng câu (zero + few) | ~2 × `N_SENT` (2000) |

Mọi kết quả được **cache** trong `cache/*.jsonl` (cache tách riêng theo tên model), nên chạy lại notebook không phải gọi lại LLM. Muốn sinh lại từ đầu thì xoá file cache tương ứng.

> Dùng **cùng một LLM** cho cả 2 giai đoạn, và ghi rõ tên model (vd `ollama/qwen2.5:7b`) trong báo cáo.

---

## 4. Chạy thử không tốn tiền (DRY_RUN)

Nên làm bước này trước để chắc chắn môi trường chạy được. Mở notebook và đặt ở ô cấu hình:

| Biến | Ý nghĩa |
|---|---|
| `DRY_RUN = True` | Làm hỏng câu bằng **luật** thay cho LLM, không cần Ollama |
| `DEMO_MODE = True` *(chỉ GĐ2)* | **Giả lập** điểm người khi chưa có phiếu chấm |
| `METRICS = ["bleu", "chrf", "ter", "rouge"]` | Chỉ dùng metric nhẹ để chạy nhanh |

File kết quả của các lần chạy thử có hậu tố `_dryrun` / `_demo`. **Không dùng** những file này để báo cáo. Nhớ đặt lại `DRY_RUN = False` và `DEMO_MODE = False` khi chạy thật.

---

## 5. Giai đoạn 1 — WMT24

Mục tiêu: chạy trọn pipeline trên dữ liệu **có sẵn điểm người** để xác nhận code đúng.

```bash
jupyter lab 01_phase1_wmt24_validation.ipynb
```

### Ô cấu hình chính

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `LANG_PAIR` | `"en-de"` | Cặp ngôn ngữ WMT24: `en-de`, `en-es`, `ja-zh` |
| `N_SAMPLES` | `200` | Số câu lấy mẫu |
| `MAX_SRC_CHARS` | `600` | Bỏ các đoạn quá dài |
| `DRY_RUN` | `False` | Xem mục 4 |
| `METRICS` | 8 nhóm / 14 metric | Bỏ bớt nếu thiếu GPU |

### Chạy

Chọn **Run → Run All Cells**. Notebook lần lượt:

| Mục | Việc làm |
|---|---|
| 0 | `self_test()` |
| 1 | Tải WMT24 (`rl-bandits-lab/SEGALE-WMT24-Human-Eval`), lấy 200 câu phân tầng theo điểm MQM |
| 2 | 14 metric trên bản dịch thật → `r_hum` |
| 3 | LLM làm hỏng câu đích theo 6 mức (zero-shot) |
| 4 | 14 metric trên 1.200 câu tổng hợp → `r_syn` |
| 5 | MC, bootstrap CI95, biểu đồ |
| 6 | Checklist xác nhận + MC trên 7 metric đại diện |

### Kiểm tra kết quả GĐ1 có hợp lý không

Xem checklist ở mục 6 của notebook. Những điểm quan trọng:

- `r_hum`: COMET/BLEURT phải **cao hơn** nhóm BLEU/ROUGE, đúng xu hướng của WMT Metrics Shared Task.
- Bảng `identical_to_ref` ≈ 0 và `len_ratio` trong khoảng ~0.7–1.3, tức LLM có làm hỏng câu thật.
- Bảng `monotonic_decreasing`: đa số metric giảm dần theo mức hỏng.
- `r_syn` dương với mọi metric.

Các điểm này đạt thì mới chuyển sang GĐ2.

---

## 6. Giai đoạn 2 — PhoMT Việt → Anh

GĐ2 chạy notebook **2 lần**, xen giữa là bước **chấm điểm thủ công** và bước **viết ví dụ few-shot**.

```
Lần 1: mục 1–2  ──►  Chấm điểm bằng tool  ──►  Viết ví dụ few-shot  ──►  Lần 2: Run All
       (dịch)         (cả nhóm, độc lập)        (prompts/*.json)          (IAA, MC zero & few, so với GĐ1)
```

### Ô cấu hình chính

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DATASET` | `"mix"` | Nguồn câu: `"phomt"`, `"kaggle_envi"` hoặc `"mix"` (chia đều 2 nguồn) — xem bảng dưới |
| `KAGGLE_ENVI_DIR` | `None` | `None` = tự tải dataset Kaggle; hoặc thư mục chứa `en_sents`, `vi_sents` đã tải tay |
| `N_SENT` | `1000` | Số câu gốc cần chấm (`"mix"` → 500 PhoMT + 500 Kaggle) |
| `MIN_WORDS`, `MAX_WORDS` | `8`, `50` | Lọc độ dài câu nguồn |
| `SYSTEMS` | opus-mt, NLLB-600M, envit5, LLM | Hệ thống dịch. Trộn mạnh/yếu để điểm người có độ phân tán |
| `ANNOTATORS` | `None` | `None` = đọc mọi người có phiếu trong `annotations/` |
| `MIN_SCORED` | `1` | Bỏ người chấm có ít câu hơn số này |
| `DEMO_MODE`, `DRY_RUN` | `False` | Xem mục 4 |

### Nguồn dữ liệu (`DATASET`)

| Giá trị | Dataset | Đặc điểm |
|---|---|---|
| `"phomt"` | Tập test PhoMT (`ura-hcmut/PhoMT`, HuggingFace) | Câu dài, nhiều chủ đề (tin tức, TED, phụ đề…), viết hoa và dấu câu đầy đủ |
| `"kaggle_envi"` | [`hungnm/englishvietnamese-translation`](https://www.kaggle.com/datasets/hungnm/englishvietnamese-translation) (Kaggle) | ~254k cặp câu ngắn kiểu hội thoại (trung vị ~8 từ); phía tiếng Việt **phần lớn viết thường** và hay thiếu dấu câu cuối |
| `"mix"` | Chia đều 2 nguồn trên | Đa dạng độ dài và văn phong. Cột `dataset` ghi lại nguồn của từng câu |

- Dataset Kaggle được tải tự động qua API công khai của Kaggle, không cần tài khoản, rồi lưu vào `cache/kaggle/`. Nếu tải lỗi: tải tay file zip trên Kaggle, giải nén, rồi đặt `KAGGLE_ENVI_DIR` = thư mục chứa `en_sents` và `vi_sents`.
- Dịch theo hướng **Việt → Anh**: `vi_sents` là câu nguồn, `en_sents` là câu đích.
- **Chỉ đổi `DATASET` khi chưa ai bắt đầu chấm.** Các file `data/phase2_*` gắn với một dataset (ghi trong `data/phase2_meta.json`). Nếu `DATASET` khác dataset của các file đang có, notebook sẽ dừng ở mục 1 và nhắc bạn chuyển hoặc xoá các file `data/phase2_*` trước.

### Bước 1: Lấy mẫu và dịch (notebook lần 1, mục 1–2)

```bash
jupyter lab 02_phase2_phomt_vi_en.ipynb
```

Chạy **từ đầu tới hết mục 2**. Kết quả:

- `data/phase2_sample.csv`: `N_SENT` cặp câu đã lấy mẫu (cột `dataset` cho biết nguồn).
- `data/phase2_meta.json`: dataset đang dùng.
- `data/phase2_translations.csv`: bản dịch của mọi hệ thống.
- `data/phase2_items.csv`: **mỗi câu được gán 1 hệ thống**. Đây là danh sách câu sẽ chấm.

> ⚠ Từ đây trở đi **không xoá** `data/phase2_items.csv`. Phiếu chấm được ghép với bản dịch qua `item_id`. Tạo lại file này thì điểm sẽ bị ghép sai câu. Các file `data/phase2_*.csv` đã có sẽ được notebook tái sử dụng khi chạy lại.

Hệ thống dịch nào lỗi (vd thiếu bộ nhớ) sẽ bị bỏ qua kèm thông báo. Notebook dùng các hệ thống còn lại.

### Bước 2: Chấm điểm bằng tool (cả nhóm)

Ở thư mục gốc:

```bash
python annotation_tool/server.py
```

Mở trình duyệt `http://127.0.0.1:8765`. Mỗi thành viên nhập **tên riêng** (chữ không dấu, số, `_`, `-`) rồi chấm **độc lập** trên thang 0–100. Màn hình có câu nguồn, câu đích tham khảo và bản dịch.

Muốn cả nhóm vào chấm qua mạng LAN thì chạy lệnh dưới và các thành viên mở `http://<IP-máy-này>:8765`:

```bash
python annotation_tool/server.py --host 0.0.0.0
```

Quy tắc chấm tóm tắt:

| Điểm | Mô tả |
|---|---|
| 0 | Vô nghĩa / sai hoàn toàn |
| 33 | Lỗi nghĩa nghiêm trọng hoặc thiếu ý lớn |
| 66 | Đa số ý đúng, lỗi nhỏ |
| 100 | Hoàn hảo |

- Chấm theo **nghĩa của câu nguồn**. Câu đích chỉ để tham khảo.
- Câu đích sai thì ghi `REF_SAI` vào ghi chú.

Điểm được lưu ngay sau mỗi lần bấm Lưu, vào `annotations/phase2_<tên>.csv`. Hướng dẫn đầy đủ cho người chấm (phím tắt, chấm trên máy riêng, xử lý sự cố): [annotation_tool/README.md](annotation_tool/README.md).

Cần **ít nhất 2 người chấm**. Trong lúc chấm, có thể chạy ô *xem tiến độ* ở mục 3 của notebook để theo dõi.

### Bước 3: Viết ví dụ few-shot

File [prompts/fewshot_vi_en.json](prompts/fewshot_vi_en.json) là **kho ví dụ**: hiện có 77 ví dụ phủ đủ 6 mức (20 câu tự đặt + 57 câu nhóm viết từ bộ mẫu), và 2 mục `TODO` để trống. Muốn thêm ví dụ, thay chữ `TODO` trong các mục đó bằng nội dung thật, hoặc chép thêm mục mới theo cùng dạng:

```json
{
  "src": "câu nguồn tiếng Việt",
  "ref": "bản dịch tiếng Anh đúng",
  "levels": { "0": "câu viết lại không lỗi", "3": "câu có 1 lỗi nghĩa lớn", "5": "câu sai gần hết" }
}
```

- Mỗi ví dụ chỉ cần các mức bạn muốn minh hoạ (0–5), không bắt buộc đủ 6 mức.
- Nên dùng câu **ngoài** tập đánh giá (`data/phase2_items.csv`). Ví dụ nào trùng câu đang đánh giá sẽ tự bị bỏ khỏi kho khi chạy (notebook in ra số ví dụ bị bỏ).
- Trường bắt đầu bằng `_` (vd `_nguon`, `_item_id`) chỉ là ghi chú, code bỏ qua.
- **Mỗi câu chỉ nhận 8 ví dụ** (`FEWSHOT_K` ở mục 6), chọn cố định từ kho theo `SEED` và chính câu đó, ưu tiên phủ đủ 6 mức. Đưa cả kho vào mọi prompt (~11.600 token) sẽ vượt ngữ cảnh 4096 token của qwen2.5:7b trên Ollama và bị cắt âm thầm.
- Mục nào còn chữ `TODO` (ở `src`/`ref`, hoặc ở mọi mức) sẽ bị **bỏ qua** kèm thông báo. Mức nào còn `TODO` thì chỉ mức đó bị bỏ, các mức đã viết vẫn được dùng. Notebook vẫn chạy bình thường với các ví dụ đã viết xong.

Hai chế độ làm hỏng câu:

| Chế độ | Prompt |
|---|---|
| `zero` | Định nghĩa 6 mức + câu cần làm hỏng (giống GĐ1) |
| `few` | Giống hệt `zero` + 8 câu mẫu chọn từ file JSON |

Chưa muốn chạy few-shot thì đặt `CORRUPT_MODES = ["zero"]` ở mục 6 của notebook.

### Bước 4: Chạy lại toàn bộ (notebook lần 2)

Khi mọi người đã chấm xong, chọn **Run → Run All Cells**:

| Mục | Việc làm |
|---|---|
| 4 | Đọc phiếu trong `annotations/` → IAA (Krippendorff α, ICC, Spearman từng cặp), liệt kê câu `REF_SAI` (đặt `EXCLUDE_REF_BAD = True` để loại), gộp điểm người (z-score theo từng người) |
| 5 | 14 metric trên bản dịch thật → `r_hum` |
| 6 | In prompt zero/few để kiểm tra → LLM làm hỏng câu theo **cả 2 chế độ** |
| 7 | `r_syn_zero`, `r_syn_few`, MC của từng chế độ, **bootstrap cặp** cho hiệu số MC (few − zero) |
| 8 | Độ vững: MC tính riêng theo từng người chấm và trên 7 metric đại diện |
| 9 | So sánh với GĐ1: GĐ1 (zero) · GĐ2 (zero) · GĐ2 (few) |

Đọc IAA:

| Chỉ số | Mức đánh giá |
|---|---|
| Krippendorff α | ≥ 0.8 tốt · 0.667–0.8 chấp nhận được · < 0.667 nên họp thống nhất lại hướng dẫn và chấm lại các câu lệch nhiều (notebook có liệt kê) |
| ICC | < 0.5 kém · 0.5–0.75 trung bình · 0.75–0.9 tốt |

Few-shot chỉ được coi là **khác biệt thực sự** so với zero-shot khi CI95 của hiệu số MC (few − zero) **không chứa 0**.

---

## 7. Kết quả được lưu ở đâu

| File | Nội dung |
|---|---|
| `results/phase1_correlations_en-de.csv` | `r_hum`, `r_syn`, thứ hạng của từng metric (GĐ1) |
| `results/phase1_mc_en-de.json` / `.png` | MC, CI95, biểu đồ (GĐ1) |
| `data/phase2_synthetic_{zero,few}.csv` | Câu hỏng 6 mức (mỗi câu 6 dòng). **Ghi lại sau mỗi 100 câu** (`SAVE_EVERY` ở mục 6) và khi xong |
| `data/phase2_synthetic_{zero,few}_wide.csv` | Như trên nhưng mỗi câu một dòng, cột `level_0`…`level_5` (mở bằng Excel) |
| `results/phase2_iaa.json` | Chỉ số đồng thuận giữa người chấm |
| `results/phase2_correlations.csv` | `r_hum`, `r_syn_zero`, `r_syn_few` của từng metric |
| `results/phase2_mc.json` / `.png` | MC từng chế độ, LLM đã dùng, số người chấm, số ví dụ few-shot |
| `results/phase2_mc_ci.csv` | CI95 của MC zero, few và hiệu số |
| `results/phase1_vs_phase2.png` | Biểu đồ so sánh 2 giai đoạn |
| `results/*_metrics_*.csv` | Điểm từng metric cho từng câu (để phân tích thêm) |
| `data/*_synthetic_*.csv` | Toàn bộ câu bị làm hỏng theo từng mức và chế độ |
| `annotations/phase2_<tên>.csv` | Phiếu chấm của từng người |

**Notebook 03** ghi mọi thứ vào `results/evaluate_metric/` (chạy khoảng 10–20 giây, chỉ đọc các file ở trên):

| File | Nội dung |
|---|---|
| `mc_overview.csv` / `.png` | MC, p, CI95, Kendall, MC trên 7 metric đại diện — mỗi dòng một lần chạy (GĐ × LLM × zero/few) |
| `ranking_all_runs.csv` | `r_hum`, `r_syn` và **nhóm ý nghĩa** của từng metric qua mọi lần chạy |
| `rank_shift_all_runs.csv` | Độ lệch hạng (người − dữ liệu ảo) của từng metric qua mọi lần chạy |
| `level_accuracy_all_runs.csv` | Tỉ lệ phân biệt đúng giữa các mức liền nhau, mọi lần chạy |
| `summary.json` | Tóm tắt kết luận chính của từng lần chạy, dùng khi viết báo cáo |
| `<lần chạy>/metric_ci.csv` / `.png` | Bước 1: r_hum, r_syn kèm CI95, hạng và CI của hạng, nhóm ý nghĩa |
| `<lần chạy>/pairwise_{hum,syn}.csv` | Bước 1: kiểm định từng cặp metric (hiệu số, CI, p bootstrap, p Holm) |
| `<lần chạy>/rank_shift.csv` / `.png` | Bước 2: metric nào bị dữ liệu ảo xếp cao/thấp hơn người, MC khi bỏ từng metric |
| `<lần chạy>/level_discrimination.csv` / `.png` | Bước 3: độ nhạy theo cặp mức (0>1, 1>2, …), tỉ lệ hoà |
| `<lần chạy>/level_means.csv` | Điểm trung bình của từng metric theo mức 0–5 |
| `flag_rates_all.csv` | Mục 5: tỉ lệ **chấm gắt oan** và **bỏ lọt lỗi** của từng metric, trên dữ liệu thật và dữ liệu ảo |
| `<giai đoạn>_real/flag_rates.csv` | Mục 5a (dữ liệu thật): tỉ lệ lệch, kèm số câu mà gần như mọi metric cùng lệch (do người chấm/tham chiếu) |
| `<giai đoạn>_real/lift_{gắt_oan,bỏ_lọt}.csv` / `.png` | Đặc trưng câu nào làm metric dễ lệch hơn (lift, p Fisher, q BH); GĐ1 có thêm dạng lỗi MQM thật |
| `<giai đoạn>_real/weakness_profile.csv` | Hồ sơ điểm yếu: với mỗi metric, các đặc trưng làm nó gắt oan / bỏ lọt có ý nghĩa |
| `<giai đoạn>_real/examples.csv`, `consensus_*.csv` | Ví dụ câu bị lệch của từng metric; các câu mọi metric cùng lệch |
| `<lần chạy>/syn_miss_rate_by_error_type.csv` | Mục 5b (dữ liệu ảo): % phiên bản có lỗi bị metric bỏ lọt, theo **dạng lỗi** (con số, phủ định, tên riêng, thiếu/thêm ý…) |
| `<lần chạy>/syn_lift_*.csv` / `.png`, `syn_weakness_profile.csv`, `syn_flag_rates.csv` | Như mục 5a nhưng trên dữ liệu ảo |

Muốn so sánh nhiều LLM: trước khi chạy lại 01/02 với LLM khác, chuyển kết quả cũ vào `results/backup/<tên>/results/` (GĐ1 thêm `data/phase1_wmt24_*_sample.csv` vào `results/backup/<tên>/data/`). Notebook 03 tự tìm mọi thư mục trong `results/backup/`.

---

## 8. Sửa code / tuỳ chỉnh

- **Công thức, prompt, metric**: sửa trong [mc_pipeline.py](mc_pipeline.py). Sau đó **Restart Kernel** rồi chạy lại cả 2 notebook, để 2 giai đoạn luôn dùng cùng một bộ code.
  - Định nghĩa 6 mức hỏng: `LEVEL_SPECS`.
  - Sửa prompt thì nên tăng `CORRUPT_PROMPT_VERSION` để cache cũ không bị dùng nhầm.
  - Thêm metric: viết hàm `metric_xxx(hyps, refs, **kw)` trả về `{"Tên": [điểm...]}`, thêm vào `METRIC_FUNCS` và `METRIC_FAMILY`.
- **Nội dung notebook**: notebook được sinh từ [tools/build_notebooks.py](tools/build_notebooks.py). Có 2 cách:
  - Sửa thẳng trong Jupyter (đơn giản nhất). Khi đó **đừng** chạy lại script build, vì nó sẽ ghi đè thay đổi của bạn.
  - Hoặc sửa script rồi chạy `python tools/build_notebooks.py` để sinh lại cả 3 notebook (**ghi đè**, mất kết quả đang hiển thị), hoặc `python tools/build_notebooks.py 03` để chỉ sinh một notebook.
- **Model thay thế cho máy yếu**: trong `METRIC_KW`, đổi `bertscore_model` thành `"bert-base-multilingual-cased"` (GĐ1) hoặc `"roberta-base"` (GĐ2), và giảm `batch_size` xuống 8.

---

## 9. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `✗ comet / bertscore / bleurt BỎ QUA (...)` | Thiếu thư viện hoặc model. Xem thông báo lỗi đi kèm, cài lại theo mục 2. Notebook vẫn chạy với các metric còn lại, nhưng báo cáo cần đủ 14 metric |
| `CUDA out of memory` | Giảm `batch_size` trong `METRIC_KW` (16 → 8 → 4), hoặc dùng model nhỏ hơn (mục 8). Restart kernel để giải phóng GPU |
| `torch.cuda.is_available()` trả về `False` dù máy có GPU | Cài lại torch đúng phiên bản CUDA của máy (mục 2.2) |
| `Không kết nối được Ollama` | Chạy `ollama serve` (hoặc mở ứng dụng Ollama), rồi chạy lại ô |
| `Ollama chưa có model '...'` | `ollama pull <tên model>` |
| `RuntimeError: LLM call failed` / `Tất cả câu đều làm hỏng thất bại` | Ollama: kiểm tra `ollama list`, xem log `ollama serve`. API: kiểm tra `.env` (provider, tên model, API key, hạn mức) |
| `LLM không trả về JSON hợp lệ` cho vài câu | Các câu đó bị loại kèm cảnh báo. Nhiều câu bị như vậy thì nên dùng LLM mạnh hơn |
| `hf_hub_download lỗi (...)` | Notebook tự chuyển sang tải qua HTTP. Nếu vẫn lỗi thì kiểm tra mạng |
| `Chưa đủ ≥2 người chấm` | Chấm bằng tool (mục 6, bước 2) hoặc bật `DEMO_MODE` để thử code |
| `chưa có ví dụ nào viết xong` | Mọi ví dụ trong `prompts/fewshot_vi_en.json` đều còn `TODO`: điền ít nhất 1 ví dụ, hoặc đặt `CORRUPT_MODES = ["zero"]` |
| `Chưa có kết quả GĐ1` ở mục 9 notebook 02 | Chạy notebook 01 với cùng giá trị `DRY_RUN` |
| `Address already in use` khi mở tool | Tool đang chạy ở terminal khác, hoặc dùng `--port 9000` |
| METEOR báo thiếu `wordnet` | `python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"` |

---

## 10. Checklist trước khi viết báo cáo

- [ ] `mp.self_test()` pass.
- [ ] Cả 2 notebook chạy với `DRY_RUN = False`, `DEMO_MODE = False`, đủ 14 metric.
- [ ] GĐ1 đạt các kiểm tra ở mục 5.
- [ ] GĐ2: ≥ 2 người chấm, chấm đủ mọi câu, đã báo cáo Krippendorff α và ICC.
- [ ] Đã quyết định có loại các câu `REF_SAI` không (`EXCLUDE_REF_BAD`).
- [ ] Ghi lại: tên LLM (vd `ollama/qwen2.5:7b`), các hệ thống dịch, số câu, số người chấm, số ví dụ few-shot (đính kèm `prompts/fewshot_vi_en.json` trong phụ lục).
- [ ] Báo cáo MC bằng Spearman + Kendall + CI95 cho GĐ1 (zero), GĐ2 (zero) và GĐ2 (few), kèm CI của hiệu số few − zero.
- [ ] Chạy `03_metric_analysis.ipynb`: xếp hạng metric theo **nhóm ý nghĩa**, metric bị dữ liệu ảo xếp lệch, độ nhạy theo mức, đặc trưng câu/dạng lỗi khiến metric chấm gắt oan hoặc bỏ lọt lỗi.
- [ ] Nêu giới hạn:
  - MC chỉ tính trên 14 điểm (14 metric), nên CI rộng.
  - Điểm người GĐ1 là MQM chuyên gia, GĐ2 là DA 0–100 do nhóm tự chấm, nên so sánh giữa 2 giai đoạn chỉ xét xu hướng.

---

## 11. Pipeline hoạt động chi tiết từng bước

Phần này giải thích **bên trong** mỗi bước làm gì, dùng hàm nào trong `mc_pipeline.py` (gọi tắt là `mp`), và đầu vào/đầu ra là gì. Các bước A–F dùng chung cho cả 2 giai đoạn; G–K chỉ có ở Giai đoạn 2.

```
GĐ1:  A. Lấy mẫu WMT24 ─────────────────────────────────────────────┐
GĐ2:  G. Lấy mẫu PhoMT → H. Dịch → I. Chấm bằng tool → J. IAA, gộp điểm ┤
                                                                     ▼
      B. Metric trên (MT, Ref) → C. r_hum
      D. LLM làm hỏng Ref (6 mức) → E. Metric trên (bản hỏng, Ref) → F. r_syn
                                                                     ▼
                         K/F. MC = Spearman(r_hum, r_syn) + bootstrap CI95
```

### Bước A — Lấy mẫu dữ liệu WMT24 (GĐ1, notebook 01 mục 1)

1. Tải file `wmt24/<cặp ngôn ngữ>.parquet` từ dataset `rl-bandits-lab/SEGALE-WMT24-Human-Eval` qua `mp.hf_dataset_file()`. Nếu thư viện `huggingface_hub` lỗi thì tải trực tiếp qua HTTP.
2. Lọc dữ liệu:
   - bỏ dòng `canary` (dòng đánh dấu, không phải câu thật);
   - bỏ các "hệ thống" có tên bắt đầu bằng `ref`, vì đó chính là bản tham chiếu;
   - bỏ dòng trống, bỏ đoạn có câu nguồn dài hơn `MAX_SRC_CHARS`.
3. Đổi tên cột: `tgt` → `mt` (bản dịch của hệ thống), `score_abs` → `human`. `score_abs` = −(tổng điểm phạt MQM), nên **càng cao càng tốt**. Bản dịch không lỗi có điểm 0, bản dịch nhiều lỗi có điểm âm.
4. **Mỗi câu nguồn chỉ giữ 1 hệ thống**, chọn ngẫu nhiên. Lý do: bước D làm hỏng câu đích, nếu một câu xuất hiện nhiều lần thì sẽ bị làm hỏng trùng lặp.
5. **Lấy mẫu phân tầng**: chia các câu thành 5 nhóm theo điểm MQM (từ tệ đến tốt), lấy 40 câu mỗi nhóm, thiếu thì bù ngẫu nhiên → 200 câu. Điểm MQM dồn rất nhiều ở 0 (không lỗi). Lấy ngẫu nhiên thuần thì gần như toàn câu tốt, và Spearman với điểm người sẽ không đo được gì.
6. Lưu `data/phase1_wmt24_<cặp>_sample.csv`.

### Bước B — Tính 14 metric trên (MT, Ref)

Hàm `mp.compute_metrics(hyps, refs, srcs, metrics=..., **METRIC_KW)` chạy lần lượt từng nhóm metric, **mỗi câu một điểm**. Kết quả là bảng `M_real`: 200 dòng (câu) × 14 cột (metric).

| Metric | So sánh | Cách tính |
|---|---|---|
| BLEU | MT ↔ Ref | Độ trùng n-gram (1–4) ở mức câu, `sacrebleu` với `effective_order` (tránh điểm 0 cho câu ngắn) |
| chrF / chrF++ | MT ↔ Ref | F-score trên n-gram **ký tự**; chrF++ cộng thêm n-gram từ (1–2) |
| −TER | MT ↔ Ref | Số phép sửa (thêm/xoá/thay/dịch chuyển) để biến MT thành Ref. **Đổi dấu** để mọi metric đều "cao = tốt" |
| ROUGE-1/2/4/L | MT ↔ Ref | F-measure trùng unigram / bigram / 4-gram / chuỗi con chung dài nhất (ROUGE-4 có trong bài báo gốc). Dùng tokenizer Unicode riêng, vì tokenizer gốc của `rouge_score` xoá chữ có dấu (ä, ö, chữ Việt…) |
| METEOR | MT ↔ Ref | Khớp từ có tính cả gốc từ và từ đồng nghĩa (WordNet, chỉ đầy đủ cho tiếng Anh), có phạt sai thứ tự |
| BERTScore P/R/F1 | MT ↔ Ref | Ghép từng token của MT với token giống nhất của Ref theo độ tương đồng cosine của embedding (`xlm-roberta-large` cho tiếng Đức, `roberta-large` cho tiếng Anh) |
| COMET | Src + MT + Ref | Model `Unbabel/wmt22-comet-da`, được huấn luyện để dự đoán điểm người chấm |
| BLEURT | MT ↔ Ref | Model `BLEURT-20-D12` (đa ngôn ngữ), được huấn luyện để dự đoán điểm người chấm |

Nếu một metric lỗi (thiếu thư viện, hết bộ nhớ…), hàm in `✗ ... BỎ QUA` và chạy tiếp với các metric còn lại. Danh sách metric thực sự có điểm được lưu trong `METRIC_COLS`, và mọi bước sau chỉ dùng các metric này.

### Bước C — Tính `r_hum` (tương quan với người chấm)

Hàm `mp.human_correlation(M_real, human)`: với **mỗi metric**, tính Spearman giữa cột điểm metric (200 giá trị) và cột điểm người (200 giá trị).

- Spearman đo **thứ hạng có khớp nhau không**: câu người chấm cao thì metric có chấm cao không. Nó không quan tâm thang điểm, nên so được BLEU (0–100) với MQM (âm) hay COMET (0–1).
- Kết quả: 14 giá trị `r_hum`, mỗi metric một giá trị, kèm p-value. Đây là **vector thứ nhất**.

### Bước D — LLM làm hỏng câu đích theo 6 mức

Lớp `mp.LLMCorruptor`, hàm `corrupt(srcs, refs)`.

**1. Dựng prompt** cho mỗi câu (`mp._corrupt_user_prompt`), gồm:
- định nghĩa 6 mức (`mp.LEVEL_SPECS`):

  | Mức | Định nghĩa |
  |---|---|
  | 0 | Viết lại trôi chảy, **giữ 100% nghĩa** (không phải chép y nguyên, để mức 0 không mặc nhiên được điểm tuyệt đối) |
  | 1 | Đúng 1 lỗi rất nhỏ (dấu câu, từ hơi gượng) |
  | 2 | 2–3 lỗi nhỏ, nghĩa vẫn hiểu được |
  | 3 | 1 lỗi nghĩa rõ ràng (sai từ khoá, sai số/ngày/tên, thiếu cụm quan trọng) |
  | 4 | Nhiều lỗi lớn, người đọc hiểu sai đáng kể |
  | 5 | Sai gần hết, chỉ còn chủ đề chung |

- *(chỉ chế độ few-shot)* `FEWSHOT_K` (= 8) câu mẫu chọn từ `prompts/fewshot_vi_en.json` cho riêng câu này (`mp.select_fewshot`);
- câu nguồn và câu đích cần làm hỏng;
- yêu cầu trả về **JSON** dạng `{"0": "...", "1": "...", ..., "5": "..."}` viết bằng ngôn ngữ đích.

**2. Gọi LLM 1 lần/câu**: một lần gọi trả về cả 6 mức, để LLM tự giữ cho mức sau tệ hơn mức trước. Nhiều câu được gọi song song (`max_workers`). Lỗi mạng thì thử lại tối đa 5 lần, chờ lâu dần.

**3. Đọc kết quả** (`mp._parse_levels`): tìm khối `{...}` trong câu trả lời, đọc JSON, kiểm tra đủ 6 khoá 0–5 và không khoá nào rỗng. Sai định dạng thì gọi lại, tối đa 3 lần. Vẫn sai thì **loại câu đó** kèm cảnh báo. Nếu mọi câu đều thất bại thì báo lỗi và dừng.

**4. Cache**: mỗi kết quả được ghi vào `cache/corrupt_*.jsonl`. Khoá cache là mã băm của phiên bản prompt, provider, model, cặp ngôn ngữ, chế độ zero/few, nội dung các ví dụ few-shot dùng cho câu đó, câu nguồn và câu đích. Chạy lại thì đọc từ cache, không gọi LLM. Đổi bất kỳ thứ nào trong khoá thì tự sinh lại.

**5. Đầu ra**: bảng dạng dài `item_id, level, src, ref, hyp`. Với 200 câu thì có 200 × 6 = 1.200 dòng. `item_id` là số thứ tự của câu trong bảng mẫu, dùng để ghép với điểm người ở bước bootstrap.

**6. Kiểm tra nhanh** (ô ngay sau trong notebook):
- `identical_to_ref`: tỉ lệ bản hỏng giống hệt câu đích, phải ≈ 0;
- `len_ratio`: độ dài bản hỏng / câu đích, phải quanh 1.

> Với Ollama, sau bước này notebook gọi `mp.ollama_unload()` để Ollama nhả bộ nhớ GPU cho bước E.

`DRY_RUN = True` dùng `mp.RuleCorruptor` thay cho LLM: mức k áp dụng nhiều phép biến đổi ngẫu nhiên hơn (xoá, đảo, thay từ, đổi số, lặp từ). Cách này chỉ để thử code.

### Bước E — Tính metric trên dữ liệu tổng hợp

Gọi lại đúng `mp.compute_metrics()` của bước B, với `hyps` = 1.200 bản hỏng, `refs` = câu đích **gốc**, `srcs` = câu nguồn. Kết quả `syn_scored`: 1.200 dòng × 14 metric, kèm `item_id` và `level`.

Kiểm tra `mp.level_monotonicity()`: lấy điểm trung bình của mỗi metric theo từng mức, rồi xem có **giảm dần** từ mức 0 đến mức 5 không (cột `monotonic_decreasing`). `mp.plot_levels()` vẽ các đường này (đã chuẩn hoá 0–1 cho từng metric).

### Bước F — Tính `r_syn` và MC

**`r_syn`** (hàm `mp.synthetic_correlation`), với mỗi metric:

1. Xét từng câu: lấy 6 điểm metric của 6 bản hỏng, tính Spearman với chất lượng `−mức` = (0, −1, −2, −3, −4, −5).
2. **`r_syn`** = trung bình Spearman của mọi câu. Đây là biến thể chính, vì nó so các bản của **cùng một câu** với nhau, không bị ảnh hưởng bởi câu khó hay dễ.
3. **`r_syn_pooled`** = gộp cả 1.200 dòng rồi tính một Spearman duy nhất. Biến thể này chỉ để tham khảo.

Ví dụ một câu, metric chrF:

| Mức | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| chrF | 81 | 78 | 70 | 72 | 51 | 30 |

Thứ hạng gần đúng, chỉ đảo ở mức 2 và 3, nên Spearman ≈ 0.94. Một metric tốt có `r_syn` gần 1.

**MC** (hàm `mp.meta_correlation(r_hum, r_syn)`): đặt 2 vector cạnh nhau, mỗi metric là một cặp, rồi tính Spearman (kèm Pearson và Kendall) **trên 14 metric**. Ví dụ rút gọn với 4 metric:

| Metric | r_hum | hạng | r_syn | hạng |
|---|---|---|---|---|
| COMET | 0.45 | 1 | 0.95 | 1 |
| BLEURT | 0.42 | 2 | 0.93 | 2 |
| chrF | 0.30 | 3 | 0.88 | 3 |
| BLEU | 0.22 | 4 | 0.80 | 4 |

Hai cột hạng trùng nhau hoàn toàn nên MC = 1: dữ liệu tổng hợp xếp hạng metric giống hệt người chấm. Lưu ý **MC so thứ hạng**, không so độ lớn. `r_syn` thường cao hơn `r_hum` nhiều, điều đó không ảnh hưởng gì.

**Bootstrap CI95** (`mp.bootstrap_mc`; GĐ2 dùng `mp.bootstrap_mc_multi`).
Trước vòng lặp, tính sẵn một lần Spearman(metric, −mức) trong từng câu gốc (bảng số câu × số metric). Rồi lặp 1.000 lần:
1. Rút ngẫu nhiên có hoàn lại 200 câu (GĐ2: 500 câu). **Cùng các câu đó** được dùng cho cả `r_hum` và `r_syn` (một mẫu chung).
2. `r_hum`: tính lại Spearman giữa metric và điểm người trên các câu vừa rút.
3. `r_syn`: lấy trung bình các giá trị đã tính sẵn của các câu vừa rút (cho kết quả giống hệt việc tính lại từ đầu, vì tương quan trong một câu không phụ thuộc câu nào khác được rút).
4. Tính lại MC.

Bước này **không** tính lại metric, chỉ tính lại tương quan nên chạy trong vài giây. CI95 là khoảng từ phân vị 2.5% đến 97.5% của 1.000 giá trị MC. Ở GĐ2, mỗi vòng dùng **cùng một mẫu** cho cả zero và few, nên hiệu số MC (few − zero) được so trên cùng dữ liệu. `P(diff>0)` là tỉ lệ số vòng mà few-shot cho MC cao hơn.

**Lưu kết quả**: `results/*_correlations*.csv`, `*_mc*.json`, `*_mc*.png` (xem mục 7).

### Bước G — Lấy mẫu câu song ngữ (GĐ2, notebook 02 mục 1)

1. **Kiểm tra dataset**: đọc `data/phase2_meta.json`. Nếu chỉ có file kiểu cũ thì coi là `phomt`. Nếu khác `DATASET` thì dừng và báo lỗi, để tránh trộn bản dịch hoặc phiếu chấm của 2 bộ câu khác nhau.
2. **Đọc dữ liệu** (`mp.sample_parallel` → `mp.load_phomt_test` / `mp.load_kaggle_envi`):
   - PhoMT: tải `PhoMT_test.csv` (cột `en`, `vi`);
   - Kaggle: tải `archive.zip` qua `https://www.kaggle.com/api/v1/datasets/download/hungnm/englishvietnamese-translation`, chỉ giải nén 2 file `en_sents` và `vi_sents`, rồi ghép theo số dòng (kiểm tra 2 file có cùng số dòng). Bỏ cặp rỗng và cặp trùng;
   - cả hai được đưa về cột `src` (tiếng Việt) và `ref` (tiếng Anh).
3. Với mỗi nguồn: giữ câu nguồn có `MIN_WORDS`–`MAX_WORDS` từ, bỏ câu nguồn trùng, lấy ngẫu nhiên theo `SEED` (mặc định 42: cùng `SEED`, `DATASET`, `N_SENT` thì mọi máy ra đúng cùng bộ câu). `"mix"` chia `N_SENT` đều cho 2 nguồn rồi xáo trộn.
4. Đánh `item_id` 0…N−1, thêm cột `dataset`, lưu `data/phase2_sample.csv` và `data/phase2_meta.json`. File đã có thì dùng lại, không lấy mẫu lại.

### Bước H — Dịch và gán hệ thống (notebook 02 mục 2)

1. Với mỗi hệ thống trong `SYSTEMS`, dịch **cả** N câu:
   - model HuggingFace (`mp.translate_hf`): opus-mt, NLLB (`vie_Latn → eng_Latn`), envit5 (thêm tiền tố `vi: ` khi đưa vào và bỏ `en: ` ở đầu ra); beam search 4;
   - LLM (`mp.translate_llm`): prompt "Translate the following Vietnamese text into English", có cache.

   Hệ thống nào lỗi thì bỏ qua. Bản dịch lưu dần vào `data/phase2_translations.csv`, nên chạy lại chỉ dịch phần còn thiếu.
2. **Gán mỗi câu đúng 1 hệ thống**: lặp danh sách hệ thống cho đủ N câu rồi xáo trộn, nên số câu mỗi hệ thống gần bằng nhau. Bản dịch của hệ thống được gán trở thành `mt`. Trộn hệ thống mạnh và yếu giúp điểm người trải rộng, nhờ đó Spearman ở bước C mới có ý nghĩa.
3. Lưu `data/phase2_items.csv` (`item_id, src, ref, mt, system`). Đây là đầu vào của tool chấm điểm. File đã có thì dùng lại để giữ khớp với phiếu chấm.

### Bước I — Chấm điểm bằng tool (`annotation_tool/server.py`)

1. Server đọc `data/phase2_items.csv` khi khởi động.
2. Người chấm nhập tên → trình duyệt gọi `GET /api/session?annotator=<tên>`. Server trả về danh sách câu theo **thứ tự xáo riêng cho người đó** (seed = mã băm của tên, nên lần sau mở lại vẫn cùng thứ tự). Tên hệ thống không được gửi về trình duyệt. Lần đầu, server tạo file `annotations/phase2_<tên>.csv` với cột điểm để trống.
3. Mỗi lần bấm Lưu → `POST /api/score` gửi `{item_id, score, comment}`. Server kiểm tra điểm trong 0–100, rồi:
   - ghi lại **toàn bộ** file CSV của người đó: ghi ra file tạm rồi đổi tên, nên file không bao giờ bị hỏng giữa chừng;
   - nối thêm 1 dòng vào `annotations/log_<tên>.jsonl`.

   Một khoá (lock) đảm bảo 2 yêu cầu ghi cùng lúc không đè lên nhau.
4. `GET /api/progress` đếm số câu đã có điểm trong mỗi file, để hiển thị tiến độ.

### Bước J — Đọc phiếu, tính IAA và gộp điểm người (notebook 02 mục 4)

1. **Đọc phiếu** (`mp.load_annotations`): đọc mọi file `annotations/phase2_*.csv`, tự nhận dấu `,` hoặc `;` và dấu phẩy thập phân. Báo lỗi nếu có điểm ngoài 0–100, hoặc nếu câu đã chấm có `source_vi` khác câu nguồn hiện tại (phiếu chấm trên file `phase2_items.csv` cũ, điểm sẽ bị ghép nhầm câu). Bỏ người chấm có ít hơn `MIN_SCORED` câu. Kết quả là bảng `wide`: dòng = câu, cột = người chấm, ô trống = chưa chấm. Hàm trả thêm bảng ghi chú.
2. **Câu `REF_SAI`**: liệt kê các câu có ghi chú chứa `REF_SAI`. Nếu `EXCLUDE_REF_BAD = True` thì bỏ các câu đó khỏi mọi bước sau.
3. **IAA** (`mp.inter_annotator_agreement`):
   - **Krippendorff α (thang interval)**: so độ lệch điểm giữa các người chấm *trên cùng một câu* với độ lệch giữa *mọi cặp điểm bất kỳ*. α = 1 là đồng thuận tuyệt đối, α = 0 là như chấm ngẫu nhiên. Tính được cả khi có ô trống.
   - **ICC(2,1)** và **ICC(2,k)**: phân tích phương sai 2 chiều (câu × người chấm), chỉ dùng các câu được mọi người chấm. ICC(2,1) là độ tin cậy của *một* người chấm, ICC(2,k) là độ tin cậy của *điểm trung bình* k người.
   - **Spearman từng cặp** người chấm.
   - Bảng "câu bất đồng nhiều nhất" (độ lệch chuẩn của điểm z lớn nhất) để nhóm thảo luận.
4. **Gộp điểm** (`mp.aggregate_human_scores`):
   - với mỗi người chấm, đổi điểm sang **z-score**: z = (điểm − trung bình của người đó) / độ lệch chuẩn của người đó. Cách này loại bỏ thói quen chấm "rộng tay" hay "khắt khe" của từng người, giống cách WMT làm;
   - `human_z` = trung bình z của các người chấm câu đó. Đây là điểm người dùng cho bước C ở GĐ2 (`HUMAN_COL = "human_z"`). `human_raw` = trung bình điểm gốc, chỉ để tham khảo.

Nếu chưa có đủ 2 người chấm và `DEMO_MODE = True`, notebook **giả lập** 3 người chấm bằng chrF + nhiễu ngẫu nhiên, và gắn hậu tố `_demo` vào file kết quả.

### Bước K — Zero-shot vs few-shot và các kiểm tra độ vững (notebook 02 mục 6–9)

1. **Mục 6**: đọc ví dụ few-shot (`mp.load_fewshot_examples`), bỏ qua các mục còn `TODO`, kiểm tra mức nằm trong 0–5. In prompt thực tế của từng chế độ để kiểm tra. Bỏ ví dụ trùng câu đánh giá khỏi kho. Chạy bước D **hai lần**, một lần `mode="zero"` và một lần `mode="few"` (mỗi câu 8 ví dụ).
2. **Mục 7**: chạy bước E–F cho từng chế độ → các cột `r_syn_zero`, `r_syn_few`, MC của từng chế độ, và CI95 của hiệu số MC.
3. **Mục 8, độ vững**:
   - tính lại MC dùng điểm của **từng người chấm riêng lẻ** thay cho `human_z`. Nếu MC chỉ cao với một người thì kết luận phụ thuộc vào người chấm;
   - tính lại MC chỉ trên 7 metric đại diện (BLEU, ROUGE-L, chrF, METEOR, BERTScore-F1, COMET, BLEURT), vì các metric cùng họ (ROUGE-1/2/4/L, BERTScore P/R/F1) gần như trùng nhau và có thể làm MC cao giả.
4. **Mục 9, so với GĐ1**: đọc `results/phase1_correlations_en-de.csv` và `phase1_mc_en-de.json`, đặt MC của GĐ1 (zero), GĐ2 (zero) và GĐ2 (few) cạnh nhau. Tính thêm Spearman giữa vector `r_hum` của 2 giai đoạn (thứ hạng metric theo người có ổn định qua 2 bộ dữ liệu không) và tương tự với `r_syn`.
