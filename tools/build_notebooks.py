"""Sinh 2 notebook từ mã nguồn trong file này (để dễ review/diff).
Chạy:  python tools/build_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def save(cells, name):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbf.write(nb, ROOT / name)
    print("wrote", name)


# =============================================================================
# SHARED CELLS
# =============================================================================
SETUP_INSTALL = code(r'''
# Cài thư viện (chạy 1 lần; bỏ qua những gì môi trường đã có sẵn).
# torch: cài bản phù hợp với máy theo https://pytorch.org/get-started/locally/
# !pip install -r requirements.txt
''')

LLM_SETUP = code(r'''
# ---- Cấu hình LLM (dùng để làm hỏng câu, và để dịch ở GĐ2) ----
# MẶC ĐỊNH: Ollama chạy local (miễn phí, không cần API key). Chuẩn bị 1 lần trong terminal:
#   ollama pull qwen2.5:7b
# Muốn đổi model / dùng API trả phí: đặt LLM_PROVIDER, LLM_MODEL (+ API key) trong file .env — xem README mục 3.
try:
    from dotenv import load_dotenv; load_dotenv()
except ImportError:
    pass

LLM_CFG = mp.LLMConfig(
    provider=os.getenv("LLM_PROVIDER", "ollama"),   # 'ollama' | 'openai' | 'anthropic' | 'gemini' | 'openai_compat'
    model=os.getenv("LLM_MODEL", "qwen2.5:7b"),     # tên model trong `ollama list`
    base_url=os.getenv("LLM_BASE_URL"),             # để trống = http://localhost:11434/v1
    temperature=0.3,
    max_workers=2 if os.getenv("LLM_PROVIDER", "ollama") == "ollama" else 8,   # model local: ít luồng song song
)
print(LLM_CFG)
''')


# =============================================================================
# NOTEBOOK 1 — WMT24
# =============================================================================
nb1 = [
md(r'''
# Giai đoạn 1 — Kiểm chứng pipeline trên WMT24 (Hướng A)

**Mục tiêu:** chạy trọn pipeline trên ~200 câu WMT24 **đã có sẵn điểm người chấm** để xác nhận code tính đúng logic trước khi áp dụng cho Việt→Anh.

```
(src, mt, ref, điểm người)  ──► 13 metric trên (mt, ref) ──► r_hum[m] = Spearman(metric_m, điểm người)
          │
          └─► LLM làm hỏng ref theo 6 mức (0..5) ──► 13 metric trên (bản hỏng, ref) ──► r_syn[m] = Spearman(metric_m, −mức)
                                                                                        │
                                         MC = Spearman( vector r_hum , vector r_syn ) ◄─┘   (trên tập các metric)
```

| Nhóm | Metric |
|---|---|
| Lexical (n-gram) | BLEU, chrF, chrF++, −TER, ROUGE-1/2/L, METEOR |
| Embedding | BERTScore P / R / F1 |
| Model-based | COMET (wmt22-comet-da), BLEURT-20 |

**Dữ liệu:** WMT24 General MT, cặp **en→de**, điểm người là **MQM** của chuyên gia (bản phân phối trên HuggingFace: `rl-bandits-lab/SEGALE-WMT24-Human-Eval`). Điểm người dùng ở đây là `score_abs = −(tổng điểm phạt MQM)` → càng cao càng tốt.

**Ý nghĩa MC:** nếu MC cao, thứ hạng metric theo dữ liệu tổng hợp (rẻ, tự sinh) khớp với thứ hạng theo điểm người (đắt) → dữ liệu tổng hợp dùng được để kiểm chứng metric.

> Đặt `DRY_RUN = True` để chạy toàn bộ notebook **không cần API key** (làm hỏng câu bằng luật thay cho LLM) — dùng để kiểm tra code; kết quả báo cáo phải chạy với `DRY_RUN = False`.
'''),
SETUP_INSTALL,
code(r'''
import os, sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd()))
import importlib, mc_pipeline as mp
importlib.reload(mp)

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.float_format", "{:.4f}".format)
warnings.filterwarnings("ignore", category=FutureWarning)

# ================= CẤU HÌNH =================
SEED        = 42
LANG_PAIR   = "en-de"          # 'en-de' | 'en-es' | 'ja-zh'
SRC_LANG, TGT_LANG = LANG_PAIR.split("-")
N_SAMPLES   = 200
MAX_SRC_CHARS = 600            # bỏ đoạn quá dài (WMT24 là mức đoạn văn) cho rẻ & ổn định khi làm hỏng
DRY_RUN     = False            # True = làm hỏng bằng luật, không gọi LLM

METRICS = ["bleu", "chrf", "ter", "rouge", "meteor", "bertscore", "comet", "bleurt"]
METRIC_KW = dict(
    tgt_lang=TGT_LANG,
    bertscore_model="xlm-roberta-large",        # đa ngôn ngữ. Muốn nhẹ hơn: 'bert-base-multilingual-cased'
    comet_model="Unbabel/wmt22-comet-da",
    bleurt_model="lucadiliello/BLEURT-20-D12",  # bản BLEURT-20 nhỏ; bản đầy đủ: 'lucadiliello/BLEURT-20'
    batch_size=16,
)

DATA_DIR, RES_DIR, CACHE_DIR = Path("data"), Path("results"), Path("cache")
for d in (DATA_DIR, RES_DIR, CACHE_DIR): d.mkdir(exist_ok=True)
mp.seed_everything(SEED)
'''),
md("## 0. Self-test logic tính toán\nKiểm tra `r_hum`, `r_syn`, `MC`, IAA bằng dữ liệu nhân tạo đã biết đáp án (vd: metric = điểm người → r = 1; Krippendorff α khớp ví dụ kinh điển 0.849). Nếu ô này fail thì đừng chạy tiếp."),
code("mp.self_test()"),
md("## 1. Tải WMT24 và lấy mẫu ~200 câu"),
code(r'''
path = mp.hf_dataset_file("rl-bandits-lab/SEGALE-WMT24-Human-Eval", f"wmt24/{LANG_PAIR}.parquet")
raw = pd.read_parquet(path)
print("raw:", raw.shape)

df = raw[(raw.doc_id != "canary")                       # dòng canary GUID
         & (~raw.sys_id.str.startswith("ref"))          # bỏ "hệ thống" chính là bản tham chiếu
         & raw.src.str.strip().astype(bool) & raw.tgt.str.strip().astype(bool) & raw.ref.str.strip().astype(bool)
         & (raw.src.str.len() <= MAX_SRC_CHARS)].copy()
df = df.rename(columns={"tgt": "mt", "score_abs": "human"})   # human = -MQM (cao = tốt)
print("sau lọc:", df.shape, "| số hệ thống:", df.sys_id.nunique(), "| số segment:", df.seg_id.nunique())
df.human.describe()
'''),
code(r'''
# Lấy mẫu: mỗi segment chọn ngẫu nhiên 1 hệ thống (để không trùng câu nguồn khi làm hỏng ref),
# rồi lấy mẫu phân tầng theo điểm MQM để có đủ cả bản dịch tốt lẫn tệ (MQM rất lệch về 0).
rng = np.random.default_rng(SEED)
one_per_seg = (df.sample(frac=1, random_state=SEED)
                 .drop_duplicates(subset=["doc_id", "seg_id"]))
one_per_seg["bin"] = pd.qcut(one_per_seg.human.rank(method="first"), q=5, labels=False)
per_bin = N_SAMPLES // one_per_seg["bin"].nunique()
sample = (one_per_seg.groupby("bin", group_keys=False)
          .apply(lambda g: g.sample(min(len(g), per_bin), random_state=SEED)))
if len(sample) < N_SAMPLES:   # bù phần thiếu
    rest = one_per_seg.drop(sample.index)
    sample = pd.concat([sample, rest.sample(N_SAMPLES - len(sample), random_state=SEED)])
sample = sample.reset_index(drop=True)[["doc_id", "seg_id", "sys_id", "src", "mt", "ref", "human", "score"]]
sample.to_csv(DATA_DIR / f"phase1_wmt24_{LANG_PAIR}_sample.csv", index=False)

print(len(sample), "câu |", sample.sys_id.nunique(), "hệ thống")
display(sample.human.describe())
sample.head(3)
'''),
md("## 2. Tính metric trên (MT, Ref) → `r_hum`"),
code(r'''
print("Tính metric trên bản dịch thật của hệ thống:")
M_real = mp.compute_metrics(sample.mt, sample.ref, sample.src, metrics=METRICS, **METRIC_KW)
M_real.to_csv(RES_DIR / f"phase1_metrics_real_{LANG_PAIR}.csv", index=False)
METRIC_COLS = list(M_real.columns)
M_real.describe().T
'''),
code(r'''
r_hum = mp.human_correlation(M_real, sample.human)
r_hum.sort_values("r_hum", ascending=False)
'''),
md(r'''
**Đối chiếu nhanh với kỳ vọng từ WMT Metrics Shared Task:** các metric học máy (COMET, BLEURT) thường tương quan với MQM cao hơn rõ rệt so với BLEU/ROUGE; chrF thường đứng đầu nhóm lexical. Nếu thứ tự ở trên ngược hẳn (vd BLEU > COMET) → nghi ngờ lỗi dữ liệu/căn chỉnh cột.
'''),
md("## 3. LLM làm hỏng bản tham chiếu theo 6 mức (zero-shot)\nGĐ1 dùng **zero-shot**: prompt chỉ gồm định nghĩa 6 mức dưới đây, không có câu mẫu. (GĐ2 chạy thêm few-shot để so sánh.)"),
code(r'''
for k, v in mp.LEVEL_SPECS.items():
    print(f"Mức {k}: {v}")
'''),
LLM_SETUP,
code(r'''
if DRY_RUN:
    corruptor = mp.RuleCorruptor(seed=SEED, vocab=" ".join(sample.ref).split())
else:
    corruptor = mp.LLMCorruptor(mp.LLMClient(LLM_CFG),
                                cache_path=CACHE_DIR / f"corrupt_{LANG_PAIR}_{LLM_CFG.model.replace('/', '_')}.jsonl",
                                src_lang=SRC_LANG, tgt_lang=TGT_LANG,
                                mode="zero")   # GĐ1 chỉ dùng zero-shot: prompt chỉ có định nghĩa 6 mức, không có câu mẫu

# Làm hỏng ref; item_id = chỉ số dòng trong `sample` (cần cho bootstrap)
syn = corruptor.corrupt(sample.src.tolist(), sample.ref.tolist())
syn.to_csv(DATA_DIR / f"phase1_synthetic_{LANG_PAIR}{'_dryrun' if DRY_RUN else ''}.csv", index=False)
print(syn.shape, "| số item:", syn.item_id.nunique())
if LLM_CFG.provider == "ollama" and not DRY_RUN:
    mp.ollama_unload(LLM_CFG.model)   # trả VRAM cho COMET/BERTScore/BLEURT ở bước sau
'''),
code(r'''
# Xem ví dụ 1 câu qua 6 mức
ex = syn[syn.item_id == syn.item_id.iloc[0]]
print("REF:", ex.ref.iloc[0], "\n")
for _, r in ex.iterrows():
    print(f"[{r.level}] {r.hyp}\n")
'''),
code(r'''
# Kiểm tra nhanh chất lượng sinh dữ liệu: bản hỏng có thật sự khác nhau, độ dài có hợp lý?
syn["len_ratio"] = syn.hyp.str.len() / syn.ref.str.len()
syn["identical_to_ref"] = syn.hyp.str.strip() == syn.ref.str.strip()
syn.groupby("level")[["len_ratio", "identical_to_ref"]].mean()
'''),
md("## 4. Tính metric trên bản bị làm hỏng → `r_syn`"),
code(r'''
print("Tính metric trên dữ liệu tổng hợp:")
M_syn = mp.compute_metrics(syn.hyp, syn.ref, syn.src, metrics=METRICS, **METRIC_KW)
syn_scored = pd.concat([syn.reset_index(drop=True), M_syn], axis=1)
syn_scored.to_csv(RES_DIR / f"phase1_metrics_syn_{LANG_PAIR}{'_dryrun' if DRY_RUN else ''}.csv", index=False)
METRIC_COLS = [c for c in METRIC_COLS if c in M_syn.columns]
'''),
code(r'''
# Sanity check: điểm trung bình phải giảm dần theo mức hỏng
mono = mp.level_monotonicity(syn_scored, METRIC_COLS)
display(mono)
mp.plot_levels(syn_scored, METRIC_COLS, f"WMT24 {LANG_PAIR}: điểm metric theo mức làm hỏng");
'''),
code(r'''
r_syn = mp.synthetic_correlation(syn_scored, METRIC_COLS)
r_syn.sort_values("r_syn", ascending=False)
'''),
md("## 5. Meta-correlation (MC) giữa `r_hum` và `r_syn`"),
code(r'''
table = r_hum.join(r_syn).loc[METRIC_COLS]
table["rank_hum"] = table.r_hum.rank(ascending=False).astype(int)
table["rank_syn"] = table.r_syn.rank(ascending=False).astype(int)
table["family"] = [mp.METRIC_FAMILY.get(m, "?") for m in table.index]
display(table.sort_values("r_hum", ascending=False))

mc        = mp.meta_correlation(table.r_hum, table.r_syn)
mc_pooled = mp.meta_correlation(table.r_hum, table.r_syn_pooled)
print("MC (r_syn grouped theo câu):", json.dumps(mc, indent=1))
print("MC (r_syn pooled):           ", json.dumps({k: round(v, 4) for k, v in mc_pooled.items()}))
'''),
code(r'''
# Khoảng tin cậy bootstrap 95% (resample câu; chỉ tính lại tương quan, không tính lại metric)
ci = mp.bootstrap_mc(M_real[METRIC_COLS], sample.human.values, syn_scored, METRIC_COLS, n_boot=1000, seed=SEED)
print(ci)
'''),
code(r'''
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
mp.plot_mc(table, f"WMT24 {LANG_PAIR} — MC Spearman = {mc['MC_spearman']:.3f}  "
                  f"[{ci['CI95_low']:.2f}, {ci['CI95_high']:.2f}]", ax=axes[0])
table[["r_hum", "r_syn"]].sort_values("r_hum").plot.barh(ax=axes[1])
axes[1].set_title("r_hum vs r_syn theo metric"); axes[1].grid(alpha=.3)
plt.tight_layout()
fig.savefig(RES_DIR / f"phase1_mc_{LANG_PAIR}{'_dryrun' if DRY_RUN else ''}.png", dpi=150)
'''),
code(r'''
# Lưu kết quả để Giai đoạn 2 so sánh
suffix = "_dryrun" if DRY_RUN else ""
table.to_csv(RES_DIR / f"phase1_correlations_{LANG_PAIR}{suffix}.csv")
json.dump({**mc, **ci, "lang_pair": LANG_PAIR, "n_segments": len(sample), "dry_run": DRY_RUN, "corrupt_mode": "zero",
           "llm": None if DRY_RUN else f"{LLM_CFG.provider}/{LLM_CFG.model}"},
          open(RES_DIR / f"phase1_mc_{LANG_PAIR}{suffix}.json", "w"), indent=2)
print("Đã lưu vào", RES_DIR)
'''),
md(r'''
## 6. Checklist xác nhận pipeline đúng (trước khi sang Giai đoạn 2)

- [ ] `mp.self_test()` pass.
- [ ] `r_hum`: COMET/BLEURT > nhóm lexical — khớp xu hướng WMT Metrics Shared Task.
- [ ] Dữ liệu tổng hợp: `identical_to_ref` ≈ 0 ở mọi mức, `len_ratio` hợp lý (~0.7–1.3).
- [ ] Bảng `monotonic_decreasing`: đa số metric giảm đơn điệu theo mức hỏng (nhất là COMET/BLEURT).
- [ ] `r_syn` dương cho mọi metric.
- [ ] Đã chạy với `DRY_RUN = False` và LLM thật; ghi lại model LLM trong báo cáo.

**Lưu ý khi diễn giải:** MC được tính trên ~13 điểm (13 metric), nên khoảng tin cậy rộng; nên báo cáo cả Spearman, Kendall và CI bootstrap. Các metric cùng họ (ROUGE-1/2/L, BERTScore-P/R/F1) tương quan mạnh với nhau — có thể chạy lại MC chỉ với 7 metric "đại diện" (BLEU, ROUGE-L, chrF, METEOR, BERTScore-F1, COMET, BLEURT) để kiểm tra độ vững:
'''),
code(r'''
CORE = [m for m in ["BLEU", "ROUGE-L", "chrF", "METEOR", "BERTScore-F1", "COMET", "BLEURT"] if m in table.index]
print("MC trên 7 metric đại diện:", mp.meta_correlation(table.loc[CORE, "r_hum"], table.loc[CORE, "r_syn"]))
'''),
]

# =============================================================================
# NOTEBOOK 2 — PhoMT Vi -> En
# =============================================================================
nb2 = [
md(r'''
# Giai đoạn 2 — Mở rộng sang Việt → Anh (Hướng B)

Dùng **đúng bộ code đã kiểm chứng ở Giai đoạn 1** (`mc_pipeline.py`) cho cặp **vi→en**:

1. Lấy 100–150 cặp câu Việt–Anh từ một trong các nguồn (biến `DATASET`):
   - `"phomt"`: tập test PhoMT (`ura-hcmut/PhoMT`), câu dài, nhiều chủ đề;
   - `"kaggle_envi"`: dataset Kaggle `hungnm/englishvietnamese-translation` (~254k cặp câu ngắn, hội thoại; tiếng Việt phần lớn viết thường);
   - `"mix"`: chia đều 2 nguồn trên.
2. Gọi các model dịch (nhiều hệ thống, chất lượng khác nhau → điểm người có độ phân tán).
3. Mỗi thành viên chấm độc lập (thang 0–100) bằng **tool chấm điểm chạy trên localhost** (`annotation_tool/`).
4. Tính **IAA** (Krippendorff α, ICC, Spearman từng cặp) → gộp điểm người (z-score theo người chấm).
5. 13 metric → `r_hum`; LLM làm hỏng ref tiếng Anh 6 mức theo **2 chế độ prompt** → `r_syn`; **MC** cho từng chế độ:
   - **zero-shot:** prompt chỉ có định nghĩa 6 mức (giống GĐ1).
   - **few-shot:** như zero-shot + câu hỏng mẫu cho một số mức do nhóm **tự viết tay** trong `prompts/fewshot_vi_en.json`.
6. So sánh với Giai đoạn 1.

**Quy trình chạy notebook:**
- **Lần 1:** chạy tới hết mục 2 → tạo `data/phase2_items.csv` (danh sách câu cần chấm).
- **Chấm điểm:** mở tool `python annotation_tool/server.py` → trình duyệt `http://127.0.0.1:8765`. Tool ghi điểm vào `annotations/phase2_<tên>.csv`.
- **Lần 2:** khi các thành viên chấm xong, chạy lại toàn bộ notebook — mục 4 đọc dữ liệu từ `annotations/`.
- `DEMO_MODE = True` cho phép chạy hết notebook khi **chưa có** phiếu chấm (điểm người được *giả lập*) — chỉ để thử code, **không dùng để báo cáo**.
'''),
SETUP_INSTALL,
code(r'''
import os, sys, json, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd()))
import importlib, mc_pipeline as mp
importlib.reload(mp)

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.float_format", "{:.4f}".format)
warnings.filterwarnings("ignore", category=FutureWarning)

# ================= CẤU HÌNH =================
SEED      = 42                       # random seed: cố định -> cùng SEED + DATASET + N_SENT thì mọi máy lấy ra ĐÚNG cùng bộ câu
SRC_LANG, TGT_LANG = "vi", "en"
DATASET   = "mix"                    # "phomt" | "kaggle_envi" | "mix" (chia đều 2 nguồn: PhoMT + Kaggle)
KAGGLE_ENVI_DIR = None               # None = tự tải từ Kaggle; hoặc thư mục chứa en_sents, vi_sents đã tải tay
N_SENT    = 1000                     # số câu gốc cần chấm ("mix" -> chia đều: 500 PhoMT + 500 Kaggle)
MIN_WORDS, MAX_WORDS = 8, 50         # độ dài câu nguồn (tiếng Việt, số âm tiết)
ANNOTATORS = None                    # None = đọc tất cả người chấm có file trong annotations/; hoặc ['an', 'binh', ...]
MIN_SCORED = 1                       # bỏ người chấm có ít hơn số câu này
DEMO_MODE = False                    # True = giả lập điểm người nếu chưa có phiếu chấm (KHÔNG dùng báo cáo)
DRY_RUN   = False                    # True = làm hỏng bằng luật, không gọi LLM

# Hệ thống dịch — nên trộn hệ thống mạnh/yếu để điểm người có đủ độ phân tán
SYSTEMS = {
    "opus-mt":  dict(kind="hf", model_name="Helsinki-NLP/opus-mt-vi-en"),
    "nllb-600m": dict(kind="hf", model_name="facebook/nllb-200-distilled-600M", src_code="vie_Latn", tgt_code="eng_Latn"),
    "envit5":   dict(kind="hf", model_name="VietAI/envit5-translation", prefix="vi: ", strip_prefix="en: "),
    "llm":      dict(kind="llm"),
}
ASSIGN = "one_system_per_sentence"   # mỗi câu gán 1 hệ thống (cân bằng) -> N_SENT mục cần chấm

METRICS = ["bleu", "chrf", "ter", "rouge", "meteor", "bertscore", "comet", "bleurt"]
METRIC_KW = dict(
    tgt_lang=TGT_LANG,
    bertscore_model="roberta-large",            # mặc định của BERTScore cho tiếng Anh
    comet_model="Unbabel/wmt22-comet-da",
    bleurt_model="lucadiliello/BLEURT-20-D12",
    batch_size=16,
)

DATA_DIR, RES_DIR, CACHE_DIR, ANN_DIR = Path("data"), Path("results"), Path("cache"), Path("annotations")
for d in (DATA_DIR, RES_DIR, CACHE_DIR, ANN_DIR): d.mkdir(exist_ok=True)
mp.seed_everything(SEED)
mp.self_test()
'''),
LLM_SETUP,
md(r'''
## 1. Lấy mẫu câu song ngữ Việt–Anh

Nguồn dữ liệu chọn bằng `DATASET` ở ô cấu hình. Cột `dataset` trong mẫu ghi lại mỗi câu đến từ nguồn nào (hữu ích khi `"mix"`).

> ⚠ Mẫu, bản dịch và danh sách chấm (`data/phase2_*.csv`) gắn với một nguồn dữ liệu. Muốn **đổi `DATASET`** thì chỉ làm khi **chưa ai bắt đầu chấm**: chuyển các file `data/phase2_*` sang thư mục khác (hoặc xoá) rồi chạy lại từ đây.
'''),
code(r'''
SAMPLE_PATH = DATA_DIR / "phase2_sample.csv"
META_PATH   = DATA_DIR / "phase2_meta.json"
LEGACY_SAMPLE = DATA_DIR / "phase2_phomt_sample.csv"     # tên file của phiên bản cũ (chỉ có PhoMT)

# Cấu hình lấy mẫu của các file đang có trong data/ (dataset, số câu, seed)
WANT = {"dataset": DATASET, "n_sent": N_SENT, "seed": SEED}
if META_PATH.exists():
    existing = json.load(open(META_PATH))
elif LEGACY_SAMPLE.exists() or (DATA_DIR / "phase2_items.csv").exists():
    existing = {"dataset": "phomt"}
elif SAMPLE_PATH.exists():
    existing = {}
else:
    existing = None
if existing is not None:
    if SAMPLE_PATH.exists() or LEGACY_SAMPLE.exists():   # file cũ thiếu thông tin -> suy từ chính file mẫu
        existing.setdefault("n_sent", len(pd.read_csv(SAMPLE_PATH if SAMPLE_PATH.exists() else LEGACY_SAMPLE)))
    diff = {k: (existing[k], v) for k, v in WANT.items() if k in existing and existing[k] != v}
    if diff:
        raise RuntimeError(
            "data/ đang chứa mẫu/bản dịch/danh sách chấm lấy theo cấu hình khác: "
            + ", ".join(f"{k}: đang có {a} ≠ cấu hình {b}" for k, (a, b) in diff.items()) + ".\n"
            "Nếu CHƯA ai chấm: chuyển các file data/phase2_* sang thư mục khác (hoặc xoá) rồi chạy lại ô này.\n"
            "Nếu đã có người chấm: sửa ô cấu hình về đúng giá trị đang có.")

if SAMPLE_PATH.exists() or LEGACY_SAMPLE.exists():
    sample = pd.read_csv(SAMPLE_PATH if SAMPLE_PATH.exists() else LEGACY_SAMPLE)
    if "dataset" not in sample:
        sample["dataset"] = "phomt"
    print("Đã có mẫu, tải lại:", SAMPLE_PATH if SAMPLE_PATH.exists() else LEGACY_SAMPLE)
else:
    sample = mp.sample_parallel(DATASET, N_SENT, MIN_WORDS, MAX_WORDS, seed=SEED,
                                cache_dir=CACHE_DIR / "kaggle", local_dir=KAGGLE_ENVI_DIR)
    sample.to_csv(SAMPLE_PATH, index=False)
json.dump({**(existing or {}), **WANT, "n_sent": len(sample)}, open(META_PATH, "w"))

print(sample.shape, "|", sample.dataset.value_counts().to_dict())
if (sample.dataset == "kaggle_envi").any():
    print("ℹ Câu nguồn tiếng Việt của dataset Kaggle phần lớn viết thường (vd 'tom thuyết phục ...'): giữ nguyên, "
          "người chấm không trừ điểm bản dịch vì chuyện viết hoa của câu nguồn.")
sample.head()
'''),
md("## 2. Gọi model dịch Vi → En"),
code(r'''
TRANS_PATH = DATA_DIR / "phase2_translations.csv"
trans = pd.read_csv(TRANS_PATH) if TRANS_PATH.exists() else sample[["item_id"]].copy()

for name, spec in SYSTEMS.items():
    if name in trans.columns and trans[name].notna().all():
        print(f"✓ {name}: đã có (cache)"); continue
    print(f"→ Dịch bằng {name} ...")
    try:
        if spec["kind"] == "llm":
            if DRY_RUN:
                print("  DRY_RUN: bỏ qua hệ thống LLM"); continue
            out = mp.translate_llm(mp.LLMClient(LLM_CFG), sample.src.tolist(), SRC_LANG, TGT_LANG,
                                   cache_path=CACHE_DIR / f"translate_{LLM_CFG.model.replace('/', '_')}.jsonl")
        else:
            kw = {k: v for k, v in spec.items() if k != "kind"}
            out = mp.translate_hf(sample.src.tolist(), **kw)
        trans[name] = out
        trans.to_csv(TRANS_PATH, index=False)
    except Exception as e:
        print(f"  ✗ {name} lỗi, bỏ qua: {type(e).__name__}: {e}")

AVAILABLE_SYSTEMS = [s for s in SYSTEMS if s in trans.columns and trans[s].notna().all()]
if LLM_CFG.provider == "ollama" and "llm" in AVAILABLE_SYSTEMS and not DRY_RUN:
    mp.ollama_unload(LLM_CFG.model)
print("Hệ thống dùng được:", AVAILABLE_SYSTEMS)
if not AVAILABLE_SYSTEMS:
    raise RuntimeError("Không hệ thống dịch nào chạy được — xem các dòng ✗ phía trên (thường do thiếu/lệch phiên bản "
                       "thư viện, hoặc Ollama chưa chạy). Sửa xong chạy lại ô này; các bản dịch đã có được giữ lại.")
if len(AVAILABLE_SYSTEMS) < 2:
    print("⚠ Chỉ có 1 hệ thống dịch -> điểm người ít phân tán, r_hum kém tin cậy. Nên có ≥ 2 hệ thống.")
trans.head()
'''),
code(r'''
# Gán mỗi câu 1 hệ thống (cân bằng số câu giữa các hệ thống, ngẫu nhiên hoá thứ tự)
ITEMS_PATH = DATA_DIR / "phase2_items.csv"
if ITEMS_PATH.exists():
    items = pd.read_csv(ITEMS_PATH)
    print("Dùng lại phân công đã lưu (giữ nguyên để khớp phiếu chấm).")
else:
    rng = np.random.default_rng(SEED)
    sys_assign = np.resize(AVAILABLE_SYSTEMS, len(sample)); rng.shuffle(sys_assign)
    items = sample.copy()
    items["system"] = sys_assign
    items["mt"] = [trans.loc[trans.item_id == i, s].iloc[0] for i, s in zip(items.item_id, items.system)]
    items = items[["item_id", "src", "ref", "mt", "system", "dataset"]]
    items.to_csv(ITEMS_PATH, index=False)
if "dataset" not in items:
    items["dataset"] = "phomt"
display(items.groupby(["dataset", "system"]).size().unstack(fill_value=0))
items[["src", "mt", "ref", "system"]].head()
'''),
md(r'''
## 3. Chấm điểm bằng tool trên localhost

Tool nằm ở `annotation_tool/` (chỉ dùng thư viện chuẩn Python, không cần cài thêm). Mở **terminal** tại thư mục gốc repo:

```bash
python annotation_tool/server.py                    # chỉ máy này truy cập: http://127.0.0.1:8765
python annotation_tool/server.py --host 0.0.0.0     # cho thành viên khác cùng mạng LAN vào: http://<IP-máy-này>:8765
```

- Mỗi thành viên nhập **tên riêng** (chữ không dấu, số, `_`, `-`) rồi chấm; thứ tự câu được xáo riêng cho từng người, không hiển thị tên hệ thống dịch.
- Màn hình hiển thị câu nguồn, **câu đích tham khảo** và bản dịch; chấm bằng thanh trượt 0–100, có ô ghi chú (ghi `REF_SAI` nếu câu đích sai).
- Mỗi lần bấm *Lưu* điểm được ghi ngay vào `annotations/phase2_<tên>.csv` (+ nhật ký `annotations/log_<tên>.jsonl`). Đóng trình duyệt, mở lại vẫn tiếp tục được.
- Nếu mỗi người chấm trên máy riêng: chạy tool trên máy mình (cần repo + `data/phase2_items.csv`), xong gửi file `annotations/phase2_<tên>.csv` để gom vào thư mục `annotations/` của máy chạy notebook.

**Hướng dẫn chấm** (cũng hiển thị trong tool): chấm bản dịch theo **nghĩa của câu nguồn**; câu đích chỉ để tham khảo; bản dịch khác chữ nhưng đúng nghĩa vẫn được điểm cao; chấm độc lập.

| Điểm | Mô tả |
|---|---|
| 0 | Vô nghĩa / không liên quan / sai hoàn toàn |
| 33 | Giữ được vài ý, nhưng có lỗi nghĩa nghiêm trọng hoặc thiếu ý lớn |
| 66 | Đa số ý đúng, có lỗi ngữ pháp / dùng từ hoặc lỗi nghĩa nhỏ |
| 100 | Nghĩa hoàn hảo, ngữ pháp tự nhiên như người bản xứ |
'''),
code(r'''
# Xem tiến độ chấm (chạy lại ô này bất kỳ lúc nào)
_w, _ = mp.load_annotations(ANN_DIR, items.item_id, ANNOTATORS, min_scored=0)
print("Lệnh mở tool:  python annotation_tool/server.py   ->  http://127.0.0.1:8765\n")
print(_w.notna().sum().rename("đã chấm").to_frame().assign(tổng=len(items)) if _w.shape[1] else "Chưa có ai chấm.")
'''),
md("## 4. Đọc dữ liệu từ tool chấm điểm & tính IAA"),
code(r'''
wide, ann_comments = mp.load_annotations(ANN_DIR, items.item_id, ANNOTATORS, min_scored=MIN_SCORED)
SIMULATED_HUMAN = False
print("Người chấm có điểm:", list(wide.columns))

if wide.shape[1] < 2:
    if not DEMO_MODE:
        raise SystemExit("Chưa đủ ≥2 người chấm. Hãy chấm bằng annotation_tool rồi chạy lại, hoặc đặt DEMO_MODE=True để thử code.")
    # ---------- GIẢ LẬP (chỉ để thử code) ----------
    SIMULATED_HUMAN = True
    print("⚠ DEMO_MODE: điểm người được GIẢ LẬP từ chrF + nhiễu. KHÔNG dùng để báo cáo!")
    from sacrebleu.metrics import CHRF
    base = np.array([CHRF().sentence_score(h, [r]).score for h, r in zip(items.mt, items.ref)])
    rng = np.random.default_rng(SEED)
    wide = pd.DataFrame({a: np.clip(base + rng.normal(0, 12, len(base)) + rng.normal(0, 5), 0, 100)
                         for a in ["demo1", "demo2", "demo3"]}, index=items.item_id)

missing = wide.isna().sum()
print("Số câu còn thiếu điểm theo từng người:\n", missing.to_string())
if missing.any():
    print("⚠ Có câu chưa chấm đủ: IAA (Krippendorff α) vẫn tính được với dữ liệu thiếu; ICC chỉ dùng câu đủ điểm; "
          "điểm người gộp = trung bình các điểm hiện có.")
wide.describe()
'''),
code(r'''
# Các câu người chấm đánh dấu câu đích sai (REF_SAI) -> cân nhắc loại khỏi phân tích
ref_bad = ann_comments[ann_comments.comment.str.contains("REF_SAI", case=False)]
print(f"{ref_bad.item_id.nunique()} câu bị đánh dấu REF_SAI")
display(ref_bad.merge(items[["item_id", "src", "ref"]], on="item_id"))
EXCLUDE_REF_BAD = False   # True = loại các câu này khỏi toàn bộ phân tích phía sau
if EXCLUDE_REF_BAD and len(ref_bad):
    keep = ~items.item_id.isin(ref_bad.item_id)
    items, wide = items[keep].reset_index(drop=True), wide.loc[items.item_id[keep]]
    print("Còn lại", len(items), "câu")
'''),
code(r'''
iaa = mp.inter_annotator_agreement(wide)
print(f"Số mục: {iaa['n_items']} | số người chấm: {iaa['n_annotators']}")
print(f"Krippendorff's α (interval): {iaa['krippendorff_alpha_interval']:.3f}")
if "ICC(2,1)" in iaa:
    print(f"ICC(2,1) (1 người): {iaa['ICC(2,1)']:.3f} | ICC(2,k) (trung bình {wide.shape[1]} người): {iaa['ICC(2,k)']:.3f}")
print(f"Spearman trung bình từng cặp: {iaa['mean_pairwise_spearman']:.3f}")
display(iaa["pairwise"])
json.dump({k: v for k, v in iaa.items() if k != "pairwise"}, open(RES_DIR / "phase2_iaa.json", "w"), indent=2, default=float)
'''),
md(r'''
**Đọc IAA:** Krippendorff α ≥ 0.8 tin cậy cao; 0.667–0.8 chấp nhận được cho kết luận tạm thời; < 0.667 nên họp thống nhất lại hướng dẫn chấm và chấm lại các câu lệch nhiều. ICC: < 0.5 kém, 0.5–0.75 trung bình, 0.75–0.9 tốt, > 0.9 rất tốt. Lưu ý: với DA thực tế ở WMT, tương quan giữa các người chấm thường chỉ ở mức trung bình, nên việc z-normalize theo từng người chấm là cần thiết.
'''),
code(r'''
# Các câu bất đồng nhiều nhất — dùng để thảo luận/hiệu chỉnh hướng dẫn chấm
z = (wide - wide.mean()) / wide.std(ddof=0)
disagree = items.set_index("item_id").assign(z_std=z.std(axis=1)).join(wide)
disagree.sort_values("z_std", ascending=False)[["src", "mt", "system", "z_std", *wide.columns]].head(8)
'''),
code(r'''
human = mp.aggregate_human_scores(wide)
items = items.drop(columns=[c for c in ["human_raw", "human_z"] if c in items], errors="ignore") \
             .merge(human, left_on="item_id", right_index=True)
display(items.groupby("system")[["human_raw", "human_z"]].agg(["mean", "std", "count"]))
'''),
md("## 5. Metric trên bản dịch thật → `r_hum`"),
code(r'''
print("Tính metric trên bản dịch của các hệ thống:")
M_real = mp.compute_metrics(items.mt, items.ref, items.src, metrics=METRICS, **METRIC_KW)
M_real.to_csv(RES_DIR / "phase2_metrics_real.csv", index=False)
METRIC_COLS = list(M_real.columns)

HUMAN_COL = "human_z"   # điểm người đã z-normalize theo người chấm
r_hum = mp.human_correlation(M_real, items[HUMAN_COL])
r_hum.sort_values("r_hum", ascending=False)
'''),
md(r'''
## 6. LLM làm hỏng bản tham chiếu tiếng Anh — zero-shot & few-shot

| Chế độ | Prompt gửi cho LLM |
|---|---|
| `zero` | Định nghĩa 6 mức (`mp.LEVEL_SPECS`) + câu cần làm hỏng |
| `few`  | **Giống hệt** `zero` + các câu hỏng mẫu do nhóm tự viết (chỉ cho một số mức) |

Hai chế độ chỉ khác nhau ở phần ví dụ, nên chênh lệch MC phản ánh đúng tác dụng của ví dụ few-shot.

**Ví dụ few-shot:** `prompts/fewshot_vi_en.json` đã có 10 ví dụ và vài mục `TODO` để trống; mục nào còn `TODO` sẽ được bỏ qua. Muốn thêm ví dụ thì thay `TODO` bằng nội dung thật. Mỗi ví dụ có `src` (tiếng Việt), `ref` (bản dịch đúng) và `levels` (chỉ các mức muốn minh hoạ, vd `"0"`, `"3"`, `"5"`). Dùng câu **ngoài** tập đánh giá. Sửa ví dụ thì cache tự sinh lại kết quả few-shot.
'''),
code(r'''
CORRUPT_MODES = ["zero", "few"]                 # bỏ "few" nếu chưa viết ví dụ
FEWSHOT_PATH  = Path("prompts/fewshot_vi_en.json")

# item_id trong dữ liệu tổng hợp = vị trí dòng trong `items` (khớp thứ tự M_real, cần cho bootstrap)
items = items.reset_index(drop=True)
fewshot = mp.load_fewshot_examples(FEWSHOT_PATH) if ("few" in CORRUPT_MODES and not DRY_RUN) else None

# Xem prompt thực tế gửi cho LLM ở từng chế độ (câu đầu tiên)
for mode in CORRUPT_MODES:
    print(f"==================== PROMPT [{mode}] ====================")
    print(mp._corrupt_user_prompt(items.src[0], items.ref[0], SRC_LANG, TGT_LANG,
                                  fewshot if mode == "few" else None))
'''),
code(r'''
syn_by_mode = {}
for mode in CORRUPT_MODES:
    print(f"\n### Làm hỏng câu — chế độ {mode}")
    if DRY_RUN:   # dry-run: luật thay LLM (2 chế độ chỉ khác seed), chỉ để thử code
        corruptor = mp.RuleCorruptor(seed=SEED + CORRUPT_MODES.index(mode), vocab=" ".join(items.ref).split())
    else:
        corruptor = mp.LLMCorruptor(mp.LLMClient(LLM_CFG),
                                    cache_path=CACHE_DIR / f"corrupt_vi-en_{LLM_CFG.model.replace('/', '_')}.jsonl",
                                    src_lang=SRC_LANG, tgt_lang=TGT_LANG,
                                    mode=mode, fewshot_examples=fewshot if mode == "few" else None)
    syn = corruptor.corrupt(items.src.tolist(), items.ref.tolist())
    syn["mode"] = mode
    syn.to_csv(DATA_DIR / f"phase2_synthetic_{mode}{'_dryrun' if DRY_RUN else ''}.csv", index=False)
    syn_by_mode[mode] = syn
if LLM_CFG.provider == "ollama" and not DRY_RUN:
    mp.ollama_unload(LLM_CFG.model)   # trả VRAM cho COMET/BERTScore/BLEURT ở bước sau

# So sánh 1 câu qua 6 mức giữa các chế độ
i0 = 0
print("\nSRC:", items.src[i0]); print("REF:", items.ref[i0])
pd.DataFrame({m: d[d.item_id == i0].set_index("level").hyp for m, d in syn_by_mode.items()})
'''),
code(r'''
# Kiểm tra chất lượng sinh dữ liệu theo từng chế độ
qc = []
for mode, syn in syn_by_mode.items():
    q = pd.DataFrame({"level": syn.level,
                      "len_ratio": syn.hyp.str.len() / syn.ref.str.len(),
                      "identical_to_ref": syn.hyp.str.strip() == syn.ref.str.strip()}).groupby("level").mean()
    qc.append(q.add_prefix(f"{mode}_"))
pd.concat(qc, axis=1)
'''),
md("## 7. Metric trên dữ liệu tổng hợp → `r_syn` → MC (cho từng chế độ)"),
code(r'''
syn_scored_by_mode, r_syn_by_mode = {}, {}
for mode, syn in syn_by_mode.items():
    print(f"\n### Tính metric — chế độ {mode}")
    M_syn = mp.compute_metrics(syn.hyp, syn.ref, syn.src, metrics=METRICS, **METRIC_KW)
    sc = pd.concat([syn.reset_index(drop=True), M_syn], axis=1)
    sc.to_csv(RES_DIR / f"phase2_metrics_syn_{mode}{'_dryrun' if DRY_RUN else ''}.csv", index=False)
    syn_scored_by_mode[mode] = sc
    METRIC_COLS = [c for c in METRIC_COLS if c in M_syn.columns]

for mode, sc in syn_scored_by_mode.items():
    print(f"\nĐơn điệu theo mức hỏng — {mode}")
    display(mp.level_monotonicity(sc, METRIC_COLS))
    mp.plot_levels(sc, METRIC_COLS, f"{DATASET} vi→en ({mode}-shot): điểm metric theo mức làm hỏng"); plt.show()
'''),
code(r'''
table = r_hum.loc[METRIC_COLS].copy()
mc_by_mode = {}
for mode, sc in syn_scored_by_mode.items():
    rs = mp.synthetic_correlation(sc, METRIC_COLS)
    r_syn_by_mode[mode] = rs
    table[f"r_syn_{mode}"] = rs.r_syn
    table[f"r_syn_pooled_{mode}"] = rs.r_syn_pooled
    mc_by_mode[mode] = mp.meta_correlation(table.r_hum, rs.r_syn)
table["family"] = [mp.METRIC_FAMILY.get(m, "?") for m in table.index]
display(table.sort_values("r_hum", ascending=False))

mc_table = pd.DataFrame(mc_by_mode).T
display(mc_table[["n_metrics", "MC_spearman", "p_spearman", "MC_kendall", "MC_pearson"]])
'''),
code(r'''
# Bootstrap CI95 — dùng CÙNG mẫu resample cho mọi chế độ -> so sánh cặp zero vs few công bằng
ci_table = mp.bootstrap_mc_multi(M_real[METRIC_COLS], items[HUMAN_COL].values,
                                 {m: syn_scored_by_mode[m] for m in CORRUPT_MODES}, METRIC_COLS,
                                 n_boot=1000, seed=SEED)
display(ci_table)
if len(CORRUPT_MODES) > 1:
    d = ci_table.iloc[-1]
    verdict = "có ý nghĩa" if (d.CI95_low > 0 or d.CI95_high < 0) else "CHƯA có ý nghĩa thống kê (CI chứa 0)"
    print(f"Chênh lệch MC (few − zero) = {d.MC_mean:+.3f}, CI95 [{d.CI95_low:+.3f}, {d.CI95_high:+.3f}] -> {verdict}")
'''),
code(r'''
fig, axes = plt.subplots(1, len(CORRUPT_MODES), figsize=(7.5 * len(CORRUPT_MODES), 6), squeeze=False)
for ax, mode in zip(axes[0], CORRUPT_MODES):
    c = ci_table.loc[mode]
    mp.plot_mc(table, f"{DATASET} vi→en, {mode}-shot — MC = {mc_by_mode[mode]['MC_spearman']:.3f} "
                      f"[{c.CI95_low:.2f}, {c.CI95_high:.2f}]", y=f"r_syn_{mode}", ax=ax)
plt.tight_layout()
SUF = ("_dryrun" if DRY_RUN else "") + ("_demo" if SIMULATED_HUMAN else "")
fig.savefig(RES_DIR / f"phase2_mc{SUF}.png", dpi=150)

table.to_csv(RES_DIR / f"phase2_correlations{SUF}.csv")
ci_table.to_csv(RES_DIR / f"phase2_mc_ci{SUF}.csv")
json.dump({"mc_by_mode": mc_by_mode, "ci": ci_table.reset_index().to_dict("records"),
           "n_items": len(items), "human_col": HUMAN_COL, "simulated_human": SIMULATED_HUMAN, "dry_run": DRY_RUN,
           "annotators": list(wide.columns), "systems": AVAILABLE_SYSTEMS,
           "krippendorff_alpha": iaa["krippendorff_alpha_interval"],
           "fewshot_file": str(FEWSHOT_PATH) if "few" in CORRUPT_MODES else None,
           "n_fewshot_examples": len(fewshot) if fewshot else 0,
           "llm": None if DRY_RUN else f"{LLM_CFG.provider}/{LLM_CFG.model}"},
          open(RES_DIR / f"phase2_mc{SUF}.json", "w"), indent=2, default=float)
'''),
md("## 8. Độ vững: MC theo từng người chấm & theo 7 metric đại diện"),
code(r'''
# Nếu MC chỉ cao với 1 người chấm mà thấp với người khác -> kết luận phụ thuộc người chấm
rows = []
for a in list(wide.columns) + ["mean z (chính)"]:
    if a == "mean z (chính)":
        rh = table.r_hum
    else:
        h = wide[a].reindex(items.item_id).values
        ok = ~np.isnan(h)
        rh = mp.human_correlation(M_real[METRIC_COLS][ok].reset_index(drop=True), h[ok])["r_hum"]
    rows.append({"human_source": a, **{f"MC_{m}": mp.meta_correlation(rh, table[f"r_syn_{m}"])["MC_spearman"]
                                       for m in CORRUPT_MODES}})
display(pd.DataFrame(rows).set_index("human_source"))

CORE = [m for m in ["BLEU", "ROUGE-L", "chrF", "METEOR", "BERTScore-F1", "COMET", "BLEURT"] if m in table.index]
for m in CORRUPT_MODES:
    print(f"MC trên 7 metric đại diện ({m}):", round(mp.meta_correlation(table.loc[CORE, "r_hum"], table.loc[CORE, f"r_syn_{m}"])["MC_spearman"], 4))
'''),
md("## 9. So sánh với Giai đoạn 1 (WMT24, zero-shot)"),
code(r'''
P1_LANG = "en-de"
p1_path = RES_DIR / f"phase1_correlations_{P1_LANG}{'_dryrun' if DRY_RUN else ''}.csv"
if not p1_path.exists():
    print("Chưa có kết quả GĐ1 tại", p1_path, "— hãy chạy notebook 01 trước.")
else:
    p1 = pd.read_csv(p1_path, index_col=0)
    p1_mc = json.load(open(RES_DIR / f"phase1_mc_{P1_LANG}{'_dryrun' if DRY_RUN else ''}.json"))
    both = p1[["r_hum", "r_syn"]].rename(columns={"r_syn": "r_syn_zero"}).add_prefix("GĐ1_").join(
        table[["r_hum"] + [f"r_syn_{m}" for m in CORRUPT_MODES]].add_prefix("GĐ2_"), how="inner")
    display(both)

    summary = {"GĐ1 WMT24 " + P1_LANG + " (zero)": [p1_mc["MC_spearman"], p1_mc["CI95_low"], p1_mc["CI95_high"], p1_mc["MC_kendall"]]}
    for m in CORRUPT_MODES:
        summary[f"GĐ2 {DATASET} vi-en ({m})"] = [mc_by_mode[m]["MC_spearman"], ci_table.loc[m, "CI95_low"],
                                              ci_table.loc[m, "CI95_high"], mc_by_mode[m]["MC_kendall"]]
    display(pd.DataFrame(summary, index=["MC Spearman", "CI95 low", "CI95 high", "MC Kendall"]))

    from scipy import stats
    print("Spearman(r_hum GĐ1, r_hum GĐ2) =", round(stats.spearmanr(both["GĐ1_r_hum"], both["GĐ2_r_hum"]).statistic, 3))
    for m in CORRUPT_MODES:
        print(f"Spearman(r_syn GĐ1 zero, r_syn GĐ2 {m}) =",
              round(stats.spearmanr(both["GĐ1_r_syn_zero"], both[f"GĐ2_r_syn_{m}"]).statistic, 3))

    fig, axes = plt.subplots(1, 1 + len(CORRUPT_MODES), figsize=(7 * (1 + len(CORRUPT_MODES)), 6), sharex=True, sharey=True)
    mp.plot_mc(p1.loc[both.index], f"GĐ1 WMT24 {P1_LANG} (zero) — MC={p1_mc['MC_spearman']:.2f}", ax=axes[0])
    for ax, m in zip(axes[1:], CORRUPT_MODES):
        mp.plot_mc(table.loc[both.index], f"GĐ2 vi→en ({m}) — MC={mc_by_mode[m]['MC_spearman']:.2f}", y=f"r_syn_{m}", ax=ax)
    plt.tight_layout(); fig.savefig(RES_DIR / "phase1_vs_phase2.png", dpi=150)
'''),
md(r'''
## Ghi chú cho báo cáo

- Báo cáo đầy đủ: số câu, các hệ thống dịch, LLM dùng để làm hỏng (tên + phiên bản), số người chấm, **Krippendorff α / ICC**, MC (Spearman + Kendall + CI95) cho **cả zero-shot và few-shot**.
- Few-shot: ghi rõ số ví dụ, các mức được minh hoạ, và đính kèm file `prompts/fewshot_vi_en.json` trong phụ lục. Kết luận "few-shot tốt hơn" chỉ đứng được khi CI95 của hiệu số (few − zero) không chứa 0.
- Khác biệt so với GĐ1: điểm người ở GĐ1 là **MQM chuyên gia**, ở GĐ2 là **DA 0–100 do nhóm tự chấm** → `r_hum` GĐ2 nhiễu hơn; so sánh MC nên nhìn vào xu hướng, không so tuyệt đối.
- Với ~120 câu và ~13 metric, CI của MC sẽ rộng — đó là giới hạn cần nêu rõ.
- Nếu kết quả DEMO_MODE / DRY_RUN còn trong thư mục `results/`, đừng nhầm với kết quả thật (file có hậu tố `_dryrun` / `_demo`).
'''),
]

if __name__ == "__main__":
    save(nb1, "01_phase1_wmt24_validation.ipynb")
    save(nb2, "02_phase2_phomt_vi_en.ipynb")
