"""
mc_pipeline.py — Code dùng chung cho 2 giai đoạn kiểm chứng metric bằng dữ liệu tổng hợp.

Pipeline:
    1. Có tập (src, mt, ref, human_score)
    2. Tính các metric tự động trên (mt, ref)               -> bảng điểm M[metric, segment]
    3. r_hum[m]  = Spearman(M[m], human_score)                -> vector r_hum (1 giá trị / metric)
    4. LLM làm hỏng bản dịch theo 6 mức (0 = không lỗi ... 5 = hỏng nặng)
    5. Tính lại metric trên các bản bị làm hỏng so với ref     -> M_syn[metric, (segment, level)]
    6. r_syn[m]  = Spearman(M_syn[m], -level)                 -> vector r_syn
    7. MC        = Spearman(r_hum, r_syn)  (tương quan giữa 2 vector, trên tập các metric)

Mọi metric "nặng" (BERTScore, COMET, BLEURT) đều được bọc try/except: nếu thiếu thư viện
hoặc thiếu GPU thì metric đó bị bỏ qua kèm cảnh báo, pipeline vẫn chạy.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

N_LEVELS = 6  # mức 0..5

LANG_NAMES = {
    "en": "English", "de": "German", "es": "Spanish", "vi": "Vietnamese",
    "zh": "Chinese", "ja": "Japanese", "fr": "French", "ru": "Russian", "cs": "Czech",
}


def hf_dataset_file(repo_id: str, filename: str, cache_dir: str | Path = "cache/hf") -> Path:
    """Tải 1 file từ dataset HuggingFace. Thử huggingface_hub trước, lỗi thì tải trực tiếp qua HTTP."""
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id, filename, repo_type="dataset"))
    except Exception as e:
        print(f"hf_hub_download lỗi ({type(e).__name__}), tải trực tiếp qua HTTP...")
    import urllib.request
    dest = Path(cache_dir) / repo_id.replace("/", "__") / filename
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


# -----------------------------------------------------------------------------
# Nguồn dữ liệu song ngữ Việt–Anh cho Giai đoạn 2. Mỗi hàm trả về DataFrame (src = tiếng Việt, ref = tiếng Anh).
# -----------------------------------------------------------------------------
KAGGLE_ENVI = "hungnm/englishvietnamese-translation"


def load_phomt_test() -> pd.DataFrame:
    """PhoMT, tập test (ura-hcmut/PhoMT). Câu dài, đa dạng chủ đề, có viết hoa/dấu câu đầy đủ."""
    d = pd.read_csv(hf_dataset_file("ura-hcmut/PhoMT", "PhoMT_test.csv")).dropna()
    return d.rename(columns={"vi": "src", "en": "ref"})[["src", "ref"]]


def load_kaggle_envi(cache_dir: str | Path = "cache/kaggle", local_dir: str | Path | None = None) -> pd.DataFrame:
    """Dataset Kaggle 'hungnm/englishvietnamese-translation' (~254k cặp, 2 file text en_sents / vi_sents,
    mỗi dòng 1 câu, căn theo dòng). Câu ngắn kiểu hội thoại; phía tiếng Việt phần lớn viết thường.

    Tải tự động qua API công khai của Kaggle (không cần tài khoản). Nếu tải lỗi: tải tay file zip tại
    https://www.kaggle.com/datasets/hungnm/englishvietnamese-translation, giải nén, rồi truyền local_dir
    (thư mục chứa en_sents và vi_sents)."""
    import zipfile
    import urllib.request
    if local_dir is None:
        local_dir = Path(cache_dir) / KAGGLE_ENVI.replace("/", "__")
        if not (Path(local_dir) / "en_sents").exists():
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            zpath = Path(local_dir) / "archive.zip"
            url = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_ENVI}"
            try:
                urllib.request.urlretrieve(url, zpath)
            except Exception as e:
                raise RuntimeError(f"Không tải được dataset Kaggle ({type(e).__name__}: {e}). Tải tay tại "
                                   f"https://www.kaggle.com/datasets/{KAGGLE_ENVI}, giải nén rồi đặt "
                                   f"KAGGLE_ENVI_DIR trong notebook = thư mục chứa en_sents, vi_sents.") from e
            with zipfile.ZipFile(zpath) as z:
                for name in ("en_sents", "vi_sents"):   # chỉ giải nén đúng 2 file cần dùng
                    member = next(m for m in z.namelist() if Path(m).name == name)
                    (Path(local_dir) / name).write_bytes(z.read(member))
            zpath.unlink()
    local_dir = Path(local_dir)
    en = (local_dir / "en_sents").read_text(encoding="utf-8").split("\n")
    vi = (local_dir / "vi_sents").read_text(encoding="utf-8").split("\n")
    if len(en) != len(vi):
        raise ValueError(f"en_sents ({len(en)} dòng) và vi_sents ({len(vi)} dòng) không khớp số dòng")
    d = pd.DataFrame({"src": vi, "ref": en})
    d = d[d.src.str.strip().astype(bool) & d.ref.str.strip().astype(bool)]
    return d.drop_duplicates().reset_index(drop=True)


DATASET_LOADERS = {"phomt": load_phomt_test, "kaggle_envi": load_kaggle_envi}


def sample_parallel(dataset: str, n: int, min_words: int, max_words: int, seed: int = 42,
                    **loader_kw) -> pd.DataFrame:
    """Lấy n cặp câu (src tiếng Việt, ref tiếng Anh) từ 1 dataset, hoặc 'mix' = chia đều các dataset.
    Lọc độ dài câu nguồn [min_words, max_words] (đếm theo khoảng trắng), bỏ câu nguồn trùng.
    Trả về cột: item_id, src, ref, dataset."""
    names = list(DATASET_LOADERS) if dataset == "mix" else [dataset]
    if any(nm not in DATASET_LOADERS for nm in names):
        raise ValueError(f"dataset phải là một trong {list(DATASET_LOADERS) + ['mix']}")
    quotas = [n // len(names) + (1 if i < n % len(names) else 0) for i in range(len(names))]
    parts = []
    for nm, q in zip(names, quotas):
        kw = loader_kw if nm == "kaggle_envi" else {}
        d = DATASET_LOADERS[nm](**kw)
        nw = d.src.str.split().str.len()
        d = d[(nw >= min_words) & (nw <= max_words)].drop_duplicates("src")
        if len(d) < q:
            raise ValueError(f"{nm}: chỉ còn {len(d)} câu sau khi lọc độ dài, cần {q}")
        parts.append(d.sample(q, random_state=seed).assign(dataset=nm))
    out = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    out.insert(0, "item_id", range(len(out)))
    return out[["item_id", "src", "ref", "dataset"]]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


# =============================================================================
# 1. METRICS
# =============================================================================
_WORD_RE = re.compile(r"\w+", re.UNICODE)


class _UnicodeTokenizer:
    """Tokenizer cho rouge_score: tokenizer mặc định của rouge_score xoá ký tự
    không phải [a-z0-9] -> làm mất chữ có dấu (ä, ö, ü, tiếng Việt...)."""

    def tokenize(self, text: str) -> List[str]:
        return _WORD_RE.findall(text.lower())


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def metric_bleu(hyps, refs, **_):
    from sacrebleu.metrics import BLEU
    m = BLEU(effective_order=True)
    return {"BLEU": [m.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]}


def metric_chrf(hyps, refs, **_):
    from sacrebleu.metrics import CHRF
    c, cpp = CHRF(), CHRF(word_order=2)
    return {
        "chrF": [c.sentence_score(h, [r]).score for h, r in zip(hyps, refs)],
        "chrF++": [cpp.sentence_score(h, [r]).score for h, r in zip(hyps, refs)],
    }


def metric_ter(hyps, refs, **_):
    from sacrebleu.metrics import TER
    t = TER()
    # Đổi dấu để "cao hơn = tốt hơn" như mọi metric khác
    return {"-TER": [-t.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]}


def metric_rouge(hyps, refs, **_):
    from rouge_score import rouge_scorer
    # ROUGE-4 theo bài báo gốc (Eigler et al., 2026, Phụ lục A: ROUGE-1, -2, -4, -L)
    keys = {"ROUGE-1": "rouge1", "ROUGE-2": "rouge2", "ROUGE-4": "rouge4", "ROUGE-L": "rougeL"}
    sc = rouge_scorer.RougeScorer(list(keys.values()), tokenizer=_UnicodeTokenizer())
    out = {k: [] for k in keys}
    for h, r in zip(hyps, refs):
        s = sc.score(r, h)
        for k, v in keys.items():
            out[k].append(s[v].fmeasure)
    return out


def metric_meteor(hyps, refs, **_):
    import nltk
    from nltk.translate.meteor_score import meteor_score
    for pkg in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
    tok = _UnicodeTokenizer().tokenize
    return {"METEOR": [meteor_score([tok(r)], tok(h)) for h, r in zip(hyps, refs)]}


def metric_bertscore(hyps, refs, tgt_lang="en", bertscore_model=None, batch_size=16, **_):
    from bert_score import score as bscore
    kw = dict(lang=tgt_lang, batch_size=batch_size, device=_device(), verbose=False)
    if bertscore_model:
        kw["model_type"] = bertscore_model
    P, R, F = bscore(list(hyps), list(refs), **kw)
    return {"BERTScore-P": P.tolist(), "BERTScore-R": R.tolist(), "BERTScore-F1": F.tolist()}


_COMET_CACHE: Dict[str, object] = {}


def metric_comet(hyps, refs, srcs=None, comet_model="Unbabel/wmt22-comet-da", batch_size=16, **_):
    from comet import download_model, load_from_checkpoint
    if comet_model not in _COMET_CACHE:
        _COMET_CACHE[comet_model] = load_from_checkpoint(download_model(comet_model))
    model = _COMET_CACHE[comet_model]
    data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
    gpus = 1 if _device() == "cuda" else 0
    out = model.predict(data, batch_size=batch_size, gpus=gpus, progress_bar=False)
    return {"COMET": list(map(float, out.scores))}


_BLEURT_CACHE: Dict[str, tuple] = {}


def metric_bleurt(hyps, refs, bleurt_model="lucadiliello/BLEURT-20-D12", batch_size=16, **_):
    """BLEURT-20 bản PyTorch (cần: pip install git+https://github.com/lucadiliello/bleurt-pytorch.git).
    BLEURT-20 là bản đa ngôn ngữ nên dùng được cho cả tiếng Đức và tiếng Anh."""
    import torch
    from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer
    dev = _device()
    if bleurt_model not in _BLEURT_CACHE:
        tok = BleurtTokenizer.from_pretrained(bleurt_model)
        mdl = BleurtForSequenceClassification.from_pretrained(bleurt_model).to(dev).eval()
        _BLEURT_CACHE[bleurt_model] = (tok, mdl)
    tok, mdl = _BLEURT_CACHE[bleurt_model]
    scores = []
    with torch.no_grad():
        for i in range(0, len(hyps), batch_size):
            enc = tok(list(refs[i:i + batch_size]), list(hyps[i:i + batch_size]),
                      padding="longest", truncation=True, max_length=512, return_tensors="pt").to(dev)
            scores.extend(mdl(**enc).logits.flatten().tolist())
    return {"BLEURT": scores}


METRIC_FUNCS: Dict[str, Callable] = {
    "bleu": metric_bleu,
    "chrf": metric_chrf,
    "ter": metric_ter,
    "rouge": metric_rouge,
    "meteor": metric_meteor,
    "bertscore": metric_bertscore,
    "comet": metric_comet,
    "bleurt": metric_bleurt,
}

# Nhóm metric (để tô màu khi vẽ)
METRIC_FAMILY = {
    "BLEU": "lexical", "chrF": "lexical", "chrF++": "lexical", "-TER": "lexical",
    "ROUGE-1": "lexical", "ROUGE-2": "lexical", "ROUGE-4": "lexical", "ROUGE-L": "lexical", "METEOR": "lexical",
    "BERTScore-P": "embedding", "BERTScore-R": "embedding", "BERTScore-F1": "embedding",
    "COMET": "model", "BLEURT": "model",
}


def compute_metrics(
    hyps: Sequence[str],
    refs: Sequence[str],
    srcs: Optional[Sequence[str]] = None,
    metrics: Iterable[str] = tuple(METRIC_FUNCS),
    **kwargs,
) -> pd.DataFrame:
    """Trả về DataFrame: mỗi cột là một metric, mỗi dòng là một segment.
    kwargs được chuyển xuống từng metric: tgt_lang, bertscore_model, comet_model, bleurt_model, batch_size."""
    hyps, refs = list(map(str, hyps)), list(map(str, refs))
    srcs = list(map(str, srcs)) if srcs is not None else [""] * len(hyps)
    assert len(hyps) == len(refs) == len(srcs)
    cols: Dict[str, list] = {}
    for name in metrics:
        fn = METRIC_FUNCS[name]
        t0 = time.time()
        try:
            res = fn(hyps, refs, srcs=srcs, **kwargs)
            cols.update(res)
            print(f"  ✓ {name:<10} ({time.time() - t0:5.1f}s) -> {', '.join(res)}")
        except Exception as e:  # thiếu thư viện / thiếu model / OOM ...
            warnings.warn(f"Bỏ qua metric '{name}': {type(e).__name__}: {e}")
            print(f"  ✗ {name:<10} BỎ QUA ({type(e).__name__}: {str(e)[:120]})")
    return pd.DataFrame(cols)


# =============================================================================
# 2. TƯƠNG QUAN: r_hum, r_syn, MC
# =============================================================================
def _spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(stats.spearmanr(x, y).statistic)


def human_correlation(metric_df: pd.DataFrame, human: Sequence[float]) -> pd.DataFrame:
    """r_hum: Spearman giữa từng metric và điểm người chấm (segment-level)."""
    human = np.asarray(human, float)
    rows = []
    for m in metric_df.columns:
        res = stats.spearmanr(metric_df[m].values, human)
        rows.append({"metric": m, "r_hum": res.statistic, "p_hum": res.pvalue})
    return pd.DataFrame(rows).set_index("metric")


def synthetic_correlation(syn_df: pd.DataFrame, metric_cols: Sequence[str],
                          item_col: str = "item_id", level_col: str = "level") -> pd.DataFrame:
    """r_syn: tương quan giữa điểm metric và chất lượng tổng hợp (= -level).

    Trả về 2 biến thể:
      * r_syn        : 'grouped' — tính Spearman trong từng item (6 bản của cùng 1 câu) rồi lấy trung bình.
                       Loại bỏ ảnh hưởng độ khó khác nhau giữa các câu -> biến thể chính.
      * r_syn_pooled : gộp toàn bộ (item, level) rồi tính 1 Spearman.
    """
    quality = -syn_df[level_col].astype(float)
    rows = []
    for m in metric_cols:
        per_item = [
            _spearman(g[m].values, -g[level_col].values)
            for _, g in syn_df.groupby(item_col) if len(g) >= 3
        ]
        rows.append({
            "metric": m,
            "r_syn": float(np.nanmean(per_item)),
            "r_syn_pooled": _spearman(syn_df[m].values, quality.values),
        })
    return pd.DataFrame(rows).set_index("metric")


def meta_correlation(r_hum: pd.Series, r_syn: pd.Series) -> Dict[str, float]:
    """MC: tương quan giữa vector r_hum và vector r_syn (mỗi phần tử = 1 metric)."""
    df = pd.concat([r_hum.rename("h"), r_syn.rename("s")], axis=1).dropna()
    sp = stats.spearmanr(df.h, df.s)
    pe = stats.pearsonr(df.h, df.s)
    kt = stats.kendalltau(df.h, df.s)
    return {
        "n_metrics": len(df),
        "MC_spearman": float(sp.statistic), "p_spearman": float(sp.pvalue),
        "MC_pearson": float(pe.statistic), "p_pearson": float(pe.pvalue),
        "MC_kendall": float(kt.statistic), "p_kendall": float(kt.pvalue),
    }


def bootstrap_mc(metric_df: pd.DataFrame, human: Sequence[float], syn_df: pd.DataFrame,
                 metric_cols: Sequence[str], n_boot: int = 1000, seed: int = 0,
                 item_col: str = "item_id", syn_variant: str = "r_syn") -> Dict[str, float]:
    """Khoảng tin cậy 95% cho MC (Spearman) bằng bootstrap trên segment.
    Giả định: dòng i của metric_df ứng với item_id == i trong syn_df (cùng tập câu)."""
    rng = np.random.default_rng(seed)
    human = np.asarray(human, float)
    n = len(human)
    groups = {k: g for k, g in syn_df.groupby(item_col)}
    keys = np.array(sorted(groups))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rh = human_correlation(metric_df.iloc[idx].reset_index(drop=True), human[idx])["r_hum"]
        kidx = rng.choice(keys, len(keys), replace=True)
        boot_syn = pd.concat([groups[k].assign(**{item_col: j}) for j, k in enumerate(kidx)])
        rs = synthetic_correlation(boot_syn, metric_cols, item_col=item_col)[syn_variant]
        cols = [c for c in metric_cols if c in rh.index]
        vals.append(_spearman(rh[cols].values, rs[cols].values))
    vals = np.array(vals, float)
    return {"MC_mean": float(np.nanmean(vals)),
            "CI95_low": float(np.nanpercentile(vals, 2.5)),
            "CI95_high": float(np.nanpercentile(vals, 97.5))}


def bootstrap_mc_multi(metric_df: pd.DataFrame, human: Sequence[float], syn_dfs: Dict[str, pd.DataFrame],
                       metric_cols: Sequence[str], n_boot: int = 1000, seed: int = 0,
                       item_col: str = "item_id", syn_variant: str = "r_syn") -> pd.DataFrame:
    """Bootstrap MC cho nhiều bộ dữ liệu tổng hợp (vd zero-shot vs few-shot) với CÙNG mẫu resample
    ở mỗi vòng -> so sánh cặp công bằng. Trả về CI95 cho từng bộ và cho hiệu số (bộ sau − bộ đầu)."""
    rng = np.random.default_rng(seed)
    human = np.asarray(human, float)
    n = len(human)
    names = list(syn_dfs)
    groups = {k: {i: g for i, g in df.groupby(item_col)} for k, df in syn_dfs.items()}
    keys = np.arange(n)
    vals = {k: [] for k in names}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rh = human_correlation(metric_df.iloc[idx].reset_index(drop=True), human[idx])["r_hum"]
        kidx = rng.choice(keys, n, replace=True)
        for k in names:
            parts = [groups[k][i].assign(**{item_col: j}) for j, i in enumerate(kidx) if i in groups[k]]
            rs = synthetic_correlation(pd.concat(parts), metric_cols, item_col=item_col)[syn_variant]
            cols = [c for c in metric_cols if c in rh.index]
            vals[k].append(_spearman(rh[cols].values, rs[cols].values))
    rows = []
    for k in names:
        v = np.array(vals[k], float)
        rows.append({"set": k, "MC_mean": np.nanmean(v), "CI95_low": np.nanpercentile(v, 2.5),
                     "CI95_high": np.nanpercentile(v, 97.5)})
    for k in names[1:]:
        d = np.array(vals[k], float) - np.array(vals[names[0]], float)
        rows.append({"set": f"{k} − {names[0]}", "MC_mean": np.nanmean(d), "CI95_low": np.nanpercentile(d, 2.5),
                     "CI95_high": np.nanpercentile(d, 97.5), "P(diff>0)": float(np.nanmean(d > 0))})
    return pd.DataFrame(rows).set_index("set")


def level_monotonicity(syn_df: pd.DataFrame, metric_cols: Sequence[str], level_col="level") -> pd.DataFrame:
    """Kiểm tra sanity: điểm trung bình của metric có giảm dần theo mức hỏng không."""
    means = syn_df.groupby(level_col)[list(metric_cols)].mean().T
    means["monotonic_decreasing"] = means.apply(lambda r: bool(np.all(np.diff(r.values) <= 1e-9)), axis=1)
    return means


# =============================================================================
# 3. LLM CLIENT (dùng chung cho làm hỏng câu & dịch máy)
# =============================================================================
@dataclass
class LLMConfig:
    """provider:
        'ollama'    – (MẶC ĐỊNH) model chạy local bằng Ollama, miễn phí, không cần API key.
                      Cần: cài Ollama, `ollama pull <model>`, Ollama đang chạy ở http://localhost:11434
        'openai'    – OpenAI API (OPENAI_API_KEY)
        'anthropic' – Claude API (ANTHROPIC_API_KEY)
        'gemini'    – Google Gemini qua endpoint tương thích OpenAI (GEMINI_API_KEY)
        'openai_compat' – bất kỳ server tương thích OpenAI (vLLM, Ollama, Groq, ...) qua base_url
    Không bao giờ ghi API key vào notebook: đặt qua biến môi trường hoặc file .env."""
    provider: str = os.getenv("LLM_PROVIDER", "ollama")
    model: str = os.getenv("LLM_MODEL", "qwen2.5:7b")
    base_url: Optional[str] = os.getenv("LLM_BASE_URL")
    api_key_env: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 2048
    max_workers: int = 8
    max_retries: int = 5


OLLAMA_URL = os.getenv("OLLAMA_HOST_URL", "http://localhost:11434")


def check_ollama(model: str, url: str = OLLAMA_URL) -> None:
    """Báo lỗi dễ hiểu nếu Ollama chưa chạy hoặc model chưa được pull."""
    import urllib.request
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=5) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
    except Exception as e:
        raise RuntimeError(f"Không kết nối được Ollama tại {url} ({type(e).__name__}). "
                           "Hãy cài Ollama (https://ollama.com) và chạy `ollama serve`.") from e
    want = model if ":" in model else model + ":latest"
    if want not in names:
        raise RuntimeError(f"Ollama chưa có model '{model}'. Chạy: ollama pull {model}\n"
                           f"Các model đang có: {names or '(trống)'}")


def ollama_unload(model: str, url: str = OLLAMA_URL) -> None:
    """Giải phóng VRAM: yêu cầu Ollama bỏ model khỏi GPU ngay (thay vì giữ 5 phút).
    Gọi sau khi LLM xong việc, trước khi tính COMET/BERTScore/BLEURT để tránh hết bộ nhớ GPU."""
    import urllib.request
    try:
        req = urllib.request.Request(url.rstrip("/") + "/api/generate", method="POST",
                                     data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
        print(f"✓ Đã giải phóng '{model}' khỏi GPU")
    except Exception as e:
        print(f"(không giải phóng được model Ollama: {type(e).__name__})")


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        p = cfg.provider
        if p == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.getenv(cfg.api_key_env or "ANTHROPIC_API_KEY"))
        else:
            if p == "ollama":   # kiểm tra trước để báo lỗi dễ hiểu
                u = cfg.base_url or OLLAMA_URL
                check_ollama(cfg.model, u[:-3] if u.rstrip("/").endswith("/v1") else u)
            from openai import OpenAI   # Ollama dùng endpoint tương thích OpenAI -> vẫn cần gói `openai`
            base_url, key_env = cfg.base_url, cfg.api_key_env
            if p == "gemini":
                base_url = base_url or "https://generativelanguage.googleapis.com/v1beta/openai/"
                key_env = key_env or "GEMINI_API_KEY"
            elif p == "openai":
                key_env = key_env or "OPENAI_API_KEY"
            elif p == "ollama":
                base_url = base_url or OLLAMA_URL + "/v1"
                key_env = key_env or "LLM_API_KEY"
            else:  # openai_compat (vllm/groq/...)
                key_env = key_env or "LLM_API_KEY"
            self._client = OpenAI(base_url=base_url, api_key=os.getenv(key_env) or "EMPTY")

    # Provider hỗ trợ "JSON mode" (ép model chỉ sinh JSON hợp lệ, tự escape dấu " trong chuỗi)
    JSON_MODE_PROVIDERS = ("ollama", "openai")

    def chat(self, system: str, user: str, json_mode: bool = False,
             temperature: Optional[float] = None) -> str:
        temp = self.cfg.temperature if temperature is None else temperature
        last_err = None
        extra = ({"response_format": {"type": "json_object"}}
                 if json_mode and self.cfg.provider in self.JSON_MODE_PROVIDERS else {})
        for attempt in range(self.cfg.max_retries):
            try:
                if self.cfg.provider == "anthropic":
                    r = self._client.messages.create(
                        model=self.cfg.model, system=system, max_tokens=self.cfg.max_tokens,
                        temperature=temp,
                        messages=[{"role": "user", "content": user}])
                    return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
                r = self._client.chat.completions.create(
                    model=self.cfg.model, temperature=temp, max_tokens=self.cfg.max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
                return r.choices[0].message.content or ""
            except Exception as e:
                last_err = e
                time.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError(f"LLM call failed after {self.cfg.max_retries} retries: {last_err}")


class JsonlCache:
    """Cache kết quả gọi LLM ra file JSONL -> chạy lại notebook không tốn tiền API."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: Dict[str, dict] = {}
        if self.path.exists():
            bad = 0
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:  # dòng cụt do tắt máy/ngắt đúng lúc đang ghi -> câu đó sinh lại
                        bad += 1
                        continue
                    self.data[rec["key"]] = rec["value"]
            if bad:
                warnings.warn(f"{self.path.name}: bỏ qua {bad} dòng hỏng (sẽ sinh lại các câu đó).")

    @staticmethod
    def make_key(*parts) -> str:
        return hashlib.sha1("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


# =============================================================================
# 4. LÀM HỎNG BẢN DỊCH THEO 6 MỨC
# =============================================================================
LEVEL_SPECS = {
    0: "NO ERRORS. A fluent, fully accurate rewrite that preserves 100% of the meaning "
       "(light rewording or reordering only; every fact, number, name and nuance kept).",
    1: "VERY MINOR. Exactly one tiny error that barely affects understanding "
       "(e.g. a wrong punctuation mark, a slightly unnatural word choice, or a small agreement/inflection error).",
    2: "MINOR. Two or three minor errors (awkward word choice, small grammar mistakes, a slightly off "
       "terminology), but the full meaning is still recoverable.",
    3: "MAJOR. One clear meaning error: e.g. mistranslate a key word, change a number/date/name, "
       "or omit an important phrase. The rest stays correct and fluent.",
    4: "SEVERE. Several major errors: multiple meaning changes, omissions and/or unsupported additions. "
       "A reader would get a substantially wrong idea of the content.",
    5: "CRITICAL. The sentence is largely wrong: most content is mistranslated, negated or replaced; "
       "only the general topic or a few words remain. It may still look fluent.",
}

CORRUPT_SYSTEM = (
    "You are a translation-quality researcher creating controlled synthetic test data for evaluating "
    "machine-translation metrics. You rewrite a correct translation into versions with precisely "
    "controlled amounts of translation errors. You always write in the target language and output only JSON."
)

CORRUPT_PROMPT_VERSION = "v2"
CORRUPT_MODES = ("zero", "few")


def load_fewshot_examples(path: str | Path) -> List[dict]:
    """Đọc ví dụ few-shot do người dùng tự viết (xem prompts/fewshot_vi_en.json).
    Mỗi ví dụ: {"src": ..., "ref": ..., "levels": {"<mức>": "<câu hỏng mẫu>", ...}}
    Không cần đủ 6 mức — chỉ những mức có ví dụ mới được đưa vào prompt."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không thấy file ví dụ few-shot: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    raw = obj["examples"] if isinstance(obj, dict) else obj
    out, skipped = [], []
    for i, ex in enumerate(raw):
        src, ref = str(ex.get("src", "")).strip(), str(ex.get("ref", "")).strip()
        levels = {int(k): str(v).strip() for k, v in (ex.get("levels") or {}).items() if str(v).strip()}
        # Chỗ trống 'TODO' = chưa viết xong -> bỏ qua (không dừng), để các ví dụ đã viết vẫn dùng được
        if "TODO" in src or "TODO" in ref:
            skipped.append(i + 1)
            continue
        levels = {k: v for k, v in levels.items() if "TODO" not in v}
        if not levels:
            skipped.append(i + 1)
            continue
        if not src or not ref:
            raise ValueError(f"{path}: ví dụ #{i + 1} cần đủ 'src', 'ref' và ít nhất 1 mức trong 'levels'.")
        bad = [k for k in levels if k not in range(N_LEVELS)]
        if bad:
            raise ValueError(f"{path}: ví dụ #{i + 1} có mức không hợp lệ {bad} (chỉ 0–{N_LEVELS - 1}).")
        out.append({"src": src, "ref": ref, "levels": dict(sorted(levels.items()))})
    if skipped:
        print(f"ℹ Bỏ qua {len(skipped)} ví dụ còn 'TODO' (chưa viết xong): #{skipped}")
    if not out:
        raise ValueError(f"{path}: chưa có ví dụ nào viết xong (mọi ví dụ đều còn 'TODO' hoặc trống).")
    covered = sorted({k for ex in out for k in ex["levels"]})
    print(f"✓ {len(out)} ví dụ few-shot | các mức có ví dụ: {covered}")
    return out


def _format_fewshot(examples: Sequence[dict], src_lang: str, tgt_lang: str) -> str:
    parts = ["Here are reference examples written by the researchers showing what some severity levels "
             "should look like (not every level is illustrated). Follow the same style and degree of damage:\n"]
    for i, ex in enumerate(examples, 1):
        parts.append(f"### Example {i}")
        parts.append(f"Source ({LANG_NAMES.get(src_lang, src_lang)}): {ex['src']}")
        parts.append(f"Correct translation ({LANG_NAMES.get(tgt_lang, tgt_lang)}): {ex['ref']}")
        for k, v in ex["levels"].items():
            parts.append(f"Level {k}: {v}")
        parts.append("")
    return "\n".join(parts) + "\n"


def _corrupt_user_prompt(src: str, ref: str, src_lang: str, tgt_lang: str,
                         examples: Optional[Sequence[dict]] = None) -> str:
    """zero-shot: chỉ có định nghĩa 6 mức (LEVEL_SPECS).
    few-shot : giống hệt zero-shot + thêm các câu mẫu do người dùng viết. Hai chế độ chỉ khác nhau đúng
               ở phần ví dụ, để so sánh công bằng."""
    levels = "\n".join(f'  "{k}": {v}' for k, v in LEVEL_SPECS.items())
    shots = _format_fewshot(examples, src_lang, tgt_lang) if examples else ""
    return (
        f"Produce {N_LEVELS} versions of a correct translation, written in "
        f"{LANG_NAMES.get(tgt_lang, tgt_lang)}, one per severity level. Quality must strictly decrease "
        f"from level 0 to level 5, and each level must be clearly worse than the previous one:\n{levels}\n\n"
        + shots +
        "### Now your task\n"
        f"Source ({LANG_NAMES.get(src_lang, src_lang)}):\n{src}\n\n"
        f"Correct translation ({LANG_NAMES.get(tgt_lang, tgt_lang)}):\n{ref}\n\n"
        "Keep roughly the same length and register as the correct translation. "
        'Return ONLY a JSON object with keys "0","1","2","3","4","5" mapping to the rewritten strings.'
    )


def _parse_levels(text: str) -> Optional[Dict[int, str]]:
    """Đọc {"0": ..., "5": ...} từ câu trả lời của LLM.
    Bước 1: json.loads bình thường. Bước 2 (dự phòng): model nhỏ hay chép nguyên dấu " của câu đích vào
    chuỗi mà không escape (vd câu trích dẫn '"It was ...," recalled Jobs.') -> JSON hỏng. Khi đó đọc theo
    từng dòng `"k": "...."`, lấy từ dấu " mở đầu tới dấu " CUỐI CÙNG trên dòng."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    out = None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            out = {int(k): str(v).strip() for k, v in obj.items() if str(k).strip().isdigit()}
    except Exception:
        out = {}
        for line in m.group(0).splitlines():
            g = re.match(r'\s*"(\d)"\s*:\s*"(.*)"\s*,?\s*$', line)
            if g:
                out[int(g.group(1))] = g.group(2).replace('\\"', '"').strip()
    if out and all(k in out and out[k] for k in range(N_LEVELS)):
        return out
    return None


def _degenerate_levels(levels: Dict[int, str], ref: str) -> Optional[str]:
    """Phát hiện kết quả 'làm hỏng' vô dụng (model nhỏ đôi khi chỉ chép lại câu đích).
    Trả về lý do nếu hỏng, None nếu dùng được."""
    norm = lambda t: re.sub(r"[\W_]+", " ", t.lower()).strip()
    vs = [norm(levels[k]) for k in range(N_LEVELS)]
    if len(set(vs)) < 4:
        return f"chỉ có {len(set(vs))}/6 phiên bản khác nhau"
    if vs[N_LEVELS - 1] == norm(ref):
        return "mức 5 giống hệt câu đích"
    return None


FEWSHOT_K = 8   # số ví dụ few-shot đưa vào MỖI prompt (chọn từ kho ví dụ)


def _same_text(ex: dict, src: str, ref: str) -> bool:
    return ex["src"].strip() == src.strip() or ex["ref"].strip() == ref.strip()


def select_fewshot(pool: Sequence[dict], src: str, ref: str, k: Optional[int] = FEWSHOT_K,
                   seed: int = 0) -> List[dict]:
    """Chọn k ví dụ few-shot cho MỘT câu, từ kho `pool`.
    - Cố định theo (seed, câu): chạy lại ra đúng bộ ví dụ cũ -> cache dùng lại được, kết quả tái lập.
    - Câu khác nhau dùng bộ ví dụ khác nhau -> cả kho được dùng trên toàn tập, mà prompt vẫn ngắn
      (mô hình nhỏ như qwen2.5:7b chỉ có ngữ cảnh ~4k token; 77 ví dụ ~11.6k token sẽ bị cắt).
    - Ưu tiên phủ đủ các mức có trong kho trước, rồi mới lấy thêm cho đủ k.
    - Không bao giờ chọn ví dụ trùng chính câu đang làm hỏng (tránh rò rỉ).
    k=None hoặc k >= số ví dụ -> dùng cả kho."""
    cand = [ex for ex in pool if not _same_text(ex, src, ref)]
    if k is None or k >= len(cand):
        return cand
    h = int(hashlib.sha1(f"{seed}\x1f{src}\x1f{ref}".encode("utf-8")).hexdigest()[:12], 16)
    order = list(range(len(cand)))
    random.Random(h).shuffle(order)
    all_levels = {lv for ex in cand for lv in ex["levels"]}
    chosen, covered = [], set()
    for i in order:                      # vòng 1: lấy ví dụ góp thêm mức chưa có
        if covered >= all_levels or len(chosen) >= k:
            break
        if set(cand[i]["levels"]) - covered:
            chosen.append(i)
            covered |= set(cand[i]["levels"])
    for i in order:                      # vòng 2: lấy thêm cho đủ k
        if len(chosen) >= k:
            break
        if i not in chosen:
            chosen.append(i)
    return [cand[i] for i in sorted(chosen)]


def drop_leaked_fewshot(pool: Sequence[dict], srcs: Sequence[str], refs: Sequence[str],
                        verbose: bool = True) -> List[dict]:
    """Bỏ khỏi kho các ví dụ có src/ref trùng BẤT KỲ câu nào trong tập đánh giá (rò rỉ few-shot)."""
    eval_src, eval_ref = {s.strip() for s in srcs}, {r.strip() for r in refs}
    leak = [ex for ex in pool if ex["src"].strip() in eval_src or ex["ref"].strip() in eval_ref]
    if leak and verbose:
        print(f"ℹ Bỏ {len(leak)} ví dụ few-shot trùng câu trong tập đánh giá: "
              + "; ".join(ex["src"][:40] for ex in leak[:5]))
    return [ex for ex in pool if ex not in leak]


class LLMCorruptor:
    """mode='zero': chỉ dùng định nghĩa 6 mức. mode='few': thêm ví dụ few-shot (fewshot_examples
    là list từ load_fewshot_examples() hoặc đường dẫn file JSON). Mỗi câu chỉ nhận `fewshot_k` ví dụ
    chọn từ kho bằng select_fewshot() (cố định theo seed + câu); fewshot_k=None -> đưa cả kho vào prompt."""

    def __init__(self, client: LLMClient, cache_path: str | Path, src_lang: str, tgt_lang: str,
                 mode: str = "zero", fewshot_examples=None, fewshot_k: Optional[int] = FEWSHOT_K,
                 seed: int = 0):
        if mode not in CORRUPT_MODES:
            raise ValueError(f"mode phải là một trong {CORRUPT_MODES}")
        self.client, self.src_lang, self.tgt_lang, self.mode = client, src_lang, tgt_lang, mode
        if mode == "few":
            if fewshot_examples is None:
                raise ValueError("mode='few' cần fewshot_examples (list hoặc đường dẫn file JSON)")
            if isinstance(fewshot_examples, (str, Path)):
                fewshot_examples = load_fewshot_examples(fewshot_examples)
            self.examples = list(fewshot_examples)
        else:
            self.examples = []
        self.fewshot_k, self.seed = fewshot_k, seed
        self.cache = JsonlCache(cache_path)

    def shots_for(self, src: str, ref: str) -> List[dict]:
        """Các ví dụ few-shot thực sự đưa vào prompt của câu này ([] ở chế độ zero)."""
        return select_fewshot(self.examples, src, ref, self.fewshot_k, self.seed) if self.examples else []

    def corrupt_one(self, src: str, ref: str) -> Dict[int, str]:
        shots = self.shots_for(src, ref)
        # Khoá cache gồm đúng các ví dụ của câu này: sửa/đổi ví dụ -> tự sinh lại, không dùng nhầm kết quả cũ
        shots_sig = hashlib.sha1(json.dumps(shots, ensure_ascii=False, sort_keys=True)
                                 .encode("utf-8")).hexdigest()[:12]
        key = JsonlCache.make_key(CORRUPT_PROMPT_VERSION, self.client.cfg.provider, self.client.cfg.model,
                                  self.src_lang, self.tgt_lang, self.mode, shots_sig, src, ref)
        hit = self.cache.get(key)
        if hit:
            hit = {int(k): v for k, v in hit.items()}
            if not _degenerate_levels(hit, ref):   # kết quả cũ bị hỏng (chép lại câu đích) -> sinh lại
                return hit
        user = _corrupt_user_prompt(src, ref, self.src_lang, self.tgt_lang, shots)
        why = "không trả về JSON hợp lệ"
        # Thử lại với nhiệt độ tăng dần: cùng nhiệt độ thấp thì model hay lặp lại đúng câu trả lời lỗi cũ
        base_t = self.client.cfg.temperature
        for temp in (base_t, max(base_t, 0.7), max(base_t, 1.0)):
            parsed = _parse_levels(self.client.chat(CORRUPT_SYSTEM, user, json_mode=True, temperature=temp))
            if not parsed:
                why = "không trả về JSON hợp lệ"
                continue
            bad = _degenerate_levels(parsed, ref)
            if bad:
                why = "làm hỏng không đạt (" + bad + ")"
                continue
            self.cache.put(key, {str(k): v for k, v in parsed.items()})
            return parsed
        raise ValueError(f"LLM {why} cho câu: " + ref[:80])

    def corrupt(self, srcs: Sequence[str], refs: Sequence[str], save_every: Optional[int] = None,
                on_save: Optional[Callable[[pd.DataFrame], None]] = None) -> pd.DataFrame:
        """save_every + on_save: cứ xong thêm `save_every` câu thì gọi on_save(bảng các câu đã xong) -> lưu tạm CSV."""
        if self.examples:
            # Ví dụ trùng BẤT KỲ câu nào trong tập đánh giá -> bỏ khỏi kho (không chỉ khỏi chính câu đó),
            # để LLM không bao giờ thấy trước câu hỏng mẫu của câu sẽ được đánh giá.
            self.examples = drop_leaked_fewshot(self.examples, srcs, refs)
            k = "cả kho" if self.fewshot_k is None or self.fewshot_k >= len(self.examples) else self.fewshot_k
            print(f"✓ Few-shot: kho {len(self.examples)} ví dụ, mỗi câu dùng {k} ví dụ (seed={self.seed})")
        return _run_corruption(self.corrupt_one, srcs, refs, self.client.cfg.max_workers, save_every, on_save)


class RuleCorruptor:
    """Bộ làm hỏng KHÔNG cần LLM (dựa trên luật) — chỉ dùng để DRY-RUN kiểm tra code.
    Mức k áp dụng k phép biến đổi ngẫu nhiên (xoá từ, đảo từ, thay số, thay từ lạ...)."""

    def __init__(self, seed: int = 0, vocab: Optional[Sequence[str]] = None):
        self.rng = random.Random(seed)
        self.vocab = list(vocab or ["thing", "very", "never", "house", "blue", "seven", "yesterday"])

    def _ops(self, toks: List[str], n_ops: int) -> List[str]:
        toks = toks[:]
        for _ in range(n_ops):
            if len(toks) < 2:
                toks.append(self.rng.choice(self.vocab))
                continue
            op = self.rng.choice(["drop", "swap", "replace", "number", "dup"])
            i = self.rng.randrange(len(toks))
            if op == "drop":
                k = max(1, len(toks) // 8)
                del toks[i:i + k]
            elif op == "swap":
                j = self.rng.randrange(len(toks))
                toks[i], toks[j] = toks[j], toks[i]
            elif op == "replace":
                toks[i] = self.rng.choice(self.vocab)
            elif op == "number":
                toks[i] = str(self.rng.randint(2, 999))
            else:
                toks.insert(i, toks[i])
        return toks

    def corrupt_one(self, src: str, ref: str) -> Dict[int, str]:
        toks = ref.split()
        out = {0: ref}
        n_ops = [0, 1, 2, 4, 7, 11]
        for lvl in range(1, N_LEVELS):
            out[lvl] = " ".join(self._ops(toks, max(n_ops[lvl], int(n_ops[lvl] * len(toks) / 20))))
        return out

    def corrupt(self, srcs, refs, save_every: Optional[int] = None, on_save=None) -> pd.DataFrame:
        return _run_corruption(self.corrupt_one, srcs, refs, 1, save_every, on_save)


def _corruption_frame(results: Dict[int, Dict[int, str]], srcs, refs) -> pd.DataFrame:
    rows = [{"item_id": i, "level": lvl, "src": srcs[i], "ref": refs[i], "hyp": txt}
            for i in sorted(results) for lvl, txt in sorted(results[i].items())]
    return pd.DataFrame(rows, columns=["item_id", "level", "src", "ref", "hyp"])


def _run_corruption(fn, srcs, refs, max_workers: int, save_every: Optional[int] = None,
                    on_save: Optional[Callable[[pd.DataFrame], None]] = None) -> pd.DataFrame:
    """Trả về DataFrame dạng dài: item_id, level, src, ref, hyp (bản đã làm hỏng).
    save_every/on_save: cứ thêm `save_every` câu làm hỏng xong thì gọi on_save(bảng các câu đã xong tới lúc đó).
    Lỗi khi lưu tạm chỉ cảnh báo, không làm dừng việc sinh câu."""
    srcs, refs = list(srcs), list(refs)
    results: Dict[int, Dict[int, str]] = {}
    failed = []
    last_saved = 0

    def _save():
        try:
            on_save(_corruption_frame(results, srcs, refs))
        except Exception as e:  # vd file đang bị khoá -> lần lưu sau thử lại
            warnings.warn(f"Lưu tạm thất bại ({type(e).__name__}: {e})")

    try:
        from tqdm.auto import tqdm
    except Exception:  # pragma: no cover
        tqdm = lambda x, **k: x  # noqa: E731
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(fn, s, r): i for i, (s, r) in enumerate(zip(srcs, refs))}
        for f in tqdm(as_completed(futs), total=len(futs), desc="corrupting"):
            i = futs[f]
            try:
                results[i] = f.result()
            except Exception as e:
                failed.append(i)
                warnings.warn(f"item {i} lỗi: {e}")
                continue
            if (on_save and save_every and len(results) - last_saved >= save_every
                    and len(results) + len(failed) < len(futs)):   # câu cuối: bản đầy đủ do bên gọi tự lưu
                _save()
                last_saved = len(results)
    if failed:
        print(f"⚠ {len(failed)} câu làm hỏng thất bại, bị loại: {failed[:20]}")
    if not results:
        raise RuntimeError("Tất cả câu đều làm hỏng thất bại — kiểm tra API key, tên model LLM và các cảnh báo phía trên.")
    return _corruption_frame(results, srcs, refs)


# =============================================================================
# 5. DỊCH MÁY (Giai đoạn 2)
# =============================================================================
TRANSLATE_SYSTEM = "You are a professional translator. Output only the translation, nothing else."


def translate_llm(client: LLMClient, texts: Sequence[str], src_lang="vi", tgt_lang="en",
                  cache_path: str | Path = "cache/translate.jsonl") -> List[str]:
    cache = JsonlCache(cache_path)

    def one(t):
        key = JsonlCache.make_key("tr", client.cfg.provider, client.cfg.model, src_lang, tgt_lang, t)
        hit = cache.get(key)
        if hit is not None:
            return hit
        out = client.chat(TRANSLATE_SYSTEM,
                          f"Translate the following {LANG_NAMES[src_lang]} text into {LANG_NAMES[tgt_lang]}.\n\n{t}")
        out = out.strip().strip('"').strip()
        cache.put(key, out)
        return out

    with ThreadPoolExecutor(max_workers=client.cfg.max_workers) as ex:
        return list(ex.map(one, texts))


def translate_hf(texts: Sequence[str], model_name: str, batch_size: int = 16,
                 src_code: Optional[str] = None, tgt_code: Optional[str] = None,
                 prefix: str = "", strip_prefix: str = "", max_new_tokens: int = 256) -> List[str]:
    """Dịch bằng model seq2seq trên HuggingFace.
    Ví dụ:
      - 'Helsinki-NLP/opus-mt-vi-en'
      - 'facebook/nllb-200-distilled-600M' (src_code='vie_Latn', tgt_code='eng_Latn')
      - 'VietAI/envit5-translation'         (prefix='vi: ', strip_prefix='en: ')"""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    dev = _device()
    tok = AutoTokenizer.from_pretrained(model_name, **({"src_lang": src_code} if src_code else {}))
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(dev).eval()
    gen_kw = {"max_new_tokens": max_new_tokens, "num_beams": 4}
    if tgt_code:
        gen_kw["forced_bos_token_id"] = tok.convert_tokens_to_ids(tgt_code)
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [prefix + t for t in texts[i:i + batch_size]]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
            gen = mdl.generate(**enc, **gen_kw)
            dec = tok.batch_decode(gen, skip_special_tokens=True)
            outs.extend(d[len(strip_prefix):].strip() if strip_prefix and d.startswith(strip_prefix) else d.strip()
                        for d in dec)
    del mdl
    if dev == "cuda":
        torch.cuda.empty_cache()
    return outs


# =============================================================================
# 6. ĐIỂM NGƯỜI CHẤM & IAA (Giai đoạn 2)
# =============================================================================
def krippendorff_alpha_interval(ratings: np.ndarray) -> float:
    """Krippendorff's alpha (thang interval). ratings: [n_annotators, n_items], NaN = thiếu."""
    R = np.asarray(ratings, float)
    pairs_d, n_pairable = [], 0
    values_all = []
    Do_num = 0.0
    for j in range(R.shape[1]):
        v = R[:, j][~np.isnan(R[:, j])]
        m = len(v)
        if m < 2:
            continue
        values_all.extend(v)
        diff = (v[:, None] - v[None, :]) ** 2
        Do_num += diff.sum() / (m - 1)
        n_pairable += m
    if n_pairable < 2:
        return np.nan
    values_all = np.array(values_all)
    Do = Do_num / n_pairable
    De = ((values_all[:, None] - values_all[None, :]) ** 2).sum() / (n_pairable * (n_pairable - 1))
    return float(1 - Do / De) if De > 0 else np.nan


def icc(ratings: np.ndarray) -> Dict[str, float]:
    """ICC(2,1) và ICC(2,k) — two-way random, absolute agreement. ratings: [n_items, k_raters], không NaN."""
    Y = np.asarray(ratings, float)
    n, k = Y.shape
    gm = Y.mean()
    ssr = k * ((Y.mean(1) - gm) ** 2).sum()
    ssc = n * ((Y.mean(0) - gm) ** 2).sum()
    sse = ((Y - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc2k = (msr - mse) / (msr + (msc - mse) / n)
    return {"ICC(2,1)": float(icc21), "ICC(2,k)": float(icc2k)}


def inter_annotator_agreement(wide: pd.DataFrame) -> Dict[str, object]:
    """wide: index = item, cột = annotator, giá trị = điểm."""
    out = {"n_items": int(len(wide)), "n_annotators": int(wide.shape[1])}
    out["krippendorff_alpha_interval"] = krippendorff_alpha_interval(wide.T.values)
    full = wide.dropna()
    if full.shape[1] >= 2 and len(full) >= 3:
        out.update(icc(full.values))
    pw = []
    cols = list(wide.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            d = wide[[cols[i], cols[j]]].dropna()
            pw.append({"a": cols[i], "b": cols[j], "n": len(d),
                       "spearman": stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1]).statistic,
                       "pearson": stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1]).statistic})
    out["pairwise"] = pd.DataFrame(pw)
    out["mean_pairwise_spearman"] = float(out["pairwise"]["spearman"].mean()) if pw else np.nan
    return out


def _norm_text(x) -> str:
    """So khớp câu nguồn: chuẩn hoá Unicode (NFC) + gộp khoảng trắng (Excel/Mac có thể đổi dạng dấu)."""
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", str(x)).split()) if isinstance(x, str) else ""


def load_annotations(ann_dir: str | Path, item_ids: Sequence[int],
                     annotators: Optional[Sequence[str]] = None, min_scored: int = 1,
                     sources: Optional[Mapping[int, str]] = None):
    """Đọc phiếu do tool chấm điểm (annotation_tool/server.py) ghi ra: <ann_dir>/phase2_<tên>.csv.

    Trả về (wide, comments):
      wide     : index = item_id, cột = người chấm, giá trị = điểm 0–100 (NaN = chưa chấm)
      comments : bảng dài (item_id, annotator, comment) các ghi chú khác rỗng
    annotators=None -> lấy tất cả người chấm có file; bỏ người có < min_scored câu đã chấm.
    sources (item_id -> câu tiếng Việt): nếu truyền vào, với mỗi câu ĐÃ CHẤM, cột source_vi trong phiếu phải
      trùng câu nguồn hiện tại; khác -> ValueError (phiếu làm trên file items cũ -> điểm sẽ bị ghép nhầm câu)."""
    ann_dir = Path(ann_dir)
    names = annotators or sorted(p.stem[len("phase2_"):] for p in ann_dir.glob("phase2_*.csv"))
    scores, notes = {}, []
    for a in names:
        p = ann_dir / f"phase2_{a}.csv"
        if not p.exists():
            print(f"• {a}: chưa có file {p}")
            continue
        d = pd.read_csv(p, encoding="utf-8-sig", sep=None, engine="python", dtype=str)  # tự nhận ',' hoặc ';'
        s = pd.to_numeric(d["score_0_100"].str.replace(",", ".", regex=False), errors="coerce")
        bad = s[(s < 0) | (s > 100)]
        if not bad.empty:
            raise ValueError(f"{a}: điểm ngoài khoảng 0–100 ở item {d.item_id[bad.index].tolist()}")
        if s.notna().sum() < min_scored:
            print(f"• {a}: mới chấm {s.notna().sum()} câu -> bỏ qua")
            continue
        if sources is not None and "source_vi" in d:
            ids = d.item_id.astype(int)
            chk = s.notna() & ids.isin(sources.keys())
            lech = [int(i) for i, v in zip(ids[chk], d.source_vi[chk])
                    if _norm_text(v) != _norm_text(sources[int(i)])]
            if lech:
                raise ValueError(
                    f"{a}: {len(lech)}/{int(chk.sum())} câu đã chấm có source_vi KHÁC câu nguồn hiện tại "
                    f"(vd item {lech[:8]}). Phiếu {p.name} có vẻ được chấm trên file phase2_items.csv cũ "
                    f"-> điểm sẽ bị ghép nhầm câu. Hỏi lại người chấm đã dùng file items nào, hoặc bỏ phiếu "
                    f"này ra khỏi {ann_dir} / khỏi ANNOTATORS.")
        scores[a] = pd.Series(s.values, index=d.item_id.astype(int))
        if "comment" in d:
            for iid, c in zip(d.item_id.astype(int), d.comment.fillna("")):
                if c.strip():
                    notes.append({"item_id": iid, "annotator": a, "comment": c.strip()})
    wide = pd.DataFrame(scores).reindex(list(item_ids))
    wide.index.name = "item_id"
    return wide, pd.DataFrame(notes, columns=["item_id", "annotator", "comment"])


def aggregate_human_scores(wide: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hoá z-score theo từng annotator (như WMT) rồi lấy trung bình."""
    z = (wide - wide.mean()) / wide.std(ddof=0)
    return pd.DataFrame({"human_raw": wide.mean(axis=1), "human_z": z.mean(axis=1)})


# =============================================================================
# 7. TIỆN ÍCH VẼ
# =============================================================================
def plot_mc(table: pd.DataFrame, title: str, x="r_hum", y="r_syn", ax=None):
    import matplotlib.pyplot as plt
    colors = {"lexical": "#4C72B0", "embedding": "#55A868", "model": "#C44E52"}
    ax = ax or plt.subplots(figsize=(7, 6))[1]
    for m, r in table.iterrows():
        fam = METRIC_FAMILY.get(m, "lexical")
        ax.scatter(r[x], r[y], s=70, color=colors[fam], label=fam, edgecolor="k", zorder=3)
        ax.annotate(m, (r[x], r[y]), textcoords="offset points", xytext=(5, 4), fontsize=9)
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax.legend(uniq.values(), uniq.keys(), title="Nhóm metric")
    ax.set_xlabel(f"{x}  (Spearman với điểm người chấm)")
    ax.set_ylabel(f"{y}  (Spearman với mức hỏng tổng hợp)")
    ax.set_title(title)
    ax.grid(alpha=.3)
    return ax


def plot_levels(syn_df: pd.DataFrame, metric_cols: Sequence[str], title=""):
    import matplotlib.pyplot as plt
    means = syn_df.groupby("level")[list(metric_cols)].mean()
    norm = (means - means.min()) / (means.max() - means.min()).replace(0, 1)
    ax = norm.plot(marker="o", figsize=(9, 5), colormap="tab20")
    ax.set_xlabel("Mức làm hỏng (0 = không lỗi, 5 = hỏng nặng)")
    ax.set_ylabel("Điểm trung bình (min-max chuẩn hoá theo metric)")
    ax.set_title(title or "Điểm metric theo mức làm hỏng")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=.3)
    plt.tight_layout()
    return ax


# =============================================================================
# 8. SELF-TEST: kiểm tra logic tính toán với dữ liệu biết trước đáp án
# =============================================================================
def self_test(verbose: bool = True) -> None:
    rng = np.random.default_rng(0)
    n = 300
    human = rng.normal(size=n)
    mdf = pd.DataFrame({"perfect": human, "anti": -human, "noise": rng.normal(size=n)})
    rh = human_correlation(mdf, human)["r_hum"]
    assert abs(rh["perfect"] - 1) < 1e-9 and abs(rh["anti"] + 1) < 1e-9 and abs(rh["noise"]) < 0.2

    rows = []
    for i in range(50):
        for lvl in range(N_LEVELS):
            rows.append({"item_id": i, "level": lvl, "perfect": -lvl + rng.normal() * 1e-3,
                         "anti": lvl, "noise": rng.normal()})
    syn = pd.DataFrame(rows)
    rs = synthetic_correlation(syn, ["perfect", "anti", "noise"])
    assert rs.loc["perfect", "r_syn"] > 0.99 and rs.loc["anti", "r_syn"] < -0.99
    assert abs(rs.loc["noise", "r_syn"]) < 0.2

    mc = meta_correlation(pd.Series([.1, .5, .9]), pd.Series([.2, .4, .8]))
    assert abs(mc["MC_spearman"] - 1) < 1e-9
    mc = meta_correlation(pd.Series([.1, .5, .9]), pd.Series([.8, .4, .2]))
    assert abs(mc["MC_spearman"] + 1) < 1e-9

    # IAA: 2 người chấm giống hệt -> alpha = 1
    A = rng.uniform(0, 100, size=40)
    assert abs(krippendorff_alpha_interval(np.vstack([A, A])) - 1) < 1e-9
    assert abs(icc(np.c_[A, A])["ICC(2,1)"] - 1) < 1e-9
    # Kiểm tra alpha với ví dụ kinh điển (Krippendorff 2011, interval): ~0.849
    data = np.array([
        [1, 2, 3, 3, 2, 1, 4, 1, 2, np.nan, np.nan, np.nan],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, np.nan, 3],
        [np.nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, np.nan],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, np.nan],
    ])
    a = krippendorff_alpha_interval(data)
    assert abs(a - 0.849) < 0.01, a
    if verbose:
        print("✓ self_test passed: r_hum, r_syn, MC, Krippendorff alpha, ICC đều cho đáp án đúng.")
