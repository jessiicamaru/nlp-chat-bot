"""
exp_orthography.py — Chuẩn hóa chính tả (preprocess.normalize_orthography) có đáng bật không?

## Luật quyết định — viết TRƯỚC khi chạy

BẬT nếu trên DEV:
  1. câu MỤC TIÊU trả lời ĐÚNG nhiều hơn — dev_chinh_ta (biến thể "hoà", "kĩ"... của
     câu dev) cộng dev_xe (câu hỏi về xe gõ "ô tô" — thêm 28/11/2026 sau khi crawl mục
     Xe, theo review: lần đo đầu chưa có câu nào về xe, tools/build_xe_sets.py);
  2. mọi tập dev còn lại (câu từ khóa, diễn đạt lại, gõ sai, ngoài phạm vi): số câu
     trả lời đúng / bị chặn KHÔNG giảm, số câu trả lời sai KHÔNG tăng.
Sau đó báo cáo MỘT lần trên TEST.

Hai lần đo dùng cùng mã, chỉ bật / tắt cờ chuẩn hóa; index được DỰNG LẠI ở mỗi lần
(không dùng cache) vì chuẩn hóa áp lên cả kho bài.

Chạy:  python tools/exp_orthography.py
"""

import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

import pandas as pd  # noqa: E402

import evaluate  # noqa: E402
import preprocess  # noqa: E402
from config import CORPUS_RAW_PATH  # noqa: E402
from evaluate import fmt_rate, load_split, load_typo_split  # noqa: E402
from retriever import NewsRetriever  # noqa: E402


def measure(flag: bool, df: pd.DataFrame, splits: dict) -> dict:
    preprocess.ORTHOGRAPHY_ENABLED = flag
    for fn in (preprocess._segment_cached, evaluate.prepared, evaluate.retrieval_query):
        fn.cache_clear()
    r = NewsRetriever().fit(df)
    out = {}
    for name, (cases, key, oos) in splits.items():
        ok = wrong = 0
        for c in cases:
            res = r.search(evaluate.retrieval_query(c[key]))
            if not res:
                continue
            if oos:
                wrong += 1                     # câu ngoài phạm vi bị trả lời
            elif res[0].url in set(c["gold_urls"]):
                ok += 1
            else:
                wrong += 1
        out[name] = (ok, wrong, len(cases), oos)
    return out


def show(title, before, after):
    print(f"\n{title}")
    for name in before:
        (o0, w0, n, oos), (o1, w1, _, _) = before[name], after[name]
        if oos:
            print(f"  {name:<24} bị chặn  {n - w0:>3} -> {n - w1:>3} / {n}")
        else:
            print(f"  {name:<24} đúng {o0:>3} -> {o1:>3} / {n:<4} sai {w0:>2} -> {w1:>2}"
                  f"    {fmt_rate(o1, n)}")


def splits_for(split):
    main = load_split(split)
    ct = load_split(f"{split}_chinh_ta")
    xe = load_split(f"{split}_xe")
    return {
        f"{split}_chinh_ta": (ct["retrieval"], "query", False),
        f"{split}_xe — gõ 'ô tô'": ([c for c in xe["retrieval"] if c["style"] == "ô tô"], "query", False),
        f"{split}_xe — đối chứng": ([c for c in xe["retrieval"] if c["style"] != "ô tô"], "query", False),
        f"{split} — câu từ khóa": (main["retrieval"], "query", False),
        f"{split}_paraphrase": (load_split(f"{split}_paraphrase")["retrieval"], "query", False),
        f"{split}_typo": (load_typo_split(split)["retrieval"], "query", False),
        f"{split} — ngoài phạm vi": (main["out_of_scope"] + ct["out_of_scope"], "text", True),
    }


def main() -> int:
    df = pd.read_csv(CORPUS_RAW_PATH).dropna(subset=["title", "text"]).reset_index(drop=True)
    dev, test = splits_for("dev"), splits_for("test")
    d0, d1 = measure(False, df, dev), measure(True, df, dev)
    show("PHA 1 — DEV (TẮT -> BẬT chuẩn hóa chính tả)", d0, d1)
    targets = ["dev_chinh_ta", "dev_xe — gõ 'ô tô'"]
    better = sum(d1[k][0] for k in targets) > sum(d0[k][0] for k in targets)
    no_harm = all(d1[k][0] >= d0[k][0] and d1[k][1] <= d0[k][1] for k in d0 if k not in targets)
    print(f"\n-> QUYẾT ĐỊNH: {'BẬT' if better and no_harm else 'TẮT'} "
          f"(câu biến thể tăng: {better}; không tập nào kém đi: {no_harm})")
    t0, t1 = measure(False, df, test), measure(True, df, test)
    show("PHA 2 — TEST (chỉ báo cáo)", t0, t1)
    preprocess.ORTHOGRAPHY_ENABLED = True
    return 0


if __name__ == "__main__":
    sys.exit(main())
