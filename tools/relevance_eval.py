"""
relevance_eval.py — Đánh giá truy hồi bằng nhãn CHẤM TAY 0/1/2 và Precision@k (Lab 10).

## Vì sao cần

Recall@k / MRR hiện tại dùng nhãn vàng theo URL: mỗi câu hỏi có 1-2 bài "đúng".
Khi kho lớn dần (381 -> 532 bài), bài MỚI về cùng sự việc cũng trả lời đúng câu
hỏi nhưng không nằm trong nhãn, nên bị tính là sai — Recall đo được thấp hơn
thực tế (README, hạn chế #12). Lab 10 đánh giá theo cách khác: người đọc từng
kết quả trong top-k và chấm mức liên quan, rồi tính Precision@k.

## Cách dùng (hai bước)

1. Sinh bảng chấm:
       python tools/relevance_eval.py make
   -> data/eval/relevance_pool.csv: N câu hỏi lấy mẫu CỐ ĐỊNH (seed) từ tập
   TEST, mỗi câu top-5 của bot. Cột relevance_0_1_2:
       2 = trả lời đúng câu hỏi, 1 = liên quan một phần, 0 = không liên quan.
   Bài trùng URL nhãn vàng được ĐIỀN SẴN 2 (đúng theo định nghĩa của tập test).
   Các dòng còn lại để TRỐNG — người chấm tự đọc bài và điền, kèm lý do ngắn.
   KHÔNG suy nhãn từ điểm cosine (Lab 10 nhắc rõ: similarity không phải xác suất đúng).

2. Chấm xong, lưu thành data/eval/relevance_graded.csv rồi:
       python tools/relevance_eval.py score
   -> P@1, P@3, P@5 (liên quan nếu nhãn >= 1), P@k nghiêm (chỉ nhãn 2), và so với
   Recall@k theo URL trên cùng các câu — chênh lệch chính là phần "nhãn vàng cũ".

Chạy lại `make` sẽ GHI ĐÈ relevance_pool.csv nhưng không đụng tới relevance_graded.csv.
"""

import random
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

import pandas as pd  # noqa: E402

from config import CORPUS_RAW_PATH, DATA_DIR  # noqa: E402
from evaluate import load_split, retrieval_query  # noqa: E402
from retriever import NewsRetriever  # noqa: E402

POOL = DATA_DIR / "eval" / "relevance_pool.csv"
GRADED = DATA_DIR / "eval" / "relevance_graded.csv"
N_QUERIES = 30
TOP_K = 5
SEED = 2026
COLS = ["qid", "query", "rank", "url", "title", "category", "published_at", "cosine",
        "is_gold_url", "relevance_0_1_2", "reason"]


def make() -> int:
    df = pd.read_csv(CORPUS_RAW_PATH).dropna(subset=["title", "text"]).reset_index(drop=True)
    retriever = NewsRetriever().fit_cached(df)
    cases = load_split("test")["retrieval"]
    picked = sorted(random.Random(SEED).sample(range(len(cases)), min(N_QUERIES, len(cases))))
    rows = []
    for qid in picked:
        c = cases[qid]
        gold = set(c["gold_urls"])
        for rank, (doc, _, cos) in enumerate(retriever.rank(retrieval_query(c["query"]), top_k=TOP_K), 1):
            r = df.iloc[doc]
            is_gold = r["url"] in gold
            rows.append({
                "qid": qid, "query": c["query"], "rank": rank, "url": r["url"],
                "title": r["title"], "category": r.get("category", ""),
                "published_at": r.get("published_at", ""), "cosine": round(cos, 4),
                "is_gold_url": int(is_gold),
                "relevance_0_1_2": 2 if is_gold else "",
                "reason": "trùng nhãn vàng của tập test" if is_gold else "",
            })
    out = pd.DataFrame(rows, columns=COLS)
    out.to_csv(POOL, index=False, encoding="utf-8-sig")
    blank = int((out["relevance_0_1_2"] == "").sum())
    print(f"Đã ghi {POOL.relative_to(PROJ)}: {len(picked)} câu hỏi x top-{TOP_K} = {len(out)} dòng.")
    print(f"Điền sẵn {len(out) - blank} dòng trùng nhãn vàng (= 2); còn {blank} dòng cần chấm tay.")
    print(f"Chấm xong lưu thành {GRADED.relative_to(PROJ)} rồi chạy: python tools/relevance_eval.py score")
    return 0


def precision_at_k(labels: list[int], k: int, strict: bool = False) -> float:
    """Tỷ lệ kết quả liên quan trong k kết quả đầu (Lab 10, TODO 4)."""
    if len(labels) < k:
        raise ValueError("Cần ít nhất k nhãn để tính Precision@k")
    cut = 2 if strict else 1
    return sum(1 for x in labels[:k] if x >= cut) / k


def score() -> int:
    if not GRADED.exists():
        print(f"Chưa có {GRADED.relative_to(PROJ)}. Chạy `make`, chấm tay relevance_pool.csv, "
              f"rồi lưu thành tên file đó.")
        return 1
    g = pd.read_csv(GRADED, encoding="utf-8-sig")
    missing = g["relevance_0_1_2"].isna().sum()
    if missing:
        print(f"Còn {missing} dòng chưa chấm — điền đủ rồi chạy lại (P@k với nhãn thiếu là vô nghĩa).")
        return 1
    g["relevance_0_1_2"] = g["relevance_0_1_2"].astype(int)
    if not g["relevance_0_1_2"].isin([0, 1, 2]).all():
        print("Nhãn chỉ được là 0, 1 hoặc 2.")
        return 1

    rows = []
    for qid, part in g.sort_values(["qid", "rank"]).groupby("qid"):
        labels = part["relevance_0_1_2"].tolist()
        gold = part["is_gold_url"].tolist()
        rows.append({
            **{f"P@{k}": precision_at_k(labels, k) for k in (1, 3, 5)},
            **{f"P@{k} nghiêm": precision_at_k(labels, k, strict=True) for k in (1, 3, 5)},
            "R@1 theo URL": float(gold[0] == 1),
            "R@5 theo URL": float(any(gold)),
            "bài liên quan ngoài nhãn vàng": sum(1 for x, y in zip(labels, gold) if x >= 1 and not y),
        })
    res = pd.DataFrame(rows)
    print(f"{len(res)} câu hỏi (mẫu cố định từ TEST), top-{TOP_K}\n")
    for col in res.columns:
        print(f"  {col:<32} {res[col].mean():.3f}" if "bài" not in col else
              f"  {col:<32} {int(res[col].sum())} (trên {len(res)} câu)")
    print("\nP@1 (người chấm) - R@1 (URL) = phần câu trả lời ĐÚNG mà nhãn vàng theo URL bỏ sót.")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("make", "score"):
        print(__doc__)
        sys.exit(2)
    sys.exit(make() if cmd == "make" else score())
