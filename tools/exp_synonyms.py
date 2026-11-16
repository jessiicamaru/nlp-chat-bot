"""
exp_synonyms.py — Có nên bật bảng đồng nghĩa viết tay (RASA 1 synonyms) không?

## Luật quyết định — viết TRƯỚC khi chạy, không sửa sau khi thấy kết quả

Bật SYNONYMS_ENABLED nếu, trên DEV:
  1. dev_paraphrase: số câu TRẢ LỜI ĐÚNG (bài đúng đứng đầu VÀ vượt ngưỡng) tăng;
  2. dev (câu hỏi từ khóa): số câu trả lời đúng KHÔNG giảm;
  3. câu ngoài phạm vi dev: số câu bị chặn KHÔNG giảm.
Sau đó báo cáo MỘT lần trên TEST (test, test_paraphrase, ngoài phạm vi test).

"Trả lời đúng" đo qua retriever.search() với ngưỡng đã chốt — tức đúng thứ người
dùng nhận được, kể cả đường dự phòng gõ sai. R@1 / MRR (không xét ngưỡng) in
kèm để thấy thay đổi ở tầng xếp hạng.

Lưu ý minh bạch: người viết bảng đồng nghĩa đã nhìn thấy 6 câu đầu của
test_paraphrase (khi xem cấu trúc file) TRƯỚC khi viết bảng. Kết quả test vì
thế được báo cáo hai lần: đủ 28 câu, và bỏ 6 câu đó.

Chạy:  python tools/exp_synonyms.py
"""

import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

import pandas as pd  # noqa: E402

from config import CORPUS_RAW_PATH  # noqa: E402
from evaluate import (  # noqa: E402
    fmt_rate, load_split, mrr, ranks_for, retrieval_query, sign_test_p,
)
from retriever import NewsRetriever  # noqa: E402

SEEN_TEST_PARAPHRASE = 6        # 6 câu đầu của test_paraphrase đã bị nhìn thấy


def answered(retriever, cases, key="query"):
    """1 nếu bài đầu tiên bot trả về là bài đúng, 0 nếu sai hoặc từ chối."""
    out = []
    for c in cases:
        res = retriever.search(retrieval_query(c[key]))
        out.append(int(bool(res) and res[0].url in set(c["gold_urls"])))
    return out


def blocked(retriever, cases):
    return [int(not retriever.search(retrieval_query(c["text"]))) for c in cases]


def wrong(retriever, cases):
    """Trả lời nhưng SAI bài — loại lỗi tệ nhất, phải theo dõi riêng."""
    out = []
    for c in cases:
        res = retriever.search(retrieval_query(c["query"]))
        out.append(int(bool(res) and res[0].url not in set(c["gold_urls"])))
    return out


def compare(name, off, on, cases, oos=False):
    a, b = (blocked(off, cases), blocked(on, cases)) if oos else (answered(off, cases), answered(on, cases))
    n = len(cases)
    wins = sum(1 for x, y in zip(a, b) if y > x)
    losses = sum(1 for x, y in zip(a, b) if y < x)
    label = "bị chặn" if oos else "trả lời đúng"
    print(f"\n[{name}]  ({n} câu)")
    print(f"  {label:<13} TẮT: {fmt_rate(sum(a), n)}")
    print(f"  {label:<13} BẬT: {fmt_rate(sum(b), n)}")
    print(f"  thắng/thua theo cặp: {wins}/{losses}   kiểm định dấu p = {sign_test_p(wins, losses):.3f}")
    if not oos:
        r0, r1 = ranks_for(off, cases), ranks_for(on, cases)
        print(f"  R@1  TẮT {sum(r == 1 for r in r0)}/{n}  BẬT {sum(r == 1 for r in r1)}/{n}"
              f"    MRR TẮT {mrr(r0):.3f}  BẬT {mrr(r1):.3f}")
        w0, w1 = sum(wrong(off, cases)), sum(wrong(on, cases))
        print(f"  trả lời SAI bài: TẮT {w0}  BẬT {w1}")
        for c, x, y in zip(cases, a, b):
            if x != y:
                print(f"     {'+' if y > x else '-'} {c['query'][:60]}   -> {on.expand_synonyms(retrieval_query(c['query']))[-40:]!r}")
    return sum(a), sum(b)


def main() -> int:
    df = pd.read_csv(CORPUS_RAW_PATH).dropna(subset=["title", "text"]).reset_index(drop=True)
    off = NewsRetriever(use_synonyms=False).fit_cached(df)
    on = NewsRetriever(use_synonyms=True).fit_cached(df)
    print(f"Corpus {len(df)} bài; bảng đồng nghĩa {len(on.synonyms)} cặp; ngưỡng {on.threshold}")

    dev, test = load_split("dev"), load_split("test")
    dpar, tpar = load_split("dev_paraphrase"), load_split("test_paraphrase")

    print("\n" + "=" * 70 + "\nPHA 1 — DEV (quyết định bật/tắt theo luật ở đầu file)\n" + "=" * 70)
    p0, p1 = compare("dev_paraphrase", off, on, dpar["retrieval"])
    k0, k1 = compare("dev — câu hỏi từ khóa", off, on, dev["retrieval"])
    o0, o1 = compare("dev — ngoài phạm vi", off, on, dev["out_of_scope"], oos=True)
    decision = p1 > p0 and k1 >= k0 and o1 >= o0
    print(f"\n-> QUYẾT ĐỊNH: {'BẬT' if decision else 'TẮT'} bảng đồng nghĩa "
          f"(paraphrase {p0}->{p1}, từ khóa {k0}->{k1}, chặn {o0}->{o1})")

    print("\n" + "=" * 70 + "\nPHA 2 — TEST (chỉ báo cáo)\n" + "=" * 70)
    compare("test_paraphrase — đủ 28 câu", off, on, tpar["retrieval"])
    compare(f"test_paraphrase — bỏ {SEEN_TEST_PARAPHRASE} câu đã thấy", off, on,
            tpar["retrieval"][SEEN_TEST_PARAPHRASE:])
    compare("test — câu hỏi từ khóa", off, on, test["retrieval"])
    compare("test — ngoài phạm vi", off, on, test["out_of_scope"], oos=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
