"""
exp_semantic.py — Có nên bật lớp TÌM THEO NGHĨA (sentence embedding, src/semantic.py) không?

## Luật quyết định — viết TRƯỚC khi chạy, không sửa sau khi thấy kết quả

Lớp này là đường dự phòng CUỐI: chỉ chạy khi TF-IDF và đường gõ sai đều từ chối,
chấp nhận bài đầu nếu cosine embedding >= ngưỡng. Trên DEV (gộp 4 tập: câu từ khóa,
câu diễn đạt lại, câu gõ sai, câu ngoài phạm vi), với mỗi ngưỡng tính

    điểm = (số câu trả lời ĐÚNG) − (số câu trả lời SAI bài) − (số câu ngoài phạm vi bị trả lời)

— trả lời sai và trả lời câu ngoài phạm vi bị phạt ngang với một câu đúng, vì
nguyên tắc của bot là "không trả lời bừa". Chọn ngưỡng có điểm cao nhất (hòa thì
lấy ngưỡng CAO hơn, tức thận trọng hơn). BẬT nếu điểm đó lớn hơn hẳn điểm khi tắt.
Sau đó báo cáo MỘT lần trên TEST với đúng ngưỡng đó.

In kèm chẩn đoán: R@1 của riêng embedding so với TF-IDF, và phân bố điểm embedding
của câu trong / ngoài phạm vi — để hiểu VÌ SAO luật cho ra kết quả đó.

Chạy:  python tools/exp_semantic.py      (cần sentence-transformers + mô hình, docs/12)
"""

import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CORPUS_RAW_PATH  # noqa: E402
from evaluate import fmt_rate, load_split, load_typo_split, retrieval_query  # noqa: E402
from retriever import NewsRetriever  # noqa: E402
from semantic import SemanticIndex  # noqa: E402

TH_GRID = [round(x, 2) for x in np.arange(0.30, 0.951, 0.025)]


def collect(retriever, sem, cases, key, oos=False):
    """Mỗi câu: (kết quả đường TF-IDF + gõ sai, bài đầu theo nghĩa, điểm theo nghĩa, tập nhãn đúng)."""
    out = []
    for c in cases:
        q = retrieval_query(c[key])
        res = retriever.search(q)
        s = sem.scores(q)
        top = int(np.argmax(s))
        out.append({"off": res[0].doc_id if res else None, "sem_doc": top, "sem": float(s[top]),
                    "gold": set() if oos else {retriever.url_to_id[u] for u in c["gold_urls"]
                                               if u in retriever.url_to_id},
                    "oos": oos, "query": c[key]})
    return out


def outcome(rows, th):
    """(đúng, sai, câu ngoài phạm vi bị trả lời) khi bật ngưỡng th (None = tắt)."""
    ok = wrong = leaked = 0
    for r in rows:
        doc = r["off"]
        if doc is None and th is not None and r["sem"] >= th:
            doc = r["sem_doc"]
        if doc is None:
            continue
        if r["oos"]:
            leaked += 1
        elif doc in r["gold"]:
            ok += 1
        else:
            wrong += 1
    return ok, wrong, leaked


def report(name, rows, th):
    n_in = sum(not r["oos"] for r in rows)
    n_oos = len(rows) - n_in
    a, b = outcome(rows, None), outcome(rows, th)
    print(f"  {name:<30} đúng {a[0]:>3} -> {b[0]:>3} / {n_in:<3}  sai {a[1]:>2} -> {b[1]:>2}"
          + (f"   ngoài phạm vi bị trả lời {a[2]} -> {b[2]} / {n_oos}" if n_oos else ""))
    rescued = [r for r in rows if r["off"] is None and r["sem"] >= th]
    for r in rescued:
        tag = "LỌT" if r["oos"] else ("+" if r["sem_doc"] in r["gold"] else "SAI")
        print(f"      {tag:>3} {r['sem']:.3f}  {r['query'][:70]}")


def main() -> int:
    df = pd.read_csv(CORPUS_RAW_PATH).dropna(subset=["title", "text"]).reset_index(drop=True)
    retriever = NewsRetriever(semantic_threshold=None).fit_cached(df)
    retriever.url_to_id = {u: i for i, u in enumerate(retriever.df["url"])}
    sem = SemanticIndex().fit(retriever.df)
    print(f"Corpus {len(df)} bài; mô hình {sem.model_name}; vector {sem.doc_embeddings.shape}\n")

    def sets(split):
        main_ = load_split(split)
        return {
            "câu từ khóa": collect(retriever, sem, main_["retrieval"], "query"),
            "câu diễn đạt lại": collect(retriever, sem, load_split(f"{split}_paraphrase")["retrieval"], "query"),
            "câu gõ sai": collect(retriever, sem, load_typo_split(split)["retrieval"], "query"),
            "câu ngoài phạm vi": collect(retriever, sem, main_["out_of_scope"], "text", oos=True),
        }

    dev = sets("dev")
    rows = [r for v in dev.values() for r in v]

    print("=" * 74 + "\nCHẨN ĐOÁN TRÊN DEV\n" + "=" * 74)
    for name in ("câu từ khóa", "câu diễn đạt lại"):
        rs = dev[name]
        r1_sem = sum(r["sem_doc"] in r["gold"] for r in rs)
        print(f"  {name:<20} R@1 chỉ embedding: {fmt_rate(r1_sem, len(rs))}")
    ins = [r["sem"] for r in rows if not r["oos"] and r["sem_doc"] in r["gold"]]
    oos = [r["sem"] for r in rows if r["oos"]]
    print(f"  điểm embedding — bài đúng: trung vị {np.median(ins):.3f}, p10 {np.percentile(ins, 10):.3f}")
    print(f"  điểm embedding — ngoài phạm vi: trung vị {np.median(oos):.3f}, p90 {np.percentile(oos, 90):.3f}, "
          f"max {max(oos):.3f}")

    print("\n" + "=" * 74 + "\nPHA 1 — DÒ NGƯỠNG TRÊN DEV (luật ở đầu file)\n" + "=" * 74)
    base = outcome(rows, None)
    base_score = base[0] - base[1] - base[2]
    print(f"  TẮT: đúng {base[0]}, sai {base[1]}, ngoài phạm vi bị trả lời {base[2]} -> điểm {base_score}")
    print(f"\n  {'ngưỡng':>7} {'đúng':>5} {'sai':>4} {'lọt':>4} {'điểm':>6}")
    best = None
    for th in TH_GRID:
        o = outcome(rows, th)
        score = o[0] - o[1] - o[2]
        print(f"  {th:>7.3f} {o[0]:>5} {o[1]:>4} {o[2]:>4} {score:>6}")
        if best is None or score >= best[0]:
            best = (score, th)
    score, th = best
    decision = score > base_score
    print(f"\n-> ngưỡng tốt nhất {th:.3f} (điểm {score} so với {base_score} khi tắt)"
          f"  =>  QUYẾT ĐỊNH: {'BẬT' if decision else 'TẮT'} lớp tìm theo nghĩa")
    for name, rs in dev.items():
        report(name, rs, th)

    print("\n" + "=" * 74 + f"\nPHA 2 — TEST, ngưỡng {th:.3f} (chỉ báo cáo)\n" + "=" * 74)
    test = sets("test")
    for name, rs in test.items():
        report(name, rs, th)
    trows = [r for v in test.values() for r in v]
    a, b = outcome(trows, None), outcome(trows, th)
    print(f"\n  TỔNG TEST: điểm {a[0] - a[1] - a[2]} -> {b[0] - b[1] - b[2]} "
          f"(đúng {a[0]} -> {b[0]}, sai {a[1]} -> {b[1]}, lọt {a[2]} -> {b[2]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
