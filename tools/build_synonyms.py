"""
build_synonyms.py — Lọc bảng đồng nghĩa viết tay theo dữ liệu thật của kho bài.

Ý tưởng lấy từ synonyms của bài RASA 1 ("motorbike" = "xe máy"), áp vào chỗ
Word2Vec đã thất bại (docs/10): từ người dùng gõ ("hỏa tiễn", "xe hơi") thường
KHÔNG có trong kho, nên không mô hình tự học nào học được nó từ kho. Một bảng
viết tay thì không cần kho chứa từ nguồn — chỉ cần kho chứa từ ĐÍCH.

Quy tắc lọc (chạy trên toàn bộ kho, không nhìn tập đánh giá nào):
  - giữ cặp nếu từ ĐÍCH xuất hiện trong ít nhất MIN_TARGET_DOCS bài
    (đích không có trong kho thì nối thêm vào câu hỏi cũng vô ích);
  - in số bài chứa từ NGUỒN để biết cặp nào thực sự "cứu" được câu hỏi
    (nguồn = 0 bài nghĩa là không có cách nào khác tìm ra bài bằng từ đó).

Kết quả ghi vào khóa "pairs" của data/resources/synonyms_vi.json — retriever chỉ
đọc khóa này.

Chạy:  python tools/build_synonyms.py
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

from config import CORPUS_RAW_PATH, SYNONYMS_PATH  # noqa: E402

MIN_TARGET_DOCS = 2


def doc_count(texts: pd.Series, phrase: str) -> int:
    pat = re.compile(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)")
    return int(texts.map(lambda t: bool(pat.search(t))).sum())


def main() -> int:
    data = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(CORPUS_RAW_PATH).dropna(subset=["title", "text"])
    texts = (df["title"].astype(str) + " " + df.get("description", "").astype(str) + " "
             + df["text"].astype(str)).str.lower()

    kept, dropped = {}, []
    print(f"{'nguồn (người dùng gõ)':<28} {'đích (báo viết)':<22} {'#bài nguồn':>10} {'#bài đích':>10}")
    print("-" * 74)
    for src, dst in data["candidates"].items():
        n_src, n_dst = doc_count(texts, src), doc_count(texts, dst)
        ok = n_dst >= MIN_TARGET_DOCS
        print(f"{src:<28} {dst:<22} {n_src:>10} {n_dst:>10}  {'giữ' if ok else 'BỎ'}")
        if ok:
            kept[src] = dst
        else:
            dropped.append(src)

    data["pairs"] = kept
    SYNONYMS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nGiữ {len(kept)} / {len(data['candidates'])} cặp (đích có trong >= {MIN_TARGET_DOCS} bài).")
    if dropped:
        print("Bỏ:", ", ".join(dropped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
