"""
build_xe_sets.py — Tập câu hỏi về XE (dev / test) cho chuyên mục Xe crawl ngày 28/11/2026.

Vì sao cần (review 28/11/2026): quyết định TẮT chuẩn hóa chính tả (docs/12 mục 2) được
đo khi kho CHƯA có bài nào về ô tô. VnExpress viết "ôtô" (liền) còn người dùng hay gõ
"ô tô" (tách) — sau khi crawl mục Xe, đây đúng là chỗ chuẩn hóa có thể tạo khác biệt,
nên phải đo lại trên câu hỏi về xe.

Câu hỏi viết tay theo cách người dùng hay gõ, mỗi câu nhắm một bài của mục Xe:
  - nhóm "ô tô": bài viết "ôtô", câu hỏi gõ "ô tô" — nơi chuẩn hóa có thể giúp;
  - nhóm đối chứng: câu về xe không dính "ô tô" — để thấy chuẩn hóa không làm hỏng gì.
Minh bạch: người viết câu biết trước bộ chuẩn hóa đổi "ô tô" -> "ôtô"; câu được viết
TRƯỚC khi chạy đo và không sửa sau khi thấy kết quả.
Chia dev / test xen kẽ theo thứ tự cố định (chỉ số chẵn -> dev, lẻ -> test).

Chạy:  python tools/build_xe_sets.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
CORPUS = PROJ / "data" / "raw" / "corpus_raw.csv"
OUT = PROJ / "data" / "eval"

# (câu hỏi, đoạn tiêu đề để tìm đúng bài, nhóm)
QUERIES = [
    ("đi xe máy tạt đầu ô tô bị húc thì ai sai", "tạt đầu ôtô", "ô tô"),
    ("Suzuki Ingis ô tô điện cỡ nhỏ", "Suzuki Ingis", "ô tô"),
    ("đề cử ô tô của năm phân khúc MPV cỡ nhỏ", "Ôtô của năm 2026", "ô tô"),
    ("triển lãm ô tô xe máy lớn nhất Việt Nam", "triển lãm ôtô", "ô tô"),
    ("người giao hàng bị ô tô húc từ phía sau", "Người giao hàng thoát chết", "ô tô"),
    ("tai nạn liên hoàn vì ô tô dừng đèn đỏ sớm", "Tai nạn liên hoàn", "ô tô"),
    ("xe đầu kéo lùi tông ô tô và xe máy", "Xe đầu kéo lùi như bay", "ô tô"),
    ("các dòng ô tô Suzuki ở Vietnam Mobility Show", "4 dòng ôtô Suzuki", "ô tô"),
    ("xe máy ngã hàng loạt khi xe buýt dừng đón khách", "Hàng loạt xe máy ngã", "đối chứng"),
    ("hồi sinh Honda NSR250R đời 1996", "Honda NSR250R", "đối chứng"),
    ("Yamaha Exciter độ ở Hà Nội", "Exciter độ hàng trăm triệu tại Hà Nội", "đối chứng"),
    ("xe tải gãy cabin khi va vào xe đầu kéo", "Xe tải gãy gập cabin", "đối chứng"),
]


def main() -> int:
    df = pd.read_csv(CORPUS)
    xe = df[df["category"] == "Xe"]
    sets = {"dev": [], "test": []}
    for i, (q, needle, group) in enumerate(QUERIES):
        hit = xe[xe["title"].str.contains(needle, regex=False)]
        if len(hit) != 1:
            print(f"KHÔNG tìm được đúng 1 bài cho {needle!r}: {len(hit)}")
            return 1
        sets["dev" if i % 2 == 0 else "test"].append(
            {"query": q, "gold_urls": [hit.iloc[0]["url"]], "gold_titles": [hit.iloc[0]["title"]],
             "style": group})
    for split, items in sets.items():
        out = {"meta": {"split": f"{split}_xe", "purpose": "câu hỏi về xe cho mục Xe (docs/12 mục 6)"},
               "retrieval": items, "out_of_scope": []}
        (OUT / f"{split}_xe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{split}_xe: {len(items)} câu ({sum(x['style'] == 'ô tô' for x in items)} câu 'ô tô')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
