"""
build_orthography_sets.py — Tập câu hỏi BIẾN THỂ CHÍNH TẢ sinh từ dev / test.

Kho VnExpress và mọi tập đánh giá hiện có đều viết dấu "kiểu cũ" ("hòa", "thủy",
"khỏe") và "kỹ / lý / mỹ", "ôtô". Người dùng thật thì không: Unikey "kiểu mới" và
nhiều bàn phím điện thoại cho ra "hoà", "thuỷ", "khoẻ"; nhiều người gõ "kĩ", "lí",
"ô tô". Đo trên tập hiện có thì không thấy được lỗi này, nên — như tập gõ sai
(tools/build_typo_sets.py) — ta sinh biến thể từ chính câu dev / test:

    "lợi suất trái phiếu Mỹ kỳ hạn 10 năm" -> "lợi suất trái phiếu Mĩ kỳ hạn 10 năm"
    "nhà máy thủy điện ..."                -> "nhà máy thuỷ điện ..."

Phép biến đổi là phép NGƯỢC của preprocess.normalize_orthography, tất định (không
ngẫu nhiên). Chỉ giữ câu có ít nhất một chỗ đổi. Câu ngoài phạm vi cũng được biến
đổi để kiểm tra chuẩn hóa không làm lọt câu nào. Câu dev và test được biến đổi
riêng, không trộn.

Chạy:  python tools/build_orthography_sets.py
"""

import json
import re
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

from preprocess import _NEW_TO_OLD, _WORD_VARIANTS  # noqa: E402

EVAL = PROJ / "data" / "eval"
_OLD_TO_NEW = {v: k for k, v in _NEW_TO_OLD.items()}
_TONE_OLD = re.compile(r"(?<![qQ])(" + "|".join(_OLD_TO_NEW) + r")(?![^\W\d_])", re.IGNORECASE)
_WORD_REV = {v: k for k, v in _WORD_VARIANTS.items()}
_WORD_REV_RE = re.compile(r"(?<![^\W\d_])(" + "|".join(map(re.escape, _WORD_REV)) + r")(?![^\W\d_])",
                          re.IGNORECASE)


def _case(src, dst):
    return dst.upper() if src.isupper() else (dst[0].upper() + dst[1:] if src[:1].isupper() else dst)


def to_variant(text: str) -> str:
    """Viết lại theo kiểu MỚI / dạng ít gặp — ngược với normalize_orthography."""
    text = _TONE_OLD.sub(lambda m: _case(m.group(1), _OLD_TO_NEW[m.group(1).lower()]), text)
    return _WORD_REV_RE.sub(lambda m: _case(m.group(1), _WORD_REV[m.group(1).lower()]), text)


def main() -> int:
    for split in ("dev", "test"):
        d = json.loads((EVAL / f"{split}.json").read_text(encoding="utf-8"))
        retr = [{**c, "query": v, "original": c["query"]} for c in d["retrieval"]
                if (v := to_variant(c["query"])) != c["query"]]
        oos = [{**x, "text": v, "original": x["text"]} for x in d["out_of_scope"]
               if (v := to_variant(x["text"])) != x["text"]]
        out = {"meta": {"split": f"{split}_chinh_ta", "source": f"{split}.json",
                        "purpose": "biến thể chính tả (dấu kiểu mới, i/y, viết tách) của câu "
                                   f"{split}; sinh tất định bằng tools/build_orthography_sets.py"},
               "retrieval": retr, "out_of_scope": oos}
        (EVAL / f"{split}_chinh_ta.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
        print(f"{split}_chinh_ta: {len(retr)} câu truy hồi, {len(oos)} câu ngoài phạm vi")
        for c in retr[:6]:
            print(f"   {c['original']!r} -> {c['query']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
