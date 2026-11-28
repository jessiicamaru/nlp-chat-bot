"""
normalizer.py — Chuẩn hóa teencode / viết tắt tiếng Việt trước khi tách từ.

## Vấn đề

Người Việt chat gõ rất khác văn viết chuẩn:

    "bt gì về vụ iphone k b"   ->  "biết gì về vụ iphone không bạn"
    "t thấy đc đấy"            ->  "tôi thấy được đấy"

Nếu đưa thẳng câu teencode vào `word_tokenize`, mọi thứ hỏng theo dây chuyền:
token "k", "đc", "bt" đều là OOV với index đã dựng trên văn bản báo chí, nên
vector query gần như rỗng và bot trả lời trượt.

Đây là lỗi NẶNG HƠN trường hợp không dấu đã xử lý trước đó: không dấu ít nhất
còn giữ nguyên âm tiết, còn teencode thì thay hẳn mặt chữ ("k" và "không"
không có ký tự nào chung).

## Cách tiếp cận: HỌC từ điển từ dữ liệu, không hardcode

Thay vì tự ngồi liệt kê vài trăm từ teencode (vừa thiếu, vừa mang thiên kiến
cá nhân), ta **học** bảng ánh xạ từ corpus ViLexNorm — 10.467 cặp câu
(teencode -> chuẩn) do con người gán nhãn.

Thuật toán:

  1. Với mỗi cặp câu, nếu số token hai bên BẰNG NHAU thì căn theo vị trí
     (79.5% số cặp thỏa điều kiện này — đủ để học).
  2. Đếm mọi ánh xạ `a -> b` tại các vị trí có thay đổi.
  3. Chỉ giữ ánh xạ `a -> b` khi thỏa CẢ BA điều kiện an toàn:
       - `a` xuất hiện đủ nhiều (>= min_count) -> tránh học từ nhiễu;
       - `a` THƯỜNG bị đổi (tỷ lệ đổi >= min_change_rate) -> đây là chốt chặn
         quan trọng nhất, nếu thiếu thì các từ thường như "cả", "mà" sẽ bị
         thay bừa chỉ vì đôi khi chúng xuất hiện ở vị trí có thay đổi;
       - `b` chiếm ưu thế rõ rệt trong các đích của `a` (>= min_dominance)
         -> tránh chọn bừa khi `a` mơ hồ.

Ví dụ về sự mơ hồ có thật trong dữ liệu: `t -> tôi` (889 lần) và
`t -> tao` (132 lần). Ta chọn "tôi" vì chiếm ưu thế, và chấp nhận sai ở
những câu vốn nói "tao" — một đánh đổi được ghi nhận, không giấu.

## Giới hạn

Chuẩn hóa ở mức TỪ ĐƠN LẺ, không xét ngữ cảnh. "m" có thể là "mày" hoặc
"mình" tùy câu, nhưng ta luôn chọn một đích. Muốn tốt hơn phải dùng mô hình
seq2seq có ngữ cảnh — nằm ngoài phạm vi kỹ thuật của đồ án.

Nguồn dữ liệu: ViLexNorm (Nguyen et al., EACL 2024), giấy phép CC BY-NC-SA 4.0.
https://github.com/ngxtnhi/ViLexNorm
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from config import CONFIRMATION_PARTICLE, CONFIRMATION_TAIL, CONFIRMATION_TAIL_FOLDED, RESOURCES_DIR
from preprocess import has_diacritics, normalize_basic, strip_accents
from underthesea import word_tokenize

LEXICON_PATH = RESOURCES_DIR / "teencode_lexicon.json"
VILEXNORM_DIR = RESOURCES_DIR / "vilexnorm"

# Lặp ký tự để nhấn mạnh: "đẹppppp" -> "đẹp", "hayyy" -> "hay".
# Gộp 3 lần trở lên về 1. KHÔNG gộp 2 lần vì tiếng Việt có phụ âm đôi hợp lệ.
# CHỈ gộp CHỮ CÁI: bản đầu dùng (.) nên gộp cả chữ số — "15.000" -> "15.0",
# "2000" -> "20" — làm hỏng mọi câu hỏi có con số (phát hiện khi làm RAG, docs/07).
_ELONGATION = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)

# Token là dấu câu / emoticon thuần -> giữ nguyên, không tra từ điển.
_PUNCT_ONLY = re.compile(r"^[^\w]+$", re.UNICODE)
_NUMBER = re.compile(r"^\d[\d.,]*$")
# Đơn vị đứng sau số mà từ điển teencode có mục trùng ("m" -> "mày", "kg" -> "không"...).
_UNITS = {"đ", "m", "g", "l", "k", "kg", "km", "cm", "mm", "ml", "gb", "mb", "tb", "kw", "tr"}


def _is_guarded_char(tok: str) -> bool:
    """Token một ký tự CÓ DẤU / "đ" — loại mục từ điển dễ trùng âm tiết của từ thật."""
    return len(tok) == 1 and has_diacritics(tok)


@lru_cache(maxsize=4096)
def _segment(text: str) -> tuple[str, ...]:
    """Tách từ (underthesea, Lab 01), có cache — câu chat lặp lại rất nhiều."""
    return tuple(word_tokenize(text))


# ---------------------------------------------------------------------------
# Học từ điển
# ---------------------------------------------------------------------------
def learn_lexicon(
    pairs: list[tuple[str, str]],
    min_count: int = 4,
    min_change_rate: float = 0.5,
    min_dominance: float = 0.5,
) -> dict[str, str]:
    """Học bảng ánh xạ teencode -> chuẩn từ các cặp câu đã gán nhãn.

    `pairs` là list các cặp (câu gốc, câu đã chuẩn hóa).
    """
    seen: Counter = Counter()                          # số lần thấy token a
    changed: defaultdict[str, Counter] = defaultdict(Counter)   # a -> {b: số lần}

    for original, normalized in pairs:
        src = normalize_basic(original).split()
        tgt = normalize_basic(normalized).split()
        # Chỉ học từ cặp căn được theo vị trí.
        if len(src) != len(tgt):
            continue
        for a, b in zip(src, tgt):
            a_low, b_low = a.lower(), b.lower()
            seen[a_low] += 1
            if a_low != b_low:
                changed[a_low][b_low] += 1

    lexicon: dict[str, str] = {}
    for a, targets in changed.items():
        total_changed = sum(targets.values())
        if total_changed < min_count:
            continue
        # Chốt chặn quan trọng nhất: a phải THƯỜNG bị đổi.
        if total_changed / seen[a] < min_change_rate:
            continue
        best, best_count = targets.most_common(1)[0]
        if best_count / total_changed < min_dominance:
            continue
        # Đích phải khác nguồn và không rỗng.
        if best and best != a:
            lexicon[a] = best

    return lexicon


def load_vilexnorm(split: str = "train") -> list[tuple[str, str]]:
    """Nạp một split của ViLexNorm thành list cặp (gốc, chuẩn)."""
    import pandas as pd

    path = VILEXNORM_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Tải ViLexNorm về data/resources/vilexnorm/ trước."
        )
    df = pd.read_csv(path).dropna(subset=["original", "normalized"])
    return list(zip(df["original"].astype(str), df["normalized"].astype(str)))


def build_and_save_lexicon(**kwargs) -> dict[str, str]:
    """Học từ điển trên split train rồi lưu ra JSON."""
    lexicon = learn_lexicon(load_vilexnorm("train"), **kwargs)
    LEXICON_PATH.write_text(
        json.dumps(lexicon, ensure_ascii=False, indent=1, sort_keys=True),
        encoding="utf-8",
    )
    return lexicon


# ---------------------------------------------------------------------------
# Áp dụng
# ---------------------------------------------------------------------------
class TeencodeNormalizer:
    """Chuẩn hóa teencode ở mức token, chạy TRƯỚC bước tách từ."""

    def __init__(self, lexicon: dict[str, str] | None = None, collapse_elongation: bool = True,
                 context_guard: bool = True):
        if lexicon is None:
            lexicon = self._load_default()
        self.lexicon = lexicon
        self.collapse_elongation = collapse_elongation
        # Chốt chặn ngữ cảnh (thêm 28/11/2026, docs/12 mục 3): KHÔNG đổi token khi
        #   1. nó nằm trong một TỪ GHÉP mà bộ tách từ nhận ra ("ô tô", "ô nhiễm"),
        #   2. nó là một chữ cái đứng ngay sau CON SỐ ("50.000 đ", "quý 3 c").
        # Lỗi thật: từ điển học được "ô" -> "ông", "đ" -> "đéo", nên "tin ô tô" thành
        # "tin ông tô" và bot không bao giờ nhận ra chuyên mục Xe.
        self.context_guard = context_guard

    @staticmethod
    def _load_default() -> dict[str, str]:
        if LEXICON_PATH.exists():
            return json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
        return {}

    def normalize_token(self, token: str) -> str:
        """Chuẩn hóa một token. Trả về chính nó nếu không có gì để sửa."""
        if not token or _PUNCT_ONLY.match(token):
            return token

        low = token.lower()

        # 1. Tra thẳng từ điển.
        if low in self.lexicon:
            return self.lexicon[low]

        # 2. Gộp ký tự lặp rồi tra lại: "khummm" -> "khum" -> "không".
        if self.collapse_elongation:
            collapsed = _ELONGATION.sub(r"\1", low)
            if collapsed != low:
                if collapsed in self.lexicon:
                    return self.lexicon[collapsed]
                return collapsed

        return token

    def _protected(self, tokens: list[str]) -> list[bool]:
        """Token nào KHÔNG được chuẩn hóa vì ngữ cảnh (xem context_guard)."""
        protected = [False] * len(tokens)
        if not self.context_guard or not tokens:
            return protected
        # 1. Âm tiết thuộc một từ ghép của bộ tách từ (Lab 01). Chỉ cần xét khi câu
        #    có token nằm trong từ điển, để không gọi word_tokenize vô ích.
        #    CHỈ áp cho token MỘT ký tự CÓ DẤU ("ô", "ó", "đ"...). Đo trên ViLexNorm:
        #      - áp cho mọi token:             ERR 0,69 -> 0,60 (bộ tách từ dính cả cặp
        #        teencode thật như "dc rồi" thành từ ghép);
        #      - áp cho mọi token một ký tự:   ERR 0,69 -> 0,66 — chặn nhầm toàn chữ KHÔNG
        #        dấu (e, k, t, a, j, r...), đúng là teencode kinh điển;
        #      - chỉ một ký tự CÓ DẤU:         xem data/eval/teencode_guard_report.txt.
        #    Chữ gây lỗi thật ("ô tô", "ô nhiễm") đều là chữ có dấu.
        low = [tok.lower() for tok in tokens]
        if any(_is_guarded_char(tok) and tok in self.lexicon for tok in low):
            pairs = set()
            for word in _segment(" ".join(tokens)):
                syl = word.lower().split()
                pairs.update(zip(syl, syl[1:]))
            for i in range(len(low)):
                if not _is_guarded_char(low[i]):
                    continue
                if (i and (low[i - 1], low[i]) in pairs) or (i + 1 < len(low) and (low[i], low[i + 1]) in pairs):
                    protected[i] = True
        # 2. Đơn vị ngay sau con số không phải teencode: "50.000 đ" (không phải "đéo"),
        #    "cao 500 m" (không phải "mày" — lỗi thật, review lần 3), "2 kg", "3 l".
        #    Chỉ các đơn vị này: mở rộng cho mọi chữ cái thì chặn nhầm "ở 2 e" (= "2 em").
        for i in range(1, len(tokens)):
            if tokens[i].lower() in _UNITS and _NUMBER.match(tokens[i - 1]):
                protected[i] = True
        return protected

    def normalize_tokens(self, tokens: list[str]) -> list[str]:
        """Chuẩn hóa một dãy token CÓ xét ngữ cảnh; trả dãy cùng độ dài."""
        guard = self._protected(tokens)
        return [tok if keep else self.normalize_token(tok) for tok, keep in zip(tokens, guard)]

    def normalize(self, text: str) -> str:
        """Chuẩn hóa cả câu."""
        text = normalize_basic(text)
        if not text:
            return ""
        return " ".join(self.normalize_tokens(text.split()))

    def explain(self, text: str) -> list[tuple[str, str]]:
        """Trả các cặp (gốc, đã sửa) thực sự bị thay đổi — để giải thích/debug."""
        tokens = normalize_basic(text).split()
        return [(a, b) for a, b in zip(tokens, self.normalize_tokens(tokens)) if a != b]


# ---------------------------------------------------------------------------
# Chuẩn bị câu người dùng — dùng chung cho chatbot VÀ evaluate
# ---------------------------------------------------------------------------
def prepare_user_text(raw: str, normalizer: "TeencodeNormalizer | None",
                      strip_tail: bool = True) -> tuple[str, list[tuple[str, str]]]:
    """Chuẩn hóa teencode rồi giữ nguyên "hệ quy chiếu dấu" của người dùng.

    Tách thành một hàm riêng để chatbot và evaluate.py đi qua ĐÚNG MỘT đường
    xử lý. Trước đây evaluate.py gọi thẳng retriever mà bỏ qua bước chuẩn hóa
    teencode, nên điểm số của truy vấn teencode trong báo cáo không phản ánh
    thứ người dùng thực sự nhận được.

    Bước giữ hệ quy chiếu dấu: từ điển teencode luôn trả từ CÓ DẤU. Nếu câu gốc
    không dấu mà ta để nguyên kết quả, chỉ một token được sửa ("thoi"->"thôi")
    là cả câu bị định tuyến sang index có dấu, nơi các token còn lại đều OOV.
    """
    # strip_tail=False: giữ đuôi "đúng không / à" — dành cho lớp RAG, nơi câu hỏi có/
    # không phải giữ nguyên dạng HỎI để mô hình kiểm chứng tiền đề thay vì nhận một
    # câu khẳng định viết sẵn (review lần 3). Intent và truy hồi dùng bản đã bỏ đuôi.
    raw = normalize_basic(raw)
    tail = (lambda s: cut_confirmation(s, raw)) if strip_tail else (lambda s: s)
    if normalizer is None or not raw:
        return tail(raw), []
    pairs = normalizer.explain(raw)
    text = normalizer.normalize(raw)
    if not has_diacritics(raw):
        text = strip_accents(text)
    # Bỏ đuôi "đúng không / phải không / à / hả" — Ở ĐÂY chứ không trong chatbot, để
    # bot và evaluate.py đi qua đúng MỘT đường xử lý (review lần 2: trước đây evaluate
    # không bỏ đuôi, 6 câu dev/test được dò intent khác với cách bot thật xử lý).
    return tail(text), pairs


_CONFIRM_RE = re.compile(CONFIRMATION_TAIL)
_CONFIRM_FOLDED_RE = re.compile(CONFIRMATION_TAIL_FOLDED)
_PARTICLE_RE = re.compile(CONFIRMATION_PARTICLE)


def confirmation_tail_words(raw: str) -> int:
    """Số TỪ ở cuối câu GỐC là đuôi xác nhận ("đúng không", "à"...), 0 nếu không có.

    Quyết định trên câu người dùng GÕ, trước chuẩn hóa teencode (review lần 5): sau
    teencode "dung khong" đã thành "dung không", không còn phân biệt được với "nội dung
    không" hay "có phai không". Chuẩn hóa teencode đổi token 1-1 nên số từ của đuôi
    giữ nguyên, cắt được đúng phần đó ở câu đã chuẩn hóa.

        "iphone 18 có gì mới đúng không"    -> 2
        "iPhone 18 có gì mới dung khong"    -> 2   (đuôi gõ không dấu hoàn toàn)
        "thay đổi nội dung không"           -> 0   ("dung" không dấu nhưng "không" có dấu)
        "áo này giặt có phai không"         -> 0
        "xe này có nên dùng không"          -> 0
    """
    if not raw:
        return 0
    # Rút gọn chữ kéo dài TRƯỚC khi so mẫu ("khôngggg" -> "không"): trước đây bước bỏ đuôi
    # chạy sau teencode nên tự có bước này; quyết định trên câu gốc thì phải làm lại (review
    # lần 6). Rút gọn không đổi số từ nên vẫn cắt đúng ở câu đã chuẩn hóa.
    low = _ELONGATION.sub(r"\1", normalize_basic(raw).lower())
    if has_diacritics(low):
        m = _CONFIRM_RE.search(low) or _PARTICLE_RE.search(low) or _CONFIRM_FOLDED_RE.search(low)
    else:
        m = _CONFIRM_FOLDED_RE.search(low)
    if not m or m.start() == 0:
        return 0
    # Đếm từ của đuôi SAU khi bỏ dấu phẩy / khoảng trắng ở đầu đoạn khớp: mẫu bắt đầu bằng
    # [\s,]* nên đoạn khớp có thể là ", đúng không"; trong câu dấu phẩy dính vào từ trước
    # ("mới,"), đếm cả nó thì cắt mất từ "mới" (review lần 6).
    n = len(low[m.start():].strip(" ,").split())
    return n if len(low.split()) - n >= 2 else 0


def cut_confirmation(text: str, raw: str | None = None) -> str:
    """Cắt đuôi xác nhận khỏi `text` (câu đã chuẩn hóa), quyết định dựa trên `raw` (câu gốc)."""
    n = confirmation_tail_words(text if raw is None else raw)
    if not n:
        return text
    words = text.split()
    if len(words) - n < 2:
        return text
    return " ".join(words[:-n]).rstrip(" ,")       # "iphone 18 có gì mới," -> bỏ dấu phẩy thừa


def strip_confirmation(text: str) -> str:
    """Bỏ đuôi câu hỏi xác nhận của một câu (coi chính nó là câu gốc).

        "iphone 18 có gì mới đúng không" -> "iphone 18 có gì mới"
        "xe này có nên dùng không"       -> giữ nguyên ("dùng" không phải "đúng")
        "đúng không"                     -> giữ nguyên (cả câu là lời đồng ý / hỏi lại)

    Lý do (review 28/11/2026): n-gram ký tự của "không" bám vào câu mẫu của intent
    tu_choi, nên câu hỏi tin tức hợp lệ có đuôi xác nhận bị bot từ chối thẳng.
    Trong bot dùng cut_confirmation(câu đã chuẩn hóa, câu gốc).
    """
    return cut_confirmation(text)


# ---------------------------------------------------------------------------
# Đánh giá
# ---------------------------------------------------------------------------
def evaluate(normalizer: TeencodeNormalizer, split: str = "test") -> dict:
    """Đo chất lượng chuẩn hóa ở mức token trên split chưa từng thấy khi học.

    Các chỉ số:
      - `acc_before`: tỷ lệ token vốn đã đúng khi KHÔNG làm gì (baseline sao chép).
      - `acc_after` : tỷ lệ token đúng sau khi chuẩn hóa.
      - `ERR`       : Error Reduction Rate — bao nhiêu phần lỗi đã được sửa.
                      ERR = (acc_after - acc_before) / (1 - acc_before)
                      Đây là chỉ số chuẩn của bài toán lexical normalization:
                      accuracy thô bị thổi phồng vì đa số token vốn đã đúng sẵn.
      - precision/recall: chỉ tính trên những token THỰC SỰ cần sửa.
    """
    pairs = load_vilexnorm(split)

    total = correct_before = correct_after = 0
    need_change = 0          # token gold khác input
    changed_by_us = 0        # token ta đã đổi
    changed_correct = 0      # ta đổi và đổi đúng

    for original, gold in pairs:
        src = normalize_basic(original).split()
        tgt = normalize_basic(gold).split()
        if len(src) != len(tgt):
            continue
        # Chuẩn hóa CẢ CÂU như chatbot thật làm (có chốt chặn ngữ cảnh), không
        # phải từng token rời — nếu không, phép đo bỏ qua đúng phần ngữ cảnh.
        for a, b, pred in zip(src, tgt, normalizer.normalize_tokens(src)):
            total += 1

            if a.lower() == b.lower():
                correct_before += 1
            else:
                need_change += 1

            if pred.lower() == b.lower():
                correct_after += 1

            if pred.lower() != a.lower():
                changed_by_us += 1
                if pred.lower() == b.lower():
                    changed_correct += 1

    acc_before = correct_before / total if total else 0.0
    acc_after = correct_after / total if total else 0.0
    err = (acc_after - acc_before) / (1 - acc_before) if acc_before < 1 else 0.0

    precision = changed_correct / changed_by_us if changed_by_us else 0.0
    recall = changed_correct / need_change if need_change else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "split": split,
        "n_tokens": total,
        "n_need_change": need_change,
        "acc_before": acc_before,
        "acc_after": acc_after,
        "ERR": err,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> int:
    print("Đang học từ điển teencode từ ViLexNorm (split train)...")
    lexicon = build_and_save_lexicon()
    print(f"  Học được {len(lexicon)} ánh xạ -> {LEXICON_PATH}")

    print("\n20 ánh xạ mẫu:")
    for k in sorted(lexicon)[:20]:
        print(f"    {k:<12} -> {lexicon[k]}")

    normalizer = TeencodeNormalizer(lexicon)

    print("\nVí dụ chuẩn hóa:")
    demos = [
        "bt gì về vụ iphone k b",
        "t thấy đc đấy",
        "cho t hỏi vs",
        "ko bt là gì lun",
        "đẹppppp quá trờiii",
    ]
    for d in demos:
        print(f"    {d!r}\n      -> {normalizer.normalize(d)!r}")

    for split in ("dev", "test"):
        m = evaluate(normalizer, split)
        print(f"\n--- Đánh giá trên split {split} ---")
        print(f"  Số token           : {m['n_tokens']:,} (cần sửa: {m['n_need_change']:,})")
        print(f"  Accuracy trước     : {m['acc_before']:.2%}  (baseline: không làm gì)")
        print(f"  Accuracy sau       : {m['acc_after']:.2%}")
        print(f"  ERR (giảm lỗi)     : {m['ERR']:.2%}")
        print(f"  Precision / Recall : {m['precision']:.2%} / {m['recall']:.2%}  (F1 {m['f1']:.2%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
