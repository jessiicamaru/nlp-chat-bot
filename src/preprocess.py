"""
preprocess.py — Pipeline tiền xử lý tiếng Việt.

Module này là bản đóng gói lại (refactor) của Lab 03. Giữ nguyên tên hàm và
cấu trúc `config` của lab để kết quả có thể đối chiếu trực tiếp:

    normalize_basic -> segment_vi -> lowercase -> remove_numbers
                    -> remove_punctuation -> remove_stopwords

Điểm khác biệt duy nhất so với lab: `segment_vi` có cache, vì chatbot gọi
word_tokenize rất nhiều lần trên cùng một câu (mỗi lượt chat gọi lại pipeline).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from underthesea import word_tokenize

from config import DEFAULT_CONFIG, ORTHOGRAPHY_ENABLED, QUERY_FRAME_WORDS, STOPWORDS_PATH


# ---------------------------------------------------------------------------
# 1. Chuẩn hóa cơ bản
# ---------------------------------------------------------------------------
def normalize_basic(text) -> str:
    """Xử lý missing, đưa về NFC, chuẩn hóa whitespace.

    NFC quan trọng với tiếng Việt: "Hòa" có thể được lưu ở dạng dựng sẵn
    (1 codepoint) hoặc tổ hợp (chữ + dấu rời). Không chuẩn hóa thì hai chuỗi
    trông giống hệt nhau trên màn hình nhưng khác nhau với máy -> TF-IDF coi
    chúng là hai term khác nhau.
    """
    if text is None:
        return ""
    # Bắt cả float('nan') của pandas mà không cần import pandas.
    if isinstance(text, float) and text != text:
        return ""

    text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00A0", " ")   # non-breaking space
    text = re.sub(r"\s+", " ", text)
    if ORTHOGRAPHY_ENABLED:
        text = normalize_orthography(text)
    return text.strip()


# ---------------------------------------------------------------------------
# 1a. Chu\u1EA9n h\u00F3a CH\u00CDNH T\u1EA2: c\u00F9ng m\u1ED9t t\u1EEB, nhi\u1EC1u c\u00E1ch vi\u1EBFt
# ---------------------------------------------------------------------------
# \u0110\u00E2y kh\u00F4ng ph\u1EA3i t\u1EEB \u0111\u1ED3ng ngh\u0129a m\u00E0 l\u00E0 M\u1ED8T t\u1EEB vi\u1EBFt nhi\u1EC1u ki\u1EC3u, \u0111\u1EC1u \u0111\u01B0\u1EE3c coi l\u00E0 \u0111\u00FAng:
#   - v\u1ECB tr\u00ED d\u1EA5u thanh ki\u1EC3u c\u0169 / ki\u1EC3u m\u1EDBi: "h\u00F2a" / "ho\u00E0", "th\u1EE7y" / "thu\u1EF7", "kh\u1ECFe" / "kho\u1EBB"
#     (nhi\u1EC1u b\u1ED9 g\u00F5 m\u1EB7c \u0111\u1ECBnh ki\u1EC3u m\u1EDBi: Unikey "\u0111\u1EB7t d\u1EA5u ki\u1EC3u m\u1EDBi", b\u00E0n ph\u00EDm \u0111i\u1EC7n tho\u1EA1i)
#   - i / y: "k\u1EF9" / "k\u0129", "l\u00FD" / "l\u00ED", "m\u1EF9" / "m\u0129", "qu\u00FD" / "qu\u00ED"
#   - vi\u1EBFt li\u1EC1n / t\u00E1ch: "\u00F4t\u00F4" / "\u00F4 t\u00F4", "tivi" / "ti vi"
# V\u1EDBi TF-IDF, "ho\u00E0" v\u00E0 "h\u00F2a" l\u00E0 hai term kh\u00E1c nhau -> c\u00E2u g\u00F5 "ki\u1EC3u m\u1EDBi" tr\u01B0\u1EE3t h\u1EB3n.
#
# D\u1EA1ng chu\u1EA9n = d\u1EA1ng KHO B\u00C0I d\u00F9ng (VnExpress: d\u1EA5u ki\u1EC3u c\u0169, "k\u1EF9", "l\u00FD", "m\u1EF9", "s\u0129",
# "\u00F4t\u00F4"), \u0111o b\u1EB1ng tools/build_orthography_sets.py. \u00C1p l\u00EAn C\u1EA2 kho l\u1EABn c\u00E2u h\u1ECFi, n\u00EAn
# d\u00F9 kho l\u1EABn v\u00E0i ch\u1ED7 ki\u1EC3u m\u1EDBi ("ho\u00E0" 1 l\u1EA7n) th\u00EC hai ph\u00EDa v\u1EABn g\u1EB7p nhau.

# D\u1EA5u thanh \u0111\u1EB7t tr\u00EAn nguy\u00EAn \u00E2m TH\u1EE8 HAI (ki\u1EC3u m\u1EDBi) -> nguy\u00EAn \u00E2m TH\u1EE8 NH\u1EA4T (ki\u1EC3u c\u0169),
# ch\u1EC9 khi c\u1EE5m oa / oe / uy \u0111\u1EE9ng CU\u1ED0I \u00E2m ti\u1EBFt: "ho\u00E0" -> "h\u00F2a" nh\u01B0ng "ho\u00E0n" kh\u00F4ng
# \u0111\u1ED5i (c\u1EA3 hai ki\u1EC3u \u0111\u1EC1u vi\u1EBFt "ho\u00E0n"), v\u00E0 kh\u00F4ng \u00E1p sau "q": "qu\u00FD" gi\u1EEF nguy\u00EAn v\u00EC "qu"
# l\u00E0 m\u1ED9t ph\u1EE5 \u00E2m, d\u1EA5u v\u1ED1n \u0111\u00E3 n\u1EB1m tr\u00EAn "y".
_TONED = {"a": "\u00E0\u00E1\u1EA3\u00E3\u1EA1", "e": "\u00E8\u00E9\u1EBB\u1EBD\u1EB9", "y": "\u1EF3\u00FD\u1EF7\u1EF9\u1EF5", "o": "\u00F2\u00F3\u1ECF\u00F5\u1ECD", "u": "\u00F9\u00FA\u1EE7\u0169\u1EE5"}
_NEW_TO_OLD = {}
for _first, _second in (("o", "a"), ("o", "e"), ("u", "y")):
    for _i, _toned_second in enumerate(_TONED[_second]):
        _NEW_TO_OLD[_first + _toned_second] = _TONED[_first][_i] + _second
_TONE_PLACEMENT = re.compile(
    r"(?<![qQ])(" + "|".join(_NEW_TO_OLD) + r")(?![^\W\d_])", re.IGNORECASE)

# i / y v\u00E0 vi\u1EBFt li\u1EC1n / t\u00E1ch: ch\u1EC9 nh\u1EEFng c\u1EB7p ch\u1EAFc ch\u1EAFn l\u00E0 C\u00D9NG m\u1ED9t t\u1EEB. Chi\u1EC1u \u0111\u1ED5i
# ch\u1ECDn theo d\u1EA1ng ph\u1ED5 bi\u1EBFn trong kho (kho: "k\u1EF9" 255 l\u1EA7n, "k\u0129" 0; "s\u0129" 365, "s\u1EF9" 0).
_WORD_VARIANTS = {
    "k\u0129": "k\u1EF9", "l\u00ED": "l\u00FD", "m\u0129": "m\u1EF9", "qu\u00ED": "qu\u00FD", "s\u1EF9": "s\u0129",
    "\u00F4 t\u00F4": "\u00F4t\u00F4", "ti vi": "tivi", "e-mail": "email",
}
_WORD_VARIANT_RE = re.compile(
    r"(?<![^\W\d_])(" + "|".join(map(re.escape, sorted(_WORD_VARIANTS, key=len, reverse=True)))
    + r")(?![^\W\d_])", re.IGNORECASE)


def _keep_case(src: str, dst: str) -> str:
    return dst.upper() if src.isupper() else (dst[0].upper() + dst[1:] if src[:1].isupper() else dst)


def normalize_orthography(text: str) -> str:
    """\u0110\u01B0a c\u00E1c c\u00E1ch vi\u1EBFt kh\u00E1c nhau c\u1EE7a C\u00D9NG m\u1ED9t t\u1EEB v\u1EC1 m\u1ED9t d\u1EA1ng chu\u1EA9n.

        "ho\u00E0 b\u00ECnh"           -> "h\u00F2a b\u00ECnh"
        "thu\u1EF7 \u0111i\u1EC7n"          -> "th\u1EE7y \u0111i\u1EC7n"
        "k\u0129 thu\u1EADt \u00F4 t\u00F4"      -> "k\u1EF9 thu\u1EADt \u00F4t\u00F4"
        "qu\u00FD", "ho\u00E0n", "c\u1EE7a" -> gi\u1EEF nguy\u00EAn
    """
    if not text:
        return text
    text = _TONE_PLACEMENT.sub(lambda m: _keep_case(m.group(1), _NEW_TO_OLD[m.group(1).lower()]), text)
    return _WORD_VARIANT_RE.sub(lambda m: _keep_case(m.group(1), _WORD_VARIANTS[m.group(1).lower()]), text)


# ---------------------------------------------------------------------------
# 1b. Bỏ dấu tiếng Việt (accent folding)
# ---------------------------------------------------------------------------
# Người Việt gõ chat rất hay bỏ dấu: "tin ve dao hai nam". Nếu chỉ index bản
# CÓ dấu thì mọi term của câu đó đều là OOV và bot trả lời trượt hoàn toàn.
# Ta không cố KHÔI PHỤC dấu (bài toán khó, cần mô hình riêng) mà đi hướng
# ngược lại: bỏ dấu cả hai phía rồi so khớp trên cùng một mặt phẳng.
_TONE_MARKS = re.compile(r"[̀-ͯ]")


def strip_accents(text: str) -> str:
    """Bỏ toàn bộ dấu tiếng Việt: "Đảo Hải Nam" -> "dao hai nam".

    Tách NFD để dấu thanh/dấu mũ tách khỏi nguyên âm rồi xoá chúng. Riêng
    "đ/Đ" không phải nguyên âm có dấu tổ hợp nên phải thay thủ công.
    """
    if not text:
        return ""
    nfd = unicodedata.normalize("NFD", text)
    out = _TONE_MARKS.sub("", nfd)
    out = out.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", out)


# Ký tự chỉ tồn tại trong tiếng Việt có dấu.
_HAS_DIACRITIC = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợ"
    r"ùúủũụưừứửữựỳýỷỹỵđ]",
    re.IGNORECASE,
)


def has_diacritics(text: str) -> bool:
    """Câu này có dấu tiếng Việt không?

    Dùng để quyết định nên tra index có dấu hay index đã bỏ dấu. Một câu
    tiếng Việt thật gần như luôn có ít nhất một ký tự có dấu, nên việc
    KHÔNG có dấu nào là tín hiệu khá chắc chắn rằng người dùng gõ không dấu.
    """
    return bool(_HAS_DIACRITIC.search(text or ""))


def fold_tokens(tokens: list[str]) -> list[str]:
    """Đưa token đã tách từ về dạng ÂM TIẾT không dấu.

        ["đảo", "hải_nam"] -> ["dao", "hai", "nam"]

    Vì sao phải tách ngược từ ghép ra âm tiết: `word_tokenize` được huấn luyện
    trên tiếng Việt CÓ DẤU. Đưa câu không dấu vào, nó tách sai hoàn toàn —
    đo được trên chính dự án này:

        "tin ve dao hai nam" -> ['ve_dao', 'hai', 'nam']

    Nó dính "ve dao" thành một từ và cắt rời "hai nam". Vậy nên với câu không
    dấu ta KHÔNG tách từ nữa, mà so khớp ở mức âm tiết. Muốn thế thì phía
    document cũng phải hạ về cùng mức âm tiết — đó là việc hàm này làm.
    Bigram trong TF-IDF sẽ khôi phục lại phần lớn thông tin từ ghép:
    "hai nam" xuất hiện như một bigram.
    """
    out: list[str] = []
    for token in tokens:
        for piece in strip_accents(token).split("_"):
            if piece:
                out.append(piece)
    return out


def fold_for_chars(text) -> str:
    """Chuẩn bị chuỗi cho chỉ mục n-gram KÝ TỰ: chữ thường, bỏ dấu, bỏ dấu câu.

        "Thám hiểm Sơn Đoòng 'phút 89'" -> "tham hiem son doong phut 89"

    Bỏ dấu ở đây là CỐ Ý: lỗi gõ tiếng Việt rất hay rơi vào dấu (quên gạch
    của Đ, nhầm dấu thanh). Gạch dưới của từ ghép đổi thành khoảng trắng để
    n-gram tính theo từng âm tiết, giống cách người dùng gõ.
    """
    text = strip_accents(normalize_basic(text).lower())
    text = remove_punctuation(text, keep_inner=True)
    return text.replace("_", " ")


@lru_cache(maxsize=1)
def folded_stop_syllables() -> frozenset[str]:
    """Stopword + từ khung, hạ xuống ÂM TIẾT KHÔNG DẤU.

    Dùng cho chỉ mục n-gram ký tự, nơi mọi thứ đã bỏ dấu. Câu có dấu được lọc
    stopword từ trước (CONFIG_RETRIEVAL), câu KHÔNG dấu thì không — `fold_query`
    bỏ qua tách từ nên cũng bỏ qua lọc stopword. Hai đường vào vì thế lệch nhau,
    và câu không dấu mang theo những âm tiết rỗng nghĩa như "hom nay", "the nao".
    Với n-gram ký tự, các âm tiết đó đủ để một tiêu đề bất kỳ trông "na ná"
    câu hỏi: "thoi tiet sao hoa hom nay" từng khớp "ASIAD 20 khởi tranh hôm nay"
    (tests/test_chatbot.py).
    """
    words = set(load_stopwords()) | set(QUERY_FRAME_WORDS)
    return frozenset(
        piece for w in words for piece in strip_accents(w.lower()).split("_") if piece
    )


def fold_query(text: str) -> list[str]:
    """Chuyển câu hỏi KHÔNG DẤU thành list âm tiết, bỏ qua word segmentation."""
    text = normalize_basic(text).lower()
    if not text:
        return []
    text = strip_accents(text)
    text = remove_punctuation(text, keep_inner=True)
    return [t for t in text.split() if t]


# ---------------------------------------------------------------------------
# 2. Tách từ tiếng Việt
# ---------------------------------------------------------------------------
@lru_cache(maxsize=20000)
def _segment_cached(text: str) -> str:
    return word_tokenize(text, format="text")


def segment_vi(text) -> str:
    """Tách từ ghép tiếng Việt, nối bằng dấu gạch dưới.

    "xử lý ngôn ngữ tự nhiên" -> "xử_lý ngôn_ngữ tự_nhiên"

    Đây là bước bắt buộc trước TF-IDF. Nếu bỏ qua, "học" trong "học máy" và
    "học" trong "đi học" bị gộp thành một term, làm nhiễu vector.
    """
    text = normalize_basic(text)
    if not text:
        return ""
    return _segment_cached(text)


# ---------------------------------------------------------------------------
# 3. Dấu câu
# ---------------------------------------------------------------------------
# Baseline của Lab 03 là r"[^\w\s]" -> quá aggressive.
# Nó phá huỷ chính những token mang thông tin trong tin tức:
#   "TP.HCM" -> "TP HCM"      (mất tên riêng)
#   "3,5%"   -> "3 5"         (mất số liệu)
#   "C++"    -> "C"           (mất tên công nghệ)
# Ở final project ta giữ dấu chấm/phẩy khi nằm GIỮA hai ký tự chữ-số,
# và giữ ký hiệu %, +, # khi dính liền token.
_PUNCT_KEEP_INNER = re.compile(
    r"(?<![\w])[^\w\s%+#]+|[^\w\s%+#]+(?![\w])",
    flags=re.UNICODE,
)


def remove_punctuation(text: str, keep_inner: bool = True) -> str:
    """Bỏ dấu câu.

    keep_inner=True  -> giữ dấu nằm giữa chữ/số (TP.HCM, 3,5%, C++)
    keep_inner=False -> baseline aggressive của Lab 03, dùng để so sánh A/B
    """
    if keep_inner:
        text = _PUNCT_KEEP_INNER.sub(" ", text)
    else:
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# 4. Số
# ---------------------------------------------------------------------------
def remove_numbers(text: str) -> str:
    """Bỏ token thuần số.

    Mặc định TẮT trong config retrieval: với corpus tin tức, con số
    ("30 ngày", "100 kỹ sư") thường chính là thứ người dùng đi tìm.
    """
    text = re.sub(r"\b\d+([.,]\d+)*\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# 5. Stopwords
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_stopwords(path: str | None = None) -> frozenset[str]:
    """Nạp stopword list tiếng Việt (nguồn: github.com/stopwords/vietnamese-stopwords).

    File gốc ghi cụm từ bằng dấu cách ("bởi vì"). Sau `segment_vi` các cụm này
    thành "bởi_vì", nên ta nạp CẢ HAI dạng.
    """
    p = Path(path) if path else STOPWORDS_PATH
    if not p.exists():
        return frozenset()

    words: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        w = normalize_basic(line).lower()
        if not w:
            continue
        words.add(w)
        words.add(w.replace(" ", "_"))
    return frozenset(words)


def remove_stopwords(text: str, stopwords=None) -> str:
    """Lọc stopword ở mức token (token đã được nối bằng '_')."""
    if stopwords is None:
        stopwords = load_stopwords()
    tokens = [t for t in text.split() if t.lower() not in stopwords]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 6. Pipeline tổng
# ---------------------------------------------------------------------------
def preprocess_vi(text, config: dict | None = None) -> str:
    """Ghép các building block theo đúng thứ tự của Lab 03.

    Thứ tự KHÔNG tùy tiện:
      - segment TRƯỚC lowercase: underthesea dùng chữ hoa để nhận diện tên riêng.
      - remove_numbers TRƯỚC remove_punctuation: cần "3,5%" còn nguyên để
        regex số bắt được, nếu bỏ dấu trước thì chỉ còn "3 5".
      - remove_stopwords CUỐI CÙNG: stopword list so khớp trên token sạch.
    """
    cfg = DEFAULT_CONFIG.copy()
    if config:
        cfg.update(config)

    text = normalize_basic(text)
    if not text:
        return ""

    if cfg.get("word_segment", True):
        text = segment_vi(text)

    if cfg.get("lowercase", True):
        text = text.lower()

    if cfg.get("remove_numbers", False):
        text = remove_numbers(text)

    if cfg.get("remove_punctuation", False):
        text = remove_punctuation(text, keep_inner=cfg.get("keep_inner_punct", True))

    if cfg.get("remove_stopwords", False):
        text = remove_stopwords(text)

    return re.sub(r"\s+", " ", text).strip()


def tokenize(text, config: dict | None = None) -> list[str]:
    """preprocess_vi + tách thành list token. Đây là input của vectorizer."""
    processed = preprocess_vi(text, config)
    return processed.split() if processed else []


def strip_frame_words(tokens: list[str]) -> list[str]:
    """Bỏ các từ khung của câu hỏi hội thoại, chỉ giữ token mang nội dung.

        ["biết", "vụ", "iphone", "bạn"] -> ["iphone"]

    An toàn: nếu bỏ hết thì TRẢ LẠI nguyên bản. Câu như "có tin gì mới không"
    toàn từ khung — bỏ sạch sẽ thành vector rỗng và bot mất luôn khả năng
    trả lời, tệ hơn là cứ để nguyên.
    """
    kept = [t for t in tokens if t.lower() not in QUERY_FRAME_WORDS]
    return kept if kept else tokens
