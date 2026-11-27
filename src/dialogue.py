"""
dialogue.py — Quản lý trạng thái hội thoại (dialogue state tracking).

Đây là thứ tách biệt "chatbot" khỏi "công cụ tìm kiếm". Nếu không có state,
mỗi câu bị xử lý độc lập và đoạn hội thoại sau sẽ hỏng:

    User: cho tôi biết về đảo Hải Nam
    Bot : [bài báo A]
    User: tóm tắt bài đó          <- "bài đó" là bài nào?
    User: cho mình link           <- link của bài nào?

`DialogueState` giữ lại bài báo vừa nhắc tới (last_results) và chuyên mục
đang quan tâm, nhờ đó các intent tom_tat_bai / hoi_nguon giải được tham chiếu.

Đây là dạng đơn giản nhất của **anaphora resolution** (giải tham chiếu):
không phân tích cú pháp, chỉ neo vào lượt hội thoại gần nhất. Đủ dùng cho
phạm vi đồ án và giới hạn của nó được ghi rõ ở phần Error Analysis.

Tham chiếu theo SỐ THỨ TỰ ("tóm tắt bài thứ hai", "link bài số 3", "bài cuối")
chọn một bài trong danh sách vừa hiện — xem `parse_ordinal` và `focus`. Giống
một slot (Lab 09 / RASA): giá trị lấy từ câu người dùng bằng Regex (Lab 01),
ý nghĩa lấy từ trạng thái hội thoại.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

from config import HISTORY_MAXLEN
from preprocess import normalize_basic, strip_accents

# ---------------------------------------------------------------------------
# Số thứ tự trong câu: "bài thứ hai", "tin số 3", "bài đầu tiên", "bài cuối"
# ---------------------------------------------------------------------------
# So khớp trên bản ĐÃ BỎ DẤU, nên câu gõ không dấu ("bai thu hai") cũng nhận.
# Bỏ dấu tiếng Việt giữ nguyên số ký tự (mỗi chữ có dấu -> đúng một chữ), nhờ
# vậy vị trí khớp trên bản bỏ dấu cắt được đúng cụm đó khỏi câu gốc.
_NUMBER_WORDS = {
    "nhat": 1, "mot": 1, "hai": 2, "ba": 3, "bon": 4, "tu": 4, "nam": 5,
    "sau": 6, "bay": 7, "tam": 8, "chin": 9, "muoi": 10,
}
_NUM = r"(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")"
_NOUN = r"(?:bai|tin|cai|muc|link|ban)"
_ORDINAL_PATTERNS = [
    re.compile(rf"(?<!\w){_NOUN}\s+(?:thu|so)\s+{_NUM}(?!\w)"),            # bài thứ hai / tin số 3
    re.compile(rf"(?<!\w){_NOUN}\s+(dau tien|cuoi cung|dau|cuoi)(?!\w)"),  # bài đầu tiên / bài cuối
    re.compile(r"(?<!\w)so\s+(\d{1,2})(?!\w)"),       # "tóm tắt số 2" — không nhận "thứ 2" (ngày trong tuần)
]


def parse_ordinal(text: str) -> tuple[int, tuple[int, int]] | None:
    """(vị trí 1-based — hoặc -1 nghĩa là "cuối", (đầu, cuối) của cụm khớp), hoặc None.

        parse_ordinal("tóm tắt bài thứ hai")  -> (2, (8, 18))
        parse_ordinal("bai cuoi noi gi")      -> (-1, (0, 7))
        parse_ordinal("tin về đảo hải nam")   -> None

    Chỉ nhận diện CỤM chữ; câu có đang thật sự nói về danh sách hay không (hay
    "thứ hai" là ngày trong tuần) do chatbot quyết định dựa trên trạng thái.
    """
    s = normalize_basic(text).lower()
    folded = strip_accents(s)
    if len(folded) != len(s):           # phòng xa: không cắt được vị trí an toàn
        return None
    for pat in _ORDINAL_PATTERNS:
        m = pat.search(folded)
        if not m:
            continue
        word = m.group(1)
        if word.isdigit():
            k = int(word)
        elif word in ("dau", "dau tien"):
            k = 1
        elif word in ("cuoi", "cuoi cung"):
            k = -1
        else:
            k = _NUMBER_WORDS[word]
        if k == 0:
            continue
        return k, m.span()
    return None


@dataclass
class Turn:
    """Một lượt hội thoại đã hoàn tất."""

    user_text: str
    bot_text: str
    intent: str
    confidence: float
    route: str                      # đường đi đã chọn: intent / retrieval / fallback
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class DialogueState:
    """Bộ nhớ ngắn hạn của một phiên chat."""

    def __init__(self, maxlen: int = HISTORY_MAXLEN):
        self.history: deque[Turn] = deque(maxlen=maxlen)
        self.last_results: list = []       # list[RetrievalResult] của lượt gần nhất
        self.last_category: str | None = None
        self.last_query: str | None = None
        self.fallback_streak: int = 0      # số lần fallback liên tiếp
        self.focus: int | None = None      # chỉ số bài người dùng vừa chọn theo số thứ tự

    # -- cập nhật ------------------------------------------------------------
    def add_turn(self, turn: Turn) -> None:
        self.history.append(turn)
        if turn.route == "fallback":
            self.fallback_streak += 1
        else:
            self.fallback_streak = 0

    def remember_results(self, results: list, query: str | None = None) -> None:
        """Chỉ ghi đè khi thực sự có kết quả.

        Nếu lượt này không tìm được gì, ta GIỮ kết quả cũ để người dùng vẫn
        hỏi tiếp được "tóm tắt bài đó" về bài đã nhắc trước đó.
        """
        if results:
            self.last_results = results
            self.focus = None              # danh sách mới -> bỏ lựa chọn cũ
            if query:
                self.last_query = query

    def pick(self, k: int) -> int | None:
        """Chọn bài thứ k (1-based, -1 = bài cuối) trong danh sách vừa hiện.

        Trả chỉ số 0-based, hoặc None nếu k nằm ngoài danh sách. Danh sách KHÔNG
        bị sắp lại, nên hỏi tiếp "bài thứ ba" vẫn đúng bài thứ ba ban đầu.
        """
        n = len(self.last_results)
        idx = n - 1 if k == -1 else k - 1
        if not 0 <= idx < n:
            return None
        self.focus = idx
        return idx

    def remember_category(self, category: str | None) -> None:
        if category:
            self.last_category = category

    # -- truy vấn ------------------------------------------------------------
    @property
    def current_doc(self):
        """Bài báo đang được nhắc tới: bài vừa chọn theo số thứ tự, nếu không thì bài đầu."""
        if not self.last_results:
            return None
        if self.focus is not None and self.focus < len(self.last_results):
            return self.last_results[self.focus]
        return self.last_results[0]

    def needs_help_nudge(self) -> bool:
        """Fallback 2 lần liên tiếp -> chủ động gợi ý cách dùng."""
        return self.fallback_streak >= 2

    def transcript(self) -> str:
        lines = []
        for t in self.history:
            lines.append(f"User: {t.user_text}")
            lines.append(f"Bot : {t.bot_text}")
        return "\n".join(lines)

    def reset(self) -> None:
        self.history.clear()
        self.last_results = []
        self.last_category = None
        self.last_query = None
        self.fallback_streak = 0
        self.focus = None
