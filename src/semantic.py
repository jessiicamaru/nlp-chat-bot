"""
semantic.py — Lớp TÌM THEO NGHĨA bằng sentence embedding huấn luyện sẵn (tùy chọn, mặc định tắt).

## Vì sao cần, sau khi Word2Vec và bảng đồng nghĩa đều thất bại

TF-IDF so khớp MẶT CHỮ. Câu hỏi DIỄN ĐẠT LẠI ("chả giò chiên bị khét hai đầu"
cho bài "Vì sao nem rán thường cháy đen hai đầu?") gần như không chung từ nào với
bài, nên bị từ chối: trên test_paraphrase bot chỉ trả lời đúng 13/28. Hai cách tự
làm đều không cứu được (docs/10, docs/11):
  - Word2Vec tự huấn luyện: kho 532 bài không chứa chính những từ người dùng gõ.
  - Bảng đồng nghĩa viết tay: câu diễn đạt lại không thay TỪNG từ mà kể lại sự việc.

Cách còn lại là một mô hình đã học nghĩa từ dữ liệu rất lớn bên ngoài — đúng phần
mở rộng của Lab 10 (`semantic_extension.py`), cùng mô hình:
`paraphrase-multilingual-MiniLM-L12-v2` (huấn luyện để câu cùng nghĩa có vector gần
nhau, có tiếng Việt).

## Vì sao là TÙY CHỌN, mặc định TẮT

Đây là mô hình TIỀN HUẤN LUYỆN — nằm ngoài phạm vi "lõi tự cài đặt", giống RAG
(docs/07). Lõi bot không import module này; chỉ khi bật SEMANTIC_ENABLED thì
retriever mới nạp nó, và thiếu thư viện / thiếu mô hình thì bot vẫn chạy như cũ.

## Vị trí trong luồng: đường dự phòng CUỐI, giống chống gõ sai

    TF-IDF mức từ  --(từ chối)-->  n-gram ký tự (gõ sai)  --(từ chối)-->  theo nghĩa

Câu mà TF-IDF đã trả lời thì giữ nguyên kết quả; lớp này chỉ thử cứu câu bị TỪ
CHỐI, và chấp nhận khi cosine embedding >= SEMANTIC_THRESHOLD (dò trên DEV). Câu trả
lời VẪN trích nguyên văn từ bài báo — mô hình chỉ giúp TÌM bài, không viết câu nào.

Văn bản đưa vào mô hình: tiêu đề + mô tả (như Lab 10). Mô hình chỉ đọc ~128 token
đầu nên thân bài dài không giúp gì. Vector của kho được cache ra đĩa theo
(tên mô hình + nội dung), lần sau không phải mã hóa lại.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from config import MODELS_DIR, SEMANTIC_MODEL
from preprocess import normalize_basic


class SemanticUnavailable(RuntimeError):
    """Thiếu sentence-transformers hoặc không tải được mô hình."""


class SemanticIndex:
    def __init__(self, model_name: str = SEMANTIC_MODEL):
        self.model_name = model_name
        self._model = None
        self.doc_embeddings: np.ndarray | None = None

    # -- mô hình -------------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:      # thư viện là tùy chọn
                raise SemanticUnavailable(
                    "Cần `pip install sentence-transformers` để bật SEMANTIC_ENABLED") from exc
            try:
                self._model = SentenceTransformer(self.model_name, device="cpu")
            except Exception as exc:        # không có mạng lần đầu, tên mô hình sai...
                raise SemanticUnavailable(f"Không nạp được mô hình {self.model_name}: {exc}") from exc
        return self._model

    @staticmethod
    def doc_text(row) -> str:
        title = normalize_basic(row.get("title", ""))
        desc = normalize_basic(row.get("description", ""))
        return f"{title}. {desc}".strip(". ")

    def encode(self, texts: list[str]) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True)
        return np.asarray(emb, dtype=np.float32)

    # -- index ---------------------------------------------------------------
    def fit(self, df) -> "SemanticIndex":
        texts = [self.doc_text(row) for _, row in df.iterrows()]
        h = hashlib.sha256((self.model_name + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
        cache = Path(MODELS_DIR) / f"semantic_{h}.npy"
        if cache.exists():
            self.doc_embeddings = np.load(cache)
        else:
            self.doc_embeddings = self.encode(texts)
            np.save(cache, self.doc_embeddings)
        return self

    def scores(self, query: str) -> np.ndarray:
        """Cosine giữa câu hỏi và mọi bài (vector đã chuẩn hóa L2 -> tích vô hướng)."""
        if self.doc_embeddings is None:
            raise RuntimeError("Phai goi fit() truoc khi scores().")
        q = self.encode([normalize_basic(query)])[0]
        return self.doc_embeddings @ q
