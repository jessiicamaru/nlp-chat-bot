"""
intent_classifier.py — Phân loại ý định (intent): Naive Bayes và Logistic Regression tự cài đặt.

CẤU HÌNH HIỆN HÀNH (config.INTENT_*, chọn trên DEV — docs/11, docs/12 mục 5):
Multinomial Naive Bayes trên TF-IDF n-gram KÝ TỰ (2–5, Lab 09), ensemble với cosine
tới câu mẫu gần nhất (w = 0.4), ngưỡng 0.50. Logistic Regression softmax (Lab 06) và
đặc trưng mức từ vẫn nằm trong lưới dò. Lưu ý: các cấu hình đầu bảng chỉ cách nhau
vài phần mười điểm trên 55 câu DEV — đặc trưng ký tự tạo khác biệt thật, còn việc
chọn NB hay logreg gần như là nhiễu thống kê.

Phần dưới giải thích Naive Bayes — bộ phân loại của bản nộp và của cấu hình hiện hành.

Vì sao chọn Naive Bayes cho bài toán này:
  - Tập train rất nhỏ (164 câu, 14 intent). Mô hình phức tạp sẽ overfit ngay.
  - Naive Bayes hội tụ nhanh với ít dữ liệu và cho ra XÁC SUẤT, nhờ đó ta đặt
    được ngưỡng tin cậy: dưới ngưỡng thì chuyển sang retrieval thay vì đoán bừa.
  - Toàn bộ mô hình chỉ là hai bảng đếm -> giải thích được từng dự đoán.

Công thức (Multinomial NB với làm mịn Laplace):

    P(c)      = số document lớp c / tổng số document

    P(t | c)  = (count(t, c) + alpha) / (sum_t' count(t', c) + alpha * |V|)

    c_hat     = argmax_c [ log P(c) + sum_t tf(t, d) * log P(t | c) ]

Tính trên miền log để tránh tràn số (nhân hàng trăm xác suất nhỏ sẽ về 0).
Làm mịn Laplace (alpha) cần thiết vì nếu một term chưa từng xuất hiện trong
lớp c thì P(t|c) = 0 và tích toàn bộ bị triệt tiêu, dù các term khác khớp rất tốt.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import re

import numpy as np
from scipy import optimize, sparse

from config import (
    CONFIG_INTENT,
    INTENT_C,
    INTENT_CHAR_RANGE,
    INTENT_FEATURES,
    INTENT_MODEL,
    INTENT_W_NB,
    INTENTS_PATH,
    TFIDF_NGRAM_RANGE,
)
from preprocess import fold_query, fold_tokens, has_diacritics, normalize_basic, strip_accents, tokenize
from vectorizer import TfidfVectorizer, cosine_similarity, normalize_l2


# ---------------------------------------------------------------------------
# Multinomial Naive Bayes
# ---------------------------------------------------------------------------
class MultinomialNaiveBayes:
    """Naive Bayes đa thức, viết tay bằng NumPy."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes_: list[str] = []
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None   # (n_classes, n_features)

    def fit(self, X: sparse.csr_matrix, y: list[str]) -> "MultinomialNaiveBayes":
        X = sparse.csr_matrix(X)
        self.classes_ = sorted(set(y))
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        class_index = {c: i for i, c in enumerate(self.classes_)}

        # Đếm tổng trọng số term theo từng lớp.
        counts = np.zeros((n_classes, n_features), dtype=np.float64)
        class_doc_counts = np.zeros(n_classes, dtype=np.float64)

        for row_idx, label in enumerate(y):
            ci = class_index[label]
            class_doc_counts[ci] += 1
            row = X.getrow(row_idx)
            counts[ci, row.indices] += row.data

        # Tiên nghiệm P(c) trên miền log.
        self.class_log_prior_ = np.log(class_doc_counts / class_doc_counts.sum())

        # Likelihood P(t|c) có làm mịn Laplace.
        smoothed = counts + self.alpha
        self.feature_log_prob_ = np.log(
            smoothed / smoothed.sum(axis=1, keepdims=True)
        )
        return self

    def joint_log_likelihood(self, X: sparse.csr_matrix) -> np.ndarray:
        """log P(c) + sum_t tf(t,d) * log P(t|c) cho từng lớp."""
        X = sparse.csr_matrix(X)
        return np.asarray(X @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        """Chuyển log-likelihood về xác suất bằng softmax ổn định số học."""
        jll = self.joint_log_likelihood(X)
        # Trừ max từng hàng trước khi exp -> tránh tràn số.
        jll = jll - jll.max(axis=1, keepdims=True)
        probs = np.exp(jll)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, X: sparse.csr_matrix) -> list[str]:
        idx = self.joint_log_likelihood(X).argmax(axis=1)
        return [self.classes_[i] for i in idx]


# ---------------------------------------------------------------------------
# Logistic Regression đa lớp (softmax) — Lab 06
# ---------------------------------------------------------------------------
class SoftmaxRegression:
    """Logistic Regression đa lớp (multinomial / softmax), viết tay bằng NumPy + SciPy.

    Lab 06 so sánh Naive Bayes / Logistic Regression / Linear SVM trên cùng một
    biểu diễn TF-IDF; Lab 09 dùng TF-IDF n-gram ký tự + Logistic Regression cho
    intent. Bản này tự cài đặt để lõi bot vẫn không gọi sklearn lúc chạy
    (tests/test_vectorizer.py đối chiếu với sklearn).

    Mô hình:   P(c | x) = softmax(x W + b)_c

    Hàm mục tiêu (cùng cực tiểu với sklearn LogisticRegression, penalty="l2"):

        J(W, b) = C * sum_i s_i * (-log P(y_i | x_i))  +  0.5 * ||W||^2

    s_i là trọng số mẫu; class_weight="balanced" đặt s_i = n / (k * n_{y_i}) để
    lớp ít câu mẫu không bị lớp nhiều câu mẫu lấn át. b (intercept) không bị
    phạt. Gradient:

        dJ/dW = C * X^T (S (P - Y)) + W        dJ/db = C * sum_i s_i (P_i - Y_i)

    Tối ưu bằng L-BFGS (scipy.optimize) — bài toán lồi nên mọi điểm dừng đều là
    cực tiểu toàn cục, kết quả không phụ thuộc khởi tạo.
    """

    def __init__(self, C: float = 1.0, class_weight: str | None = "balanced",
                 max_iter: int = 1000, tol: float = 1e-8):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.tol = tol
        self.classes_: list[str] = []
        self.coef_: np.ndarray | None = None        # (n_classes, n_features)
        self.intercept_: np.ndarray | None = None   # (n_classes,)

    @staticmethod
    def _softmax(Z: np.ndarray) -> np.ndarray:
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def fit(self, X: sparse.csr_matrix, y: list[str]) -> "SoftmaxRegression":
        X = sparse.csr_matrix(X, dtype=np.float64)
        self.classes_ = sorted(set(y))
        index = {c: i for i, c in enumerate(self.classes_)}
        n, d = X.shape
        k = len(self.classes_)
        yi = np.array([index[c] for c in y])
        Y = np.zeros((n, k))
        Y[np.arange(n), yi] = 1.0

        counts = np.bincount(yi, minlength=k).astype(np.float64)
        s = (n / (k * counts))[yi] if self.class_weight == "balanced" else np.ones(n)
        C = self.C

        def objective(theta: np.ndarray):
            W = theta[: d * k].reshape(d, k)
            b = theta[d * k:]
            Z = np.asarray(X @ W) + b
            Zs = Z - Z.max(axis=1, keepdims=True)
            log_norm = np.log(np.exp(Zs).sum(axis=1))
            log_p = Zs[np.arange(n), yi] - log_norm
            loss = C * float(-(s * log_p).sum()) + 0.5 * float((W * W).sum())
            G = (np.exp(Zs - log_norm[:, None]) - Y) * s[:, None] * C   # (n, k)
            gW = np.asarray(X.T @ G) + W
            gb = G.sum(axis=0)
            return loss, np.concatenate([gW.ravel(), gb])

        res = optimize.minimize(objective, np.zeros(d * k + k), jac=True, method="L-BFGS-B",
                                options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-12})
        self.coef_ = res.x[: d * k].reshape(d, k).T.copy()
        self.intercept_ = res.x[d * k:].copy()
        self.n_iter_ = int(res.nit)
        return self

    def decision_function(self, X: sparse.csr_matrix) -> np.ndarray:
        return np.asarray(sparse.csr_matrix(X) @ self.coef_.T) + self.intercept_

    def predict_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        return self._softmax(self.decision_function(X))

    def predict(self, X: sparse.csr_matrix) -> list[str]:
        return [self.classes_[i] for i in self.decision_function(X).argmax(axis=1)]


# ---------------------------------------------------------------------------
# Đặc trưng n-gram ký tự cho câu ngắn — Lab 09
# ---------------------------------------------------------------------------
_NON_WORD = re.compile(r"[^\w\s]")


def char_ngram_doc(text: str, folded: bool = False, n_range=INTENT_CHAR_RANGE) -> list[str]:
    """Câu -> danh sách n-gram KÝ TỰ trong phạm vi từng từ (như sklearn char_wb).

        "cảm ơn" (n=2..3) -> " c" "cả" "ảm" "m " " cả" "cảm" "ảm " ...

    Vì sao giúp intent: câu hỏi chỉ 2-5 từ, một từ lạ hay một lỗi gõ là mất
    phần lớn bằng chứng mức từ. N-gram ký tự vẫn khớp được phần còn lại
    ("thanks" ~ "thank", "cảm ơnnn" ~ "cảm ơn") và không phụ thuộc tách từ.
    `folded=True` bỏ dấu trước, dùng cho người gõ không dấu.
    """
    s = _NON_WORD.sub(" ", normalize_basic(text).lower())
    if folded:
        s = strip_accents(s)
    grams: list[str] = []
    for word in s.split():
        w = f" {word} "
        for n in range(n_range[0], n_range[1] + 1):
            if len(w) <= n:
                grams.append(w)        # từ ngắn: đếm nguyên từ MỘT lần, như sklearn
                break
            grams.extend(w[i: i + n] for i in range(len(w) - n + 1))
    return grams


# ---------------------------------------------------------------------------
# Bộ phân loại intent hoàn chỉnh (preprocessing + TF-IDF + NB)
# ---------------------------------------------------------------------------
class IntentClassifier:
    """Gói toàn bộ: câu thô -> tiền xử lý -> TF-IDF -> ensemble -> (intent, độ tin cậy).

    ENSEMBLE HAI TÍN HIỆU — đây là kết quả rút ra từ thực nghiệm, không phải
    lựa chọn tùy tiện:

    Tín hiệu 1 — Naive Bayes posterior P(c | câu).
        Ưu: có cơ sở xác suất, tổng hợp bằng chứng từ MỌI term trong câu.
        Nhược: với câu ngắn (2-3 token) phân phối rất PHẲNG. Đo thực tế:
        "cảm ơn nhé" chỉ đạt 0.189 dù intent đúng hiển nhiên, vì softmax trên
        14 lớp với vector đã chuẩn hóa L2 cho chênh lệch log-likelihood rất nhỏ.

    Tín hiệu 2 — cosine similarity tới pattern gần nhất của từng lớp.
        Ưu: trả lời trực tiếp câu hỏi "ta đã từng thấy câu nào giống thế này
        chưa?", rất nhạy với câu ngắn. "bye" -> 1.000 vì trùng khớp pattern.
        Nhược: chỉ nhìn MỘT pattern gần nhất, dễ bị đánh lừa bởi từ chung
        chung ("hôm nay" kéo "thời tiết sao hỏa hôm nay" lên 0.478).

    Hai nhược điểm này bù trừ cho nhau, nên ta lấy trung bình có trọng số.
    Trọng số `w_nb` và ngưỡng chấp nhận được dò bằng `evaluate.py` trên tập
    DEV, chứ không chọn bằng cảm tính.

    Lịch sử: bản nộp dò được w_nb = 1.0 (NB thuần, đặc trưng mức từ) — "thanks nhé"
    chỉ đạt 0.18, dưới ngưỡng 0.25. Với đặc trưng n-gram KÝ TỰ, ensemble lại thắng:
    cấu hình hiện hành w = 0.4 (40% xác suất NB + 60% cosine tới câu mẫu gần nhất).
    """

    MODELS = ("nb", "logreg")
    FEATURES = ("word", "char", "word+char")

    def __init__(self, alpha: float = 0.3, ngram_range=TFIDF_NGRAM_RANGE, w_nb: float = INTENT_W_NB,
                 model: str = INTENT_MODEL, features: str = INTENT_FEATURES, C: float = INTENT_C):
        if model not in self.MODELS:
            raise ValueError(f"model phai thuoc {self.MODELS}, nhan duoc {model!r}")
        if features not in self.FEATURES:
            raise ValueError(f"features phai thuoc {self.FEATURES}, nhan duoc {features!r}")
        # alpha nhỏ hơn 1.0 vì tập train nhỏ và các intent tách biệt khá rõ;
        # làm mịn quá mạnh sẽ kéo mọi lớp về gần nhau.
        self.alpha = alpha
        self.model_name = model
        self.features = features
        self.C = C
        self.w_nb = w_nb

        # Kênh mức TỪ (Lab 03 + 04) và kênh n-gram KÝ TỰ (Lab 09). Mỗi kênh có
        # một bản cho câu có dấu và một bản đã BỎ DẤU cho người gõ không dấu
        # ("cam on nhe") — xem preprocess.strip_accents.
        self.vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=1, sublinear_tf=True)
        self.folded_vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=1, sublinear_tf=True)
        self.char_vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=1, sublinear_tf=True)
        self.folded_char_vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=1, sublinear_tf=True)
        self.model = self._new_model()
        self.folded_model = self._new_model()

        self.intents: dict[str, dict] = {}
        self.fallback_responses: list[str] = []

        # Lưu lại ma trận pattern để tính tín hiệu cosine lúc dự đoán.
        self.pattern_matrix = None
        self.folded_pattern_matrix = None
        self.pattern_labels: np.ndarray | None = None
        self._feature_names: list[str] = []
        self._trained = False

    def _new_model(self):
        if self.model_name == "logreg":
            return SoftmaxRegression(C=self.C, class_weight="balanced")
        return MultinomialNaiveBayes(alpha=self.alpha)

    # -- nạp dữ liệu ---------------------------------------------------------
    def load_intents(self, path: Path | None = None) -> tuple[list[str], list[str]]:
        path = Path(path) if path else INTENTS_PATH
        data = json.loads(path.read_text(encoding="utf-8"))

        texts: list[str] = []
        labels: list[str] = []
        for intent in data["intents"]:
            tag = intent["tag"]
            self.intents[tag] = intent
            for pattern in intent["patterns"]:
                texts.append(pattern)
                labels.append(tag)

        self.fallback_responses = data.get("fallback", {}).get("responses", [])
        return texts, labels

    # -- đặc trưng -----------------------------------------------------------
    def _combine(self, Xw, Xc):
        """Ghép kênh từ + kênh ký tự theo cấu hình. Ghép xong chuẩn hóa L2 lại
        để tín hiệu cosine vẫn nằm trong [0, 1] và hai kênh có trọng số ngang nhau."""
        if self.features == "word":
            return Xw
        if self.features == "char":
            return Xc
        return normalize_l2(sparse.hstack([Xw, Xc]).tocsr())

    def _transform(self, text: str, folded: bool):
        if folded:
            Xw = self.folded_vectorizer.transform([fold_query(text)])
            Xc = self.folded_char_vectorizer.transform([char_ngram_doc(text, folded=True)])
        else:
            Xw = self.vectorizer.transform([tokenize(text, CONFIG_INTENT)])
            Xc = self.char_vectorizer.transform([char_ngram_doc(text)])
        return self._combine(Xw, Xc)

    # -- huấn luyện ----------------------------------------------------------
    def fit(self, texts: list[str], labels: list[str]) -> "IntentClassifier":
        docs = [tokenize(t, CONFIG_INTENT) for t in texts]
        X = self._combine(self.vectorizer.fit_transform(docs),
                          self.char_vectorizer.fit_transform([char_ngram_doc(t) for t in texts]))
        self.model.fit(X, labels)
        self.pattern_matrix = X
        self.pattern_labels = np.array(labels)

        # Bản bỏ dấu, dùng cùng nhãn.
        Xf = self._combine(
            self.folded_vectorizer.fit_transform([fold_tokens(doc) for doc in docs]),
            self.folded_char_vectorizer.fit_transform([char_ngram_doc(t, folded=True) for t in texts]))
        self.folded_model.fit(Xf, labels)
        self.folded_pattern_matrix = Xf

        word_names = list(self.vectorizer.feature_names_)
        char_names = [f"«{g}»" for g in self.char_vectorizer.feature_names_]
        self._feature_names = {"word": word_names, "char": char_names,
                               "word+char": word_names + char_names}[self.features]
        self._trained = True
        return self

    # -- tính điểm -----------------------------------------------------------
    def _class_scores(self, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Trả (điểm ensemble, xác suất của mô hình, cosine theo lớp), hoặc None nếu không có căn cứ."""
        if not tokenize(text, CONFIG_INTENT):
            return None

        # Câu không dấu -> dùng bộ mô hình đã bỏ dấu.
        folded = not has_diacritics(text)
        model = self.folded_model if folded else self.model
        patterns = self.folded_pattern_matrix if folded else self.pattern_matrix

        X = self._transform(text, folded)
        # Không đặc trưng nào khớp -> mô hình không có bằng chứng gì.
        if X.nnz == 0:
            return None

        probs = model.predict_proba(X)[0]

        # Cosine tới pattern gần nhất CỦA TỪNG LỚP.
        sims = cosine_similarity(X, patterns)[0]
        cos_per_class = np.zeros(len(model.classes_), dtype=np.float64)
        for i, cls in enumerate(model.classes_):
            mask = self.pattern_labels == cls
            if mask.any():
                cos_per_class[i] = sims[mask].max()

        ensemble = self.w_nb * probs + (1.0 - self.w_nb) * cos_per_class
        return ensemble, probs, cos_per_class

    def train_from_file(self, path: Path | None = None) -> "IntentClassifier":
        texts, labels = self.load_intents(path)
        return self.fit(texts, labels)

    # -- dự đoán -------------------------------------------------------------
    def predict(self, text: str) -> tuple[str, float]:
        """Trả (tag, độ tin cậy ensemble). Không có căn cứ -> ('', 0.0)."""
        if not self._trained:
            raise RuntimeError("Phai train truoc khi predict.")

        scores = self._class_scores(text)
        if scores is None:
            return "", 0.0

        ensemble = scores[0]
        best = int(ensemble.argmax())
        return self.model.classes_[best], float(ensemble[best])

    def predict_top_k(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        """Xem k intent có điểm cao nhất — dùng khi phân tích lỗi."""
        scores = self._class_scores(text)
        if scores is None:
            return []
        ensemble = scores[0]
        order = np.argsort(-ensemble)[:k]
        return [(self.model.classes_[i], float(ensemble[i])) for i in order]

    # -- phản hồi ------------------------------------------------------------
    def get_response(self, tag: str, rng: random.Random | None = None) -> str:
        rng = rng or random
        intent = self.intents.get(tag)
        if not intent or not intent.get("responses"):
            return self.get_fallback(rng)
        return rng.choice(intent["responses"])

    def get_fallback(self, rng: random.Random | None = None) -> str:
        rng = rng or random
        if not self.fallback_responses:
            return "Xin lỗi, mình chưa hiểu ý bạn."
        return rng.choice(self.fallback_responses)

    def get_action(self, tag: str) -> str:
        return self.intents.get(tag, {}).get("action", "reply")

    # -- giải thích ----------------------------------------------------------
    def explain(self, text: str, k: int = 8) -> dict:
        """Cho biết đặc trưng nào đẩy câu về intent nào — phục vụ error analysis.

        Naive Bayes: đóng góp = trọng số đặc trưng x log P(t | lớp thắng).
        Logistic Regression: đóng góp = trọng số đặc trưng x hệ số của lớp thắng.
        N-gram ký tự được in trong «».
        """
        tokens = tokenize(text, CONFIG_INTENT)
        folded = not has_diacritics(text)
        tag, conf = self.predict(text)

        contributions: list[tuple[str, float]] = []
        if tag and tokens and not folded:
            X = self._transform(text, folded)
            ci = self.model.classes_.index(tag)
            weights = (self.model.feature_log_prob_[ci]
                       if isinstance(self.model, MultinomialNaiveBayes) else self.model.coef_[ci])
            for idx, val in zip(X.indices, X.data):
                contributions.append((self._feature_names[idx], float(val * weights[idx])))
            contributions.sort(key=lambda x: x[1], reverse=True)
        n_word_known = self.vectorizer.transform([tokens]).nnz if tokens and not folded else 0

        return {
            "input": text,
            "tokens": tokens,
            "intent": tag,
            "confidence": conf,
            "model": f"{self.model_name} / {self.features}",
            "top_intents": self.predict_top_k(text, 3),
            "term_contributions": contributions[:k],
            "oov_ratio": 1.0 - (n_word_known / len(tokens)) if tokens and not folded else 0.0,
        }
