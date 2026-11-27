# Ghi chú cải tiến — đối chiếu Lab 01–10 với đồ án

> Ghi lại ngày 2026-11-16. Đã làm các mục 1–5 trên nhánh `cai-tien-tu-labs` (kết quả: docs/11). Đã làm hết mục 1–6 (mục 6: tìm theo nghĩa, docs/12 — tùy chọn, `--semantic`). Mục 4: đã chấm tay, P@1 = 30/30.

## Tóm tắt đối chiếu

| Lab | Lab dạy gì | Đồ án đã có | Khoảng trống |
|---|---|---|---|
| 01 | sent/word tokenize, POS, NER, Regex | `entities.py`, `retriever.py` | — |
| 02 | crawl requests + BeautifulSoup | `crawler.py` + crawl hằng ngày | — |
| 03 | `preprocess_vi(text, config)` | `preprocess.py`, 2 config, xử lý không dấu | — |
| 04 | BoW / TF-IDF / cosine (sklearn) | `vectorizer.py` tự cài đặt, đối chiếu sklearn | — |
| 05 | Word2Vec (gensim) | `word2vec.py` tự cài đặt, chỉ thí nghiệm | — |
| 06 | NB / LogReg / LinearSVM, Dummy baseline, fit TF-IDF chỉ trên train | chỉ Naive Bayes cho intent | chưa so LR/SVM, chưa có Dummy baseline |
| 07 | macro-F1, confusion matrix, hypothesis → đổi 1 thứ → before/after, fixed / new_errors / still_wrong | dev/test, KTC 95%, sign test, `compare_improvements.py` | chưa có confusion matrix intent, chưa phân nhóm fixed/new_errors/still_wrong |
| 08 | CNN / LSTM (Keras) | không có | hợp lý (164 pattern) — chỉ cần GIẢI THÍCH trong báo cáo |
| 09 | intent bằng char_wb n-gram (2,5) + LR balanced; slot filling; state machine; predict_proba chưa calibrate | intent NB n-gram TỪ; `DialogueState` | chưa thử n-gram KÝ TỰ cho intent |
| 10 | search, recommend(doc_id), P@k nhãn 0/1/2 chấm tay, so text_fields, lưu index, semantic extension | search mạnh hơn lab; cache joblib; so trường index (fuzzy) | chưa có "bài tương tự"; chưa có đánh giá nhãn chấm tay |

README mục "Kiến thức từ các lab" mới dừng ở Lab 05.

## Thí nghiệm nhanh (sklearn, chỉ để thăm dò) — intent

Train trên 164 pattern của `data/intents/intents_vi.json`, đo argmax (chưa áp ngưỡng) trên tập intent dev (55 câu) / test (32 câu):

| Mô hình | dev acc | dev macro-F1 | test acc | test macro-F1 |
|---|---|---|---|---|
| HIỆN TẠI: NB n-gram từ | 0.727 | 0.715 | 0.656 | 0.574 |
| char(2,5) + LR balanced (Lab 09) | 0.800 | 0.811 | 0.688 | 0.662 |
| char(2,5) + LinearSVC (Lab 06) | 0.800 | 0.811 | 0.719 | 0.661 |
| char(2,5) + NB | 0.764 | 0.733 | 0.625 | 0.596 |
| word + char + LR | 0.782 | 0.779 | 0.719 | 0.671 |

Test chỉ 32 câu → chênh 1–2 câu, CHƯA có ý nghĩa thống kê. Nếu đưa vào bot phải tự cài đặt
(đã có code n-gram ký tự ở index dự phòng gõ sai).

## Việc cần làm (ưu tiên giảm dần)

1. [x] Cập nhật README + báo cáo: bảng "Kiến thức từ các lab" thêm Lab 06–10 (rẻ, ảnh hưởng điểm nhiều nhất).
   Thêm luôn bảng đối chiếu Rasa ↔ đồ án (labs/rasa): nlu.yml ↔ intents_vi.json, NLU pipeline ↔
   intent_classifier.py, entity ↔ entities.py, slot ↔ DialogueState, responses ↔ responses trong JSON,
   custom action ↔ các hàm `_act_*` trong chatbot.py. Giải thích vì sao KHÔNG dùng Rasa (lõi phải tự
   cài đặt; Rasa nặng, kén phiên bản Python; đồ án đã có đủ thành phần tương đương).
2. [x] Intent: thêm đặc trưng n-gram ký tự (Lab 09) + so LR/SVM (Lab 06); dò trên dev, báo cáo trên test. Có thể giúp hạn chế #10 ("...đúng không").
   -> ĐÃ LÀM: logreg + n-gram ký tự, test 16 -> 21/26; đổi lại từ chối ngoài phạm vi 19 -> 16/24.
3. [x] Chức năng "bài tương tự" (`recommend` Lab 10; cùng mô hình với RASA 3 — bot gợi ý phim:
   intent recommend + xác định bài gốc + cosine TF-IDF + top 3). Làm tốt hơn bài lab: dùng ma trận
   TF-IDF đã cache (lab dựng lại mỗi lần hỏi); bài gốc lấy từ `state.current_doc` ("còn bài nào giống
   bài đó không") hoặc tìm tiêu đề gần đúng bằng index n-gram ký tự (lab đòi gõ đúng y tên).
   -> ĐÃ LÀM: retriever.similar + intent bai_tuong_tu.
3b. [x] Bảng đồng nghĩa viết tay để mở rộng câu hỏi (ý từ synonyms của RASA 1): "xe hơi" → "ô tô",
   "hỏa tiễn" → "tên lửa", "thầy thuốc" → "bác sĩ"... Giảm hạn chế #1 mà vẫn from scratch, nhắm đúng
   chỗ Word2Vec thất bại (từ người dùng gõ không có trong kho). Chỉ phủ từ đã khai báo → đo trên
   `data/eval/test_paraphrase.json` (dò trên dev_paraphrase) trước khi giữ lại.
   -> ĐÃ THỬ: không tăng câu trả lời đúng trên dev (7 -> 7), test 13 -> 12 -> TẮT.
4. [x] Đánh giá truy hồi bằng nhãn chấm tay 0/1/2 + P@k (Lab 10) — sửa hạn chế #12 (nhãn vàng URL cũ dần).
5. [x] Lab 06–07: confusion matrix intent, Dummy baseline, phân nhóm fixed/new_errors/still_wrong trong `tools/compare_improvements.py`.
6. [x] (Tùy chọn) Semantic search bằng sentence embedding đa ngôn ngữ (Lab 10 extension) như lớp tắt mặc định — đo trên `data/eval/test_paraphrase.json`; xử lý được từ đồng nghĩa.

Không cần: CNN/LSTM (Lab 08), slot filling (Lab 09) — chỉ giải thích lý do trong báo cáo.
