# 11. Cải tiến từ Lab 06–10 và bài RASA

> Nhánh `cai-tien-tu-labs`. Đối chiếu lại toàn bộ 10 bài lab và 2 bài RASA với đồ
> án, rồi làm các việc còn thiếu. Mỗi thay đổi được quyết định bằng **luật viết
> trước khi chạy**, dò trên DEV, báo cáo MỘT lần trên TEST — như docs/06.

## 1. Đối chiếu: lab dạy gì, đồ án đã có gì

| Lab | Lab dạy | Trước nhánh này | Sau nhánh này |
|---|---|---|---|
| 01–05 | tách từ, crawl, tiền xử lý, TF-IDF, Word2Vec | đủ, phần lớn tự cài đặt | không đổi |
| 06 | NB / Logistic Regression / Linear SVM, Dummy baseline | chỉ Naive Bayes cho intent | **Logistic Regression softmax tự cài đặt**, so với NB trong cùng lưới dò; Dummy baseline trong báo cáo |
| 07 | macro-F1, confusion matrix, trước/sau theo từng câu | dev/test, KTC 95%, kiểm định dấu | thêm **ma trận nhầm lẫn intent**, nhóm **fixed / new_errors / still_wrong** |
| 08 | CNN / LSTM | không có | vẫn không (mục 6) |
| 09 | intent bằng **n-gram ký tự** + LR; slot; trạng thái | intent n-gram mức từ; `DialogueState` | **n-gram ký tự (2–5) cho intent — đang dùng** |
| 10 | search, **recommend**, P@k với nhãn chấm tay | search mạnh hơn lab; cache | **"bài tương tự"** (`retriever.similar`, intent `bai_tuong_tu`); **bảng chấm tay + P@k** |
| RASA 1 | intent / entity / slot / stories / **synonyms** | — | **bảng đồng nghĩa** — thử, kết quả âm, tắt (mục 3) |
| RASA 3 | custom action gợi ý phim bằng TF-IDF + cosine | — | chính là "bài tương tự" (mục 2) |

### Khái niệm Rasa ↔ module của đồ án

Đồ án không dùng Rasa (lõi phải tự cài đặt; Rasa nặng và kén phiên bản Python),
nhưng có đủ các thành phần tương đương:

| Rasa | Đồ án |
|---|---|
| `nlu.yml` (intent + câu mẫu) | `data/intents/intents_vi.json` |
| NLU pipeline (featurizer + classifier) | `intent_classifier.py` (TF-IDF n-gram ký tự + Logistic Regression tự cài đặt) |
| entity extractor | `entities.py` (NER underthesea + Regex) |
| slot | `DialogueState` (bài vừa xem, chuyên mục vừa nêu) |
| `responses` trong `domain.yml` | `responses` trong intents JSON |
| custom action (`actions.py`) | các hàm `_act_*` trong `chatbot.py` |
| stories / rules | luật định tuyến trong `NewsChatbot.respond` (ngưỡng intent -> action hoặc truy hồi) |
| synonyms | `data/resources/synonyms_vi.json` (đang tắt) |

## 2. "Bài tương tự" (Lab 10 recommend, RASA 3)

`retriever.similar(doc_id)` so vector TF-IDF của **một bài** với mọi bài khác
(content-based recommendation), dùng lại đúng ma trận index đã cache — khác bài
RASA 3 dựng lại TF-IDF mỗi lần hỏi. Bỏ chính bài đó và bài trùng tiêu đề.

Intent mới `bai_tuong_tu` (12 câu mẫu). Hai trường hợp:

- "còn bài nào tương tự không" — **không có chủ đề**: dùng bài vừa nhắc tới trong
  hội thoại. Chưa xem bài nào thì hỏi lại, không gợi ý bừa.
- "có bài nào giống vụ iphone 18 không" — **có chủ đề**: tìm bài đó như câu hỏi
  bình thường, rồi gắn thêm danh sách bài tương tự. Nhờ vậy nếu classifier nhận
  nhầm một câu hỏi tin tức thành intent này, người dùng vẫn nhận đúng câu trả lời.

Sau khi gợi ý, "cho mình link" / "tóm tắt bài đó" áp lên các bài vừa gợi ý.
`SIMILAR_MIN_SCORE = 0.05` đặt tay — không có tập nhãn "bài nào tương tự bài
nào" để dò. 4 kiểm thử hồi quy mới trong `tests/test_chatbot.py`, gồm một test so
điểm của `similar()` với cosine tính trực tiếp.

## 3. Bảng đồng nghĩa (RASA 1 synonyms) — kết quả âm

Ý tưởng: Word2Vec thất bại vì từ người dùng gõ ("hỏa tiễn", "thầy thuốc") **không
có trong kho** (docs/10). Bảng viết tay thì không cần kho chứa từ nguồn, chỉ cần
chứa từ đích. Câu hỏi chứa từ nguồn -> **nối thêm** từ đích (không thay thế).

- 60 cặp viết từ hiểu biết chung về tiếng Việt báo chí; `tools/build_synonyms.py`
  giữ 55 cặp có từ đích xuất hiện trong ít nhất 2 bài. Bỏ "xe hơi -> ô tô" vì
  kho không có bài nào chứa "ô tô".
- **Luật quyết định (viết trước khi chạy):** bật nếu trên dev, câu diễn đạt lại
  được trả lời đúng NHIỀU hơn, còn câu từ khóa và câu ngoài phạm vi không kém đi.
- **Minh bạch:** người viết bảng đã thấy 6 câu đầu của `test_paraphrase` trước
  khi viết, nên test được báo cáo cả khi bỏ 6 câu đó.

Kết quả (`tools/exp_synonyms.py`, `data/eval/synonyms_report.txt`):

| | TẮT | BẬT |
|---|---|---|
| dev_paraphrase — trả lời đúng | 7/19 | 7/19 |
| dev_paraphrase — R@1 (không xét ngưỡng) | 11/19 | **13/19** |
| dev từ khóa — trả lời đúng | 111/114 | 111/114 |
| dev ngoài phạm vi — bị chặn | 34/36 | 34/36 |
| test_paraphrase (28 câu) — trả lời đúng | 13 | 12 |
| test_paraphrase bỏ 6 câu đã thấy (22) | 11 | 10 |
| test từ khóa — trả lời đúng | 107/122 | 107/122 |

**Quyết định: TẮT** (`SYNONYMS_ENABLED = False`). Bảng đồng nghĩa đẩy bài đúng lên
hạng 1 ở 2 câu dev nhưng cosine vẫn dưới ngưỡng chấp nhận, nên người dùng không
nhận thêm câu trả lời nào. Trên test còn làm hỏng một câu: "hỏa tiễn dùng lại
được" + "tên lửa" kéo sang một bài tên lửa khác. Cùng kết luận với docs/10: từ
đồng nghĩa không phải nút thắt chính của câu diễn đạt lại — câu *mô tả* lại sự
việc gần như không chung từ nào với bài, đồng nghĩa từng từ không cứu được.

## 4. Intent: n-gram ký tự + Logistic Regression (Lab 06 + Lab 09)

Intent là điểm yếu lớn nhất trước nhánh này (test 61.5%, 16/26). Câu chat rất
ngắn ("thanks nhé", "ừm"): một từ lạ là mất phần lớn bằng chứng mức từ.

### 4.1. Cài đặt

- **n-gram ký tự (2–5) trong phạm vi từng từ** (`char_ngram_doc`) — như
  `char_wb` của Lab 09; khớp sklearn trong `tests/test_vectorizer.py`.
- **Logistic Regression softmax tự cài đặt** (`SoftmaxRegression`): hàm mục tiêu
  `C·Σ s_i·(−log P(y_i|x_i)) + ½‖W‖²`, `class_weight="balanced"`, tối ưu L-BFGS.
  Xác suất khớp sklearn `LogisticRegression` tới sai số < 1e-5 trên 8 cấu hình.
- `IntentClassifier(model, features, C)` — giữ nguyên NB và tín hiệu cosine cũ để
  so trong cùng một lưới.

### 4.2. Dò trên DEV, báo cáo trên TEST

Lưới: {NB, logreg C=1, logreg C=10} × {từ, ký tự, từ+ký tự} × w × ngưỡng, chọn theo
cùng tiêu chí cũ (TB accuracy + safety trên dev, `data/eval/test_report_v6.txt`):

| cấu hình tốt nhất của mỗi dòng | dev accuracy | dev safety | TB |
|---|---|---|---|
| NB / từ (cấu hình cũ) | 88.9% | 84.4% | 86.6% |
| NB / ký tự | 88.9% | 95.6% | 92.3% |
| NB / từ+ký tự | 93.3% | 91.2% | 92.3% |
| logreg C=10 / từ | 77.8% | 90.6% | 84.2% |
| **logreg C=10 / ký tự, w=0.8, ngưỡng 0.40** | **93.3%** | **91.9%** | **92.6%** |
| logreg C=10 / từ+ký tự | 95.6% | 89.4% | 92.5% |

Bốn cấu hình có n-gram ký tự đứng sát nhau (92.3–92.6%) — **đặc trưng ký tự mới
là thứ tạo khác biệt**, còn NB hay logreg gần như ngang nhau. Logreg chỉ trên từ
còn kém NB (Lab 06 cũng thấy LR không phải lúc nào cũng thắng NB trên dữ liệu nhỏ).

TEST (một lần, tham số chốt trên dev):

| | TRƯỚC (NB / từ / 0.25) | SAU (logreg / ký tự / 0.40) |
|---|---|---|
| Intent accuracy | 16/26 (61.5%) | **21/26 (80.8%)**, KTC 62–91% |
| Intent macro-F1 | — | 0.915 |
| Safety (thành phần) | 142/152 | 142/152 |
| Baseline Dummy (luôn đoán `chao_hoi`) | 2/26 | 2/26 |

Theo từng câu (Lab 07): **fixed 5** ("ừm", "liệt kê các chủ đề đi", "trả lời như
không", "thanks nhé", "dữ liệu của bạn lấy ở đâu"), **new_errors 0**, **still_wrong 5**
(kiểm định dấu p = 0.062 — 5 thắng / 0 thua nhưng 26 câu là quá ít để chắc chắn).

Ma trận nhầm lẫn còn lại: `huong_dan -> từ chối` (2), `thong_ke_corpus ->
bai_tuong_tu` (1: "tổng cộng có mấy bài" — "bài" kéo về intent mới), `dong_y` và
`che_bai -> từ chối` (1 mỗi loại).

### 4.3. Đầu-cuối — có một đánh đổi

Cùng mã, chỉ đổi cấu hình intent (`data/eval/intent_e2e_before_after.txt`):

| TEST, gọi `bot.respond()` | TRƯỚC | SAU |
|---|---|---|
| câu hỏi tin tức -> đúng bài | 101/122 | **102/122** |
| câu gõ sai -> đúng bài | 90/122 | **92/122** |
| câu ngoài phạm vi -> bot từ chối | **19/24** | 16/24 |

Ba câu ngoài phạm vi trước bị từ chối, nay nhận **câu soạn sẵn**: "hướng dẫn làm
bánh mì sandwich" và "cách nuôi cá betta" -> lời hướng dẫn sử dụng bot ("hướng
dẫn" khớp n-gram ký tự với intent `huong_dan`), "lịch âm hôm nay là ngày bao
nhiêu" -> bảng thống kê kho. Không câu nào bị trả lời bằng **thông tin sai**
(bot không khẳng định gì về bánh mì hay lịch âm), nhưng đó vẫn là câu trả lời
không đúng chỗ.

Giữ cấu hình đã chốt trên dev — đổi lại sau khi xem test thì test thành dev.
Hướng sửa cho lần sau (dò trên dev, không trên test): thêm câu ngoài phạm vi có
"hướng dẫn / cách ..." vào tập dev để tiêu chí safety phạt đúng loại lỗi này.

## 5. Đánh giá bằng nhãn chấm tay (Lab 10)

Nhãn vàng theo URL cũ dần khi kho lớn lên: bài mới về cùng sự việc cũng đúng nhưng
bị tính là sai (README, hạn chế #12). `tools/relevance_eval.py`:

1. `make` — lấy mẫu cố định 30 câu từ TEST, ghi top-5 của bot ra
   `data/eval/relevance_pool.csv`. Bài trùng nhãn vàng điền sẵn 2; còn lại để
   **trống cho người chấm** (0 = không liên quan, 1 = một phần, 2 = trả lời đúng).
   Không suy nhãn từ cosine.
2. `score` — đọc `data/eval/relevance_graded.csv`, tính P@1/3/5 (thường và nghiêm)
   và so với R@1/R@5 theo URL trên cùng các câu.

**Sinh viên đã chấm tay đủ 120 dòng**, có lý do từng dòng (`data/eval/relevance_graded.csv`,
kết quả `data/eval/relevance_report.txt`):

| Chỉ số (30 câu TEST, top-5) | Giá trị |
|---|---|
| P@1 / P@3 / P@5 (liên quan nếu nhãn ≥ 1) | **1,000** / 0,400 / 0,260 |
| P@1 / P@3 / P@5 nghiêm (chỉ nhãn 2) | 0,967 / 0,333 / 0,207 |
| R@1 / R@5 theo URL trên cùng 30 câu | 0,933 / 1,000 |
| Bài liên quan **ngoài** nhãn vàng | 9 dòng (1 điểm 2, 8 điểm 1) |

Bài đứng đầu luôn liên quan (30/30); nhãn URL tính sai 2/30 câu ở hạng 1 — "Việt Nam hợp tác với
Nga về công nghệ lượng tử" (bot đưa một bài khác nhãn nhưng có nói tới lượng tử, chấm 2) và "iPhone 18
Pro Max có mấy màu" (bài nhắc tới màu, chấm 1). P@3, P@5 thấp là tự nhiên: phần lớn câu hỏi chỉ có
một bài đúng trong kho, nên hạng 2–5 hầu như là bài khác chuyện. Kết luận: Recall@1 theo URL **đánh giá
thấp** chất lượng hạng 1 khoảng 7 điểm phần trăm trên mẫu này (khoảng tin cậy rộng — chỉ 30 câu).

## 6. Chọn bài theo số thứ tự (Lab 01 Regex + Lab 09 trạng thái hội thoại)

Bot hay trả về DANH SÁCH (bài liên quan, tin theo chuyên mục, 3 bài tương tự),
nhưng trước đây "bài đó" luôn là bài đầu tiên — "tóm tắt bài thứ hai" bị hiểu sai
(README, hạn chế #5). Giờ:

- `dialogue.parse_ordinal` — Regex trên bản bỏ dấu: "bài thứ hai", "tin số 3",
  "bài đầu tiên", "bài cuối", "số 2"; gõ không dấu cũng nhận. **Không** nhận
  "thứ 2" đứng một mình vì đó thường là ngày trong tuần.
- `DialogueState.pick(k)` / `focus` — đánh dấu bài đã chọn, KHÔNG sắp lại danh
  sách, nên hỏi tiếp "bài thứ ba" vẫn đúng bài thứ ba ban đầu. Danh sách mới thì
  bỏ lựa chọn cũ.
- `NewsChatbot._handle_ordinal` chạy trước định tuyến thường, chỉ khi (1) có cụm
  số thứ tự, (2) phiên đã hiện ít nhất một bài, (3) bỏ cụm đó đi câu không còn
  chủ đề riêng — "tin thứ hai tuần này có gì" còn "tuần" nên vẫn là câu hỏi thường.
  Việc làm với bài đã chọn (tóm tắt / link / bài tương tự) lấy từ intent của phần
  còn lại; không rõ thì mặc định mở (tóm tắt) bài đó. Số vượt danh sách -> bot
  liệt kê lại và nhắc chọn từ 1 đến N.
- Sau khi chọn, "cho mình link" chỉ đưa link bài đã chọn.

4 kiểm thử hồi quy mới (34/34 đạt). Đánh giá đầu-cuối không đổi theo thiết kế: mỗi
câu test chạy trên hội thoại mới, chưa có danh sách nào nên nhánh này không chạy;
`tools/stress_test.py` (136 câu) cho kết quả giống hệt trước và sau thay đổi.

## 7. Những gì KHÔNG làm, và vì sao

- **CNN / LSTM (Lab 08):** intent chỉ có 176 câu mẫu cho 15 lớp — mạng nơ-ron sẽ
  học thuộc. Lab 08 chính nó cho thấy CNN chỉ ngang TF-IDF + SVM trên 400 bài.
  Lõi đồ án cũng phải tự cài đặt.
- **Slot filling (Lab 09, RASA 1):** bot tin tức không có thông tin bắt buộc nào
  phải hỏi lại (khác đặt xe / đặt pizza). "Slot" duy nhất là chuyên mục và bài
  đang xem, đã có trong `DialogueState`.
- **Tìm kiếm ngữ nghĩa bằng sentence embedding (mở rộng Lab 10):** cách duy nhất
  thật sự xử lý được câu diễn đạt lại, nhưng dùng mô hình tiền huấn luyện — nếu
  làm thì như RAG: lớp tùy chọn, mặc định tắt. Để sau.
