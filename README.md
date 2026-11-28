# Chatbot tin tức tiếng Việt — Đồ án cuối kỳ NLP

Chatbot tiếng Việt xây dựng **from scratch** bằng TF-IDF, cosine similarity và
Naive Bayes tự cài đặt — lõi **không dùng mô hình ngôn ngữ lớn**, không gọi
`sklearn` trong runtime. Một lớp RAG với PhoGPT được thử nghiệm riêng như phần
mở rộng **tùy chọn, mặc định tắt** (xem mục RAG bên dưới).

Bot trả lời câu hỏi về tin tức dựa trên kho bài báo VnExpress do chính dự án thu
thập — **381 bài / 8 chuyên mục** ở bản nộp (tag `nop-bai`), **532 bài** ở các thí
nghiệm sau nộp (tag `kho-532`), và hiện tại **748 bài / 9 chuyên mục** (thêm mục **Xe**,
crawl 28/11/2026 — docs/12 mục 4).

**Sinh viên:** Hoàng Công Dũng — 23IT036

> **Nhánh `cap-nhat-du-lieu`.** Sau khi nộp, kho được crawl thêm hằng ngày và ba
> lỗi thật lộ ra: xếp hạng độ mới hỏng khi kho lớn dần, bot không nhận ra câu gõ
> sai chính tả, và câu hỏi **chỉ gồm một tên riêng** ("Sơn Đoòng") bị từ chối dù
> gõ đúng. Cả ba đã sửa — xem [docs/09](docs/09-cai-thien-mo-hinh.md),
> tài liệu cũng giải thích *nên kéo đòn bẩy nào* khi muốn cải thiện mô hình.

---

## Kết quả đo được

> **Kho dữ liệu của từng bảng.** Bảng ngay dưới đo trên kho **381 bài** (bản nộp, tag
> `nop-bai`); các bảng "Sau ..." đo trên kho **532 bài** (tag `kho-532`). Kho hiện tại
> **748 bài** (crawl 28/11/2026) **chưa được đo lại toàn bộ**; mọi kiểm thử vẫn đạt trên đó.
> Tập TEST đã bị xem nhiều lần (`data/eval/test_report_v1..v7`) nên **không còn hoàn toàn
> "chưa thấy"** — xem docs/12 mục 7.

Tham số được dò trên tập **DEV**, rồi báo cáo trên tập **TEST** tách riêng —
câu trong TEST chưa từng được dùng để dò. Mọi tỷ lệ kèm khoảng tin cậy 95%.
Chi tiết phương pháp và lịch sử sửa đổi: [docs/06](docs/06-danh-gia-trung-thuc-va-bm25.md).

| Hạng mục | Chỉ số | Kết quả trên TEST | KTC 95% |
|---|---|---|---|
| TF-IDF tự cài đặt | khớp với scikit-learn | sai số ~1e-16 (bản nộp: 28/28 kiểm tra; nay `test_vectorizer.py` có 73/73 gồm cả BM25, n-gram ký tự, Logistic Regression) | — |
| Logistic Regression tự cài đặt (Lab 06) | khớp sklearn | **8/8 cấu hình**, sai số < 1e-5 | — |
| BM25 tự cài đặt | khớp cài đặt tham chiếu | **17/17 test pass** | — |
| Truy hồi | Recall@1 | **93.4%** (114/122) | 88–97% |
| Truy hồi | Recall@3 | **95.9%** (117/122) | 91–98% |
| Truy hồi | MRR | **0.950** | — |
| Truy hồi — teencode | Recall@1 | 78.6% (11/14) | 52–92% |
| Intent classification | Accuracy | **61.5%** (16/26) → **80.8%** (21/26) sau nhánh `cai-tien-tu-labs` | 43–78% → 62–91% |
| **Đầu-cuối** | câu tin tức → đúng bài | **77.0%** (94/122) | 69–84% |
| **Đầu-cuối** | câu ngoài phạm vi → bot từ chối | **75.0%** (18/24) | 55–88% |
| Chuẩn hóa teencode | ERR trên ViLexNorm test | **67.8%** | — |
| Xếp hạng độ mới | tin mới phủ định tin cũ | **bài mới xếp đầu ở cả 4 cách hỏi** (1 cách hỏi dưới ngưỡng chấp nhận) | — |
| Tốc độ | khởi động (có cache) / một câu hỏi | **1.1s / 24ms** | — |

> **Đính chính:** các phiên bản trước của README ghi Recall@1 96.8%, MRR 0.984,
> intent 88.5%. Các con số đó được đo trên chính tập đã dùng để dò tham số (rò
> rỉ tập test) và tập chỉ có 21–31 câu. Con số ở bảng trên là con số trung thực.

Toàn bộ số liệu tái lập được bằng `python src/evaluate.py` (dò trên dev, báo cáo trên test).

### Sau ba cải tiến trên nhánh `cap-nhat-du-lieu` (kho 532 bài)

Bảng trên là bản **nộp bài**. Trên kho đã crawl thêm, cùng một bộ câu hỏi test,
đo lại TRƯỚC / SAU ba bản sửa (`python tools/compare_improvements.py`):

| Chỉ số trên TEST | Trước | Sau |
|---|---|---|
| Recall@1 | 109/122 | **112/122** |
| MRR | 0.927 | **0.940** |
| Câu hỏi thường → đúng bài | 90/122 | **101/122** |
| Câu **gõ sai chính tả** → đúng bài | 74/122 | **90/122** |
| Tin mới phủ định tin cũ (ca Cát Linh) | ❌ sai | ✅ đúng |
| Câu ngoài phạm vi bị từ chối | 18/24 | 18/24 |

Cái giá: số câu **trả lời sai** trên tập gõ sai tăng 7 → 8 (đường dự phòng biến
một phần "từ chối" thành "trả lời"). Chi tiết và cách chọn ngưỡng: docs/09.

### Sau nhánh `cai-tien-tu-labs` (áp dụng Lab 06–10 + RASA)

Intent chuyển sang **n-gram ký tự (Lab 09) + Logistic Regression tự cài đặt
(Lab 06)**, chọn trên DEV; thêm **gợi ý bài tương tự** (Lab 10 / RASA 3); thử bảng
đồng nghĩa (RASA 1) — kết quả âm nên tắt. Cùng bộ test, cùng mã, chỉ đổi cấu hình
intent ([docs/11](docs/11-cai-tien-tu-labs.md)):

| Chỉ số trên TEST | Trước | Sau |
|---|---|---|
| Intent accuracy | 16/26 (61.5%) | **21/26 (80.8%)** — sửa 5 câu, làm hỏng 0 |
| Câu hỏi thường → đúng bài (đầu-cuối) | 101/122 | **102/122** |
| Câu gõ sai → đúng bài (đầu-cuối) | 90/122 | **92/122** |
| Câu ngoài phạm vi bị từ chối | **19/24** | 16/24 |

Cái giá: ba câu ngoài phạm vi ("hướng dẫn làm bánh mì", "cách nuôi cá betta",
"lịch âm hôm nay") nay nhận câu soạn sẵn (lời hướng dẫn / thống kê) thay vì lời
từ chối. Không câu nào bị trả lời bằng thông tin sai, nhưng vẫn là trả lời không
đúng chỗ — ghi lại đầy đủ ở docs/11, mục 4.3.

### Số liệu hiện hành — kho 748 bài, sau khi sửa theo review (docs/12 mục 5–8)

| Chỉ số trên TEST (`data/eval/test_report_v11.txt`) | Kết quả |
|---|---|
| Recall@1 / MRR (thành phần) | 87,7% / 0,916 |
| Intent accuracy / safety | 18/26 / 148/152 |
| Đầu-cuối: câu tin tức -> đúng bài | 101/122 |
| Đầu-cuối: câu ngoài phạm vi -> bot từ chối | **21/24** |
| Đầu-cuối: câu gõ sai -> đúng bài | 90/122 |

Đã sửa theo bốn lượt review độc lập (docs/12 mục 5, 9, 10, 11): câu "…đúng không" bị từ chối, câu có chủ đề bị hỏi
ngược chuyên mục hoặc ra danh sách chuyên mục đã xem trước đó, tóm tắt mở đầu bằng mảnh câu,
race condition ở API, `.venv` hỏng, `evaluate.py` không đi cùng đường xử lý với bot, lớp RAG nhận
câu hỏi đã bị bỏ đuôi, "500 m" bị chuẩn hóa thành "500 mày". **Lưu ý:**
tập TEST đã bị xem nhiều lần (tới `test_report_v11`) và hai quyết định cuối được thúc đẩy bởi lỗi đã thấy — đọc các số
này như một tập DEV thứ hai (docs/12 mục 7).

### Tìm theo nghĩa và chuẩn hóa chính tả ([docs/12](docs/12-tim-theo-nghia-va-chinh-ta.md))

Hai thí nghiệm cho bài toán "khác chữ, cùng nghĩa", quyết định bằng luật viết trước:

| Thử | Kết quả trên TEST (đầu-cuối) | Quyết định |
|---|---|---|
| **Tìm theo nghĩa** — sentence embedding huấn luyện sẵn (mô hình của phần mở rộng Lab 10), làm đường dự phòng cuối | câu **diễn đạt lại** đúng bài **14 → 18/28**, gõ sai 92 → 96, tin tức 102 → 103; số câu trả lời sai không tăng; từ chối ngoài phạm vi 16 → 15/24 | **Có lợi** — nhưng là mô hình tiền huấn luyện (~750 MB) nên **tùy chọn, mặc định tắt**: `python src/cli.py --semantic` |
| **Chuẩn hóa chính tả** — "hoà"/"hòa", "thuỷ"/"thủy", "kĩ"/"kỹ", "ô tô"/"ôtô" (tự cài đặt) | câu biến thể chính tả 8/8 (dev), 5/6 (test) cả khi tắt lẫn bật | **Tắt** — kết quả âm: các từ còn lại trong câu đã đủ tìm ra bài |

Ví dụ "xe hơi" / "ô tô": **lúc thí nghiệm** (kho 532 bài) chưa có bài nào về ô tô, nên bot
từ chối là đúng. Sau đó kho được crawl thêm mục **Xe** (748 bài, docs/12 mục 4) — và quyết
định về chuẩn hóa chính tả được **đo lại** trên câu hỏi về xe (docs/12 mục 6).

---

## Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> Yêu cầu Python 3.10+. Hiện kiểm thử trên Python 3.13 (bản nộp phát triển trên 3.14).

## Chạy

```powershell
# Chat trong terminal
python src/cli.py
python src/cli.py --debug                       # hiện intent, điểm số, thực thể
python src/cli.py --ask "tin về đảo hải nam"
python src/cli.py --explain "tin về đảo hải nam"  # giải thích vì sao chọn bài đó

# Web demo -> http://127.0.0.1:8000
python src/api.py

# Kiểm thử và đánh giá
python tests/test_vectorizer.py     # đối chiếu TF-IDF / n-gram ký tự / Logistic Regression với sklearn + BM25
python tests/test_chatbot.py        # 51 kiểm thử hồi quy, mỗi cái ứng với một lỗi thật / chức năng
python tests/test_rag.py            # 29 kiểm thử lớp RAG, không cần GPU
python tests/test_word2vec.py       # 12 kiểm thử Word2Vec tự cài đặt (kiểm tra gradient)
python src/evaluate.py              # dò trên DEV, báo cáo trên TEST (Recall@k, MRR, F1, KTC 95%)
python tools/build_eval_sets.py     # tái tạo tập dev/test (seed cố định)
python tools/build_typo_sets.py     # sinh tập truy vấn GÕ SAI từ dev/test
python tools/compare_improvements.py # chọn thiết kế chống gõ sai + so trước/sau
python tools/exp_word2vec.py        # thí nghiệm Lab 05: Word2Vec vs TF-IDF (docs/10)
python tools/stress_test.py         # thử 136 câu hỏi kiểu người dùng thật
python tools/exp_synonyms.py        # thí nghiệm bảng đồng nghĩa RASA 1 (docs/11, kết quả âm)
python tools/exp_orthography.py     # thí nghiệm chuẩn hóa chính tả (docs/12, kết quả âm)
python tools/exp_semantic.py        # thí nghiệm tìm theo nghĩa (docs/12) — cần sentence-transformers
python src/cli.py --semantic        # chat với lớp tìm theo nghĩa bật
python tools/relevance_eval.py score # Precision@k từ nhãn chấm tay (Lab 10): P@1 = 30/30
python src/normalizer.py            # học + đánh giá từ điển teencode (ERR)
python src/generator.py             # thí nghiệm sinh văn bản n-gram

# Thu thập thêm dữ liệu + cập nhật mô hình (xem runbook docs/08 TRƯỚC khi chạy)
powershell -ExecutionPolicy Bypass -File tools\daily_update.ps1 -RestartApi
python src/crawler.py --per-category 20 --only "Công nghệ" "Thể thao"
python tools/rebuild_index.py       # dựng lại index + kiểm tra khói sau khi kho đổi
```

## Báo cáo

- **Báo cáo đồ án:** [`report/BaoCao_DoAnCuoiKy_23IT036_VI.md`](report/BaoCao_DoAnCuoiKy_23IT036_VI.md)
  (tiếng Việt) và [`report/Report_FinalProject_23IT036_EN.md`](report/Report_FinalProject_23IT036_EN.md)
  (tiếng Anh) — phương pháp, tiến trình từng giai đoạn kèm số liệu, kết quả, phân tích lỗi.
- `notebooks/FinalProject_Chatbot_23IT036.ipynb` — notebook đã chạy và lưu output,
  gồm đầy đủ lý thuyết, thực nghiệm, đánh giá, phân tích lỗi, và **Phần K** —
  thí nghiệm RAG với PhoGPT cùng kết luận rút ra từ ba lần chạy thật.

---

## Bot làm được gì

| Chức năng | Ví dụ câu hỏi |
|---|---|
| Tìm tin theo từ khóa | `cho tôi biết về đảo Hải Nam` |
| Xem tin theo chuyên mục | `tin công nghệ mới nhất` |
| Tìm trong một chuyên mục | `tin sức khỏe về ăn chuối` |
| Tóm tắt bài vừa xem | `tóm tắt bài đó` |
| **Chọn bài trong danh sách theo số thứ tự** | `tóm tắt bài thứ hai`, `link bài số 3`, `bai cuoi`, `còn bài nào giống bài thứ hai không` |
| Lấy link bài gốc | `cho mình link` |
| Thống kê kho dữ liệu | `có bao nhiêu bài báo` |
| Liệt kê chuyên mục | `có những chuyên mục nào` |
| Chào hỏi, cảm ơn, hỏi về bot | `bạn là ai` |
| **Hiểu câu gõ không dấu** | `tin ve dao hai nam` |
| **Hiểu teencode** | `bt gì về vụ iphone k b` → `biết gì về vụ iphone không bạn` |
| **Chịu được gõ sai chính tả** | `thám hiểm Sơn Dòng` → vẫn ra bài "Sơn Đoòng", kèm lời nhắc "có thể bạn gõ nhầm" |
| **Hiểu câu diễn đạt lại** (tùy chọn, `--semantic`) | `phi cơ phải đáp khẩn cấp cần biết gì` → bài "5 điều cần biết khi máy bay hạ cánh khẩn" |
| **Gợi ý bài tương tự** | `còn bài nào tương tự không`, `có bài nào giống vụ iphone 18 không` |
| **Hiểu câu chỉ có tên riêng** | `Sơn Đoòng`, `hang Sơn Đoòng` — trước đây bị từ chối vì tách từ lệch ngữ cảnh |
| **Từ chối khi không biết** | `thời tiết sao hỏa hôm nay` → nói thẳng là không có dữ liệu |

---

## RAG với PhoGPT (tùy chọn, chạy trên Google Colab)

Lớp **thêm** lên trên chatbot trích xuất: phần truy hồi tự cài đặt tìm 1–3 bài
báo, rồi **PhoGPT-4B-Chat** (VinAI) diễn đạt lại thành câu trả lời tự nhiên. Tắt
nó đi thì chatbot vẫn chạy nguyên như cũ. Đây là phần **duy nhất** dùng mô hình
tiền huấn luyện — nằm ngoài phạm vi from scratch.

**Nguyên tắc an toàn:** PhoGPT chỉ được gọi khi truy hồi đã tìm được bằng chứng
vượt ngưỡng; câu ngoài phạm vi bị từ chối **trước** khi tới mô hình. Thêm các
**chốt chặn tất định**: câu hỏi nêu con số/mã hiệu mà bài báo không hề nhắc
(«năm 2015», «IP68») thì không cho mô hình trả lời; câu sinh ra có số không có
trong nguồn, hoặc chỉ lặp lại câu hỏi, thì hiển thị câu trích xuất thay thế.

**Ba lần chạy thật trên Colab T4, ghi lại đầy đủ** ở [docs/07](docs/07-rag-phogpt.md).
Bảng dưới là kết quả trên tập **TEST** (33 câu tin tức chưa từng dùng để chỉnh
prompt), chấm tay từng câu đối chiếu bài gốc:

| Chất lượng câu trả lời | prompt v1 | **prompt v2** |
|---|---|---|
| đúng, trả lời được | 9 | **19** |
| đúng nhưng trình bày hỏng | 10 | **2** |
| không trả lời (lặp lại câu hỏi) | 8 | 8 |
| **có thông tin sai** | **3** | **4** |
| từ chối sai | 3 | **0** |

Prompt v2 hơn v1 rõ rệt về mức dùng được (11 câu thắng / 1 thua, kiểm định dấu
p = 0.006) — nhưng **thông tin sai không giảm**. RAG chỉ đổi kiểu sai: v1 sai lộ
liễu (bịa ngày, từ chối nhầm), v2 sai trôi chảy và khó phát hiện hơn.

Trên **11 câu bẫy mới** (hỏi chi tiết bài không có / giả định sai, chốt trước khi
chạy): v1 và v2 hòa 6 an toàn / 5 sai, nhưng vì lý do trái ngược. v2 an toàn **nhờ
chốt chặn** ở các bẫy có con số; với giả định sai **không có số** ("robot Optimus
của Tesla tự bước ra khỏi dây chuyền" — bài nói Tesla chưa làm được) thì v2 khẳng
định luôn, còn v1 lại tình cờ từ chối. Ca tin mâu thuẫn: v2 **3/3** theo tin mới.
Câu ngoài phạm vi: 21/24 không bao giờ tới mô hình.

**Kết luận:** RAG làm câu trả lời tự nhiên hơn hẳn nhưng **không an toàn hơn** bot
trích xuất — bot trích xuất không bao giờ khẳng định điều bài báo không nói. Vì vậy
RAG là lớp **tùy chọn, mặc định tắt**; chatbot chính vẫn là bản trích xuất.

```powershell
python tools/make_colab_bundle.py   # tạo dist/rag_bundle.zip (mã nguồn + dữ liệu)
python tests/test_rag.py            # 29 kiểm thử RAG, không cần GPU (backend giả lập)
python tools/rescore_rag_run.py     # chấm lại một lần chạy Colab bằng mã hiện tại
```

Chạy trên Colab: mở `dist/RAG_PhoGPT_Colab.ipynb` trong Colab → Runtime → T4 GPU
→ Run all → tải lên `dist/rag_bundle.zip` khi được hỏi. Notebook chạy cùng bộ câu
hỏi qua prompt v1 và v2, tự chấm độ trung thành (số bịa), ca tin mâu thuẫn, câu
bẫy (bộ riêng cho từng tập, `data/eval/rag/*_traps.json`) và câu ngoài phạm vi,
rồi tải file kết quả về máy.

---

## Cấu trúc dự án

```text
final-project/
├── src/
│   ├── config.py            # đường dẫn + siêu tham số (đã dò thực nghiệm)
│   ├── preprocess.py        # pipeline tiếng Việt (Lab 03) + xử lý không dấu
│   ├── vectorizer.py        # BoW / n-gram / TF-IDF / cosine / BM25 — TỰ CÀI ĐẶT
│   ├── word2vec.py          # Word2Vec skip-gram — TỰ CÀI ĐẶT, chỉ dùng cho thí nghiệm
│   ├── intent_classifier.py # NB + Logistic Regression TỰ CÀI ĐẶT, n-gram từ / ký tự, ensemble cosine
│   ├── retriever.py         # truy hồi 2 tầng: bài báo -> câu
│   ├── normalizer.py        # chuẩn hóa teencode học từ ViLexNorm
│   ├── generator.py         # n-gram LM — thí nghiệm đối chứng sinh văn bản
│   ├── dates.py             # phân tích ngày đăng + điểm độ mới
│   ├── rag.py               # RAG: truy hồi + PhoGPT (tùy chọn, chạy trên Colab)
│   ├── semantic.py          # tìm theo nghĩa bằng sentence embedding (tùy chọn, docs/12)
│   ├── entities.py          # NER + Regex (Lab 01)
│   ├── dialogue.py          # trạng thái hội thoại, giải tham chiếu
│   ├── chatbot.py           # bộ điều phối
│   ├── crawler.py           # thu thập VnExpress (Lab 02)
│   ├── evaluate.py          # đánh giá + dò ngưỡng
│   ├── cli.py               # giao diện dòng lệnh
│   ├── api.py               # FastAPI
│   └── web/index.html       # giao diện chat
├── data/
│   ├── raw/corpus_raw.csv           # 748 bài / 9 chuyên mục (381 ở bản nộp, 532 ở tag kho-532)
│   ├── intents/intents_vi.json      # 15 intent, 176 pattern
│   ├── eval/dev.json                # tập DEV — để dò tham số
│   ├── eval/test.json               # tập TEST — chỉ để báo cáo
│   ├── eval/conflict_case.json      # ca tin mâu thuẫn + bài "tương lai" (2 ràng buộc cứng)
│   ├── eval/{dev,test}_typo.json    # truy vấn GÕ SAI sinh từ dev/test
│   ├── eval/improvements_report.txt # chọn thiết kế + so trước/sau (docs/09)
│   ├── eval/test_report_v*.txt      # báo cáo từng lần xem tập test
│   ├── eval/tuned_params.json       # tham số dò trên dev
│   ├── eval/test_results.json       # số liệu báo cáo trên test
│   ├── eval/rag/run{1,2,3}_*        # kết quả thật 3 lần chạy PhoGPT trên Colab
│   ├── eval/rag/*_traps.json        # câu bẫy dev / test (bộ test chốt trước khi chạy)
│   ├── eval/rag/run3_*annotation.csv  # nhãn chấm tay lần chạy 3 (tập test)
│   ├── resources/vietnamese-stopwords.txt
│   ├── resources/teencode_lexicon.json  # học được từ ViLexNorm
│   └── resources/vilexnorm/         # corpus chuẩn hóa (CC BY-NC-SA 4.0)
├── report/                                        # BÁO CÁO đồ án (VI + EN)
├── notebooks/FinalProject_Chatbot_23IT036.ipynb   # notebook báo cáo (đã chạy)
├── notebooks/RAG_PhoGPT_Colab.ipynb              # RAG trên Colab
├── docs/
│   ├── 01-nghien-cuu-du-an-tham-khao.md
│   ├── 02-kien-truc.md
│   ├── 03-chuan-hoa-teencode.md
│   ├── 04-thi-nghiem-sinh-van-ban.md
│   ├── 05-do-moi-va-thong-tin-loi-thoi.md
│   ├── 06-danh-gia-trung-thuc-va-bm25.md
│   ├── 07-rag-phogpt.md
│   ├── 08-runbook-cap-nhat-du-lieu.md   # crawl hằng ngày + cập nhật mô hình
│   ├── 09-cai-thien-mo-hinh.md          # năm "đòn bẩy" cải thiện + ba ca sửa thật
│   └── 10-word2vec-lab05.md             # Lab 05: có nên đưa Word2Vec vào bot? (không)
├── tests/test_vectorizer.py         # TF-IDF vs sklearn, BM25 vs tham chiếu
├── tests/test_chatbot.py            # 51 kiểm thử hồi quy
├── tests/test_rag.py                # 29 kiểm thử RAG (không cần GPU)
├── tests/test_word2vec.py           # 12 kiểm thử Word2Vec (gradient, kho đồ chơi)
├── tools/build_eval_sets.py         # sinh tập dev/test
├── tools/build_typo_sets.py         # sinh tập truy vấn gõ sai chính tả
├── tools/compare_improvements.py    # số liệu cho docs/09 (chọn thiết kế, trước/sau)
├── tools/build_paraphrase_set.py    # tập câu hỏi DIỄN ĐẠT LẠI cho thí nghiệm Lab 05
├── tools/exp_word2vec.py            # thí nghiệm Word2Vec vs TF-IDF (docs/10)
├── tools/stress_test.py             # thử tải 136 câu hỏi kiểu người dùng
├── tools/build_notebook.py          # sinh notebook báo cáo
├── tools/build_rag_notebook.py      # sinh notebook RAG cho Colab
├── tools/make_colab_bundle.py       # đóng gói mã + dữ liệu cho Colab
├── tools/rescore_rag_run.py         # chấm lại kết quả Colab bằng mã hiện tại
├── tools/daily_update.ps1           # cập nhật hằng ngày: sao lưu, crawl, dựng index, kiểm thử
├── tools/rebuild_index.py           # dựng lại index + kiểm tra khói
└── requirements.txt
```

---

## Kiến thức từ các lab được dùng ở đâu

| Lab | Nội dung | Dùng ở đâu |
|---|---|---|
| **Lab 01** | `sent_tokenize`, `word_tokenize`, `ner`, Regex | Tách câu chọn snippet (`retriever.py`), tách từ (`preprocess.py`), trích thực thể (`entities.py`) |
| **Lab 02** | requests + BeautifulSoup, validation | `crawler.py` — mở rộng corpus lên 381 bài (bản nộp), nay 748 bài / 9 chuyên mục |
| **Lab 03** | `preprocess_vi(text, config)`, stopwords | `preprocess.py` — pipeline dùng chung |
| **Lab 04** | BoW, n-gram, TF-IDF, cosine similarity | `vectorizer.py`, `retriever.py`, và phần **TF-IDF + cosine** của `intent_classifier.py` |
| **Lab 05** | Word2Vec, vector tài liệu trung bình, OOV & độ phủ | `word2vec.py` — **tự cài đặt**, dùng cho **thí nghiệm**, KHÔNG vào bot vì thua TF-IDF trên dữ liệu này ([docs/10](docs/10-word2vec-lab05.md)) |
| **Lab 06** | NB / Logistic Regression / Linear SVM trên cùng TF-IDF, Dummy baseline, fit chỉ trên train | `intent_classifier.py` — **Logistic Regression softmax tự cài đặt** (đối chiếu sklearn trong `tests/test_vectorizer.py`), so với NB trong cùng lưới dò; baseline Dummy trong báo cáo test ([docs/11](docs/11-cai-tien-tu-labs.md)) |
| **Lab 07** | Macro-F1, confusion matrix, giả thuyết → đổi một thứ → trước/sau, fixed / new_errors / still_wrong | `evaluate.py` — tách DEV/TEST, KTC 95%, kiểm định dấu, ma trận nhầm lẫn intent, phân nhóm trước/sau; `tools/compare_improvements.py` |
| **Lab 08** | CNN / LSTM (Keras) | **Không dùng**: intent chỉ có 176 câu mẫu, quá ít cho mạng nơ-ron; lõi phải tự cài đặt. Lý do ở [docs/11](docs/11-cai-tien-tu-labs.md) |
| **Lab 09** | Intent bằng TF-IDF **n-gram ký tự** + LR, entity, slot, trạng thái hội thoại | Đặc trưng n-gram ký tự (2–5) cho intent — **đang dùng**; `dialogue.py` (trạng thái). Slot filling không cần cho bot tin tức |
| **Lab 10** | Search, **recommend** bài tương tự, P@k với nhãn chấm tay 0/1/2, lưu index | `retriever.search` / `retriever.similar` (intent `bai_tuong_tu`), cache joblib, `tools/relevance_eval.py` (bảng chấm tay + P@k) |
| **RASA 1, 3** | intent / entity / slot / stories; synonyms; custom action gợi ý phim bằng TF-IDF | Đối chiếu khái niệm Rasa ↔ module ở [docs/11](docs/11-cai-tien-tu-labs.md); synonyms → bảng đồng nghĩa (thử, kết quả âm, **tắt**); gợi ý phim → "bài tương tự" |

**Những phần KHÔNG đến từ lab** (tự bổ sung, để không nhận vơ): bộ phân lớp
**Multinomial Naive Bayes** (`intent_classifier.py` — Lab 04 chỉ dạy biểu diễn
văn bản, không có phần phân lớp), **BM25**, **xếp hạng theo độ mới**, **chuẩn hóa
teencode** học từ ViLexNorm, **chỉ mục n-gram ký tự** chống gõ sai, và lớp **RAG**
với PhoGPT.

---

## Điểm nổi bật kỹ thuật

**1. TF-IDF viết tay và được kiểm chứng.** Toàn bộ công thức cài đặt bằng
NumPy + SciPy. `tests/test_vectorizer.py` đối chiếu với scikit-learn trên 5 cấu
hình khác nhau — khớp tới sai số ~1e-16. sklearn **chỉ** xuất hiện trong test.

**2. Hiểu được câu gõ không dấu.** `word_tokenize` tách sai hoàn toàn trên text
không dấu (`"tin ve dao hai nam"` → `['ve_dao','hai','nam']`). Giải pháp: dựng
index phụ ở mức **âm tiết**, chỉ dùng khi câu hỏi không có dấu. Trên tập test,
câu không dấu đạt Recall@1 **95.5%** (21/22) — ngang câu có dấu (95.3%).

**3. Đánh giá trung thực.** Tham số dò trên tập DEV, báo cáo một lần trên tập
TEST tách riêng; nhãn đúng theo URL bài báo; mọi tỷ lệ kèm khoảng tin cậy 95%;
có cả đánh giá đầu-cuối gọi `bot.respond()` như người dùng thật. Xem
[docs/06](docs/06-danh-gia-trung-thuc-va-bm25.md).

**4. Giải thích được từng câu trả lời.** `--explain` cho biết term nào khớp,
đóng góp bao nhiêu điểm, term nào là OOV.

**5. Biết nói "mình không biết".** Mọi đường đi đều có ngưỡng tin cậy.

**6. Hiểu teencode, và bảng ánh xạ được HỌC chứ không hardcode.** Học từ
[ViLexNorm](https://github.com/ngxtnhi/ViLexNorm) (10.467 cặp câu do người gán
nhãn) với ba điều kiện an toàn. ERR 67.8% trên split test chưa từng thấy.

**7. Chịu được gõ sai chính tả mà không hạ ngưỡng an toàn.** "thám hiểm Sơn
Dòng" từng bị từ chối (cosine 0.086 < 0.13) trong khi "Sơn Đoòng" trả lời đúng.
Hạ ngưỡng không phải cách sửa: xuống 0.08 thì tỷ lệ chặn đúng câu ngoài phạm vi
rơi từ 100% còn 58%. Cách sửa là **thêm một chỉ mục n-gram KÝ TỰ của tiêu đề đã
bỏ dấu**, chạy như đường dự phòng chỉ khi đường chính từ chối, và chấm bằng
tổng cosine mức từ + cosine ký tự. Trên test: câu gõ sai đúng bài tăng 63.1% →
77.9%, câu ngoài phạm vi vẫn bị chặn như cũ (21/24). Xem
[docs/09](docs/09-cai-thien-mo-hinh.md).

**8. Không trả lời bằng thông tin lỗi thời.** Với hai bài mâu thuẫn cách nhau
9 ngày, TF-IDF thuần trả về bài **cũ đã sai** (0.4956 vs 0.4098) kèm dẫn nguồn
thật. Đã thêm xếp hạng theo độ mới `score = cosine × (1 + α·recency)` — bài mới
được xếp đầu ở **cả 4 cách hỏi** (một cách hỏi, "tàu cát linh 15.000 đồng", có
cosine dưới ngưỡng chấp nhận nên bot trả lời "không tìm thấy" thay vì trả bài). Độ mới chỉ dùng để **xếp hạng**; việc **chấp
nhận** trả lời dựa trên cosine thuần. Trên tập dev lớn, độ mới là một **đánh
đổi** nhỏ (mất ~0.001 MRR), không phải cải tiến miễn phí như từng tưởng. Mọi
câu trả lời đều kèm **ngày đăng**. Mốc tính độ mới đã được sửa sau khi crawl thật:
tính theo bài **đang cạnh tranh** với câu hỏi, thay vì theo bài mới nhất của cả
kho — nếu không, crawl thêm bài không liên quan cũng làm hỏng thứ hạng (docs/09).
Xem [docs/05](docs/05-do-moi-va-thong-tin-loi-thoi.md).

**9. BM25 tự cài đặt — và một kết quả âm được ghi lại đầy đủ.** BM25 không hơn
TF-IDF (kiểm định dấu có cặp trên dev: 3 thắng / 3 thua / 106 hòa, p = 1.0).
Nguyên nhân có kiểm chứng: độ bão hòa tf của BM25 triệt tiêu mẹo lặp tiêu đề để
tăng trọng số — MRR của BM25 tăng đều khi giảm bão hòa (tăng k1).

**10. Kiểm thử hồi quy.** 51 test, mỗi cái ứng với một lỗi thật từng làm bot trả
lời sai mà không báo lỗi. Chúng đã bắt được hai lỗi thiết kế ngay lần chạy đầu.

**11. Đã kiểm chứng vì sao KHÔNG sinh văn bản.** `src/generator.py` cài đặt
n-gram LM hoàn chỉnh và đo: ở quy mô dữ liệu này, sinh văn bản thua truy hồi
trên mọi tiêu chí (bịa sự kiện, không dẫn được nguồn, n cao thì suy biến thành
chép nguyên văn). Lựa chọn kiến trúc dựa trên số liệu, không phải giả định.

---

## Hạn chế đã biết

1. **Không hiểu từ đồng nghĩa** — TF-IDF so khớp trên mặt chữ; "xe hơi" không
   tìm ra bài dùng "ô tô". Đây là hạn chế cốt lõi của mô hình túi từ. (Gõ **sai
   chính tả** thì đã xử lý được bằng chỉ mục n-gram ký tự — docs/09 — nhưng đó
   là "gần giống mặt chữ", không phải "gần giống nghĩa".) Đã thử Word Embedding
   của Lab 05 để sửa hạn chế này — không được: kho không chứa chính những từ
   đồng nghĩa người dùng gõ ("hỏa tiễn", "thầy thuốc", "ô tô" đều 0 lần), nên
   Word2Vec tự huấn luyện không học được chúng. Chi tiết và số liệu:
   [docs/10](docs/10-word2vec-lab05.md). Bảng đồng nghĩa viết tay cũng không giúp
   (docs/11). **Đã xử lý được một phần** bằng lớp tìm theo nghĩa tùy chọn (mô hình
   embedding huấn luyện sẵn, docs/12): câu diễn đạt lại 14 → 18/28 — nhưng lõi tự
   cài đặt vẫn không hiểu đồng nghĩa.
2. **Không suy luận, không sinh văn bản, không diễn đạt lại** — bot lõi trích
   xuất 100%, chỉ trả về câu đã có sẵn trong corpus. Đây là giới hạn **kiến
   trúc**, đã kiểm chứng bằng thực nghiệm ở [docs/04](docs/04-thi-nghiem-sinh-van-ban.md).
   Lớp RAG tùy chọn diễn đạt lại được, nhưng không trung thực hơn (docs/07).
3. **Kho tri thức tĩnh** — muốn cập nhật phải chạy lại crawler. Đã có quy trình
   crawl + dựng lại index hằng ngày ([docs/08](docs/08-runbook-cap-nhat-du-lieu.md)),
   nhưng bot vẫn không tự biết dữ liệu của mình cũ tới đâu.
4. **Hai intent chồng lấn** (`huong_dan` / `liet_ke_chuyen_muc`) vẫn nhầm lẫn.
5. **Tham chiếu chỉ neo vào lượt gần nhất** — đã chọn được bài theo số thứ tự
   trong danh sách vừa hiện ("tóm tắt bài thứ hai", docs/11 mục 6), nhưng chưa
   quay lại được danh sách của các lượt TRƯỚC đó, và chưa hiểu tham chiếu theo
   nội dung ("bài về iPhone ấy").
6. **Không phát hiện mâu thuẫn giữa các bài** — xếp hạng theo độ mới chỉ *giảm
   nhẹ* vấn đề: nếu bài cũ liên quan **vượt trội** thì nó vẫn thắng. Bot không
   hiểu bài B phủ định bài A.

7. **Intent classifier vẫn là điểm yếu** — đã lên 80.8% trên test nhờ n-gram ký tự
   (docs/11; "ừm", "thanks nhé" nay nhận đúng), nhưng tập test intent chỉ 26 câu
   (KTC 62–91%), và n-gram ký tự kéo vài câu ngoài phạm vi có chữ "hướng dẫn" về
   intent `huong_dan` (từ chối đầu-cuối 19 → 16/24).
8. **Khoảng cách thành phần → đầu-cuối** — truy hồi đúng 93.4% nhưng đầu-cuối
   chỉ 77.0%, chủ yếu do ngưỡng chấp nhận (đánh đổi để không trả lời bừa).
9. **Tầng chọn câu có thể bỏ sót câu trả lời** — truy hồi đúng bài nhưng chỉ vài
   câu có cosine cao nhất được đưa ra; thí nghiệm RAG gặp ca câu liệt kê màu
   iPhone không nằm trong các câu được chọn (docs/07, mục 11).
10. **Câu hỏi xác nhận bị định tuyến sai** — "...đúng không", "...phải không" hay
   bị intent classifier xếp nhầm, nên không tới được nhánh truy hồi.
11. **Đường dự phòng gõ sai trả lời sai nhiều hơn một chút** — nó biến một phần
   câu "từ chối" thành câu "trả lời", và không phải lần nào cũng đúng bài (trên
   test: 7 → 8 câu sai ở tập gõ sai, 3 → 5 ở tập sạch). Bot có nói rõ "có thể bạn
   gõ nhầm", nhưng người đọc vẫn cần kiểm tra lại. Đánh đổi có chủ đích, đo ở
   [docs/09](docs/09-cai-thien-mo-hinh.md).
12. **Nhãn vàng của tập đánh giá cũ dần khi kho lớn lên** — bài mới hơn về cùng
   sự việc cũng trả lời đúng nhưng không nằm trong nhãn. Đã đo bằng nhãn chấm tay
   (Lab 10, docs/11 mục 5): trên 30 câu test, bài đứng đầu liên quan **30/30**, trong
   khi nhãn theo URL chỉ ghi nhận 28/30 — Recall@1 theo URL **thấp hơn thực tế**.

Phân tích chi tiết các lỗi thật kèm nguyên nhân: xem **Phần J** của notebook.

Muốn bot **diễn đạt lại thay vì chép nguyên văn** thì cần ghép mô hình ngôn ngữ
lớn tiếng Việt theo kiểu RAG — đã thử với PhoGPT-4B-Chat (mục RAG ở trên,
[docs/07](docs/07-rag-phogpt.md)): câu trả lời tự nhiên hơn nhưng **kém trung
thành hơn** bot trích xuất, nhất là khi truy hồi sai.

---

## Nguồn tham khảo

- Danh sách stopword: [stopwords/vietnamese-stopwords](https://github.com/stopwords/vietnamese-stopwords)
- Thư viện NLP tiếng Việt: [underthesea](https://github.com/undertheseanlp/underthesea)
- Khảo sát các dự án chatbot tham khảo: [`docs/01-nghien-cuu-du-an-tham-khao.md`](docs/01-nghien-cuu-du-an-tham-khao.md)
- Corpus chuẩn hóa teencode: [ViLexNorm](https://github.com/ngxtnhi/ViLexNorm) —
  Nguyen et al., EACL 2024. Giấy phép **CC BY-NC-SA 4.0**, chỉ dùng cho mục đích
  nghiên cứu/học tập.
- Dữ liệu: bài báo công khai từ VnExpress, thu thập cho mục đích học tập.
