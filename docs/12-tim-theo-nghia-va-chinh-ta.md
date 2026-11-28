# 12. Tìm theo nghĩa (sentence embedding) và chuẩn hóa chính tả

> Hai hướng thử sau docs/11 để xử lý "cùng một ý, khác chữ": **(1)** câu hỏi diễn
> đạt lại / từ đồng nghĩa, bằng mô hình embedding huấn luyện sẵn; **(2)** cùng một
> từ viết nhiều kiểu ("hoà" / "hòa", "kĩ" / "kỹ", "ô tô" / "ôtô"), bằng chuẩn hóa
> chính tả tự cài đặt. Như mọi thay đổi trước: **luật viết trước khi chạy**, dò trên
> DEV, báo cáo một lần trên TEST.

## 0. Ví dụ khởi đầu: "xe hơi" và "ô tô"

Người dùng hỏi "thị trường xe hơi" — bot từ chối. Kiểm tra kho cho thấy lý do không
nằm ở từ đồng nghĩa:

| cách viết | số bài chứa |
|---|---|
| "ô tô" (tách) | **0** |
| "ôtô" (liền — kiểu VnExpress) | 23, nhưng chỉ nhắc thoáng qua (bài du lịch, robot...) |
| "xe hơi" | 2 |

Kho **không có bài nào về ô tô** (8 chuyên mục đã crawl không gồm mục "Xe"). Bot
từ chối là **đúng**: hiểu đồng nghĩa hoàn hảo cũng không có bài để trả lời. Ví dụ
này tách ra hai vấn đề khác nhau mà mục 1 và mục 2 xử lý riêng.

## 1. Tìm theo nghĩa — sentence embedding (mở rộng Lab 10): kết quả DƯƠNG

### 1.1. Vì sao cần mô hình huấn luyện sẵn

Câu **diễn đạt lại** ("phi cơ phải đáp khẩn cấp cần biết gì" cho bài "5 điều cần
biết khi máy bay hạ cánh khẩn") gần như không chung từ nào với bài: trên
test_paraphrase bot chỉ trả lời đúng 13–14/28. Hai cách tự làm đều thất bại —
Word2Vec tự huấn luyện (kho không chứa từ người dùng gõ, docs/10) và bảng đồng nghĩa
(câu diễn đạt lại kể lại sự việc chứ không thay từng từ, docs/11). Cách còn lại là
mô hình đã học nghĩa từ dữ liệu rất lớn: `paraphrase-multilingual-MiniLM-L12-v2` —
đúng mô hình của phần mở rộng Lab 10 (`semantic_extension.py`), huấn luyện để hai câu
cùng nghĩa có vector gần nhau, có tiếng Việt, chạy được trên CPU.

### 1.2. Cài đặt (`src/semantic.py`)

- Vector của mỗi bài = embedding của **tiêu đề + mô tả** (như Lab 10; mô hình chỉ đọc
  ~128 token đầu). 532 bài × 384 chiều, cache ra `models/semantic_<hash>.npy`.
- **Đường dự phòng CUỐI**, giống chống gõ sai: chỉ chạy khi TF-IDF và n-gram ký tự
  đều từ chối; chấp nhận bài đầu nếu cosine embedding ≥ `SEMANTIC_THRESHOLD`. Câu
  TF-IDF đã trả lời thì giữ nguyên. Câu trả lời **vẫn trích nguyên văn từ bài** — mô
  hình chỉ giúp TÌM bài, không viết câu nào (khác RAG), và kèm lời nhắc "đây là bài
  gần nghĩa nhất, bạn kiểm tra lại".
- **Tùy chọn, mặc định tắt**: `python src/cli.py --semantic`, `SEMANTIC=1 python
  src/api.py`. Tắt thì bot không import thư viện, không tải mô hình (có kiểm thử
  hồi quy canh điều này); thiếu thư viện thì lớp này tự tắt, bot chạy tiếp.

### 1.3. Chẩn đoán trên DEV

| | |
|---|---|
| R@1 chỉ dùng embedding — câu từ khóa | 74,6% (TF-IDF: 97%) |
| R@1 chỉ dùng embedding — câu diễn đạt lại | **89,5%** (17/19; TF-IDF: 58%) |
| điểm embedding của bài đúng | trung vị 0,718, p10 0,541 |
| điểm embedding của câu ngoài phạm vi | trung vị 0,410, p90 0,473, max 0,602 |

Embedding **thua** TF-IDF trên câu từ khóa nhưng **thắng hẳn** trên câu diễn đạt lại —
hai phương pháp bổ sung cho nhau, đúng lý do để dùng nó làm đường dự phòng thay vì thay
thế. Khác Word2Vec trung bình (docs/10, câu ngoài phạm vi đạt tới 0,842), điểm câu
ngoài phạm vi ở đây tách khỏi bài đúng đủ rõ để làm ngưỡng từ chối.

### 1.4. Dò trên DEV, báo cáo trên TEST

Luật viết trước (`tools/exp_semantic.py`): trên DEV gộp 4 tập, điểm = đúng − sai −
câu ngoài phạm vi bị trả lời; chọn ngưỡng có điểm cao nhất (hòa lấy ngưỡng cao hơn);
bật nếu hơn hẳn khi tắt. Kết quả: ngưỡng **0,65**, điểm **202 → 210** -> luật cho BẬT.

| (`data/eval/semantic_report.txt`) | DEV tắt → bật | TEST tắt → bật |
|---|---|---|
| câu từ khóa — trả lời đúng | 111 → 112 / 114 | 107 → 110 / 122 |
| câu diễn đạt lại — trả lời đúng | 7 → 11 / 19 | **13 → 18 / 28** |
| câu gõ sai — trả lời đúng | 98 → 102 / 114 | 95 → 100 / 122 |
| trả lời SAI bài (cộng các tập) | 12 → 13 | 18 → 18 |
| câu ngoài phạm vi bị trả lời | 2 → 2 / 36 | 3 → 4 / 24 |

Câu lọt mới trên TEST: "cách trồng rau muống trên sân thượng" (0,680). Đầu-cuối qua
`bot.respond()` (`data/eval/semantic_e2e.txt`): câu diễn đạt lại **14 → 18/28**, gõ sai
92 → 96, tin tức 102 → 103, câu ngoài phạm vi bị từ chối 16 → 15/24.

### 1.5. Quyết định

Theo luật, lớp này **đáng bật** — lần đầu một hướng xử lý "khác chữ, cùng nghĩa" có
lợi đo được sau Word2Vec và bảng đồng nghĩa. Nhưng nó cần ~750 MB (PyTorch CPU +
sentence-transformers + mô hình) và là mô hình tiền huấn luyện, nằm ngoài yêu cầu lõi
tự cài đặt. Vì vậy: **mặc định tắt, bật bằng cờ** — cùng vị trí với RAG, nhưng khác
RAG ở chỗ đã chứng minh được là có lợi mà không tăng số câu trả lời sai. Muốn dùng làm
mặc định chỉ cần đặt `SEMANTIC_ENABLED = True`.

Ví dụ "thị trường xe hơi" (mục 0) bật lớp này vẫn bị từ chối — đúng, vì kho không có
bài về ô tô.

## 2. Chuẩn hóa chính tả — kết quả âm

### 2.1. Vấn đề

Kho VnExpress viết rất nhất quán: dấu thanh **kiểu cũ** ("hòa" 129 lần, "hoà" 1;
"thủy" 79, "thuỷ" 0; "khỏe" 164, "khoẻ" 0), "kỹ / lý / mỹ" với **y**, "sĩ" với **i**,
"ôtô" viết **liền**. Người dùng thật thì không: Unikey "đặt dấu kiểu mới" và nhiều
bàn phím điện thoại cho ra "hoà", "thuỷ", "khoẻ"; nhiều người gõ "kĩ", "lí", "ô tô".
Với TF-IDF, "hoà" và "hòa" là hai term khác nhau.

### 2.2. Cài đặt (`preprocess.normalize_orthography`)

- **Vị trí dấu thanh:** cụm oa / oe / uy ở **cuối âm tiết** đưa dấu về nguyên âm đầu
  ("hoà" -> "hòa", "thuỷ" -> "thủy", "uỷ ban" -> "ủy ban"). Không đổi khi có phụ âm
  cuối ("hoàn" giữ nguyên — hai kiểu đều viết như nhau) và không áp sau "q" ("quý"
  giữ nguyên, vì "qu" là một phụ âm).
- **i / y và viết liền / tách:** chỉ các cặp chắc chắn cùng một từ, chiều đổi theo
  dạng phổ biến trong kho: kĩ -> kỹ, lí -> lý, mĩ -> mỹ, quí -> quý, sỹ -> sĩ,
  ô tô -> ôtô, ti vi -> tivi, e-mail -> email.
- Áp trong `normalize_basic`, tức cho **cả kho và câu hỏi**; cờ `ORTHOGRAPHY_ENABLED`
  nằm trong chữ ký cache index.

### 2.3. Đánh giá

Tập đánh giá hiện có đều viết theo kiểu của kho, nên không đo được lỗi này.
`tools/build_orthography_sets.py` sinh **biến thể chính tả** của câu dev/test bằng
phép ngược của bộ chuẩn hóa (tất định): dev 8 câu, test 6 câu (chỉ những câu chứa từ
bị ảnh hưởng). Luật viết trước: bật nếu câu biến thể trên dev được trả lời đúng
nhiều hơn, và không tập dev nào kém đi.

| (`data/eval/orthography_report.txt`) | Tắt | Bật |
|---|---|---|
| dev_chinh_ta — trả lời đúng | 8/8 | 8/8 |
| dev từ khóa / diễn đạt lại / gõ sai — trả lời đúng | 111 / 7 / 98 | 111 / 7 / 98 |
| dev ngoài phạm vi — bị chặn | 36/38 | 36/38 |
| test_chinh_ta — trả lời đúng | 5/6 | 5/6 |

**Quyết định: TẮT** (`ORTHOGRAPHY_ENABLED = False`). Không có hại, nhưng cũng không
có lợi đo được: trong các câu biến thể, chỉ **một** từ đổi cách viết ("Mĩ", "tiêu
hoá", "Thuỳ"), các từ còn lại đã đủ để TF-IDF tìm đúng bài — và nếu không đủ thì
đường dự phòng n-gram ký tự (docs/09) vốn đã gần với lỗi kiểu này.

**Giới hạn của kết luận:** tập biến thể nhỏ và "dễ" — sinh từ câu dài vài từ. Câu
**rất ngắn** mà từ bị ảnh hưởng là từ khóa duy nhất ("thuỷ điện", "hoà bình") mới
là nơi chuẩn hóa có thể tạo khác biệt; chưa có tập đánh giá cho loại câu đó, và
viết thêm sau khi đã thấy kết quả thì không còn là phép đo công bằng. Mã được giữ
lại để thí nghiệm tái lập được và để bật nhanh nếu có dữ liệu người dùng thật.

## 3. Lỗi thật lộ ra khi thêm dữ liệu về xe: teencode phá từ ghép

Sau khi crawl chuyên mục Xe (mục 4), "tin ô tô mới nhất" vẫn không ra mục Xe. Nguyên
nhân: từ điển teencode học từ ViLexNorm (docs/03) có nhiều mục **một chữ cái**, trong
đó "ô" -> "ông", "đ" -> "đéo". Câu đi qua bộ chuẩn hóa thành **"tin ông tô mới nhất"**
— và cùng lỗi đó làm "ô nhiễm" thành "ông nhiễm", "giá 50.000 đ" thành "giá 50.000
đéo". Lỗi có từ bản nộp; trước đây không lộ vì kho không có bài nào về ô tô.

**Sửa (`TeencodeNormalizer.context_guard`):** không chuẩn hóa một token khi
1. nó là **một ký tự có dấu** ("ô", "ó", "đ"...) nằm trong một **từ ghép** mà bộ tách từ
   underthesea (Lab 01) nhận ra ("ô tô", "ô nhiễm"), hoặc
2. nó là "đ" đứng ngay sau **con số** (đơn vị tiền).

Phạm vi quy tắc được thu hẹp **bằng số đo** trên ViLexNorm (chuẩn hóa cả câu, như bot
thật làm — `evaluate()` trước đây chuẩn hóa từng token rời nên không đo được ngữ cảnh):

| phạm vi chốt chặn | ERR dev | ERR test |
|---|---|---|
| không chặn (cũ) | 0,692 | 0,678 |
| mọi token trong từ ghép | 0,595 | 0,596 |
| mọi token một ký tự | 0,656 | 0,646 |
| **một ký tự CÓ DẤU** (chọn) | **0,692** | **0,680** |

Chặn rộng hơn thì chặn nhầm đúng teencode kinh điển — toàn chữ không dấu ("e", "k",
"t", "a", "j"...) mà bộ tách từ hay dính vào từ bên cạnh. Bản chọn giữ nguyên chất lượng
chuẩn hóa teencode, không đổi kết quả truy hồi nào trên dev/test (teencode 10/11, 8/14;
mọi câu 110/114, 106/122; gõ sai 96/114, 91/122 — `data/eval/teencode_guard_report.txt`),
và sửa đúng ba lỗi trên. 2 kiểm thử hồi quy mới.

## 4. Crawl thêm dữ liệu (28/11/2026): 532 -> 748 bài, thêm chuyên mục Xe

- Mốc trước khi crawl được đánh dấu bằng tag git **`kho-532`** — mọi số liệu ở docs/09–12
  và Phụ lục G–J của báo cáo đo trên trạng thái đó, tái lập được bằng `git checkout kho-532`.
- Crawl thủ công theo runbook (docs/08, mục 4): sao lưu kho, `src/crawler.py
  --per-category 25`, dựng lại index, chạy kiểm thử. Thêm chuyên mục **Xe**
  (`vnexpress.net/oto-xe-may`) vào crawler và từ khóa chuyên mục ("ô tô", "ôtô", "xe hơi",
  "xe máy"...) vào `entities.py`.
- Kết quả: **+216 bài** (9 bài bị loại: thiếu tiêu đề / thân bài < 300 ký tự), tổng **748
  bài / 9 chuyên mục** (Xe 25 bài), từ vựng 193.002 term, bài mới nhất 28/11/2026.
- Kiểm thử: 39/39 hồi quy, 73/73 vectorizer, 29/29 RAG đạt trên kho mới.
- "tin ô tô mới nhất", "tin xe máy" -> đúng mục Xe; "ôtô điện cỡ nhỏ" -> đúng bài. "thị
  trường xe hơi" vẫn bị từ chối, kể cả khi bật tìm theo nghĩa: 25 bài Xe đều là tin xe cụ
  thể, không bài nào về thị trường xe — từ chối là đúng.

**Hai vấn đề vận hành phát hiện khi crawl (chưa sửa):**
1. `tools/daily_update.ps1` dùng `.venv\Scripts\python.exe`, mà `.venv` hiện trỏ tới một
   bản Python không còn trên máy -> script dừng ngay bước đầu.
2. Kiểm tra khói của `tools/rebuild_index.py` thất bại ở "thời tiết sao hỏa hôm nay":
   intent `tin_theo_chuyen_muc` với độ tin cậy 0,409, vừa vượt ngưỡng 0,40 — một ca của
   đánh đổi từ chối câu ngoài phạm vi từ lần đổi bộ phân loại intent (docs/11, mục 4.3), độc
   lập với dữ liệu mới. Với lỗi này, `daily_update.ps1` sẽ **khôi phục kho về bản cũ** sau
   mỗi lần crawl. Lần crawl này làm thủ công nên không bị ảnh hưởng. Cách sửa đúng: thêm câu
   ngoài phạm vi loại này vào DEV rồi dò lại intent — không vặn ngưỡng theo một câu.

## 5. Sửa theo review (28/11/2026): lỗi định tuyến và tiêu chí chọn intent

Một review độc lập chạy thử bot và chỉ ra các lỗi thật. Phần sửa:

| Lỗi review tìm ra | Nguyên nhân | Sửa |
|---|---|---|
| "iphone 18 có gì mới **đúng không**" bị từ chối (intent `tu_choi` 0,59; "…phải không" 0,77) | n-gram ký tự của "không" bám vào câu mẫu của `tu_choi` | `NewsChatbot._strip_confirmation`: bỏ đuôi "đúng/phải/thật không", "à", "hả", "nhỉ"... trước khi phân loại, nếu phần còn lại ≥ 2 từ. Cụm "đúng không" so trên bản bỏ dấu; tiểu từ một tiếng so đúng dấu và có ranh giới từ (nếu không, "ca sĩ Thu **Hà**" bị cắt thành "Thu H") |
| "thời tiết sao hỏa hôm nay" -> "Bạn muốn xem chuyên mục nào?" | `_act_browse`: câu có chủ đề, truy hồi thất bại, code vẫn rơi xuống câu hỏi ngược | trả thẳng kết quả truy hồi (tức lời từ chối). Đây cũng là ca làm kiểm tra khói thất bại — nay đạt |
| Tóm tắt mở đầu bằng câu treo ("com - nền tảng...") | `sent_tokenize` cắt ở dấu chấm trong "Trip.com" | `_merge_fragments`: ghép mảnh bắt đầu bằng HAI chữ thường vào câu trước ("iPhone", "iPOS" không bị ghép). Còn 0 mảnh treo trong kho |
| API: hai request song song có thể dùng nhầm hội thoại | bot dùng chung, `bot.state` gán rồi mới `respond()` trong threadpool | khóa giữ "gắn state + trả lời" nguyên khối; tối đa 1.000 phiên (bỏ phiên cũ nhất); `lifespan` thay `on_event` |
| `build_default_bot(semantic=False)` không tắt được lớp theo nghĩa | chỉ có nhánh `if semantic:` | `False` -> tắt hẳn |
| `.venv` hỏng (trỏ Python 3.14 đã gỡ) | — | tạo lại bằng Python 3.13, cài `requirements.txt` |

7 kiểm thử hồi quy mới (44/44).

**Tiêu chí chọn cấu hình intent.** Trước đó, tiêu chí là trung bình cộng accuracy và
safety. Đổi thành `(accuracy + 2·safety) / 3` (`INTENT_SAFETY_WEIGHT = 2`): trả lời
bừa một câu ngoài phạm vi bằng câu soạn sẵn tệ hơn bỏ lỡ một câu chào hỏi (bỏ lỡ thì
câu rơi xuống truy hồi rồi "không biết"). Trên biên Pareto (safety, accuracy) của 432
cấu hình trên DEV, cả tiêu chí này lẫn "safety ≥ 95% rồi lấy accuracy cao nhất" đều
chọn cùng một điểm: **NB + n-gram ký tự, w = 0,4, ngưỡng 0,50** (dev accuracy 88,9%,
safety 95,6%). **Minh bạch:** việc đổi tiêu chí được thúc đẩy bởi đánh đổi đã THẤY
trên TEST (từ chối 19 -> 16/24), nên đây không còn là lựa chọn "mù" với TEST.

Đầu-cuối trên TEST (kho 748 bài, trước các sửa lỗi ở bảng trên — `data/eval/intent_e2e_v7.txt`):

| cấu hình intent | tin tức đúng bài | từ chối ngoài phạm vi | intent đúng |
|---|---|---|---|
| bản nộp: NB / từ / 0,25 | 99 | 20/24 | 16/26 |
| trước đó: logreg / ký tự / 0,40 | 100 | 17/24 | **21/26** |
| **hiện hành: NB / ký tự / 0,50** | **102** | **21/24** | 18/26 |

## 6. Chuẩn hóa chính tả: đo lại với câu về xe — BẬT (vượt luật, có lý do)

Review chỉ ra quyết định tắt ở mục 2 được đo khi kho chưa có bài về ô tô. Đo lại
(`tools/build_xe_sets.py`, `data/eval/orthography_report_v2.txt`) với 12 câu hỏi về
xe (8 câu gõ "ô tô" trong khi bài viết "ôtô", 4 câu đối chứng): **4/4 cả khi tắt lẫn
bật** trên dev và test — các từ còn lại ("Suzuki Ingis", "triển lãm") đã đủ tìm ra
bài. Luật viết trước vẫn cho TẮT.

Nhưng tập đo đạt 100% ở cả hai chế độ, tức **không có khả năng phát hiện** tác dụng.
Với câu NGẮN mà "ô tô" là từ khóa chính — đúng ví dụ của review — kết quả khác hẳn:

| câu | tắt | bật |
|---|---|---|
| giá ô tô điện | từ chối | Suzuki Ingis - ôtô điện cỡ nhỏ mới |
| triển lãm ô tô | từ chối | Hơn 40 thương hiệu tham gia triển lãm ôtô... |
| ô tô của năm 2026 | từ chối | Các đề cử Ôtô của năm 2026... |
| xe điện vinfast | từ chối | từ chối (kho không có bài VinFast) |

Kiểm tra "không gây hại" đạt trên MỌI tập dev và test (từ khóa, diễn đạt lại, gõ sai,
ngoài phạm vi). Quyết định: **BẬT** (`ORTHOGRAPHY_ENABLED = True`). Đây là quyết định
**vượt luật viết trước**, dựa trên các câu ngắn thấy SAU khi đo; ghi rõ để người đọc
tự đánh giá.

## 7. Giới hạn về phương pháp (theo review)

- **Tập TEST đã bị thích nghi.** Nó đã được xem 8 lần (`test_report_v1..v8` và các
  file đầu-cuối). Mỗi lần đều dò trên DEV, nhưng các quyết định sau đó — đổi tiêu chí
  intent (mục 5), bật chuẩn hóa chính tả (mục 6) — được thúc đẩy bởi lỗi đã thấy. Số
  liệu TEST từ đây nên đọc như số liệu DEV thứ hai, không còn là ước lượng "chưa thấy".
  Muốn có số đáng tin cần một tập test MỚI do người khác viết.
- **Chọn bộ phân loại intent gần như là nhiễu.** Ở `test_report_v6`/`v7`, các cấu hình
  đầu bảng chỉ cách nhau 0,1–0,3 điểm trên 55 câu DEV. Kết luận chắc chắn được là
  **đặc trưng n-gram ký tự** giúp (mọi cấu hình có nó đều đứng đầu); còn NB hay
  logreg, w hay ngưỡng cụ thể nào thì không có căn cứ thống kê.

## 8. Số liệu cuối trên kho 748 bài (`data/eval/test_report_v8.txt`)

Sau mọi sửa lỗi ở mục 5–6, `evaluate.py` dò lại toàn bộ trên DEV với kho 748 bài. Các
tham số truy hồi thay đổi theo kho và được đưa vào `config.py`: nửa chu kỳ độ mới 3 -> 1
ngày, α 0,3 -> 0,2, ngưỡng truy hồi 0,13 -> 0,12, ngưỡng gõ sai 0,52 -> 0,58 (vẫn qua hai
ràng buộc cứng của ca tin mâu thuẫn). Kết quả TEST — **đọc với lưu ý ở mục 7**:

| chỉ số trên TEST | kho 532 (v6) | **kho 748 (v8)** |
|---|---|---|
| Recall@1 / Recall@3 / MRR (thành phần) | 91,8% / 95,1% / 0,940 | 87,7% / 94,3% / 0,916 |
| Intent accuracy / safety | 21/26 / 142/152 | 18/26 / **148/152** |
| Đầu-cuối: câu tin tức -> đúng bài | 102/122 | 100/122 |
| Đầu-cuối: câu ngoài phạm vi -> từ chối | 16/24 | **21/24** |
| Đầu-cuối: câu gõ sai -> đúng bài | 92/122 | 89/122 |

Recall giảm khi kho lớn lên là một phần do **nhãn vàng cũ dần** (bài mới về cùng sự việc
cũng đúng nhưng không nằm trong nhãn — đo bằng chấm tay ở docs/11 mục 5: P@1 30/30 so với
28/30 theo URL), không hẳn do bot kém đi. Câu ngoài phạm vi bị từ chối tăng rõ (16 -> 21/24)
nhờ tiêu chí intent an toàn hơn và sửa lỗi `_act_browse`.

**Vận hành:** `.venv` mới + kiểm tra khói đạt -> `tools/daily_update.ps1 -SkipCrawl` chạy
trọn vẹn, mã thoát 0 (dựng lại index, 73 + 44 kiểm thử đạt).

## 9. Sửa theo review lần 2 (`data/eval/test_report_v9.txt`)

| Lỗi review tìm ra (đã tái hiện) | Sửa |
|---|---|
| Đã xem một chuyên mục rồi thì câu khác chủ đề ra danh sách mục cũ: sau "tin công nghệ mới nhất", cả "thời tiết sao hỏa hôm nay", "xem tin mới nhất về nấu phở" đều ra danh sách Công nghệ. Lần sửa trước chỉ chữa nhánh chưa nhớ chuyên mục; test cũ chạy trên bot mới nên không bắt được | `_act_browse`: câu có chủ đề riêng LUÔN đi `_handle_retrieval` (ưu tiên mục người dùng vừa nêu, rồi toàn kho, không thấy thì từ chối). Chuyên mục bot nhớ từ lượt trước chỉ dùng để liệt kê khi câu không có chủ đề ("tin mới nhất"), và không được hưởng ngưỡng nới 0,6× |
| `evaluate.prepared()` không bỏ đuôi xác nhận như bot: 6 câu dev/test được dò intent khác cách bot thật xử lý | bỏ đuôi chuyển vào `normalizer.prepare_user_text` — bot và evaluate gọi đúng một chỗ |
| "xe này có nên **dùng** không" -> "xe này có nên" (so bỏ dấu nên "dùng" khớp "đúng"); thêm: "bạn có phải người **thật không**" bị cắt | câu có dấu thì so ĐÚNG DẤU "đúng / phải + không"; bỏ "thật không" khỏi danh sách đuôi |
| ghép mảnh câu thiếu dấu cách: "nói..." + "và rồi" -> "nói...và rồi" | chỉ ghép liền khi là tên miền bị cắt ("Trip." + "com") |

3 kiểm thử hồi quy mới (47/47), trong đó một test chạy đúng kịch bản review (bot ĐÃ nhớ chuyên mục).

Ca "tóm tắt mở đầu bằng *với công suất trên…*" review nêu lần trước là **tham chiếu ngược** (câu
nhắc lại thứ đã nói ở câu trước), không phải tách câu sai — chưa xử lý; cách chữa đúng là khi chọn
một câu có từ tham chiếu ở đầu thì kèm câu đứng trước nó.

Số liệu TEST sau sửa (cùng tham số như v8 — dò lại trên DEV cho ra y hệt):

| | v8 | **v9** |
|---|---|---|
| Đầu-cuối: câu tin tức -> đúng bài | 100/122 | **101/122** |
| Đầu-cuối: câu gõ sai -> đúng bài | 89/122 | **90/122** |
| Đầu-cuối: câu ngoài phạm vi -> từ chối | 21/24 | 21/24 |
| Intent accuracy / safety | 18/26 / 148/152 | 18/26 / 148/152 |

## 10. Sửa theo review lần 3 (`data/eval/test_report_v10.txt`)

| Lỗi (đã tái hiện) | Sửa |
|---|---|
| Lớp RAG dựng prompt, chốt chặn tiền đề và kiểm tra lặp câu từ `reply.normalized_input` — trường này đã bị bỏ đuôi, nên 5 câu bẫy RAG ("Messi giành Quả Bóng Vàng 2026 rồi à", "…từ năm 2015 phải không") thành câu KHẲNG ĐỊNH; 4 câu đổi `is_question()` từ True sang False. `test_rag` không bắt được vì backend giả lập không phụ thuộc cách viết câu hỏi | `BotReply` giữ hai bản: `normalized_input` (chuẩn hóa teencode, GIỮ đuôi — cho RAG) và `processed_input` (đã bỏ đuôi — cho intent, truy hồi, và là bản `evaluate.prepared()` phải khớp). `prepare_user_text(strip_tail=False)` |
| Câu trộn có dấu / không dấu ("iPhone 18 có gì mới dung khong") không được bỏ đuôi | mẫu không dấu thử thêm trên CHÍNH câu gốc — chỉ khớp khi đuôi thật sự gõ không dấu, "dùng không" vẫn không khớp |
| "tin ô tô mới nhất" đi đường tìm kiếm thay vì liệt kê mục Xe theo ngày | `_has_topic_beyond_category` tính cả TỪ KHÓA chuyên mục trong `entities` ("ô tô", "xe hơi", "bóng đá"...) như tên chuyên mục |
| (tìm thêm khi kiểm tra) "cao 500 m à" -> "cao 500 **mày**", "2 kg" -> "2 không" | đơn vị sau con số (m, kg, km, g, l, k, tr...) không chuẩn hóa teencode. ERR ViLexNorm không đổi (dev 0,690, test 0,681) |

4 kiểm thử hồi quy mới (51/51). Số liệu TEST lần 10 **y hệt** lần 9 (đầu-cuối tin tức 101/122, gõ sai
90/122, từ chối ngoài phạm vi 21/24; tham số dò lại không đổi).

## 11. Sửa theo review lần 4 (`data/eval/test_report_v11.txt`)

| Lỗi (đã tái hiện) | Sửa |
|---|---|
| Lần sửa trước (mục 10) cộng MỌI từ khóa chuyên mục vào nhóm "tên mục", trong khi phần lớn là từ mang nội dung: "tin chứng khoán", "xe điện", "bác sĩ", "nghiên cứu vũ trụ" chỉ nhận 5 bài mới nhất của mục. Test lần trước chỉ kiểm tra chiều liệt kê nên không bắt được | tách `entities.CATEGORY_ALIASES` (tên gọi khác của mục: "ô tô", "xe hơi", "thể thao", "sport"...) khỏi `CATEGORY_KEYWORDS`. Chỉ tên gọi khác được tính như tên mục; từ gợi ý chủ đề vẫn nhận ra chuyên mục nhưng câu đi tìm kiếm (ưu tiên trong mục, rồi toàn kho) |
| Đuôi không dấu trong câu có dấu: gọi thẳng hàm thì đúng, nhưng QUA BOT bộ chuẩn hóa teencode đổi "khong" -> "không" trước, nên "… dung không" không khớp mẫu nào. Test lần trước gọi thẳng hàm | mẫu "không dấu" chấp nhận từ sau đã có dấu ("dung / phai" vẫn phải gõ không dấu, nên "dùng không" không khớp). Test nay chạy qua `bot.respond()` |

"tin ai" (liệt kê Công nghệ) và "điện thoại máy tính" (từ chối) **không đổi so với commit
`b285d1c`** — kiểm chứng bằng chạy lại commit đó; chúng không do lần sửa mục 10 gây ra. "ai" là từ dừng
tiếng Việt ("ai" = ai đó) nên bị loại trước khi tìm kiếm — giới hạn đã biết của danh sách từ dừng.

Số liệu TEST lần 11 y hệt lần 9–10 (đầu-cuối tin tức 101/122, gõ sai 90/122, từ chối ngoài phạm vi 21/24).

## 12. Sửa theo review lần 5 (`data/eval/test_report_v12.txt`)

**Lỗi (đã tái hiện):** lần sửa mục 11 cho mẫu đuôi "không dấu" chấp nhận từ sau đã có dấu, mà "dung",
"phai" không dấu là từ thật: "thay đổi nội **dung không**" -> "thay đổi nội", "nội dung chưa" -> "nội",
"có **phai không**" -> "áo này giặt". Gốc rễ: teencode chạy trước, đổi "khong" -> "không", nên tới bước
bỏ đuôi không còn phân biệt được "dung khong" (gõ không dấu) với "nội dung không" (gõ đủ dấu).

**Sửa:** quyết định bỏ đuôi trên **câu gốc trước teencode** (`normalizer.confirmation_tail_words`): đuôi
không dấu chỉ được nhận khi CẢ đuôi gõ không dấu ("dung khong", "phai ko"); rồi cắt đúng số từ đó ở câu đã
chuẩn hóa (`cut_confirmation`; teencode đổi token 1-1 nên số từ giữ nguyên). Test chạy qua `bot.respond()`
với các câu review đề xuất. Câu "chương trình học thay đổi nội dung chưa" vẫn bị từ chối — nhưng câu **không
có đuôi** cũng bị từ chối, nên đó là do kho không có bài phù hợp, không do mất từ.

**Quan sát, không sửa:** "áo này giặt có phai không" — teencode vẫn đổi "phai" -> "**phải**" (mục từ điển
học từ ViLexNorm cho người gõ thiếu dấu). Thử quy tắc "trong câu có dấu, không thêm dấu cho từ không dấu":
ERR ViLexNorm 0,690 -> 0,681 và làm hỏng ca thật "mình **dang** đi học" -> không áp dụng.

**Chi tiết đánh đổi đã biết:** sau mục 11, "bóng đá" là từ gợi ý chủ đề chứ không phải tên gọi khác của mục
Thể thao, nên "tin bóng đá mới nhất" đi tìm kiếm — xếp theo độ liên quan (có thưởng độ mới) chứ không thuần
theo ngày như "tin thể thao".

Số liệu TEST lần 12 y hệt lần 9–11.

## 13. Sửa theo review lần 6 (`data/eval/test_report_v13.txt`) — và một bảng test chung

| Lỗi (đã tái hiện) | Sửa |
|---|---|
| Dấu phẩy trước đuôi cắt mất thêm một từ: "iphone 18 có gì mới, đúng không" -> "iphone 18 có gì"; "giá vàng hôm nay, phải không" -> "giá vàng hôm". Đoạn khớp ", đúng không" đếm ra 3 từ vì dấu phẩy đứng riêng, trong khi trong câu nó dính vào từ trước | đếm số từ của đuôi SAU khi bỏ dấu phẩy / khoảng trắng ở đầu đoạn khớp; xóa dấu phẩy thừa ở cuối phần còn lại |
| Chữ kéo dài: "…đúng khôngggg" lại bị trả lời bằng câu soạn sẵn của `tu_choi` — lần sửa mục 12 chuyển quyết định sang câu GỐC, mà câu gốc chưa được rút gọn chữ kéo dài như sau teencode | rút gọn chữ kéo dài trên câu gốc trước khi so mẫu (không đổi số từ) |

Ba lần sửa liên tiếp hàm bỏ đuôi, lần nào cũng phát sinh ca mới. Theo gợi ý của review, mọi ca đã gặp được
gom thành **một bảng test chạy qua `bot.respond()`** (`DUOI_XAC_NHAN` trong `tests/test_chatbot.py`): có dấu,
không dấu, trộn dấu, dấu phẩy, chữ kéo dài, từ thật ("dùng", "nội dung", "phai"), tên riêng ("Thu Hà"), câu chỉ
có đuôi, đơn vị sau số. Mỗi dòng kiểm: câu bot xử lý, câu RAG nhận (còn đuôi), `evaluate.prepared()` khớp bot,
và không bị trả lời bằng câu soạn sẵn của `tu_choi`.

Bảng này bắt được ngay hai lỗi trong chính lần sửa này (trước khi commit): (1) chuỗi thay thế `\1` của bước rút
gọn bị ghi thành ký tự điều khiển, nên chữ kéo dài bị XÓA thay vì rút gọn; (2) "áo này giặt có phai không" bị
trả lời bằng câu soạn sẵn của `tu_choi` — không do bỏ đuôi (câu giữ đủ số từ) mà do teencode đổi "phai" ->
"phải" thành "có phải không" (quan sát ở mục 12). Ca (2) được giữ trong bảng như **ngoại lệ đã biết có ghi chú**.

Số liệu TEST lần 13 y hệt lần 9–12.
