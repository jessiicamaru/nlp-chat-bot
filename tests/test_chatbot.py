"""
test_chatbot.py — Kiểm thử hồi quy cho các lỗi THẬT đã gặp trong quá trình làm.

Mỗi test tương ứng một lỗi từng làm bot trả lời sai mà KHÔNG báo lỗi gì — loại
lỗi nguy hiểm nhất, vì chỉ lộ ra khi có người đọc kỹ câu trả lời. Test ở đây để
khi dò lại tham số hay sửa code sau này, các lỗi đó không âm thầm quay lại.

Chạy:  .venv/Scripts/python.exe tests/test_chatbot.py
"""

import json
import sys
import traceback
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

import pandas as pd

import chatbot as chatbot_mod
import config
import preprocess
from chatbot import NewsChatbot
from dates import compute_recency, parse_vn_date
from entities import extract_regex
from normalizer import TeencodeNormalizer, prepare_user_text
from preprocess import fold_query, has_diacritics, strip_frame_words, tokenize
from retriever import NewsRetriever

CORPUS = pd.read_csv(config.CORPUS_RAW_PATH).dropna(subset=["title", "text"]).reset_index(drop=True)
URL_HAI_NAM = CORPUS.loc[CORPUS["title"].str.contains("Hải Nam 'chưa dễ hút"), "url"].iloc[0]

_BOT = None


def bot() -> NewsChatbot:
    global _BOT
    if _BOT is None:
        _BOT = NewsChatbot().train()
    _BOT.reset()
    return _BOT


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


# ---------------------------------------------------------------------------
# Tiền xử lý & regex
# ---------------------------------------------------------------------------
@test
def regex_bat_duoc_phan_tram():
    """Lỗi: pattern kết thúc bằng \\b nên '3,5%' bị bỏ sót ('%' là ký tự non-word)."""
    found = extract_regex("Doanh thu tăng 3,5% so với cùng kỳ")
    assert "3,5%" in found.get("quantity", []), found


@test
def nhan_dien_cau_khong_dau():
    assert has_diacritics("tin về đảo") is True
    assert has_diacritics("tin ve dao") is False


@test
def cau_khong_dau_khong_qua_word_tokenize():
    """Lỗi: word_tokenize tách sai câu không dấu thành ['ve_dao','hai','nam']."""
    assert fold_query("tin ve dao hai nam") == ["tin", "ve", "dao", "hai", "nam"]


@test
def loc_tu_khung_khong_lam_rong_query():
    """Câu toàn từ khung thì phải giữ nguyên, không được trả về vector rỗng."""
    toks = ["có", "tin", "gì", "mới"]
    assert strip_frame_words(toks) == toks
    assert strip_frame_words(["biết", "vụ", "iphone", "bạn"]) == ["iphone"]


@test
def tu_khung_chi_co_mot_nguon_duy_nhat():
    """Lỗi: chatbot.py và retriever.py giữ hai danh sách riêng và đã lệch nhau."""
    assert chatbot_mod.QUERY_FRAME_WORDS is config.QUERY_FRAME_WORDS
    assert preprocess.QUERY_FRAME_WORDS is config.QUERY_FRAME_WORDS


# ---------------------------------------------------------------------------
# Chuẩn hóa teencode
# ---------------------------------------------------------------------------
@test
def teencode_duoc_chuan_hoa():
    text, pairs = prepare_user_text("bt gì về vụ iphone k b", TeencodeNormalizer())
    assert text == "biết gì về vụ iphone không bạn", text
    assert ("k", "không") in pairs


@test
def chuan_hoa_giu_he_quy_chieu_khong_dau():
    """Lỗi: 'thoi'->'thôi' làm cả câu không dấu bị định tuyến sang index có dấu."""
    text, _ = prepare_user_text("thoi tiet sao hoa hom nay", TeencodeNormalizer())
    assert not has_diacritics(text), text


@test
def hoi_thoi_tiet_khong_bi_chao_tam_biet():
    """Lỗi: bot trả lời 'Tạm biệt bạn!' cho câu hỏi thời tiết không dấu."""
    r = bot().respond("thoi tiet sao hoa hom nay")
    assert r.intent != "tam_biet" or r.route != "intent", (r.route, r.intent)
    assert r.route == "fallback", (r.route, r.intent, r.text[:80])


# ---------------------------------------------------------------------------
# Định tuyến & chuyên mục
# ---------------------------------------------------------------------------
@test
def so_khop_ten_chuyen_muc_theo_am_tiet():
    """Lỗi: word_tokenize('Sức khỏe') -> ['sức','khỏe'] nhưng trong câu lại ra
    ['sức_khỏe'] -> câu chỉ nêu tên chuyên mục bị coi là có chủ đề riêng."""
    f = NewsChatbot._has_topic_beyond_category
    assert f("không biết tin sức khỏe gì luôn", "Sức khỏe") is False
    assert f("tin sức khỏe về ăn chuối", "Sức khỏe") is True


@test
def cau_chi_neu_chuyen_muc_thi_duyet_muc():
    r = bot().respond("ko bt tin sức khỏe gì lun")
    assert r.route == "intent" and r.results, (r.route, r.text[:80])
    assert all(x.category == "Sức khỏe" for x in r.results)


@test
def chuyen_muc_kem_chu_de_thi_tim_trong_muc():
    r = bot().respond("tin du lịch ninh bình")
    assert r.results and "Ninh Bình" in r.results[0].title, r.text[:100]


# ---------------------------------------------------------------------------
# Truy hồi
# ---------------------------------------------------------------------------
@test
def truy_hoi_cau_khong_dau():
    r = bot().respond("tin ve dao hai nam")
    assert r.results and r.results[0].url == URL_HAI_NAM, r.text[:100]


@test
def truy_hoi_cau_teencode():
    r = bot().respond("cho t hỏi vụ hải nam vs")
    assert r.results and r.results[0].url == URL_HAI_NAM, r.text[:100]


@test
def cau_ngoai_pham_vi_bi_tu_choi():
    for q in ["asdfgh qwerty zxcvb", "thời tiết sao hỏa hôm nay thế nào"]:
        r = bot().respond(q)
        assert r.route == "fallback", (q, r.route, r.intent)


@test
def snippet_khong_lap_cau():
    """Lỗi: bài VnExpress lặp câu sapo trong thân bài -> snippet in một câu hai lần."""
    b = bot()
    for q in ["cho tôi biết về giá iphone", "tin về đảo hải nam", "robot chó dẫn đường"]:
        r = b.respond(q)
        if not r.results:
            continue
        sents = b.retriever._sentences(r.results[0].doc_id)
        assert len(sents) == len({s.lower() for s in sents}), q


@test
def tham_chieu_bai_do_qua_nhieu_luot():
    b = bot()
    first = b.respond("tin về đảo hải nam")
    summary = b.respond("tóm tắt bài đó")
    link = b.respond("cho mình link")
    assert first.results and summary.results and link.results
    assert summary.results[0].url == first.results[0].url == link.results[0].url


@test
def dau_vao_rong_khong_lam_sap_bot():
    r = bot().respond("   ")
    assert r.text


# ---------------------------------------------------------------------------
# Độ mới & cache
# ---------------------------------------------------------------------------
@test
def doc_duoc_ngay_vnexpress():
    d = parse_vn_date("Thứ ba, 25/8/2026, 10:59 (GMT+7)")
    assert (d.year, d.month, d.day) == (2026, 8, 25)
    assert parse_vn_date("31/2/2026") is None


@test
def duyet_muc_sap_theo_ngay_moi_nhat():
    """Lỗi: browse() dùng thứ tự chèn vào corpus, 'tin mới nhất' lại ra bài cũ."""
    res = bot().retriever.browse("Du lịch", n=10)
    dates = [x.published_date for x in res if x.published_date]
    assert dates == sorted(dates, reverse=True)


@test
def tin_moi_phu_dinh_tin_cu():
    """Lỗi: TF-IDF thuần trả bài CŨ đã sai (0.5269 vs 0.4302) cho tin mâu thuẫn."""
    case = json.loads((config.DATA_DIR / "eval" / "conflict_case.json").read_text(encoding="utf-8"))
    df = pd.concat([CORPUS, pd.DataFrame(case["articles"])], ignore_index=True)
    r = NewsRetriever().fit(df)
    for q in case["queries"]:
        res = [x for x in r.search(q, top_k=10, min_score=0.0) if "example.test" in x.url]
        assert res and res[0].url == case["expected_url"], (q, [x.url for x in res])


@test
def crawl_them_bai_khong_lien_quan_khong_doi_thu_hang():
    """Lỗi (crawl 14/09/2026): mốc độ mới là ngày mới nhất của CẢ corpus, nên
    thêm bài không liên quan làm mốc trượt đi và bot quay về trả bài Cát Linh cũ.
    Nay mốc tính theo các bài đang cạnh tranh -> thêm bài ở tương lai xa không
    được làm đổi kết quả (docs/09)."""
    case = json.loads((config.DATA_DIR / "eval" / "conflict_case.json").read_text(encoding="utf-8"))
    future = {k: v for k, v in case["future_unrelated_article"].items() if k != "note"}
    base = pd.concat([CORPUS, pd.DataFrame(case["articles"])], ignore_index=True)
    r_now = NewsRetriever().fit(base)
    r_later = NewsRetriever().fit(pd.concat([base, pd.DataFrame([future])], ignore_index=True))
    for q in case["queries"]:
        now = [d for d, _, _ in r_now.rank(q, top_k=5)]
        later = [d for d, _, _ in r_later.rank(q, top_k=5)]
        assert now == later, (q, now, later)
        top = [x for x in r_later.search(q, top_k=10, min_score=0.0) if "example.test" in x.url]
        assert top and top[0].url == case["expected_url"], (q, [x.url for x in top])


@test
def rank_va_search_cung_mot_cach_tinh_diem():
    """evaluate.py đo bằng rank(), bot trả lời bằng search() — hai bên phải khớp."""
    r = bot().retriever
    for q in ["giá xăng dầu tăng", "tin ve dao hai nam", "robot chó dẫn đường"]:
        ranked = [d for d, _, _ in r.rank(q, top_k=3)]
        searched = [x.doc_id for x in r.search(q, top_k=3, min_score=0.0)]
        assert ranked == searched, (q, ranked, searched)


# ---------------------------------------------------------------------------
# Gõ sai chính tả (đường dự phòng n-gram ký tự)
# ---------------------------------------------------------------------------
SON_DOONG = CORPUS.loc[CORPUS["title"].str.contains("thám hiểm Sơn Đoòng", na=False), "url"]


@test
def go_sai_chinh_ta_van_tim_duoc():
    """Lỗi người dùng báo: 'thám hiểm Sơn Dòng' bị từ chối (cosine 0.086 < 0.13)."""
    if SON_DOONG.empty:
        print("      (bỏ qua: corpus chưa có bài Sơn Đoòng ngày 14/09/2026)")
        return
    for q in ["thám hiểm Sơn Dòng", "tham hiem son dong"]:
        r = bot().respond(q)
        assert r.results and r.results[0].url == SON_DOONG.iloc[0], (q, r.route, r.text[:80])
    # "Sơn Dòng" (cosine mức từ 0.086) chỉ tìm được qua đường dự phòng gõ sai. Bản
    # không dấu có cosine 0.125: tùy ngưỡng truy hồi đang dò (0.12 trên kho 748 bài)
    # mà đi đường chính hay dự phòng — điều cần giữ là RA ĐÚNG BÀI.
    r = bot().respond("thám hiểm Sơn Dòng")
    assert r.results[0].match == "fuzzy" and "gõ nhầm" in r.text, r.results[0].match


@test
def go_dung_khong_di_duong_du_phong():
    """Đường dự phòng chỉ chạy khi đường chính từ chối — câu gõ đúng giữ nguyên hành vi."""
    r = bot().respond("tin về đảo hải nam")
    assert r.results and r.results[0].url == URL_HAI_NAM
    assert all(x.match == "exact" for x in r.results)
    assert "gõ nhầm" not in r.text


@test
def tu_vo_nghia_khong_lot_qua_du_phong():
    """N-gram ký tự khớp 'na ná' rất dễ — chuỗi vô nghĩa vẫn phải bị từ chối."""
    for q in ["asdfgh qwerty zxcvb", "thoi tiet sao hoa hom nay", "kể một câu chuyện cười đi"]:
        r = bot().respond(q)
        assert r.route != "retrieval", (q, r.route, r.results[:1])


@test
def cache_tinh_lai_do_moi_theo_nua_chu_ky():
    """Lỗi: cache lưu sẵn recency; đổi nửa chu kỳ bị bỏ qua âm thầm."""
    r = NewsRetriever(freshness_halflife=1.0).fit_cached(CORPUS)
    expected = compute_recency(r.published_dates, half_life_days=1.0)
    assert (abs(r.recency - expected) < 1e-12).all()
    r2 = NewsRetriever(freshness_halflife=30.0).fit_cached(CORPUS)
    assert not (abs(r2.recency - r.recency) < 1e-12).all()


# ---------------------------------------------------------------------------
# Gợi ý bài tương tự (Lab 10 recommend)
# ---------------------------------------------------------------------------
@test
def goi_y_bai_tuong_tu_theo_bai_vua_xem():
    """'còn bài nào tương tự không' phải dựa vào bài vừa xem, không trả lại chính nó."""
    b = bot()
    b.respond("tin về đảo hải nam")
    for q in ["còn bài nào tương tự không", "bai tuong tu"]:
        b.reset()
        b.respond("tin về đảo hải nam")
        r = b.respond(q)
        assert r.intent == "bai_tuong_tu" and r.results, (q, r.intent, r.text[:80])
        assert all(x.url != URL_HAI_NAM for x in r.results), q
        scores = [x.score for x in r.results]
        assert scores == sorted(scores, reverse=True), scores
    # "cho mình link" sau khi gợi ý -> link của các bài vừa gợi ý.
    link = b.respond("cho mình link")
    assert r.results[0].url in link.text


@test
def goi_y_khi_chua_xem_bai_nao():
    """Chưa có bài nào trong hội thoại -> hỏi lại, không gợi ý bừa."""
    r = bot().respond("bài liên quan")
    assert r.intent == "bai_tuong_tu" and not r.results and "tìm một bài trước" in r.text


@test
def goi_y_kem_chu_de_van_tra_loi_cau_hoi():
    """Câu có chủ đề riêng: vẫn trả lời truy hồi như thường, chỉ thêm danh sách gợi ý."""
    r = bot().respond("có bài nào giống vụ iphone 18 không")
    assert r.route == "retrieval" and r.results, (r.route, r.text[:80])
    assert "iphone" in r.results[0].title.lower()
    assert "Các bài tương tự" in r.text


@test
def similar_khop_cosine_va_bo_chinh_no():
    """retriever.similar = cosine giữa hai hàng của ma trận TF-IDF, bỏ chính bài đó."""
    import numpy as np
    r = bot().retriever
    doc = int(CORPUS.index[CORPUS["url"] == URL_HAI_NAM][0])
    got = r.similar(doc, top_k=5, min_score=0.0)
    M = r.doc_matrix
    brute = np.asarray((M @ M[doc].T).todense()).ravel()
    assert doc not in [x.doc_id for x in got]
    for x in got:
        assert abs(x.score - brute[x.doc_id]) < 1e-9
    same = r.similar(doc, top_k=5, same_category=True, min_score=0.0)
    assert all(x.category == CORPUS.loc[doc, "category"] for x in same)


# ---------------------------------------------------------------------------
# Tham chiếu theo số thứ tự ("tóm tắt bài thứ hai")
# ---------------------------------------------------------------------------
@test
def nhan_dien_so_thu_tu():
    from dialogue import parse_ordinal
    cases = {
        "tóm tắt bài thứ hai": 2, "bai thu hai": 2, "cho link bài số 3": 3,
        "bài đầu tiên": 1, "bai cuoi noi gi": -1, "tin thứ ba": 3, "tóm tắt số 2": 2,
        "tin về đảo hải nam": None, "thứ 2 có tin gì": None, "bài thứ 0": None,
    }
    for q, k in cases.items():
        got = parse_ordinal(q)
        assert (got[0] if got else None) == k, (q, got)


@test
def chon_bai_theo_so_trong_danh_sach():
    """Lỗi cũ (hạn chế #5): "bài thứ hai" luôn bị hiểu là bài ĐẦU của danh sách."""
    b = bot()
    lst = b.respond("tin công nghệ mới nhất").results
    assert len(lst) >= 3, len(lst)
    r = b.respond("tóm tắt bài thứ hai")
    assert [x.url for x in r.results] == [lst[1].url], r.text[:80]
    link = b.respond("cho mình link")                      # link của bài vừa chọn, không phải cả danh sách
    assert lst[1].url in link.text and lst[0].url not in link.text
    assert b.respond("bai cuoi").results[0].url == lst[-1].url
    assert b.respond("link bài số 1").results[0].url == lst[0].url
    r = b.respond("tóm tắt bài số 9")
    assert not r.results and f"từ 1 đến {len(lst)}" in r.text


@test
def goi_y_tuong_tu_cho_bai_thu_hai():
    b = bot()
    lst = b.respond("tin công nghệ mới nhất").results
    r = b.respond("còn bài nào giống bài thứ hai không")
    assert r.intent == "bai_tuong_tu" and r.results, r.text[:80]
    assert lst[1].title in r.text and all(x.url != lst[1].url for x in r.results)


@test
def thu_hai_kem_chu_de_khong_bi_coi_la_chon_bai():
    """"tin thứ hai tuần này" — "thứ hai" là ngày, câu vẫn đi đường thường."""
    b = bot()
    lst = b.respond("tin công nghệ mới nhất").results
    r = b.respond("tin thứ hai tuần này có gì")
    assert r.intent != "chon_bai_theo_so"
    assert [x.url for x in r.results] != [lst[1].url]


# ---------------------------------------------------------------------------
# Chuẩn hóa chính tả và tìm theo nghĩa (docs/12)
# ---------------------------------------------------------------------------
@test
def chuan_hoa_chinh_ta_dung_va_khong_pha_tu():
    """Đưa "hoà", "thuỷ", "kĩ", "ô tô" về dạng của kho — nhưng KHÔNG đụng "quý", "hoàn"."""
    from preprocess import normalize_orthography as n
    cases = {"hoà bình": "hòa bình", "thuỷ điện": "thủy điện", "Khoẻ": "Khỏe", "uỷ ban": "ủy ban",
             "kĩ thuật ô tô": "kỹ thuật ôtô", "lí do": "lý do", "Mĩ": "Mỹ",
             "quý khách": "quý khách", "hoàn thành": "hoàn thành", "của": "của", "toàn": "toàn"}
    for src, dst in cases.items():
        assert n(src) == dst, (src, n(src), dst)


@test
def lop_theo_nghia_tat_thi_khong_nap_mo_hinh():
    """Mặc định tắt: bot không bao giờ import sentence-transformers / tải mô hình."""
    import sys as _sys
    b = bot()
    assert b.retriever.semantic_threshold is None
    b.respond("phi cơ phải đáp khẩn cấp cần biết gì")
    assert b.retriever._semantic is None and "sentence_transformers" not in _sys.modules


@test
def lop_theo_nghia_cuu_cau_dien_dat_lai():
    """Khi bật: câu diễn đạt lại không chung từ khóa vẫn tìm ra bài, có lời nhắc kiểm tra lại."""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        print("      (bỏ qua: chưa cài sentence-transformers)")
        return
    b = NewsChatbot().train()
    b.retriever.semantic_threshold = config.SEMANTIC_THRESHOLD
    r = b.respond("phi cơ phải đáp khẩn cấp cần biết gì")
    assert r.results and r.results[0].match == "semantic", (r.route, r.text[:80])
    assert "máy bay hạ cánh khẩn" in r.results[0].title and "GẦN NGHĨA" in r.text
    r = b.respond("asdfgh qwerty zxcvb")
    assert not r.results                       # rác vẫn bị từ chối


@test
def teencode_khong_pha_tu_ghep_va_don_vi_tien():
    """Lỗi thật (28/11/2026): từ điển học "ô" -> "ông", "đ" -> "đéo" nên
    "tin ô tô" thành "tin ông tô" và "50.000 đ" thành "50.000 đéo"."""
    n = TeencodeNormalizer()
    # (chuẩn hóa chính tả có thể đổi "ô tô" -> "ôtô" — điều cần giữ là không thành "ông")
    for q, bad in [("tin ô tô mới nhất", "ông"), ("ô nhiễm không khí", "ông"), ("giá 50.000 đ", "đéo")]:
        assert bad not in n.normalize(q).split(), (q, n.normalize(q))
    # teencode thật vẫn phải được chuẩn hóa
    assert n.normalize("ô biết gì k") == "ông biết gì không"
    assert n.normalize("dc k b") == "được không bạn"


@test
def hoi_tin_o_to_ra_chuyen_muc_xe():
    """Sau khi crawl mục Xe: "tin ô tô mới nhất" phải duyệt đúng mục Xe."""
    if "Xe" not in set(CORPUS["category"]):
        print("      (bỏ qua: kho chưa có chuyên mục Xe)")
        return
    r = bot().respond("tin ô tô mới nhất")
    assert r.results and all(x.category == "Xe" for x in r.results), r.text[:80]


# ---------------------------------------------------------------------------
# Lỗi do review 28/11/2026 tìm ra
# ---------------------------------------------------------------------------
@test
def cau_hoi_xac_nhan_khong_bi_tu_choi():
    """"…đúng không" từng làm n-gram ký tự kéo câu về intent tu_choi (0.59-0.77)."""
    for q in ["iphone 18 có gì mới đúng không", "iphone 18 có gì mới phải không"]:
        r = bot().respond(q)
        assert r.intent != "tu_choi" and r.route == "retrieval" and r.results, (q, r.intent, r.route)
        assert "iphone" in r.results[0].title.lower(), (q, r.results[0].title)
    assert chatbot_mod.NewsChatbot._strip_confirmation("ca sĩ Thu Hà") == "ca sĩ Thu Hà"
    assert chatbot_mod.NewsChatbot._strip_confirmation("đúng không") == "đúng không"


@test
def cau_co_chu_de_khong_tim_duoc_thi_tu_choi_chu_khong_hoi_lai():
    """Lỗi chatbot._act_browse: truy hồi thất bại vẫn rơi xuống "Bạn muốn xem chuyên mục nào?"."""
    r = bot().respond("thời tiết sao hỏa hôm nay")
    assert r.route == "fallback" and "Bạn muốn xem chuyên mục nào" not in r.text, (r.route, r.intent, r.text[:60])


@test
def ghep_lai_manh_cau_bi_cat_nham():
    """Tóm tắt từng mở đầu bằng mảnh câu treo ("com - nền tảng...") do tách câu cắt ở "Trip.com"."""
    m = NewsRetriever._merge_fragments
    assert m(["Theo Trip.", "com - nền tảng du lịch lớn nhất."]) == ["Theo Trip.com - nền tảng du lịch lớn nhất."]
    assert m(["Apple ra mắt.", "iPhone 18 có giá mới."]) == ["Apple ra mắt.", "iPhone 18 có giá mới."]


@test
def build_default_bot_semantic_false_tat_han():
    from chatbot import build_default_bot
    b = build_default_bot(semantic=False)
    assert b.retriever.semantic_threshold is None


@test
def api_gioi_han_so_phien():
    """API giữ tối đa MAX_SESSIONS phiên, bỏ phiên lâu không dùng nhất."""
    import api
    old = api.MAX_SESSIONS
    try:
        api.MAX_SESSIONS = 3
        api.sessions.clear()
        for sid in ["a", "b", "c", "d"]:
            api._session(sid)
        assert list(api.sessions) == ["b", "c", "d"]
        api._session("b")                     # dùng lại -> thành mới nhất
        assert list(api.sessions) == ["c", "d", "b"]
    finally:
        api.MAX_SESSIONS = old
        api.sessions.clear()


@test
def chuyen_muc_da_nho_khong_cuop_cau_hoi_chu_de_khac():
    """Review lần 2: sau "tin công nghệ mới nhất", câu khác chủ đề vẫn ra danh sách Công nghệ.
    Test trước chạy trên bot MỚI (chưa nhớ chuyên mục) nên không bắt được ca này."""
    b = bot()
    lst = b.respond("tin công nghệ mới nhất").results
    assert lst and all(x.category == "Công nghệ" for x in lst)
    for q in ["thời tiết sao hỏa hôm nay", "xem tin mới nhất về nấu phở"]:
        b.reset()
        b.respond("tin công nghệ mới nhất")
        r = b.respond(q)
        assert "Các bài mới nhất trong chuyên mục" not in r.text, (q, r.route, r.text[:60])
    # câu KHÔNG có chủ đề thì vẫn dùng chuyên mục đã nhớ
    b.reset()
    b.respond("tin công nghệ mới nhất")
    r = b.respond("tin mới nhất")
    assert r.results and all(x.category == "Công nghệ" for x in r.results)


@test
def evaluate_va_bot_cung_mot_duong_xu_ly():
    """Review lần 2: evaluate.prepared() từng không bỏ đuôi xác nhận như bot thật."""
    import evaluate
    b = bot()
    for q in ["bạn là chatbot à", "rybakina lên top 1 tg r hả", "giá đô ở ngân hàng giảm r à"]:
        assert evaluate.prepared(q) == b.respond(q).processed_input, q   # bản bot thật sự xử lý


@test
def bo_duoi_xac_nhan_khong_cat_tu_noi_dung():
    from normalizer import strip_confirmation as s
    assert s("xe này có nên dùng không") == "xe này có nên dùng không"      # "dùng" != "đúng"
    assert s("bạn có phải người thật không") == "bạn có phải người thật không"
    assert s("iphone 18 có gì mới đúng không") == "iphone 18 có gì mới"
    assert s("iphone 18 co gi moi dung khong") == "iphone 18 co gi moi"
    assert NewsRetriever._merge_fragments(["Anh ấy nói...", "và rồi đi."]) == ["Anh ấy nói... và rồi đi."]


@test
def rag_nhan_cau_hoi_con_nguyen_duoi():
    """Review lần 3: lớp RAG dựng prompt / chốt chặn tiền đề từ normalized_input — trường
    này từng bị bỏ đuôi, nên câu bẫy "…từ năm 2015 phải không" thành câu khẳng định."""
    from rag import is_question
    q = "đảo Hải Nam miễn visa cho khách Việt từ năm 2015 phải không"
    r = bot().respond(q)
    assert r.normalized_input.endswith("phải không") and is_question(r.normalized_input)
    assert r.processed_input == "đảo Hải Nam miễn visa cho khách Việt từ năm 2015"


@test
def duoi_khong_dau_trong_cau_co_dau():
    """Review lần 4: gọi thẳng hàm thì đúng, nhưng QUA BOT teencode đổi "khong" -> "không"
    trước, nên đuôi "dung không" không khớp mẫu nào. Test chạy qua bot.respond()."""
    for q, want in [("iPhone 18 có gì mới dung khong", "iPhone 18 có gì mới"),
                    ("iphone 18 co gi moi phai ko", "iphone 18 co gi moi"),
                    ("xe này có nên dùng không", "xe này có nên dùng không")]:
        r = bot().respond(q)
        assert r.processed_input == want, (q, r.processed_input)
    # Review lần 5: "dung", "phai" không dấu là TỪ THẬT ("nội dung", "phai màu") — đuôi chỉ
    # bị bỏ khi CẢ đuôi trong câu gốc gõ không dấu; quyết định trên câu trước teencode.
    for q in ["sách giáo khoa mới thay đổi nội dung không", "chương trình học thay đổi nội dung chưa",
              "áo này giặt có phai không"]:
        r = bot().respond(q)
        assert len(r.processed_input.split()) == len(q.split()), (q, r.processed_input)


@test
def ten_goi_khac_cua_muc_thi_liet_ke_con_tu_chu_de_thi_tim_kiem():
    """Review lần 3: "tin ô tô mới nhất" phải liệt kê mục Xe. Review lần 4: nhưng CHỈ tên gọi
    khác của mục — "tin chứng khoán", "bác sĩ", "xe điện" là câu hỏi chủ đề, phải tìm kiếm.
    (Test cũ chỉ kiểm tra chiều liệt kê nên không bắt được chiều ngược.)"""
    if "Xe" not in set(CORPUS["category"]):
        print("      (bỏ qua: kho chưa có chuyên mục Xe)")
        return
    for q, cat in [("tin ô tô mới nhất", "Xe"), ("tin xe hơi mới nhất", "Xe"), ("tin thể thao", "Thể thao")]:
        r = bot().respond(q)
        assert "Các bài mới nhất trong chuyên mục" in r.text and all(x.category == cat for x in r.results), q
    for q, word in [("tin chứng khoán", "chứng khoán"), ("xe điện", "điện"), ("nghiên cứu vũ trụ", "vũ trụ")]:
        r = bot().respond(q)
        assert r.route == "retrieval" and "Các bài mới nhất trong chuyên mục" not in r.text, (q, r.route)
        assert word in r.results[0].title.lower(), (q, r.results[0].title)


@test
def don_vi_sau_so_khong_bi_doi_thanh_teencode():
    """"cao 500 m à" từng thành "cao 500 mày"; "2 kg" thành "2 không"."""
    n = TeencodeNormalizer()
    assert n.normalize("cao 500 m, nặng 2 kg, chạy 3 km") == "cao 500 m, nặng 2 kg, chạy 3 km"
    assert n.normalize("ở 2 e") == "ở 2 em"


# Bảng tổng hợp MỌI ca đã gặp với bước bỏ đuôi xác nhận (review lần 1-6). Ba lần sửa liên
# tiếp hàm này, lần nào cũng làm hỏng một ca mới — bảng này chạy qua bot.respond() để lần
# sửa sau không làm hỏng lại ca cũ. Cột 2: processed_input mong đợi (câu bot thật sự xử
# lý); None = câu phải GIỮ NGUYÊN số từ (không bị cắt gì).
DUOI_XAC_NHAN = [
    # có dấu (review 1)
    ("iphone 18 có gì mới đúng không", "iphone 18 có gì mới"),
    ("iphone 18 có gì mới phải không bạn", "iphone 18 có gì mới"),
    ("giá vàng tăng à", "giá vàng tăng"),
    ("tin về Hà Nội hả bạn", "tin về Hà Nội"),
    ("đi Hạ Long nhỉ", "đi Hạ Long"),
    # không dấu (review 1)
    ("iphone 18 co gi moi dung khong", "iphone 18 co gi moi"),
    ("iphone 18 co gi moi phai ko", "iphone 18 co gi moi"),
    # trộn dấu: đuôi gõ không dấu, teencode đổi "khong" -> "không" trước (review 3, 4)
    ("iPhone 18 có gì mới dung khong", "iPhone 18 có gì mới"),
    # dấu phẩy trước đuôi (review 6)
    ("iphone 18 có gì mới, đúng không", "iphone 18 có gì mới"),
    ("giá vàng hôm nay, phải không", "giá vàng hôm nay"),
    # chữ kéo dài (review 6)
    ("iphone 18 có gì mới đúng khôngggg", "iphone 18 có gì mới"),
    # KHÔNG được cắt: từ thật (review 2, 5), tên riêng (review 1), câu chỉ có đuôi
    ("xe này có nên dùng không", None),
    ("sách giáo khoa mới thay đổi nội dung không", None),
    ("chương trình học thay đổi nội dung chưa", None),
    ("áo này giặt có phai không", None),
    ("bạn có phải người thật không", None),
    ("ca sĩ Thu Hà", None),
    ("đúng không", None),
    # đơn vị sau số: không thành teencode, đuôi vẫn bỏ (review 3)
    ("đập thủy điện cao nhất thế giới cao 500 m à", "đập thủy điện cao nhất thế giới cao 500 m"),
]


@test
def bang_duoi_xac_nhan_qua_bot():
    import evaluate
    from rag import is_question
    b = bot()
    for q, want in DUOI_XAC_NHAN:
        b.reset()
        r = b.respond(q)
        if want is None:
            assert len(r.processed_input.split()) == len(q.split()), (q, r.processed_input)
        else:
            assert r.processed_input == want, (q, r.processed_input, want)
            # lớp RAG vẫn nhận câu CÒN đuôi, ở dạng hỏi (review 3)
            assert len(r.normalized_input.split()) > len(r.processed_input.split()), (q, r.normalized_input)
        # lỗi gốc: bot TRẢ LỜI bằng câu soạn sẵn của tu_choi ("Mình chưa nắm đúng ý").
        # r.intent là nhãn đoán cao nhất kể cả khi dưới ngưỡng, nên phải xét cả route.
        # Ngoại lệ đã biết: "có phai không" — teencode đổi "phai" -> "phải" (mục từ điển cho người
        # gõ thiếu dấu), câu thành "có phải không" và khớp tu_choi. KHÔNG do bước bỏ đuôi (câu
        # vẫn giữ đủ số từ, kiểm ở trên). Chặn bằng quy tắc "không thêm dấu trong câu có dấu"
        # làm ERR ViLexNorm 0.690 -> 0.681 và hỏng "mình dang đi học" — docs/12 mục 12-13.
        known = {"đúng không", "áo này giặt có phai không"}
        assert not (r.intent == "tu_choi" and r.route == "intent") or q in known, (q, r.intent)
        assert evaluate.prepared(q) == r.processed_input, (q, evaluate.prepared(q))   # review 2
    assert is_question(b.respond("Messi giành Quả Bóng Vàng 2026 rồi à").normalized_input)


# ---------------------------------------------------------------------------
def main() -> int:
    passed, failed = 0, 0
    print("=" * 70)
    print("KIỂM THỬ HỒI QUY CHATBOT")
    print("=" * 70)
    for fn in TESTS:
        try:
            fn()
            print(f"  [PASS] {fn.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  [FAIL] {fn.__name__}: {exc!r}")
            traceback.print_exc(limit=1)
            failed += 1
    print("=" * 70)
    print(f"KẾT QUẢ: {passed} pass / {failed} fail")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
