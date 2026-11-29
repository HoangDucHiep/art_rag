# -*- coding: utf-8 -*-
"""Test cho query understanding (T4.1, SYSTEM_DESIGN 5.2).

Tất cả test đều chạy **không cần GPU/model**:
- phân loại QType, phát hiện ngôn ngữ, strip cụm nhoi vấn, trích tiêu đề
  đều là hàm thuần;
- `build_query_plan` dùng bộ dịch giả (`FakeTranslator`).
"""

from __future__ import annotations

import pytest

from artrag.config import load_config
from artrag.pipeline.query import (
    DEFAULT_TITLE_BOOST,
    DEFAULT_TITLE_THRESHOLD,
    LANG_EN,
    LANG_VI,
    QType,
    QTypeRules,
    TRANSLATOR_CHOICES,
    TRANSLATOR_LLM,
    TRANSLATOR_NONE,
    TRANSLATOR_VINAI,
    LLMTranslator,
    build_query_plan,
    build_translator,
    classify_qtype,
    detect_language,
    extract_italic_title,
    extract_quoted_title,
    extract_title_hint,
    load_kb_titles,
    match_title,
    strip_question_words,
)


@pytest.fixture(scope="module")
def rules() -> QTypeRules:
    return QTypeRules.load()


class FakeTranslator:
    """Bộ dịch giả: trả về bản dịch cố định theo từ khóa tiếng Việt."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def vi_to_en(self, text: str) -> str:
        self.calls.append(text)
        mapping = {
            "Ai vẽ bức tranh hai anh em chèo thuyền đua?":
                "Who painted the painting of two brothers racing a boat?",
            "Trong tranh có bao nhiêu người?": "How many people are in the painting?",
        }
        return mapping.get(text, "translated english question")


# ---------------------------------------------------------------------------
# Rule file
# ---------------------------------------------------------------------------


def test_rules_file_loads(rules: QTypeRules) -> None:
    assert rules.order, "phải có thứ tự ưu tiên của QType"
    assert rules.strip_patterns, "phải có danh sách cụm nhoi vấn cần bỏ"
    for qtype in (
        QType.ARTIST,
        QType.DATE,
        QType.LOCATION,
        QType.PROVENANCE,
        QType.MEDIUM,
        QType.CULTURE,
        QType.ARTIST_BIO,
        QType.VISUAL,
        QType.CONTENT,
        QType.RELATED,
    ):
        assert qtype in rules.order
        assert rules.keywords.get(qtype), f"{qtype} phải có từ khóa"


def test_missing_rules_file_raises_config_error(tmp_path) -> None:
    from artrag.errors import ConfigError

    with pytest.raises(ConfigError):
        QTypeRules.load(tmp_path / "khong_ton_tai.yaml")


# ---------------------------------------------------------------------------
# Phát hiện ngôn ngữ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Ai vẽ bức tranh hai anh em chèo thuyền đua?",
        "Trong tranh có bao nhiêu người?",
        "Bức này được vẽ năm nào?",
        "Họa sĩ Eakins là người như thế nào?",
    ],
)
def test_detect_vietnamese(text: str) -> None:
    assert detect_language(text) == LANG_VI


@pytest.mark.parametrize(
    "text",
    [
        "Who painted this painting?",
        "What year was it painted?",
        "How many people are in the painting?",
    ],
)
def test_detect_english(text: str) -> None:
    assert detect_language(text) == LANG_EN


def test_detect_vietnamese_without_accents() -> None:
    # Không dấu nhưng vẫn là tiếng Việt -> phải nhận đúng qua từ khóa.
    assert detect_language("ban la ai viet tranh nay") == LANG_VI


def test_detect_empty_defaults_to_english() -> None:
    assert detect_language("") == LANG_EN


# ---------------------------------------------------------------------------
# Phân loại QType
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # --- tiếng Việt ---
        ("Ai vẽ bức tranh hai anh em chèo thuyền đua?", QType.ARTIST),
        ("Tác giả của bức tranh này là ai?", QType.ARTIST),
        ("Bức này được vẽ năm nào?", QType.DATE),
        ("Tranh được vẽ vào thế kỷ nào?", QType.DATE),
        ("Tranh đang trưng bày ở phòng nào?", QType.LOCATION),
        ("Tranh được trưng bày ở đâu?", QType.LOCATION),
        ("Trước khi về bảo tàng, tranh thuộc về ai?", QType.PROVENANCE),
        ("Tranh được vẽ bằng chất liệu gì?", QType.MEDIUM),
        ("Kỹ thuật vẽ của bức tranh này là gì?", QType.MEDIUM),
        ("Tranh thuộc nền văn hóa nào?", QType.CULTURE),
        ("Họa sĩ Eakins là người như thế nào?", QType.ARTIST_BIO),
        ("Trong tranh có bao nhiêu người?", QType.VISUAL),
        ("Màu chủ đạo của bức tranh là gì?", QType.VISUAL),
        ("Bức tranh nói về điều gì?", QType.CONTENT),
        ("Ý nghĩa của bức tranh này là gì?", QType.CONTENT),
        ("Có tranh nào khác của cùng họa sĩ không?", QType.RELATED),
        # --- tiếng Anh ---
        ("Who painted this painting?", QType.ARTIST),
        ("Who is the artist of this work?", QType.ARTIST),
        ("What year was it painted?", QType.DATE),
        ("When was this painting created?", QType.DATE),
        ("Where is this painting on display?", QType.LOCATION),
        ("Which gallery is it shown in?", QType.LOCATION),
        ("Who owned this painting before the museum?", QType.PROVENANCE),
        ("What medium is this painting?", QType.MEDIUM),
        ("What technique was used here?", QType.MEDIUM),
        ("Which culture does this painting belong to?", QType.CULTURE),
        ("Tell me about the artist", QType.ARTIST_BIO),
        ("How many people are in the painting?", QType.VISUAL),
        ("What is depicted in this painting?", QType.VISUAL),
        ("What does this painting symbolize?", QType.CONTENT),
        ("Are there other paintings by the same artist?", QType.RELATED),
    ],
)
def test_classify_qtype(text: str, expected: str, rules: QTypeRules) -> None:
    assert classify_qtype(text, rules=rules) == expected


def test_classify_unmatched_is_general(rules: QTypeRules) -> None:
    assert classify_qtype("Xin chào bạn", rules=rules) == QType.GENERAL


def test_classify_image_without_text_is_identify(rules: QTypeRules) -> None:
    assert classify_qtype("", rules=rules, has_image=True) == QType.IDENTIFY
    assert classify_qtype("   ", rules=rules, has_image=True) == QType.IDENTIFY


def test_classify_empty_without_image_is_general(rules: QTypeRules) -> None:
    assert classify_qtype("", rules=rules, has_image=False) == QType.GENERAL


def test_classify_vietnamese_matches_unaccented_keyword(rules: QTypeRules) -> None:
    # "nam nao" trong rule viết không dấu nên phải khớp cả câu có dấu.
    assert classify_qtype("Buc nay duoc ve nam nao?", rules=rules) == QType.DATE


def test_classify_image_without_text_ignores_whitespace_only(
    rules: QTypeRules,
) -> None:
    # Nhánh `has_image` phải chạy TRƯỚC nhánh "haystack rỗng" -> cả chuỗi
    # chỉ có khoảng trắng vẫn là IDENTIFY.
    assert classify_qtype("   \n  ", rules=rules, has_image=True) == QType.IDENTIFY


def test_classify_qtype_priority_order_is_significant(rules: QTypeRules) -> None:
    """Thứ tự ưu tiên trong `qtype_order` phải có tác dụng.

    Câu hỏi vừa hỏi "ai vẽ" (ARTIST) vừa hỏi "tiểu sử" (ARTIST_BIO) chỉ được
    một QType — QType nào đứng trước trong `qtype_order` sẽ thắng. Nếu đảo
    thứ tự, kết quả phải khác; test này bắt được việc đảo thứ tự ưu tiên.
    """
    text = "Who is the artist of this work? Tell me about the artist"
    assert classify_qtype(text, rules=rules) == QType.ARTIST

    reversed_rules = QTypeRules(
        order=tuple(reversed(rules.order)),
        keywords=rules.keywords,
        strip_patterns=rules.strip_patterns,
    )
    assert classify_qtype(text, rules=reversed_rules) == QType.ARTIST_BIO


def test_classify_qtype_priority_order_vietnamese(rules: QTypeRules) -> None:
    """Cùng kiểm tra thứ tự ưu tiên, bằng tiếng Việt."""
    text = "Ai là họa sĩ nào? Cho tôi biết tiểu sử họa sĩ đó"
    assert classify_qtype(text, rules=rules) == QType.ARTIST

    reversed_rules = QTypeRules(
        order=tuple(reversed(rules.order)),
        keywords=rules.keywords,
        strip_patterns=rules.strip_patterns,
    )
    assert classify_qtype(text, rules=reversed_rules) == QType.ARTIST_BIO


# ---------------------------------------------------------------------------
# Strip cụm nhoi vấn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Who painted this painting?", "this painting"),
        ("Who painted the Biglin Brothers?", "the Biglin Brothers"),
        ("What year was it painted", "was it painted"),
        ("How many people are in it", "people are in it"),
        ("Where is it displayed", "it displayed"),
        ("What medium is this painting", "this painting"),
        ("What does it depict", ""),
    ],
)
def test_strip_question_words(text: str, expected: str, rules: QTypeRules) -> None:
    assert strip_question_words(text, rules=rules) == expected


def test_strip_keeps_plain_description(rules: QTypeRules) -> None:
    phrase = "a painting of two men rowing a boat"
    assert strip_question_words(phrase, rules=rules) == phrase


def test_strip_empty_returns_empty(rules: QTypeRules) -> None:
    assert strip_question_words("", rules=rules) == ""
    assert strip_question_words("   ", rules=rules) == ""


def test_strip_is_case_insensitive(rules: QTypeRules) -> None:
    assert strip_question_words("WHO PAINTED this?", rules=rules) == "this"


# ---------------------------------------------------------------------------
# Trích tiêu đề trong ngoặc kép
# ---------------------------------------------------------------------------


def test_extract_quoted_title_double_quotes() -> None:
    hint = extract_quoted_title(
        'Ai vẽ bức "The Biglin Brothers Turning the Stake"?'
    )
    assert hint == "The Biglin Brothers Turning the Stake"


def test_extract_quoted_title_single_quotes() -> None:
    assert extract_quoted_title("Who painted 'The Biglin Brothers'?") == (
        "The Biglin Brothers"
    )


def test_extract_quoted_title_none_when_absent() -> None:
    assert extract_quoted_title("Ai vẽ bức tranh này?") is None
    assert extract_quoted_title("") is None


def test_match_title_finds_exact() -> None:
    title, score = match_title(
        "The Biglin Brothers Turning the Stake",
        ["The Biglin Brothers Turning the Stake", "A Different Painting"],
    )
    assert title == "The Biglin Brothers Turning the Stake"
    assert score >= DEFAULT_TITLE_THRESHOLD


def test_match_title_rejects_below_threshold() -> None:
    title, score = match_title(
        "Totally Unrelated String",
        ["The Biglin Brothers Turning the Stake"],
    )
    assert title is None
    assert score < DEFAULT_TITLE_THRESHOLD


def test_match_title_threshold_is_ninety() -> None:
    """Ngưỡng mặc định phải là **90** (không được âm thầm đổi).

    Assertion dưới đây cố tình **không** tham chiếu `DEFAULT_TITLE_THRESHOLD`
    để test không tự "đòi" đúng giá trị của hằng số nó đang kiểm tra.
    """
    assert DEFAULT_TITLE_THRESHOLD == 90.0


def test_match_title_rejects_score_between_50_and_90() -> None:
    """Tiêu đề khớp ở mức trung bình phải bị từ chối.

    Dùng ngưỡng cố định 90 (không qua hằng số) để test bắt được việc hạ
    ngưỡng xuống 50. Điểm fuzzy của `"The Biglin Brothers"` so với
    `"The Biglin Brothers Turning the Stake"` rơi vào khoảng 68 — nằm giữa
    50 và 90 nên chỉ bị từ chối khi ngưỡng còn là 90.
    """
    title, score = match_title(
        "The Biglin Brothers",
        ["The Biglin Brothers Turning the Stake"],
        threshold=90.0,
    )
    assert title is None
    assert 50.0 <= score < 90.0, (
        f"điểm phải nằm trong [50, 90) để test bắt được hạ ngưỡng; thực tế = {score}"
    )


def test_match_title_empty_hint() -> None:
    assert match_title("", ["Some Title"]) == (None, 0.0)


# ---------------------------------------------------------------------------
# build_query_plan
# ---------------------------------------------------------------------------


def test_build_query_plan_vietnamese_with_fake_translator() -> None:
    cfg = load_config()
    translator = FakeTranslator()
    plan = build_query_plan(
        "Ai vẽ bức tranh hai anh em chèo thuyền đua?",
        cfg=cfg,
        translator=translator,
    )
    assert plan.lang == LANG_VI
    assert plan.qtype == QType.ARTIST
    assert plan.translated_en.startswith("Who painted")
    assert plan.clip_text.startswith("a painting of ")
    assert "who painted" not in plan.clip_text.lower()
    assert translator.calls, "phải gọi bộ dịch khi câu hỏi là tiếng Việt"


def test_build_query_plan_english_not_translated() -> None:
    cfg = load_config()
    translator = FakeTranslator()
    plan = build_query_plan(
        "Who painted this painting?",
        cfg=cfg,
        translator=translator,
    )
    assert plan.lang == LANG_EN
    assert plan.translated_en == "Who painted this painting?"
    assert translator.calls == [], "không dịch câu hỏi tiếng Anh"
    assert plan.clip_text == "a painting of this painting"


def test_build_query_plan_title_boost_with_kb_titles() -> None:
    cfg = load_config()
    plan = build_query_plan(
        'Ai vẽ bức "The Biglin Brothers Turning the Stake"?',
        cfg=cfg,
        translator=FakeTranslator(),
        kb_titles=[
            "The Biglin Brothers Turning the Stake",
            "Portrait of a Woman",
        ],
    )
    assert plan.title_hint == "The Biglin Brothers Turning the Stake"
    assert plan.matched_title == "The Biglin Brothers Turning the Stake"
    assert plan.title_boost == DEFAULT_TITLE_BOOST
    assert plan.title_score >= DEFAULT_TITLE_THRESHOLD


def test_build_query_plan_title_boost_disabled_by_config() -> None:
    cfg = load_config(overrides=["query.enable_title_boost=false"])
    plan = build_query_plan(
        'Ai vẽ bức "The Biglin Brothers Turning the Stake"?',
        cfg=cfg,
        translator=FakeTranslator(),
        kb_titles=["The Biglin Brothers Turning the Stake"],
    )
    assert plan.matched_title is None
    assert plan.title_boost == 0.0


def test_build_query_plan_no_title_hint() -> None:
    cfg = load_config()
    plan = build_query_plan(
        "Ai vẽ bức tranh này?",
        cfg=cfg,
        translator=FakeTranslator(),
    )
    assert plan.title_hint is None
    assert plan.title_boost == 0.0


def test_build_query_plan_to_dict_is_json_safe() -> None:
    import json

    cfg = load_config()
    plan = build_query_plan(
        "Who painted this painting?",
        cfg=cfg,
        translator=FakeTranslator(),
    )
    payload = plan.to_dict()
    assert set(payload) >= {
        "raw",
        "lang",
        "qtype",
        "translated_en",
        "clip_text",
        "title_hint",
    }
    json.dumps(payload, ensure_ascii=False)


def test_build_query_plan_uses_clip_template_from_config() -> None:
    cfg = load_config(overrides=["query.clip_template=T2"])
    plan = build_query_plan(
        "two men rowing a boat",
        cfg=cfg,
        translator=FakeTranslator(),
    )
    assert plan.clip_text == "a museum artwork depicting two men rowing a boat"


def test_load_kb_titles_reads_artworks_parquet() -> None:
    titles = load_kb_titles()
    # KB có thật trên máy local; nếu chưa có thì danh sách rỗng vẫn hợp lệ.
    assert isinstance(titles, list)
    assert all(isinstance(item, str) for item in titles)


# ---------------------------------------------------------------------------
# Trích tiêu đề: ngoặc kép + tên in nghiêng (T4.1, 5.2 bước 5)
# ---------------------------------------------------------------------------


def test_extract_italic_title_asterisk() -> None:
    assert (
        extract_italic_title("Ai vẽ bức *The Biglin Brothers Turning the Stake*?")
        == "The Biglin Brothers Turning the Stake"
    )


def test_extract_italic_title_underscore() -> None:
    assert (
        extract_italic_title("Who painted _The Biglin Brothers_?")
        == "The Biglin Brothers"
    )


def test_extract_italic_title_none_when_absent() -> None:
    assert extract_italic_title("Ai vẽ bức tranh này?") is None
    assert extract_italic_title("") is None


def test_extract_italic_title_ignores_bold_double_asterisk() -> None:
    # `**tên**` là in đậm -> regex `\*([^*]+)\*` không match cặp đôi.
    assert extract_italic_title("Ai vẽ **The Biglin Brothers**?") is None


def test_extract_title_hint_prefers_quotes_over_italic() -> None:
    text = 'Ai vẽ bức "The Biglin Brothers" hay *Portrait of a Woman*?'
    assert extract_title_hint(text) == "The Biglin Brothers"


def test_extract_title_hint_falls_back_to_italic() -> None:
    assert (
        extract_title_hint("Ai vẽ bức *The Biglin Brothers Turning the Stake*?")
        == "The Biglin Brothers Turning the Stake"
    )


def test_extract_quoted_title_ignores_apostrophe_english() -> None:
    # "Don't" không phải dấu trích tiêu đề -> không được kiểm tra sai.
    assert extract_quoted_title("Don't tell me who's here") is None
    assert extract_quoted_title("Who painted Eakins' work?") is None


def test_extract_quoted_title_single_quotes_without_apostrophe() -> None:
    assert extract_quoted_title("Who painted 'The Biglin Brothers'?") == (
        "The Biglin Brothers"
    )


def test_build_query_plan_uses_italic_title_for_boost() -> None:
    cfg = load_config()
    plan = build_query_plan(
        "Ai vẽ bức *The Biglin Brothers Turning the Stake*?",
        cfg=cfg,
        translator=FakeTranslator(),
        kb_titles=["The Biglin Brothers Turning the Stake", "Portrait of a Woman"],
    )
    assert plan.title_hint == "The Biglin Brothers Turning the Stake"
    assert plan.matched_title == "The Biglin Brothers Turning the Stake"
    assert plan.title_boost == DEFAULT_TITLE_BOOST


# ---------------------------------------------------------------------------
# build_translator: khóa config `query.translator` (T4.1, 5.2 bước 2)
# ---------------------------------------------------------------------------


class FakeLLMBackend:
    """Backend LLM giả: nhận messages và trả về bản dịch cố định."""

    name = "fake_llm"

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def generate(self, messages: list[dict], **gen) -> object:
        self.calls.append(messages)
        content = ""
        for message in messages:
            if message.get("role") == "user":
                content = str(message.get("content", ""))
        return type("R", (), {"text": f"EN: {content}", "backend": "fake_llm"})()


def test_build_translator_none_when_disabled() -> None:
    cfg = load_config(overrides=["query.translator=none"])
    assert build_translator(cfg=cfg) is None


def test_build_translator_rejects_invalid_choice() -> None:
    from artrag.errors import ConfigError

    cfg = load_config(overrides=["query.translator=khong_hop_le"])
    with pytest.raises(ConfigError):
        build_translator(cfg=cfg)


def test_translator_choices_are_documented() -> None:
    assert TRANSLATOR_VINAI in TRANSLATOR_CHOICES
    assert TRANSLATOR_LLM in TRANSLATOR_CHOICES
    assert TRANSLATOR_NONE in TRANSLATOR_CHOICES


def test_build_translator_llm_uses_injected_backend() -> None:
    cfg = load_config(overrides=["query.translator=llm"])
    backend = FakeLLMBackend()
    translator = build_translator(cfg=cfg, backend=backend)
    assert isinstance(translator, LLMTranslator)
    assert translator.backend is backend


def test_build_translator_vinai_returns_translator() -> None:
    from artrag.pipeline.translate import Translator

    cfg = load_config(overrides=["query.translator=vinai"])
    translator = build_translator(cfg=cfg, registry=object())
    assert isinstance(translator, Translator)


def test_llm_translator_translates_and_calls_backend() -> None:
    backend = FakeLLMBackend()
    translator = LLMTranslator(backend=backend, model="m1", cache_dir=None)
    out = translator.vi_to_en("Ai vẽ tranh này?")
    assert out == "EN: Ai vẽ tranh này?"
    assert translator.model_calls == 1
    assert backend.calls, "phải gọi backend LLM"


def test_llm_translator_keeps_citation_untouched() -> None:
    """Đoạn chứa citation phải được giữ **nguyên văn**, không đi qua máy dịch.

    Backend giả trả `"EN: <payload>"` cho mọi lời gọi. Nếu cả câu (kể cả
    `[IMG-01]`) bị gửi đi thì kết quả sẽ chứa `"EN: "` **bên trong** đoạn
    citation — điều này chứng minh việc chia đoạn đã bị phá.
    """
    backend = FakeLLMBackend()
    translator = LLMTranslator(backend=backend, model="m1", cache_dir=None)
    out = translator.vi_to_en("Tranh này nói về gì [IMG-01]?")

    assert out.count("[IMG-01]") == 1
    # Đoạn citation phải nằm nguyên vẹn, không có tiền tố "EN: " dính vào.
    assert "EN: [IMG-01]" not in out
    # Văn bản ngay TRƯỚC nhãn citation là đoạn thuần -> được dịch -> có "EN: "
    # ở ĐẦU đoạn đó (khoảng trắng dẫn giữ đoạn được giữ nguyên).
    before, _, after = out.partition("[IMG-01]")
    assert before.startswith("EN: "), f"đoạn thuần phải được dịch: {out!r}"
    # Văn bản ngay SAU nhãn citation cũng là đoạn thuần -> được dịch.
    assert after.startswith("EN: "), f"đoạn thuần phải được dịch: {out!r}"


def test_llm_translator_en_to_vi_not_supported() -> None:
    translator = LLMTranslator(backend=FakeLLMBackend(), cache_dir=None)
    with pytest.raises(NotImplementedError):
        translator.en_to_vi("hello")


def test_llm_translator_uses_cache(tmp_path) -> None:
    backend = FakeLLMBackend()
    translator = LLMTranslator(backend=backend, model="m1", cache_dir=tmp_path)
    first = translator.vi_to_en("Ai vẽ tranh này?")
    second = translator.vi_to_en("Ai vẽ tranh này?")
    assert first == second
    assert translator.model_calls == 1, "lần sau phải dùng cache"
    translator.close()
