# -*- coding: utf-8 -*-
"""Kiểm thử thuần cho hậu kiểm citation `artrag.pipeline.citations` (T5.4, SYSTEM_DESIGN §5.9).

Toàn bộ là hàm thuần — không cần GPU hay model.
"""

from __future__ import annotations

import re

import pytest

from artrag.pipeline.abstain import STANDARD_DECLINE_EN, STANDARD_DECLINE_VI
from artrag.pipeline.citations import (
    REASON_LLM_DECLINED,
    REASON_NONE,
    REASON_NO_VALID_CITATION,
    CitationResult,
    check_citations,
    count_uncited_sentences,
    is_declined,
    main,
    normalize_label,
    normalize_valid_labels,
    parse_citations,
)


def test_citation_result_to_dict_copies_collections() -> None:
    """Kiểm tra `CitationResult.to_dict()` trả đủ trường và sao chép list/dict nội bộ."""
    result = CitationResult(
        text="Nội dung [IMG-01].",
        citations=["IMG-01"],
        invalid_citations=["[IMG-99]"],
        uncited_sentences=0,
        abstained=False,
        reason=REASON_NONE,
        trace={"sentences": 1},
    )
    payload = result.to_dict()
    assert payload == {
        "text": "Nội dung [IMG-01].",
        "citations": ["IMG-01"],
        "invalid_citations": ["[IMG-99]"],
        "uncited_sentences": 0,
        "abstained": False,
        "reason": REASON_NONE,
        "trace": {"sentences": 1},
    }
    payload["citations"].append("IMG-02")
    payload["invalid_citations"].append("[IMG-03]")
    payload["trace"]["extra"] = True
    assert result.citations == ["IMG-01"]
    assert result.invalid_citations == ["[IMG-99]"]
    assert "extra" not in result.trace


@pytest.mark.parametrize(
    ("raw_label", "expected"),
    [
        ("IMG-01", "IMG-01"),
        ("img-1", "IMG-01"),
        ("IMG 01", "IMG-01"),
        ("  img 9 ", "IMG-09"),
        ("1", "IMG-01"),
        ("02", "IMG-02"),
        ("IMG-U", "IMG-U"),
        ("img u", "IMG-U"),
        ("u", "IMG-U"),
        ("IMG-00", ""),
        ("0", ""),
        ("100", ""),
        ("", ""),
        (None, ""),
        ("IMG-X", ""),
    ],
    ids=[
        "chuẩn IMG-01",
        "biến thể chữ thường img-1",
        "biến thể khoảng trắng IMG 01",
        "khoảng trắng đầu cuối img 9",
        "số đơn 1",
        "hai chữ số 02",
        "nhãn upload IMG-U",
        "nhãn upload chữ thường img u",
        "ký tự đơn u",
        "số không hợp lệ IMG-00",
        "số 0 ngoài phạm vi",
        "số 100 vượt phạm vi",
        "chuỗi rỗng",
        "giá trị None",
        "chuỗi sai định dạng IMG-X",
    ],
)
def test_normalize_label_variants_and_invalid(raw_label: object, expected: str) -> None:
    """Chuẩn hóa biến thể nhãn citation về `IMG-XX` / `IMG-U` và loại bỏ nhãn sai."""
    assert normalize_label(raw_label) == expected


def test_normalize_valid_labels_filters_and_normalizes() -> None:
    """`normalize_valid_labels` chuẩn hóa nhiều biến thể và bỏ qua giá trị không hợp lệ."""
    normalized = normalize_valid_labels(["IMG-1", "img 02", "img-u", "IMG-00", None, "bad"])
    assert normalized == {"IMG-01", "IMG-02", "IMG-U"}
    assert normalize_valid_labels(None) == set()


def test_parse_citations_extracts_variants_in_appearance_order() -> None:
    """`parse_citations` trích và chuẩn hóa `[IMG-1]`, `[IMG 01]`, `[IMG-U]` đúng thứ tự."""
    text = "Chi tiết từ [IMG-2], đối chiếu [IMG 01], và ảnh tải lên [img-u] cùng [IMG-1]."
    assert parse_citations(text) == ["IMG-02", "IMG-01", "IMG-U", "IMG-01"]


def test_check_citations_normalizes_variants_in_text_and_output() -> None:
    """`check_citations` chuẩn hóa `[IMG-1]`, `[IMG 01]`, `[img-u]` trong văn bản đầu ra."""
    answer = "Tác phẩm do Monet vẽ [IMG-1]. Bố cục tương tự [IMG 02] và ảnh gốc [img u]."
    result = check_citations(answer, valid_labels=["IMG-01", "IMG-02", "IMG-U"])
    assert result.abstained is False
    assert result.reason == REASON_NONE
    assert "[IMG-01]" in result.text
    assert "[IMG-02]" in result.text
    assert "[IMG-U]" in result.text
    assert result.citations == ["IMG-01", "IMG-02", "IMG-U"]
    assert result.invalid_citations == []


def test_check_citations_removes_invalid_and_cleans_whitespace_punctuation() -> None:
    """Citation không thuộc `valid_labels` bị xóa, dọn khoảng trắng và ghi vào `trace`."""
    answer = "Bức tranh vẽ năm 1873 [IMG-01]. Nguồn từ [IMG-99] và [IMG 03] ."
    result = check_citations(answer, valid_labels=["IMG-01"])
    assert result.abstained is False
    assert result.text == "Bức tranh vẽ năm 1873 [IMG-01]. Nguồn từ và."
    assert result.citations == ["IMG-01"]
    assert result.invalid_citations == ["[IMG-99]", "[IMG 03]"]
    assert result.trace["invalid_citations"] == ["[IMG-99]", "[IMG 03]"]


def test_check_citations_removes_img_u_when_not_in_valid_labels() -> None:
    """Nếu `[IMG-U]` không nằm trong `valid_labels`, citation này bị coi là không hợp lệ."""
    answer = "Màu sắc nổi bật [IMG-01], còn chi tiết này lấy từ [IMG-U]."
    result = check_citations(answer, valid_labels=["IMG-01"])
    assert result.citations == ["IMG-01"]
    assert result.invalid_citations == ["[IMG-U]"]
    assert "[IMG-U]" not in result.text


def test_check_citations_preserves_appearance_order_and_deduplicates() -> None:
    """Danh sách `citations` giữ thứ tự xuất hiện đầu tiên và loại bỏ trùng lặp."""
    answer = (
        "Ý đầu từ [IMG-03]. "
        "Ý hai từ [IMG 1] và [IMG-U]. "
        "Nhắc lại [IMG-03] và [IMG-01]."
    )
    result = check_citations(answer, valid_labels=["IMG-01", "IMG-02", "IMG-03", "IMG-U"])
    assert result.citations == ["IMG-03", "IMG-01", "IMG-U"]


def test_check_citations_counts_uncited_sentences_without_modifying_answer() -> None:
    """`uncited_sentences` đếm số câu thiếu citation nhưng không sửa nội dung câu trả lời."""
    answer = (
        "Bức tranh vẽ năm 1873 [IMG-01]. "
        "Đây là tác phẩm tiêu biểu của trường phái Ấn tượng. "
        "Hiện lưu giữ tại Cleveland [IMG-02]. "
        "Màu sắc rất hài hòa."
    )
    result = check_citations(answer, valid_labels=["IMG-01", "IMG-02"])
    assert result.abstained is False
    assert result.uncited_sentences == 2
    assert result.trace["sentences"] == 4
    assert "Đây là tác phẩm tiêu biểu của trường phái Ấn tượng." in result.text


def test_count_uncited_sentences_handles_empty_and_multiple_labels() -> None:
    """`count_uncited_sentences` bỏ qua câu rỗng và nhận diện đúng tập nhãn hợp lệ."""
    sentences = ["  ", "Câu có dẫn [IMG-01].", "Câu không dẫn.", "Câu dùng [IMG-U]."]
    assert count_uncited_sentences(sentences, {"IMG-01", "IMG-U"}) == 1
    assert count_uncited_sentences(sentences, None) == 3


def test_check_citations_abbreviations_do_not_inflate_uncited_sentences() -> None:
    """Chữ viết tắt như `Dr.` hoặc `J. M. W.` không làm tách sai câu khi đếm `uncited_sentences`."""
    answer = "Dr. Smith nhận xét tranh của J. M. W. Turner rất sống động [IMG-01]."
    result = check_citations(answer, valid_labels=["IMG-01"])
    assert result.trace["sentences"] == 1
    assert result.uncited_sentences == 0


@pytest.mark.parametrize(
    "text",
    [
        STANDARD_DECLINE_VI,
        "Tôi không có thông tin về bức tranh này.",
        "Không thể xác định tác giả từ dữ liệu hiện có.",
        STANDARD_DECLINE_EN,
        "There is no evidence in the museum records.",
        "No enough information was provided.",
    ],
    ids=[
        "câu từ chối chuẩn tiếng Việt",
        "mẫu không có thông tin",
        "mẫu không thể xác định",
        "câu từ chối chuẩn tiếng Anh",
        "mẫu no evidence",
        "mẫu no enough information",
    ],
)
def test_is_declined_matches_vi_and_en_decline_patterns(text: str) -> None:
    """`is_declined` nhận diện đúng các mẫu từ chối tiếng Việt và tiếng Anh."""
    assert is_declined(text) is True


def test_is_declined_returns_false_for_normal_answers() -> None:
    """Câu trả lời bình thường không khớp mẫu từ chối."""
    assert is_declined("Bức tranh được sáng tác năm 1889 tại Pháp [IMG-01].") is False
    assert is_declined("") is False


def test_check_citations_returns_llm_declined_when_matching_decline_pattern() -> None:
    """Khi câu trả lời khớp mẫu từ chối, trả `abstained=True` và `reason=LLM_DECLINED`."""
    answer = "Tôi không tìm thấy đủ bằng chứng trong kho dữ liệu để trả lời câu hỏi này."
    result = check_citations(answer, valid_labels=["IMG-01"], force_on_no_citation=True)
    assert result.abstained is True
    assert result.reason == REASON_LLM_DECLINED
    assert result.text == answer
    assert "replaced_answer" not in result.trace


def test_check_citations_supports_custom_decline_pattern() -> None:
    """Tham số `decline_pattern` tùy biến ghi đè mẫu từ chối mặc định."""
    custom = re.compile(r"chưa\s+được\s+xác\s+minh", re.IGNORECASE)
    result = check_citations(
        "Thông tin này chưa được xác minh.",
        valid_labels=["IMG-01"],
        decline_pattern=custom,
    )
    assert result.abstained is True
    assert result.reason == REASON_LLM_DECLINED


def test_check_citations_force_on_no_citation_enabled_replaces_answer() -> None:
    """Khi `force_on_no_citation=True` và không còn citation hợp lệ, thay bằng câu từ chối chuẩn."""
    answer = "Họa sĩ vẽ bức tranh này vào mùa thu [IMG-99]."
    result = check_citations(
        answer,
        valid_labels=["IMG-01"],
        force_on_no_citation=True,
        decline_text=STANDARD_DECLINE_VI,
    )
    assert result.abstained is True
    assert result.reason == REASON_NO_VALID_CITATION
    assert result.text == STANDARD_DECLINE_VI
    assert result.citations == []
    assert result.invalid_citations == ["[IMG-99]"]
    assert result.trace["original_answer"] == answer
    assert result.trace["replaced_answer"] == "Họa sĩ vẽ bức tranh này vào mùa thu."


def test_check_citations_force_on_no_citation_disabled_keeps_cleaned_answer() -> None:
    """Khi `force_on_no_citation=False`, giữ nguyên văn bản đã dọn dù không có citation hợp lệ."""
    answer = "Họa sĩ vẽ bức tranh này vào mùa thu [IMG-99]."
    result = check_citations(
        answer,
        valid_labels=["IMG-01"],
        force_on_no_citation=False,
    )
    assert result.abstained is False
    assert result.reason == REASON_NONE
    assert result.text == "Họa sĩ vẽ bức tranh này vào mùa thu."
    assert result.citations == []
    assert result.invalid_citations == ["[IMG-99]"]
    assert result.uncited_sentences == 1


def test_check_citations_empty_text_respects_force_on_no_citation() -> None:
    """Chuỗi rỗng phản ứng đúng với hai chế độ `force_on_no_citation` bật và tắt."""
    forced = check_citations("", valid_labels=["IMG-01"], force_on_no_citation=True)
    assert forced.abstained is True
    assert forced.reason == REASON_NO_VALID_CITATION
    assert forced.text == STANDARD_DECLINE_VI

    unforced = check_citations("   ", valid_labels=["IMG-01"], force_on_no_citation=False)
    assert unforced.abstained is False
    assert unforced.reason == REASON_NONE
    assert unforced.text == ""
    assert unforced.uncited_sentences == 0


def test_citations_cli_main_runs_without_gpu() -> None:
    """Hàm CLI `main` chạy được ở chế độ `--demo` mà không cần GPU hay model."""
    exit_code = main(["--demo"])
    assert exit_code == 0


def test_uncited_count_with_citation_after_period():
    """``"câu. [IMG-01]"`` không bị đếm là câu thiếu citation."""
    from artrag.pipeline.citations import attach_trailing_citations, check_citations

    r = check_citations(
        "Bức tranh do Paul Cézanne vẽ. [IMG-01] Tranh vẽ núi. [IMG-01]",
        valid_labels=["IMG-01"],
    )
    assert r.uncited_sentences == 0
    assert attach_trailing_citations(["[IMG-01]", "A."]) == ["[IMG-01]", "A."]
    assert attach_trailing_citations(["A.", "Không có."]) == ["A.", "Không có."]


# ---------------------------------------------------------------------------
# Sửa citation tất định (§5.9, ghi chú 2026-12-03)
# ---------------------------------------------------------------------------

from artrag.pipeline.citations import repair_citations  # noqa: E402

REFS = [
    {"label": "IMG-01", "title": "Sunset over Autumn Mountains", "artist": "Hoashi Kyōu", "artwork_id": "cma-148698"},
    {"label": "IMG-02", "title": "Café Terrace at Night", "artist": "Vincent van Gogh", "artwork_id": "cma-135512"},
    {"label": "IMG-03", "title": "The Starry Hall", "artist": "Vincent van Gogh", "artwork_id": "cma-100001"},
]


def test_repair_exact_title_match() -> None:
    text, added, details = repair_citations(
        'Bức tranh "Sunset over Autumn Mountains" vẽ năm 1869.', REFS
    )
    assert added == ["IMG-01"]
    assert text.endswith("1869. [IMG-01]")
    assert details[0]["by"] == "title"


def test_repair_diacritics_and_quote_variants() -> None:
    text, added, _ = repair_citations(
        "Tác phẩm “Cafe  Terrace at Night” được trưng bày ở phòng 215.", REFS
    )
    assert added == ["IMG-02"]
    assert "[IMG-02]" in text


def test_repair_artist_fallback_unique_vs_ambiguous() -> None:
    text, added, details = repair_citations("Họa sĩ Hoashi Kyou vẽ bức này.", REFS)
    assert added == ["IMG-01"] and details[0]["by"] == "artist"
    # Van Gogh có hai evidence -> mơ hồ -> không sửa.
    same, added2, _ = repair_citations("Vincent van Gogh vẽ bức này.", REFS)
    assert added2 == [] and same == "Vincent van Gogh vẽ bức này."


def test_repair_artwork_id_match() -> None:
    text, added, details = repair_citations("Mã cma-135512 thuộc bộ sưu tập.", REFS)
    assert added == ["IMG-02"] and details[0]["by"] == "artwork_id"


def test_check_citations_repair_no_match_keeps_no_valid_citation() -> None:
    result = check_citations(
        "Đây là một bức tranh phong cảnh đẹp.",
        valid_labels=["IMG-01", "IMG-02", "IMG-03"],
        repair=True,
        repair_refs=REFS,
    )
    assert result.abstained and result.reason == REASON_NO_VALID_CITATION
    assert result.trace["citation_repair"]["applied"] is False


def test_check_citations_repair_rescues_missing_tag() -> None:
    result = check_citations(
        'Bức tranh "Sunset over Autumn Mountains" vẽ năm 1869.',
        valid_labels=["IMG-01", "IMG-02", "IMG-03"],
        repair=True,
        repair_refs=REFS,
    )
    assert not result.abstained
    assert result.citations == ["IMG-01"]
    assert result.uncited_sentences == 0
    assert result.trace["citation_repair"]["applied"] is True
    assert result.trace["citation_repair"]["added"] == ["IMG-01"]


def test_check_citations_repair_skips_decline() -> None:
    result = check_citations(
        "Tôi không tìm thấy đủ bằng chứng về Sunset over Autumn Mountains.",
        valid_labels=["IMG-01"],
        repair=True,
        repair_refs=REFS,
    )
    assert result.reason == REASON_LLM_DECLINED
    assert "citation_repair" not in result.trace
    assert result.citations == []


def test_check_citations_repair_skips_already_cited() -> None:
    answer = "Sunset over Autumn Mountains do Hoashi Kyōu vẽ [IMG-02]."
    result = check_citations(
        answer, valid_labels=["IMG-01", "IMG-02"], repair=True, repair_refs=REFS
    )
    assert result.text == answer
    assert result.citations == ["IMG-02"]
    assert "citation_repair" not in result.trace


def test_check_citations_repair_false_keeps_old_behavior() -> None:
    result = check_citations(
        'Bức tranh "Sunset over Autumn Mountains" vẽ năm 1869.',
        valid_labels=["IMG-01"],
        repair=False,
        repair_refs=REFS,
    )
    assert result.reason == REASON_NO_VALID_CITATION
    assert "citation_repair" not in result.trace


def test_repair_never_invents_label_outside_evidence() -> None:
    refs = [{"label": "IMG-01", "title": "Chiều thu", "artist": "", "artwork_id": ""}]
    text, added, _ = repair_citations("Chiều thu và Sunset over Autumn Mountains.", refs)
    assert added == ["IMG-01"]
    assert set(parse_citations(text)) <= {"IMG-01"}
    # Evidence trống hoặc chỉ IMG-U -> không gắn gì.
    assert repair_citations("Chiều thu", [])[1] == []
    assert repair_citations("Chiều thu", [{"label": "IMG-U", "title": "Chiều thu"}])[1] == []


def test_repair_title_split_by_abbreviation_falls_back_to_whole_text() -> None:
    refs = [{"label": "IMG-01", "title": "Mme. Dufresne", "artist": "", "artwork_id": ""}]
    text, added, _ = repair_citations('Bức tranh "Mme. Dufresne" thuộc về ông A. Sau đó bán.', refs)
    assert added == ["IMG-01"] and "[IMG-01]" in text


def test_repair_near_duplicate_titles_keeps_best_only() -> None:
    refs = [
        {"label": "IMG-01", "title": "Birth of Mahavira, folio 40 (verso)", "artist": "", "artwork_id": ""},
        {"label": "IMG-02", "title": "Birth of Mahavira, folio 30 (verso)", "artist": "", "artwork_id": ""},
    ]
    _, added, _ = repair_citations("Tranh Birth of Mahavira, folio 40 (verso) rất đẹp.", refs)
    assert added == ["IMG-01"]
