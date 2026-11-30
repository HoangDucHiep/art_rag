# -*- coding: utf-8 -*-
"""Kiểm thử cho module evidence (T5.1): toàn bộ là hàm thuần, không cần GPU hay model, chạy nhanh."""

from __future__ import annotations

import pytest

from artrag.pipeline.evidence import (
    EvidenceItem,
    format_evidence_table,
    label_for,
    select_snippets,
    vqa_questions_for,
)

SAMPLE_GROUPS = {
    "objects": ["what is depicted?", "what is the main subject?", "what objects are shown?"],
    "actions": ["what is happening in this painting?", "what are the people doing?"],
    "attributes": ["what color is the main subject?", "what is the weather like?"],
    "counts": ["how many people are in the picture?", "how many animals are there?"],
    "spatial": ["where is the person standing?", "what is in the background?"],
}

SAMPLE_BY_QTYPE = {
    "VISUAL": [
        "what is depicted?",
        "what is the main subject?",
        "how many people are in the picture?",
    ],
    "CONTENT": [
        "what is happening in this painting?",
        "what is the main subject?",
    ],
    "GENERAL": [
        "what is happening in this painting?",
        "what is the main subject?",
    ],
    "IDENTIFY": ["what is depicted?"],
}


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (0, "IMG-01"),
        (1, "IMG-02"),
        (9, "IMG-10"),
        (10, "IMG-11"),
    ],
)
def test_label_for_valid_indices(index: int, expected: str) -> None:
    """Kiểm tra chuyển đổi chỉ số nguyên không âm sang nhãn IMG-XX."""
    assert label_for(index) == expected


@pytest.mark.parametrize("bad_index", [-1, -10])
def test_label_for_negative_index_raises(bad_index: int) -> None:
    """Chỉ số âm phải ném ValueError."""
    with pytest.raises(ValueError):
        label_for(bad_index)


@pytest.mark.parametrize("bad_value", ["1", 1.5, None])
def test_label_for_non_int_raises(bad_value: object) -> None:
    """Giá trị không phải int phải ném ValueError."""
    with pytest.raises(ValueError):
        label_for(bad_value)  # type: ignore[arg-type]


def test_vqa_questions_for_visual_with_user_question() -> None:
    """Với VISUAL và có câu hỏi người dùng tiếng Anh, câu đó đứng đầu danh sách."""
    user_q = "is there a sailboat on the water?"
    result = vqa_questions_for(
        "VISUAL",
        SAMPLE_GROUPS,
        SAMPLE_BY_QTYPE,
        user_question_en=user_q,
    )
    assert isinstance(result, list)
    assert len(result) >= 1
    assert result[0] == user_q


def test_vqa_questions_for_visual_without_user_question() -> None:
    """Với VISUAL và user_question_en rỗng, fallback về danh sách by_qtype['VISUAL']."""
    result = vqa_questions_for("VISUAL", SAMPLE_GROUPS, SAMPLE_BY_QTYPE, user_question_en="")
    assert result == SAMPLE_BY_QTYPE["VISUAL"]


@pytest.mark.parametrize("qtype", ["CONTENT", "GENERAL", "IDENTIFY"])
def test_vqa_questions_for_mapped_qtypes(qtype: str) -> None:
    """Các QType có trong by_qtype trả về đúng danh sách tương ứng."""
    result = vqa_questions_for(qtype, SAMPLE_GROUPS, SAMPLE_BY_QTYPE)
    assert result == SAMPLE_BY_QTYPE[qtype]


@pytest.mark.parametrize("qtype", ["ARTIST", "DATE", "ARTIST_BIO"])
def test_vqa_questions_for_non_vqa_qtypes_returns_empty(qtype: str) -> None:
    """Các QType không cần VQA (và không có trong by_qtype) trả về danh sách rỗng."""
    result = vqa_questions_for(qtype, SAMPLE_GROUPS, SAMPLE_BY_QTYPE)
    assert result == []


def test_vqa_questions_for_missing_qtype_in_by_qtype_returns_empty() -> None:
    """Khi by_qtype thiếu khóa cho qtype thì trả về danh sách rỗng."""
    assert vqa_questions_for("CONTENT", SAMPLE_GROUPS, {}) == []
    assert vqa_questions_for("VISUAL", SAMPLE_GROUPS, {}, user_question_en="") == []


def _make_chunk(chunk_id: str, field: str, text: str = "sample text") -> dict:
    return {
        "chunk_id": chunk_id,
        "field": field,
        "text": text,
        "source_url": f"https://example.org/{chunk_id}",
    }


def test_select_snippets_always_puts_overview_first_even_when_max_zero() -> None:
    """Chunk overview luôn đứng đầu tiên ngay cả khi max_snippets=0."""
    chunks = [
        _make_chunk("c-desc", "description", "detailed description"),
        _make_chunk("c-over", "overview", "short overview"),
        _make_chunk("c-prov", "provenance", "owned by museum"),
    ]
    scores = {"c-desc": 0.95, "c-over": 0.1, "c-prov": 0.8}

    result = select_snippets(chunks, scores, qtype="CONTENT", max_snippets=0)
    assert len(result) == 1
    assert result[0]["field"] == "overview"
    assert result[0]["chunk_id"] == "c-over"


def test_select_snippets_respects_max_snippets_limit_and_keys() -> None:
    """Tổng số snippet trả về <= 1 + max_snippets và mỗi phần tử đủ các khóa bắt buộc."""
    chunks = [
        _make_chunk("c-over", "overview"),
        _make_chunk("c-1", "description"),
        _make_chunk("c-2", "medium"),
        _make_chunk("c-3", "provenance"),
        _make_chunk("c-4", "artist_bio"),
    ]
    scores = {"c-over": 0.2, "c-1": 0.9, "c-2": 0.7, "c-3": 0.5, "c-4": 0.3}

    result = select_snippets(chunks, scores, qtype="GENERAL", max_snippets=2)
    assert len(result) <= 3
    required_keys = {"chunk_id", "field", "text", "score", "source_url"}
    for item in result:
        assert required_keys.issubset(item.keys())


def test_select_snippets_sorts_non_overview_by_descending_score() -> None:
    """Các chunk không phải overview được sắp xếp theo score giảm dần."""
    chunks = [
        _make_chunk("c-low", "medium"),
        _make_chunk("c-over", "overview"),
        _make_chunk("c-mid", "culture"),
        _make_chunk("c-high", "description"),
    ]
    scores = {"c-low": 0.2, "c-over": 0.05, "c-mid": 0.6, "c-high": 0.95}

    result = select_snippets(chunks, scores, qtype="CONTENT", max_snippets=3)
    assert result[0]["field"] == "overview"
    non_overview = result[1:]
    assert [c["chunk_id"] for c in non_overview] == ["c-high", "c-mid", "c-low"]
    returned_scores = [c["score"] for c in non_overview]
    assert returned_scores == sorted(returned_scores, reverse=True)


def test_select_snippets_prefers_provenance_for_provenance_qtype() -> None:
    """Với qtype PROVENANCE, chunk provenance được ưu tiên đứng trước các chunk ngoài overview khác."""
    chunks = [
        _make_chunk("c-over", "overview"),
        _make_chunk("c-desc", "description"),
        _make_chunk("c-prov", "provenance"),
        _make_chunk("c-med", "medium"),
    ]
    scores = {"c-over": 0.3, "c-desc": 0.7, "c-prov": 0.7, "c-med": 0.5}

    result = select_snippets(chunks, scores, qtype="PROVENANCE", max_snippets=2)
    assert result[0]["field"] == "overview"
    non_overview_fields = [c["field"] for c in result[1:]]
    assert "provenance" in non_overview_fields
    assert non_overview_fields[0] == "provenance"


def test_select_snippets_includes_artist_bio_for_artist_bio_qtype() -> None:
    """Với qtype ARTIST_BIO, chunk artist_bio được chọn xuất hiện trong kết quả."""
    chunks = [
        _make_chunk("c-over", "overview"),
        _make_chunk("c-desc", "description"),
        _make_chunk("c-med", "medium"),
        _make_chunk("c-bio", "artist_bio"),
    ]
    scores = {"c-over": 0.2, "c-desc": 0.7, "c-med": 0.7, "c-bio": 0.7}

    result = select_snippets(chunks, scores, qtype="ARTIST_BIO", max_snippets=1)
    assert result[0]["field"] == "overview"
    assert any(c["field"] == "artist_bio" for c in result)


def test_format_evidence_table_contains_item_fields() -> None:
    """Bảng evidence chứa đầy đủ nhãn, mã tác phẩm, tiêu đề, họa sĩ, năm và caption."""
    item = EvidenceItem(
        label="IMG-01",
        artwork_id="cma-1",
        title="T",
        artist="A",
        date="1873",
        scores={"fused": 0.9},
        caption="a painting",
        vqa=[],
        snippets=[],
        source_url="u",
        image_path="p",
    )
    table = format_evidence_table([item])
    for expected in ("IMG-01", "cma-1", "T", "A", "1873", "a painting"):
        assert expected in table


def test_format_evidence_table_empty_list() -> None:
    """Danh sách rỗng trả về chuỗi thông báo không có evidence."""
    table = format_evidence_table([])
    assert isinstance(table, str)
    assert table.strip() != ""
    lowered = table.lower()
    assert "evidence" in lowered or "không" in lowered
