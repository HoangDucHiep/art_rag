# -*- coding: utf-8 -*-
"""Test cho hàm thuần xây context của pipeline (SYSTEM_DESIGN §5.7)."""

from __future__ import annotations

import re

from artrag.pipeline.context import (
    ContextResult,
    _best_snippet,
    build_context,
    count_tokens,
    format_item_block,
    truncate_words,
)
from artrag.pipeline.evidence import EvidenceItem


def _make_sample_item(
    *,
    snippets: list[dict] | None = None,
    vqa: list[dict] | None = None,
) -> EvidenceItem:
    """Tạo một EvidenceItem mẫu dùng chung cho các test format_item_block."""
    return EvidenceItem(
        label="IMG-01",
        artwork_id="cma-1",
        title="T",
        artist="A",
        date="1873",
        source_url="u",
        snippets=snippets
        if snippets is not None
        else [
            {"field": "overview", "text": "short overview", "chunk_id": "c1"},
            {"field": "description", "text": "long description", "chunk_id": "c2"},
        ],
        caption="a painting",
        vqa=vqa if vqa is not None else [{"q": "how many?", "a": "2", "conf": 0.81}],
    )


def _make_three_items(*, pad_caption_and_rest: bool = False) -> list[EvidenceItem]:
    """Tạo ba EvidenceItem có nội dung phân biệt rõ ràng cho test build_context."""
    specs = [
        ("IMG-01", "cma-1", "one"),
        ("IMG-02", "cma-2", "two"),
        ("IMG-03", "cma-3", "three"),
    ]
    items: list[EvidenceItem] = []
    for label, artwork_id, tag in specs:
        caption = f"caption {tag}"
        rest_text = f"remaining {tag}"
        if pad_caption_and_rest:
            padding = " ".join(f"pad{i}" for i in range(25))
            caption = f"{caption} {padding}"
            rest_text = f"{rest_text} {padding}"
        items.append(
            EvidenceItem(
                label=label,
                artwork_id=artwork_id,
                title=f"Title {tag}",
                artist=f"Artist {tag}",
                date="1873",
                source_url=f"https://example.org/{artwork_id}",
                snippets=[
                    {"field": "overview", "text": f"overview {tag}", "chunk_id": f"{tag}-ov"},
                    {"field": "description", "text": f"extra {tag}", "chunk_id": f"{tag}-ex"},
                    {"field": "provenance", "text": rest_text, "chunk_id": f"{tag}-re"},
                ],
                caption=caption,
                vqa=[{"q": f"vqa question {tag}", "a": f"vqa answer {tag}", "conf": 0.85}],
            )
        )
    return items


def test_count_tokens_uses_custom_counter() -> None:
    """count_tokens phải dùng hàm đếm tùy biến khi được truyền vào."""
    assert count_tokens("abc", counter=lambda s: len(s)) == 3


def test_count_tokens_default_approximates_len_div_four() -> None:
    """Bộ đếm mặc định ước lượng số token theo len(text) // 4."""
    assert count_tokens("a" * 40) == 10


def test_count_tokens_empty_string_returns_zero() -> None:
    """Chuỗi rỗng phải trả về 0 token."""
    assert count_tokens("") == 0


def test_truncate_words_limits_to_max_words() -> None:
    """truncate_words giữ lại tối đa max_words từ đầu tiên."""
    assert truncate_words("one two three four five", 3) == "one two three"


def test_truncate_words_zero_max_words_returns_empty() -> None:
    """Khi max_words=0 thì truncate_words trả về chuỗi rỗng."""
    assert truncate_words("one two three", 0) == ""


def test_truncate_words_empty_text_returns_empty() -> None:
    """Chuỗi đầu vào rỗng thì truncate_words trả về chuỗi rỗng."""
    assert truncate_words("", 5) == ""


def test_truncate_words_normalizes_whitespace() -> None:
    """truncate_words chuẩn hóa khoảng trắng thừa và xuống dòng thành một dấu cách."""
    assert truncate_words("one   two\nthree", 3) == "one two three"


def test_format_item_block_renders_all_requested_parts() -> None:
    """format_item_block hiển thị đầy đủ các phần khi yêu cầu toàn bộ parts."""
    item = _make_sample_item()
    out = format_item_block(
        item,
        max_snippet_words=120,
        parts={"header", "overview", "best", "caption", "vqa", "rest"},
    )
    for expected in (
        "[IMG-01]",
        "cma-1",
        "A, 1873",
        "Nguồn: u",
        "short overview",
        "long description",
        "a painting",
        "how many?",
        "2",
        "conf 0.81",
    ):
        assert expected in out


def test_format_item_block_omits_unrequested_parts() -> None:
    """format_item_block chỉ render header và overview khi không yêu cầu các phần khác."""
    item = _make_sample_item()
    out = format_item_block(item, max_snippet_words=120, parts={"header", "overview"})
    assert "[IMG-01]" in out
    assert "short overview" in out
    assert "long description" not in out
    assert "a painting" not in out
    assert "how many?" not in out


def test_format_item_block_marks_low_confidence_vqa_uncertain() -> None:
    """VQA có conf < 0.3 phải được gắn nhãn '(không chắc chắn)'."""
    item = _make_sample_item(vqa=[{"q": "how many?", "a": "2", "conf": 0.17}])
    out = format_item_block(item, max_snippet_words=120, parts={"vqa"})
    assert "(không chắc chắn)" in out


def test_format_item_block_truncates_long_snippet() -> None:
    """Snippet dài hơn max_snippet_words bị cắt còn đúng số từ giới hạn."""
    item = _make_sample_item(
        snippets=[
            {"field": "overview", "text": "short overview", "chunk_id": "c1"},
            {"field": "description", "text": "description long extra words", "chunk_id": "c2"},
        ]
    )
    out = format_item_block(item, max_snippet_words=2, parts={"best"})
    assert "long" in out
    assert "description" in out
    assert "long description" not in out
    assert "extra" not in out


def test_format_item_block_with_empty_parts_renders_nothing() -> None:
    """Khi không yêu cầu phần nào thì format_item_block không sinh nội dung."""
    item = _make_sample_item()
    out = format_item_block(item, max_snippet_words=120, parts=set())

    assert out.strip() == ""
    assert "[IMG-01]" not in out
    assert "short overview" not in out


def test_best_snippet_picks_highest_score_excluding_overview() -> None:
    """_best_snippet phải chọn snippet có điểm cao nhất ngoài overview."""
    item = EvidenceItem(
        label="IMG-01",
        artwork_id="cma-1",
        snippets=[
            {"field": "overview", "text": "ov", "chunk_id": "c0", "score": 1.0},
            {"field": "description", "text": "desc", "chunk_id": "c1", "score": 0.2},
            {"field": "provenance", "text": "prov", "chunk_id": "c2", "score": 0.9},
        ],
    )
    best = _best_snippet(item)
    assert best is not None and best["field"] == "provenance"

    overview_only = EvidenceItem(
        label="IMG-01",
        artwork_id="cma-1",
        snippets=[
            {"field": "overview", "text": "ov", "chunk_id": "c0", "score": 1.0},
        ],
    )
    assert _best_snippet(overview_only) is None


def test_build_context_huge_budget_includes_all_parts() -> None:
    """Ngân sách lớn đưa đầy đủ mọi phần của cả ba item và không bật cờ forced."""
    items = _make_three_items()
    result = build_context(items, max_tokens=100000)

    assert isinstance(result, ContextResult)
    assert not result.trace.get("forced")
    for tag in ("one", "two", "three"):
        assert f"overview {tag}" in result.text
        assert f"extra {tag}" in result.text
        assert f"remaining {tag}" in result.text
        assert f"caption {tag}" in result.text
        assert f"vqa question {tag}" in result.text
        assert f"vqa answer {tag}" in result.text
    for label in ("[IMG-01]", "[IMG-02]", "[IMG-03]"):
        assert label in result.text


def test_build_context_tiny_budget_forces_headers_and_overviews() -> None:
    """Ngân sách cực nhỏ vẫn bắt buộc giữ header và overview của mọi item và đánh dấu forced."""
    items = _make_three_items()
    result = build_context(items, max_tokens=1)

    for label in ("[IMG-01]", "[IMG-02]", "[IMG-03]"):
        assert label in result.text
    assert "overview three" in result.text
    assert result.tokens > 1
    assert result.trace["forced"] is True


def test_build_context_mid_budget_keeps_best_snippet_and_drops_caption() -> None:
    """Ngân sách vừa đủ giữ header+overview+best nhưng không chứa được caption."""
    items = _make_three_items(pad_caption_and_rest=True)
    word_counter = lambda s: len(s.split())

    # 1) Bản đầy đủ: dùng để đo chính xác chi phí của từng phần mà không phụ
    #    thuộc vào định dạng cụ thể của implementation.
    full = build_context(items, max_tokens=100000, counter=word_counter)
    assert all(f"caption {tag}" in full.text for tag in ("one", "two", "three"))

    # 2) Ngân sách chỉ đủ phần bắt buộc (header + overview + best): xoá hẳn
    #    mọi dòng chứa caption / vqa / rest rồi đo phần còn lại.
    stripped = "\n".join(
        line
        for line in full.text.splitlines()
        if not any(
            token in line
            for token in ("caption ", "vqa question ", "vqa answer ", "remaining ")
        )
    )
    budget = word_counter(stripped) + 10

    result = build_context(items, max_tokens=budget, counter=word_counter)

    for tag in ("one", "two", "three"):
        assert f"extra {tag}" in result.text
        assert f"caption {tag}" not in result.text


def test_build_context_fill_priority_keeps_best_before_dropping_caption() -> None:
    """Ưu tiên lấp đầy theo tầng: giữ snippet tốt nhất của mọi IMG trước khi bỏ caption."""
    items = _make_three_items(pad_caption_and_rest=True)
    word_counter = lambda s: len(s.split())

    matching_results: list[ContextResult] = []
    for budget in range(60, 401, 5):
        result = build_context(items, max_tokens=budget, counter=word_counter)
        if "IMG-02:caption" in result.dropped and "IMG-02:best" not in result.dropped:
            matching_results.append(result)

    assert matching_results
    for result in matching_results:
        assert all(":best" not in entry for entry in result.dropped)
    assert any("extra two" in result.text for result in matching_results)


def test_build_context_respects_priority_order() -> None:
    """Bố cục grouped: mỗi IMG một khối, thứ tự trong khối là header → overview → best → caption → vqa → rest."""
    items = _make_three_items()
    result = build_context(items, max_tokens=100000)

    for tag in ("one", "two", "three"):
        pos_overview = result.text.index(f"overview {tag}")
        pos_best = result.text.index(f"extra {tag}")
        pos_caption = result.text.index(f"caption {tag}")
        pos_rest = result.text.index(f"remaining {tag}")
        assert pos_overview < pos_best
        assert pos_best < pos_caption
        assert pos_caption < pos_rest

    markers = re.findall(r"• Mô tả ảnh tự động \(BLIP\):|• Mô tả:", result.text)
    assert len(markers) >= 6
    assert len(markers) % 2 == 0
    for index in range(0, len(markers), 2):
        assert markers[index] == "• Mô tả:"
        assert markers[index + 1] == "• Mô tả ảnh tự động (BLIP):"

    # Trong mỗi khối: nhãn [IMG-xx] đứng trước phần overview của chính nó.
    for index, tag in enumerate(("one", "two", "three"), start=1):
        pos_label = result.text.index(f"[IMG-{index:02d}]")
        pos_overview = result.text.index(f"overview {tag}")
        assert pos_label < pos_overview

    # Các khối đặt cạnh nhau theo thứ tự: khối IMG-01 nằm trọn trước khối IMG-02.
    pos_caption_first = result.text.index("caption one")
    pos_label_second = result.text.index("[IMG-02]")
    assert pos_caption_first < pos_label_second
    pos_caption_second = result.text.index("caption two")
    pos_label_third = result.text.index("[IMG-03]")
    assert pos_caption_second < pos_label_third


def test_build_context_prepends_query_line_when_non_empty() -> None:
    """Khi query khác rỗng, kết quả phải bắt đầu bằng dòng 'Câu hỏi: {query}'."""
    items = _make_three_items()
    result = build_context(items, max_tokens=100000, query="câu hỏi")
    assert result.text.startswith("Câu hỏi: câu hỏi")


def test_build_context_records_dropped_parts_when_truncated() -> None:
    """Khi có phần bị loại do vượt ngân sách, dropped là list khác rỗng chứa định danh phần bị bỏ."""
    items = _make_three_items()
    result = build_context(items, max_tokens=1)

    assert isinstance(result.dropped, list)
    assert len(result.dropped) > 0
    assert all(isinstance(entry, str) for entry in result.dropped)
    assert any(
        any(token in entry for token in ("IMG-0", "best", "caption", "vqa", "rest"))
        for entry in result.dropped
    )


def test_build_context_dropped_is_empty_when_nothing_is_dropped() -> None:
    """Khi ngân sách đủ rộng thì không có phần nào bị loại nên dropped phải rỗng."""
    items = _make_three_items()
    result = build_context(items, max_tokens=100000)

    assert result.dropped == []


def test_build_context_with_no_items_returns_empty_result() -> None:
    """Không có evidence nào thì context rỗng và không có token nào."""
    result = build_context([], max_tokens=100000)

    assert result.text == ""
    assert result.tokens == 0
    assert result.dropped == []


def test_build_context_uses_custom_token_counter() -> None:
    """result.tokens phải được tính bằng custom counter được truyền vào."""
    items = _make_three_items()
    result = build_context(items, max_tokens=100000, counter=lambda s: len(s))
    assert result.tokens == len(result.text)


def test_format_item_block_with_none_parts_renders_everything() -> None:
    """format_item_block với parts=None phải render toàn bộ các phần."""
    item = EvidenceItem(
        label="IMG-01",
        artwork_id="cma-1",
        title="T",
        artist="A",
        date="1873",
        source_url="u",
        snippets=[
            {"field": "overview", "text": "short overview", "chunk_id": "c1", "score": 1.0},
            {"field": "description", "text": "long description", "chunk_id": "c2", "score": 0.9},
        ],
        caption="a painting",
        vqa=[{"q": "how many?", "a": "2", "conf": 0.81}],
    )
    out = format_item_block(item)
    for expected in (
        "[IMG-01]",
        "cma-1",
        "A, 1873",
        "Nguồn: u",
        "short overview",
        "long description",
        "a painting",
        "how many?",
        "2",
        "conf 0.81",
    ):
        assert expected in out


def test_best_snippet_ignores_overview_and_missing_scores() -> None:
    """Snippet không có score vẫn được coi là 0.0 và overview không bao giờ là best."""
    item = EvidenceItem(
        label="IMG-01",
        artwork_id="cma-1",
        snippets=[
            {"field": "overview", "text": "ov", "chunk_id": "c0", "score": 0.5},
            {"field": "description", "text": "desc", "chunk_id": "c1"},
        ],
    )
    best = _best_snippet(item)
    assert best is not None and best["field"] == "description"

    item2 = EvidenceItem(
        label="IMG-01",
        artwork_id="cma-1",
        snippets=[
            {"field": "overview", "text": "ov", "chunk_id": "c0", "score": 0.5},
        ],
    )
    assert _best_snippet(item2) is None
