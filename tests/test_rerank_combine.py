# -*- coding: utf-8 -*-
"""Test cho rerank BLIP-ITM (T4.4, SYSTEM_DESIGN 5.4).

Phần kết hợp điểm là **hàm thuần** nên test được không cần GPU/model.
"""

from __future__ import annotations

import pytest

from artrag.pipeline.query import QType
from artrag.pipeline.rerank import (
    DEFAULT_W_BLIP,
    DEFAULT_W_CLIP,
    RerankError,
    combine_scores,
    rank_items,
    should_rerank,
)


# ---------------------------------------------------------------------------
# should_rerank
# ---------------------------------------------------------------------------


def test_should_rerank_always() -> None:
    assert should_rerank(QType.ARTIST, mode="always") is True


def test_should_rerank_never() -> None:
    assert should_rerank(QType.VISUAL, mode="never") is False


@pytest.mark.parametrize("qtype", [QType.VISUAL, QType.CONTENT, QType.GENERAL])
def test_should_rerank_visual_only_for_visual_qtypes(qtype: str) -> None:
    assert should_rerank(qtype, mode="visual_only") is True


@pytest.mark.parametrize(
    "qtype",
    [
        QType.ARTIST,
        QType.DATE,
        QType.LOCATION,
        QType.PROVENANCE,
        QType.MEDIUM,
        QType.CULTURE,
        QType.ARTIST_BIO,
        QType.RELATED,
    ],
)
def test_should_rerank_visual_only_skips_metadata_qtypes(qtype: str) -> None:
    """Câu hỏi metadata -> ITM vô nghĩa -> không rerank."""
    assert should_rerank(qtype, mode="visual_only") is False


def test_should_rerank_identify_with_question() -> None:
    assert should_rerank(QType.IDENTIFY, mode="visual_only", has_question=True) is True


def test_should_rerank_identify_without_question() -> None:
    """IDENTIFY + ảnh upload + câu hỏi rỗng -> không rerank."""
    assert should_rerank(QType.IDENTIFY, mode="visual_only", has_question=False) is False


def test_should_rerank_rejects_unknown_mode() -> None:
    with pytest.raises(RerankError):
        should_rerank(QType.VISUAL, mode="bogus")


# ---------------------------------------------------------------------------
# combine_scores
# ---------------------------------------------------------------------------


def test_combine_scores_empty() -> None:
    assert combine_scores([], []) == []


def test_combine_scores_normalizes_within_top_n() -> None:
    """minmax chạy trong top-N, không phải trên toàn bộ kho."""
    fused = [0.10, 0.20, 0.30]
    itm = [0.90, 0.50, 0.10]
    result = combine_scores(fused, itm, w_clip=0.5, w_blip=0.5)
    assert result[0] == pytest.approx(0.5)
    assert result[1] == pytest.approx(0.5)
    assert result[2] == pytest.approx(0.5)


def test_combine_scores_clip_only_ignores_itm() -> None:
    """`w_blip=0` -> s_final chỉ phản ánh điểm fused (ablation CLIP-only)."""
    fused = [0.10, 0.20]
    itm = [0.90, 0.10]
    result = combine_scores(fused, itm, w_clip=1.0, w_blip=0.0)
    assert result == pytest.approx([0.0, 1.0])


def test_combine_scores_blip_only_ignores_fused() -> None:
    fused = [0.10, 0.20]
    itm = [0.90, 0.10]
    result = combine_scores(fused, itm, w_clip=0.0, w_blip=1.0)
    assert result == pytest.approx([1.0, 0.0])


def test_combine_scores_reorders_by_itm() -> None:
    """ITM nặng hơn -> thứ tự đảo so với fused."""
    fused = [0.90, 0.10]
    itm = [0.10, 0.90]
    result = combine_scores(fused, itm, w_clip=0.0, w_blip=1.0)
    # minmax(itm) = [0.0, 1.0] -> ứng viên thứ hai (ITM cao hơn) thắng.
    assert result[1] > result[0]


def test_combine_scores_rejects_length_mismatch() -> None:
    with pytest.raises(RerankError):
        combine_scores([0.1, 0.2], [0.1])


def test_combine_scores_rejects_zero_total_weight() -> None:
    with pytest.raises(RerankError):
        combine_scores([0.1], [0.2], w_clip=0.0, w_blip=0.0)


def test_combine_scores_normalizes_weight_sum() -> None:
    """(1, 1) và (0.5, 0.5) cho cùng kết quả."""
    fused = [0.1, 0.9]
    itm = [0.9, 0.1]
    a = combine_scores(fused, itm, w_clip=1.0, w_blip=1.0)
    b = combine_scores(fused, itm, w_clip=0.5, w_blip=0.5)
    assert a == pytest.approx(b)


def test_combine_scores_single_element() -> None:
    """Một phần tử -> minmax = 1.0 cho cả hai -> s_final = 1.0."""
    assert combine_scores([0.5], [0.2]) == pytest.approx([1.0])


def test_combine_scores_equal_scores_do_not_divide_by_zero() -> None:
    result = combine_scores([0.5, 0.5], [0.3, 0.3])
    assert result == pytest.approx([1.0, 1.0])


# ---------------------------------------------------------------------------
# rank_items
# ---------------------------------------------------------------------------


def test_rank_items_sorts_by_final_score() -> None:
    ranked = rank_items(
        ["cma-1", "cma-2"],
        [0.90, 0.10],
        [0.10, 0.90],
        w_clip=0.0,
        w_blip=1.0,
    )
    assert ranked[0].artwork_id == "cma-2"
    assert ranked[0].rank == 1
    assert ranked[1].rank == 2


def test_rank_items_keeps_raw_scores() -> None:
    ranked = rank_items(["cma-1"], [0.42], [0.31])
    assert ranked[0].s_fused == pytest.approx(0.42)
    assert ranked[0].s_itm == pytest.approx(0.31)


def test_rank_items_empty() -> None:
    assert rank_items([], [], []) == []


def test_rank_items_rejects_length_mismatch() -> None:
    with pytest.raises(RerankError):
        rank_items(["cma-1", "cma-2"], [0.1], [0.2])


def test_rank_items_tie_break_is_deterministic() -> None:
    ranked = rank_items(["cma-b", "cma-a"], [0.5, 0.5], [0.5, 0.5])
    assert [item.artwork_id for item in ranked] == ["cma-a", "cma-b"]


def test_rank_items_single_candidate() -> None:
    ranked = rank_items(["cma-1"], [0.42], [0.31])
    assert len(ranked) == 1
    assert ranked[0].rank == 1


def test_rank_items_records_normalized_values() -> None:
    ranked = rank_items(["cma-1", "cma-2"], [0.0, 1.0], [0.0, 1.0])
    by_id = {item.artwork_id: item for item in ranked}
    assert by_id["cma-1"].norm_fused == pytest.approx(0.0)
    assert by_id["cma-2"].norm_fused == pytest.approx(1.0)
    assert by_id["cma-1"].norm_itm == pytest.approx(0.0)


def test_rank_items_to_dict_is_json_safe() -> None:
    ranked = rank_items(["cma-1"], [0.42], [0.31])
    payload = ranked[0].to_dict()
    assert payload["artwork_id"] == "cma-1"
    assert payload["rank"] == 1
