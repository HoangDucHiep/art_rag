# -*- coding: utf-8 -*-
"""Test cho fuse (T4.2, SYSTEM_DESIGN 5.3).

Tất cả test đều chạy **không cần GPU/model**: fuse là hàm thuần.
"""

from __future__ import annotations

import pytest

from artrag.config import load_config
from artrag.pipeline.fuse import (
    DEFAULT_RRF_K,
    BranchHit,
    FuseError,
    branch_weights,
    fuse,
    fuse_from_config,
    minmax_normalize,
    propagate_bio,
    rrf_score,
    weights_from_config,
)


# ---------------------------------------------------------------------------
# minmax
# ---------------------------------------------------------------------------


def test_minmax_empty_list() -> None:
    assert minmax_normalize([]) == []


def test_minmax_single_element_is_one() -> None:
    """Danh sách 1 phần tử -> 1.0 (không chia cho 0)."""
    assert minmax_normalize([0.42]) == [1.0]


def test_minmax_all_equal_is_all_one() -> None:
    """Tất cả phần tử bằng nhau -> toàn bộ 1.0 (không chia cho 0)."""
    assert minmax_normalize([0.5, 0.5, 0.5]) == [1.0, 1.0, 1.0]


def test_minmax_maps_to_zero_and_one() -> None:
    assert minmax_normalize([0.0, 0.5, 1.0]) == [0.0, 0.5, 1.0]


def test_minmax_negative_scores() -> None:
    """Điểm âm vẫn được chuẩn hóa đúng."""
    assert minmax_normalize([-1.0, 0.0, 1.0]) == [0.0, 0.5, 1.0]


def test_minmax_preserves_order() -> None:
    result = minmax_normalize([0.9, 0.1, 0.5])
    assert result[0] > result[2] > result[1]


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------


def test_rrf_single_rank() -> None:
    assert rrf_score([1]) == pytest.approx(1.0 / (DEFAULT_RRF_K + 1))


def test_rrf_two_ranks_sum() -> None:
    expected = 1.0 / 61 + 1.0 / 62
    assert rrf_score([1, 2]) == pytest.approx(expected)


def test_rrf_ignores_branch_count() -> None:
    """RRF gộp theo thứ hạng, không phụ thuộc số nhánh có mặt."""
    assert rrf_score([1, 5]) == pytest.approx(1.0 / 61 + 1.0 / 65)


def test_rrf_rejects_non_positive_k() -> None:
    with pytest.raises(FuseError):
        rrf_score([1], k=0)


def test_rrf_rejects_rank_below_one() -> None:
    with pytest.raises(FuseError):
        rrf_score([0])


# ---------------------------------------------------------------------------
# Trọng số theo QType
# ---------------------------------------------------------------------------


def test_branch_weights_from_mapping() -> None:
    weights = {"VISUAL": [0.6, 0.4], "default_meta": [0.2, 0.8]}
    assert branch_weights("VISUAL", weights) == pytest.approx((0.6, 0.4))


def test_branch_weights_falls_back_to_default_meta() -> None:
    """QType không liệt kê -> dùng `default_meta`."""
    weights = {"VISUAL": [0.6, 0.4], "default_meta": [0.2, 0.8]}
    assert branch_weights("ARTIST", weights) == pytest.approx((0.2, 0.8))


def test_branch_weights_falls_back_to_given_default() -> None:
    weights = {"VISUAL": [0.6, 0.4]}
    assert branch_weights("ARTIST", weights, default=(0.3, 0.7)) == pytest.approx(
        (0.3, 0.7)
    )


def test_branch_weights_empty_mapping_uses_default() -> None:
    assert branch_weights("VISUAL", {}) == pytest.approx((0.5, 0.5))


def test_branch_weights_normalizes_sum() -> None:
    """Tổng trọng số luôn được chuẩn hóa về 1."""
    weights = {"VISUAL": [3.0, 1.0]}
    w_clip, w_text = branch_weights("VISUAL", weights)
    assert w_clip + w_text == pytest.approx(1.0)
    assert w_clip == pytest.approx(0.75)


def test_branch_weights_rejects_wrong_length() -> None:
    with pytest.raises(FuseError):
        branch_weights("VISUAL", {"VISUAL": [0.5]})


def test_branch_weights_rejects_non_positive_total() -> None:
    with pytest.raises(FuseError):
        branch_weights("VISUAL", {"VISUAL": [0.0, 0.0]})


def test_weights_from_config_reads_real_config() -> None:
    """Config thật phải cho trọng số đúng như SYSTEM_DESIGN 5.3."""
    cfg = load_config()
    weights = weights_from_config(cfg)
    assert weights["VISUAL"] == pytest.approx([0.6, 0.4])
    assert weights["IDENTIFY"] == pytest.approx([0.8, 0.2])
    assert weights["GENERAL"] == pytest.approx([0.5, 0.5])
    assert weights["default_meta"] == pytest.approx([0.2, 0.8])
    # Có ảnh upload: ảnh quyết định top-1 (SYSTEM_DESIGN 5.3).
    assert weights["UPLOAD"][0] > 0.9


# ---------------------------------------------------------------------------
# Lan truyền bio
# ---------------------------------------------------------------------------


def test_propagate_bio_boostes_artworks_of_same_artist() -> None:
    hits = [BranchHit("cma-1", 0.30, rank=1)]
    bio_scores = {"artist-1": 0.90}
    artist_of = {"cma-1": "artist-1"}
    result = propagate_bio(hits, bio_scores, artist_of, factor=0.8)
    assert result[0].score == pytest.approx(0.72)


def test_propagate_bio_never_lowers_score() -> None:
    """Điểm bio nhỏ hơn điểm sẵn có -> giữ nguyên điểm cũ."""
    hits = [BranchHit("cma-1", 0.95, rank=1)]
    result = propagate_bio(hits, {"artist-1": 0.50}, {"cma-1": "artist-1"}, factor=0.8)
    assert result[0].score == pytest.approx(0.95)


def test_propagate_bio_does_not_affect_other_artists() -> None:
    hits = [BranchHit("cma-1", 0.30, rank=1)]
    result = propagate_bio(hits, {"artist-9": 0.90}, {"cma-1": "artist-1"}, factor=0.8)
    assert result[0].score == pytest.approx(0.30)


def test_propagate_bio_keeps_rank_and_chunk_id() -> None:
    hits = [BranchHit("cma-1", 0.30, rank=3, chunk_id="chunk-7")]
    result = propagate_bio(hits, {"artist-1": 0.90}, {"cma-1": "artist-1"}, factor=0.8)
    assert result[0].rank == 3
    assert result[0].chunk_id == "chunk-7"


def test_propagate_bio_factor_zero_is_noop() -> None:
    hits = [BranchHit("cma-1", 0.30, rank=1)]
    result = propagate_bio(hits, {"artist-1": 0.90}, {"cma-1": "artist-1"}, factor=0.0)
    assert result[0].score == pytest.approx(0.30)


def test_propagate_bio_rejects_out_of_range_factor() -> None:
    with pytest.raises(FuseError):
        propagate_bio([], {"artist-1": 0.9}, {}, factor=1.5)


def test_propagate_bio_takes_max_bio_score_per_artist() -> None:
    hits = [BranchHit("cma-1", 0.10, rank=1)]
    bio_scores = {"artist-1": 0.40, "artist-1-dup": 0.40}
    artist_of = {"cma-1": "artist-1"}
    result = propagate_bio(hits, bio_scores, artist_of, factor=0.5)
    assert result[0].score == pytest.approx(0.20)


# ---------------------------------------------------------------------------
# Fuse
# ---------------------------------------------------------------------------


def test_fuse_empty_inputs_returns_empty() -> None:
    assert fuse([], [], qtype="GENERAL") == []


def test_fuse_normalizes_within_each_branch() -> None:
    """Chuẩn hóa min-max chạy RIÊNG trong từng nhánh."""
    clip_hits = [BranchHit("cma-1", 0.30, rank=1), BranchHit("cma-2", 0.10, rank=2)]
    text_hits = [BranchHit("cma-3", 0.80, rank=1), BranchHit("cma-4", 0.40, rank=2)]
    result = fuse(clip_hits, text_hits, qtype="GENERAL")
    by_id = {item.artwork_id: item for item in result}
    # Nhánh CLIP: cma-1 -> 1.0, cma-2 -> 0.0
    assert by_id["cma-1"].s_clip_norm == pytest.approx(1.0)
    assert by_id["cma-2"].s_clip_norm == pytest.approx(0.0)
    # Nhánh text: cma-3 -> 1.0, cma-4 -> 0.0
    assert by_id["cma-3"].s_text_norm == pytest.approx(1.0)
    assert by_id["cma-4"].s_text_norm == pytest.approx(0.0)


def test_fuse_missing_branch_scores_zero() -> None:
    """Tác phẩm vắng mặt ở một nhánh -> 0 ở nhánh đó."""
    clip_hits = [BranchHit("cma-1", 0.30, rank=1)]
    text_hits = [BranchHit("cma-2", 0.80, rank=1)]
    result = fuse(clip_hits, text_hits, qtype="GENERAL")
    by_id = {item.artwork_id: item for item in result}
    assert by_id["cma-1"].s_text_norm == pytest.approx(0.0)
    assert by_id["cma-2"].s_clip_norm == pytest.approx(0.0)
    assert by_id["cma-1"].s_text_raw is None
    assert by_id["cma-2"].s_clip_raw is None


def test_fuse_keeps_raw_scores() -> None:
    """Điểm raw phải được giữ lại cho gate abstention (5.3)."""
    clip_hits = [BranchHit("cma-1", 0.31, rank=1)]
    text_hits = [BranchHit("cma-1", 0.72, rank=1)]
    result = fuse(clip_hits, text_hits, qtype="GENERAL")
    assert result[0].s_clip_raw == pytest.approx(0.31)
    assert result[0].s_text_raw == pytest.approx(0.72)


def test_fuse_applies_qtype_weights() -> None:
    """Trọng số theo QType quyết định thứ tự."""
    clip_hits = [BranchHit("cma-clip", 0.90, rank=1)]
    text_hits = [BranchHit("cma-text", 0.90, rank=1)]
    weights = {"VISUAL": [0.6, 0.4], "default_meta": [0.2, 0.8]}

    visual = fuse(clip_hits, text_hits, qtype="VISUAL", weights=weights)
    assert visual[0].artwork_id == "cma-clip"
    assert visual[0].s_fused == pytest.approx(0.6)

    artist = fuse(clip_hits, text_hits, qtype="ARTIST", weights=weights)
    assert artist[0].artwork_id == "cma-text"
    assert artist[0].s_fused == pytest.approx(0.8)


def test_fuse_title_boost_applies_only_to_matched_artwork() -> None:
    clip_hits = [BranchHit("cma-1", 0.50, rank=1), BranchHit("cma-2", 0.50, rank=2)]
    result = fuse(
        clip_hits,
        [],
        qtype="GENERAL",
        title_boost=0.15,
        title_artwork_id="cma-2",
    )
    by_id = {item.artwork_id: item for item in result}
    assert by_id["cma-2"].title_boost == pytest.approx(0.15)
    assert by_id["cma-1"].title_boost == pytest.approx(0.0)
    assert by_id["cma-2"].s_fused > by_id["cma-1"].s_fused


def test_fuse_title_boost_without_match_changes_nothing() -> None:
    clip_hits = [BranchHit("cma-1", 0.50, rank=1)]
    result = fuse(
        clip_hits, [], qtype="GENERAL", title_boost=0.15, title_artwork_id="cma-9"
    )
    assert result[0].title_boost == pytest.approx(0.0)
    # Nhánh CLIP chỉ có 1 kết quả -> n(s_clip) = 1.0, trọng số GENERAL = 0.5.
    assert result[0].s_fused == pytest.approx(0.5)


def test_fuse_rrf_uses_ranks_not_scores() -> None:
    """RRF chỉ dựa trên thứ hạng, không dùng điểm."""
    clip_hits = [BranchHit("cma-1", 0.10, rank=1)]
    text_hits = [BranchHit("cma-1", 0.99, rank=1)]
    result = fuse(clip_hits, text_hits, qtype="GENERAL", method="rrf")
    assert result[0].s_fused == pytest.approx(2.0 / (DEFAULT_RRF_K + 1))


def test_fuse_rrf_single_branch_ranks() -> None:
    clip_hits = [BranchHit("cma-1", 0.10, rank=1)]
    result = fuse(clip_hits, [], qtype="GENERAL", method="rrf")
    assert result[0].s_fused == pytest.approx(1.0 / (DEFAULT_RRF_K + 1))


def test_fuse_rejects_unknown_method() -> None:
    with pytest.raises(FuseError):
        fuse([], [], qtype="GENERAL", method="bogus")


def test_fuse_sorts_descending_by_score() -> None:
    clip_hits = [
        BranchHit("cma-low", 0.10, rank=1),
        BranchHit("cma-high", 0.90, rank=2),
    ]
    result = fuse(clip_hits, [], qtype="GENERAL")
    assert result[0].artwork_id == "cma-high"


def test_fuse_single_hit_branch_normalizes_to_one() -> None:
    """Nhánh chỉ có 1 kết quả -> điểm chuẩn hóa = 1.0 (không chia cho 0)."""
    clip_hits = [BranchHit("cma-1", 0.42, rank=1)]
    result = fuse(clip_hits, [], qtype="GENERAL")
    assert result[0].s_clip_norm == pytest.approx(1.0)
    assert result[0].s_fused == pytest.approx(0.5)


def test_fuse_keeps_chunk_id_from_text_branch() -> None:
    clip_hits = [BranchHit("cma-1", 0.30, rank=1)]
    text_hits = [BranchHit("cma-1", 0.70, rank=1, chunk_id="chunk-42")]
    result = fuse(clip_hits, text_hits, qtype="GENERAL")
    assert result[0].chunk_id == "chunk-42"


def test_fuse_duplicate_artwork_keeps_best_score() -> None:
    """Trùng artwork_id trong một nhánh -> giữ điểm tốt nhất, rank nhỏ nhất."""
    clip_hits = [
        BranchHit("cma-1", 0.20, rank=1),
        BranchHit("cma-1", 0.80, rank=3),
    ]
    result = fuse(clip_hits, [], qtype="GENERAL")
    assert len(result) == 1
    assert result[0].s_clip_raw == pytest.approx(0.80)
    assert result[0].rank_clip == 1


def test_fuse_assigns_rank_when_missing() -> None:
    """Hit không có rank -> gán theo thứ tự trong danh sách."""
    clip_hits = [BranchHit("cma-1", 0.30), BranchHit("cma-2", 0.20)]
    result = fuse(clip_hits, [], qtype="GENERAL")
    by_id = {item.artwork_id: item for item in result}
    assert by_id["cma-1"].rank_clip == 1
    assert by_id["cma-2"].rank_clip == 2


def test_fuse_tie_break_is_deterministic() -> None:
    """Điểm bằng nhau -> xếp theo artwork_id tăng dần (kết quả ổn định)."""
    clip_hits = [BranchHit("cma-b", 0.50, rank=1), BranchHit("cma-a", 0.50, rank=2)]
    result = fuse(clip_hits, [], qtype="GENERAL")
    assert [item.artwork_id for item in result] == ["cma-a", "cma-b"]


def test_fuse_empty_branch_is_allowed() -> None:
    """Chỉ có một nhánh vẫn chạy được (ví dụ chỉ có ảnh upload)."""
    result = fuse([], [BranchHit("cma-1", 0.60, rank=1)], qtype="IDENTIFY")
    assert len(result) == 1
    assert result[0].s_text_raw == pytest.approx(0.60)


# ---------------------------------------------------------------------------
# Fuse dua tren config
# ---------------------------------------------------------------------------


def test_fuse_from_config_uses_config_weights() -> None:
    cfg = load_config()
    clip_hits = [BranchHit("cma-clip", 0.90, rank=1)]
    text_hits = [BranchHit("cma-text", 0.90, rank=1)]
    result = fuse_from_config(cfg, clip_hits, text_hits, qtype="VISUAL")
    assert result[0].artwork_id == "cma-clip"
    assert result[0].s_fused == pytest.approx(0.6)


def test_fuse_from_config_applies_title_boost() -> None:
    cfg = load_config()
    clip_hits = [BranchHit("cma-1", 0.50, rank=1), BranchHit("cma-2", 0.50, rank=2)]
    result = fuse_from_config(cfg, clip_hits, [], qtype="GENERAL", title_artwork_id="cma-2")
    by_id = {item.artwork_id: item for item in result}
    assert by_id["cma-2"].title_boost == pytest.approx(
        float(cfg.get("query.title_boost"))
    )


def test_fuse_from_config_respects_rrf_method() -> None:
    cfg = load_config(overrides=["retrieval.fuse=rrf"])
    clip_hits = [BranchHit("cma-1", 0.10, rank=1)]
    text_hits = [BranchHit("cma-1", 0.99, rank=1)]
    result = fuse_from_config(cfg, clip_hits, text_hits, qtype="GENERAL")
    assert result[0].s_fused == pytest.approx(2.0 / (DEFAULT_RRF_K + 1))
