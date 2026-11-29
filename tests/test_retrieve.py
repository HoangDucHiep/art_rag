# -*- coding: utf-8 -*-
"""Test cho retriever lai (T4.3, SYSTEM_DESIGN 5.3).

Tất cả test đều chạy **không cần GPU/model**: các nhánh CLIP/BGE-M3 được
mock, phần cần kiểm là gom chunk + lan truyền bio + fuse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from artrag.config import Config
from artrag.pipeline.retrieve import (
    BIO_FIELD,
    RetrievedItem,
    artist_of_artwork,
    group_text_hits,
    retrieve,
)


# ---------------------------------------------------------------------------
# Tiện ích test
# ---------------------------------------------------------------------------


def _dummy_config(tmp_path: Path) -> Config:
    """Config trỏ vào thư mục tạm, có đủ khoá retrieval."""
    data_dir = tmp_path / "data"
    (data_dir / "kb").mkdir(parents=True, exist_ok=True)
    return Config(
        {
            "paths": {
                "data_dir": str(data_dir),
                "results_dir": str(tmp_path / "results"),
            },
            "retrieval": {
                "n_clip": 50,
                "n_text": 100,
                "top_n": 20,
                "fuse": "minmax",
                "bio_propagation": 0.8,
                "branch_weights": {
                    "VISUAL": [0.6, 0.4],
                    "IDENTIFY": [0.8, 0.2],
                    "GENERAL": [0.5, 0.5],
                    "default_meta": [0.2, 0.8],
                },
            },
            "query": {"title_boost": 0.15, "enable_title_boost": True},
        }
    )


def _write_kb(tmp_path: Path) -> None:
    """Viết `artworks.parquet` tối giản."""
    data_dir = tmp_path / "data"
    frame = pd.DataFrame(
        {
            "artwork_id": ["cma-1", "cma-2"],
            "artist_id": ["artist-1", "artist-2"],
            "title": ["Bức tranh một", "Bức tranh hai"],
            "artist_name": ["Họa sĩ một", "Họa sĩ hai"],
        }
    )
    frame.to_parquet(data_dir / "kb" / "artworks.parquet", index=False)


def _chunk_hit(
    chunk_id: str,
    artwork_id: str,
    score: float,
    field: str = "description",
    artist_id: str = "",
    rank: int = 1,
) -> dict[str, Any]:
    """Tạo một kết quả chunk giả."""
    return {
        "rank": rank,
        "chunk_id": chunk_id,
        "artwork_id": artwork_id,
        "artist_id": artist_id,
        "field": field,
        "score": score,
        "text": f"van ban cua {chunk_id}",
    }


def _mock_branches(clip: list[dict[str, Any]], text: list[dict[str, Any]]):
    """Patch hai nhanh trai cuu trong module `retrieve`."""
    return (
        patch("artrag.pipeline.retrieve.search_clip", side_effect=lambda *a, **k: clip),
        patch("artrag.pipeline.retrieve.search_text", side_effect=lambda *a, **k: text),
    )


# ---------------------------------------------------------------------------
# Gom chunk ve cap tac pham
# ---------------------------------------------------------------------------


def test_group_text_hits_takes_max_score_per_artwork() -> None:
    """Nhiều chunk cùng một tác phẩm -> lấy điểm MAX."""
    hits = [
        _chunk_hit("c1", "cma-1", 0.40, rank=1),
        _chunk_hit("c2", "cma-1", 0.72, rank=2),
        _chunk_hit("c3", "cma-1", 0.55, rank=3),
    ]
    grouped, chunk_info, bio = group_text_hits(hits)
    assert len(grouped) == 1
    assert grouped[0].artwork_id == "cma-1"
    assert grouped[0].score == pytest.approx(0.72)
    assert bio == {}


def test_group_text_hits_keeps_best_chunk_id() -> None:
    hits = [
        _chunk_hit("c1", "cma-1", 0.40, rank=1),
        _chunk_hit("c2", "cma-1", 0.72, rank=2),
    ]
    grouped, chunk_info, _ = group_text_hits(hits)
    assert grouped[0].chunk_id == "c2"
    assert "c1" in chunk_info and "c2" in chunk_info


def test_group_text_hits_keeps_smallest_rank() -> None:
    """Điểm thấp hơn nhưng rank nhỏ hơn -> rank giữ nhỏ nhất."""
    hits = [
        _chunk_hit("c1", "cma-1", 0.72, rank=5),
        _chunk_hit("c2", "cma-1", 0.40, rank=2),
    ]
    grouped, _, _ = group_text_hits(hits)
    assert grouped[0].rank == 2
    assert grouped[0].score == pytest.approx(0.72)


def test_group_text_hits_separates_bio_chunks() -> None:
    """Chunk `artist_bio` không gắn artwork -> tách riêng theo artist."""
    hits = [
        _chunk_hit("b1", "-", 0.90, field=BIO_FIELD, artist_id="artist-1"),
        _chunk_hit("c1", "cma-1", 0.40),
    ]
    grouped, _, bio = group_text_hits(hits)
    assert len(grouped) == 1
    assert grouped[0].artwork_id == "cma-1"
    assert bio == {"artist-1": pytest.approx(0.90)}


def test_group_text_hits_bio_takes_max_per_artist() -> None:
    hits = [
        _chunk_hit("b1", "-", 0.60, field=BIO_FIELD, artist_id="artist-1"),
        _chunk_hit("b2", "-", 0.85, field=BIO_FIELD, artist_id="artist-1"),
    ]
    _, _, bio = group_text_hits(hits)
    assert bio["artist-1"] == pytest.approx(0.85)


def test_group_text_hits_skips_missing_artwork_id() -> None:
    hits = [_chunk_hit("c1", "-", 0.40, field="overview")]
    grouped, _, _ = group_text_hits(hits)
    assert grouped == []


def test_group_text_hits_empty() -> None:
    grouped, chunk_info, bio = group_text_hits([])
    assert grouped == []
    assert chunk_info == {}
    assert bio == {}


# ---------------------------------------------------------------------------
# Bang artist -> artwork
# ---------------------------------------------------------------------------


def test_artist_of_artwork(tmp_path: Path) -> None:
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    mapping = artist_of_artwork(cfg)
    assert mapping["cma-1"] == "artist-1"
    assert mapping["cma-2"] == "artist-2"


def test_artist_of_artwork_missing_kb(tmp_path: Path) -> None:
    cfg = _dummy_config(tmp_path)
    assert artist_of_artwork(cfg) == {}


# ---------------------------------------------------------------------------
# retrieve (mock hai nhanh)
# ---------------------------------------------------------------------------


def test_retrieve_returns_fused_items(tmp_path: Path) -> None:
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [
        {"rank": 1, "artwork_id": "cma-1", "score": 0.31},
        {"rank": 2, "artwork_id": "cma-2", "score": 0.27},
    ]
    text = [_chunk_hit("c1", "cma-2", 0.72)]
    patch_clip, patch_text = _mock_branches(clip, text)
    with patch_clip, patch_text:
        result = retrieve(cfg, "cau hoi", top_n=10, qtype="GENERAL")

    assert len(result.items) == 2
    by_id = {item.artwork_id: item for item in result.items}
    assert by_id["cma-1"].s_clip_raw == pytest.approx(0.31)
    assert by_id["cma-2"].s_text_raw == pytest.approx(0.72)
    assert by_id["cma-1"].title == "Bức tranh một"


def test_retrieve_sorts_by_fused_score(tmp_path: Path) -> None:
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [{"rank": 1, "artwork_id": "cma-1", "score": 0.90}]
    text = [_chunk_hit("c1", "cma-2", 0.90)]
    patch_clip, patch_text = _mock_branches(clip, text)
    with patch_clip, patch_text:
        result = retrieve(cfg, "cau hoi", top_n=10, qtype="GENERAL")
    # GENERAL -> 0.5/0.5: cma-1 có n_clip_norm=1, cma-2 có n_text_norm=1 -> hòa,
    # tie-break theo artwork_id tăng dần.
    assert [item.artwork_id for item in result.items] == ["cma-1", "cma-2"]


def test_retrieve_respects_top_n(tmp_path: Path) -> None:
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [
        {"rank": 1, "artwork_id": "cma-1", "score": 0.90},
        {"rank": 2, "artwork_id": "cma-2", "score": 0.80},
    ]
    patch_clip, patch_text = _mock_branches(clip, [])
    with patch_clip, patch_text:
        result = retrieve(cfg, "cau hoi", top_n=1, qtype="GENERAL")
    assert len(result.items) == 1


def test_retrieve_propagates_bio_score(tmp_path: Path) -> None:
    """Chunk bio của artist-1 phải nâng điểm tác phẩm của artist-1."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [{"rank": 1, "artwork_id": "cma-1", "score": 0.10}]
    text = [
        _chunk_hit("c1", "cma-1", 0.10),
        _chunk_hit("b1", "-", 0.90, field=BIO_FIELD, artist_id="artist-1"),
    ]
    patch_clip, patch_text = _mock_branches(clip, text)
    with patch_clip, patch_text:
        result = retrieve(cfg, "cau hoi", top_n=10, qtype="GENERAL")
    by_id = {item.artwork_id: item for item in result.items}
    # 0.90 * 0.8 = 0.72 > 0.10 -> điểm text của cma-1 thành 0.72
    assert by_id["cma-1"].s_text_raw == pytest.approx(0.72)
    assert by_id["cma-1"].bio_score == pytest.approx(0.72)


def test_retrieve_bio_does_not_leak_to_other_artist(tmp_path: Path) -> None:
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [{"rank": 1, "artwork_id": "cma-2", "score": 0.30}]
    text = [
        _chunk_hit("c1", "cma-2", 0.30),
        _chunk_hit("b1", "-", 0.90, field=BIO_FIELD, artist_id="artist-1"),
    ]
    patch_clip, patch_text = _mock_branches(clip, text)
    with patch_clip, patch_text:
        result = retrieve(cfg, "cau hoi", top_n=10, qtype="GENERAL")
    by_id = {item.artwork_id: item for item in result.items}
    assert by_id["cma-2"].s_text_raw == pytest.approx(0.30)


def test_retrieve_survives_clip_branch_failure(tmp_path: Path) -> None:
    """Nhánh CLIP lỗi -> vẫn trả kết quả từ nhánh B."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    text = [_chunk_hit("c1", "cma-1", 0.72)]
    with (
        patch("artrag.pipeline.retrieve.search_clip", side_effect=RuntimeError("loi CLIP")),
        patch("artrag.pipeline.retrieve.search_text", side_effect=lambda *a, **k: text),
    ):
        result = retrieve(cfg, "cau hoi", top_n=10, qtype="GENERAL")
    assert len(result.items) == 1
    assert result.items[0].artwork_id == "cma-1"
    assert "clip_error" in result.latency


def test_retrieve_survives_text_branch_failure(tmp_path: Path) -> None:
    """Nhánh B lỗi -> vẫn trả kết quả từ nhánh A."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [{"rank": 1, "artwork_id": "cma-1", "score": 0.31}]
    with (
        patch("artrag.pipeline.retrieve.search_clip", side_effect=lambda *a, **k: clip),
        patch("artrag.pipeline.retrieve.search_text", side_effect=RuntimeError("loi BGE")),
    ):
        result = retrieve(cfg, "cau hoi", top_n=10, qtype="GENERAL")
    assert len(result.items) == 1
    assert "text_error" in result.latency


def test_retrieve_qtype_changes_weights(tmp_path: Path) -> None:
    """QType quyết định trọng số -> thứ tự kết quả khác nhau."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [{"rank": 1, "artwork_id": "cma-1", "score": 0.90}]
    text = [_chunk_hit("c1", "cma-2", 0.90)]

    patch_clip, patch_text = _mock_branches(clip, text)
    with patch_clip, patch_text:
        visual = retrieve(cfg, "cau hoi", top_n=10, qtype="VISUAL")
    patch_clip, patch_text = _mock_branches(clip, text)
    with patch_clip, patch_text:
        artist = retrieve(cfg, "cau hoi", top_n=10, qtype="ARTIST")

    assert visual.items[0].artwork_id == "cma-1"
    assert artist.items[0].artwork_id == "cma-2"


def test_retrieve_title_boost_promotes_matched_artwork(tmp_path: Path) -> None:
    """Tác phẩm khớp tiêu đề được cộng `title_boost`."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [
        {"rank": 1, "artwork_id": "cma-1", "score": 0.90},
        {"rank": 2, "artwork_id": "cma-2", "score": 0.80},
    ]
    patch_clip, patch_text = _mock_branches(clip, [])
    with patch_clip, patch_text:
        result = retrieve(
            cfg,
            "cau hoi",
            top_n=10,
            qtype="GENERAL",
            title_artwork_id="cma-2",
        )
    by_id = {item.artwork_id: item for item in result.items}
    assert by_id["cma-2"].title_boost == pytest.approx(0.15)
    assert by_id["cma-1"].title_boost == pytest.approx(0.0)


def test_retrieve_keeps_chunk_metadata(tmp_path: Path) -> None:
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    text = [_chunk_hit("c1", "cma-1", 0.72, field="description")]
    patch_clip, patch_text = _mock_branches([], text)
    with patch_clip, patch_text:
        result = retrieve(cfg, "cau hoi", top_n=10, qtype="GENERAL")
    assert result.items[0].chunk_id == "c1"
    assert result.items[0].chunk_field == "description"


def test_retrieve_trace_records_counts(tmp_path: Path) -> None:
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    clip = [{"rank": 1, "artwork_id": "cma-1", "score": 0.31}]
    text = [_chunk_hit("c1", "cma-1", 0.72)]
    patch_clip, patch_text = _mock_branches(clip, text)
    with patch_clip, patch_text:
        result = retrieve(cfg, "cau hoi", top_n=10, qtype="GENERAL")
    assert result.trace["clip_candidates"] == 1
    assert result.trace["text_candidates"] == 1
    assert result.trace["top_n"] == 10


def test_retrieved_item_to_dict_is_json_safe() -> None:
    item = RetrievedItem(artwork_id="cma-1", title="T", s_fused=0.5)
    payload = item.to_dict()
    assert payload["artwork_id"] == "cma-1"
    assert payload["s_clip_raw"] is None
