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


def _write_tiny_jpeg(path: Path) -> None:
    """Ghi một ảnh JPEG 2x2 tối giản (PIL có sẵn trong môi trường)."""
    from PIL import Image

    Image.new("RGB", (2, 2), color=(120, 30, 200)).save(path, format="JPEG")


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


# ---------------------------------------------------------------------------
# Ràng buộc đúng của §5.3: nhánh A dùng `clip_text`, nhánh B dùng câu hỏi gốc,
# nhánh A' thay A khi có ảnh upload.
# ---------------------------------------------------------------------------


def test_clip_branch_receives_clip_text_not_raw_query(tmp_path: Path) -> None:
    """§5.3: nhánh A embed `clip_text` (tiếng Anh qua template T1), không phải
    câu hỏi tiếng Việt thô."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    seen: dict[str, Any] = {}

    def fake_search_clip(_cfg, clip_text, top_k, image_path=None, raw_text=None):
        seen["clip_text"] = clip_text
        seen["top_k"] = top_k
        seen["image_path"] = image_path
        return []

    with patch("artrag.pipeline.retrieve.search_clip", side_effect=fake_search_clip):
        with patch("artrag.pipeline.retrieve.search_text", side_effect=lambda *a, **k: []):
            retrieve(cfg, "Ai vẽ bức tranh hai anh em?", top_n=5)

    assert seen["clip_text"], "nhánh A phải nhận clip_text khác rỗng"
    assert seen["clip_text"] != "Ai vẽ bức tranh hai anh em?"


def test_text_branch_receives_raw_query(tmp_path: Path) -> None:
    """§5.3: nhánh B embed **câu hỏi gốc** (BGE-M3 đa ngôn ngữ, không dịch)."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    seen: dict[str, Any] = {}

    def fake_search_text(_cfg, query, top_k, variants=False):
        seen["query"] = query
        seen["top_k"] = top_k
        return []

    with patch("artrag.pipeline.retrieve.search_clip", side_effect=lambda *a, **k: []):
        with patch("artrag.pipeline.retrieve.search_text", side_effect=fake_search_text):
            retrieve(cfg, "Ai vẽ bức tranh hai anh em?", top_n=5)

    assert seen["query"] == "Ai vẽ bức tranh hai anh em?"


def test_upload_image_is_forwarded_to_clip_branch(tmp_path: Path) -> None:
    """§5.3: khi có ảnh upload, nhánh A' (image->image) thay thế nhánh A."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    seen: dict[str, Any] = {}

    def fake_search_clip(_cfg, clip_text, top_k, image_path=None, raw_text=None):
        seen["image_path"] = image_path
        return []

    image = tmp_path / "upload.jpg"
    image.write_bytes(b"fake")

    with patch("artrag.pipeline.retrieve.search_clip", side_effect=fake_search_clip):
        with patch("artrag.pipeline.retrieve.search_text", side_effect=lambda *a, **k: []):
            retrieve(cfg, "trong này có gì?", top_n=5, image_path=str(image))

    assert seen["image_path"] == str(image)


def test_clip_branch_uses_embed_image_when_image_given(tmp_path: Path) -> None:
    """`search_clip` phải dùng `embed_image` (A') khi có ảnh, `embed_text` khi không."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)

    calls: list[str] = []

    def fake_embed_text(handle, text):
        calls.append("text")
        import numpy as np

        return np.zeros((1, 512), dtype="float32")

    def fake_embed_image(handle, image):
        calls.append("image")
        import numpy as np

        return np.zeros((1, 512), dtype="float32")

    class _Handle:
        device = "cpu"

    class _Index:
        def search(self, query, k):
            return []

    from artrag.pipeline import retrieve as retrieve_module

    image = tmp_path / "x.jpg"
    _write_tiny_jpeg(image)

    with patch("artrag.models.inference.embed_text", side_effect=fake_embed_text):
        with patch("artrag.models.inference.embed_image", side_effect=fake_embed_image):
            with patch(
                "artrag.index.vector_index.VectorIndex.load",
                return_value=_Index(),
            ):
                with patch(
                    "artrag.registry.create_registry",
                    return_value=type("R", (), {"get": lambda self, name: _Handle()})(),
                ):
                    # Nhánh A' (có ảnh) -> phải gọi embed_image.
                    retrieve_module.search_clip(
                        cfg, "a painting", top_k=3, image_path=str(image)
                    )
    assert calls == ["image"]


def test_clip_branch_uses_embed_text_when_no_image(tmp_path: Path) -> None:
    """Không có ảnh -> nhánh A dùng `embed_text` với văn bản qua template T1."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)

    calls: list[str] = []

    def fake_embed_text(handle, text):
        calls.append("text")
        import numpy as np

        return np.zeros((1, 512), dtype="float32")

    def fake_embed_image(handle, image):
        calls.append("image")
        import numpy as np

        return np.zeros((1, 512), dtype="float32")

    class _Handle:
        device = "cpu"

    class _Index:
        def search(self, query, k):
            return []

    from artrag.pipeline import retrieve as retrieve_module

    with patch("artrag.models.inference.embed_text", side_effect=fake_embed_text):
        with patch("artrag.models.inference.embed_image", side_effect=fake_embed_image):
            with patch(
                "artrag.index.vector_index.VectorIndex.load",
                return_value=_Index(),
            ):
                with patch(
                    "artrag.registry.create_registry",
                    return_value=type("R", (), {"get": lambda self, name: _Handle()})(),
                ):
                    retrieve_module.search_clip(cfg, "a painting", top_k=3)
    assert calls == ["text"]


def test_propagate_bio_default_factor_is_zero_point_eight() -> None:
    """§5.3: hệ số lan truyền bio mặc định là 0.8."""
    from artrag.pipeline.fuse import BranchHit, propagate_bio

    hits = [BranchHit(artwork_id="cma-1", score=0.20, rank=1)]
    out = propagate_bio(
        hits,
        {"artist-1": 0.50},
        {"cma-1": "artist-1"},
    )
    assert out[0].score == pytest.approx(0.50 * 0.8)


def test_use_multilingual_clip_flag() -> None:
    from artrag.pipeline.retrieve import use_multilingual_clip

    class _Cfg(dict):
        def get(self, key, default=None):  # noqa: ANN001
            return super().get(key, default)

    assert not use_multilingual_clip(_Cfg(), "hai người chèo thuyền")
    multi = _Cfg({"query.clip_text_encoder": "multilingual"})
    assert use_multilingual_clip(multi, "hai người chèo thuyền")
    assert not use_multilingual_clip(multi, "  ")
    assert not use_multilingual_clip(multi, None)


def test_use_description_weights_rules():
    from artrag.config import load_config
    from artrag.pipeline.retrieve import use_description_weights

    cfg = load_config(overrides=["retrieval.describe_fallback.enabled=true"])
    long_q = "Ai vẽ bức tranh một thiên thần nhỏ kéo vị thần chân dê trong rừng rậm xanh mướt về phía nữ thần?"
    assert use_description_weights(cfg, "ARTIST", long_q, None, False)
    assert not use_description_weights(cfg, "ARTIST", long_q, "Some Title", False)  # có tên tranh
    assert not use_description_weights(cfg, "ARTIST", "Ai vẽ bức Mona Lisa?", None, False)  # ngắn
    assert not use_description_weights(cfg, "VISUAL", long_q, None, False)  # QType đã là mô tả
    assert not use_description_weights(cfg, "ARTIST", long_q, None, True)  # có ảnh upload
    assert not use_description_weights(load_config(), "ARTIST", long_q, None, False)  # mặc định tắt
