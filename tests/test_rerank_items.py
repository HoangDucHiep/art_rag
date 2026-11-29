# -*- coding: utf-8 -*-
"""Test tích hợp cho `rerank_items` (T4.4).

Các test này mock model (BLIP-ITM) và registry nên **không cần GPU**.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from artrag.config import Config
from artrag.pipeline.rerank import RerankResult, rerank_items


def _dummy_config(tmp_path: Path) -> Config:
    """Config trỏ vào thư mục tạm, có đủ khoá rerank."""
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
                "branch_weights": {"GENERAL": [0.5, 0.5], "default_meta": [0.2, 0.8]},
            },
            "rerank": {"mode": "always", "w_clip": 0.5, "w_blip": 0.5},
            "index": {"blip_itm_model": "blip_itm"},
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
            "image_path": ["images/cma-1.jpg", "images/cma-2.jpg"],
        }
    )
    frame.to_parquet(data_dir / "kb" / "artworks.parquet", index=False)


def _write_images(tmp_path: Path) -> None:
    """Tạo ảnh JPEG thật cho từng tác phẩm (PIL cần đọc được file)."""
    from PIL import Image

    for artwork_id in ("cma-1", "cma-2"):
        Image.new("RGB", (2, 2), color=(10, 20, 30)).save(
            tmp_path / f"{artwork_id}.jpg", format="JPEG"
        )


class _Item:
    """Ứng viên tối giản (giống `RetrievedItem`)."""

    def __init__(self, artwork_id: str, s_fused: float) -> None:
        """Khởi tạo ứng viên."""
        self.artwork_id = artwork_id
        self.s_fused = s_fused


def _fake_registry() -> Any:
    """Registry giả trả về handle rỗng."""

    class _Handle:
        device = "cpu"

    return type("R", (), {"get": lambda self, name: _Handle()})()


def _image_paths(tmp_path: Path):
    """Patch `_image_path_for` trả về ảnh JPEG thật trong `tmp_path`."""

    def fake(cfg, artwork_id: str) -> Path:
        """Trả về đường dẫn ảnh của tác phẩm."""
        return tmp_path / f"{artwork_id}.jpg"

    return patch("artrag.pipeline.rerank._image_path_for", side_effect=fake)


# ---------------------------------------------------------------------------
# Degrade theo §5.4
# ---------------------------------------------------------------------------


def test_rerank_items_degrades_when_model_fails(tmp_path: Path) -> None:
    """§5.4: lỗi/hết VRAM -> bỏ qua rerank, dùng `s_fused`, ghi `degraded`."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    items = [_Item("cma-1", 0.80), _Item("cma-2", 0.40)]

    with patch(
        "artrag.registry.create_registry",
        side_effect=RuntimeError("het VRAM khi load model"),
    ):
        result = rerank_items(
            cfg, items, clip_text="a painting", qtype="VISUAL", mode="always"
        )

    assert result.skipped is True
    assert result.trace.get("degraded") is True
    assert "het VRAM" in result.reason
    # Điểm cuối cùng = điểm fused (không rerank).
    assert [item.s_final for item in result.items] == pytest.approx([0.80, 0.40])
    assert all(item.s_itm is None for item in result.items)


def test_rerank_items_degrades_when_itm_score_fails(tmp_path: Path) -> None:
    """Lỗi trong chính bước tính ITM cũng phải degrade, không làm sập pipeline."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    _write_images(tmp_path)
    items = [_Item("cma-1", 0.80)]

    with patch("artrag.registry.create_registry", return_value=_fake_registry()):
        with patch(
            "artrag.models.inference.itm_scores",
            side_effect=RuntimeError("CUDA out of memory"),
        ):
            with _image_paths(tmp_path):
                result = rerank_items(
                    cfg, items, clip_text="a painting", qtype="VISUAL", mode="always"
                )

    assert result.skipped is True
    assert result.trace.get("degraded") is True
    assert "CUDA out of memory" in result.reason
    assert result.items[0].s_final == pytest.approx(0.80)


# ---------------------------------------------------------------------------
# Trọng số rerank (bắt được mutant đảo w_clip/w_blip)
# ---------------------------------------------------------------------------


def test_rerank_items_uses_configured_weights(tmp_path: Path) -> None:
    """`s_final` phải dùng đúng `w_clip`/`w_blip` từ config."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    _write_images(tmp_path)
    items = [_Item("cma-1", 1.0), _Item("cma-2", 0.0)]

    # ITM đảo ngược thứ tự so với fused (theo thứ tự ứng viên).
    itm_values = [0.0, 1.0]
    calls = {"n": 0}

    def fake_itm(handle, images, text) -> list[float]:
        """Trả về điểm ITM cho cả batch, theo thứ tự ứng viên."""
        batch = itm_values[calls["n"] : calls["n"] + len(images)]
        calls["n"] += len(images)
        return list(batch)

    with patch("artrag.registry.create_registry", return_value=_fake_registry()):
        with patch("artrag.models.inference.itm_scores", side_effect=fake_itm):
            with _image_paths(tmp_path):
                result = rerank_items(
                    cfg,
                    items,
                    clip_text="a painting",
                    qtype="VISUAL",
                    mode="always",
                    w_clip=0.0,
                    w_blip=1.0,
                )

    assert result.skipped is False
    by_id = {item.artwork_id: item for item in result.items}
    # Với w_blip=1.0, ứng viên có ITM cao hơn phải thắng.
    assert by_id["cma-2"].s_final > by_id["cma-1"].s_final
    assert result.items[0].artwork_id == "cma-2"


def test_rerank_items_clip_only_weight_ignores_itm(tmp_path: Path) -> None:
    """Với `w_clip=1.0, w_blip=0.0`, thứ tự phải theo điểm fused."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    _write_images(tmp_path)
    items = [_Item("cma-1", 1.0), _Item("cma-2", 0.0)]

    itm_values = [0.0, 1.0]
    calls = {"n": 0}

    def fake_itm(handle, images, text) -> list[float]:
        """Trả về điểm ITM cho cả batch, theo thứ tự ứng viên."""
        batch = itm_values[calls["n"] : calls["n"] + len(images)]
        calls["n"] += len(images)
        return list(batch)

    with patch("artrag.registry.create_registry", return_value=_fake_registry()):
        with patch("artrag.models.inference.itm_scores", side_effect=fake_itm):
            with _image_paths(tmp_path):
                result = rerank_items(
                    cfg,
                    items,
                    clip_text="a painting",
                    qtype="VISUAL",
                    mode="always",
                    w_clip=1.0,
                    w_blip=0.0,
                )

    assert result.skipped is False
    assert result.items[0].artwork_id == "cma-1"


# ---------------------------------------------------------------------------
# Các trường hợp bỏ qua
# ---------------------------------------------------------------------------


def test_rerank_items_skipped_for_metadata_qtype(tmp_path: Path) -> None:
    """`visual_only` + QType metadata -> không rerank, giữ nguyên `s_fused`."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    items = [_Item("cma-1", 0.80), _Item("cma-2", 0.40)]

    with patch(
        "artrag.registry.create_registry",
        side_effect=AssertionError("không được nạp model khi bỏ qua rerank"),
    ):
        result = rerank_items(
            cfg, items, clip_text="câu hỏi", qtype="ARTIST", mode="visual_only"
        )

    assert result.skipped is True
    assert [item.s_final for item in result.items] == pytest.approx([0.80, 0.40])


def test_rerank_items_empty_candidates(tmp_path: Path) -> None:
    """Không có ứng viên -> kết quả rỗng, không ném lỗi."""
    cfg = _dummy_config(tmp_path)
    _write_kb(tmp_path)
    result = rerank_items(cfg, [], clip_text="a painting", qtype="VISUAL", mode="always")
    assert result.items == []
    assert result.skipped is True


def test_rerank_result_to_dict_is_json_safe() -> None:
    """`RerankResult.to_dict()` phải serialize được."""
    payload = RerankResult().to_dict()
    assert payload["items"] == []
    assert payload["skipped"] is False
