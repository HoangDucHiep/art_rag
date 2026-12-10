"""Hàm thuần của bootstrap: trạng thái thành phần và kế hoạch dựng (không cần GPU/mạng)."""

from pathlib import Path

import pandas as pd

from artrag.tools.bootstrap import COMPONENTS, component_status, is_ready, plan_steps


def _make_data(root: Path, n_art: int = 20, n_img: int = 20, with_bio: bool = True) -> None:
    (root / "kb").mkdir(parents=True)
    pd.DataFrame({"artwork_id": [f"cma-{i}" for i in range(n_art)]}).to_parquet(root / "kb" / "artworks.parquet")
    fields = ["overview"] * n_art + (["artist_bio"] if with_bio else [])
    pd.DataFrame({"field": fields}).to_parquet(root / "kb" / "chunks.parquet")
    (root / "images").mkdir()
    for i in range(n_img):
        (root / "images" / f"cma-{i}.jpg").write_bytes(b"x")
    for sub in ("clip", "text"):
        (root / "index" / sub).mkdir(parents=True)
        (root / "index" / sub / "emb.npy").write_bytes(b"x")
    (root / "cache").mkdir()
    (root / "cache" / "captions-abc.parquet").write_bytes(b"x")


def test_empty_dir_has_nothing(tmp_path: Path) -> None:
    status = component_status(tmp_path)
    assert set(status) == set(COMPONENTS)
    assert not any(status.values())
    assert [s.component for s in plan_steps(status, "local")] == [
        "kb", "kb", "kb", "kb", "images", "clip_index", "text_index", "captions",
    ]


def test_full_dir_is_ready_and_plan_empty(tmp_path: Path) -> None:
    _make_data(tmp_path)
    status = component_status(tmp_path)
    assert is_ready(status)
    assert plan_steps(status, "local") == []


def test_kb_without_bio_is_not_ready(tmp_path: Path) -> None:
    _make_data(tmp_path, with_bio=False)
    status = component_status(tmp_path)
    assert not status["kb"]
    assert status["images"]


def test_missing_images_below_coverage(tmp_path: Path) -> None:
    _make_data(tmp_path, n_art=100, n_img=90)
    assert not component_status(tmp_path)["images"]
    _make_data_ok = tmp_path / "ok"
    _make_data(_make_data_ok, n_art=100, n_img=96)
    assert component_status(_make_data_ok)["images"]


def test_plan_resumes_only_missing_parts(tmp_path: Path) -> None:
    _make_data(tmp_path)
    (tmp_path / "index" / "text" / "emb.npy").unlink()
    (tmp_path / "cache" / "captions-abc.parquet").unlink()
    steps = plan_steps(component_status(tmp_path), "colab", limit=5)
    assert [s.component for s in steps] == ["text_index", "captions"]
    assert all(("--limit", "5") == s.args[s.args.index("--limit"):s.args.index("--limit") + 2] for s in steps)
    assert all("colab" in s.args for s in steps)
