# -*- coding: utf-8 -*-
"""Test các hàm hiển thị của notebook nộp bài (không GPU, không model)."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from PIL import Image

from artrag.report import notebook as nb


@pytest.fixture()
def data_dir(tmp_path):
    (tmp_path / "kb").mkdir()
    (tmp_path / "images").mkdir()
    rows = []
    for i in range(3):
        Image.new("RGB", (400, 300), (40 * i, 90, 160)).save(tmp_path / "images" / f"cma-{i}.jpg")
        rows.append(
            {
                "artwork_id": f"cma-{i}", "title": f"Tranh <{i}>", "artist_id": f"a{i % 2}",
                "artist_name": f"Họa sĩ {i}", "creation_date": "c. 1900", "department": f"D{i % 2}",
                "description": "mô tả" if i else None, "provenance_text": "p", "did_you_know": None,
                "exhibitions_text": "", "technique": "oil", "culture": "FR", "current_location": "x",
                "source_url": f"https://example.org/{i}", "image_path": f"images/cma-{i}.jpg",
            }
        )
    pd.DataFrame(rows).to_parquet(tmp_path / "kb" / "artworks.parquet")
    pd.DataFrame({"artist_id": ["a0", "a1"], "bio": ["tiểu sử", None]}).to_parquet(tmp_path / "kb" / "artists.parquet")
    return tmp_path


def _response(abstained=False):
    return {
        "answer": "Do Họa sĩ 0 vẽ. [IMG-01] [IMG-09]", "abstained": abstained,
        "abstain_reason": "LOW_SCORE" if abstained else None,
        "citations": [] if abstained else ["IMG-01"], "detail": "",
        "evidence": [
            {"label": "IMG-01", "artwork_id": "cma-0", "title": "Tranh <0>", "artist": "Họa sĩ 0",
             "scores": {"final": 0.9}, "caption": "c", "vqa": [{"q": "q", "a": "a"}],
             "snippets": [{"text": "đoạn trích"}], "source_url": "u"},
        ],
        "trace": {"steps": [{"name": "retrieve", "ms": 12, "status": "ok", "info": {"k": 3}}], "total_ms": 12},
    }


def test_kb_overview(data_dir):
    table, fig = nb.kb_overview(data_dir)
    assert dict(zip(table["Chỉ số"], table["Giá trị"]))["Số tác phẩm"] == 3
    assert len(fig.axes) == 2


def test_sample_artworks_html(data_dir):
    out = nb.sample_artworks_html(data_dir, n=2, seed=1)
    assert out.count("data:image/jpeg;base64,") == 2
    assert "example.org" in out and "&lt;" in out  # tiêu đề được escape
    assert nb.sample_artworks_html(data_dir, n=10).count("<img") == 3


def test_image_b64_resizes_and_fails_soft(data_dir):
    assert nb.image_b64(data_dir / "images" / "cma-0.jpg", 100).startswith("data:image/jpeg")
    assert nb.image_b64(data_dir / "none.jpg") == ""


def test_response_html(data_dir):
    out = nb.response_html(_response(), data_dir, question="Ai vẽ?")
    for needle in ("Ai vẽ?", "Có dẫn chứng", "[IMG-01]", "data:image", "retrieve", "TỔNG", "đoạn trích"):
        assert needle in out
    assert "Từ chối" in nb.response_html(_response(True), data_dir)
    assert "<script" not in nb.response_html({"answer": "<script>"}, data_dir)


def test_search_compare_html(data_dir):
    row = {"rank": 1, "artwork_id": "cma-0", "title": "T", "artist": "A",
           "image_path": str(data_dir / "images" / "cma-0.jpg"), "scores": {"clip": 0.3, "itm": 0.8, "final": 0.5}}
    res = {"clip": [row], "rerank": [row], "clip_text": "a photo", "warning": "w",
           "latency": {"clip": {"clip": 5}, "rerank": {"blip": 9}}}
    out = nb.search_compare_html(res, "truy vấn")
    assert "CLIP-only" in out and "CLIP + BLIP-ITM" in out and "itm=0.800" in out and "blip=9ms" in out


def test_vqa_and_caption(data_dir):
    out = nb.vqa_html(data_dir / "images" / "cma-0.jpg", {"caption": "một bức tranh"},
                      [{"q": "màu gì?", "a": "xanh", "conf": 0.9, "ms": 3}])
    assert "một bức tranh" in out and "xanh" in out
    df = nb.caption_compare_table([{"caption": "x", "ms": 1}, {"caption": "y", "ms": 2}], ["greedy", "beam 5"])
    assert list(df["Decoding"]) == ["greedy", "beam 5"]


def test_results_helpers(tmp_path):
    (tmp_path / "tables").mkdir()
    (tmp_path / "figures").mkdir()
    (tmp_path / "base").mkdir()
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "tables" / "T1_x.csv", index=False)
    (tmp_path / "tables" / "bad.csv").write_text("", encoding="utf-8")
    (tmp_path / "figures" / "f.png").write_bytes(b"x")
    assert list(nb.results_tables(tmp_path)) == ["T1_x"]
    assert [p.name for p in nb.show_figures(tmp_path)] == ["f.png"]
    labels = ["OK"] * 4 + ["RETRIEVAL_MISS"] * 4
    pd.DataFrame({"qid": [f"q{i}" for i in range(8)], "primary_label": labels, "answer": "a"}).to_csv(
        tmp_path / "base" / "error_analysis.csv", index=False)
    df = nb.error_examples(tmp_path, "base", 2, 3)
    assert list(df["primary_label"]) == ["OK", "OK"] + ["RETRIEVAL_MISS"] * 3
    assert nb.error_examples(tmp_path, "nope").empty
    (tmp_path / "base" / "predictions_qa.jsonl").write_text(
        json.dumps({"qid": "q1", "response": {"answer": "z"}}) + "\n", encoding="utf-8")
    assert nb.prediction_response(tmp_path, "base", "q1") == {"answer": "z"}
    assert nb.prediction_response(tmp_path, "base", "q9") is None


def test_demo_questions_and_section(capsys):
    qs = nb.default_demo_questions()
    assert len(qs) == 5 and all(q["question"] and q["kind"] for q in qs)
    with nb.section("thử"):
        raise ValueError("hỏng")
    assert "thử" in capsys.readouterr().out


def test_demo_image_path(data_dir, tmp_path):
    assert nb.demo_image_path(data_dir).endswith("cma-0.jpg")
    assert nb.demo_image_path(tmp_path / "empty") is None


def test_free_models_unloads_all_handles():
    from types import SimpleNamespace

    from artrag.report.notebook import free_models

    unloaded: list[str] = []
    registry = SimpleNamespace(
        _handles={"clip": object(), "qwen3b": object()},
        unload=lambda name: unloaded.append(name) or True,
    )
    assert free_models(SimpleNamespace(registry=registry)) == 2
    assert sorted(unloaded) == ["clip", "qwen3b"]
