# -*- coding: utf-8 -*-
"""Kiểm thử thuần cho `artrag.app.render` (T7.1) — không GPU, không gradio."""

from __future__ import annotations

from artrag.app import render

EVIDENCE = [
    {"label": "IMG-01", "artwork_id": "cma-1", "title": "Mount X", "artist": "Cezanne",
     "scores": {"final": 0.8123, "fused": 0.5}, "caption": "a mountain",
     "vqa": [{"q": "màu?", "a": "xanh", "conf": 0.9}],
     "snippets": [{"text": "word " * 100}], "source_url": "http://x/1", "image_path": ""},
    {"label": "IMG-02", "artwork_id": "cma-2", "title": "", "artist": "", "scores": {},
     "source_url": "", "image_path": ""},
]


def test_answer_valid_badge_and_unknown_plain():
    html = render.render_answer_html("Ai vẽ? Cezanne [IMG-01] và [IMG-9].", EVIDENCE)
    assert '<span class="cite"' in html and ">[IMG-01]</span>" in html
    assert "[IMG-9]" in html and ">[IMG-09]</span>" not in html


def test_answer_normalizes_variant_label():
    assert ">[IMG-01]</span>" in render.render_answer_html("x [img 1]", EVIDENCE)


def test_answer_escapes_html():
    html = render.render_answer_html("<script>alert(1)</script> [IMG-01]", EVIDENCE)
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_answer_empty_evidence_and_text():
    assert 'class="cite"' not in render.render_answer_html("a [IMG-01]", [])
    assert render.render_answer_html("", []).startswith("<div")


def test_badge_color_stable():
    assert render.badge_color("IMG-01") == render.badge_color("IMG-01")
    assert render.badge_color("IMG-01") != render.badge_color("IMG-02")


def test_status_ok_and_abstain():
    assert render.status_badge({"abstained": False, "citations": ["IMG-01"]}) == "✅ Có dẫn chứng (1 citation)"
    for code in ["LOW_SCORE", "AMBIGUOUS", "MISSING_FIELD", "LLM_DECLINED", "NO_VALID_CITATION", "ERROR"]:
        text = render.status_badge({"abstained": True, "abstain_reason": code})
        assert text.startswith("⛔ Từ chối — ") and code not in text
    assert "ZZZ" in render.status_badge({"abstained": True, "abstain_reason": "ZZZ"})
    assert "chi tiết" in render.status_badge({"abstained": True, "abstain_reason": "ERROR", "detail": "chi tiết"})
    assert "không rõ" in render.status_badge({"abstained": True})


def test_gallery_items_marks_cited_and_skips_missing():
    resolver = lambda item: "/img/1.jpg" if item["label"] == "IMG-01" else None  # noqa: E731
    items = render.gallery_items(EVIDENCE, resolver, ["IMG-01"])
    assert items == [("/img/1.jpg", "★ [IMG-01] Mount X — Cezanne (0.812)")]
    assert render.gallery_items([], resolver) == []
    plain = render.gallery_items(EVIDENCE, lambda i: "p", [])
    assert plain[1][1] == "[IMG-02] ? — ? (-)"


def test_image_resolver(tmp_path):
    (tmp_path / "cma-1.jpg").write_bytes(b"x")
    r = render.make_image_resolver(tmp_path)
    assert r({"artwork_id": "cma-1"}) == str(tmp_path / "cma-1.jpg")
    assert r({"artwork_id": "cma-2"}) is None
    direct = tmp_path / "d.jpg"
    direct.write_bytes(b"x")
    assert r({"artwork_id": "zz", "image_path": str(direct)}) == str(direct)


def test_evidence_rows_trim_and_empty():
    rows = render.evidence_rows(EVIDENCE)
    assert len(rows) == 2 and len(rows[0]) == len(render.EVIDENCE_HEADERS)
    assert rows[0][4] == "0.812" and "màu? → xanh" in rows[0][6]
    assert len(rows[0][7]) <= 160 and rows[0][7].endswith("…")
    assert render.evidence_rows([]) == []


def test_trace_rows():
    trace = {"steps": [{"name": "retrieve", "ms": 12, "status": "ok", "info": {"n": 3}}], "total_ms": 20}
    rows = render.trace_step_rows(trace)
    assert rows[0] == ["retrieve", 12, "ok", "n=3"] and rows[-1][0] == "TỔNG"
    assert render.trace_step_rows({}) == []


def test_history_label():
    assert render.history_label("a  b", {"abstained": False}).startswith("✅ a b")
    assert render.history_label("q", {"abstained": True}).startswith("⛔")
    assert len(render.history_label("x" * 200, {})) < 70
    assert "chỉ ảnh" in render.history_label("", {})


def test_build_overrides():
    presets = {"p": (0.7, 0.3)}
    k, ov = render.build_overrides(9, 30, "p", "groq", False, True, presets)
    assert k == 5
    assert ov == {
        "retrieval": {"top_n": 30}, "evidence": {"vqa": False}, "abstain": {"enabled": True},
        "rerank": {"w_clip": 0.7, "w_blip": 0.3}, "llm": {"backend": "groq"},
    }
    k, ov = render.build_overrides(0, 10, "none", None, True, False, presets)
    assert k == 1 and "rerank" not in ov and "llm" not in ov


def test_nan_artist_and_title_rendered_as_placeholder(tmp_path):
    img = tmp_path / "cma-9.jpg"
    img.write_bytes(b"x")
    item = {"label": "IMG-01", "artwork_id": "cma-9", "title": float("nan"), "artist": "nan",
            "image_path": str(img), "scores": {"final": 0.5}}
    caption = render.gallery_items([item])[0][1]
    assert "nan" not in caption and "? — ?" in caption
    row = render.evidence_rows([item])[0]
    assert row[2] == "" and row[3] == ""


# --- T7.2 -------------------------------------------------------------------


def test_search_gallery_items():
    rows = [
        {"rank": 1, "title": "A", "artist": "B", "image_path": "/a.jpg", "scores": {"clip": 0.3}},
        {"rank": 2, "title": None, "artist": float("nan"), "image_path": "/b.jpg",
         "scores": {"clip": 0.2, "itm": 0.9, "final": 0.8}},
        {"rank": 3, "title": "C", "image_path": "", "scores": {}},
    ]
    items = render.search_gallery_items(rows)
    assert items[0] == ("/a.jpg", "#1 A — B (0.300)")
    assert items[1][1] == "#2 ? — ? (0.800 · clip 0.200 · itm 0.900)"
    assert len(items) == 2 and render.search_gallery_items([]) == []


def test_latency_text():
    text = render.latency_text({"translate": 10, "clip": 20, "blip": 30}, "N=20")
    assert text == "translate 10 ms · CLIP 20 ms · BLIP 30 ms · tổng 60 ms (N=20)"
    assert render.latency_text({"clip": 5}) == "CLIP 5 ms · tổng 5 ms"


def test_caption_gen_params():
    assert render.caption_gen_params("greedy", 20, 0) == {"max_new_tokens": 20, "num_beams": 1}
    assert render.caption_gen_params("beam 5", 30, 0.0)["num_beams"] == 5
    sampled = render.caption_gen_params("beam 3", 0, 0.7)
    assert sampled == {"max_new_tokens": 1, "num_beams": 1, "do_sample": True, "temperature": 0.7}
    assert render.caption_gen_params("???", 10, 0)["num_beams"] == 1


def test_vqa_rows_and_choices():
    rows = render.vqa_history_rows([{"q": "q1", "a": "a1", "conf": 0.5, "ms": 12}])
    assert rows == [[1, "q1", "a1", "0.500", 12]] and render.vqa_history_rows(None) == []
    choices = render.artwork_choices({"cma-2": {"title": "T2", "artist": ""}, "cma-1": {"title": "T1", "artist": "A"}})
    assert choices == [("cma-1 — T1 (A)", "cma-1"), ("cma-2 — T2", "cma-2")]


# --- T7.3 -------------------------------------------------------------------


def test_friendly_error_variants():
    from artrag.errors import BackendError, DataNotReadyError

    text = render.friendly_error(BackendError("Hết key", hint="đặt GROQ_API_KEY"))
    assert "Hết key" in text and "Gợi ý: đặt GROQ_API_KEY" in text and "đổi backend" in text
    assert "Gợi ý" in render.friendly_error(DataNotReadyError("Thiếu KB", hint="chạy build_kb"))
    assert "đổi backend" not in render.friendly_error(DataNotReadyError("x", hint="y"))
    assert "hỏng" in render.friendly_error(OSError("cannot identify image file"))
    assert render.friendly_error(RuntimeError("boom")) == "❌ RuntimeError: boom"
    assert render.friendly_error(ValueError("Hãy nhập")) == "❌ Hãy nhập"
    assert "Traceback" not in render.friendly_error(RuntimeError("x\nTraceback"))[:20]


def test_status_badge_error_backend_hint():
    resp = {"abstained": True, "abstain_reason": "ERROR", "detail": "BackendError: mất mạng (gợi ý: kiểm tra mạng)"}
    text = render.status_badge(resp)
    assert "mất mạng" in text and "đổi backend" in text
    assert "đổi backend" not in render.status_badge({"abstained": True, "abstain_reason": "ERROR", "detail": "KeyError"})


def test_model_rows_and_system_markdown():
    reg = {"loaded": 1, "budget_mb": 3600, "vram_est_mb": 300, "vram_measured_mb": 250.5, "warnings": ["w1"],
           "models": {"clip": {"task": "clip", "device": "cuda:0", "dtype": "fp16", "est_vram_mb": 296,
                               "vram_measured_mb": None, "load_ms": 900}}}
    rows = render.model_rows(reg)
    assert rows == [["clip", "clip", "cuda:0", "fp16", 296, "-", 900]] and render.model_rows({}) == []
    info = {
        "profile": "local", "config_hash": "abc", "backend_default": "hf_local", "data_dir": "/d",
        "kb": {"artworks": 2210, "chunks": None, "artists": 5, "images_on_disk": 2200, "kb_hash": "H1"},
        "indexes": {"clip": {"exists": True, "files_mb": {"emb.npy": 4.3}, "total_mb": 4.3,
                             "meta": {"n": 2210, "dim": 512, "kb_hash": "OLD"}},
                    "text": {"exists": False}},
        "registry": reg, "cuda": {"available": True, "device": "GTX", "allocated_mb": 1.0, "reserved_mb": 2.0, "peak_mb": 3.0},
    }
    md = render.system_markdown(info)
    for needle in ("local", "`abc`", "2,210", "không rõ", "2,200", "`H1`", "4.3 MB", "lệch", "chưa có index",
                   "250.5 MB", "w1", "GTX"):
        assert needle in md
    assert "chạy CPU" in render.system_markdown({"cuda": {"available": False}})
    assert "chưa được nạp" in render.system_markdown({"cuda": {"available": None, "note": "torch chưa được nạp"}})
