# -*- coding: utf-8 -*-
"""Kiểm thử `artrag.app.gradio_app` với pipeline giả (T7.1) — không model."""

from __future__ import annotations

import pytest

gr = pytest.importorskip("gradio")

from artrag.app import gradio_app as app  # noqa: E402
from artrag.config import Config  # noqa: E402
from artrag.pipeline.rag import RAGResponse  # noqa: E402
from artrag.pipeline.evidence import EvidenceItem  # noqa: E402

CFG = Config({
    "paths": {"data_dir": "./nonexistent_data"},
    "backends": {"hf_local": {}, "groq": {}, "flan_t5": {}},
    "llm": {"backend": "hf_local"},
    "evidence": {"top_k": 3, "vqa": True},
    "retrieval": {"top_n": 20},
    "rerank": {"w_clip": 0.5},
    "abstain": {"enabled": True},
})


class FakePipeline:
    def __init__(self, backend, fail=False):
        self.backend, self.fail, self.requests = backend, fail, []

    def answer(self, request):
        self.requests.append(request)
        if self.fail:
            raise RuntimeError("boom")
        ev = [EvidenceItem(label="IMG-01", artwork_id="cma-1", title="T", artist="A",
                           source_url="http://x")]
        return RAGResponse(answer="Là A [IMG-01].", citations=["IMG-01"], evidence=ev)


def make_service(fail=False):
    made = {}

    def factory(cfg, backend):
        made[backend] = FakePipeline(backend, fail)
        return made[backend]

    return app.AppService(CFG, factory), made


def ask(svc, q="Ai vẽ?", **kw):
    args = dict(question=q, image=None, k=2, n=30, preset="CLIP/BLIP 0.7/0.3",
                backend_label="groq", use_vqa=False, use_gate=True, history=[])
    args.update(kw)
    return svc.ask(**args)


def test_build_app_returns_blocks_without_building_pipeline():
    made = []
    demo = app.build_app(CFG, lambda cfg, b: made.append(b))
    assert isinstance(demo, gr.Blocks)
    assert made == []


def test_backends_only_configured():
    assert app.available_backends(CFG) == {"qwen-local": "hf_local", "groq": "groq", "flan-t5": "flan_t5"}


def test_ask_returns_outputs_and_history():
    svc, made = make_service()
    out = ask(svc)
    assert len(out) == len(app.ASK_OUTPUT_NAMES)
    answer_html, status, gallery, ev_rows, _t, _tj, _r, history, meta = out
    assert '>[IMG-01]</span>' in answer_html
    assert status.startswith("✅")
    assert ev_rows[0][0] == "IMG-01"
    assert len(history) == 1 and history[0]["question"] == "Ai vẽ?"
    req = made["groq"].requests[0]
    assert req.top_k == 2 and req.overrides["retrieval"]["top_n"] == 30
    assert req.overrides["rerank"] == {"w_clip": 0.7, "w_blip": 0.3}
    assert req.overrides["llm"]["backend"] == "groq"
    assert gallery == [] and meta == []  # không có ảnh trên đĩa


def test_pipeline_built_once_per_backend():
    svc, made = make_service()
    out = ask(svc)
    ask(svc, history=out[7])
    ask(svc, backend_label="qwen-local")
    assert set(made) == {"groq", "hf_local"} and len(made["groq"].requests) == 2


def test_handler_exception_is_friendly():
    svc, _ = make_service(fail=True)
    out = ask(svc)
    assert out[1].startswith("❌") and "boom" in out[1]
    assert out[7] == []  # lịch sử không thêm mục lỗi


def test_factory_exception_is_friendly():
    def bad(cfg, backend):
        raise OSError("no model")

    out = ask(app.AppService(CFG, bad))
    assert out[1].startswith("❌")


def test_empty_input_does_not_call_pipeline():
    svc, made = make_service()
    out = ask(svc, q="  ")
    assert "⚠️" in out[1] and made == {}


def test_restore_and_history_choices():
    svc, _ = make_service()
    out = ask(svc)
    out = ask(svc, q="Câu hai", history=out[7])
    history = out[7]
    assert [c[1] for c in app.history_choices(history)] == [1, 0]
    restored = svc.restore(0, history)
    assert len(restored) == 10 and restored[-1] == "Ai vẽ?" and '>[IMG-01]</span>' in restored[0]


def test_source_markdown():
    meta = [{"label": "IMG-01", "title": "T", "artist": "A", "source_url": "http://x"}]
    assert "http://x" in app.source_markdown(meta, 0)
    assert app.source_markdown(meta, 5) == "" and app.source_markdown(meta, None) == ""


# --- T7.2: tìm kiếm ảnh, caption, VQA --------------------------------------

import numpy as np  # noqa: E402

KB = {
    "cma-1": {"title": "Sunset", "artist": "Monet", "image_path": "/img/1.jpg"},
    "cma-2": {"title": "Harbor", "artist": "", "image_path": "/img/2.jpg"},
    "cma-3": {"title": "Noimg", "artist": "X", "image_path": ""},
}


class FakeIndex:
    def search(self, vec, k=5):
        return [("cma-1", 0.9), ("cma-2", 0.8), ("cma-3", 0.7)][:k]


def make_tools(**override):
    calls = {"caption": [], "vqa": [], "itm": [], "registry": 0}
    comps = {
        "kb": lambda: KB,
        "index": lambda: FakeIndex(),
        "embed_text": lambda text: np.array([1.0, 0.0], dtype=np.float32),
        "itm_scores": lambda images, text: calls["itm"].append((list(images), text)) or [0.1, 0.9][: len(images)],
        "translate": lambda text, lang: "english " + text if lang != "en" else text,
        "load_image": lambda path: f"IMG({path})",
        "caption": lambda image, **gen: calls["caption"].append((image, gen)) or "a caption",
        "vqa_conf": lambda image, q, **gen: calls["vqa"].append((image, q)) or ("blue", 0.75),
    }
    comps.update(override)
    svc = app.AppService(CFG, lambda cfg, b: None, comps)
    return svc, calls


def test_search_two_grids_and_latency():
    svc, calls = make_tools()
    clip_gal, blip_gal, clip_info, blip_info, detail = svc.search(
        "hoàng hôn", 2, "T2", "vi", 3, "CLIP/BLIP 0.3/0.7")
    assert [c for _, c in clip_gal][0].startswith("#1 Sunset — Monet (0.900)")
    # ITM chấm cho 2 ảnh có file; cma-2 có itm cao hơn → lên đầu lưới rerank
    assert [c.split()[1] for _, c in blip_gal] == ["Harbor", "Sunset"]
    assert "translate" in clip_info and "CLIP" in clip_info and "BLIP" not in clip_info
    assert "BLIP" in blip_info and "tổng" in blip_info
    assert calls["itm"][0][1] == "english hoàng hôn"
    assert detail["clip_text"] == "a museum artwork depicting english hoàng hôn"
    assert detail["latency_ms"]["rerank"].keys() >= {"translate", "clip", "blip"}


def test_search_template_changes_clip_text():
    svc, _ = make_tools()
    t0 = svc.search("sunset", 1, "T0", "en", 3, "CLIP/BLIP 0.5/0.5")[4]["clip_text"]
    t1 = svc.search("sunset", 1, "T1", "en", 3, "CLIP/BLIP 0.5/0.5")[4]["clip_text"]
    assert (t0, t1) == ("sunset", "a painting of sunset")


def test_search_blip_failure_degrades():
    def boom(images, text):
        raise RuntimeError("oom")

    svc, _ = make_tools(itm_scores=boom)
    clip_gal, blip_gal, _ci, blip_info, _d = svc.search("x", 2, "T1", "en", 3, "CLIP/BLIP 0.5/0.5")
    assert len(clip_gal) == 2 and blip_gal == [] and "oom" in blip_info


def test_search_errors_are_friendly():
    svc, _ = make_tools()
    assert svc.search("  ", 2, "T1", "en", 3, "p")[2].startswith("❌")
    assert svc.search("x", 2, "T9", "en", 3, "CLIP/BLIP 0.5/0.5")[2].startswith("❌")


def test_caption_by_id_title_and_upload():
    svc, calls = make_tools()
    text, info, path = svc.caption("cma-1", None, "beam 5", 25, 0.0)
    assert (text, path) == ("a caption", "/img/1.jpg") and "ms" in info
    assert calls["caption"][0] == ("IMG(/img/1.jpg)", {"max_new_tokens": 25, "num_beams": 5})
    assert svc.caption("harbor", None, "greedy", 10, 0.0)[2] == "/img/2.jpg"
    assert svc.caption("cma-1", "/up/x.png", "greedy", 10, 0.0)[2] == "/up/x.png"
    assert svc.caption("cma-3", None, "greedy", 10, 0.0)[1].startswith("❌")  # không có file ảnh
    assert svc.caption(None, None, "greedy", 10, 0.0)[1].startswith("❌")


def test_vqa_history_per_image_and_reset():
    svc, calls = make_tools()
    rows, ans, status, state = svc.vqa("cma-1", None, "color?", 20, None)
    assert ans == "blue" and rows[0][:3] == [1, "color?", "blue"] and "0.75" in status
    rows, _, _, state = svc.vqa("cma-1", None, "shape?", 20, state)
    assert len(rows) == 2 and len(state["items"]) == 2
    rows, _, _, state = svc.vqa("cma-2", None, "other?", 20, state)  # đổi ảnh → reset
    assert len(rows) == 1 and state["key"] == "cma-2"
    assert svc.reset_vqa() == ({"key": None, "items": []}, [], "", "")


def test_vqa_errors_keep_state():
    svc, _ = make_tools()
    state = {"key": "cma-1", "items": [{"q": "a", "a": "b", "conf": 1, "ms": 1}]}
    rows, ans, status, new_state = svc.vqa("cma-1", None, "  ", 20, state)
    assert status.startswith("❌") and new_state == state and len(rows) == 1

    def boom(image, q, **gen):
        raise RuntimeError("no model")

    svc2, _ = make_tools(vqa_conf=boom)
    assert svc2.vqa("cma-1", None, "q", 20, None)[2].startswith("❌")


def test_tools_share_single_registry():
    svc, _ = make_tools()
    created = []
    import artrag.registry as reg

    orig = reg.create_registry
    reg.create_registry = lambda cfg: created.append(1) or object()
    try:
        r1, r2 = svc.get_registry(), svc.tools._get_registry()
    finally:
        reg.create_registry = orig
    assert r1 is r2 and len(created) == 1


def test_build_app_has_new_endpoints():
    demo = app.build_app(CFG, lambda cfg, b: None, {"kb": lambda: KB})
    names = {d.get("api_name") for d in demo.get_config_file()["dependencies"]}
    assert {"ask", "restore", "search", "caption", "vqa"} <= names
    assert demo.service.tools.choices()[0] == ("cma-1 — Sunset (Monet)", "cma-1")


# --- T7.3: lỗi thân thiện, tab Hệ thống ------------------------------------

from artrag.errors import BackendError  # noqa: E402


def test_corrupt_upload_everywhere_is_friendly(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    svc = app.AppService(CFG, lambda cfg, b: FakePipeline(b), {"kb": lambda: KB})  # load_image thật
    ask_out = ask(svc, image=str(bad))
    assert "hỏng" in ask_out[1] and ask_out[7] == []
    assert "hỏng" in svc.caption(None, str(bad), "greedy", 10, 0.0)[1]
    assert "hỏng" in svc.vqa(None, str(bad), "q?", 10, None)[2]


def test_backend_error_pipeline_raises_shows_hint():
    class Failing:
        def answer(self, request):
            raise BackendError("Không kết nối được groq", hint="kiểm tra mạng hoặc GROQ_API_KEY")

    svc = app.AppService(CFG, lambda cfg, b: Failing())
    status = ask(svc)[1]
    assert "Không kết nối được groq" in status and "Gợi ý: kiểm tra mạng" in status and "đổi backend" in status


def test_backend_error_in_response_rendered_nicely():
    class Degraded:
        def answer(self, request):
            return RAGResponse(answer="Xin lỗi", abstained=True, abstain_reason="ERROR",
                               detail="BackendError: hết mạng (gợi ý: kiểm tra mạng)")

    out = ask(app.AppService(CFG, lambda cfg, b: Degraded()))
    assert out[1].startswith("⛔") and "hết mạng" in out[1] and "đổi backend" in out[1]


def test_unknown_artwork_id_friendly():
    svc, _ = make_tools()
    assert "Không tìm thấy" in svc.caption("cma-999999", None, "greedy", 10, 0.0)[1]
    assert "Không tìm thấy" in svc.vqa("zzz", None, "q?", 10, None)[2]


def test_system_tab_with_fake_registry_and_tmp_data(tmp_path):
    import pandas as pd

    kb = tmp_path / "kb"
    kb.mkdir()
    pd.DataFrame({"artwork_id": ["cma-1", "cma-2"], "image_path": ["images/cma-1.jpg", ""]}).to_parquet(kb / "artworks.parquet")
    pd.DataFrame({"chunk_id": ["a", "b", "c"]}).to_parquet(kb / "chunks.parquet")
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "cma-1.jpg").write_bytes(b"x")
    clip = tmp_path / "index" / "clip"
    clip.mkdir(parents=True)
    (clip / "emb.npy").write_bytes(b"0" * 1048576)
    (clip / "meta.json").write_text('{"n": 2, "dim": 512, "kb_hash": "zz"}', encoding="utf-8")
    cfg = Config({**CFG.raw, "paths": {"data_dir": str(tmp_path)}, "profile": "local"})

    class FakeRegistry:
        def stats(self):
            return {"loaded": 1, "budget_mb": 3600, "vram_est_mb": 296, "vram_measured_mb": 100.0, "warnings": [],
                    "models": {"clip": {"task": "clip", "device": "cpu", "dtype": "fp32", "est_vram_mb": 296,
                                        "vram_measured_mb": None, "load_ms": 5}}}

    svc = app.AppService(cfg, lambda c, b: None)
    svc._registry = FakeRegistry()
    md, rows, info = svc.system()
    assert info["kb"]["artworks"] == 2 and info["kb"]["chunks"] == 3
    assert info["kb"]["images_on_disk"] == 1 and info["indexes"]["clip"]["files_mb"]["emb.npy"] == 1.0
    assert info["indexes"]["clip"]["meta"]["kb_hash"] == "zz" and info["indexes"]["text"]["exists"] is False
    assert rows[0][0] == "clip" and "2" in md and "chưa có index" in md and info["profile"] == "local"
    assert len(info["config_hash"]) == 16 and info["cuda"]["available"] in (None, True, False)


def test_system_tab_empty_data_dir_does_not_crash(tmp_path):
    cfg = Config({**CFG.raw, "paths": {"data_dir": str(tmp_path / "nothing")}})
    md, rows, info = app.AppService(cfg, lambda c, b: None).system()
    assert info["kb"]["artworks"] is None and rows == [] and "không rõ" in md


def test_startup_loads_no_model_and_system_endpoint():
    made = []
    demo = app.build_app(CFG, lambda cfg, b: made.append(b), {"kb": lambda: KB}, queue_size=5)
    names = {d.get("api_name") for d in demo.get_config_file()["dependencies"]}
    assert "system" in names and made == [] and demo.service._registry is None


def test_cli_args():
    args = app.build_arg_parser().parse_args(["--queue-size", "3", "--share", "--profile", "colab"])
    assert (args.queue_size, args.share, args.profile) == (3, True, "colab")


def test_default_preset_follows_config_then_falls_back() -> None:
    from artrag.app.gradio_app import DEFAULT_WEIGHT_PRESETS, _closest_preset

    presets = dict(DEFAULT_WEIGHT_PRESETS)
    cfg = Config({"app": {"default_weight_preset": "CLIP/BLIP 0.7/0.3"}, "rerank": {"w_clip": 0.5}})
    assert _closest_preset(presets, cfg) == "CLIP/BLIP 0.7/0.3"
    assert _closest_preset(presets, Config({"rerank": {"w_clip": 0.5}})) == "CLIP/BLIP 0.5/0.5"
    assert _closest_preset(presets, Config({"app": {"default_weight_preset": "không có"}, "rerank": {"w_clip": 0.3}})) == "CLIP/BLIP 0.3/0.7"
