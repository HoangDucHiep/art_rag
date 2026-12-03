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
