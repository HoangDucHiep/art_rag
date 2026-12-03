# -*- coding: utf-8 -*-
"""Ứng dụng Gradio — tab "Hỏi đáp" (SYSTEM_DESIGN §7.1, task T7.1).

Chạy: ``uv run python -m artrag.app.gradio_app [--profile P] [--set a.b=c]
[--share] [--port 7860] [--host 127.0.0.1]``.

Thiết kế:

- Import `gradio` chỉ trong `build_app` / `main` để module nhập nhanh và test
  hàm xử lý không cần nạp UI.
- Pipeline dựng **lazy** ở câu hỏi đầu tiên và dùng chung một `ModelRegistry`
  cho mọi backend. `RAGPipeline.backend` được cache theo `cfg` lúc dựng, nên
  ``overrides["llm"]`` theo request KHÔNG đổi backend; vì vậy `AppService`
  giữ một pipeline cho mỗi backend (chung registry, chung model ảnh/văn bản).
- Hàm xử lý `AppService.ask` nhận pipeline giả (`pipeline_factory`) nên test được
  không cần model.
"""

from __future__ import annotations

import argparse
import sys
import threading
from typing import Any, Callable, Mapping, Sequence

from artrag.app import render
from artrag.config import Config, deep_merge, load_config, paths

#: Backend trong config → nhãn hiển thị trong dropdown.
BACKEND_LABELS: dict[str, str] = {
    "hf_local": "qwen-local",
    "groq": "groq",
    "nim": "nim",
    "flan_t5": "flan-t5",
}

#: Preset trọng số rerank (w_clip, w_blip) mặc định; ghi đè bằng `app.weight_presets`.
DEFAULT_WEIGHT_PRESETS: dict[str, tuple[float, float]] = {
    "CLIP/BLIP 0.7/0.3": (0.7, 0.3),
    "CLIP/BLIP 0.5/0.5": (0.5, 0.5),
    "CLIP/BLIP 0.3/0.7": (0.3, 0.7),
}

#: Câu hỏi mẫu (lấy từ eval/qa.jsonl): có đáp án, mô tả thị giác, ngoài kho,
#: thiếu thuộc tính, tiền đề sai.
EXAMPLES: list[str] = [
    'Bức tranh "Mount Sainte-Victoire" do ai vẽ?',
    'Bức tranh "The Miracles of Saint James the Greater" được vẽ năm nào?',
    'Bức tranh "Interior of a Synagogue" được vẽ bằng chất liệu gì?',
    "Ai vẽ bức tranh một thiên thần nhỏ kéo vị thần chân dê trong rừng rậm xanh mướt về phía nữ thần, Cảnh vật yên bình với cây cối và ánh sáng tự nhiên?",
    "Bức tranh nhiều chiến binh cưỡi ngựa hỗn chiến, vũ khí giơ cao, Trang phục và yên ngựa có hoa văn sặc sỡ, tạo nên khung cảnh hỗn loạn, đầy màu sắc thuộc nền văn hóa nào?",
    'Bức tranh "Chiều Chủ Nhật trên đảo La Grande Jatte" của Georges Seurat được vẽ năm nào?',
    'Bức tranh "Antelope and deer hunt" đã bán với giá bao nhiêu?',
    'Vì sao Hubert Robert vẽ bức tranh "George III"?',
]

#: Số cột đầu ra của `AppService.ask` (xem `ASK_OUTPUT_NAMES`).
ASK_OUTPUT_NAMES: tuple[str, ...] = (
    "answer_html",
    "status",
    "gallery",
    "evidence_rows",
    "trace_rows",
    "trace_json",
    "registry_json",
    "history",
    "gallery_meta",
)

_EMPTY_INPUT_MSG = "⚠️ Hãy nhập câu hỏi hoặc tải ảnh lên."


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    getter = getattr(cfg, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    node: Any = getattr(cfg, "raw", cfg)
    for part in key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def available_backends(cfg: Any) -> dict[str, str]:
    """Nhãn → khoá config, chỉ gồm backend có trong `backends:` của config."""
    configured = _cfg_get(cfg, "backends", {}) or {}
    result = {label: key for key, label in BACKEND_LABELS.items() if key in configured}
    return result or {BACKEND_LABELS["hf_local"]: "hf_local"}


def weight_presets(cfg: Any) -> dict[str, tuple[float, float]]:
    """Preset trọng số: lấy `app.weight_presets` nếu có, không thì mặc định."""
    custom = _cfg_get(cfg, "app.weight_presets", None)
    if isinstance(custom, Mapping) and custom:
        return {str(k): (float(v[0]), float(v[1])) for k, v in custom.items()}
    return dict(DEFAULT_WEIGHT_PRESETS)


def _error_status(exc: BaseException) -> str:
    return f"❌ Lỗi khi xử lý: {type(exc).__name__}: {str(exc)[:300]}. Hãy thử lại hoặc đổi backend."


class AppService:
    """Trạng thái dùng chung của app: config, registry, pipeline theo backend."""

    def __init__(
        self,
        cfg: Any,
        pipeline_factory: Callable[[Any, str], Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.backends = available_backends(cfg)
        self.presets = weight_presets(cfg)
        self._factory = pipeline_factory or self._default_factory
        self._custom_factory = pipeline_factory is not None
        self._pipelines: dict[str, Any] = {}
        self._registry: Any = None
        self._lock = threading.Lock()
        try:
            self.resolver = render.make_image_resolver(paths(cfg).images)
        except Exception:  # noqa: BLE001 - config thiếu paths thì không có ảnh
            self.resolver = render.make_image_resolver(".")

    # -- pipeline ---------------------------------------------------------
    def _default_factory(self, cfg: Any, backend: str) -> Any:
        from artrag.pipeline.rag import RAGPipeline  # noqa: PLC0415
        from artrag.registry import create_registry  # noqa: PLC0415

        if self._registry is None:
            self._registry = create_registry(cfg)
        raw = cfg.raw if isinstance(cfg, Config) else dict(cfg)
        merged = Config(deep_merge(raw, {"llm": {"backend": backend}}))
        return RAGPipeline(merged, registry=self._registry)

    def pipeline_for(self, backend: str) -> Any:
        """Pipeline của một backend (dựng lazy, một lần)."""
        with self._lock:
            if backend not in self._pipelines:
                self._pipelines[backend] = self._factory(self.cfg, backend)
            return self._pipelines[backend]

    def registry_stats(self) -> dict[str, Any]:
        registry = self._registry
        if registry is None:
            for pipe in self._pipelines.values():
                registry = getattr(pipe, "_registry", None)
                if registry is not None:
                    break
        if registry is None or not hasattr(registry, "stats"):
            return {"loaded": 0, "note": "Chưa nạp model nào."}
        try:
            return registry.stats()
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    # -- hiển thị ---------------------------------------------------------
    def view(self, question: str, response: Mapping[str, Any]) -> tuple[Any, ...]:
        """Tám giá trị (7 hiển thị + `gallery_meta`; không có `history`) cho một cặp (câu hỏi, phản hồi)."""
        evidence = response.get("evidence") or []
        gallery = render.gallery_items(evidence, self.resolver, response.get("citations"))
        meta = [e for e in evidence if self.resolver(e)]
        trace = response.get("trace") or {}
        return (
            render.render_answer_html(response.get("answer", ""), evidence),
            render.status_badge(response),
            gallery,
            render.evidence_rows(evidence),
            render.trace_step_rows(trace),
            trace,
            self.registry_stats(),
            meta,
        )

    def ask(
        self,
        question: str,
        image: Any,
        k: int,
        n: int,
        preset: str,
        backend_label: str,
        use_vqa: bool,
        use_gate: bool,
        history: list[dict[str, Any]] | None,
    ) -> tuple[Any, ...]:
        """Xử lý nút Hỏi. Trả về bộ giá trị theo `ASK_OUTPUT_NAMES`."""
        history = list(history or [])
        question = str(question or "").strip()
        if not question and image is None:
            return ("", _EMPTY_INPUT_MSG, [], [], [], {}, self.registry_stats(), history, [])
        backend = self.backends.get(backend_label) or next(iter(self.backends.values()))
        try:
            from artrag.pipeline.rag import RAGRequest  # noqa: PLC0415

            top_k, overrides = render.build_overrides(
                k, n, preset, backend, use_vqa, use_gate, self.presets
            )
            request = RAGRequest(
                question=question, image=image or None, top_k=top_k, overrides=overrides
            )
            response = self.pipeline_for(backend).answer(request).to_dict()
        except Exception as exc:  # noqa: BLE001 - UI không bao giờ được sập
            return ("", _error_status(exc), [], [], [], {}, self.registry_stats(), history, [])
        history.append(
            {
                "label": render.history_label(question, response),
                "question": question,
                "response": response,
            }
        )
        *shown, meta = self.view(question, response)
        return (*shown, history, meta)

    def restore(self, index: Any, history: list[dict[str, Any]] | None) -> tuple[Any, ...]:
        """Hiển thị lại một mục lịch sử (đầu ra giống `ask`, kèm câu hỏi cũ)."""
        history = list(history or [])
        try:
            entry = history[int(index)]
        except (TypeError, ValueError, IndexError):
            return (gr_skip(),) * 10
        *shown, meta = self.view(entry["question"], entry["response"])
        return (*shown, history, meta, entry["question"])


def gr_skip() -> Any:
    """Giá trị 'không cập nhật' của Gradio (import lazy)."""
    import gradio as gr  # noqa: PLC0415

    return gr.skip()


def history_choices(history: Sequence[Mapping[str, Any]] | None) -> list[tuple[str, int]]:
    """Lựa chọn cho Dropdown lịch sử: ``(nhãn, chỉ số)``, mới nhất ở đầu."""
    items = list(history or [])
    return [(f"{i + 1}. {e['label']}", i) for i, e in reversed(list(enumerate(items)))]


def source_markdown(meta: Sequence[Mapping[str, Any]], index: int | None) -> str:
    """Markdown nguồn của ảnh được chọn trong gallery."""
    if index is None or not (0 <= int(index) < len(meta)):
        return ""
    item = meta[int(index)]
    url = item.get("source_url") or ""
    head = f"**[{item.get('label', '')}] {render._text(item.get('title'))}** — {render._text(item.get('artist'))}"
    return f"{head}  \n[Mở trang nguồn]({url})" if url else head + "  \n(không có nguồn)"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def build_app(cfg: Any = None, pipeline_factory: Callable[[Any, str], Any] | None = None):
    """Dựng `gr.Blocks`; pipeline chỉ được nạp khi có câu hỏi đầu tiên."""
    import gradio as gr  # noqa: PLC0415

    cfg = cfg if cfg is not None else load_config()
    service = AppService(cfg, pipeline_factory)
    default_backend = BACKEND_LABELS.get(
        str(_cfg_get(cfg, "llm.backend", "hf_local")), next(iter(service.backends))
    )
    if default_backend not in service.backends:
        default_backend = next(iter(service.backends))
    preset_names = list(service.presets)

    with gr.Blocks(title="Trợ lý Bảo tàng Thông minh") as demo:
        gr.Markdown("# Trợ lý Bảo tàng Thông minh\nHỏi đáp có dẫn chứng trên tranh của Cleveland Museum of Art.")
        history_state = gr.State([])
        meta_state = gr.State([])
        with gr.Tabs():
            with gr.Tab("Hỏi đáp"):
                with gr.Row():
                    with gr.Column(scale=2):
                        question = gr.Textbox(
                            label="Câu hỏi (tiếng Việt)", lines=3,
                            placeholder='Ví dụ: Bức tranh "Mount Sainte-Victoire" do ai vẽ?',
                        )
                        image = gr.Image(label="Ảnh tải lên (tuỳ chọn)", type="filepath", height=220)
                        gr.Examples(examples=[[q] for q in EXAMPLES], inputs=[question], label="Câu hỏi mẫu")
                        k = gr.Slider(1, 5, value=int(_cfg_get(cfg, "evidence.top_k", 3)), step=1,
                                      label="K (số bằng chứng)")
                        n = gr.Slider(10, 50, value=int(_cfg_get(cfg, "retrieval.top_n", 20)), step=5,
                                      label="N (số ứng viên rerank)")
                        backend = gr.Dropdown(list(service.backends), value=default_backend,
                                              label="Backend LLM")
                        preset = gr.Dropdown(preset_names, value=_closest_preset(service.presets, cfg),
                                             label="Trọng số rerank")
                        use_vqa = gr.Checkbox(value=bool(_cfg_get(cfg, "evidence.vqa", True)), label="Bật VQA")
                        use_gate = gr.Checkbox(value=bool(_cfg_get(cfg, "abstain.enabled", True)),
                                               label="Bật cổng từ chối")
                        with gr.Row():
                            ask_btn = gr.Button("Hỏi", variant="primary")
                            clear_btn = gr.Button("Xoá")
                        # allow_custom_value: gọi /restore qua API (choices phía server chưa cập nhật);
                        # chỉ số sai đã được `restore` xử lý an toàn.
                        history_dd = gr.Dropdown([], label="Lịch sử phiên (chọn để xem lại)", value=None,
                                                 allow_custom_value=True)
                    with gr.Column(scale=3):
                        status = gr.Markdown(label="Trạng thái")
                        answer = gr.HTML(label="Câu trả lời")
                        gallery = gr.Gallery(label="Bằng chứng (nhấp để xem nguồn)", columns=3, height=300)
                        source = gr.Markdown()
                        evidence_df = gr.Dataframe(headers=render.EVIDENCE_HEADERS, label="Bảng bằng chứng",
                                                   interactive=False, wrap=True)
                        with gr.Accordion("Trace", open=False):
                            trace_df = gr.Dataframe(headers=render.TRACE_HEADERS, label="Thời gian theo bước",
                                                    interactive=False)
                            trace_json = gr.JSON(label="Trace JSON")
                            registry_json = gr.JSON(label="Registry")

                outs = [answer, status, gallery, evidence_df, trace_df, trace_json, registry_json,
                        history_state, meta_state]
                ask_inputs = [question, image, k, n, preset, backend, use_vqa, use_gate, history_state]
                ask_btn.click(service.ask, ask_inputs, outs, api_name="ask").then(
                    lambda h: gr.update(choices=history_choices(h), value=None), history_state, history_dd,
                    show_progress="hidden",
                )
                question.submit(service.ask, ask_inputs, outs, api_name=False).then(
                    lambda h: gr.update(choices=history_choices(h), value=None), history_state, history_dd,
                    show_progress="hidden",
                )
                history_dd.input(service.restore, [history_dd, history_state], outs + [question],
                                 api_name="restore")
                def on_select(meta: list, evt: gr.SelectData) -> str:
                    return source_markdown(meta, evt.index)

                # `from __future__ import annotations` làm annotation thành chuỗi,
                # Gradio cần kiểu thật để tự truyền SelectData.
                on_select.__annotations__["evt"] = gr.SelectData
                gallery.select(on_select, [meta_state], source, api_name=False)
                clear_btn.click(
                    lambda: ("", None, "", "", [], [], [], {}, [], gr.update(choices=[], value=None)),
                    None,
                    [question, image, status, answer, gallery, evidence_df, trace_df, trace_json, meta_state,
                     history_dd],
                    api_name=False,
                )
            with gr.Tab("Tìm kiếm ảnh"):
                gr.Markdown("Sẽ làm ở T7.2.")
            with gr.Tab("Caption & VQA"):
                gr.Markdown("Sẽ làm ở T7.2.")
            with gr.Tab("Hệ thống"):
                gr.Markdown("Sẽ làm ở T7.3.")
        demo.queue(default_concurrency_limit=1)
    demo.service = service  # tiện cho test / script
    return demo


def _closest_preset(presets: Mapping[str, Sequence[float]], cfg: Any) -> str:
    """Preset gần nhất với `rerank.w_clip` hiện tại trong config."""
    w = float(_cfg_get(cfg, "rerank.w_clip", 0.5))
    return min(presets, key=lambda name: abs(float(presets[name][0]) - w))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m artrag.app.gradio_app",
        description="Giao diện Gradio của Trợ lý Bảo tàng Thông minh (§7).",
    )
    parser.add_argument("--profile", default=None, help="profile config (mặc định: local)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="ghi đè config, vd. --set retrieval.top_n=20")
    parser.add_argument("--share", action="store_true", help="tạo link công khai của Gradio")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(profile=args.profile, overrides=args.overrides)
    demo = build_app(cfg)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
