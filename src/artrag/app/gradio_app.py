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
from artrag.app.tools import LANG_CHOICES, TEMPLATE_CHOICES, ImageTools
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


def _tool_error(exc: BaseException) -> str:
    return render.friendly_error(exc)


def _error_status(exc: BaseException) -> str:
    return render.friendly_error(exc)


class AppService:
    """Trạng thái dùng chung của app: config, registry, pipeline theo backend."""

    def __init__(
        self,
        cfg: Any,
        pipeline_factory: Callable[[Any, str], Any] | None = None,
        tool_components: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.backends = available_backends(cfg)
        self.presets = weight_presets(cfg)
        self._factory = pipeline_factory or self._default_factory
        self._custom_factory = pipeline_factory is not None
        self._pipelines: dict[str, Any] = {}
        self._registry: Any = None
        self._lock = threading.Lock()  # bảo vệ registry
        self._pipeline_lock = threading.Lock()  # bảo vệ dict pipeline (factory gọi get_registry)
        try:
            self.resolver = render.make_image_resolver(paths(cfg).images)
        except Exception:  # noqa: BLE001 - config thiếu paths thì không có ảnh
            self.resolver = render.make_image_resolver(".")
        # Tab Tìm kiếm ảnh / Caption & VQA dùng CHUNG registry với pipeline.
        self.tools = ImageTools(cfg, self.get_registry, tool_components)

    def get_registry(self) -> Any:
        """`ModelRegistry` duy nhất của app (tạo lazy, dùng chung mọi tab)."""
        with self._lock:
            if self._registry is None:
                from artrag.registry import create_registry  # noqa: PLC0415

                self._registry = create_registry(self.cfg)
            return self._registry

    # -- pipeline ---------------------------------------------------------
    def _default_factory(self, cfg: Any, backend: str) -> Any:
        from artrag.pipeline.rag import RAGPipeline  # noqa: PLC0415
        registry = self.get_registry()
        raw = cfg.raw if isinstance(cfg, Config) else dict(cfg)
        merged = Config(deep_merge(raw, {"llm": {"backend": backend}}))
        return RAGPipeline(merged, registry=registry)

    def pipeline_for(self, backend: str) -> Any:
        """Pipeline của một backend (dựng lazy, một lần)."""
        with self._pipeline_lock:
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


    # -- tab Tìm kiếm ảnh (§7.2) -----------------------------------------
    def search(
        self, query: str, k: int, template: str, lang: str, n: int, preset: str
    ) -> tuple[Any, ...]:
        """Nút Tìm: ``(lưới CLIP, lưới CLIP+BLIP, latency CLIP, latency rerank, chi tiết)``."""
        weights = self.presets.get(preset) or next(iter(self.presets.values()))
        try:
            res = self.tools.search(query, k, template, lang, n, weights)
        except Exception as exc:  # noqa: BLE001 - UI không được sập
            return ([], [], _tool_error(exc), "", {})
        clip_info = render.latency_text(res["latency"]["clip"], f"CLIP: {res['clip_text']}")
        blip_info = render.latency_text(
            res["latency"]["rerank"], f"top-{int(n)}, w_clip/w_blip={weights[0]}/{weights[1]}"
        )
        if res["warning"]:
            blip_info = f"⚠️ {res['warning']}"
        detail = {
            "english": res["english"], "clip_text": res["clip_text"],
            "latency_ms": res["latency"], "clip": res["clip"], "rerank": res["rerank"],
        }
        return (
            render.search_gallery_items(res["clip"]),
            render.search_gallery_items(res["rerank"]),
            clip_info, blip_info, detail,
        )

    # -- tab Caption & VQA (§7.3) ----------------------------------------
    def caption(
        self, kb_choice: Any, upload: Any, mode: str, max_new_tokens: int, temperature: float
    ) -> tuple[Any, ...]:
        """Nút Caption: ``(caption, thông tin thời gian/tham số, ảnh xem trước)``."""
        try:
            gen = render.caption_gen_params(mode, max_new_tokens, temperature)
            res = self.tools.caption(kb_choice, upload, gen)
        except Exception as exc:  # noqa: BLE001
            return ("", _tool_error(exc), None)
        info = f"⏱ {res['ms']} ms · tham số: {res['params']}"
        return (res["caption"], info, res["path"])

    def vqa(
        self, kb_choice: Any, upload: Any, question: str, max_new_tokens: int,
        state: Mapping[str, Any] | None,
    ) -> tuple[Any, ...]:
        """Nút Hỏi ảnh: ``(bảng lịch sử, câu trả lời, trạng thái, state)``.

        State ``{"key", "items"}``; đổi ảnh thì lịch sử tự reset.
        """
        state = dict(state or {"key": None, "items": []})
        try:
            res = self.tools.vqa(kb_choice, upload, question, max_new_tokens)
        except Exception as exc:  # noqa: BLE001
            return (render.vqa_history_rows(state.get("items")), "", _tool_error(exc), state)
        items = list(state.get("items") or []) if state.get("key") == res["key"] else []
        items.append({k: res[k] for k in ("q", "a", "conf", "ms")})
        new_state = {"key": res["key"], "items": items}
        status = f"⏱ {res['ms']} ms · độ tin cậy {res['conf']:.2f}"
        return (render.vqa_history_rows(items), res["a"], status, new_state)

    # -- tab Hệ thống (§7 mục 4) -----------------------------------------
    def system(self) -> tuple[Any, ...]:
        """Nút Làm mới: ``(markdown, bảng model, JSON đầy đủ)``; chỉ đọc, không nạp model."""
        from artrag.app.system import collect_system_info  # noqa: PLC0415

        try:
            info = collect_system_info(
                self.cfg, self.registry_stats(), str(_cfg_get(self.cfg, "llm.backend", ""))
            )
        except Exception as exc:  # noqa: BLE001
            return (_tool_error(exc), [], {})
        return (render.system_markdown(info), render.model_rows(info["registry"]), info)

    @staticmethod
    def reset_vqa() -> tuple[Any, ...]:
        """Đổi ảnh: xoá lịch sử VQA. Trả ``(state, bảng, câu trả lời, trạng thái)``."""
        return ({"key": None, "items": []}, [], "", "")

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
            if image:
                self.tools.load_image(image)  # ảnh hỏng → báo ngay, không chạy pipeline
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


def build_app(
    cfg: Any = None,
    pipeline_factory: Callable[[Any, str], Any] | None = None,
    tool_components: Mapping[str, Callable[..., Any]] | None = None,
    queue_size: int | None = None,
):
    """Dựng `gr.Blocks`; pipeline chỉ được nạp khi có câu hỏi đầu tiên."""
    import gradio as gr  # noqa: PLC0415

    cfg = cfg if cfg is not None else load_config()
    service = AppService(cfg, pipeline_factory, tool_components)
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
                with gr.Row():
                    s_query = gr.Textbox(label="Truy vấn (VI hoặc EN)", lines=2,
                                         placeholder="Ví dụ: cảnh biển lúc hoàng hôn")
                    s_lang = gr.Radio(list(LANG_CHOICES), value="auto", label="Ngôn ngữ truy vấn")
                with gr.Row():
                    s_k = gr.Slider(1, 12, value=6, step=1, label="K (số ảnh hiển thị)")
                    s_n = gr.Slider(10, 50, value=int(_cfg_get(cfg, "retrieval.top_n", 20)), step=5,
                                    label="N (số ứng viên cho BLIP-ITM)")
                    s_template = gr.Dropdown(list(TEMPLATE_CHOICES), value="T1", label="Template CLIP")
                    s_preset = gr.Dropdown(preset_names, value=_closest_preset(service.presets, cfg),
                                           label="Trọng số CLIP/BLIP")
                s_btn = gr.Button("Tìm", variant="primary")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Chỉ CLIP")
                        s_clip_info = gr.Markdown()
                        s_clip_gal = gr.Gallery(label="CLIP-only", columns=3, height=420)
                    with gr.Column():
                        gr.Markdown("### CLIP + BLIP-ITM (rerank)")
                        s_blip_info = gr.Markdown()
                        s_blip_gal = gr.Gallery(label="CLIP + BLIP-ITM", columns=3, height=420)
                with gr.Accordion("Chi tiết", open=False):
                    s_json = gr.JSON(label="Điểm và latency")
                s_in = [s_query, s_k, s_template, s_lang, s_n, s_preset]
                s_out = [s_clip_gal, s_blip_gal, s_clip_info, s_blip_info, s_json]
                s_btn.click(service.search, s_in, s_out, api_name="search")
                s_query.submit(service.search, s_in, s_out, api_name=False)
            with gr.Tab("Caption & VQA"):
                vqa_state = gr.State({"key": None, "items": []})
                with gr.Row():
                    with gr.Column():
                        c_kb = gr.Dropdown(service.tools.choices(), value=None, filterable=True,
                                           allow_custom_value=True,
                                           label="Chọn ảnh trong kho (mã hoặc tiêu đề)")
                        c_upload = gr.Image(label="Hoặc tải ảnh lên (ưu tiên hơn ảnh trong kho)",
                                            type="filepath", height=240)
                        c_preview = gr.Image(label="Ảnh đang dùng", interactive=False, height=240)
                        c_mode = gr.Radio(list(render.CAPTION_MODES), value="beam 3", label="Decoding")
                        c_tokens = gr.Slider(5, 60, value=int(_cfg_get(cfg, "index.caption_max_new_tokens", 30)),
                                             step=1, label="max_new_tokens")
                        c_temp = gr.Slider(0.0, 1.5, value=0.0, step=0.1,
                                           label="temperature (>0 bật sampling, bỏ qua beam)")
                        c_btn = gr.Button("Caption", variant="primary")
                    with gr.Column():
                        c_caption = gr.Textbox(label="Caption", lines=2, interactive=False)
                        c_info = gr.Markdown()
                        gr.Markdown("### Hỏi đáp trên ảnh (VQA)")
                        v_question = gr.Textbox(label="Câu hỏi (tiếng Anh cho BLIP-VQA)", lines=1,
                                                placeholder="What is the main color?")
                        v_btn = gr.Button("Hỏi ảnh")
                        v_answer = gr.Textbox(label="Trả lời", interactive=False)
                        v_status = gr.Markdown()
                        v_df = gr.Dataframe(headers=render.VQA_HEADERS, label="Lịch sử VQA của ảnh này",
                                            interactive=False, wrap=True)
                c_btn.click(service.caption, [c_kb, c_upload, c_mode, c_tokens, c_temp],
                            [c_caption, c_info, c_preview], api_name="caption")
                v_in = [c_kb, c_upload, v_question, c_tokens, vqa_state]
                v_out = [v_df, v_answer, v_status, vqa_state]
                v_btn.click(service.vqa, v_in, v_out, api_name="vqa")
                v_question.submit(service.vqa, v_in, v_out, api_name=False)
                # Đổi ảnh (chọn kho hoặc upload) → xoá lịch sử VQA.
                c_kb.change(lambda choice: service.tools.preview(choice), [c_kb], [c_preview],
                            api_name=False)
                c_upload.change(lambda path: path, [c_upload], [c_preview], api_name=False)
                for trigger in (c_kb.change, c_upload.change):
                    trigger(service.reset_vqa, None, [vqa_state, v_df, v_answer, v_status],
                            api_name=False)
            with gr.Tab("Hệ thống"):
                sys_btn = gr.Button("Làm mới", variant="primary")
                sys_md = gr.Markdown()
                sys_models = gr.Dataframe(headers=render.MODEL_HEADERS, label="Model đã nạp",
                                          interactive=False)
                with gr.Accordion("JSON đầy đủ", open=False):
                    sys_json = gr.JSON()
                sys_btn.click(service.system, None, [sys_md, sys_models, sys_json], api_name="system")
        demo.queue(default_concurrency_limit=1, max_size=queue_size)
    demo.service = service  # tiện cho test / script
    return demo


def _closest_preset(presets: Mapping[str, Sequence[float]], cfg: Any) -> str:
    """Preset mặc định của demo: `app.default_weight_preset` nếu hợp lệ, không thì gần nhất với `rerank.w_clip`."""
    chosen = _cfg_get(cfg, "app.default_weight_preset", None)
    if chosen in presets:
        return str(chosen)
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
    parser.add_argument("--queue-size", type=int, default=None,
                        help="số yêu cầu tối đa trong hàng đợi (mặc định: không giới hạn)")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(profile=args.profile, overrides=args.overrides)
    demo = build_app(cfg, queue_size=args.queue_size)
    _, local_url, share_url = demo.launch(
        server_name=args.host, server_port=args.port, share=args.share, prevent_thread_lock=True,
        # Ảnh upload hỏng bị Gradio từ chối ngay ở bước preprocess (trước handler):
        # show_error để toast hiện lý do thật thay vì "Error" chung chung.
        show_error=True,
    )
    print(f"Running on local URL: {local_url}", flush=True)
    if share_url:
        print(f"Running on public URL: {share_url}", flush=True)
    try:
        demo.block_thread()
    except KeyboardInterrupt:
        demo.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
