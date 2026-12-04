"""Orchestrator của pipeline RAG (SYSTEM_DESIGN §5.1).

Module này là **điểm vào duy nhất** cho CLI, giao diện Gradio và eval:
đầu vào là `RAGRequest`, đầu ra là `RAGResponse` (câu trả lời + citations +
evidence table + trace + số đo latency/token).

Chuỗi 9 bước (mỗi bước bọc `trace.step(...)` để đo thời gian, §6.6):

1. `build_query_plan` (§5.2) — phát hiện ngôn ngữ, dịch, phân loại QType.
2. `retrieve` (§5.3) — CLIP (A/A') + BGE-M3, fuse thành `s_fused`.
3. `rerank_items` (§5.4) — BLIP-ITM, ra `s_final`.
4. Cổng từ chối `check_abstain` (§5.5) — R1 → R2 → R3, dừng sớm nếu khớp.
5. `build_evidence` (§5.6) — snippet + caption + VQA, nhãn `IMG-01..K`.
6. `build_context` (§5.7) — lấp đầy ngân sách token.
7. `render_prompt` (§5.8) — messages + tham số sinh.
8. `backend.generate` (§6.3) — sinh câu trả lời.
9. `check_citations` (§5.9) — bỏ citation không hợp lệ, nhận diện câu từ chối.

Thứ tự bước 4 → 5 khớp với sơ đồ §3.1: cổng từ chối chạy **trước** khi dựng
evidence để không tốn thời gian sinh caption/VQA cho câu chắc chắn bị từ chối.

Module **không** chứa thuật toán mới: nó chỉ ghép các module đã có, xử lý
lỗi (degrade an toàn) và ghi trace. Phần ghép được thiết kế để test được
mà **không cần GPU**: mỗi bước nhận được thay thế qua tham số `components`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from artrag.config import Config, config_hash, deep_merge, load_config
from artrag.pipeline.abstain import (
    STANDARD_DECLINE_VI,
    check_abstain,
    compute_gate_signals,
    load_field_values,
)
from artrag.pipeline.baselines import (
    MODE_NO_RAG as MODE_NO_RAG_CONST,
)
from artrag.pipeline.baselines import (
    MODE_RETRIEVAL_ONLY as MODE_RETRIEVAL_ONLY_CONST,
)
from artrag.pipeline.baselines import (
    build_no_rag_prompt,
    no_rag_prompt_name,
    summarize_top1,
    top1_label,
)
from artrag.pipeline.citations import check_citations, parse_citations
from artrag.pipeline.context import build_context
from artrag.pipeline.evidence import (
    EvidenceItem,
    build_evidence,
    format_evidence_table,
    load_vqa_prompts,
    vqa_questions_for,
)
from artrag.pipeline.prompts import render_prompt
from artrag.pipeline.query import build_query_plan, build_translator, load_kb_titles
from artrag.pipeline.rerank import rerank_items
from artrag.pipeline.retrieve import retrieve
from artrag.trace import Trace

#: Chế độ hỏi đáp đầy đủ: retrieval + evidence + LLM có dẫn chứng.
MODE_RAG = "rag"

#: Chế độ baseline: chỉ LLM, không retrieval/evidence/citation (T5.6, §8.3 T2).
MODE_NO_RAG = MODE_NO_RAG_CONST

#: Chế độ baseline: có retrieval + bằng chứng, không có LLM (T5.6, §8.3 T2).
MODE_RETRIEVAL_ONLY = MODE_RETRIEVAL_ONLY_CONST

#: Tất cả chế độ mà `RAGPipeline` hỗ trợ (T5.5 + T5.6).
SUPPORTED_MODES: tuple[str, ...] = (MODE_RAG, MODE_NO_RAG, MODE_RETRIEVAL_ONLY)

#: Các chế độ chưa được hỗ trợ (giữ cho tương thích; T5.6 đã hỗ trợ hết).
PENDING_MODES: tuple[str, ...] = ()

#: Lý do từ chối khi backend LLM lỗi (§5.10).
REASON_ERROR = "ERROR"

#: Số evidence mặc định đưa vào context (§5.1).
DEFAULT_TOP_K = 3

#: Giới hạn trên/dưới của `top_k` theo §5.1.
MIN_TOP_K = 1
MAX_TOP_K = 5

#: Nhãn evidence của ảnh do người dùng tải lên (§5.5).
UPLOAD_LABEL = "IMG-U"

#: Mã `artwork_id` giả cho ảnh upload (không thuộc kho).
UPLOAD_ARTWORK_ID = "upload"


class InvalidModeError(Exception):
    """Chế độ hỏi đáp không được hỗ trợ."""

    def __init__(self, mode: str) -> None:
        super().__init__(mode)
        self.mode = mode

    def __str__(self) -> str:
        return (
            f"Chế độ {self.mode!r} không hợp lệ. "
            f"Các chế độ hợp lệ: {', '.join(SUPPORTED_MODES)}."
        )


@dataclass
class RAGRequest:
    """Đầu vào của pipeline (SYSTEM_DESIGN §5.1).

    - ``question``: câu hỏi của người dùng; có thể rỗng nếu chỉ có ảnh.
    - ``image``: ảnh upload (đường dẫn hoặc ``PIL.Image.Image``).
    - ``top_k``: số evidence đưa vào context (1..5). ``None`` nghĩa là dùng
      giá trị ``evidence.top_k`` trong config.
    - ``overrides``: ghi đè config theo từng request (UI sliders), ghi đè
      theo thứ tự §6.1 (sau mọi lớp khác).
    - ``mode``: ``rag`` (đầy đủ), ``no_rag`` hoặc ``retrieval_only``
      (hai baseline end-to-end của §8.3 bảng T2).
    """

    question: str = ""
    image: Any = None
    top_k: int | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    mode: str = MODE_RAG


@dataclass
class RAGResponse:
    """Đầu ra của pipeline (SYSTEM_DESIGN §5.1)."""

    answer: str = ""
    abstained: bool = False
    abstain_reason: str | None = None
    citations: list[str] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    query: dict[str, Any] = field(default_factory=dict)
    trace: Trace | None = None
    latency_ms: dict[str, int] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict JSON-serializable (dùng cho ``--json`` và eval)."""
        return {
            "answer": self.answer,
            "abstained": bool(self.abstained),
            "abstain_reason": self.abstain_reason,
            "citations": list(self.citations),
            "evidence": [item.to_dict() for item in self.evidence],
            "query": dict(self.query),
            "trace": self.trace.to_dict() if self.trace is not None else {},
            "latency_ms": dict(self.latency_ms),
            "tokens": dict(self.tokens),
            "detail": self.detail,
        }


@dataclass
class _Candidate:
    """Ứng viên sau rerank, gộp điểm raw của cả hai nhánh.

    `check_abstain` cần `s_final` (để R2) **và** điểm raw của từng nhánh
    (để R1); `RerankedItem` chỉ có `s_fused`/`s_final` nên phải gộp lại.
    """

    artwork_id: str
    s_fused: float = 0.0
    s_final: float = 0.0
    s_text_raw: float | None = None
    s_clip_raw: float | None = None


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Đọc một khoá của config (hỗ trợ khoá lồng ``a.b``)."""
    if cfg is None:
        return default
    getter = getattr(cfg, "get", None)
    if getter is None:
        return default
    try:
        value = getter(key, default)
    except (KeyError, TypeError):
        return default
    return default if value is None else value


def _as_float(value: Any, default: float = 0.0) -> float:
    """Ép giá trị sang float; giá trị thiếu/không hợp lệ trả ``default``."""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    """Ép giá trị sang int; giá trị thiếu/không hợp lệ trả ``default``.

    Khác với `int(value or default)`, hàm này giữ được giá trị `0` hợp lệ.
    """
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _force_utf8_stdout() -> None:
    """Ép stdout dùng UTF-8 (Windows console cp1252 không in được tiếng Việt)."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001 - stdout đặc biệt thì bỏ qua
            pass


def _resolve_image(image: Any) -> tuple[Path | None, Path | None]:
    """Chuẩn hóa ảnh upload thành đường dẫn tệp.

    Trả về ``(đường dẫn dùng để đọc, file tạm cần xoá)``. Nếu người dùng
    truyền ``PIL.Image.Image`` thì ảnh được ghi ra file tạm để các module
    (CLIP, BLIP) đọc được.
    """
    if image is None:
        return None, None
    if isinstance(image, (str, Path)):
        path = Path(str(image)).expanduser()
        return (path if path.exists() else None), None
    # Đối tượng ảnh kiểu PIL: ghi ra file tạm.
    try:
        import tempfile  # noqa: PLC0415

        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        try:
            image.convert("RGB").save(handle.name)
        finally:
            handle.close()
        return Path(handle.name), Path(handle.name)
    except Exception:  # noqa: BLE001 - ảnh không đọc được thì coi như không có ảnh
        return None, None


class _HasCaption(Exception):
    """Tín hiệu nội bộ: đã có caption VLM cho ảnh tải lên."""


def _upload_evidence(
    cfg: Config,
    image_path: Path,
    qtype: str = "",
    translated_en: str = "",
) -> EvidenceItem:
    """Dựng evidence cho ảnh do người dùng tải lên (nhãn ``IMG-U``).

    §5.5: ảnh upload không có trong kho vẫn được dùng để trả lời câu hỏi
    thị giác. Caption/VQA sinh trực tiếp trên ảnh upload; lỗi model chỉ làm
    mất phần caption/VQA, không làm sập pipeline (degrade an toàn, §3.2).

    Mọi tham số đọc từ config (`evidence.vqa`, `evidence.vqa_max_questions`,
    `evidence.vqa_low_conf`) để không hardcode (§6.1).
    """
    item = EvidenceItem(
        label=UPLOAD_LABEL,
        artwork_id=UPLOAD_ARTWORK_ID,
        title="Ảnh người dùng tải lên",
        artist="",
        date="",
        source_url="",
        image_path=str(image_path),
    )

    if str(_cfg_get(cfg, "evidence.caption_source", "blip") or "blip") == "vlm":  # T10.3
        try:
            from artrag.index.vlm_captions import VLMClient  # noqa: PLC0415

            item.caption = VLMClient(cfg).caption(Path(image_path))
        except Exception:  # noqa: BLE001 - lùi về BLIP bên dưới
            item.caption = None
    try:
        if item.caption:
            raise _HasCaption  # đã có caption VLM, bỏ qua BLIP
        from PIL import Image  # noqa: PLC0415

        from artrag.models import loaders  # noqa: PLC0415,F401 - đăng ký loader
        from artrag.models.inference import caption as generate_caption  # noqa: PLC0415
        from artrag.registry import create_registry  # noqa: PLC0415

        handle = create_registry(cfg).get(
            str(_cfg_get(cfg, "index.caption_model", "blip_cap") or "blip_cap")
        )
        with Image.open(image_path) as image:
            item.caption = str(generate_caption(handle, image.convert("RGB"))).strip()
    except _HasCaption:
        pass
    except Exception:  # noqa: BLE001 - caption là bước tùy chọn
        item.caption = None

    if bool(_cfg_get(cfg, "ocr.enabled", False)):  # T9.6: chữ đọc được trên ảnh tải lên
        from artrag.ocr.kb import ocr_text_of_image  # noqa: PLC0415

        ocr_text = ocr_text_of_image(cfg, image_path)
        if ocr_text:
            item.snippets.append({
                "chunk_id": "upload#ocr#0", "field": "ocr", "score": 1.0, "source_url": "",
                "text": f"Chữ đọc được trên ảnh tải lên (OCR, có thể sai): {ocr_text}",
            })

    vqa_enabled = bool(_cfg_get(cfg, "evidence.vqa", True))
    if not vqa_enabled:
        return item

    max_questions = _as_int(_cfg_get(cfg, "evidence.vqa_max_questions", None), 3)
    low_conf = _as_float(_cfg_get(cfg, "evidence.vqa_low_conf", None), 0.3)
    try:
        from PIL import Image  # noqa: PLC0415

        from artrag.models import loaders  # noqa: PLC0415,F401 - đăng ký loader
        from artrag.models.inference import vqa_conf  # noqa: PLC0415
        from artrag.registry import create_registry  # noqa: PLC0415

        _, by_qtype = load_vqa_prompts(cfg)
        questions = vqa_questions_for(
            qtype,
            {},
            by_qtype,
            user_question_en=translated_en if str(qtype or "").upper() == "VISUAL" else "",
        )[: max(0, max_questions)]
        if questions:
            vqa_model = str(_cfg_get(cfg, "evidence.vqa_model", "blip_vqa") or "blip_vqa")
            handle = create_registry(cfg).get(vqa_model)
            for question in questions:
                with Image.open(image_path) as image:
                    answer, confidence = vqa_conf(handle, image.convert("RGB"), question)
                item.vqa.append(
                    {
                        "q": question,
                        "a": answer,
                        "conf": round(float(confidence), 4),
                        "uncertain": bool(float(confidence) < low_conf),
                    }
                )
    except Exception:  # noqa: BLE001 - VQA là bước tùy chọn
        pass

    return item


class RAGPipeline:
    """Orchestrator của pipeline online (SYSTEM_DESIGN §5.1).

    Args:
        cfg: config đã gộp; nếu ``None`` thì nạp theo profile mặc định.
        backend: backend LLM (`LLMBackend`); dựng lazy qua `get_backend`.
        translator: bộ dịch VI→EN; dựng lazy qua `build_translator`.
        registry: `ModelRegistry` dùng chung (nạp model nhiều lần rất tốn).
        components: ghi đè từng bước của pipeline, ví dụ
            ``{"retrieve": fake_retrieve, "check_abstain": fake_abstain}``.
            Dùng để test orchestrator mà không cần GPU hay model.
    """

    def __init__(
        self,
        cfg: Config | None = None,
        backend: Any = None,
        translator: Any = None,
        registry: Any = None,
        components: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else load_config()
        self._backend = backend
        self._translator = translator
        self._registry = registry
        self.components: dict[str, Callable[..., Any]] = dict(components or {})

    # -- phụ kiện -------------------------------------------------------
    def _component(self, name: str, default: Callable[..., Any]) -> Callable[..., Any]:
        """Lấy hàm của một bước, ưu tiên bản ghi đè trong ``components``."""
        override = self.components.get(name)
        return override if override is not None else default

    @property
    def backend(self) -> Any:
        """Backend LLM (dựng lazy, không nạp model cho tới lần gọi đầu)."""
        if self._backend is None:
            from artrag.llm import get_backend  # noqa: PLC0415

            self._backend = get_backend(self.cfg)
        return self._backend

    @property
    def translator(self) -> Any:
        """Bộ dịch VI→EN (dựng lazy; ``None`` nếu cấu hình tắt dịch)."""
        if self._translator is None:
            try:
                self._translator = build_translator(self.cfg)
            except Exception:  # noqa: BLE001 - không nạp được dịch thì dùng câu gốc
                self._translator = None
        return self._translator

    def _resolve_translator(self) -> Any:
        """Bộ dịch dùng cho bước này.

        Nếu cả `build_query_plan` và `retrieve` đều được ghi đè thì không bước
        nào dùng tới bộ dịch — không nạp model dịch (tiết kiệm thời gian/VRAM).
        """
        override = self.components.get("translator")
        if override is not None:
            return override
        if "build_query_plan" in self.components and "retrieve" in self.components:
            return None
        return self.translator

    def _token_counter(self) -> Callable[[str], int] | None:
        """Hàm đếm token của backend, hoặc `None` để dùng ước lượng (§5.7)."""
        if self._backend is None and (
            "build_context" in self.components or "generate" in self.components
        ):
            # Bước đã được ghi đè → không nạp backend thật chỉ để đếm token.
            return None
        counter = getattr(self.backend, "count_tokens", None)
        return counter if callable(counter) else None

    def _generate(self, messages: list[dict[str, Any]], **gen: Any) -> Any:
        """Sinh câu trả lời bằng backend (mặc định của bước `generate`)."""
        return self.backend.generate(messages, **gen)

    def _effective_cfg(self, request: RAGRequest) -> Config:
        """Gộp ``request.overrides`` vào config (sau mọi lớp khác, §6.1)."""
        overrides = dict(request.overrides or {})
        # `top_k=None` nghĩa là "dùng giá trị trong config"; nếu có thì kẹp
        # trong [MIN_TOP_K, MAX_TOP_K] theo §5.1.
        if request.top_k is not None:
            top_k = max(MIN_TOP_K, min(MAX_TOP_K, int(request.top_k)))
            evidence = dict(overrides.get("evidence") or {})
            evidence["top_k"] = top_k
            overrides["evidence"] = evidence
        raw = self.cfg.raw if isinstance(self.cfg, Config) else dict(self.cfg or {})
        return Config(deep_merge(raw, overrides))

    # -- pipeline --------------------------------------------------------
    def answer(self, request: RAGRequest) -> RAGResponse:
        """Chạy trọn pipeline và trả về `RAGResponse` (SYSTEM_DESIGN §5.1).

        Ba chế độ (T5.5 + T5.6):

        - ``rag``: đầy đủ — retrieval → rerank → gate → evidence → context →
          prompt → LLM → hậu kiểm citation.
        - ``no_rag``: baseline chỉ có LLM (bảng T2 của §8.3).
        - ``retrieval_only``: baseline có retrieval + bằng chứng, không có LLM
          (bảng T2 của §8.3).
        """
        mode = str(request.mode or MODE_RAG).strip().lower()
        if mode not in SUPPORTED_MODES:
            raise InvalidModeError(mode)

        cfg = self._effective_cfg(request)
        trace = Trace(
            config_hash=config_hash(cfg),
            profile=str(_cfg_get(cfg, "profile", "") or ""),
        )
        question = str(request.question or "").strip()
        image_path, temp_path = _resolve_image(request.image)
        has_image = image_path is not None
        if has_image and not question:
            # Chỉ có ảnh, không có câu hỏi: dùng câu hỏi mặc định để pipeline
            # vẫn nhận diện được tranh và LLM có việc cụ thể để trả lời.
            question = str(
                _cfg_get(cfg, "upload.default_question", "")
                or "Đây là bức tranh nào? Cho biết tên tranh, họa sĩ và năm sáng tác."
            )

        try:
            if mode == MODE_NO_RAG:
                response = self._run_no_rag(cfg, trace, question)
            elif mode == MODE_RETRIEVAL_ONLY:
                response = self._run_retrieval_only(
                    cfg, trace, question, image_path, has_image
                )
            else:
                response = self._run(
                    request, cfg, trace, question, image_path, has_image
                )
        except Exception as exc:  # noqa: BLE001 - bước bắt buộc hỏng → ERROR (§6.5)
            response = self._error_response(trace, exc)
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:  # noqa: BLE001 - không xoá được file tạm thì bỏ qua
                    pass
        if response.trace is not None:
            self._fill_models(response.trace)
        return response

    @staticmethod
    def _error_response(trace: Trace, exc: BaseException) -> RAGResponse:
        """Trả `RAGResponse` lỗi thân thiện cho bước bắt buộc hỏng (§6.5)."""
        trace.abstain["post"] = {"abstained": True, "reason": REASON_ERROR}
        return RAGResponse(
            answer=(
                "Xin lỗi, hệ thống không xử lý được câu hỏi này lúc này. "
                "Vui lòng thử lại sau."
            ),
            abstained=True,
            abstain_reason=REASON_ERROR,
            detail=f"{type(exc).__name__}: {exc}"[:500],
            trace=trace,
        )

    def _do_query_plan(
        self,
        cfg: Config,
        trace: Trace,
        question: str,
        has_image: bool,
        translator: Any,
    ) -> Any:
        """Bước 1 — query plan (§5.2). Dùng chung cho cả 3 chế độ."""
        plan_fn = self._component("build_query_plan", build_query_plan)
        with trace.step("query_plan") as step:
            try:
                titles = load_kb_titles(cfg)
            except Exception:  # noqa: BLE001 - thiếu KB thì bỏ qua title boost
                titles = []
            plan = plan_fn(
                question,
                cfg=cfg,
                translator=translator,
                has_image=has_image,
                kb_titles=titles,
            )
            step.set_info(qtype=plan.qtype, lang=plan.lang)
        return plan

    def _do_retrieve(
        self,
        cfg: Config,
        trace: Trace,
        question: str,
        image_path: Path | None,
        plan: Any,
        translator: Any,
    ) -> list[Any]:
        """Bước 2 — truy xuất lai (§5.3). Dùng chung cho `rag` và `retrieval_only`."""
        retrieve_fn = self._component("retrieve", retrieve)
        extra: dict[str, Any] = {}
        if image_path is not None and bool(_cfg_get(cfg, "ocr.enabled", False)):
            # T9.6: chữ trên ảnh tải lên (nhãn/biển tên) khớp tên tranh trong kho -> boost.
            from artrag.ocr.kb import identify_by_ocr  # noqa: PLC0415

            ident = identify_by_ocr(cfg, image_path)
            trace.abstain["ocr"] = {"text": ident["text"], "artwork_id": ident["artwork_id"], "score": ident["score"]}
            if ident["artwork_id"]:
                extra["title_artwork_id"] = ident["artwork_id"]
        with trace.step("retrieve") as step:
            retrieved = retrieve_fn(
                cfg,
                question,
                image_path=image_path,
                plan=plan,
                translator=translator,
                **extra,
            )
            step.set_info(candidates=len(getattr(retrieved, "items", []) or []))
        return list(getattr(retrieved, "items", []) or [])

    def _do_rerank(
        self,
        cfg: Config,
        trace: Trace,
        items: Sequence[Any],
        plan: Any,
        question: str,
    ) -> Any:
        """Bước 3 — rerank BLIP-ITM (§5.4). Dùng chung cho `rag` và `retrieval_only`."""
        rerank_fn = self._component("rerank", rerank_items)
        reranked: Any = None
        with trace.step("rerank", required=False) as step:
            reranked = rerank_fn(
                cfg,
                items,
                clip_text=plan.clip_text,
                qtype=plan.qtype,
                mode=str(_cfg_get(cfg, "rerank.mode", "visual_only") or "visual_only"),
                has_question=bool(question),
            )
            step.set_info(
                skipped=bool(getattr(reranked, "skipped", True)),
                reason=str(getattr(reranked, "reason", "") or ""),
            )
        return reranked

    def _do_gate(
        self,
        cfg: Config,
        trace: Trace,
        candidates: Sequence[Any],
        plan: Any,
        has_image: bool,
    ) -> Any:
        """Bước 4 — cổng từ chối (§5.5). Dùng chung cho `rag` và `retrieval_only`."""
        load_fields_fn = self._component("load_field_values", load_field_values)
        abstain_fn = self._component("check_abstain", check_abstain)
        with trace.step("abstain_gate") as step:
            field_values = load_fields_fn(
                cfg, [candidate.artwork_id for candidate in candidates[:2]]
            )
            max_raw_img = self._max_clip_raw(candidates)
            # Luôn tính tín hiệu của cổng (kể cả khi `abstain.enabled=false`)
            # để hiệu chỉnh ngưỡng offline (T8.2).
            signals = compute_gate_signals(
                candidates,
                qtype=plan.qtype,
                field_values=field_values,
                has_uploaded_image=has_image,
                max_raw_img=max_raw_img,
            )
            decision = abstain_fn(
                candidates,
                qtype=plan.qtype,
                field_values=field_values,
                tau_text=_as_float(_cfg_get(cfg, "abstain.tau_text", 0.45), 0.45),
                tau_clip=_as_float(_cfg_get(cfg, "abstain.tau_clip", 0.24), 0.24),
                tau_img=_as_float(_cfg_get(cfg, "abstain.tau_img", 0.85), 0.85),
                delta=_as_float(_cfg_get(cfg, "abstain.delta", 0.05), 0.05),
                enabled=bool(_cfg_get(cfg, "abstain.enabled", True)),
                has_uploaded_image=has_image,
                max_raw_img=max_raw_img,
            )
            step.set_info(
                abstained=bool(getattr(decision, "abstained", False)),
                rule=str(getattr(decision, "rule", "") or ""),
                reason=str(getattr(decision, "reason", "") or ""),
            )
        trace.abstain = {
            "gate": decision.to_dict() if hasattr(decision, "to_dict") else dict(decision),
            "post": None,
            "signals": signals,
        }
        return decision

    @staticmethod
    def _set_query_trace(trace: Trace, response: RAGResponse, plan: Any, question: str) -> None:
        """Ghi thông tin truy vấn vào trace và response (§5.1)."""
        trace.query = {
            "raw": question,
            "lang": plan.lang,
            "qtype": plan.qtype,
            "translated_en": plan.translated_en,
            "clip_text": plan.clip_text,
            "matched_title": plan.matched_title,
        }
        response.query = dict(trace.query)

    def _run(
        self,
        request: RAGRequest,
        cfg: Config,
        trace: Trace,
        question: str,
        image_path: Path | None,
        has_image: bool,
    ) -> RAGResponse:
        """Thân của `answer()`, tách riêng để dễ đọc và dễ test."""
        response = RAGResponse(trace=trace)
        translator = self._resolve_translator()

        # -- 1. Query plan (§5.2) ----------------------------------------
        plan = self._do_query_plan(cfg, trace, question, has_image, translator)
        self._set_query_trace(trace, response, plan, question)

        # -- 2. Truy xuất lai (§5.3) -------------------------------------
        items = self._do_retrieve(cfg, trace, question, image_path, plan, translator)

        # -- 3. Rerank BLIP-ITM (§5.4) -----------------------------------
        reranked = self._do_rerank(cfg, trace, items, plan, question)

        candidates = self._merge_candidates(items, reranked)

        # -- 4. Cổng từ chối (§5.5) — chạy trước khi dựng evidence ------
        decision = self._do_gate(cfg, trace, candidates, plan, has_image)

        if bool(getattr(decision, "abstained", False)):
            # Dừng sớm: không dựng evidence, không dựng context, không gọi LLM.
            response.answer = STANDARD_DECLINE_VI
            response.abstained = True
            response.abstain_reason = str(getattr(decision, "reason", "") or "") or None
            response.detail = str(getattr(decision, "detail", "") or "")
            response.latency_ms = self._latency_ms(trace)
            return response

        # -- 5. Evidence (§5.6) ------------------------------------------
        evidence_fn = self._component("build_evidence", build_evidence)
        evidence_items: list[EvidenceItem] = []
        with trace.step("evidence", required=False) as step:
            evidence_result = evidence_fn(
                cfg,
                question,
                qtype=plan.qtype,
                translated_en=plan.translated_en,
                items=items,
                reranked=reranked,
            )
            evidence_items = list(getattr(evidence_result, "items", []) or [])
            step.set_info(count=len(evidence_items))
        if has_image and image_path is not None:
            evidence_items.append(
                self._component(
                    "upload_evidence",
                    _upload_evidence,
                )(
                    cfg,
                    image_path,
                    plan.qtype,
                    plan.translated_en,
                )
            )
        response.evidence = evidence_items

        # -- 6. Context (§5.7) ------------------------------------------
        context_fn = self._component("build_context", build_context)
        with trace.step("context") as step:
            context = context_fn(
                evidence_items,
                max_tokens=_as_int(_cfg_get(cfg, "context.max_tokens", None), 1500),
                counter=self._token_counter(),
                max_snippet_words=_as_int(
                    _cfg_get(cfg, "context.max_snippet_words", None), 120
                ),
                query=question,
            )
            step.set_info(tokens=int(getattr(context, "tokens", 0) or 0))

        # -- 7. Prompt (§5.8) --------------------------------------------
        prompt_fn = self._component("render_prompt", render_prompt)
        prompt_name = str(_cfg_get(cfg, "llm.prompt", "grounded_vi_v1") or "grounded_vi_v1")
        with trace.step("prompt") as step:
            prompt = prompt_fn(
                prompt_name,
                context=str(getattr(context, "text", "") or ""),
                question=question,
            )
            gen = self._merge_gen(prompt, cfg)
            step.set_info(prompt=prompt_name, messages=len(prompt.messages))

        # -- 8. Sinh câu trả lời (§6.3) ----------------------------------
        generate_fn = self._component("generate", self._generate)
        result: Any = None
        with trace.step("generate", required=False) as step:
            # Bước này `required=False`: lỗi backend không được làm sập
            # pipeline mà phải trả `abstain_reason=ERROR` (§5.10). Khi lỗi,
            # `Trace.step` ghi `status="degraded"` và `info["error"]`.
            result = generate_fn(prompt.messages, **gen)
            answer_text = str(getattr(result, "text", "") or "")
            trace.raw_llm_answer = answer_text
            response.tokens = {
                "prompt": int(getattr(result, "prompt_tokens", 0) or 0),
                "completion": int(getattr(result, "completion_tokens", 0) or 0),
                "total": int(getattr(result, "total_tokens", 0) or 0),
            }
            step.set_info(
                latency_ms=int(getattr(result, "latency_ms", 0) or 0),
                cached=bool(getattr(result, "cached", False)),
            )

        if result is None:
            # Lỗi backend: đọc lại thông tin lỗi do `Trace.step` ghi.
            info = dict(trace.steps[-1].get("info", {}) or {}) if trace.steps else {}
            error = str(info.get("error", "") or "lỗi không xác định")
            trace.abstain["post"] = {"abstained": True, "reason": REASON_ERROR}
            response.answer = (
                "Xin lỗi, hệ thống không sinh được câu trả lời lúc này. "
                "Vui lòng thử lại sau."
            )
            response.abstained = True
            response.abstain_reason = REASON_ERROR
            response.detail = error
            response.latency_ms = self._latency_ms(trace)
            return response

        # -- 9. Hậu kiểm citation (§5.9) ---------------------------------
        citations_fn = self._component("check_citations", check_citations)
        valid_labels = [item.label for item in evidence_items]
        with trace.step("citations") as step:
            cite_kwargs: dict[str, Any] = {}
            # Sửa citation tất định (§5.9, 2026-12-03): chỉ truyền tham số khi
            # bật, để các thành phần thay thế cũ không cần biết tới chúng.
            if bool(_cfg_get(cfg, "citations.repair", False)):
                cite_kwargs = {
                    "repair": True,
                    "repair_min_ratio": float(
                        _cfg_get(cfg, "citations.repair_min_ratio", 90) or 90
                    ),
                    "repair_refs": [
                        {
                            "label": item.label,
                            "title": getattr(item, "title", "") or "",
                            "artist": getattr(item, "artist", "") or "",
                            "artwork_id": getattr(item, "artwork_id", "") or "",
                        }
                        for item in evidence_items
                    ],
                }
            checked = citations_fn(
                answer_text,
                valid_labels=valid_labels,
                force_on_no_citation=bool(
                    _cfg_get(cfg, "abstain.force_on_no_citation", True)
                ),
                **cite_kwargs,
            )
            step.set_info(citations=len(getattr(checked, "citations", []) or []))
        trace.invalid_citations = list(getattr(checked, "invalid_citations", []) or [])
        trace.uncited_sentences = int(getattr(checked, "uncited_sentences", 0) or 0)
        repair_info = (getattr(checked, "trace", None) or {}).get("citation_repair")
        if isinstance(repair_info, dict):
            trace.citation_repair = repair_info
        trace.abstain["post"] = {
            "abstained": bool(getattr(checked, "abstained", False)),
            "reason": str(getattr(checked, "reason", "") or ""),
        }

        response.answer = str(getattr(checked, "text", "") or "")
        response.citations = list(getattr(checked, "citations", []) or [])
        response.abstained = bool(getattr(checked, "abstained", False))
        response.abstain_reason = str(getattr(checked, "reason", "") or "") or None

        # -- 9b. Luật R6 CONTRADICTION (T9.2, mặc định tắt) -----------------
        if not response.abstained and bool(_cfg_get(cfg, "contradiction.enabled", False)):
            from artrag.pipeline.contradiction import (  # noqa: PLC0415
                REASON_CONTRADICTION,
                check_contradictions,
                make_contra_fn,
            )

            with trace.step("contradiction", required=False) as step:
                contra = check_contradictions(
                    response.answer,
                    [item.to_dict() for item in evidence_items],
                    self._component("contra_fn", make_contra_fn(cfg)),
                    tau=_as_float(_cfg_get(cfg, "contradiction.tau", 0.8), 0.8),
                    mode=str(_cfg_get(cfg, "contradiction.mode", "drop") or "drop"),
                )
                step.set_info(flagged=len(contra.flagged))
            trace.abstain["contradiction"] = contra.to_trace()
            if contra.abstained:
                response.answer = STANDARD_DECLINE_VI
                response.citations = []
                response.abstained = True
                response.abstain_reason = REASON_CONTRADICTION
            elif contra.flagged and contra.text:
                response.answer = contra.text
                response.citations = sorted(set(parse_citations(contra.text)))
        response.latency_ms = self._latency_ms(trace)
        return response

    def _run_no_rag(
        self,
        cfg: Config,
        trace: Trace,
        question: str,
    ) -> RAGResponse:
        """Chế độ baseline ``no_rag`` (§8.3 bảng T2).

        Chỉ có LLM: **không** retrieval, **không** evidence, **không** citation.
        Prompt là ``no_rag_vi`` (dặn "nếu không chắc hãy nói không biết"). Chế độ
        này đo được mức độ bịa của LLM khi không có bằng chứng nào.

        Vì không có evidence nên **không** chạy hậu kiểm citation: mọi nhãn
        ``[IMG-xx]`` mà LLM tự bịa ra đều không hợp lệ và sẽ bị xoá.
        """
        response = RAGResponse(trace=trace)
        translator = self._resolve_translator()

        # -- 1. Query plan (§5.2) — chỉ để lấy qtype cho trace ------------
        plan = self._do_query_plan(cfg, trace, question, False, translator)
        self._set_query_trace(trace, response, plan, question)

        # -- 2. Prompt (§5.8) — không có bằng chứng ------------------------
        prompt_fn = self._component("render_prompt", render_prompt)
        prompt_name = no_rag_prompt_name(cfg)
        with trace.step("prompt") as step:
            prompt = prompt_fn(
                prompt_name,
                context="",
                question=question,
            )
            gen = self._merge_gen(prompt, cfg)
            step.set_info(prompt=prompt_name, messages=len(prompt.messages))

        # -- 3. Sinh câu trả lời (§6.3) ------------------------------------
        generate_fn = self._component("generate", self._generate)
        result: Any = None
        with trace.step("generate", required=False) as step:
            result = generate_fn(prompt.messages, **gen)
            answer_text = str(getattr(result, "text", "") or "")
            trace.raw_llm_answer = answer_text
            response.tokens = {
                "prompt": int(getattr(result, "prompt_tokens", 0) or 0),
                "completion": int(getattr(result, "completion_tokens", 0) or 0),
                "total": int(getattr(result, "total_tokens", 0) or 0),
            }
            step.set_info(
                latency_ms=int(getattr(result, "latency_ms", 0) or 0),
                cached=bool(getattr(result, "cached", False)),
            )

        if result is None:
            info = dict(trace.steps[-1].get("info", {}) or {}) if trace.steps else {}
            error = str(info.get("error", "") or "lỗi không xác định")
            trace.abstain["post"] = {"abstained": True, "reason": REASON_ERROR}
            response.answer = (
                "Xin lỗi, hệ thống không sinh được câu trả lời lúc này. "
                "Vui lòng thử lại sau."
            )
            response.abstained = True
            response.abstain_reason = REASON_ERROR
            response.detail = error
            response.latency_ms = self._latency_ms(trace)
            return response

        # Không có evidence ⇒ không có citation hợp lệ nào.
        trace.abstain["post"] = {"abstained": False, "reason": ""}
        response.answer = answer_text
        response.evidence = []
        response.citations = []
        response.abstained = False
        response.abstain_reason = None
        response.latency_ms = self._latency_ms(trace)
        return response

    def _run_retrieval_only(
        self,
        cfg: Config,
        trace: Trace,
        question: str,
        image_path: Path | None,
        has_image: bool,
    ) -> RAGResponse:
        """Chế độ baseline ``retrieval_only`` (§8.3 bảng T2).

        Có retrieval + rerank + cổng từ chối, nhưng **không** có LLM: câu trả
        lời là tóm tắt ``overview`` của tác phẩm top-1 kèm nhãn ``[IMG-01]``.

        - Cổng từ chối vẫn chạy (§5.5): câu ngoài kho báo "không biết" thay
          vì trả top-1 bất kỳ — đồng thời cho phép so sánh abstention F1 giữa
          các hệ thống.
        - Evidence table đầy đủ (top-K) vẫn được trả về trong
          ``RAGResponse.evidence`` để so sánh được với full RAG.
        - Nhãn ``[IMG-01]`` do chính hàm dựng tạo ra nên **không** cần hậu
          kiểm citation.
        """
        response = RAGResponse(trace=trace)
        translator = self._resolve_translator()

        # -- 1-3. Query plan → retrieve → rerank --------------------------
        plan = self._do_query_plan(cfg, trace, question, has_image, translator)
        self._set_query_trace(trace, response, plan, question)
        items = self._do_retrieve(cfg, trace, question, image_path, plan, translator)
        reranked = self._do_rerank(cfg, trace, items, plan, question)
        candidates = self._merge_candidates(items, reranked)

        # -- 4. Cổng từ chối (§5.5) — dừng sớm nếu không đủ bằng chứng ----
        decision = self._do_gate(cfg, trace, candidates, plan, has_image)
        if bool(getattr(decision, "abstained", False)):
            response.answer = STANDARD_DECLINE_VI
            response.abstained = True
            response.abstain_reason = str(getattr(decision, "reason", "") or "") or None
            response.detail = str(getattr(decision, "detail", "") or "")
            trace.abstain["post"] = {"abstained": True, "reason": ""}
            response.latency_ms = self._latency_ms(trace)
            return response

        # -- 5. Evidence (§5.6) — giữ nguyên để evidence table đầy đủ -----
        evidence_fn = self._component("build_evidence", build_evidence)
        evidence_items: list[EvidenceItem] = []
        with trace.step("evidence", required=False) as step:
            evidence_result = evidence_fn(
                cfg,
                question,
                qtype=plan.qtype,
                translated_en=plan.translated_en,
                items=items,
                reranked=reranked,
            )
            evidence_items = list(getattr(evidence_result, "items", []) or [])
            step.set_info(count=len(evidence_items))
        if has_image and image_path is not None:
            # Ảnh người dùng tải lên cũng là một evidence (nhãn `IMG-U`),
            # giống hệt mode `rag` — để evidence table của hai chế độ
            # so sánh được với nhau ở bảng T2 (§8.3).
            evidence_items.append(
                self._component(
                    "upload_evidence",
                    _upload_evidence,
                )(
                    cfg,
                    image_path,
                    plan.qtype,
                    plan.translated_en,
                )
            )
        response.evidence = evidence_items

        # -- 6. Câu trả lời từ top-1 (không có LLM) ------------------------
        max_words = _as_int(_cfg_get(cfg, "context.max_snippet_words", None), 120)
        with trace.step("summary") as step:
            answer = summarize_top1(evidence_items, max_snippet_words=max_words)
            step.set_info(chars=len(answer))
        trace.abstain["post"] = {"abstained": False, "reason": ""}
        response.answer = answer
        # Nhãn lấy từ evidence top-1 thật (thường là `IMG-01`, nhưng có thể là
        # `IMG-U` nếu ảnh người dùng tải lên đứng đầu) → mọi citation sinh ra
        # đều hợp lệ với evidence table (§5.9).
        response.citations = [top1_label(evidence_items)] if answer else []
        response.abstained = False
        response.abstain_reason = None
        response.latency_ms = self._latency_ms(trace)
        return response

    # -- trợ giúp --------------------------------------------------------
    @staticmethod
    def _merge_candidates(items: Sequence[Any], reranked: Any) -> list[_Candidate]:
        """Gộp ứng viên sau rerank với điểm raw của từng nhánh."""
        raw_by_id: dict[str, Any] = {}
        for item in items or []:
            artwork_id = str(getattr(item, "artwork_id", "") or "")
            if artwork_id:
                raw_by_id[artwork_id] = item

        candidates: list[_Candidate] = []
        ranked_items = list(getattr(reranked, "items", []) or [])
        if ranked_items:
            for ranked in ranked_items:
                artwork_id = str(getattr(ranked, "artwork_id", "") or "")
                source = raw_by_id.get(artwork_id)
                candidates.append(
                    _Candidate(
                        artwork_id=artwork_id,
                        s_fused=_as_float(getattr(ranked, "s_fused", 0.0)),
                        s_final=_as_float(getattr(ranked, "s_final", 0.0)),
                        s_text_raw=getattr(source, "s_text_raw", None),
                        s_clip_raw=getattr(source, "s_clip_raw", None),
                    )
                )
        else:
            for artwork_id, source in raw_by_id.items():
                candidates.append(
                    _Candidate(
                        artwork_id=artwork_id,
                        s_fused=_as_float(getattr(source, "s_fused", 0.0)),
                        s_final=_as_float(getattr(source, "s_fused", 0.0)),
                        s_text_raw=getattr(source, "s_text_raw", None),
                        s_clip_raw=getattr(source, "s_clip_raw", None),
                    )
                )
        return candidates

    @staticmethod
    def _max_clip_raw(candidates: Sequence[_Candidate]) -> float:
        """Điểm raw lớn nhất của nhánh CLIP (dùng cho luật R1 với ảnh upload)."""
        best = 0.0
        for candidate in candidates:
            value = _as_float(candidate.s_clip_raw, 0.0)
            if value > best:
                best = value
        return best

    @staticmethod
    def _merge_gen(prompt: Any, cfg: Config) -> dict[str, Any]:
        """Gộp tham số sinh: mặc định của prompt rồi `llm.gen` trong config."""
        gen: dict[str, Any] = {}
        gen.update(getattr(prompt, "gen", {}) or {})
        gen.update(dict(_cfg_get(cfg, "llm.gen", {}) or {}))
        return gen

    @staticmethod
    def _latency_ms(trace: Trace) -> dict[str, int]:
        """Thu thập thời gian từng bước từ trace (§6.6)."""
        return {str(step["name"]): int(step["ms"]) for step in trace.steps}

    def _fill_models(self, trace: Trace) -> None:
        """Ghi thông tin model đã nạp vào trace (nếu có registry)."""
        try:
            if self._registry is None:
                from artrag.registry import create_registry  # noqa: PLC0415

                self._registry = create_registry(self.cfg)
            stats = self._registry.stats()
            trace.models = dict(stats.get("models", {}) or {})
            measured = stats.get("vram_measured_mb")
            if measured is not None:
                trace.vram_peak_mb = float(measured)
        except Exception:  # noqa: BLE001 - trace model là thông tin phụ
            pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Bộ tham số cho ``python -m artrag.pipeline.rag``."""
    parser = argparse.ArgumentParser(
        prog="python -m artrag.pipeline.rag",
        description="Hỏi đáp RAG có dẫn chứng (SYSTEM_DESIGN §5.1).",
    )
    parser.add_argument("question", nargs="?", default="", help="câu hỏi của người dùng")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="số evidence đưa vào context (1..5; mặc định lấy từ config)",
    )
    parser.add_argument(
        "--mode",
        default=MODE_RAG,
        help=(
            "chế độ hỏi đáp: "
            f"{', '.join(SUPPORTED_MODES)} "
            "(no_rag = chỉ LLM; retrieval_only = có bằng chứng nhưng không LLM)"
        ),
    )
    parser.add_argument("--backend", default=None, help="backend LLM (vd. hf_local, groq)")
    parser.add_argument("--prompt", default=None, help="tên file prompt trong configs/prompts")
    parser.add_argument("--image", default=None, help="đường dẫn ảnh tải lên (nếu có)")
    parser.add_argument("--no-vqa", action="store_true", help="tắt bước VQA")
    parser.add_argument("--json", action="store_true", help="in toàn bộ RAGResponse dạng JSON")
    parser.add_argument("--profile", default=None, help="profile config (mặc định: local)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="ghi đè config, vd. --set retrieval.top_n=20",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào của ``python -m artrag.pipeline.rag``."""
    _force_utf8_stdout()
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(profile=args.profile, overrides=args.overrides)
    if args.no_vqa:
        cfg.raw.setdefault("evidence", {})["vqa"] = False
    if args.prompt:
        cfg.raw.setdefault("llm", {})["prompt"] = str(args.prompt)
    if args.backend:
        cfg.raw.setdefault("llm", {})["backend"] = str(args.backend)

    question = str(args.question or "")
    if not question and not args.image:
        print("Cần cung cấp câu hỏi hoặc --image.")
        return 2

    mode = str(args.mode or MODE_RAG).strip().lower()
    if mode not in SUPPORTED_MODES:
        print(
            f"Chế độ {mode!r} không hợp lệ. "
            f"Các chế độ hợp lệ: {', '.join(SUPPORTED_MODES)}."
        )
        return 2

    pipeline = RAGPipeline(cfg)
    request = RAGRequest(
        question=question,
        image=args.image,
        top_k=None if args.top_k is None else int(args.top_k),
        mode=mode,
    )
    try:
        response = pipeline.answer(request)
    except Exception as exc:  # noqa: BLE001 - báo lỗi thân thiện cho CLI
        print(f"LỖI: {type(exc).__name__}: {exc}")
        return 1

    if args.json:
        print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print("=== Trả lời ===")
    print(response.answer)
    print()
    if response.abstained:
        print(f"Trạng thái: TỪ CHỐI — lý do: {response.abstain_reason or '-'}")
        if response.detail:
            print(f"Chi tiết: {response.detail}")
    else:
        print(f"Trạng thái: CÓ DẪN CHỨNG — citation: {', '.join(response.citations) or '-'}")
    print()
    print("=== Evidence ===")
    print(format_evidence_table(response.evidence))
    if response.trace is not None:
        print()
        print("=== Trace ===")
        print(response.trace.summary())
        print(f"Tổng: {response.trace.total_ms} ms")
    print(f"Token: {response.tokens.get('total', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
