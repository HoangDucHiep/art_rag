# -*- coding: utf-8 -*-
"""Kiểm thử thuần cho orchestrator `artrag.pipeline.rag` (T5.5, SYSTEM_DESIGN §5.1).

Toàn bộ kiểm thử dùng `components=` giả và config cô lập trong `tmp_path` —
không nạp model thật, không đọc `data/`, không gọi mạng.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from artrag.config import Config
from artrag.llm.base import LLMResult
from artrag.pipeline.abstain import STANDARD_DECLINE_VI, AbstainDecision
from artrag.pipeline.citations import CitationResult
from artrag.pipeline.evidence import EvidenceItem
from artrag.pipeline.rag import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    MIN_TOP_K,
    MODE_NO_RAG,
    MODE_RAG,
    MODE_RETRIEVAL_ONLY,
    PENDING_MODES,
    REASON_ERROR,
    SUPPORTED_MODES,
    UPLOAD_LABEL,
    InvalidModeError,
    RAGPipeline,
    RAGRequest,
    RAGResponse,
    _upload_evidence,
    build_arg_parser,
    main,
)
from artrag.trace import Trace


def make_retrieved_item(
    artwork_id: str = "art_01",
    s_fused: float = 0.85,
    s_clip_raw: float | None = 0.32,
    s_text_raw: float | None = 0.78,
    title: str = "Bến thuyền",
    artist: str = "Nguyễn Văn A",
) -> SimpleNamespace:
    """Tạo item giả đầu ra của bước `retrieve`."""
    return SimpleNamespace(
        artwork_id=artwork_id,
        s_fused=s_fused,
        s_clip_raw=s_clip_raw,
        s_text_raw=s_text_raw,
        title=title,
        artist=artist,
    )


def make_reranked_item(
    artwork_id: str = "art_01",
    s_fused: float = 0.85,
    s_final: float = 0.91,
    s_itm: float = 0.94,
) -> SimpleNamespace:
    """Tạo item giả đầu ra của bước `rerank`."""
    return SimpleNamespace(
        artwork_id=artwork_id,
        s_fused=s_fused,
        s_final=s_final,
        s_itm=s_itm,
    )


class FakeBackend:
    """Backend LLM giả không nạp model."""

    def __init__(self, answer_text: str = "Tác phẩm do Nguyễn Văn A vẽ [IMG-01].") -> None:
        self.answer_text = answer_text
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    def generate(self, messages: list[dict[str, Any]], **gen: Any) -> LLMResult:
        self.calls.append((messages, gen))
        return LLMResult(
            text=self.answer_text,
            prompt_tokens=20,
            completion_tokens=10,
            latency_ms=15,
        )

    def count_tokens(self, text: str) -> int:
        return len(str(text).split())


class FakeRegistry:
    """Registry giả tránh khởi tạo `ModelRegistry` thật."""

    def stats(self) -> dict[str, Any]:
        return {"models": {}, "vram_measured_mb": None}


def make_test_config(tmp_path: Path, extra: dict[str, Any] | None = None) -> Config:
    """Tạo `Config` tối giản trỏ `paths` vào `tmp_path`, không chạm `data/` thật."""
    data: dict[str, Any] = {
        "profile": "test_local",
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "results_dir": str(tmp_path / "results"),
        },
        "abstain": {
            "enabled": True,
            "tau_text": 0.45,
            "tau_clip": 0.24,
            "tau_img": 0.85,
            "delta": 0.05,
            "force_on_no_citation": True,
        },
        "context": {
            "max_tokens": 1500,
            "max_snippet_words": 120,
        },
        "llm": {
            "prompt": "grounded_vi_v1",
            "gen": {"temperature": 0},
        },
        "rerank": {
            "mode": "visual_only",
        },
    }
    if extra:
        for key, value in extra.items():
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                data[key] = {**data[key], **value}
            else:
                data[key] = value
    return Config(data)


@pytest.fixture
def fake_components() -> dict[str, Any]:
    """Bộ `components` giả đầy đủ cho 9 bước pipeline + upload evidence."""
    retrieved_items = [
        make_retrieved_item("art_01", s_fused=0.85, s_clip_raw=0.32, s_text_raw=0.78),
        make_retrieved_item("art_02", s_fused=0.60, s_clip_raw=0.20, s_text_raw=0.55),
    ]
    reranked_items = [
        make_reranked_item("art_01", s_fused=0.85, s_final=0.91, s_itm=0.94),
        make_reranked_item("art_02", s_fused=0.60, s_final=0.62, s_itm=0.63),
    ]
    evidence_items = [
        EvidenceItem(
            label="IMG-01",
            artwork_id="art_01",
            title="Bến thuyền",
            artist="Nguyễn Văn A",
            date="1920",
        ),
        EvidenceItem(
            label="IMG-02",
            artwork_id="art_02",
            title="Chiều thu",
            artist="Trần Văn B",
            date="1930",
        ),
    ]

    def fake_plan(
        text: str,
        cfg: Config | None = None,
        translator: Any = None,
        has_image: bool = False,
        kb_titles: list[str] | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            lang="vi",
            qtype="ARTIST",
            translated_en="Who painted the boat?",
            clip_text="boat painting",
            matched_title=None,
        )

    def fake_retrieve(
        cfg: Config,
        question: str,
        image_path: Path | None = None,
        plan: Any = None,
        translator: Any = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(items=list(retrieved_items))

    def fake_rerank(
        cfg: Config,
        items: list[Any],
        clip_text: str = "",
        qtype: str = "",
        mode: str = "visual_only",
        has_question: bool = True,
    ) -> SimpleNamespace:
        return SimpleNamespace(items=list(reranked_items), skipped=False, reason="")

    def fake_build_evidence(
        cfg: Config,
        query: str,
        qtype: str = "",
        translated_en: str = "",
        items: list[Any] | None = None,
        reranked: Any = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(items=list(evidence_items))

    def fake_load_field_values(cfg: Config, artwork_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {aid: {"artist_name": f"Tác giả {aid}"} for aid in artwork_ids}

    def fake_check_abstain(candidates: list[Any], **kwargs: Any) -> AbstainDecision:
        return AbstainDecision(
            abstained=False,
            reason="",
            detail="",
            rule="",
            trace={"checked": len(candidates)},
        )

    def fake_build_context(
        items: list[EvidenceItem],
        max_tokens: int = 1500,
        counter: Any = None,
        max_snippet_words: int = 120,
        query: str = "",
    ) -> SimpleNamespace:
        return SimpleNamespace(
            text='[IMG-01] "Bến thuyền" — Nguyễn Văn A, 1920',
            tokens=14,
        )

    def fake_render_prompt(
        name: str,
        context: str = "",
        question: str = "",
    ) -> SimpleNamespace:
        return SimpleNamespace(
            messages=[
                {"role": "system", "content": "Chỉ dùng bằng chứng."},
                {"role": "user", "content": f"{context}\n{question}"},
            ],
            gen={"temperature": 0, "max_new_tokens": 256},
        )

    def fake_generate(messages: list[dict[str, Any]], **gen: Any) -> LLMResult:
        return LLMResult(
            text="Bức tranh được vẽ bởi Nguyễn Văn A [IMG-01].",
            prompt_tokens=25,
            completion_tokens=12,
            latency_ms=18,
            cached=False,
        )

    def fake_check_citations(
        text: str,
        valid_labels: list[str] | None = None,
        force_on_no_citation: bool = True,
    ) -> CitationResult:
        return CitationResult(
            text=text,
            citations=["IMG-01"],
            invalid_citations=[],
            uncited_sentences=0,
            abstained=False,
            reason="",
            trace={"valid_labels": list(valid_labels or [])},
        )

    def fake_upload_evidence(
        cfg: Config,
        image_path: Path,
        qtype: str = "",
        translated_en: str = "",
    ) -> EvidenceItem:
        return EvidenceItem(
            label=UPLOAD_LABEL,
            artwork_id="upload",
            title="Ảnh người dùng tải lên",
            image_path=str(image_path),
            caption="a painting of a boat",
        )

    return {
        "build_query_plan": fake_plan,
        "retrieve": fake_retrieve,
        "rerank": fake_rerank,
        "build_evidence": fake_build_evidence,
        "load_field_values": fake_load_field_values,
        "check_abstain": fake_check_abstain,
        "build_context": fake_build_context,
        "render_prompt": fake_render_prompt,
        "generate": fake_generate,
        "check_citations": fake_check_citations,
        "upload_evidence": fake_upload_evidence,
    }


def make_pipeline(
    tmp_path: Path,
    components: dict[str, Any],
    extra_cfg: dict[str, Any] | None = None,
    backend: FakeBackend | None = None,
) -> RAGPipeline:
    """Dựng `RAGPipeline` cô lập hoàn toàn khỏi GPU và ổ đĩa thật."""
    return RAGPipeline(
        cfg=make_test_config(tmp_path, extra_cfg),
        backend=backend or FakeBackend(),
        translator=object(),
        registry=FakeRegistry(),
        components=components,
    )


# ---------------------------------------------------------------------------
# A. Hợp đồng dữ liệu
# ---------------------------------------------------------------------------


def test_rag_request_defaults() -> None:
    """Kiểm tra giá trị mặc định của `RAGRequest`."""
    request = RAGRequest()
    assert request.question == ""
    assert request.image is None
    assert request.top_k is None
    assert request.mode == MODE_RAG
    assert request.overrides == {}


def test_rag_response_to_dict_is_json_serializable_and_has_keys() -> None:
    """`RAGResponse().to_dict()` phải serialize được sang JSON và đủ khoá."""
    response = RAGResponse(
        answer="Nguyễn Văn A [IMG-01].",
        abstained=False,
        abstain_reason=None,
        citations=["IMG-01"],
        evidence=[EvidenceItem(label="IMG-01", artwork_id="art_01", title="Bến thuyền")],
        query={"lang": "vi", "qtype": "ARTIST"},
        trace=None,
        latency_ms={"query_plan": 1},
        tokens={"prompt": 10, "completion": 5, "total": 15},
        detail="",
    )
    payload = response.to_dict()
    expected_keys = {
        "answer",
        "abstained",
        "abstain_reason",
        "citations",
        "evidence",
        "query",
        "trace",
        "latency_ms",
        "tokens",
        "detail",
    }
    assert set(payload.keys()) == expected_keys
    assert isinstance(payload["evidence"], list)
    assert isinstance(payload["evidence"][0], dict)
    assert isinstance(payload["trace"], dict)
    encoded = json.dumps(payload, ensure_ascii=False)
    assert "Nguyễn Văn A" in encoded


def test_rag_response_to_dict_with_real_trace() -> None:
    """`RAGResponse.to_dict()` khi có `Trace` thật phải trả đủ 12 khoá của §6.6."""
    trace = Trace(config_hash="abc123", profile="local")
    trace.query = {"lang": "vi", "qtype": "ARTIST"}
    with trace.step("query_plan") as step:
        step.set_info(lang="vi")

    payload = RAGResponse(trace=trace).to_dict()
    assert isinstance(payload["trace"], dict)
    assert len(payload["trace"]["steps"]) == 1
    assert payload["trace"]["steps"][0]["name"] == "query_plan"
    assert payload["trace"]["query"] == {"lang": "vi", "qtype": "ARTIST"}
    assert isinstance(payload["trace"]["total_ms"], int)
    assert set(payload["trace"].keys()) == {
        "request_id",
        "config_hash",
        "profile",
        "query",
        "steps",
        "models",
        "vram_peak_mb",
        "total_ms",
        "abstain",
        "invalid_citations",
        "uncited_sentences",
        "raw_llm_answer",
    }
    json.dumps(payload, ensure_ascii=False)


def test_rag_response_to_dict_with_none_trace() -> None:
    """`RAGResponse.to_dict()` khi `trace=None` phải trả `trace == {}`."""
    payload = RAGResponse(trace=None).to_dict()
    assert payload["trace"] == {}


# ---------------------------------------------------------------------------
# B. Thứ tự bước pipeline
# ---------------------------------------------------------------------------


def test_pipeline_executes_nine_steps_in_order(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Pipeline phải chạy đủ 9 bước theo đúng thứ tự trong `trace.steps`."""
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?"))

    assert response.trace is not None
    step_names = [step["name"] for step in response.trace.steps]
    assert step_names == [
        "query_plan",
        "retrieve",
        "rerank",
        "abstain_gate",
        "evidence",
        "context",
        "prompt",
        "generate",
        "citations",
    ]


def test_trace_query_contains_plan_fields(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`trace.query` phải lưu đủ `lang`, `qtype`, `translated_en`, `clip_text` từ query plan."""
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?"))

    assert response.trace is not None
    assert response.trace.query["lang"] == "vi"
    assert response.trace.query["qtype"] == "ARTIST"
    assert response.trace.query["translated_en"] == "Who painted the boat?"
    assert response.trace.query["clip_text"] == "boat painting"


def test_response_query_matches_trace_query(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`response.query` phải khớp hoàn toàn với `trace.query`."""
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?"))

    assert response.trace is not None
    assert response.query == response.trace.query


# ---------------------------------------------------------------------------
# C. Cổng từ chối (§5.5)
# ---------------------------------------------------------------------------


def test_abstain_gate_triggered_returns_standard_decline(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi `check_abstain` từ chối (`LOW_SCORE`), trả câu từ chối chuẩn tiếng Việt."""
    fake_components["check_abstain"] = lambda candidates, **kwargs: AbstainDecision(
        abstained=True,
        reason="LOW_SCORE",
        detail="Điểm thấp hơn ngưỡng",
        rule="R1",
        trace={"max_raw_text": 0.1},
    )
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Bức tranh không có trong kho?"))

    assert response.abstained is True
    assert response.abstain_reason == "LOW_SCORE"
    assert response.answer == STANDARD_DECLINE_VI


def test_abstain_gate_triggered_skips_context_prompt_and_generate(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi cổng từ chối khớp, tuyệt đối không gọi `build_context`, `render_prompt`, `generate`."""
    fake_components["check_abstain"] = lambda candidates, **kwargs: AbstainDecision(
        abstained=True,
        reason="LOW_SCORE",
        rule="R1",
    )

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Không được gọi bước sau khi cổng từ chối đã dừng sớm.")

    fake_components["build_evidence"] = fail_if_called
    fake_components["build_context"] = fail_if_called
    fake_components["render_prompt"] = fail_if_called
    fake_components["generate"] = fail_if_called

    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Câu hỏi ngoài phạm vi"))

    assert response.abstained is True
    assert response.trace is not None
    assert [step["name"] for step in response.trace.steps] == [
        "query_plan",
        "retrieve",
        "rerank",
        "abstain_gate",
    ]


def test_abstain_gate_triggered_records_trace_abstain_gate(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi cổng từ chối khớp, `trace.abstain['gate']` ghi `abstained=True` và `reason` đúng."""
    fake_components["check_abstain"] = lambda candidates, **kwargs: AbstainDecision(
        abstained=True,
        reason="AMBIGUOUS",
        detail="Hai ứng viên sát điểm",
        rule="R2",
    )
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ tác phẩm này?"))

    assert response.trace is not None
    assert response.trace.abstain["gate"] is not None
    assert response.trace.abstain["gate"]["abstained"] is True
    assert response.trace.abstain["gate"]["reason"] == "AMBIGUOUS"
    assert response.trace.abstain["post"] is None


def test_abstain_gate_not_triggered_continues_pipeline(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi `check_abstain` trả `abstained=False`, pipeline chạy hết và `response.abstained is False`."""
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ bức Bến thuyền?"))

    assert response.abstained is False
    assert response.abstain_reason is None
    assert "Nguyễn Văn A" in response.answer


def test_abstain_gate_receives_config_thresholds_and_qtype(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Kiểm tra đúng các tham số cổng từ chối được đọc từ `abstain.*` trong `Config`."""
    captured: dict[str, Any] = {}

    def spy_check_abstain(candidates: list[Any], **kwargs: Any) -> AbstainDecision:
        captured.update(kwargs)
        return AbstainDecision(abstained=False)

    fake_components["check_abstain"] = spy_check_abstain
    pipeline = make_pipeline(
        tmp_path,
        fake_components,
        extra_cfg={
            "abstain": {
                "enabled": False,
                "tau_text": 0.51,
                "tau_clip": 0.29,
                "tau_img": 0.88,
                "delta": 0.07,
            }
        },
    )
    pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?"))

    assert captured["qtype"] == "ARTIST"
    assert captured["tau_text"] == pytest.approx(0.51)
    assert captured["tau_clip"] == pytest.approx(0.29)
    assert captured["tau_img"] == pytest.approx(0.88)
    assert captured["delta"] == pytest.approx(0.07)
    assert captured["enabled"] is False


def test_abstain_gate_receives_has_uploaded_image_flag(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`has_uploaded_image` phải là `True` khi có ảnh tồn tại và `False` khi không có ảnh."""
    seen_flags: list[bool] = []

    def spy_check_abstain(candidates: list[Any], **kwargs: Any) -> AbstainDecision:
        seen_flags.append(bool(kwargs["has_uploaded_image"]))
        return AbstainDecision(abstained=False)

    fake_components["check_abstain"] = spy_check_abstain
    pipeline = make_pipeline(tmp_path, fake_components)

    img_file = tmp_path / "upload.jpg"
    img_file.write_bytes(b"fake-jpeg")

    pipeline.answer(RAGRequest(question="Tranh vẽ gì?", image=None))
    pipeline.answer(RAGRequest(question="Tranh vẽ gì?", image=str(img_file)))

    assert seen_flags == [False, True]


def test_image_only_request_uses_default_question(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Chỉ có ảnh, không có câu hỏi: pipeline dùng `upload.default_question`."""
    seen_questions: list[str] = []
    original_plan = fake_components["build_query_plan"]

    def spy_plan(question: str, *args: Any, **kwargs: Any) -> Any:
        seen_questions.append(question)
        return original_plan(question, *args, **kwargs)

    fake_components["build_query_plan"] = spy_plan
    pipeline = make_pipeline(tmp_path, fake_components)
    img_file = tmp_path / "upload.jpg"
    img_file.write_bytes(b"fake-jpeg")

    pipeline.answer(RAGRequest(question="", image=str(img_file)))
    pipeline.answer(RAGRequest(question="Ai vẽ?", image=str(img_file)))

    assert seen_questions[0]  # câu hỏi mặc định, không rỗng
    assert seen_questions[1] == "Ai vẽ?"


def test_load_field_values_only_queries_top_two_artwork_ids(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`load_field_values` chỉ được hỏi tối đa 2 `artwork_id` đầu tiên."""
    three_retrieved = [
        make_retrieved_item("art_01", s_fused=0.9, s_clip_raw=0.35, s_text_raw=0.8),
        make_retrieved_item("art_02", s_fused=0.8, s_clip_raw=0.30, s_text_raw=0.7),
        make_retrieved_item("art_03", s_fused=0.7, s_clip_raw=0.25, s_text_raw=0.6),
    ]
    three_reranked = [
        make_reranked_item("art_01", s_fused=0.9, s_final=0.95),
        make_reranked_item("art_02", s_fused=0.8, s_final=0.82),
        make_reranked_item("art_03", s_fused=0.7, s_final=0.70),
    ]
    queried_ids: list[list[str]] = []

    fake_components["retrieve"] = lambda *args, **kwargs: SimpleNamespace(items=three_retrieved)
    fake_components["rerank"] = lambda *args, **kwargs: SimpleNamespace(
        items=three_reranked, skipped=False, reason=""
    )

    def spy_load_fields(cfg: Config, artwork_ids: list[str]) -> dict[str, Any]:
        queried_ids.append(list(artwork_ids))
        return {}

    fake_components["load_field_values"] = spy_load_fields
    pipeline = make_pipeline(tmp_path, fake_components)
    pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?"))

    assert queried_ids == [["art_01", "art_02"]]


def test_check_abstain_receives_merged_candidates_scores(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Ứng viên gửi tới `check_abstain` phải lấy `s_final` từ rerank và điểm raw từ retrieve."""
    captured_candidates: list[Any] = []

    def spy_check_abstain(candidates: list[Any], **kwargs: Any) -> AbstainDecision:
        captured_candidates.extend(candidates)
        return AbstainDecision(abstained=False)

    fake_components["check_abstain"] = spy_check_abstain
    pipeline = make_pipeline(tmp_path, fake_components)
    pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?"))

    assert len(captured_candidates) == 2
    first = captured_candidates[0]
    assert first.artwork_id == "art_01"
    assert first.s_final == pytest.approx(0.91)
    assert first.s_text_raw == pytest.approx(0.78)
    assert first.s_clip_raw == pytest.approx(0.32)


def test_abstain_gate_receives_max_raw_img_from_candidates(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`max_raw_img` phải bằng điểm raw lớn nhất của nhánh CLIP trong ứng viên."""
    seen_values: list[float] = []

    def spy_check_abstain(candidates: list[Any], **kwargs: Any) -> AbstainDecision:
        seen_values.append(float(kwargs["max_raw_img"]))
        return AbstainDecision(abstained=False)

    fake_components["check_abstain"] = spy_check_abstain
    pipeline = make_pipeline(tmp_path, fake_components)
    pipeline.answer(RAGRequest(question="Tranh vẽ gì?"))

    # Ứng viên giả có `s_clip_raw` lớn nhất là 0.32.
    assert seen_values == [pytest.approx(0.32)]


def test_candidates_fallback_to_s_fused_when_rerank_returns_no_items(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi rerank không trả ứng viên nào, `s_final` phải lấy từ `s_fused` của retrieve."""
    captured_candidates: list[Any] = []

    def spy_check_abstain(candidates: list[Any], **kwargs: Any) -> AbstainDecision:
        captured_candidates.extend(candidates)
        return AbstainDecision(abstained=False)

    fake_components["rerank"] = lambda *args, **kwargs: SimpleNamespace(
        items=[], skipped=True, reason="degraded: lỗi model"
    )
    fake_components["check_abstain"] = spy_check_abstain
    pipeline = make_pipeline(tmp_path, fake_components)
    pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert len(captured_candidates) == 2
    assert captured_candidates[0].artwork_id == "art_01"
    assert captured_candidates[0].s_final == pytest.approx(0.85)
    assert captured_candidates[0].s_fused == pytest.approx(0.85)
    assert captured_candidates[0].s_text_raw == pytest.approx(0.78)
    assert captured_candidates[0].s_clip_raw == pytest.approx(0.32)


# ---------------------------------------------------------------------------
# D. Citation (§5.9)
# ---------------------------------------------------------------------------


def test_check_citations_receives_valid_labels_including_upload(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`check_citations` nhận đúng `valid_labels` của mọi evidence (kể cả `IMG-U`)."""
    seen_labels: list[str] = []

    def spy_check_citations(
        text: str,
        valid_labels: list[str] | None = None,
        force_on_no_citation: bool = True,
    ) -> CitationResult:
        seen_labels.extend(valid_labels or [])
        return CitationResult(text=text, citations=["IMG-01"])

    fake_components["check_citations"] = spy_check_citations
    pipeline = make_pipeline(tmp_path, fake_components)

    img_file = tmp_path / "query.png"
    img_file.write_bytes(b"fake-png")
    pipeline.answer(RAGRequest(question="Màu sắc trong tranh?", image=img_file))

    assert seen_labels == ["IMG-01", "IMG-02", UPLOAD_LABEL]


def test_response_citations_come_from_check_citations(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`response.citations` phải lấy từ kết quả trả về của `check_citations`."""
    fake_components["check_citations"] = lambda text, **kwargs: CitationResult(
        text="Kết quả đã kiểm [IMG-02].",
        citations=["IMG-02"],
    )
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert response.citations == ["IMG-02"]
    assert response.answer == "Kết quả đã kiểm [IMG-02]."


def test_check_citations_receives_force_on_no_citation_from_config(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`force_on_no_citation` phải đọc đúng từ `abstain.force_on_no_citation` trong config."""
    seen_values: list[bool] = []

    def spy_check_citations(
        text: str,
        valid_labels: list[str] | None = None,
        force_on_no_citation: bool = True,
    ) -> CitationResult:
        seen_values.append(force_on_no_citation)
        return CitationResult(text=text, citations=["IMG-01"])

    fake_components["check_citations"] = spy_check_citations
    pipeline = make_pipeline(
        tmp_path,
        fake_components,
        extra_cfg={"abstain": {"force_on_no_citation": False}},
    )
    pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert seen_values == [False]


def test_check_citations_force_on_no_citation_true_from_config(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`force_on_no_citation=True` (mặc định) cũng phải được truyền nguyên vẹn xuống."""
    seen_values: list[bool] = []

    def spy_check_citations(
        text: str,
        valid_labels: list[str] | None = None,
        force_on_no_citation: bool = True,
    ) -> CitationResult:
        seen_values.append(force_on_no_citation)
        return CitationResult(text=text, citations=["IMG-01"])

    fake_components["check_citations"] = spy_check_citations
    pipeline = make_pipeline(
        tmp_path,
        fake_components,
        extra_cfg={"abstain": {"force_on_no_citation": True}},
    )
    pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert seen_values == [True]


def test_trace_records_invalid_citations_and_uncited_sentences(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`trace.invalid_citations` và `trace.uncited_sentences` phải ghi đúng từ `check_citations`."""
    fake_components["check_citations"] = lambda text, **kwargs: CitationResult(
        text="Câu đã bỏ nhãn sai.",
        citations=["IMG-01"],
        invalid_citations=["[IMG-99]"],
        uncited_sentences=2,
    )
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert response.trace is not None
    assert response.trace.invalid_citations == ["[IMG-99]"]
    assert response.trace.uncited_sentences == 2


def test_trace_abstain_post_records_citation_decision(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`trace.abstain['post']` phải ghi kết quả hậu kiểm citation (`abstained`, `reason`)."""
    fake_components["check_citations"] = lambda text, **kwargs: CitationResult(
        text=STANDARD_DECLINE_VI,
        citations=[],
        abstained=True,
        reason="NO_VALID_CITATION",
    )
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert response.trace is not None
    assert response.trace.abstain["post"] == {
        "abstained": True,
        "reason": "NO_VALID_CITATION",
    }
    assert response.abstained is True
    assert response.abstain_reason == "NO_VALID_CITATION"


def test_trace_raw_llm_answer_preserves_original_text(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`trace.raw_llm_answer` phải giữ nguyên câu gốc của LLM, không phải câu đã sửa citation."""
    raw_text = "Câu trả lời gốc có nhãn sai [IMG-99]."
    cleaned_text = STANDARD_DECLINE_VI

    fake_components["generate"] = lambda messages, **gen: LLMResult(
        text=raw_text,
        prompt_tokens=10,
        completion_tokens=6,
    )
    fake_components["check_citations"] = lambda text, **kwargs: CitationResult(
        text=cleaned_text,
        citations=[],
        invalid_citations=["[IMG-99]"],
        abstained=True,
        reason="NO_VALID_CITATION",
    )

    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert response.trace is not None
    assert response.trace.raw_llm_answer == raw_text
    assert response.answer == cleaned_text


# ---------------------------------------------------------------------------
# E. Lỗi backend (§5.10)
# ---------------------------------------------------------------------------


def test_generate_error_returns_friendly_abstain_without_raising(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi `generate` ném lỗi, pipeline không raise, trả từ chối `REASON_ERROR` thân thiện."""

    def failing_generate(messages: list[dict[str, Any]], **gen: Any) -> LLMResult:
        raise RuntimeError("Mất kết nối tới backend LLM")

    fake_components["generate"] = failing_generate
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?"))

    assert response.abstained is True
    assert response.abstain_reason == REASON_ERROR
    assert response.answer.strip() != ""
    assert "RuntimeError" in response.detail
    assert response.trace is not None
    assert response.trace.abstain["post"] == {"abstained": True, "reason": REASON_ERROR}


def test_generate_error_marks_step_degraded_in_trace(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi `generate` lỗi, bước `generate` trong `trace.steps` phải có `status == 'degraded'`."""

    def failing_generate(messages: list[dict[str, Any]], **gen: Any) -> LLMResult:
        raise RuntimeError("Lỗi backend")

    fake_components["generate"] = failing_generate
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?"))

    assert response.trace is not None
    gen_steps = [step for step in response.trace.steps if step["name"] == "generate"]
    assert len(gen_steps) == 1
    assert gen_steps[0]["status"] == "degraded"


# ---------------------------------------------------------------------------
# F. Cấu hình & overrides (§6.1)
# ---------------------------------------------------------------------------


def test_request_overrides_merged_into_effective_config(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`request.overrides` phải ghi đè được cấu hình (vd. `context.max_tokens = 42`)."""
    seen_max_tokens: list[int] = []

    def spy_build_context(
        items: list[EvidenceItem],
        max_tokens: int = 1500,
        **kwargs: Any,
    ) -> SimpleNamespace:
        seen_max_tokens.append(max_tokens)
        return SimpleNamespace(text="ngữ cảnh ngắn", tokens=5)

    fake_components["build_context"] = spy_build_context
    pipeline = make_pipeline(tmp_path, fake_components)
    pipeline.answer(
        RAGRequest(
            question="Ai vẽ?",
            overrides={"context": {"max_tokens": 42}},
        )
    )

    assert seen_max_tokens == [42]


def test_top_k_negative_and_overflow_clamped_to_bounds(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`top_k` âm hoặc vượt trần phải bị kẹp vào `[MIN_TOP_K, MAX_TOP_K]` trong `evidence.top_k`."""
    seen_top_k: list[int] = []

    def spy_build_evidence(cfg: Config, query: str, **kwargs: Any) -> SimpleNamespace:
        seen_top_k.append(int(cfg.get("evidence.top_k")))
        return SimpleNamespace(items=[EvidenceItem(label="IMG-01", artwork_id="art_01")])

    fake_components["build_evidence"] = spy_build_evidence
    pipeline = make_pipeline(tmp_path, fake_components)

    pipeline.answer(RAGRequest(question="Ai vẽ?", top_k=-5))
    pipeline.answer(RAGRequest(question="Ai vẽ?", top_k=99))

    assert seen_top_k == [MIN_TOP_K, MAX_TOP_K]


def test_top_k_zero_clamped_to_min_top_k(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`top_k=0` phải bị kẹp về `MIN_TOP_K` (1) và truyền qua `evidence.top_k`."""
    seen_top_k: list[int] = []

    def spy_build_evidence(cfg: Config, query: str, **kwargs: Any) -> SimpleNamespace:
        seen_top_k.append(int(cfg.get("evidence.top_k")))
        return SimpleNamespace(items=[EvidenceItem(label="IMG-01", artwork_id="art_01")])

    fake_components["build_evidence"] = spy_build_evidence
    pipeline = make_pipeline(tmp_path, fake_components)
    pipeline.answer(RAGRequest(question="Ai vẽ?", top_k=0))

    assert seen_top_k == [MIN_TOP_K]


def test_trace_records_config_hash_and_profile(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`trace.config_hash` phải khác rỗng và `trace.profile` khớp cấu hình."""
    pipeline = make_pipeline(
        tmp_path,
        fake_components,
        extra_cfg={"profile": "eval_ci"},
    )
    response = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert response.trace is not None
    assert isinstance(response.trace.config_hash, str)
    assert len(response.trace.config_hash) > 0
    assert response.trace.profile == "eval_ci"


def test_invalid_mode_raises_invalid_mode_error(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Chế độ không hợp lệ phải ném `InvalidModeError` với thông điệp tiếng Việt."""
    pipeline = make_pipeline(tmp_path, fake_components)
    with pytest.raises(InvalidModeError) as exc_info:
        pipeline.answer(RAGRequest(question="Ai vẽ?", mode="abc"))
    assert "abc" in str(exc_info.value)


def test_no_pending_modes_after_t5_6() -> None:
    """T5.6 đã hỗ trợ hết các baseline ⇒ không còn chế độ "chờ" nào."""
    assert PENDING_MODES == ()
    assert MODE_NO_RAG in SUPPORTED_MODES
    assert MODE_RETRIEVAL_ONLY in SUPPORTED_MODES


# ---------------------------------------------------------------------------
# G. Ảnh upload (`IMG-U`)
# ---------------------------------------------------------------------------


def test_uploaded_image_appends_img_u_evidence(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi request có `image` tồn tại, evidence có thêm item nhãn `IMG-U`."""
    img_file = tmp_path / "painting.jpg"
    img_file.write_bytes(b"fake-image-bytes")

    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Trong ảnh có gì?", image=img_file))

    labels = [item.label for item in response.evidence]
    assert UPLOAD_LABEL in labels
    assert labels[-1] == UPLOAD_LABEL


def test_uploaded_image_includes_img_u_in_valid_labels(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi có ảnh upload, `check_citations` nhận `valid_labels` chứa `IMG-U`."""
    captured_valid_labels: list[str] = []

    def spy_check_citations(
        text: str,
        valid_labels: list[str] | None = None,
        force_on_no_citation: bool = True,
    ) -> CitationResult:
        captured_valid_labels.extend(valid_labels or [])
        return CitationResult(text=text, citations=[UPLOAD_LABEL])

    fake_components["check_citations"] = spy_check_citations
    img_file = tmp_path / "painting.png"
    img_file.write_bytes(b"fake-png-bytes")

    pipeline = make_pipeline(tmp_path, fake_components)
    pipeline.answer(RAGRequest(question="Mô tả ảnh này?", image=str(img_file)))

    assert UPLOAD_LABEL in captured_valid_labels


def test_no_uploaded_image_has_no_img_u_evidence(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Khi không có ảnh upload, không có evidence nào mang nhãn `IMG-U`."""
    pipeline = make_pipeline(tmp_path, fake_components)
    response = pipeline.answer(RAGRequest(question="Ai vẽ bức Bến thuyền?", image=None))

    assert all(item.label != UPLOAD_LABEL for item in response.evidence)


# ---------------------------------------------------------------------------
# G2. Evidence ảnh upload thật (`_upload_evidence`)
# ---------------------------------------------------------------------------


def _make_png(path: Path) -> Path:
    """Tạo một file PNG hợp lệ (1x1) để test đọc ảnh."""
    from PIL import Image

    Image.new("RGB", (2, 2), color=(10, 20, 30)).save(path)
    return path


def test_upload_evidence_reads_caption_and_vqa_from_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_upload_evidence` thật phải sinh caption và VQA theo cấu hình."""
    from artrag.models import inference as inference_mod

    caption_calls: list[str] = []
    vqa_calls: list[str] = []

    def fake_caption(handle: Any, image: Any) -> str:
        caption_calls.append("ok")
        return "một bức tranh"

    def fake_vqa_conf(handle: Any, image: Any, question: str) -> tuple[str, float]:
        vqa_calls.append(question)
        return ("trả lời", 0.42)

    monkeypatch.setattr(inference_mod, "caption", fake_caption)
    monkeypatch.setattr(inference_mod, "vqa_conf", fake_vqa_conf)
    monkeypatch.setattr(
        "artrag.registry.create_registry",
        lambda cfg: SimpleNamespace(get=lambda name: object()),
    )

    img_path = _make_png(tmp_path / "upload.png")
    cfg = make_test_config(
        tmp_path,
        {"evidence": {"vqa": True, "vqa_max_questions": 2, "vqa_low_conf": 0.5}},
    )
    item = _upload_evidence(cfg, img_path, "VISUAL", "what is depicted?")

    assert item.label == UPLOAD_LABEL
    assert item.artwork_id == "upload"
    assert item.caption == "một bức tranh"
    assert len(item.vqa) == 2
    assert item.vqa[0]["conf"] == pytest.approx(0.42)
    assert item.vqa[0]["uncertain"] is True


def test_upload_evidence_skips_vqa_when_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Khi `evidence.vqa=False` thì không sinh VQA cho ảnh upload."""
    from artrag.models import inference as inference_mod

    vqa_calls: list[str] = []

    def fake_caption(handle: Any, image: Any) -> str:
        return "một bức tranh"

    def fake_vqa_conf(handle: Any, image: Any, question: str) -> tuple[str, float]:
        vqa_calls.append(question)
        return ("trả lời", 0.9)

    monkeypatch.setattr(inference_mod, "caption", fake_caption)
    monkeypatch.setattr(inference_mod, "vqa_conf", fake_vqa_conf)
    monkeypatch.setattr(
        "artrag.registry.create_registry",
        lambda cfg: SimpleNamespace(get=lambda name: object()),
    )

    img_path = _make_png(tmp_path / "upload.png")
    cfg = make_test_config(tmp_path, {"evidence": {"vqa": False}})
    item = _upload_evidence(cfg, img_path, "VISUAL", "what is depicted?")

    assert vqa_calls == []
    assert item.vqa == []
    assert item.caption == "một bức tranh"


def test_upload_evidence_degrades_when_model_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lỗi model không được làm sập evidence ảnh upload (degrade an toàn)."""
    from artrag.models import inference as inference_mod

    def failing_caption(handle: Any, image: Any) -> str:
        raise RuntimeError("OOM")

    def failing_vqa(handle: Any, image: Any, question: str) -> tuple[str, float]:
        raise RuntimeError("OOM")

    monkeypatch.setattr(inference_mod, "caption", failing_caption)
    monkeypatch.setattr(inference_mod, "vqa_conf", failing_vqa)
    monkeypatch.setattr(
        "artrag.registry.create_registry",
        lambda cfg: SimpleNamespace(get=lambda name: object()),
    )

    img_path = _make_png(tmp_path / "upload.png")
    cfg = make_test_config(tmp_path)
    item = _upload_evidence(cfg, img_path, "VISUAL", "what is depicted?")

    assert item.label == UPLOAD_LABEL
    assert item.caption is None
    assert item.vqa == []


# ---------------------------------------------------------------------------
# H. CLI
# ---------------------------------------------------------------------------


def test_build_arg_parser_defaults() -> None:
    """`build_arg_parser()` phải có mặc định `mode='rag'`, `top_k=None`, `json=False`."""
    parser = build_arg_parser()
    args = parser.parse_args(["Ai vẽ bức tranh này?"])
    assert args.mode == MODE_RAG
    assert args.top_k is None
    assert args.json is False


def test_cli_pending_mode_no_rag_is_supported_now(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """T5.6: `--mode no_rag` đã được hỗ trợ ⇒ CLI chạy thật, trả mã thoát 0."""
    called = False

    class RecordingPipeline:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal called
            called = True

        def answer(self, request: Any) -> Any:
            return RAGResponse(answer="Không biết.", trace=Trace())

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path))
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", RecordingPipeline)

    exit_code = main(["--mode", "no_rag", "Ai vẽ bức tranh này?"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert called is True
    assert "Không biết." in captured.out


def test_cli_pending_mode_retrieval_only_is_supported_now(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """T5.6: `--mode retrieval_only` đã được hỗ trợ ⇒ CLI chạy thật, trả mã thoát 0."""

    class RecordingPipeline:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def answer(self, request: Any) -> Any:
            return RAGResponse(answer="Bến thuyền [IMG-01].", trace=Trace())

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path))
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", RecordingPipeline)

    exit_code = main(["--mode", "retrieval_only", "Ai vẽ bức tranh này?"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "[IMG-01]" in captured.out


def test_cli_invalid_mode_returns_exit_2_without_running_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Mode không hợp lệ phải trả mã thoát 2 và không khởi chạy `RAGPipeline`."""
    called = False

    class ForbiddenPipeline:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal called
            called = True
            raise AssertionError("Không được khởi tạo RAGPipeline khi mode sai.")

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path))
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", ForbiddenPipeline)

    exit_code = main(["--mode", "abc", "Ai vẽ bức tranh này?"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert called is False
    assert "abc" in captured.out


def test_cli_empty_args_returns_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`main([])` khi thiếu cả câu hỏi và `--image` phải trả mã thoát 2."""
    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path))

    exit_code = main([])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "câu hỏi" in captured.out.lower()


def test_cli_json_outputs_valid_json_with_answer_and_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`main(['--json', ...])` với pipeline giả phải in JSON hợp lệ có `answer` và `trace`."""
    fixed_trace = Trace(config_hash="hash1234", profile="test_local")
    with fixed_trace.step("query_plan") as step:
        step.set_info(lang="vi")

    fixed_response = RAGResponse(
        answer="Tác giả là Nguyễn Văn A [IMG-01].",
        abstained=False,
        citations=["IMG-01"],
        evidence=[EvidenceItem(label="IMG-01", artwork_id="art_01", title="Bến thuyền")],
        query={"lang": "vi", "qtype": "ARTIST"},
        trace=fixed_trace,
        latency_ms={"query_plan": 1},
        tokens={"prompt": 10, "completion": 5, "total": 15},
    )

    class StubPipeline:
        def __init__(self, cfg: Config) -> None:
            self.cfg = cfg

        def answer(self, request: RAGRequest) -> RAGResponse:
            return fixed_response

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path))
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", StubPipeline)

    exit_code = main(["--json", "Ai vẽ bức Bến thuyền?"])
    captured = capsys.readouterr()

    assert exit_code == 0
    data = json.loads(captured.out)
    assert data["answer"] == "Tác giả là Nguyễn Văn A [IMG-01]."
    assert isinstance(data["trace"], dict)
    assert data["trace"]["config_hash"] == "hash1234"
    assert data["citations"] == ["IMG-01"]


def test_cli_flags_are_applied_to_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--no-vqa`, `--prompt` và `--backend` phải được ghi vào config truyền cho pipeline."""
    captured: dict[str, Config] = {}

    class StubPipeline:
        def __init__(self, cfg: Config) -> None:
            captured["cfg"] = cfg

        def answer(self, request: RAGRequest) -> RAGResponse:
            return RAGResponse(answer="ok", trace=None)

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path))
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", StubPipeline)

    exit_code = main(
        [
            "--no-vqa",
            "--prompt",
            "grounded_vi_v2",
            "--backend",
            "groq",
            "Ai vẽ bức tranh này?",
        ]
    )
    capsys.readouterr()

    assert exit_code == 0
    cfg = captured["cfg"]
    assert cfg.get("evidence.vqa") is False
    assert cfg.get("llm.prompt") == "grounded_vi_v2"
    assert cfg.get("llm.backend") == "groq"


def test_cli_top_k_is_passed_to_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--top-k` phải được truyền vào `RAGRequest.top_k`."""
    captured: dict[str, RAGRequest] = {}

    class StubPipeline:
        def __init__(self, cfg: Config) -> None:
            pass

        def answer(self, request: RAGRequest) -> RAGResponse:
            captured["request"] = request
            return RAGResponse(answer="ok", trace=None)

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path))
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", StubPipeline)

    exit_code = main(["--top-k", "5", "Ai vẽ bức tranh này?"])
    capsys.readouterr()

    assert exit_code == 0
    assert captured["request"].top_k == 5


def test_cli_without_top_k_leaves_config_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Không truyền `--top-k` thì `RAGRequest.top_k` phải là `None` (giữ giá trị config)."""
    captured: dict[str, RAGRequest] = {}

    class StubPipeline:
        def __init__(self, cfg: Config) -> None:
            pass

        def answer(self, request: RAGRequest) -> RAGResponse:
            captured["request"] = request
            return RAGResponse(answer="ok", trace=None)

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path))
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", StubPipeline)

    exit_code = main(["Ai vẽ bức tranh này?"])
    capsys.readouterr()

    assert exit_code == 0
    assert captured["request"].top_k is None


# ---------------------------------------------------------------------------
# I. Lỗi bước bắt buộc (§6.5)
# ---------------------------------------------------------------------------


def test_required_step_failure_returns_error_response(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Bước bắt buộc hỏng phải trả `RAGResponse` lỗi thay vì raise (§6.5)."""

    def failing_plan(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Thiếu KB")

    fake_components["build_query_plan"] = failing_plan
    pipeline = make_pipeline(tmp_path, fake_components)

    response = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert response.abstained is True
    assert response.abstain_reason == REASON_ERROR
    assert response.answer != ""
    assert "RuntimeError" in response.detail


def test_required_step_failure_records_trace_abstain_post(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Lỗi bước bắt buộc phải được ghi trong `trace.abstain['post']`."""

    def failing_retrieve(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Index hỏng")

    fake_components["retrieve"] = failing_retrieve
    pipeline = make_pipeline(tmp_path, fake_components)

    response = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert response.trace is not None
    assert response.trace.abstain["post"] == {"abstained": True, "reason": REASON_ERROR}


def test_required_step_failure_does_not_break_other_requests(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Một request lỗi không được làm hỏng request sau đó trên cùng pipeline."""
    original_plan = fake_components["build_query_plan"]

    def failing_plan(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Lỗi tạm thời")

    fake_components["build_query_plan"] = failing_plan
    pipeline = make_pipeline(tmp_path, fake_components)

    failed = pipeline.answer(RAGRequest(question="Ai vẽ?"))
    assert failed.abstained is True

    # `RAGPipeline` sao chép `components` lúc khởi tạo nên phải sửa trong
    # chính pipeline, không sửa dict gốc.
    pipeline.components["build_query_plan"] = original_plan
    good = pipeline.answer(RAGRequest(question="Ai vẽ?"))
    assert good.abstained is False


def test_each_request_gets_a_fresh_trace(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """Mỗi request phải có trace riêng, không dùng lại trace của request trước."""
    original_plan = fake_components["build_query_plan"]

    def failing_plan(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Lỗi tạm thời")

    fake_components["build_query_plan"] = failing_plan
    pipeline = make_pipeline(tmp_path, fake_components)

    failed = pipeline.answer(RAGRequest(question="Ai vẽ?"))
    pipeline.components["build_query_plan"] = original_plan
    good = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert failed.trace is not None
    assert good.trace is not None
    assert good.trace is not failed.trace
    assert good.trace.request_id != failed.trace.request_id
    # Trace của request thành công phải sạch: đủ 9 bước, tất cả `status == "ok"`.
    step_names = [step["name"] for step in good.trace.steps]
    assert step_names == [
        "query_plan",
        "retrieve",
        "rerank",
        "abstain_gate",
        "evidence",
        "context",
        "prompt",
        "generate",
        "citations",
    ]
    assert all(step["status"] == "ok" for step in good.trace.steps)


# ---------------------------------------------------------------------------
# J. `top_k` lấy từ config (§5.1)
# ---------------------------------------------------------------------------


def test_top_k_none_keeps_config_value(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`top_k=None` phải giữ nguyên `evidence.top_k` của config, không ghi đè."""
    seen_top_k: list[int] = []

    def spy_build_evidence(cfg: Config, query: str, **kwargs: Any) -> SimpleNamespace:
        seen_top_k.append(int(cfg.get("evidence.top_k")))
        return SimpleNamespace(items=[EvidenceItem(label="IMG-01", artwork_id="art_01")])

    fake_components["build_evidence"] = spy_build_evidence
    pipeline = make_pipeline(
        tmp_path,
        fake_components,
        extra_cfg={"evidence": {"top_k": 5}},
    )
    pipeline.answer(RAGRequest(question="Ai vẽ?", top_k=None))

    assert seen_top_k == [5]


def test_gate_signals_logged_even_when_gate_disabled(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`abstain.enabled=false` vẫn ghi `trace.abstain['signals']` để hiệu chỉnh offline."""
    pipeline = make_pipeline(tmp_path, fake_components, extra_cfg={"abstain": {"enabled": False}})
    response = pipeline.answer(RAGRequest(question="Ai vẽ tác phẩm này?"))

    assert response.trace is not None
    signals = response.trace.abstain["signals"]
    for key in (
        "qtype", "max_raw_text", "max_raw_clip", "max_raw_img", "s_final_top1",
        "s_final_top2", "gap", "r2_applicable", "r3_applicable", "r3_missing",
    ):
        assert key in signals
    assert signals["max_raw_img"] is None
    assert signals["max_raw_text"] >= 0.0
    json.dumps(response.trace.abstain)


def test_repair_kwargs_passed_only_when_enabled(
    tmp_path: Path,
    fake_components: dict[str, Any],
) -> None:
    """`citations.repair=true` truyền `repair_refs` (từ evidence) + ngưỡng; ghi `trace.citation_repair`."""
    seen: dict[str, Any] = {}

    def spy(text: str, valid_labels: list[str] | None = None, force_on_no_citation: bool = True, **kw: Any) -> CitationResult:
        seen.update(kw)
        return CitationResult(
            text=text, citations=["IMG-01"], trace={"citation_repair": {"applied": True, "added": ["IMG-01"], "matches": []}}
        )

    fake_components["check_citations"] = spy
    pipeline = make_pipeline(
        tmp_path, fake_components, extra_cfg={"citations": {"repair": True, "repair_min_ratio": 85}}
    )
    response = pipeline.answer(RAGRequest(question="Ai vẽ?"))

    assert seen["repair"] is True and seen["repair_min_ratio"] == 85.0
    assert [r["label"] for r in seen["repair_refs"]] == ["IMG-01", "IMG-02"]
    assert seen["repair_refs"][0]["title"] == "Bến thuyền"
    assert response.trace.citation_repair["added"] == ["IMG-01"]
