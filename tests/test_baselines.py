# -*- coding: utf-8 -*-
"""Kiểm thử thuần cho hai baseline end-to-end (T5.6, SYSTEM_DESIGN §8.3 bảng T2).

Bảng T2 so sánh ba hệ thống: `no-RAG` (chỉ LLM), `retrieval-only` (có
retrieval + bằng chứng, không có LLM) và `full grounded RAG`. Module này kiểm
thử hai chế độ baseline đó.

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
from artrag.pipeline.baselines import (
    MODE_NO_RAG,
    MODE_RETRIEVAL_ONLY,
    NO_RAG_PROMPT,
    TOP1_LABEL,
    build_no_rag_prompt,
    no_rag_prompt_name,
    overview_text,
    summarize_top1,
)
from artrag.pipeline.evidence import EvidenceItem
from artrag.pipeline.rag import (
    REASON_ERROR,
    SUPPORTED_MODES,
    InvalidModeError,
    RAGPipeline,
    RAGRequest,
    build_arg_parser,
    main,
)

# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------


def make_evidence(
    label: str = "IMG-01",
    artwork_id: str = "art_01",
    overview: str | None = "Title: Bến thuyền | Artist: Nguyễn Văn A | Date: 1920",
    title: str = "Bến thuyền",
) -> EvidenceItem:
    """Tạo evidence item giả, có hoặc không có snippet `overview`."""
    snippets: list[dict[str, Any]] = []
    if overview is not None:
        snippets.append(
            {
                "chunk_id": f"{artwork_id}#overview#0",
                "field": "overview",
                "text": overview,
                "score": 0.9,
                "source_url": "https://clevelandart.org/art/1",
            }
        )
    snippets.append(
        {
            "chunk_id": f"{artwork_id}#description#0",
            "field": "description",
            "text": "Mô tả dài.",
            "score": 0.4,
            "source_url": "",
        }
    )
    return EvidenceItem(
        label=label,
        artwork_id=artwork_id,
        title=title,
        artist="Nguyễn Văn A",
        date="1920",
        snippets=snippets,
    )


class FakeBackend:
    """Backend LLM giả không nạp model."""

    def __init__(self, answer_text: str = "Tôi không biết tác phẩm này.") -> None:
        self.answer_text = answer_text
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    def generate(self, messages: list[dict[str, Any]], **gen: Any) -> LLMResult:
        self.calls.append((messages, gen))
        return LLMResult(
            text=self.answer_text,
            prompt_tokens=12,
            completion_tokens=8,
            latency_ms=11,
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


def make_components(
    abstain: bool = False,
    evidence_items: list[EvidenceItem] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Dựng `components` giả + bộ đếm lời gọi từng bước.

    `abstain=True` ⇒ cổng từ chối luôn kích hoạt (mô phỏng câu ngoài kho).
    """
    calls: dict[str, int] = {}

    def counted(name: str, fn: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            calls[name] = calls.get(name, 0) + 1
            return fn(*args, **kwargs)

        return wrapper

    items = [
        SimpleNamespace(
            artwork_id="art_01",
            s_fused=0.85,
            s_clip_raw=0.32,
            s_text_raw=0.78,
            title="Bến thuyền",
            artist="Nguyễn Văn A",
        ),
        SimpleNamespace(
            artwork_id="art_02",
            s_fused=0.60,
            s_clip_raw=0.20,
            s_text_raw=0.55,
            title="Chiều thu",
            artist="Trần Văn B",
        ),
    ]
    reranked = [
        SimpleNamespace(artwork_id="art_01", s_fused=0.85, s_final=0.91, s_itm=0.94),
        SimpleNamespace(artwork_id="art_02", s_fused=0.60, s_final=0.62, s_itm=0.63),
    ]
    default_evidence = [
        make_evidence("IMG-01", "art_01"),
        make_evidence("IMG-02", "art_02", title="Chiều thu"),
    ]
    table = evidence_items if evidence_items is not None else default_evidence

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
        return SimpleNamespace(items=list(items))

    def fake_rerank(
        cfg: Config,
        items: list[Any],
        clip_text: str = "",
        qtype: str = "",
        mode: str = "visual_only",
        has_question: bool = True,
    ) -> SimpleNamespace:
        return SimpleNamespace(items=list(reranked), skipped=False, reason="")

    def fake_build_evidence(
        cfg: Config,
        query: str,
        qtype: str = "",
        translated_en: str = "",
        items: list[Any] | None = None,
        reranked: Any = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(items=list(table))

    def fake_load_field_values(cfg: Config, artwork_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {aid: {"artist_name": f"Tác giả {aid}"} for aid in artwork_ids}

    def fake_check_abstain(candidates: list[Any], **kwargs: Any) -> AbstainDecision:
        if abstain:
            return AbstainDecision(
                abstained=True,
                reason="LOW_SCORE",
                detail="Điểm thấp hơn ngưỡng.",
                rule="R1",
                trace={"checked": len(candidates)},
            )
        return AbstainDecision(
            abstained=False,
            reason="",
            detail="",
            rule="",
            trace={"checked": len(candidates)},
        )

    def fake_render_prompt(
        name: str,
        context: str = "",
        question: str = "",
    ) -> SimpleNamespace:
        return SimpleNamespace(
            messages=[
                {"role": "system", "content": f"prompt={name}"},
                {"role": "user", "content": f"{context}\n{question}"},
            ],
            gen={"temperature": 0, "max_new_tokens": 256},
        )

    def fake_generate(messages: list[dict[str, Any]], **gen: Any) -> LLMResult:
        return LLMResult(
            text="Tôi không biết tác phẩm này.",
            prompt_tokens=12,
            completion_tokens=8,
            latency_ms=9,
            cached=False,
        )

    def fake_check_citations(
        text: str,
        valid_labels: list[str] | None = None,
        force_on_no_citation: bool = True,
    ) -> Any:
        return SimpleNamespace(
            text=text,
            citations=[],
            invalid_citations=[],
            uncited_sentences=0,
            abstained=False,
            reason="",
            trace={},
        )

    components = {
        "build_query_plan": counted("build_query_plan", fake_plan),
        "retrieve": counted("retrieve", fake_retrieve),
        "rerank": counted("rerank", fake_rerank),
        "build_evidence": counted("build_evidence", fake_build_evidence),
        "load_field_values": counted("load_field_values", fake_load_field_values),
        "check_abstain": counted("check_abstain", fake_check_abstain),
        "render_prompt": counted("render_prompt", fake_render_prompt),
        "generate": counted("generate", fake_generate),
        "check_citations": counted("check_citations", fake_check_citations),
    }
    return components, calls


def make_pipeline(
    tmp_path: Path,
    components: dict[str, Any],
    backend: FakeBackend | None = None,
    extra_cfg: dict[str, Any] | None = None,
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
# A. Hàm thuần
# ---------------------------------------------------------------------------


def test_modes_are_registered_in_supported_modes() -> None:
    """Cả hai chế độ baseline phải nằm trong `SUPPORTED_MODES`."""
    assert MODE_NO_RAG in SUPPORTED_MODES
    assert MODE_RETRIEVAL_ONLY in SUPPORTED_MODES
    assert "rag" in SUPPORTED_MODES


def test_overview_text_returns_overview_snippet() -> None:
    """`overview_text` lấy đúng snippet `overview`, bỏ qua snippet khác."""
    item = make_evidence()
    text = overview_text(item)
    assert text.startswith("Title: Bến thuyền")
    assert "Mô tả dài." not in text


def test_overview_text_returns_empty_when_missing() -> None:
    """Không có snippet `overview` thì trả chuỗi rỗng (không bịa nội dung)."""
    assert overview_text(make_evidence(overview=None)) == ""
    assert overview_text(None) == ""


def test_summarize_top1_appends_citation_label() -> None:
    """`summarize_top1` ghép `overview` của top-1 kèm nhãn `[IMG-01]`."""
    text = summarize_top1([make_evidence()])
    assert text.startswith("Title: Bến thuyền")
    assert text.endswith(f"[{TOP1_LABEL}]")
    assert "[IMG-01]" in text


def test_summarize_top1_uses_only_first_evidence() -> None:
    """Chỉ lấy tác phẩm **top-1**, không lẫn evidence thứ hai."""
    first = make_evidence("IMG-01", "art_01", overview="Title: Bến thuyền")
    second = make_evidence("IMG-02", "art_02", overview="Title: Chiều thu")
    text = summarize_top1([first, second])
    assert "Bến thuyền" in text
    assert "Chiều thu" not in text
    assert "[IMG-01]" in text
    assert "[IMG-02]" not in text


def test_summarize_top1_truncates_by_max_words() -> None:
    """Phần mô tả bị cắt còn tối đa `max_snippet_words` từ."""
    long_text = " ".join(f"từ{index}" for index in range(50))
    text = summarize_top1([make_evidence(overview=long_text)], max_snippet_words=5)
    body = text.rsplit(" [", 1)[0]
    assert len(body.split()) == 5


def test_summarize_top1_returns_empty_without_evidence() -> None:
    """Không có evidence thì trả chuỗi rỗng."""
    assert summarize_top1([]) == ""
    assert summarize_top1(None) == ""


def test_summarize_top1_returns_empty_without_overview() -> None:
    """Evidence không có `overview` ⇒ không dựng câu trả lời bịa."""
    assert summarize_top1([make_evidence(overview=None)]) == ""


def test_build_no_rag_prompt_uses_no_rag_prompt_file() -> None:
    """`build_no_rag_prompt` nạp đúng file `no_rag_vi` và không kèm bằng chứng."""
    rendered = build_no_rag_prompt("Ai vẽ bức tranh này?")
    assert rendered.name == NO_RAG_PROMPT
    assert len(rendered.messages) == 2
    joined = " ".join(str(message["content"]) for message in rendered.messages)
    assert "Ai vẽ bức tranh này?" in joined
    assert "BẰNG CHỨNG" not in joined


def test_no_rag_prompt_name_reads_config_override() -> None:
    """Tên prompt `no_rag` đọc từ config `llm.no_rag_prompt`, mặc định `no_rag_vi`."""
    assert no_rag_prompt_name(None) == NO_RAG_PROMPT
    assert no_rag_prompt_name(make_test_config(Path("."))) == NO_RAG_PROMPT
    cfg = make_test_config(Path("."), {"llm": {"no_rag_prompt": "grounded_en_flan"}})
    assert no_rag_prompt_name(cfg) == "grounded_en_flan"


# ---------------------------------------------------------------------------
# B. Chế độ `no_rag`
# ---------------------------------------------------------------------------


def test_no_rag_generates_answer_without_evidence(tmp_path: Path) -> None:
    """`no_rag` có câu trả lời từ LLM nhưng không có evidence/citation."""
    components, calls = make_components()
    backend = FakeBackend("Tôi không biết tác phẩm này.")
    pipeline = make_pipeline(tmp_path, components, backend=backend)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_NO_RAG)
    )

    assert response.answer == "Tôi không biết tác phẩm này."
    assert response.evidence == []
    assert response.citations == []
    assert response.abstained is False
    assert calls.get("generate", 0) == 1


def test_no_rag_does_not_call_retrieve_or_citations(tmp_path: Path) -> None:
    """`no_rag` không truy xuất và không hậu kiểm citation."""
    components, calls = make_components()
    pipeline = make_pipeline(tmp_path, components)

    pipeline.answer(RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_NO_RAG))

    assert calls.get("retrieve", 0) == 0
    assert calls.get("rerank", 0) == 0
    assert calls.get("build_evidence", 0) == 0
    assert calls.get("check_citations", 0) == 0


def test_no_rag_uses_no_rag_prompt(tmp_path: Path) -> None:
    """`no_rag` dùng prompt `no_rag_vi` với ngữ cảnh rỗng."""
    seen: dict[str, Any] = {}

    def fake_render_prompt(name: str, context: str = "", question: str = "") -> Any:
        seen["name"] = name
        seen["context"] = context
        return SimpleNamespace(
            messages=[{"role": "user", "content": question}],
            gen={"temperature": 0},
        )

    components, _ = make_components()
    components["render_prompt"] = fake_render_prompt
    pipeline = make_pipeline(tmp_path, components)

    pipeline.answer(RAGRequest(question="Ai vẽ bức tranh này?", mode=MODE_NO_RAG))

    assert seen["name"] == NO_RAG_PROMPT
    assert seen["context"] == ""


def test_no_rag_backend_error_degrades_to_error_response(tmp_path: Path) -> None:
    """Lỗi backend ở `no_rag` ⇒ `abstained=True`, `reason=ERROR` (không sập)."""

    def failing_generate(messages: list[dict[str, Any]], **gen: Any) -> LLMResult:
        raise RuntimeError("hết VRAM")

    components, _ = make_components()
    components["generate"] = failing_generate
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_NO_RAG)
    )

    assert response.abstained is True
    assert response.abstain_reason == REASON_ERROR
    assert "hết VRAM" in response.detail


def test_no_rag_trace_records_prompt_step(tmp_path: Path) -> None:
    """Trace của `no_rag` có bước `prompt` ghi tên prompt đã dùng."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_NO_RAG)
    )

    assert response.trace is not None
    steps = {step["name"]: step for step in response.trace.steps}
    assert "prompt" in steps
    assert steps["prompt"]["info"]["prompt"] == NO_RAG_PROMPT
    assert "query_plan" in steps


# ---------------------------------------------------------------------------
# C. Chế độ `retrieval_only`
# ---------------------------------------------------------------------------


def test_retrieval_only_answers_with_top1_summary(tmp_path: Path) -> None:
    """`retrieval_only` trả tóm tắt top-1 kèm `[IMG-01]`, không gọi LLM."""
    components, calls = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )

    assert "[IMG-01]" in response.answer
    assert "Bến thuyền" in response.answer
    assert response.citations == [TOP1_LABEL]
    assert response.abstained is False
    assert calls.get("generate", 0) == 0
    assert calls.get("check_citations", 0) == 0


def test_retrieval_only_runs_retrieval_and_gate(tmp_path: Path) -> None:
    """`retrieval_only` vẫn chạy truy xuất, rerank và cổng từ chối."""
    components, calls = make_components()
    pipeline = make_pipeline(tmp_path, components)

    pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )

    assert calls.get("retrieve", 0) == 1
    assert calls.get("rerank", 0) == 1
    assert calls.get("check_abstain", 0) == 1
    assert calls.get("build_evidence", 0) == 1


def test_retrieval_only_keeps_full_evidence_table(tmp_path: Path) -> None:
    """Evidence table đầy đủ (top-K) vẫn có trong response."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )

    assert len(response.evidence) == 2
    assert [item.label for item in response.evidence] == ["IMG-01", "IMG-02"]


def test_retrieval_only_gate_abstention_stops_early(tmp_path: Path) -> None:
    """Cổng từ chối kích hoạt ⇒ từ chối và dừng trước bước evidence."""
    components, calls = make_components(abstain=True)
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Bức Mona Lisa ở phòng nào?", mode=MODE_RETRIEVAL_ONLY)
    )

    assert response.abstained is True
    assert response.abstain_reason == "LOW_SCORE"
    assert response.answer == STANDARD_DECLINE_VI
    assert response.evidence == []
    assert response.citations == []
    assert calls.get("build_evidence", 0) == 0
    assert calls.get("generate", 0) == 0


def test_retrieval_only_response_is_json_serializable(tmp_path: Path) -> None:
    """`to_dict()` của `retrieval_only` JSON-serializable được (cho `--json`)."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )
    payload = response.to_dict()
    text = json.dumps(payload, ensure_ascii=False)
    assert "[IMG-01]" in text
    assert payload["abstained"] is False


def test_retrieval_only_trace_has_no_llm_step(tmp_path: Path) -> None:
    """Trace của `retrieval_only` không có bước `generate`."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )

    assert response.trace is not None
    names = [step["name"] for step in response.trace.steps]
    assert "generate" not in names
    assert "citations" not in names
    assert "abstain_gate" in names


# ---------------------------------------------------------------------------
# D. Chế độ không hợp lệ
# ---------------------------------------------------------------------------


def test_invalid_mode_raises_invalid_mode_error(tmp_path: Path) -> None:
    """Chế độ không có trong `SUPPORTED_MODES` phải ném `InvalidModeError`."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    with pytest.raises(InvalidModeError) as exc_info:
        pipeline.answer(RAGRequest(question="Ai vẽ?", mode="abc"))
    assert "abc" in str(exc_info.value)


def test_mode_is_case_insensitive_and_trimmed(tmp_path: Path) -> None:
    """Mode không phân biệt hoa/thường và bỏ khoảng trắng thừa."""
    components, calls = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode="  No_RAG  ")
    )

    assert response.answer == "Tôi không biết tác phẩm này."
    assert calls.get("generate", 0) == 1
    assert calls.get("retrieve", 0) == 0


# ---------------------------------------------------------------------------
# E. Khoá config, query trace và hành vi tầng pipeline
# ---------------------------------------------------------------------------


def test_no_rag_records_query_trace(tmp_path: Path) -> None:
    """`no_rag` vẫn ghi `response.query` (lang, qtype, bản dịch) như mode `rag`."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_NO_RAG)
    )

    assert response.query["lang"] == "vi"
    assert response.query["qtype"] == "ARTIST"
    assert response.query["translated_en"] == "Who painted the boat?"
    assert response.query["raw"] == "Ai đã vẽ bức tranh này?"


def test_retrieval_only_citation_matches_top1_label(tmp_path: Path) -> None:
    """Citation sinh ra phải khớp nhãn thật của evidence top-1 (I7)."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )

    assert response.citations == [response.evidence[0].label]
    assert response.evidence[0].label in response.answer


def test_retrieval_only_citation_uses_upload_label_when_top1_is_upload(
    tmp_path: Path,
) -> None:
    """Khi top-1 là ảnh upload (`IMG-U`) thì citation phải là `IMG-U`, không phải `IMG-01`."""
    components, _ = make_components(
        evidence_items=[make_evidence("IMG-U", "upload", title="Ảnh người dùng")]
    )
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(question="Trong tranh này có gì?", mode=MODE_RETRIEVAL_ONLY)
    )

    assert response.citations == ["IMG-U"]
    assert response.answer.endswith("[IMG-U]")


def test_summarize_top1_uses_item_label_not_constant() -> None:
    """`summarize_top1` lấy nhãn từ evidence, không hardcode `IMG-01`."""
    text = summarize_top1([make_evidence("IMG-U", "upload", overview="Một con chó.")])
    assert text.endswith("[IMG-U]")
    assert "[IMG-01]" not in text


def test_retrieval_only_truncates_using_config_max_snippet_words(tmp_path: Path) -> None:
    """`retrieval_only` cắt mô tả theo `context.max_snippet_words` từ config."""
    long_overview = " ".join(f"từ{index}" for index in range(40))
    components, _ = make_components(
        evidence_items=[make_evidence("IMG-01", "art_01", overview=long_overview)]
    )
    pipeline = make_pipeline(
        tmp_path, components, extra_cfg={"context": {"max_snippet_words": 7}}
    )

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )

    body = response.answer.rsplit(" [", 1)[0]
    assert len(body.split()) == 7


def test_retrieval_only_does_not_call_llm_backend(tmp_path: Path) -> None:
    """`retrieval_only` không được gọi LLM ở **tầng backend** (I4, mutant M06).

    Test ở tầng ``components`` chưa đủ: nếu code gọi ``self._generate(...)``
    thì backend thật vẫn bị gọi. Ở đây ta **không** override ``generate`` trong
    ``components`` nên mọi lời gọi LLM đều đi qua ``backend.generate``.
    """
    components, _ = make_components()
    components.pop("generate", None)
    backend = FakeBackend("Không được gọi!")
    pipeline = make_pipeline(tmp_path, components, backend=backend)

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )

    assert backend.calls == []
    assert "[IMG-01]" in response.answer


def test_no_rag_does_not_call_llm_backend_when_failing(tmp_path: Path) -> None:
    """`no_rag` **có** gọi LLM — đối chiếu để chắc chắn M06 không bị báo động giả."""
    components, _ = make_components()
    components.pop("generate", None)
    backend = FakeBackend("Tôi không biết.")
    pipeline = make_pipeline(tmp_path, components, backend=backend)

    pipeline.answer(RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_NO_RAG))

    assert len(backend.calls) == 1


def test_gate_disabled_in_config_means_no_abstention(tmp_path: Path) -> None:
    """`abstain.enabled=false` ⇒ gate không từ chối (mutant M15).

    Dùng ``check_abstain`` **thật** để kiểm tra hệ quả, không chỉ kiểm tra
    tham số truyền vào.
    """
    from artrag.pipeline.abstain import check_abstain  # noqa: PLC0415

    components, calls = make_components()
    pipeline = make_pipeline(
        tmp_path, components, extra_cfg={"abstain": {"enabled": False}}
    )

    response = pipeline.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )

    # `check_abstain` thật trả `abstained=False` với reason `DISABLED`.
    assert calls.get("check_abstain", 0) == 1
    assert response.abstained is False
    assert response.abstain_reason is None

    # Kiểm tra trực tiếp hàm thật: gate tắt không bao giờ từ chối.
    decision = check_abstain([], enabled=False)
    assert decision.abstained is False
    assert decision.reason == "DISABLED"


def test_retrieval_only_passes_gate_enabled_flag_from_config(tmp_path: Path) -> None:
    """Cờ `enabled` của gate phải lấy từ config, không hardcode (mutant M15)."""
    seen: dict[str, Any] = {}

    def fake_check_abstain(candidates: list[Any], **kwargs: Any) -> AbstainDecision:
        seen["enabled"] = kwargs.get("enabled")
        return AbstainDecision(
            abstained=False, reason="", detail="", rule="", trace={}
        )

    components, _ = make_components()
    components["check_abstain"] = fake_check_abstain

    pipeline_on = make_pipeline(
        tmp_path, components, extra_cfg={"abstain": {"enabled": True}}
    )
    pipeline_on.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )
    assert seen["enabled"] is True

    pipeline_off = make_pipeline(
        tmp_path, components, extra_cfg={"abstain": {"enabled": False}}
    )
    pipeline_off.answer(
        RAGRequest(question="Ai đã vẽ bức tranh này?", mode=MODE_RETRIEVAL_ONLY)
    )
    assert seen["enabled"] is False


def test_retrieval_only_includes_upload_evidence(tmp_path: Path) -> None:
    """`retrieval_only` phải thêm evidence ảnh upload (`IMG-U`) như mode `rag`.

    Không có bước này thì baseline lệch so với full RAG ở bảng T2 (§8.3).
    """
    image_path = tmp_path / "upload.jpg"
    image_path.write_bytes(b"\xff\xd8\xff\xd9")

    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    response = pipeline.answer(
        RAGRequest(
            question="Trong tranh này có gì?",
            image=image_path,
            mode=MODE_RETRIEVAL_ONLY,
        )
    )

    labels = [item.label for item in response.evidence]
    assert "IMG-U" in labels


# ---------------------------------------------------------------------------
# F. CLI
# ---------------------------------------------------------------------------


def test_build_arg_parser_help_lists_all_modes() -> None:
    """Help của `--mode` liệt kê đủ ba chế độ hợp lệ."""
    parser = build_arg_parser()
    help_text = " ".join(
        action.help or "" for action in parser._actions  # noqa: SLF001
    )
    for mode in SUPPORTED_MODES:
        assert mode in help_text


def test_cli_no_rag_returns_exit_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI `--mode no_rag` chạy thật và in JSON đúng cấu trúc `RAGResponse`."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: pipeline.cfg)
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", lambda *a, **k: pipeline)

    exit_code = main(["--mode", MODE_NO_RAG, "--json", "Ai đã vẽ bức tranh này?"])
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["answer"]
    assert payload["evidence"] == []
    assert payload["citations"] == []
    assert "trace" in payload
    assert "latency_ms" in payload


def test_cli_retrieval_only_returns_exit_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI `--mode retrieval_only` chạy thật và trả evidence + `[IMG-01]`."""
    components, _ = make_components()
    pipeline = make_pipeline(tmp_path, components)

    monkeypatch.setattr("artrag.pipeline.rag.load_config", lambda **kwargs: pipeline.cfg)
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", lambda *a, **k: pipeline)

    exit_code = main(["--mode", MODE_RETRIEVAL_ONLY, "--json", "Ai đã vẽ bức tranh này?"])
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert "[IMG-01]" in payload["answer"]
    assert payload["citations"] == [TOP1_LABEL]
    assert len(payload["evidence"]) == 2


def test_cli_invalid_mode_returns_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI với mode sai trả exit code 2 và thông báo tiếng Việt."""

    class ForbiddenPipeline:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("Không được khởi tạo RAGPipeline khi mode sai.")

    monkeypatch.setattr(
        "artrag.pipeline.rag.load_config", lambda **kwargs: make_test_config(tmp_path)
    )
    monkeypatch.setattr("artrag.pipeline.rag.RAGPipeline", ForbiddenPipeline)

    exit_code = main(["--mode", "abc", "Ai vẽ bức tranh này?"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "abc" in captured.out
    assert "không hợp lệ" in captured.out.lower()
