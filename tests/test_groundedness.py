# -*- coding: utf-8 -*-
"""Kiểm thử thuần cho `artrag.eval.groundedness` và `nli_probs` (T6.5).

Không dùng GPU hay tải model thật: sử dụng hàm `nli_fn` giả lập và `ModelHandle` giả.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from artrag.config import Config
from artrag.errors import ModelLoadError
from artrag.eval.groundedness import (
    default_threshold,
    evidence_text,
    make_nli_fn,
    score_groundedness,
    split_answer_sentences,
)
from artrag.models.inference import nli_probs
from artrag.registry import ModelHandle


def _sample_evidence() -> list[dict[str, Any]]:
    return [
        {
            "label": "IMG-01",
            "artwork_id": "cma-1",
            "title": "Water Lilies",
            "artist": "Claude Monet",
            "date": "1906",
            "caption": "a calm pond with floating lilies",
            "snippets": [
                {"field": "overview", "text": "Impressionist painting of water lilies."},
                {"field": "description", "text": "Soft blue and green reflections on water."},
            ],
            "vqa": [
                {"q": "What is shown?", "a": "water lilies", "conf": 0.91},
            ],
        },
        {
            "label": "IMG-02",
            "artwork_id": "cma-2",
            "title": "The Starry Night",
            "artist": "Vincent van Gogh",
            "date": "1889",
            "caption": "swirling night sky over a village",
            "snippets": [
                {"field": "overview", "text": "Post-Impressionist night landscape."},
            ],
            "vqa": [],
        },
    ]


# ---------------------------------------------------------------------------
# evidence_text & split_answer_sentences
# ---------------------------------------------------------------------------


def test_evidence_text_includes_all_fields_in_order() -> None:
    item = _sample_evidence()[0]
    text = evidence_text(item, max_words=300)
    assert "Water Lilies" in text
    assert "Claude Monet" in text
    assert "1906" in text
    assert "Impressionist painting of water lilies." in text
    assert "a calm pond with floating lilies" in text
    assert "What is shown?" in text
    assert "water lilies" in text
    # Thứ tự: metadata -> snippets -> caption -> VQA
    assert text.index("Title:") < text.index("Impressionist painting")
    assert text.index("Impressionist painting") < text.index("Image caption:")
    assert text.index("Image caption:") < text.index("Q: What is shown?")


def test_evidence_text_truncates_to_max_words() -> None:
    item = {
        "label": "IMG-01",
        "title": "Very Long Title",
        "artist": "Famous Artist",
        "date": "1900",
        "snippets": [{"field": "overview", "text": " ".join(f"w{i}" for i in range(50))}],
        "caption": "extra caption words here",
        "vqa": [{"q": "Color?", "a": "blue", "conf": 0.8}],
    }
    truncated = evidence_text(item, max_words=12)
    assert len(truncated.split()) == 12
    assert truncated.startswith("Title: Very Long Title.")
    assert evidence_text(item, max_words=0) == ""
    assert evidence_text({}, max_words=50) == ""


def test_split_answer_sentences_handles_empty_and_abbreviations() -> None:
    assert split_answer_sentences("") == []
    assert split_answer_sentences("   \n  ") == []
    sentences = split_answer_sentences(
        "Tranh của J. M. W. Turner vẽ năm 1840 [IMG-01]. Bầu trời rất rực rỡ [IMG-02]."
    )
    assert sentences == [
        "Tranh của J. M. W. Turner vẽ năm 1840 [IMG-01].",
        "Bầu trời rất rực rỡ [IMG-02].",
    ]


# ---------------------------------------------------------------------------
# score_groundedness
# ---------------------------------------------------------------------------


def test_score_groundedness_empty_answer_returns_none() -> None:
    called: list[tuple[str, str]] = []

    def fake_nli(premise: str, hypothesis: str) -> float:
        called.append((premise, hypothesis))
        return 0.9

    for empty in ("", "   "):
        res = score_groundedness(empty, _sample_evidence(), fake_nli)
        assert res == {
            "groundedness": None,
            "n_cited_sentences": 0,
            "n_grounded": 0,
            "n_uncited_sentences": 0,
            "sentences": [],
        }
    assert called == []


def test_score_groundedness_excludes_uncited_sentences() -> None:
    def fake_nli(premise: str, hypothesis: str) -> float:
        return 0.85

    answer = "Đây là nhận xét chung không có nguồn. Bức tranh vẽ năm 1906 [IMG-01]."
    res = score_groundedness(answer, _sample_evidence(), fake_nli, threshold=0.5)
    assert res["n_uncited_sentences"] == 1
    assert res["n_cited_sentences"] == 1
    assert res["n_grounded"] == 1
    assert res["groundedness"] == pytest.approx(1.0)
    assert len(res["sentences"]) == 1
    assert res["sentences"][0]["citations"] == ["IMG-01"]
    assert res["sentences"][0]["text"] == "Bức tranh vẽ năm 1906."

    # Toàn bộ câu đều không có citation -> groundedness = None
    only_uncited = score_groundedness("Không có trích dẫn nào.", _sample_evidence(), fake_nli)
    assert only_uncited["groundedness"] is None
    assert only_uncited["n_cited_sentences"] == 0
    assert only_uncited["n_uncited_sentences"] == 1
    assert only_uncited["sentences"] == []


def test_score_groundedness_ignores_invalid_citations() -> None:
    calls: list[tuple[str, str]] = []

    def fake_nli(premise: str, hypothesis: str) -> float:
        calls.append((premise, hypothesis))
        return 0.9

    answer = (
        "Câu chỉ có nhãn giả [IMG-99]. "
        "Câu có cả nhãn thật và nhãn giả [IMG-01] [IMG-88]."
    )
    res = score_groundedness(answer, _sample_evidence(), fake_nli, threshold=0.5)
    assert res["n_uncited_sentences"] == 1
    assert res["n_cited_sentences"] == 1
    assert res["n_grounded"] == 1
    assert res["groundedness"] == pytest.approx(1.0)
    assert res["sentences"][0]["citations"] == ["IMG-01"]
    assert res["sentences"][0]["text"] == "Câu có cả nhãn thật và nhãn giả."
    assert len(calls) == 1
    assert "Water Lilies" in calls[0][0]
    assert "[IMG" not in calls[0][1]


def test_score_groundedness_multiple_citations_concatenate_premises() -> None:
    calls: list[tuple[str, str]] = []

    def fake_nli(premise: str, hypothesis: str) -> float:
        calls.append((premise, hypothesis))
        return 0.8

    answer = "Cả hai bức đều nổi tiếng [IMG-01] [IMG-02] [IMG-01]."
    res = score_groundedness(answer, _sample_evidence(), fake_nli)
    assert res["n_cited_sentences"] == 1
    assert res["sentences"][0]["citations"] == ["IMG-01", "IMG-02"]
    assert res["sentences"][0]["text"] == "Cả hai bức đều nổi tiếng."
    assert len(calls) == 1
    premise, hypothesis = calls[0]
    assert "Water Lilies" in premise
    assert "The Starry Night" in premise
    # Không lặp lại premise của IMG-01 khi xuất hiện hai lần trong cùng câu
    assert premise.count("Title: Water Lilies.") == 1
    assert hypothesis == "Cả hai bức đều nổi tiếng."


def test_score_groundedness_threshold_boundary() -> None:
    probs_by_hyp = {
        "Câu đúng bằng ngưỡng.": 0.5,
        "Câu vượt ngưỡng nhẹ.": 0.5001,
        "Câu dưới ngưỡng.": 0.2,
    }

    def fake_nli(premise: str, hypothesis: str) -> float:
        return probs_by_hyp[hypothesis]

    answer = (
        "Câu đúng bằng ngưỡng [IMG-01]. "
        "Câu vượt ngưỡng nhẹ [IMG-01]. "
        "Câu dưới ngưỡng [IMG-02]."
    )
    res = score_groundedness(answer, _sample_evidence(), fake_nli, threshold=0.5)
    assert res["n_cited_sentences"] == 3
    assert res["n_grounded"] == 1
    assert res["groundedness"] == pytest.approx(1 / 3)
    assert [s["grounded"] for s in res["sentences"]] == [False, True, False]


# ---------------------------------------------------------------------------
# nli_probs & make_nli_fn (fake handle / fake registry)
# ---------------------------------------------------------------------------


def _make_fake_nli_handle(logits_row: list[float], task: str = "nli") -> ModelHandle:
    class FakeBatch(dict):
        def to(self, device: Any) -> "FakeBatch":
            return self

    def fake_processor(premises: list[str], hypotheses: list[str], **kwargs: Any) -> FakeBatch:
        return FakeBatch(
            input_ids=torch.tensor([[1, 2, 3]]),
            attention_mask=torch.tensor([[1, 1, 1]]),
        )

    class FakeModel:
        config = SimpleNamespace(id2label={0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"})

        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, **inputs: Any) -> Any:
            self.calls += 1
            return SimpleNamespace(logits=torch.tensor([logits_row], dtype=torch.float32))

    return ModelHandle(
        name="nli",
        task=task,
        device="cpu",
        dtype="fp32",
        model=FakeModel(),
        processor=fake_processor,
    )


def test_nli_probs_with_fake_handle() -> None:
    handle = _make_fake_nli_handle([2.0, 0.5, -1.0])
    probs = nli_probs(handle, "A cat sits on a mat.", "There is a cat.")
    assert set(probs.keys()) == {"entailment", "neutral", "contradiction"}
    assert sum(probs.values()) == pytest.approx(1.0, rel=1e-5)
    assert probs["entailment"] > probs["neutral"] > probs["contradiction"]


def test_nli_probs_rejects_wrong_task() -> None:
    bad_handle = _make_fake_nli_handle([1.0, 0.0, 0.0], task="clip")
    with pytest.raises(ModelLoadError):
        nli_probs(bad_handle, "a", "b")


def test_make_nli_fn_lazy_loads_and_caches() -> None:
    handle = _make_fake_nli_handle([3.0, 0.0, -2.0])

    class FakeRegistry:
        def __init__(self) -> None:
            self.get_calls: list[str] = []

        def get(self, name: str) -> ModelHandle:
            self.get_calls.append(name)
            return handle

    reg = FakeRegistry()
    nli_fn = make_nli_fn(registry=reg)
    # Lazy: chưa gọi registry.get trước lần gọi đầu tiên
    assert reg.get_calls == []

    p1 = nli_fn("premise A", "hyp A")
    p2 = nli_fn("premise A", "hyp A")
    p3 = nli_fn("premise B", "hyp B")

    assert reg.get_calls == ["nli"]
    assert p1 == pytest.approx(p2)
    assert p1 > 0.9
    assert p3 == pytest.approx(p1)
    # Cặp trùng ("premise A", "hyp A") được cache nên model chỉ chạy 2 lần thay vì 3
    assert handle.model.calls == 2


def test_default_threshold_reads_config_or_falls_back() -> None:
    assert default_threshold(Config({})) == pytest.approx(0.5)
    assert default_threshold(Config({"eval": {"groundedness": {"threshold": 0.65}}})) == pytest.approx(0.65)


def test_citation_after_period_attaches_to_previous_sentence():
    """LLM hay viết "... vẽ. [IMG-01]": citation phải thuộc về câu trước."""
    from artrag.eval.groundedness import score_groundedness, split_answer_sentences

    answer = 'Bức tranh do Paul Cézanne vẽ. [IMG-01] Tranh vẽ một ngọn núi. [IMG-01]'
    assert split_answer_sentences(answer) == [
        "Bức tranh do Paul Cézanne vẽ. [IMG-01]",
        "Tranh vẽ một ngọn núi. [IMG-01]",
    ]
    evidence = [{"label": "IMG-01", "title": "Mount", "artist": "Cezanne"}]
    seen = []
    result = score_groundedness(answer, evidence, lambda p, h: seen.append(h) or 0.9)
    assert result["n_cited_sentences"] == 2 and result["n_uncited_sentences"] == 0
    assert seen[0] == "Bức tranh do Paul Cézanne vẽ."
    assert all(seen)
