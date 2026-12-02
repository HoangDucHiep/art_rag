"""Unit test cho artrag.eval.error_analysis (không cần GPU/model)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from artrag.eval.error_analysis import (
    CSV_COLUMNS,
    analyze_experiment,
    classify_qa_item,
    main,
)


def _item(
    qid: str = "q1",
    *,
    expected: str = "answer",
    gold_ids: list[str] | None = None,
    gold_answer: str = "Claude Monet",
    gold_field: str | None = "artist_name",
    group: str = "answerable_title",
    split: str = "dev",
    subtype: str = "ARTIST",
) -> dict:
    return {
        "qid": qid,
        "split": split,
        "category": "answerable",
        "subtype": subtype,
        "question_vi": f"Câu hỏi {qid}?",
        "gold_artwork_ids": ["cma-1"] if gold_ids is None else gold_ids,
        "gold_answer": gold_answer,
        "gold_field": gold_field,
        "expected_behavior": expected,
        "meta": {"group": group},
    }


def _pred(
    qid: str = "q1",
    *,
    status: str = "ok",
    answer: str = "Claude Monet vẽ bức tranh này vào năm 1899. [IMG-01]",
    abstained: bool = False,
    abstain_reason: str | None = None,
    citations: list[str] | None = None,
    evidence_ids: list[str] | None = None,
    evidence_date: str = "1899",
    evidence_snippet: str = "Artist: Claude Monet | Date: 1899",
    groundedness: float | None = 0.9,
    include_groundedness: bool = True,
    total_ms: float = 100.0,
) -> dict:
    ev_ids = ["cma-1"] if evidence_ids is None else evidence_ids
    evidence = [
        {
            "label": f"IMG-{i:02d}",
            "artwork_id": aid,
            "title": "Water Lilies",
            "artist": "Claude Monet",
            "date": evidence_date,
            "caption": "a pond",
            "vqa": [],
            "snippets": [{"text": evidence_snippet}],
        }
        for i, aid in enumerate(ev_ids, start=1)
    ]
    out: dict = {
        "qid": qid,
        "status": status,
        "response": {
            "answer": answer,
            "abstained": abstained,
            "abstain_reason": abstain_reason,
            "citations": ["IMG-01"] if citations is None else citations,
            "evidence": evidence,
            "trace": {"total_ms": total_ms},
        },
    }
    if include_groundedness:
        out["groundedness"] = {"groundedness": groundedness}
    return out


def test_classify_ok_for_answer_abstain_and_correct_premise() -> None:
    row_ans = classify_qa_item(_item("q1"), _pred("q1"), aliases={})
    assert row_ans["labels"] == "OK"
    assert row_ans["primary_label"] == "OK"

    row_abs = classify_qa_item(
        _item("q2", expected="abstain", gold_ids=[], gold_answer=""),
        _pred("q2", answer="", abstained=True, abstain_reason="LOW_SIM", citations=[], include_groundedness=False),
        aliases={},
    )
    assert row_abs["primary_label"] == "OK"

    row_prem_corr = classify_qa_item(
        _item("q3", expected="correct_premise", gold_ids=["cma-1"], gold_answer="Claude Monet"),
        _pred("q3", answer="Tác phẩm này do Claude Monet vẽ năm 1899. [IMG-01]"),
        aliases={},
    )
    assert row_prem_corr["primary_label"] == "OK"

    row_prem_abs = classify_qa_item(
        _item("q4", expected="correct_premise", gold_ids=["cma-1"], gold_answer="Claude Monet"),
        _pred("q4", answer="", abstained=True, abstain_reason="PREMISE", citations=[], include_groundedness=False),
        aliases={},
    )
    assert row_prem_abs["primary_label"] == "OK"


def test_classify_every_error_label_individually() -> None:
    # ERROR
    r_err = classify_qa_item(_item(), _pred(status="error", answer="", abstained=True, citations=[]), aliases={})
    assert r_err["labels"] == "ERROR"
    assert r_err["primary_label"] == "ERROR"

    # RETRIEVAL_MISS (chỉ mất retrieval, có đáp án đúng để tách riêng nhãn)
    r_miss = classify_qa_item(
        _item(),
        _pred(evidence_ids=["cma-999"], citations=[]),
        aliases={},
    )
    assert r_miss["labels"] == "RETRIEVAL_MISS"
    assert r_miss["primary_label"] == "RETRIEVAL_MISS"

    # WRONG_CITATION
    r_wcit = classify_qa_item(
        _item(),
        _pred(evidence_ids=["cma-1", "cma-2"], citations=["IMG-02"]),
        aliases={},
    )
    assert r_wcit["labels"] == "WRONG_CITATION"
    assert r_wcit["primary_label"] == "WRONG_CITATION"

    # HALLUCINATION qua groundedness < 0.5
    r_hal_g = classify_qa_item(_item(), _pred(groundedness=0.2), aliases={})
    assert r_hal_g["labels"] == "HALLUCINATION"
    assert r_hal_g["primary_label"] == "HALLUCINATION"

    # HALLUCINATION qua năm 4 chữ số không có trong evidence (dù thiếu groundedness)
    r_hal_y = classify_qa_item(
        _item(),
        _pred(
            answer="Claude Monet vẽ năm 1945. [IMG-01]",
            include_groundedness=False,
        ),
        aliases={},
    )
    assert r_hal_y["labels"] == "HALLUCINATION"
    assert r_hal_y["primary_label"] == "HALLUCINATION"

    # OVER_ABSTAIN (retrieval trúng nhưng từ chối)
    r_over = classify_qa_item(
        _item(),
        _pred(answer="", abstained=True, abstain_reason="LOW_SIM", citations=[], include_groundedness=False),
        aliases={},
    )
    assert r_over["labels"] == "OVER_ABSTAIN"
    assert r_over["primary_label"] == "OVER_ABSTAIN"

    # UNDER_ABSTAIN
    r_under = classify_qa_item(
        _item(expected="abstain", gold_ids=[], gold_answer=""),
        _pred(answer="Tác phẩm này rất nổi tiếng.", citations=[]),
        aliases={},
    )
    assert r_under["labels"] == "UNDER_ABSTAIN"
    assert r_under["primary_label"] == "UNDER_ABSTAIN"

    # PREMISE_ACCEPTED
    r_prem = classify_qa_item(
        _item(expected="correct_premise", gold_ids=["cma-1"], gold_answer="Claude Monet"),
        _pred(answer="Đúng vậy, đây là tranh của Picasso năm 1899. [IMG-01]"),
        aliases={},
    )
    assert r_prem["labels"] == "PREMISE_ACCEPTED"
    assert r_prem["primary_label"] == "PREMISE_ACCEPTED"

    # WRONG_ANSWER (retrieval trúng, citation đúng, groundedness ổn, nhưng sai đáp án)
    r_wa = classify_qa_item(
        _item(gold_answer="Claude Monet"),
        _pred(answer="Tác phẩm vẽ hoa súng năm 1899. [IMG-01]", groundedness=0.8),
        aliases={},
    )
    assert r_wa["labels"] == "WRONG_ANSWER"
    assert r_wa["primary_label"] == "WRONG_ANSWER"


def test_missing_groundedness_does_not_fail_or_trigger_hallucination() -> None:
    row = classify_qa_item(
        _item(),
        _pred(include_groundedness=False),
        aliases={},
    )
    assert row["groundedness"] is None
    assert row["primary_label"] == "OK"


def test_multilabel_and_priority_rules() -> None:
    # RETRIEVAL_MISS + OVER_ABSTAIN -> ưu tiên RETRIEVAL_MISS
    r1 = classify_qa_item(
        _item(),
        _pred(evidence_ids=["cma-99"], abstained=True, answer="", citations=[], include_groundedness=False),
        aliases={},
    )
    assert set(r1["labels"].split(";")) == {"RETRIEVAL_MISS", "OVER_ABSTAIN"}
    assert r1["primary_label"] == "RETRIEVAL_MISS"

    # RETRIEVAL_MISS + WRONG_CITATION + HALLUCINATION -> ưu tiên RETRIEVAL_MISS, không thêm WRONG_ANSWER
    r2 = classify_qa_item(
        _item(),
        _pred(
            evidence_ids=["cma-99"],
            citations=["IMG-01"],
            answer="Picasso vẽ năm 1955. [IMG-01]",
            groundedness=0.1,
        ),
        aliases={},
    )
    assert set(r2["labels"].split(";")) == {"RETRIEVAL_MISS", "WRONG_CITATION", "HALLUCINATION"}
    assert r2["primary_label"] == "RETRIEVAL_MISS"

    # UNDER_ABSTAIN + HALLUCINATION -> ưu tiên UNDER_ABSTAIN
    r3 = classify_qa_item(
        _item(expected="abstain", gold_ids=[], gold_answer=""),
        _pred(answer="Vẽ năm 2022.", groundedness=0.1, citations=[]),
        aliases={},
    )
    assert set(r3["labels"].split(";")) == {"UNDER_ABSTAIN", "HALLUCINATION"}
    assert r3["primary_label"] == "UNDER_ABSTAIN"

    # PREMISE_ACCEPTED + WRONG_CITATION + HALLUCINATION -> ưu tiên PREMISE_ACCEPTED
    r4 = classify_qa_item(
        _item(expected="correct_premise", gold_ids=["cma-1"], gold_answer="Claude Monet"),
        _pred(
            evidence_ids=["cma-1", "cma-2"],
            citations=["IMG-02"],
            answer="Đúng, Picasso vẽ năm 1955. [IMG-02]",
            groundedness=0.2,
        ),
        aliases={},
    )
    assert set(r4["labels"].split(";")) == {"PREMISE_ACCEPTED", "WRONG_CITATION", "HALLUCINATION"}
    assert r4["primary_label"] == "PREMISE_ACCEPTED"

    # HALLUCINATION + WRONG_CITATION -> ưu tiên HALLUCINATION
    r5 = classify_qa_item(
        _item(),
        _pred(
            evidence_ids=["cma-1", "cma-2"],
            citations=["IMG-02"],
            answer="Claude Monet vẽ năm 1899. [IMG-02]",
            groundedness=0.3,
        ),
        aliases={},
    )
    assert set(r5["labels"].split(";")) == {"HALLUCINATION", "WRONG_CITATION"}
    assert r5["primary_label"] == "HALLUCINATION"


def test_analyze_experiment_and_cli_outputs_csv_and_summary(tmp_path: Path, capsys) -> None:
    qa_path = tmp_path / "qa.jsonl"
    results_dir = tmp_path / "results"
    exp_dir = results_dir / "fake_exp"
    exp_dir.mkdir(parents=True)

    qa_items = [
        _item("q1", group="g_ok"),
        _item("q2", group="g_ok"),
        _item("q3", group="g_ok"),
        _item("q4", group="g_ok"),
        _item("q5", group="g_err"),
    ]
    qa_path.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in qa_items) + "\n",
        encoding="utf-8",
    )

    preds = [
        _pred("q1"),
        _pred("q2"),
        _pred("q3"),
        _pred("q4"),
        # q5 ghi 2 lần -> dedupe_last lấy bản sau (OVER_ABSTAIN thay vì ERROR)
        _pred("q5", status="error", answer="", abstained=True, citations=[]),
        _pred("q5", status="ok", answer="", abstained=True, abstain_reason="LOW_SIM", citations=[], include_groundedness=False),
    ]
    (exp_dir / "predictions_qa.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in preds) + "\n",
        encoding="utf-8",
    )

    rc = main(["--exp", "fake_exp", "--results-dir", str(results_dir), "--qa-file", str(qa_path)])
    assert rc == 0

    csv_path = exp_dir / "error_analysis.csv"
    summary_path = exp_dir / "error_summary.md"
    assert csv_path.exists()
    assert summary_path.exists()

    df = pd.read_csv(csv_path, keep_default_na=False)
    assert tuple(df.columns) == CSV_COLUMNS
    assert list(df["qid"]) == ["q1", "q2", "q3", "q4", "q5"]
    assert list(df["primary_label"]) == ["OK", "OK", "OK", "OK", "OVER_ABSTAIN"]
    assert all(v == "" for v in df["manual_error_type"])
    assert all(v == "" for v in df["manual_note"])

    summary = summary_path.read_text(encoding="utf-8")
    assert "OK | 4 | 80.0% | q1, q2, q3" in summary
    assert "OVER_ABSTAIN | 1 | 20.0% | q5" in summary
    assert "g_ok" in summary
    assert "g_err" in summary
    assert "q4" not in summary.split("OK | 4 | 80.0% | ")[1].splitlines()[0]

    # Hàm API trực tiếp cũng trả đúng 2 đường dẫn
    c_p, s_p = analyze_experiment("fake_exp", results_dir=results_dir, qa_file=qa_path)
    assert c_p == csv_path
    assert s_p == summary_path


def test_year_from_question_is_not_hallucination():
    """Câu trả lời nhắc lại năm sai của câu hỏi để bác bỏ -> không phải bịa."""
    from artrag.eval.error_analysis import classify_qa_item

    item = {"qid": "pre-1", "expected_behavior": "correct_premise",
            "question_vi": 'Bức tranh "X" của A được vẽ vào năm 1578?',
            "gold_answer": "1567", "gold_field": "date_begin",
            "gold_artwork_ids": ["cma-1"], "meta": {"group": "noisy_false_premise"}}
    pred = {"qid": "pre-1", "status": "ok", "response": {
        "answer": "Không phải năm 1578, bức tranh được vẽ năm 1567. [IMG-01]",
        "abstained": False, "citations": ["IMG-01"],
        "evidence": [{"label": "IMG-01", "artwork_id": "cma-1", "date": "1567"}]}}
    row = classify_qa_item(item, pred)
    assert "HALLUCINATION" not in row["labels"]
    assert row["primary_label"] == "OK"
