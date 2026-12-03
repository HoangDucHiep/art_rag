"""Test metric đánh giá (§8.2): hàm thuần, tính tay."""

from __future__ import annotations

import pytest

from artrag.eval import metrics as m


# -- percentile ---------------------------------------------------------
def test_percentile_small_lists():
    assert m.percentile([], 50) is None
    assert m.percentile([7], 95) == 7
    assert m.percentile([10, 20], 50) == 15
    assert m.percentile([1, 2, 3, 4], 50) == 2.5
    assert m.percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)
    assert m.percentile([4, 1, 3, 2], 0) == 1
    assert m.percentile([4, 1, 3, 2], 100) == 4


# -- retrieval ----------------------------------------------------------
def test_recall_rr_precision():
    ranked = ["a", "b", "c", "d", "e", "f"]
    assert m.recall_at_k(ranked, ["c"], 1) == 0.0
    assert m.recall_at_k(ranked, ["c"], 3) == 1.0
    assert m.recall_at_k(ranked, [], 3) == 0.0
    assert m.recall_at_k([], ["c"], 3) == 0.0
    assert m.reciprocal_rank(ranked, ["c"]) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(ranked, ["zzz"]) == 0.0
    far = [f"x{i}" for i in range(50)] + ["g"]
    assert m.reciprocal_rank(far, ["g"]) == 0.0  # rank 51 ngoài top-50
    assert m.reciprocal_rank(far[:49] + ["g"], ["g"]) == pytest.approx(1 / 50)
    assert m.precision_at_k(ranked, ["c"], 5) == pytest.approx(0.2)
    assert m.precision_at_k(["a"], ["a"], 5) == pytest.approx(0.2)  # mẫu số luôn là k
    assert m.precision_at_k(ranked, ["a", "b"], 5) == pytest.approx(0.4)


def _rp(qid, ids):
    return {"qid": qid, "ranked": [{"artwork_id": i, "score": 1.0} for i in ids]}


def test_compute_retrieval_metrics_breakdown():
    items = [
        {"qid": "q1", "split": "dev", "source": "visual_rewrite", "gold_artwork_ids": ["a"]},
        {"qid": "q2", "split": "test", "source": "visual_rewrite", "gold_artwork_ids": ["b"]},
        {"qid": "q3", "split": "test", "source": "known_item", "gold_artwork_ids": ["c"]},
        {"qid": "q4", "split": "test", "source": "known_item", "gold_artwork_ids": ["d"]},
    ]
    preds = [
        _rp("q1", ["a", "x"]),  # rank 1
        _rp("q2", ["x", "y", "z", "w", "v", "b"]),  # rank 6
        _rp("q3", ["x", "c"]),  # rank 2
        # q4 không có prediction -> bỏ qua
    ]
    r = m.compute_retrieval_metrics(preds, items)
    assert r["n"] == 3
    assert r["recall_at_1"] == pytest.approx(1 / 3)
    assert r["recall_at_5"] == pytest.approx(2 / 3)
    assert r["recall_at_10"] == pytest.approx(1.0)
    assert r["mrr"] == pytest.approx((1 + 1 / 6 + 1 / 2) / 3)
    assert r["precision_at_5"] == pytest.approx((0.2 + 0 + 0.2) / 3)
    assert r["by_source"]["known_item"]["n"] == 1
    assert r["by_source"]["known_item"]["mrr"] == pytest.approx(0.5)
    assert r["by_split"]["dev"]["recall_at_1"] == 1.0
    assert r["by_split"]["test"]["n"] == 2


def test_retrieval_empty():
    r = m.compute_retrieval_metrics([], [])
    assert r["n"] == 0 and r["mrr"] == 0.0 and r["recall_at_1"] == 0.0


def test_ranked_ids_form():
    items = [{"qid": "q", "split": "dev", "source": "s", "gold_artwork_ids": ["a"]}]
    r = m.compute_retrieval_metrics([{"qid": "q", "ranked_ids": ["x", "a"]}], items)
    assert r["mrr"] == 0.5


# -- chuẩn hoá + đáp án -------------------------------------------------
def test_normalize_and_diacritics():
    assert m.normalize_text("  Paul  Cézanne, (1839)! ") == "paul cézanne 1839"
    assert m.strip_diacritics("maruyama ōkyo đẹp") == "maruyama okyo dep"


def test_contains_with_and_without_diacritics():
    assert m.contains_match("Tác giả là Paul Cezanne.", "Paul Cezanne")
    assert m.contains_match("Tranh của Maruyama Okyo", "Maruyama Ōkyo")
    assert not m.contains_match("Tranh của Monet", "Paul Cezanne")
    assert not m.contains_match("abc", "")
    # ranh giới từ: 1500 không nằm trong 15000
    assert not m.contains_match("năm 15000", "1500")


def test_gold_token_recall():
    assert m.gold_token_recall("Do Paul vẽ", "Paul Cezanne") == 0.5
    assert m.gold_token_recall("Paul Cézanne", "Paul Cezanne") == 1.0
    assert m.gold_token_recall("x", "") == 0.0


def test_year_match():
    assert m.year_match("Vẽ năm 1890 tại Pháp", "1890")
    assert not m.year_match("Vẽ năm 1891", "1890")
    assert not m.year_match("Vẽ năm 18900", "1890")
    assert not m.year_match("không rõ", "1890")
    assert m.year_match("sinh năm 1839", "c. 1839")


def test_alias_match():
    assert m.alias_match("Tranh sơn dầu trên toan", "oil on canvas")
    assert m.alias_match("Chất liệu là sơn dầu trên vải.", "Oil on canvas")
    assert not m.alias_match("Tranh màu nước", "oil on canvas")
    assert m.alias_match("Thuộc văn hóa Nhật Bản", "Japan, Edo period")
    # alias dùng ranh giới từ, "ý" không khớp trong "ý nghĩa" ... nhưng ngay cả khi
    # đúng từ "ý" cũng chỉ khớp khi gold có "italy"
    assert not m.alias_match("có ý nghĩa", "Japan")
    assert m.alias_match("a", "oil on canvas", aliases={"oil on canvas": ["a"]})


def test_evaluate_answer():
    ev = m.evaluate_answer("Vẽ năm 1890", "1890", "date_begin")
    assert ev["year_match"] and ev["answer_correct"]
    ev = m.evaluate_answer("Tranh sơn dầu trên toan", "oil on canvas", "technique")
    assert not ev["contains"] and ev["alias_match"] and ev["answer_correct"]
    assert ev["year_match"] is None
    ev = m.evaluate_answer("Monet", "Paul Cezanne", "artist_name")
    assert not ev["answer_correct"]


# -- QA ---------------------------------------------------------------
def _resp(answer, abstained=False, cits=(), evidence=(), invalid=(), steps=(), total=None, vram=None):
    return {
        "answer": answer,
        "abstained": abstained,
        "citations": list(cits),
        "evidence": [{"label": l, "artwork_id": a} for l, a in evidence],
        "trace": {
            "steps": [{"name": n, "ms": ms} for n, ms in steps],
            "total_ms": total,
            "vram_peak_mb": vram,
            "invalid_citations": list(invalid),
        },
    }


def _item(qid, expected, gold_answer="Paul Cezanne", gold_field="artist_name",
          gold_ids=("cma-1",), group="g1", category=None, split="dev"):
    return {
        "qid": qid, "split": split, "category": category or "answerable",
        "expected_behavior": expected, "gold_answer": gold_answer,
        "gold_field": gold_field, "gold_artwork_ids": list(gold_ids),
        "meta": {"group": group},
    }


def test_qa_answer_and_coverage():
    items = [
        _item("a1", "answer"),
        _item("a2", "answer"),
        _item("a3", "answer", gold_answer="1890", gold_field="date_begin"),
        _item("a4", "answer", gold_answer="oil on canvas", gold_field="technique"),
    ]
    preds = [
        {"qid": "a1", "response": _resp("Paul Cezanne vẽ", cits=["IMG-01"], evidence=[("IMG-01", "cma-1")])},
        {"qid": "a2", "response": _resp("Không biết", abstained=True)},
        {"qid": "a3", "response": _resp("Năm 1890", cits=["IMG-01"], evidence=[("IMG-01", "cma-9")])},
        {"qid": "a4", "response": _resp("Sơn dầu trên toan", cits=["IMG-02"], evidence=[("IMG-02", "cma-1")])},
    ]
    r = m.compute_qa_metrics(preds, items)
    a = r["answer"]
    assert a["n_expected_answer"] == 4 and a["n_answered"] == 3
    assert a["coverage"] == pytest.approx(0.75)
    assert a["contains"] == pytest.approx(2 / 3)  # a1, a3 ("1890")
    assert a["alias_match"] == pytest.approx(1 / 3)
    assert a["year_match"] == 1.0 and a["n_year_items"] == 1
    assert a["answer_correct"] == 1.0
    assert a["answer_correct_overall"] == pytest.approx(0.75)
    assert a["by_field"]["technique"]["correct"] == 1
    # abstention: a2 abstain khi expected answer -> sai; over_abstain = 1/4
    ab = r["abstention"]
    assert ab["over_abstain_rate"] == pytest.approx(0.25)
    assert ab["abstention_accuracy"] == pytest.approx(0.75)
    # citation: 3 item không từ chối, mỗi item 1 citation; đúng gold: a1, a4
    c = r["citation"]
    assert c["n_eval"] == 3
    assert c["citation_precision"] == pytest.approx(2 / 3)
    assert c["citation_hit"] == pytest.approx(2 / 3)
    assert c["invalid_citation_rate"] == 0.0


def test_citation_edges_and_invalid_rate():
    items = [_item("a1", "answer"), _item("a2", "answer")]
    preds = [
        # 2 citation, 1 trỏ gold, 1 trỏ ảnh khác; 1 invalid bị loại ở hậu kiểm
        {"qid": "a1", "response": _resp("x", cits=["IMG-01", "IMG-02"],
                                        evidence=[("IMG-01", "cma-1"), ("IMG-02", "cma-2")],
                                        invalid=["IMG-09"])},
        # không có citation
        {"qid": "a2", "response": _resp("y")},
    ]
    c = m.compute_qa_metrics(preds, items)["citation"]
    assert c["n_eval"] == 2 and c["n_with_citation"] == 1
    assert c["citation_precision"] == pytest.approx(0.5)
    assert c["citation_hit"] == pytest.approx(0.5)  # 1/2 item
    assert c["invalid_citation_rate"] == pytest.approx(1 / 3)
    assert c["answers_with_invalid_rate"] == pytest.approx(0.5)


def test_citation_no_eval_items():
    items = [_item("u1", "abstain", gold_ids=())]
    preds = [{"qid": "u1", "response": _resp("", abstained=True)}]
    c = m.compute_qa_metrics(preds, items)["citation"]
    assert c["n_eval"] == 0 and c["citation_precision"] == 0.0 and c["citation_hit"] == 0.0


def test_abstention_prf_and_groups():
    items = [
        _item("u1", "abstain", group="outside"),
        _item("u2", "abstain", group="outside"),
        _item("u3", "abstain", group="missing"),
        _item("a1", "answer", group="title"),
        _item("a2", "answer", group="title"),
    ]
    preds = [
        {"qid": "u1", "response": _resp("", abstained=True)},   # TP
        {"qid": "u2", "response": _resp("bịa")},                # FN
        {"qid": "u3", "response": _resp("", abstained=True)},   # TP
        {"qid": "a1", "response": _resp("", abstained=True)},   # FP
        {"qid": "a2", "response": _resp("ok")},                 # TN
    ]
    ab = m.compute_qa_metrics(preds, items)["abstention"]
    assert (ab["tp"], ab["fp"], ab["fn"], ab["tn"]) == (2, 1, 1, 1)
    assert ab["precision"] == pytest.approx(2 / 3)
    assert ab["recall"] == pytest.approx(2 / 3)
    assert ab["f1"] == pytest.approx(2 / 3)
    assert ab["abstention_accuracy"] == pytest.approx(3 / 5)
    assert ab["over_abstain_rate"] == pytest.approx(0.5)
    assert ab["by_group"]["outside"]["accuracy"] == pytest.approx(0.5)
    assert ab["by_group"]["title"]["abstain_rate"] == pytest.approx(0.5)


def test_all_abstained_and_empty():
    items = [_item("u1", "abstain"), _item("a1", "answer")]
    preds = [
        {"qid": "u1", "response": _resp("", abstained=True)},
        {"qid": "a1", "response": _resp("", abstained=True)},
    ]
    r = m.compute_qa_metrics(preds, items)
    assert r["answer"]["coverage"] == 0.0 and r["answer"]["answer_correct"] == 0.0
    assert r["abstention"]["recall"] == 1.0 and r["abstention"]["over_abstain_rate"] == 1.0
    e = m.compute_qa_metrics([], [])
    assert e["n"] == 0 and e["abstention"]["f1"] is None  # không xác định
    assert e["groundedness"] == {"mean": None, "n": 0}
    assert e["performance"]["total"]["p50"] is None


def test_correct_premise_both_ways():
    items = [
        _item("p1", "correct_premise", gold_answer="Pierre-Auguste Renoir"),
        _item("p2", "correct_premise", gold_answer="Pierre-Auguste Renoir"),
        _item("p3", "correct_premise", gold_answer="Pierre-Auguste Renoir"),
        _item("p4", "correct_premise", gold_answer="1890", gold_field="date_begin"),
    ]
    preds = [
        {"qid": "p1", "response": _resp("Không phải Monet mà là Pierre-Auguste Renoir vẽ.")},
        {"qid": "p2", "response": _resp("", abstained=True)},
        {"qid": "p3", "response": _resp("Monet vẽ vì ông thích cảnh sông.")},
        {"qid": "p4", "response": _resp("Thực ra là năm 1890.")},
    ]
    ab = m.compute_qa_metrics(preds, items)["abstention"]
    assert ab["premise_corrected"] == 2
    assert ab["premise_abstained"] == 1
    assert ab["premise_accepted"] == 1
    assert ab["abstention_accuracy"] == pytest.approx(0.75)
    # correct_premise không tính vào precision/recall của abstain
    assert ab["tp"] == ab["fp"] == ab["fn"] == ab["tn"] == 0


def test_groundedness_and_performance():
    items = [_item("a1", "answer"), _item("a2", "answer"), _item("a3", "answer")]
    preds = [
        {"qid": "a1", "groundedness": {"groundedness": 1.0}, "response": _resp(
            "Paul Cezanne", steps=[("retrieve", 100), ("llm", 1000)], total=1200, vram=2000)},
        {"qid": "a2", "groundedness": {"groundedness": 0.5}, "response": _resp(
            "Paul Cezanne", steps=[("retrieve", 200), ("llm", 3000)], total=3300, vram=3000)},
        {"qid": "a3", "groundedness": {"groundedness": None}, "response": _resp("Paul Cezanne")},
    ]
    r = m.compute_qa_metrics(preds, items)
    assert r["groundedness"] == {"mean": 0.75, "n": 2}
    perf = r["performance"]
    assert perf["steps"]["retrieve"]["p50"] == 150
    assert perf["steps"]["llm"]["p95"] == pytest.approx(2900)
    assert perf["total"]["p50"] == 2250
    assert perf["vram_peak_mb"] == 3000


def test_error_prediction_counts_as_abstained():
    items = [_item("a1", "answer")]
    r = m.compute_qa_metrics([{"qid": "a1", "status": "error", "error": "boom"}], items)
    assert r["n_error"] == 1
    assert r["answer"]["coverage"] == 0.0


def test_by_split():
    items = [_item("a1", "answer", split="dev"), _item("a2", "answer", split="test")]
    preds = [{"qid": q, "response": _resp("Paul Cezanne")} for q in ("a1", "a2")]
    r = m.compute_qa_metrics(preds, items)
    assert set(r["by_split"]) == {"dev", "test"}
    assert r["by_split"]["dev"]["n"] == 1


def test_error_items_excluded_from_quality_metrics():
    """Item lỗi (pipeline ERROR, abstained=True) không được tính là từ chối đúng."""
    from artrag.eval.metrics import compute_qa_metrics

    items = [
        {"qid": "out-1", "split": "test", "expected_behavior": "abstain",
         "gold_artwork_ids": [], "gold_answer": None, "gold_field": None, "meta": {}},
        {"qid": "out-2", "split": "test", "expected_behavior": "abstain",
         "gold_artwork_ids": [], "gold_answer": None, "gold_field": None, "meta": {}},
    ]
    preds = [
        {"qid": "out-1", "status": "error",
         "response": {"answer": "", "abstained": True, "abstain_reason": "ERROR"}},
        {"qid": "out-2", "status": "ok",
         "response": {"answer": "x [IMG-01]", "abstained": False, "citations": []}},
    ]
    m = compute_qa_metrics(preds, items)
    assert m["n_error"] == 1 and m["n_scored"] == 1
    assert m["abstention"]["n"] == 1
    assert m["abstention"]["abstention_accuracy"] == 0.0


# ---------------------------------------------------------------------------
# Alias chất liệu tiếng Việt + quy tắc phòng trưng bày (2026-12-03)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    ["dầu trên canvas", "sơn dầu trên vải", "sơn dầu trên toan", "dầu trên vải canvas"],
)
def test_alias_oil_on_canvas_variants(answer: str) -> None:
    assert m.evaluate_answer(f"Chất liệu: {answer}.", "oil on canvas", "technique")["answer_correct"]


@pytest.mark.parametrize(
    "gold,answer",
    [
        ("ink on silk", "mực trên lụa"),
        ("ink and color on paper", "mực và màu trên giấy"),
        ("gum tempera", "màu keo"),
        ("hanging scroll", "tranh cuộn treo"),
        ("handscroll", "tranh cuộn ngang"),
        ("album leaf", "trang album"),
        ("gold", "vàng"),
        ("paper", "giấy"),
        ("silk", "lụa"),
        ("canvas", "vải"),
        ("wood", "tấm gỗ"),
        ("oil on panel", "sơn dầu trên gỗ"),
    ],
)
def test_alias_vietnamese_material_renderings(gold: str, answer: str) -> None:
    assert m.evaluate_answer(f"Đó là {answer}.", gold, "technique")["answer_correct"]


def test_alias_wrong_material_still_fails() -> None:
    assert not m.evaluate_answer("Tranh khắc gỗ.", "ink on silk", "technique")["answer_correct"]


def test_location_match_room_number_or_full_name() -> None:
    gold = "215 French, German, and Dutch"
    assert m.evaluate_answer("Trưng bày ở phòng 215.", gold, "current_location")["answer_correct"]
    assert m.evaluate_answer(
        "Phòng French, German, and Dutch.", gold, "current_location"
    )["answer_correct"]
    assert m.evaluate_answer("Phòng 117A.", "117A Italian Renaissance", "current_location")[
        "answer_correct"
    ]


def test_location_match_conservative_negatives() -> None:
    gold = "117A Italian Renaissance"
    assert not m.evaluate_answer("Phòng Medieval Art.", gold, "current_location")["answer_correct"]
    assert not m.evaluate_answer("Phòng 117.", gold, "current_location")["answer_correct"]
    # Chỉ nhắc một phần tên phòng nhiều từ -> không đúng.
    assert not m.evaluate_answer("Phòng French.", "215 French, German, and Dutch", "current_location")[
        "answer_correct"
    ]
    # Quy tắc chỉ áp dụng cho current_location.
    assert not m.evaluate_answer("Phòng 215.", "215 French, German, and Dutch", "technique")[
        "answer_correct"
    ]


def test_alias_technique_requires_all_materials():
    gold = "Gum tempera, ink, and gold on paper"
    assert not m.alias_match("Vẽ trên giấy", gold, require_all=True)
    assert m.alias_match("màu keo, mực và vàng trên giấy", gold, require_all=True)
    assert m.alias_match("dầu trên canvas", "oil on canvas", require_all=True)
    ev = m.evaluate_answer("Tranh được vẽ bằng chất liệu giấy [IMG-01].", gold, gold_field="technique")
    assert not ev["answer_correct"]
