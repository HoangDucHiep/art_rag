"""Test vẽ biểu đồ (matplotlib Agg) với metrics giả."""

from __future__ import annotations

from artrag.eval import plots as P


def _qa(correct=0.6, perf=True):
    qa = {
        "answer": {"answer_correct_overall": correct},
        "citation": {"citation_precision": 0.7},
        "groundedness": {"mean": 0.8},
        "abstention": {"abstention_accuracy": 0.75, "f1": 0.5},
    }
    if perf:
        qa["performance"] = {"steps": {"retrieve": {"p50": 120.0}, "generate": {"p50": 900.0}}}
    return qa


METRICS = {
    "base": {"qa": _qa(), "retrieval": {"recall_at_1": 0.4, "recall_at_5": 0.6,
                                         "recall_at_10": 0.7, "mrr": 0.5}},
    "t1_clip": {"retrieval": {"recall_at_1": 0.3, "mrr": 0.4}},
    "t2_no_rag": {"qa": _qa(0.3)},
    "t3_no_gate": {"qa": _qa(0.5, perf=False)},
}


def _ok(path):
    assert path is not None and path.exists() and path.stat().st_size > 0
    assert path.suffix == ".png"


def test_each_plot_writes_png(tmp_path):
    _ok(P.plot_retrieval(METRICS, tmp_path))
    _ok(P.plot_end2end(METRICS, "t2_", tmp_path))
    _ok(P.plot_end2end(METRICS, "t3_", tmp_path))
    _ok(P.plot_latency(METRICS, tmp_path))
    sweep = [
        {"tau_text": t, "tau_clip": 0.24, "delta": 0.05, "abstain_precision": 0.5 + t / 4,
         "abstain_recall": 1 - t / 2, "abstain_f1": 0.6 - abs(t - 0.5), "coverage": 1 - t / 2}
        for t in (0.3, 0.4, 0.5, 0.6)
    ]
    _ok(P.plot_abstention_curve(sweep, sweep[2], tmp_path))


def test_partial_metrics_do_not_crash(tmp_path):
    partial = {"base": {"qa": {"answer": {}}}, "t2_x": {"meta": {}}, "t1_y": {"retrieval": {}}}
    assert P.plot_retrieval(partial, tmp_path) is None
    assert P.plot_latency(partial, tmp_path) is None
    assert P.plot_abstention_curve([], None, tmp_path) is None
    assert P.plot_end2end({}, "t2_", tmp_path) is None
    mixed = {"base": {"qa": {"answer": {"answer_correct_overall": 0.5}}}}
    _ok(P.plot_end2end(mixed, "t2_", tmp_path))


def test_plot_all_on_results_dir(tmp_path):
    import json

    for exp, m in METRICS.items():
        (tmp_path / exp).mkdir()
        (tmp_path / exp / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    out = tmp_path / "figs"
    written = P.plot_all(tmp_path, out)
    assert len(written) >= 3 and all(p.exists() for p in written)
