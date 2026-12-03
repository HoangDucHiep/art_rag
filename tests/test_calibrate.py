"""Test hiệu chỉnh ngưỡng offline với kết quả giả (không GPU, không model)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from artrag.eval import calibrate as C
from artrag.pipeline.abstain import check_abstain, compute_gate_signals


def _cand(aid, text, clip, final):
    return SimpleNamespace(artwork_id=aid, s_text_raw=text, s_clip_raw=clip, s_final=final)


# (qid, behavior, qtype, candidates)
CASES = [
    ("q1", "answer", "GENERAL", [_cand("a", 0.8, 0.30, 0.9), _cand("b", 0.5, 0.2, 0.5)]),
    ("q2", "answer", "GENERAL", [_cand("a", 0.55, 0.20, 0.7)]),
    ("q3", "abstain", "GENERAL", [_cand("a", 0.30, 0.15, 0.3)]),
    ("q4", "abstain", "GENERAL", [_cand("a", 0.50, 0.20, 0.4)]),
    ("q5", "answer", "MEDIUM", [_cand("a", 0.8, 0.3, 0.80), _cand("b", 0.8, 0.3, 0.78)]),
]
FIELDS = {"a": {"technique": "oil"}, "b": {"technique": "tempera"}}


def _write(tmp_path: Path, exp="t4_calib", logged=(0.45, 0.24, 0.05), strip=False):
    items, preds = [], []
    for qid, behavior, qtype, cands in CASES:
        items.append({"qid": qid, "split": "dev", "expected_behavior": behavior,
                      "gold_answer": "tranh dầu", "gold_field": "technique",
                      "gold_artwork_ids": ["a"]})
        sig = compute_gate_signals(cands, qtype=qtype, field_values=FIELDS)
        gate = check_abstain(cands, qtype=qtype, field_values=FIELDS, tau_text=logged[0],
                             tau_clip=logged[1], delta=logged[2])
        resp = {"abstained": False, "answer": "tranh dầu [IMG-01]", "citations": [],
                "evidence": [], "trace": {"abstain": {"gate": gate.to_dict(), "post": None}}}
        if not strip:
            resp["trace"]["abstain"]["signals"] = sig
        preds.append({"qid": qid, "status": "ok", "response": resp,
                      "_gate": gate.abstained})
    d = tmp_path / exp
    d.mkdir(parents=True)
    (d / "predictions_qa.jsonl").write_text(
        "\n".join(json.dumps(p) for p in preds), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps({"meta": {"split": "dev"}}), encoding="utf-8")
    qa = tmp_path / "qa.jsonl"
    qa.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    return qa, preds


def test_simulate_reproduces_logged_gate(tmp_path):
    qa, preds = _write(tmp_path)
    rows = C.load_rows(tmp_path, "t4_calib", qa)
    sim = C.simulate(rows, 0.45, 0.24, 0.05)
    got = {p["qid"]: p["response"]["abstained"] for p in sim["predictions"]}
    want = {p["qid"]: p["_gate"] for p in preds}
    assert got == want
    assert any(want.values()) and not all(want.values())
    assert sim["n_gate_abstained"] == sum(want.values())


def test_stricter_tau_abstains_more(tmp_path):
    qa, _ = _write(tmp_path)
    rows = C.load_rows(tmp_path, "t4_calib", qa)
    loose = C.simulate(rows, 0.30, 0.18, 0.0)["n_gate_abstained"]
    strict = C.simulate(rows, 0.70, 0.32, 0.1)["n_gate_abstained"]
    assert strict > loose


def test_sweep_grid_size_and_keys(tmp_path):
    qa, _ = _write(tmp_path)
    rows = C.load_rows(tmp_path, "t4_calib", qa)
    out = C.sweep(rows, {"tau_text": [0.3, 0.7], "tau_clip": [0.2], "delta": [0.0, 0.1]})
    assert len(out) == 4
    for key in ("abstain_precision", "abstain_recall", "abstain_f1", "coverage",
                "answer_correct_overall", "over_abstain_rate"):
        assert key in out[0]


def test_operating_point_respects_coverage_floor():
    rows = [
        {"tau_text": 0.3, "abstain_f1": 0.9, "coverage": 0.5, "answer_correct_overall": 0.4},
        {"tau_text": 0.4, "abstain_f1": 0.7, "coverage": 0.85, "answer_correct_overall": 0.6},
        {"tau_text": 0.5, "abstain_f1": 0.7, "coverage": 0.9, "answer_correct_overall": 0.7},
        {"tau_text": 0.6, "abstain_f1": 0.6, "coverage": 0.95, "answer_correct_overall": 0.9},
    ]
    op = C.choose_operating_point(rows, 0.8)
    assert op["tau_text"] == 0.5 and not op["relaxed"]  # hòa F1 -> đúng tổng thể cao hơn
    assert C.choose_operating_point(rows, 0.0)["tau_text"] == 0.3
    relaxed = C.choose_operating_point(rows, 0.99)
    assert relaxed["relaxed"] and relaxed["tau_text"] == 0.6


def test_missing_signals_error(tmp_path):
    qa, _ = _write(tmp_path, strip=True)
    with pytest.raises(C.MissingSignalsError, match="chạy lại"):
        C.load_rows(tmp_path, "t4_calib", qa)


def test_calibrate_cli_writes_outputs(tmp_path, capsys):
    qa, _ = _write(tmp_path)
    code = C.main(["--exp", "t4_calib", "--results-dir", str(tmp_path), "--qa-file", str(qa),
                   "--min-coverage", "0.5"])
    assert code == 0
    assert (tmp_path / "tables" / "T4_abstention.md").exists()
    assert (tmp_path / "tables" / "T4_abstention.csv").exists()
    cal = json.loads((tmp_path / "t4_calib" / "calibration.json").read_text(encoding="utf-8"))
    assert {"tau_text", "tau_clip", "delta"} <= set(cal["chosen"])
    assert "tau_text:" in capsys.readouterr().out


def test_calibrate_cli_fails_clearly_on_old_runs(tmp_path, capsys):
    qa, _ = _write(tmp_path, strip=True)
    code = C.main(["--exp", "t4_calib", "--results-dir", str(tmp_path), "--qa-file", str(qa)])
    assert code == 2
    assert "signals" in capsys.readouterr().err
