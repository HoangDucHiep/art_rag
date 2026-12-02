"""Test run_eval với pipeline/retriever giả (không cần GPU hay model)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from artrag.config import Config
from artrag.eval import run_eval as R


def _cfg(**eval_run):
    er = {"task": "both", "mode": "rag", "split": "all"}
    er.update(eval_run)
    return Config(
        {
            "profile": "test",
            "llm": {"backend": "fake", "model": "m"},
            "backends": {"fake": {"model": "fake-model"}},
            "eval": {"groundedness": {"enabled": False, "threshold": 0.5}},
            "eval_run": er,
            "paths": {},
        }
    )


QA = [
    {"qid": "q1", "split": "dev", "category": "answerable", "expected_behavior": "answer",
     "gold_answer": "Paul Cezanne", "gold_field": "artist_name", "gold_artwork_ids": ["cma-1"],
     "question_vi": "Ai vẽ?", "meta": {"group": "title"}},
    {"qid": "q2", "split": "test", "category": "unanswerable", "expected_behavior": "abstain",
     "gold_answer": "", "gold_field": None, "gold_artwork_ids": [],
     "question_vi": "Mona Lisa?", "meta": {"group": "outside"}},
    {"qid": "q3", "split": "test", "category": "answerable", "expected_behavior": "answer",
     "gold_answer": "1890", "gold_field": "date_begin", "gold_artwork_ids": ["cma-3"],
     "question_vi": "Năm nào?", "meta": {"group": "title"}},
]
RET = [
    {"qid": "v1", "split": "dev", "query_vi": "a", "source": "visual_rewrite", "gold_artwork_ids": ["a"]},
    {"qid": "v2", "split": "test", "query_vi": "b", "source": "known_item", "gold_artwork_ids": ["b"]},
]


def _resp(answer, abstained=False):
    return {
        "answer": answer, "abstained": abstained, "citations": [] if abstained else ["IMG-01"],
        "evidence": [{"label": "IMG-01", "artwork_id": "cma-1"}],
        "trace": {"steps": [{"name": "llm", "ms": 10}], "total_ms": 20, "invalid_citations": []},
    }


class FakeAnswer:
    def __init__(self, fail=()):
        self.calls: list[str] = []
        self.fail = set(fail)

    def __call__(self, item):
        self.calls.append(item["qid"])
        if item["qid"] in self.fail:
            raise RuntimeError("boom")
        if item["expected_behavior"] == "abstain":
            return _resp("", abstained=True)
        return _resp("Paul Cezanne vẽ năm 1890")


def fake_rank(item):
    return {"ranked": [{"artwork_id": "x", "score": 0.9}, {"artwork_id": item["gold_artwork_ids"][0], "score": 0.5}]}


def _run(tmp_path, **kw):
    base = dict(
        exp="e", cfg=_cfg(), answer_fn=FakeAnswer(), rank_fn=fake_rank,
        qa_items=QA, retrieval_items=RET, results_dir=tmp_path, log=lambda m: None,
    )
    base.update(kw)
    return R.run_experiment(**base)


def lines(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_predictions_and_metrics_structure(tmp_path):
    res = _run(tmp_path)
    out = tmp_path / "e"
    qa = lines(out / "predictions_qa.jsonl")
    assert [r["qid"] for r in qa] == ["q1", "q2", "q3"]
    assert all(r["status"] == "ok" and "response" in r for r in qa)
    ret = lines(out / "predictions_retrieval.jsonl")
    assert len(ret) == 2 and "latency_ms" in ret[0]
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert set(m) == {"qa", "retrieval", "meta"}
    assert {"answer", "citation", "abstention", "groundedness", "performance"} <= set(m["qa"])
    assert m["retrieval"]["mrr"] == pytest.approx(0.5)
    meta = m["meta"]
    assert meta["exp"] == "e" and meta["llm"] == {"backend": "fake", "model": "fake-model"}
    assert {"config_hash", "profile", "run_date", "git_commit", "n", "split"} <= set(meta)
    assert (out / "config.yaml").exists()
    assert res["qa"]["abstention"]["abstention_accuracy"] == 1.0


def test_split_and_limit(tmp_path):
    fa = FakeAnswer()
    _run(tmp_path, answer_fn=fa, split="test", task="qa")
    assert fa.calls == ["q2", "q3"]
    fa2 = FakeAnswer()
    _run(tmp_path, exp="e2", answer_fn=fa2, task="qa", limit=1)
    assert fa2.calls == ["q1"]
    out = tmp_path / "e2"
    assert not (out / "predictions_retrieval.jsonl").exists()
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8")).get("retrieval") is None


def test_resume_skips_done(tmp_path):
    _run(tmp_path, task="qa", limit=2)
    fa = FakeAnswer()
    _run(tmp_path, task="qa", resume=True, answer_fn=fa)
    assert fa.calls == ["q3"]  # q1, q2 đã xong
    assert len(lines(tmp_path / "e" / "predictions_qa.jsonl")) == 3
    # không resume -> chạy lại từ đầu, file bị ghi mới
    fa2 = FakeAnswer()
    _run(tmp_path, task="qa", answer_fn=fa2)
    assert fa2.calls == ["q1", "q2", "q3"]
    assert len(lines(tmp_path / "e" / "predictions_qa.jsonl")) == 3


def test_error_item_recorded_and_run_continues(tmp_path):
    fa = FakeAnswer(fail={"q1"})
    res = _run(tmp_path, answer_fn=fa, task="qa")
    rows = lines(tmp_path / "e" / "predictions_qa.jsonl")
    assert [r["status"] for r in rows] == ["error", "ok", "ok"]
    assert "boom" in rows[0]["error"]
    assert res["qa"]["n_error"] == 1 and res["meta"]["n"]["qa_errors"] == 1
    # resume chạy lại item lỗi
    fa2 = FakeAnswer()
    _run(tmp_path, task="qa", resume=True, answer_fn=fa2)
    assert fa2.calls == ["q1"]


def test_retrieval_error_item(tmp_path):
    def bad(item):
        if item["qid"] == "v1":
            raise ValueError("x")
        return fake_rank(item)

    res = _run(tmp_path, rank_fn=bad, task="retrieval")
    assert res["retrieval"]["n_error"] == 1
    assert res["retrieval"]["n"] == 2


def test_pipeline_error_response_marked(tmp_path):
    def err(item):
        return {"answer": "", "abstained": True, "abstain_reason": "ERROR", "detail": "ValueError: x"}

    _run(tmp_path, answer_fn=err, task="qa", limit=1)
    row = lines(tmp_path / "e" / "predictions_qa.jsonl")[0]
    assert row["status"] == "error" and "ValueError" in row["error"]


def test_groundedness_import_failure_nonfatal(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "artrag.eval.groundedness", None)  # import -> ImportError
    import artrag.eval as pkg  # module đã import trước (test khác) -> gỡ thuộc tính gói

    monkeypatch.delattr(pkg, "groundedness", raising=False)
    res = _run(tmp_path, task="qa", groundedness=True)
    assert res["qa"]["groundedness"]["n"] == 0
    assert "groundedness" in capsys.readouterr().err


def test_groundedness_applied(tmp_path, monkeypatch):
    fake = types.ModuleType("artrag.eval.groundedness")
    fake.make_nli_fn = lambda cfg=None, registry=None: (lambda p, h: 1.0)
    fake.score_groundedness = lambda answer, evidence, nli_fn, threshold=0.5: {
        "groundedness": 0.5, "n_cited_sentences": 2, "n_grounded": 1,
        "n_uncited_sentences": 0, "sentences": [],
    }
    monkeypatch.setitem(sys.modules, "artrag.eval.groundedness", fake)
    import artrag.eval as pkg
    monkeypatch.setattr(pkg, "groundedness", fake, raising=False)
    res = _run(tmp_path, task="qa", groundedness=True)
    assert res["qa"]["groundedness"] == {"mean": 0.5, "n": 2}  # q2 abstain -> bỏ qua
    rows = lines(tmp_path / "e" / "predictions_qa.jsonl")
    assert rows[0]["groundedness"]["n_grounded"] == 1


def test_select_items_and_dedupe():
    assert [i["qid"] for i in R.select_items(QA, "dev")] == ["q1"]
    assert [i["qid"] for i in R.select_items(QA, "all", 2)] == ["q1", "q2"]
    assert R.select_items(QA, "all", 0) == []
    rows = [{"qid": "a", "v": 1}, {"qid": "b", "v": 1}, {"qid": "a", "v": 2}]
    assert [r["v"] for r in R.dedupe_last(rows)] == [2, 1]


def test_invalid_task(tmp_path):
    with pytest.raises(ValueError):
        _run(tmp_path, task="nope")


def test_all_experiment_files_load():
    from artrag.config import EXPERIMENTS_DIR, load_config

    names = sorted(p.stem for p in EXPERIMENTS_DIR.glob("*.yaml") if not p.stem.startswith("chunk_"))
    assert {"base", "t1_text_only", "t2_no_rag", "t3_k5"} <= set(names)
    for name in names:
        cfg = load_config(profile="local", experiment=name)
        assert cfg.get("eval_run.task") in ("qa", "retrieval", "both"), name
        assert cfg.get("eval_run.mode") in ("rag", "no_rag", "retrieval_only"), name
