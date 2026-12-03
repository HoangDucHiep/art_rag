"""Kiểm thử điều phối ma trận đánh giá không cần GPU."""

from __future__ import annotations

import json
from pathlib import Path

from artrag.eval import run_matrix as M


def _experiments(directory: Path, names: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / f"{name}.yaml").write_text("eval_run:\n  task: qa\n", encoding="utf-8")


def test_experiment_selection_and_order(tmp_path):
    _experiments(
        tmp_path,
        [
            "base", "chunk_sentence", "t1_z", "t1_a", "t2_b", "t3_c", "t4_calib",
        ],
    )

    assert M.select_experiments(tmp_path, ["T3", "T1", "T4", "T2"]) == [
        "base", "t1_a", "t1_z", "t2_b", "t3_c", "t4_calib",
    ]
    assert M.select_experiments(tmp_path, ["T1"], ["t3_c", "t1_a"]) == [
        "t3_c", "t1_a",
    ]


def test_dry_run_prints_plan_only(tmp_path, monkeypatch, capsys):
    _experiments(tmp_path / "experiments", ["base", "t1_test", "t2_test"])
    monkeypatch.setattr(M, "EXPERIMENTS_DIR", tmp_path / "experiments")

    rc = M.main(
        [
            "--tables", "T2,T1", "--split", "test", "--profile", "api",
            "--set", "retrieval.fuse=rrf", "--groundedness", "--dry-run",
            "--results-dir", str(tmp_path / "out"),
        ]
    )

    output = capsys.readouterr().out
    assert rc == 0
    assert output.index("--exp base") < output.index("--exp t1_test") < output.index("--exp t2_test")
    assert output.count("--resume") == 3
    assert output.count("--profile api") == 3
    assert output.count("--groundedness") == 3
    assert "artrag.eval.aggregate" in output and "artrag.eval.plots" in output
    assert not (tmp_path / "out").exists()


def test_failure_does_not_stop_later_experiments(tmp_path, monkeypatch, capsys):
    experiments = tmp_path / "experiments"
    _experiments(experiments, ["first", "broken", "last"])
    monkeypatch.setattr(M, "EXPERIMENTS_DIR", experiments)
    monkeypatch.setattr(M, "_rebuild_aggregate", lambda *_: None)
    monkeypatch.setattr(M, "_rebuild_plots", lambda: None)
    called: list[str] = []

    def fake_run(exp, **kwargs):
        called.append(exp)
        assert kwargs["resume"] is True
        if exp == "broken":
            raise RuntimeError("intentional test failure")
        return {}

    monkeypatch.setattr(M, "run_experiment", fake_run)
    results_dir = tmp_path / "results"

    rc = M.main(["--exps", "first,broken,last", "--results-dir", str(results_dir)])

    assert rc == 1
    assert called == ["first", "broken", "last"]
    assert "| broken | error |" in capsys.readouterr().out
    log = (results_dir / "run_matrix_log.md").read_text(encoding="utf-8")
    assert "| first | ok |" in log
    assert "| broken | error |" in log
    assert "| last | ok |" in log


def test_skip_done_requires_matching_split_and_item_counts(tmp_path, monkeypatch):
    experiments = tmp_path / "experiments"
    _experiments(experiments, ["already_done"])
    monkeypatch.setattr(M, "EXPERIMENTS_DIR", experiments)
    monkeypatch.setattr(M, "expected_item_counts", lambda *_a, **_kw: {"qa": 2})
    monkeypatch.setattr(M, "_rebuild_aggregate", lambda *_: None)
    monkeypatch.setattr(M, "_rebuild_plots", lambda: None)
    results_dir = tmp_path / "results"
    output = results_dir / "already_done" / "metrics.json"
    output.parent.mkdir(parents=True)
    output.write_text(
        json.dumps({"meta": {"split": "test", "n": {"qa": 2}}}), encoding="utf-8"
    )
    called: list[str] = []
    monkeypatch.setattr(M, "run_experiment", lambda exp, **_kw: called.append(exp))

    rc = M.main(
        ["--exps", "already_done", "--split", "test", "--skip-done",
         "--results-dir", str(results_dir)]
    )

    assert rc == 0
    assert called == []
    assert "| already_done | skipped |" in (results_dir / "run_matrix_log.md").read_text(
        encoding="utf-8"
    )


def test_is_done_rejects_smaller_or_wrong_split_metrics(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({"meta": {"split": "test", "n": {"qa": 3}}}), encoding="utf-8"
    )

    assert M.is_done(path, "test", {"qa": 3})
    assert not M.is_done(path, "test", {"qa": 4})
    assert not M.is_done(path, "dev", {"qa": 3})
