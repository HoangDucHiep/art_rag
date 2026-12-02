"""Unit test cho artrag.eval.aggregate (không cần GPU/model)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from artrag.eval.aggregate import (
    aggregate_results,
    collect,
    format_markdown_table,
    main,
)


def _write_metrics(results_dir: Path, exp: str, payload: dict) -> None:
    d = results_dir / exp
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _qa_block(
    *,
    n: int = 10,
    n_error: int = 0,
    correct: float = 0.8,
    groundedness: float | None = 0.9,
    p50: float | None = 123.4567,
    p95: float | None = 456.7891,
    steps: dict | None = None,
    vram: float | None = 1500.5,
) -> dict:
    return {
        "n": n,
        "n_error": n_error,
        "n_scored": n - n_error,
        "answer": {
            "answer_correct": correct,
            "answer_correct_overall": correct * 0.9,
            "coverage": 0.9,
        },
        "citation": {
            "citation_precision": 0.85,
            "citation_hit": 0.9,
        },
        "groundedness": {"mean": groundedness, "n": n if groundedness is not None else 0},
        "abstention": {
            "abstention_accuracy": 0.8,
            "f1": 0.75,
            "over_abstain_rate": 0.1,
            "premise_corrected": 2,
            "premise_accepted": 1,
        },
        "performance": {
            "steps": steps or {},
            "total": {"n": n, "mean": p50, "p50": p50, "p95": p95},
            "vram_peak_mb": vram,
        },
        "by_split": {},
    }


def _ret_block(*, n: int = 20, r1: float = 0.5, p50: float | None = 42.1234) -> dict:
    return {
        "n": n,
        "n_error": 0,
        "recall_at_1": r1,
        "recall_at_5": 0.75,
        "recall_at_10": 0.9,
        "mrr": 0.625,
        "precision_at_5": 0.15,
        "latency_ms": {"p50": p50, "p95": 80.0, "n": n},
        "by_split": {},
    }


def test_collect_skips_missing_and_broken_with_warnings(tmp_path: Path, capsys) -> None:
    _write_metrics(tmp_path, "base", {"meta": {"exp": "base"}, "qa": _qa_block()})
    (tmp_path / "missing_exp").mkdir()
    (tmp_path / "broken_exp").mkdir()
    (tmp_path / "broken_exp" / "metrics.json").write_text("{bad json", encoding="utf-8")
    (tmp_path / "list_exp").mkdir()
    (tmp_path / "list_exp" / "metrics.json").write_text("[1, 2]", encoding="utf-8")
    # Thư mục tables do aggregate tạo ra không có metrics.json -> bỏ qua không cảnh báo.
    (tmp_path / "tables").mkdir()

    got = collect(tmp_path)
    assert list(got.keys()) == ["base"]

    err = capsys.readouterr().err
    assert "missing_exp" in err
    assert "broken_exp" in err
    assert "list_exp" in err
    assert "tables" not in err


def test_collect_nonexistent_dir_returns_empty(tmp_path: Path, capsys) -> None:
    got = collect(tmp_path / "does_not_exist")
    assert got == {}
    assert "CẢNH BÁO" in capsys.readouterr().err


def test_format_markdown_table_handles_none_nan_ints_floats_and_pipes() -> None:
    rows = [
        {"exp": "base", "desc": "a | b", "n": 3, "score": 0.12345, "missing": None},
        {"exp": "other", "desc": "", "n": 0, "score": float("nan"), "missing": None},
    ]
    md = format_markdown_table(rows, ["exp", "desc", "n", "score", "missing"])
    lines = md.strip().splitlines()
    assert lines[0] == "| exp | desc | n | score | missing |"
    assert lines[1] == "| --- | --- | --- | --- | --- |"
    assert "| base | a \\| b | 3 | 0.123 | – |" == lines[2]
    assert "| other | – | 0 | – | – |" == lines[3]


def test_aggregate_builds_expected_tables_and_skips_empty(tmp_path: Path, capsys) -> None:
    results_dir = tmp_path / "results"
    out_dir = results_dir / "tables"

    _write_metrics(
        results_dir,
        "base",
        {
            "meta": {
                "exp": "base",
                "description": "Baseline",
                "split": "all",
                "llm": {"backend": "hf_local", "model": "qwen3b"},
                "run_date": "2026-12-03T01:00:00",
            },
            "retrieval": _ret_block(n=20, r1=0.5),
            "qa": _qa_block(
                n=10,
                steps={"retrieve": {"p50": 100.0, "p95": 150.0}},
            ),
        },
    )
    _write_metrics(
        results_dir,
        "t2_no_rag",
        {
            "meta": {
                "exp": "t2_no_rag",
                "description": "No RAG",
                "split": "all",
                "llm": {"backend": "hf_local", "model": None},
                "run_date": "2026-12-03T01:10:00",
            },
            "qa": _qa_block(n=10, correct=0.2, groundedness=None, p50=None, p95=None, vram=None),
        },
    )
    _write_metrics(
        results_dir,
        "t1_clip_t1_vi",
        {
            "meta": {"exp": "t1_clip_t1_vi", "description": "CLIP T1", "split": "all"},
            "retrieval": _ret_block(n=20, r1=0.45, p50=15.5),
        },
    )

    written = aggregate_results(results_dir=results_dir, out_dir=out_dir)
    names = {p.name for p in written}
    # Không có t3_* nhưng base có QA -> T3_ablation vẫn có dòng base; mọi bảng đều có dữ liệu.
    assert {"T1_retrieval.md", "T1_retrieval.csv", "T2_end2end.md", "T2_end2end.csv", "T5_performance.md", "T5_performance.csv"} <= names

    t2_md = (out_dir / "T2_end2end.md").read_text(encoding="utf-8")
    assert "| base |" in t2_md
    assert "| t2_no_rag |" in t2_md
    assert "0.800" in t2_md
    assert "| – |" in t2_md or " – |" in t2_md

    t2_csv = pd.read_csv(out_dir / "T2_end2end.csv")
    assert list(t2_csv["exp"]) == ["base", "t2_no_rag"]
    assert pd.isna(t2_csv.loc[1, "groundedness"])

    t5_md = (out_dir / "T5_performance.md").read_text(encoding="utf-8")
    assert "retrieve_p50_ms" in t5_md
    assert "retrieve_p95_ms" in t5_md
    assert "t1_clip_t1_vi" in t5_md


def test_aggregate_skips_tables_with_no_matching_exps(tmp_path: Path, capsys) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "tables"
    _write_metrics(
        results_dir,
        "t2_only",
        {
            "meta": {"exp": "t2_only", "description": "Only T2", "split": "dev"},
            "qa": _qa_block(n=5),
        },
    )

    written = aggregate_results(results_dir=results_dir, out_dir=out_dir)
    written_names = {p.name for p in written}
    assert written_names == {"T2_end2end.md", "T2_end2end.csv", "T5_performance.md", "T5_performance.csv"}
    assert not (out_dir / "T1_retrieval.md").exists()
    assert not (out_dir / "T3_ablation.md").exists()

    out = capsys.readouterr().out
    assert "Bỏ qua T1_retrieval" in out
    assert "Bỏ qua T3_ablation" in out


def test_aggregate_split_selection_prefers_by_split_and_falls_back(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "tables"

    qa_all = _qa_block(n=10, correct=0.5)
    qa_all["by_split"] = {
        "dev": _qa_block(n=4, correct=0.75),
        "test": _qa_block(n=6, correct=0.333),
    }
    ret_all = _ret_block(n=10, r1=0.5)
    ret_all["by_split"] = {
        "dev": {"n": 4, "recall_at_1": 0.75, "recall_at_5": 1.0, "recall_at_10": 1.0, "mrr": 0.85, "precision_at_5": 0.2},
        "test": {"n": 6, "recall_at_1": 0.333, "recall_at_5": 0.5, "recall_at_10": 0.667, "mrr": 0.4, "precision_at_5": 0.1},
    }
    _write_metrics(
        results_dir,
        "base",
        {"meta": {"exp": "base", "description": "Both splits", "split": "all"}, "qa": qa_all, "retrieval": ret_all},
    )
    # Chỉ chạy dev (không có by_split) -> lùi về block cấp trên khi --split dev, bỏ qua khi --split test.
    _write_metrics(
        results_dir,
        "t3_k1",
        {"meta": {"exp": "t3_k1", "description": "Dev only", "split": "dev"}, "qa": _qa_block(n=4, correct=0.6)},
    )

    rc = main(["--results-dir", str(results_dir), "--out", str(out_dir), "--split", "dev"])
    assert rc == 0

    t2_dev = pd.read_csv(out_dir / "T2_end2end.csv")
    assert list(t2_dev["exp"]) == ["base"]
    assert t2_dev.loc[0, "n"] == 4
    assert t2_dev.loc[0, "answer_correct"] == 0.75

    t3_dev = pd.read_csv(out_dir / "T3_ablation.csv")
    assert list(t3_dev["exp"]) == ["base", "t3_k1"]
    assert t3_dev.loc[1, "answer_correct"] == 0.6

    t1_dev = pd.read_csv(out_dir / "T1_retrieval.csv")
    assert t1_dev.loc[0, "recall@1"] == 0.75
    assert pd.isna(t1_dev.loc[0, "latency_p50_ms"])

    out_test = tmp_path / "tables_test"
    main(["--results-dir", str(results_dir), "--out", str(out_test), "--split", "test"])
    t3_test = pd.read_csv(out_test / "T3_ablation.csv")
    assert list(t3_test["exp"]) == ["base"]
    assert t3_test.loc[0, "n"] == 6
