"""Tổng hợp kết quả nhiều thí nghiệm thành bảng Markdown & CSV (SYSTEM_DESIGN §8.3, T6.7).

    uv run python -m artrag.eval.aggregate
    uv run python -m artrag.eval.aggregate --results-dir results --out results/tables --split dev

Đọc ``results/*/metrics.json`` (bỏ qua thư mục thiếu/hỏng kèm cảnh báo), tách theo
4 bảng T1 (retrieval), T2 (end-to-end), T3 (ablation), T5 (hiệu năng) rồi ghi
``*.md`` (GitHub Markdown, số thực 3 chữ số thập phân, thiếu -> ``–``) và ``*.csv``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

MISSING_STR = "–"
SPLITS = ("dev", "test", "all")

T1_COLUMNS: tuple[str, ...] = (
    "exp",
    "description",
    "split",
    "n",
    "recall@1",
    "recall@5",
    "recall@10",
    "mrr",
    "p@5",
    "latency_p50_ms",
)

T2_COLUMNS: tuple[str, ...] = (
    "exp",
    "description",
    "split",
    "n",
    "answer_correct",
    "answer_correct_overall",
    "coverage",
    "citation_precision",
    "citation_hit",
    "groundedness",
    "abstention_accuracy",
    "abstain_f1",
    "over_abstain_rate",
    "premise_corrected",
    "premise_accepted",
    "latency_p50_ms",
    "latency_p95_ms",
)


def _get(mapping: Any, *keys: str) -> Any:
    """Truy cập lồng nhau an toàn trong dict; thiếu bất kỳ khoá nào trả ``None``."""
    cur = mapping
    for k in keys:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(k)
    return cur


def _exp_sort_key(exp: str) -> tuple[int, str]:
    return (0 if exp == "base" else 1, exp)


def collect(results_dir: Path | str) -> dict[str, dict[str, Any]]:
    """Đọc mọi ``<results_dir>/*/metrics.json``; bỏ qua thư mục thiếu hoặc hỏng kèm cảnh báo."""
    root = Path(results_dir)
    if not root.exists():
        print(f"CẢNH BÁO: không tìm thấy thư mục kết quả {root}", file=sys.stderr)
        return {}

    out: dict[str, dict[str, Any]] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        metrics_path = entry / "metrics.json"
        if entry.name == "tables" and not metrics_path.exists():
            continue
        if not metrics_path.exists():
            print(f"CẢNH BÁO: bỏ qua {entry.name} (thiếu metrics.json)", file=sys.stderr)
            continue
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - hỏng JSON không làm dừng tổng hợp
            print(
                f"CẢNH BÁO: bỏ qua {entry.name} (metrics.json hỏng: {type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            continue
        if not isinstance(data, dict):
            print(
                f"CẢNH BÁO: bỏ qua {entry.name} (metrics.json không phải object JSON)",
                file=sys.stderr,
            )
            continue
        out[entry.name] = data
    return out


def _select_split_block(
    metrics: Mapping[str, Any], section: str, split: str = "all"
) -> Mapping[str, Any] | None:
    """Chọn block ``qa``/``retrieval`` theo ``split``; lùi về top-level nếu chỉ chạy split đó."""
    block = metrics.get(section)
    if not isinstance(block, Mapping):
        return None
    split_norm = (split or "all").lower()
    if split_norm == "all":
        return block

    by_split = block.get("by_split")
    if isinstance(by_split, Mapping) and isinstance(by_split.get(split_norm), Mapping):
        return by_split[split_norm]

    meta_split = str(_get(metrics, "meta", "split") or "").lower()
    if meta_split in ("", "all", split_norm):
        return block
    return None


def _meta_fields(exp: str, metrics: Mapping[str, Any], split: str) -> tuple[str, str]:
    meta = metrics.get("meta") if isinstance(metrics.get("meta"), Mapping) else {}
    desc = str(meta.get("description") or "")
    split_val = str(meta.get("split") or "all") if split == "all" else split
    return desc, split_val


def _t1_row(exp: str, metrics: Mapping[str, Any], ret: Mapping[str, Any], split: str) -> dict[str, Any]:
    desc, split_val = _meta_fields(exp, metrics, split)
    return {
        "exp": exp,
        "description": desc,
        "split": split_val,
        "n": ret.get("n"),
        "recall@1": ret.get("recall_at_1"),
        "recall@5": ret.get("recall_at_5"),
        "recall@10": ret.get("recall_at_10"),
        "mrr": ret.get("mrr"),
        "p@5": ret.get("precision_at_5"),
        "latency_p50_ms": _get(ret, "latency_ms", "p50"),
    }


def _qa_row(exp: str, metrics: Mapping[str, Any], qa: Mapping[str, Any], split: str) -> dict[str, Any]:
    desc, split_val = _meta_fields(exp, metrics, split)
    return {
        "exp": exp,
        "description": desc,
        "split": split_val,
        "n": qa.get("n"),
        "answer_correct": _get(qa, "answer", "answer_correct"),
        "answer_correct_overall": _get(qa, "answer", "answer_correct_overall"),
        "coverage": _get(qa, "answer", "coverage"),
        "citation_precision": _get(qa, "citation", "citation_precision"),
        "citation_hit": _get(qa, "citation", "citation_hit"),
        "groundedness": _get(qa, "groundedness", "mean"),
        "abstention_accuracy": _get(qa, "abstention", "abstention_accuracy"),
        "abstain_f1": _get(qa, "abstention", "f1"),
        "over_abstain_rate": _get(qa, "abstention", "over_abstain_rate"),
        "premise_corrected": _get(qa, "abstention", "premise_corrected"),
        "premise_accepted": _get(qa, "abstention", "premise_accepted"),
        "latency_p50_ms": _get(qa, "performance", "total", "p50"),
        "latency_p95_ms": _get(qa, "performance", "total", "p95"),
    }


def _collect_step_names(
    items: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any] | None, Mapping[str, Any] | None]],
) -> list[str]:
    names: set[str] = set()
    for _, _, qa, _ in items:
        steps = _get(qa, "performance", "steps")
        if isinstance(steps, Mapping):
            names.update(str(k) for k in steps.keys())
    return sorted(names)


def _t5_row(
    exp: str,
    metrics: Mapping[str, Any],
    qa: Mapping[str, Any] | None,
    ret: Mapping[str, Any] | None,
    step_names: Sequence[str],
    split: str,
) -> dict[str, Any]:
    desc, split_val = _meta_fields(exp, metrics, split)
    meta = metrics.get("meta") if isinstance(metrics.get("meta"), Mapping) else {}
    llm = meta.get("llm") if isinstance(meta.get("llm"), Mapping) else {}

    if qa is not None:
        n = qa.get("n")
        n_error = qa.get("n_error")
        total_p50 = _get(qa, "performance", "total", "p50")
        total_p95 = _get(qa, "performance", "total", "p95")
        vram = _get(qa, "performance", "vram_peak_mb")
    else:
        n = ret.get("n") if ret is not None else None
        n_error = ret.get("n_error") if ret is not None else None
        total_p50 = _get(ret, "latency_ms", "p50")
        total_p95 = _get(ret, "latency_ms", "p95")
        vram = None

    row: dict[str, Any] = {
        "exp": exp,
        "description": desc,
        "split": split_val,
        "n": n,
        "n_error": n_error,
        "llm_backend": llm.get("backend"),
        "llm_model": llm.get("model"),
        "run_date": meta.get("run_date"),
        "vram_peak_mb": vram,
        "total_p50_ms": total_p50,
        "total_p95_ms": total_p95,
    }
    steps = _get(qa, "performance", "steps") if qa is not None else None
    for s in step_names:
        row[f"{s}_p50_ms"] = _get(steps, s, "p50")
        row[f"{s}_p95_ms"] = _get(steps, s, "p95")
    return row


def build_table_specs(
    experiments: Mapping[str, Mapping[str, Any]], split: str = "all"
) -> dict[str, tuple[tuple[str, ...], list[dict[str, Any]]]]:
    """Dựng 4 bảng T1, T2, T3, T5; trả ``{table_name: (columns, rows)}``."""
    ordered_exps = sorted(experiments.keys(), key=_exp_sort_key)

    t1_rows: list[dict[str, Any]] = []
    t2_rows: list[dict[str, Any]] = []
    t3_rows: list[dict[str, Any]] = []
    t5_items: list[
        tuple[str, Mapping[str, Any], Mapping[str, Any] | None, Mapping[str, Any] | None]
    ] = []

    for exp in ordered_exps:
        m = experiments[exp]
        ret = _select_split_block(m, "retrieval", split)
        qa = _select_split_block(m, "qa", split)

        if (exp == "base" or exp.startswith(("t1_", "t9_", "t10_"))) and ret is not None:
            t1_rows.append(_t1_row(exp, m, ret, split))
        if (exp == "base" or exp.startswith("t2_")) and qa is not None:
            t2_rows.append(_qa_row(exp, m, qa, split))
        if (exp == "base" or exp.startswith("t3_")) and qa is not None:
            t3_rows.append(_qa_row(exp, m, qa, split))
        if qa is not None or ret is not None:
            t5_items.append((exp, m, qa, ret))

    step_names = _collect_step_names(t5_items)
    t5_cols: list[str] = [
        "exp",
        "description",
        "split",
        "n",
        "n_error",
        "llm_backend",
        "llm_model",
        "run_date",
        "vram_peak_mb",
        "total_p50_ms",
        "total_p95_ms",
    ]
    for s in step_names:
        t5_cols.extend((f"{s}_p50_ms", f"{s}_p95_ms"))
    t5_rows = [_t5_row(exp, m, qa, ret, step_names, split) for exp, m, qa, ret in t5_items]

    return {
        "T1_retrieval": (T1_COLUMNS, t1_rows),
        "T2_end2end": (T2_COLUMNS, t2_rows),
        "T3_ablation": (T2_COLUMNS, t3_rows),
        "T5_performance": (tuple(t5_cols), t5_rows),
    }


def format_cell(value: Any) -> str:
    """Định dạng một ô sang Markdown: ``None``/NaN/rỗng -> ``–``, float -> 3 chữ số."""
    if value is None:
        return MISSING_STR
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return MISSING_STR
        return f"{value:.3f}"
    try:
        if pd.isna(value):
            return MISSING_STR
    except (TypeError, ValueError):
        pass
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    return text if text else MISSING_STR


def format_markdown_table(
    rows_or_df: Sequence[Mapping[str, Any]] | pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> str:
    """Chuyển danh sách dict hoặc ``DataFrame`` thành bảng GitHub Markdown."""
    if isinstance(rows_or_df, pd.DataFrame):
        cols = list(columns or rows_or_df.columns)
        rows = rows_or_df.to_dict(orient="records")
    else:
        rows = list(rows_or_df)
        cols = list(columns or (rows[0].keys() if rows else ()))

    if not cols:
        return ""
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for row in rows:
        cells = [format_cell(row.get(c)) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def aggregate_results(
    results_dir: Path | str = "results",
    out_dir: Path | str = "results/tables",
    split: str = "all",
    log: Any = None,
) -> list[Path]:
    """Tổng hợp toàn bộ bảng ra ``out_dir``; trả về danh sách file đã ghi."""
    emit = log or print
    experiments = collect(results_dir)
    specs = build_table_specs(experiments, split=split)

    out_path = Path(out_dir)
    written: list[Path] = []
    for name, (cols, rows) in specs.items():
        if not rows:
            emit(f"Bỏ qua {name}: không có thí nghiệm phù hợp (split={split}).")
            continue
        out_path.mkdir(parents=True, exist_ok=True)
        md_file = out_path / f"{name}.md"
        csv_file = out_path / f"{name}.csv"

        md_file.write_text(format_markdown_table(rows, cols), encoding="utf-8")
        df = pd.DataFrame(rows, columns=list(cols))
        df.to_csv(csv_file, index=False, encoding="utf-8")

        written.extend((md_file, csv_file))
        emit(f"Đã ghi {md_file} ({len(rows)} dòng)")
        emit(f"Đã ghi {csv_file} ({len(rows)} dòng)")
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tổng hợp kết quả thí nghiệm thành bảng Markdown/CSV (T6.7).")
    ap.add_argument("--results-dir", default="results", help="thư mục chứa results/<exp>/metrics.json")
    ap.add_argument("--out", default="results/tables", help="thư mục ghi các bảng .md/.csv")
    ap.add_argument("--split", choices=SPLITS, default="all", help="lọc theo split (dev|test|all)")
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
    args = build_arg_parser().parse_args(argv)
    aggregate_results(results_dir=args.results_dir, out_dir=args.out, split=args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
