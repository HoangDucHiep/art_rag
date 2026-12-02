"""Phân tích lỗi dự đoán QA theo nhãn tự động (SYSTEM_DESIGN §8.5, T6.7).

    uv run python -m artrag.eval.error_analysis --exp base
    uv run python -m artrag.eval.error_analysis --exp base --results-dir results --qa-file eval/qa.jsonl

Ghép ``results/<exp>/predictions_qa.jsonl`` với ``eval/qa.jsonl`` để gắn nhãn
lỗi (một mẫu có thể nhận nhiều nhãn cùng ``primary_label`` theo độ ưu tiên),
xuất ``error_analysis.csv`` (kèm cột trống ``manual_error_type``, ``manual_note``
để chấm tay) và ``error_summary.md``.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from artrag.eval.metrics import (
    _abstention_decision,
    _groundedness_value,
    _is_abstained,
    _response,
    citation_artworks,
    evaluate_answer,
    extract_years,
    load_aliases,
)
from artrag.eval.run_eval import STATUS_ERROR, dedupe_last, read_jsonl

#: Thứ tự ưu tiên khi chọn ``primary_label`` (lỗi hệ thống / gốc rễ đứng trước).
LABEL_PRIORITY: tuple[str, ...] = (
    "ERROR",
    "RETRIEVAL_MISS",
    "UNDER_ABSTAIN",
    "OVER_ABSTAIN",
    "PREMISE_ACCEPTED",
    "HALLUCINATION",
    "WRONG_CITATION",
    "WRONG_ANSWER",
    "OK",
)

CSV_COLUMNS: tuple[str, ...] = (
    "qid",
    "split",
    "group",
    "subtype",
    "question_vi",
    "expected_behavior",
    "abstained",
    "abstain_reason",
    "answer",
    "gold_answer",
    "gold_artwork_ids",
    "evidence_artwork_ids",
    "cited_artwork_ids",
    "groundedness",
    "labels",
    "primary_label",
    "total_latency_ms",
    "manual_error_type",
    "manual_note",
)

GROUNDEDNESS_THRESHOLD = 0.5
MAX_EXAMPLES_PER_LABEL = 3


def _collect_evidence_texts(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Gom toàn bộ văn bản bằng chứng (metadata, caption, VQA, snippets) không cắt ngắn."""
    parts: list[str] = []
    for item in evidence:
        for key in ("title", "artist", "date", "caption", "text"):
            val = item.get(key)
            if val is not None and str(val).strip():
                parts.append(str(val))
        for snippet in item.get("snippets") or []:
            if isinstance(snippet, Mapping):
                txt = snippet.get("text")
            else:
                txt = snippet
            if txt is not None and str(txt).strip():
                parts.append(str(txt))
        for qa in item.get("vqa") or []:
            if isinstance(qa, Mapping):
                for key in ("q", "a", "question", "answer"):
                    val = qa.get(key)
                    if val is not None and str(val).strip():
                        parts.append(str(val))
            elif qa is not None and str(qa).strip():
                parts.append(str(qa))
    return "\n".join(parts)


def _pick_primary(labels: Sequence[str]) -> str:
    label_set = set(labels)
    for cand in LABEL_PRIORITY:
        if cand in label_set:
            return cand
    return labels[0] if labels else "OK"


def classify_qa_item(
    item: Mapping[str, Any],
    pred: Mapping[str, Any],
    aliases: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Gắn nhãn lỗi cho một cặp ``(item, prediction)`` và trả về một dòng phân tích."""
    resp = _response(pred)
    abstained = _is_abstained(pred)
    answered = not abstained
    expected = str(item.get("expected_behavior") or "")

    gold_ids = [str(g) for g in (item.get("gold_artwork_ids") or [])]
    gold_set = set(gold_ids)

    evidence = [e for e in (resp.get("evidence") or []) if isinstance(e, Mapping)]
    evidence_ids = [str(e.get("artwork_id")) for e in evidence if e.get("artwork_id") is not None]
    cited_ids = citation_artworks(pred)

    answer_text = str(resp.get("answer") or "")
    g_val = _groundedness_value(pred)
    trace = resp.get("trace") if isinstance(resp.get("trace"), Mapping) else {}
    total_ms = trace.get("total_ms") if trace.get("total_ms") is not None else pred.get("wall_ms")

    is_error = pred.get("status") == STATUS_ERROR or resp.get("abstain_reason") == "ERROR"
    labels: list[str] = []

    if is_error:
        labels.append("ERROR")
    else:
        if expected in ("answer", "correct_premise") and gold_set and not (gold_set & set(evidence_ids)):
            labels.append("RETRIEVAL_MISS")

        has_citations = bool(cited_ids) or bool(resp.get("citations"))
        if answered and has_citations and gold_set and not (gold_set & set(cited_ids)):
            labels.append("WRONG_CITATION")

        evidence_years = set(extract_years(_collect_evidence_texts(evidence)))
        answer_years = set(extract_years(answer_text)) if answered else set()
        # Năm lấy từ chính câu hỏi (vd. năm sai trong câu tiền đề sai mà câu trả
        # lời nhắc lại để bác bỏ) không phải là bịa.
        question_years = set(extract_years(str(item.get("question_vi") or "")))
        ungrounded_year = bool(answer_years - evidence_years - question_years)
        low_groundedness = g_val is not None and g_val < GROUNDEDNESS_THRESHOLD
        if low_groundedness or ungrounded_year:
            labels.append("HALLUCINATION")

        if expected == "answer" and abstained:
            labels.append("OVER_ABSTAIN")

        if expected == "abstain" and answered:
            labels.append("UNDER_ABSTAIN")

        _, abst_label = _abstention_decision(item, pred, aliases)
        if abst_label == "premise_accepted":
            labels.append("PREMISE_ACCEPTED")

        if expected == "answer" and answered and not labels:
            ev = evaluate_answer(
                answer_text,
                str(item.get("gold_answer") or ""),
                item.get("gold_field"),
                aliases,
            )
            if not ev["answer_correct"]:
                labels.append("WRONG_ANSWER")

        if not labels:
            labels.append("OK")

    primary = _pick_primary(labels)
    group = str((item.get("meta") or {}).get("group") or item.get("category") or "unknown")

    return {
        "qid": str(item.get("qid") or pred.get("qid") or ""),
        "split": str(item.get("split") or ""),
        "group": group,
        "subtype": str(item.get("subtype") or ""),
        "question_vi": str(item.get("question_vi") or ""),
        "expected_behavior": expected,
        "abstained": abstained,
        "abstain_reason": str(resp.get("abstain_reason") or ""),
        "answer": answer_text,
        "gold_answer": str(item.get("gold_answer") or ""),
        "gold_artwork_ids": ";".join(gold_ids),
        "evidence_artwork_ids": ";".join(evidence_ids),
        "cited_artwork_ids": ";".join(cited_ids),
        "groundedness": g_val,
        "labels": ";".join(labels),
        "primary_label": primary,
        "total_latency_ms": total_ms,
        "manual_error_type": "",
        "manual_note": "",
    }


def _ordered_labels(present: set[str]) -> list[str]:
    ordered = [lbl for lbl in LABEL_PRIORITY if lbl in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def render_error_summary(exp: str, rows: Sequence[Mapping[str, Any]]) -> str:
    """Tạo nội dung ``error_summary.md`` gồm thống kê overall, theo group và ví dụ qid."""
    total = len(rows)
    lines: list[str] = [f"# Phân tích lỗi: {exp}", "", f"Tổng số mẫu QA đã phân tích: **{total}**", ""]

    if total == 0:
        lines.append("_Không có prediction QA nào khớp với tập eval._")
        return "\n".join(lines) + "\n"

    primary_counts = Counter(str(r["primary_label"]) for r in rows)
    primary_examples: dict[str, list[str]] = defaultdict(list)
    all_label_counts: Counter[str] = Counter()
    all_label_examples: dict[str, list[str]] = defaultdict(list)
    by_group: dict[str, Counter[str]] = defaultdict(Counter)

    for r in rows:
        qid = str(r["qid"])
        primary = str(r["primary_label"])
        group = str(r.get("group") or "unknown")
        by_group[group][primary] += 1
        if len(primary_examples[primary]) < MAX_EXAMPLES_PER_LABEL:
            primary_examples[primary].append(qid)
        for lbl in str(r.get("labels") or "").split(";"):
            if not lbl:
                continue
            all_label_counts[lbl] += 1
            if len(all_label_examples[lbl]) < MAX_EXAMPLES_PER_LABEL:
                all_label_examples[lbl].append(qid)

    ordered_primary = _ordered_labels(set(primary_counts.keys()))
    lines.extend([
        "## Thống kê theo `primary_label`",
        "",
        "| primary_label | count | pct | example_qids |",
        "| --- | --- | --- | --- |",
    ])
    for lbl in ordered_primary:
        cnt = primary_counts[lbl]
        pct = f"{(cnt / total) * 100:.1f}%"
        ex = ", ".join(primary_examples[lbl])
        lines.append(f"| {lbl} | {cnt} | {pct} | {ex} |")

    lines.extend(["", "## Phân bố `primary_label` theo `group`", ""])
    header = ["group", *ordered_primary, "total"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for grp in sorted(by_group.keys()):
        counts = by_group[grp]
        row_vals = [str(counts.get(lbl, 0)) for lbl in ordered_primary]
        grp_total = sum(counts.values())
        lines.append("| " + " | ".join([grp, *row_vals, str(grp_total)]) + " |")

    ordered_all = _ordered_labels(set(all_label_counts.keys()))
    lines.extend([
        "",
        "## Ví dụ theo mọi nhãn (tối đa 3 qid/nhãn)",
        "",
        "| label | count | example_qids |",
        "| --- | --- | --- |",
    ])
    for lbl in ordered_all:
        lines.append(f"| {lbl} | {all_label_counts[lbl]} | {', '.join(all_label_examples[lbl])} |")

    lines.extend([
        "",
        "> Ghi chú gắn nhãn tay (`manual_error_type` trong `error_analysis.csv`): "
        "`object`, `count`, `color`, `relation`, `outside_knowledge`.",
        "",
    ])
    return "\n".join(lines)


def analyze_experiment(
    exp: str,
    results_dir: Path | str = "results",
    qa_file: Path | str = "eval/qa.jsonl",
    aliases: Mapping[str, Sequence[str]] | None = None,
) -> tuple[Path, Path]:
    """Chạy phân tích lỗi cho ``results/<exp>/predictions_qa.jsonl``; trả ``(csv_path, summary_path)``."""
    exp_dir = Path(results_dir) / exp
    pred_path = exp_dir / "predictions_qa.jsonl"
    if not pred_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {pred_path}")
    qa_path = Path(qa_file)
    if not qa_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {qa_path}")

    preds = dedupe_last(read_jsonl(pred_path))
    items = read_jsonl(qa_path)
    by_qid = {str(p.get("qid")): p for p in preds}

    alias_table = load_aliases() if aliases is None else aliases
    rows = [
        classify_qa_item(item, by_qid[str(item.get("qid"))], aliases=alias_table)
        for item in items
        if str(item.get("qid")) in by_qid
    ]

    exp_dir.mkdir(parents=True, exist_ok=True)
    csv_path = exp_dir / "error_analysis.csv"
    summary_path = exp_dir / "error_summary.md"

    df = pd.DataFrame(rows, columns=list(CSV_COLUMNS))
    df.to_csv(csv_path, index=False, encoding="utf-8")
    summary_path.write_text(render_error_summary(exp, rows), encoding="utf-8")
    return csv_path, summary_path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phân tích lỗi dự đoán QA (T6.7).")
    ap.add_argument("--exp", required=True, help="tên thí nghiệm (thư mục con trong results/)")
    ap.add_argument("--results-dir", default="results", help="thư mục chứa kết quả thí nghiệm")
    ap.add_argument("--qa-file", default="eval/qa.jsonl", help="đường dẫn file câu hỏi QA chuẩn")
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
    args = build_arg_parser().parse_args(argv)
    csv_path, summary_path = analyze_experiment(
        args.exp, results_dir=args.results_dir, qa_file=args.qa_file
    )
    print(f"Đã ghi {csv_path}")
    print(f"Đã ghi {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
