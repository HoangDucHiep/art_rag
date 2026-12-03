"""Hiệu chỉnh ngưỡng cổng từ chối OFFLINE (SYSTEM_DESIGN §8.4, task T8.2).

    uv run python -m artrag.eval.calibrate --exp t4_calib
    uv run python -m artrag.eval.calibrate --exp t4_calib --min-coverage 0.8 --apply-to t4_test

Chạy thí nghiệm ``t4_calib`` một lần (cổng tắt, nhưng ``trace.abstain.signals``
ghi lại ``max_raw_text``, ``max_raw_clip``, gap ``s_final``...). Từ đó
:func:`simulate` áp lại R1/R2/R3 (logic dùng chung với ``pipeline.abstain``) cho
mọi bộ (τ_text, τ_clip, δ) mà không chạy lại model:

- Cổng mô phỏng từ chối -> item thành "từ chối" với lý do của luật khớp.
- Ngược lại giữ nguyên câu trả lời không gate, kể cả các từ chối hậu kiểm
  (``LLM_DECLINED`` / ``NO_VALID_CITATION``).

Quy tắc chọn điểm vận hành (:func:`choose_operating_point`): lọc các bộ ngưỡng
có ``coverage >= --min-coverage`` (tỉ lệ câu "cần trả lời" mà hệ thống vẫn trả
lời), rồi chọn bộ có abstain-F1 cao nhất; hòa thì lấy ``answer_correct_overall``
cao hơn, rồi ``over_abstain_rate`` thấp hơn, rồi bộ đứng trước trong lưới. Nếu
không bộ nào đạt sàn coverage thì lấy bộ có coverage cao nhất (kèm cảnh báo).
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from artrag.eval import metrics as M
from artrag.eval.aggregate import format_markdown_table
from artrag.eval.run_eval import dedupe_last, read_jsonl, select_items
from artrag.pipeline.abstain import (
    DEFAULT_DELTA,
    DEFAULT_TAU_CLIP,
    DEFAULT_TAU_IMG,
    DEFAULT_TAU_TEXT,
    STANDARD_DECLINE_VI,
    decide_from_signals,
)

DEFAULT_MIN_COVERAGE = 0.8
DEFAULT_GRID: dict[str, list[float]] = {
    "tau_text": [round(0.30 + 0.05 * i, 2) for i in range(9)],  # 0.30..0.70
    "tau_clip": [round(0.18 + 0.02 * i, 2) for i in range(8)],  # 0.18..0.32
    "delta": [0.0, 0.02, 0.05, 0.08, 0.1],
}
TABLE_COLUMNS = (
    "set", "tau_text", "tau_clip", "delta",
    "abstain_precision", "abstain_recall", "abstain_f1",
    "coverage", "answer_correct_overall", "over_abstain_rate", "n_abstained",
)


class MissingSignalsError(RuntimeError):
    """Prediction không có ``trace.abstain.signals`` (chạy bằng bản pipeline cũ)."""


# ---------------------------------------------------------------------------
# Nạp dữ liệu
# ---------------------------------------------------------------------------


def get_signals(pred: Mapping[str, Any]) -> dict[str, Any] | None:
    """Lấy ``response.trace.abstain.signals`` của một prediction (hoặc ``None``)."""
    resp = pred.get("response")
    resp = resp if isinstance(resp, Mapping) else pred
    trace = resp.get("trace") or {}
    abstain = trace.get("abstain") if isinstance(trace, Mapping) else None
    signals = abstain.get("signals") if isinstance(abstain, Mapping) else None
    return dict(signals) if isinstance(signals, Mapping) else None


def load_rows(
    results_dir: Path | str,
    exp: str,
    qa_file: Path | str | None = None,
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Ghép ``predictions_qa.jsonl`` với item eval theo ``qid``.

    Trả ``[{"item", "pred", "signals"}]``. Item lỗi (``status=error``) bị bỏ.
    ``split`` mặc định lấy từ ``metrics.json`` (``meta.split``) của thí nghiệm.
    Ném :class:`MissingSignalsError` nếu có prediction không có tín hiệu cổng.
    """
    exp_dir = Path(results_dir) / exp
    pred_path = exp_dir / "predictions_qa.jsonl"
    if not pred_path.exists():
        raise FileNotFoundError(f"Không thấy {pred_path}; hãy chạy run_eval --exp {exp} trước.")
    if split is None:
        try:
            meta = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
            split = str((meta.get("meta") or {}).get("split") or "all")
        except Exception:  # noqa: BLE001
            split = "all"
    if qa_file is None:
        from artrag.config import load_config, paths  # noqa: PLC0415

        qa_file = paths(load_config()).eval / "qa.jsonl"
    items = select_items(read_jsonl(Path(qa_file)), split)
    preds = {str(p.get("qid")): p for p in dedupe_last(read_jsonl(pred_path))}
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for item in items:
        pred = preds.get(str(item.get("qid")))
        if pred is None or pred.get("status") == "error":
            continue
        signals = get_signals(pred)
        if signals is None:
            missing.append(str(item.get("qid")))
            continue
        rows.append({"item": item, "pred": pred, "signals": signals})
    if missing:
        raise MissingSignalsError(
            f"{len(missing)} prediction của '{exp}' thiếu trace.abstain.signals "
            f"(vd. {missing[:3]}). Đây là lượt chạy bản pipeline cũ: chạy lại "
            f"`run_eval --exp {exp}` bằng bản có ghi tín hiệu cổng."
        )
    if not rows:
        raise MissingSignalsError(f"Không có prediction hợp lệ nào cho '{exp}'.")
    return rows


# ---------------------------------------------------------------------------
# Mô phỏng
# ---------------------------------------------------------------------------


def _abstain_prediction(pred: Mapping[str, Any], reason: str, detail: str) -> dict[str, Any]:
    """Bản sao prediction với kết quả "từ chối do cổng" (giống nhánh dừng sớm của pipeline)."""
    out = copy.deepcopy(dict(pred))
    resp = dict(out.get("response") or {})
    resp.update(
        abstained=True,
        abstain_reason=reason,
        answer=STANDARD_DECLINE_VI,
        citations=[],
        evidence=[],
        detail=detail,
    )
    out["response"] = resp
    out.pop("groundedness", None)
    return out


def simulate_gate(
    row: Mapping[str, Any],
    tau_text: float,
    tau_clip: float,
    delta: float,
    tau_img: float = DEFAULT_TAU_IMG,
) -> tuple[bool, str, str]:
    """(từ chối?, lý do, chi tiết) của cổng cho một dòng ở ngưỡng cho trước."""
    decision = decide_from_signals(
        row["signals"], tau_text=tau_text, tau_clip=tau_clip, tau_img=tau_img, delta=delta
    )
    return bool(decision.abstained), decision.reason, decision.detail


def simulate(
    rows: Sequence[Mapping[str, Any]],
    tau_text: float = DEFAULT_TAU_TEXT,
    tau_clip: float = DEFAULT_TAU_CLIP,
    delta: float = DEFAULT_DELTA,
    tau_img: float = DEFAULT_TAU_IMG,
) -> dict[str, Any]:
    """Áp lại cổng R1/R2/R3 lên câu trả lời không gate rồi tính metric QA.

    Trả ``{"params", "metrics", "summary", "n_gate_abstained", "predictions"}``.
    """
    preds: list[dict[str, Any]] = []
    n_gate = 0
    for row in rows:
        stop, reason, detail = simulate_gate(row, tau_text, tau_clip, delta, tau_img)
        if stop:
            n_gate += 1
            preds.append(_abstain_prediction(row["pred"], reason, detail))
        else:
            preds.append(dict(row["pred"]))
    items = [r["item"] for r in rows]
    metrics = M.compute_qa_metrics(preds, items)
    return {
        "params": {"tau_text": tau_text, "tau_clip": tau_clip, "delta": delta},
        "metrics": metrics,
        "summary": summarize(metrics, tau_text, tau_clip, delta, n_gate),
        "n_gate_abstained": n_gate,
        "predictions": preds,
    }


def summarize(
    metrics: Mapping[str, Any],
    tau_text: float,
    tau_clip: float,
    delta: float,
    n_gate_abstained: int = 0,
) -> dict[str, Any]:
    """Một dòng sweep từ block ``qa`` của :func:`compute_qa_metrics`."""
    ab = metrics.get("abstention") or {}
    ans = metrics.get("answer") or {}
    return {
        "tau_text": tau_text,
        "tau_clip": tau_clip,
        "delta": delta,
        "abstain_precision": ab.get("precision"),
        "abstain_recall": ab.get("recall"),
        "abstain_f1": ab.get("f1"),
        "coverage": ans.get("coverage"),
        "answer_correct_overall": ans.get("answer_correct_overall"),
        "over_abstain_rate": ab.get("over_abstain_rate"),
        "n_abstained": n_gate_abstained,
    }


def sweep(
    rows: Sequence[Mapping[str, Any]],
    grid: Mapping[str, Sequence[float]] | None = None,
    tau_img: float = DEFAULT_TAU_IMG,
) -> list[dict[str, Any]]:
    """Quét lưới (τ_text × τ_clip × δ); trả một dòng tóm tắt cho mỗi bộ."""
    g = {**DEFAULT_GRID, **(grid or {})}
    cache: dict[tuple[str, ...], dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for tt, tc, dl in itertools.product(g["tau_text"], g["tau_clip"], g["delta"]):
        # Cùng tập item bị chặn -> cùng metric; tránh tính lại.
        gates = [simulate_gate(r, tt, tc, dl, tau_img) for r in rows]
        decisions = tuple(g[1] if g[0] else "" for g in gates)
        if decisions not in cache:
            cache[decisions] = simulate(rows, tt, tc, dl, tau_img)["summary"]
        line = dict(cache[decisions])
        line.update(tau_text=tt, tau_clip=tc, delta=dl)
        out.append(line)
    return out


# ---------------------------------------------------------------------------
# Chọn điểm vận hành
# ---------------------------------------------------------------------------


def _num(value: Any, default: float = -1.0) -> float:
    return float(value) if isinstance(value, (int, float)) and value == value else default


def rank_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
    """Khoá xếp hạng (lớn hơn = tốt hơn): F1, đúng tổng thể, ít từ chối thừa."""
    return (
        _num(row.get("abstain_f1")),
        _num(row.get("answer_correct_overall")),
        -_num(row.get("over_abstain_rate"), 1.0),
    )


def feasible_rows(
    sweep_rows: Sequence[Mapping[str, Any]], min_coverage: float = DEFAULT_MIN_COVERAGE
) -> list[dict[str, Any]]:
    """Các dòng đạt sàn coverage, xếp tốt nhất trước (ổn định theo thứ tự lưới)."""
    ok = [dict(r) for r in sweep_rows if _num(r.get("coverage"), 0.0) >= min_coverage]
    return sorted(ok, key=rank_key, reverse=True)


def choose_operating_point(
    sweep_rows: Sequence[Mapping[str, Any]], min_coverage: float = DEFAULT_MIN_COVERAGE
) -> dict[str, Any]:
    """Cực đại abstain-F1 với ràng buộc ``coverage >= min_coverage``.

    Hòa F1 -> ``answer_correct_overall`` cao hơn -> ``over_abstain_rate`` thấp
    hơn -> bộ đứng trước trong lưới. Không bộ nào đạt sàn -> lấy bộ coverage cao
    nhất và đặt ``relaxed=True``.
    """
    if not sweep_rows:
        raise ValueError("sweep rỗng")
    ranked = feasible_rows(sweep_rows, min_coverage)
    if ranked:
        return {**ranked[0], "relaxed": False, "min_coverage": min_coverage}
    best = max(sweep_rows, key=lambda r: (_num(r.get("coverage"), 0.0),) + rank_key(r))
    return {**dict(best), "relaxed": True, "min_coverage": min_coverage}


# ---------------------------------------------------------------------------
# Báo cáo
# ---------------------------------------------------------------------------


def yaml_snippet(op: Mapping[str, Any]) -> str:
    """Đoạn YAML để dán vào ``configs/default.yaml`` (khối ``abstain``)."""
    return (
        "abstain:\n"
        f"  tau_text: {op['tau_text']}\n"
        f"  tau_clip: {op['tau_clip']}\n"
        f"  delta: {op['delta']}\n"
    )


def build_table_rows(
    sweep_rows: Sequence[Mapping[str, Any]],
    op: Mapping[str, Any],
    default_row: Mapping[str, Any],
    min_coverage: float,
    applied: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Dòng bảng T4: điểm vận hành, mặc định hiện tại, top-10 lưới (và áp lên exp khác)."""
    rows: list[dict[str, Any]] = [
        {"set": "điểm vận hành", **{k: op.get(k) for k in TABLE_COLUMNS[1:]}},
        {"set": "mặc định hiện tại", **{k: default_row.get(k) for k in TABLE_COLUMNS[1:]}},
    ]
    for exp, pair in (applied or {}).items():
        rows.append({"set": f"{exp}: điểm vận hành", **{k: pair["op"].get(k) for k in TABLE_COLUMNS[1:]}})
        rows.append({"set": f"{exp}: mặc định", **{k: pair["default"].get(k) for k in TABLE_COLUMNS[1:]}})
    pool = feasible_rows(sweep_rows, min_coverage) or sorted(
        (dict(r) for r in sweep_rows), key=rank_key, reverse=True
    )
    for i, r in enumerate(pool[:10], start=1):
        rows.append({"set": f"top-{i}", **{k: r.get(k) for k in TABLE_COLUMNS[1:]}})
    return rows


def write_outputs(
    exp: str,
    results_dir: Path,
    sweep_rows: Sequence[Mapping[str, Any]],
    op: Mapping[str, Any],
    default_row: Mapping[str, Any],
    min_coverage: float,
    applied: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[Path]:
    """Ghi bảng T4 (.md/.csv), ``calibration.json`` và hình; trả danh sách file."""
    tables = results_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    table = build_table_rows(sweep_rows, op, default_row, min_coverage, applied)
    md = tables / "T4_abstention.md"
    csv = tables / "T4_abstention.csv"
    md.write_text(format_markdown_table(table, TABLE_COLUMNS), encoding="utf-8")
    pd.DataFrame(table, columns=list(TABLE_COLUMNS)).to_csv(csv, index=False, encoding="utf-8")
    out_dir = results_dir / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = out_dir / "calibration.json"
    payload = {
        "exp": exp,
        "min_coverage": min_coverage,
        "chosen": {k: op[k] for k in ("tau_text", "tau_clip", "delta")},
        "relaxed": bool(op.get("relaxed")),
        "metrics": {k: op.get(k) for k in TABLE_COLUMNS[4:]},
        "default": {k: default_row.get(k) for k in TABLE_COLUMNS[1:]},
        "applied": {
            e: {"op": dict(p["op"]), "default": dict(p["default"])} for e, p in (applied or {}).items()
        },
        "n_grid": len(sweep_rows),
    }
    cal.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    written = [md, csv, cal]
    try:
        from artrag.eval import plots  # noqa: PLC0415

        fig = plots.plot_abstention_curve(sweep_rows, op, out_dir=results_dir / "figures")
        if fig:
            written.append(fig)
    except Exception as exc:  # noqa: BLE001 - hình lỗi không làm mất bảng
        print(f"CẢNH BÁO: không vẽ được hình ({type(exc).__name__}: {exc})", file=sys.stderr)
    return written


def calibrate(
    exp: str,
    results_dir: Path | str = "results",
    qa_file: Path | str | None = None,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    apply_to: str | None = None,
    grid: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Toàn bộ quy trình hiệu chỉnh; trả ``{"op", "default", "written", "snippet"}``."""
    results = Path(results_dir)
    rows = load_rows(results, exp, qa_file)
    sweep_rows = sweep(rows, grid)
    op = choose_operating_point(sweep_rows, min_coverage)
    default_row = simulate(rows)["summary"]
    applied: dict[str, dict[str, Any]] = {}
    if apply_to:
        other = load_rows(results, apply_to, qa_file)
        applied[apply_to] = {
            "op": simulate(other, op["tau_text"], op["tau_clip"], op["delta"])["summary"],
            "default": simulate(other)["summary"],
        }
    written = write_outputs(exp, results, sweep_rows, op, default_row, min_coverage, applied)
    return {
        "op": op,
        "default": default_row,
        "applied": applied,
        "written": written,
        "snippet": yaml_snippet(op),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Hiệu chỉnh τ_text/τ_clip/δ offline (T8.2).")
    ap.add_argument("--exp", default="t4_calib", help="thí nghiệm đã chạy (cổng tắt, có signals)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--qa-file", default=None, help="mặc định: <eval_dir>/qa.jsonl")
    ap.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    ap.add_argument("--apply-to", default=None,
                    help="thí nghiệm khác (vd. lượt chạy test) để báo cáo điểm vận hành đã chọn")
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
    args = build_arg_parser().parse_args(argv)
    try:
        result = calibrate(
            args.exp, args.results_dir, args.qa_file, args.min_coverage, args.apply_to
        )
    except (MissingSignalsError, FileNotFoundError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 2
    op = result["op"]
    if op.get("relaxed"):
        print(f"CẢNH BÁO: không bộ ngưỡng nào đạt coverage >= {args.min_coverage}.", file=sys.stderr)
    for path in result["written"]:
        print(f"Đã ghi {path}")
    print(
        f"Điểm vận hành: τ_text={op['tau_text']} τ_clip={op['tau_clip']} δ={op['delta']} "
        f"F1={op['abstain_f1']} coverage={op['coverage']}"
    )
    print("\nDán vào configs/default.yaml:\n" + result["snippet"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
