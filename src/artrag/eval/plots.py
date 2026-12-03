"""Vẽ biểu đồ cho báo cáo / notebook (SYSTEM_DESIGN §8.3-8.4, task T8.2).

    uv run python -m artrag.eval.plots [--results-dir results] [--out results/figures]

Các hàm nhận dict do :func:`artrag.eval.aggregate.collect` trả về
(``{exp: metrics.json}``) hoặc các dòng sweep của ``artrag.eval.calibrate``,
lưu PNG vào ``results/figures/`` và trả đường dẫn file (``None`` nếu không có
dữ liệu để vẽ). Metric thiếu thì bỏ qua, không gây lỗi. Nhãn tiếng Việt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: không cần màn hình
import matplotlib.pyplot as plt  # noqa: E402

from artrag.eval.aggregate import _exp_sort_key, _get, collect  # noqa: E402

DEFAULT_OUT = Path("results/figures")
DPI = 150
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D", "#BAB0AC"]

#: Thứ tự bước pipeline (§5) cho biểu đồ độ trễ; bước lạ xếp sau.
STEP_ORDER = ("query_plan", "retrieve", "rerank", "abstain_gate", "evidence", "context",
              "prompt", "generate", "summary", "citations")
#: Màu riêng cho từng bước (10 bước → không lặp màu như PALETTE 8 màu).
STEP_COLORS = ["#4C78A8", "#9ECAE9", "#F58518", "#E45756", "#54A24B", "#88D27A",
               "#B279A2", "#72B7B2", "#9D755D", "#EECA3B", "#BAB0AC", "#FF9DA6"]

RETRIEVAL_METRICS = (
    ("recall_at_1", "Recall@1"),
    ("recall_at_5", "Recall@5"),
    ("recall_at_10", "Recall@10"),
    ("mrr", "MRR"),
)
END2END_METRICS = (
    (("answer", "answer_correct_overall"), "Đúng tổng thể"),
    (("citation", "citation_precision"), "Độ chính xác trích dẫn"),
    (("groundedness", "mean"), "Groundedness"),
    (("abstention", "abstention_accuracy"), "Độ chính xác từ chối"),
    (("abstention", "f1"), "F1 từ chối"),
)


def _num(value: Any) -> float | None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
    return float(value) if ok else None


def _save(fig: Any, out_dir: Path | str, name: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _grouped_bars(
    series: Mapping[str, Sequence[float | None]],
    groups: Sequence[str],
    title: str,
    ylabel: str,
) -> Any:
    """Cột nhóm: mỗi ``series`` (thí nghiệm) một màu, mỗi nhóm một metric."""
    fig, ax = plt.subplots(figsize=(max(7.0, 1.6 * len(groups) + 2), 4.6))
    n = max(len(series), 1)
    width = 0.8 / n
    for i, (name, values) in enumerate(series.items()):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        heights = [v if v is not None else 0.0 for v in values]
        bars = ax.bar(xs, heights, width * 0.92, label=name, color=PALETTE[i % len(PALETTE)])
        for bar, v in zip(bars, values):
            if v is not None:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, ncol=min(4, max(1, len(ax.get_legend_handles_labels()[0]))), loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    return fig


def _select(metrics_by_exp: Mapping[str, Any], prefixes: Sequence[str]) -> list[str]:
    names = [
        e for e in metrics_by_exp
        if e == "base" or any(e.startswith(p) for p in prefixes)
    ]
    return sorted(names, key=_exp_sort_key)


def plot_retrieval(metrics_by_exp: Mapping[str, Any], out_dir: Path | str = DEFAULT_OUT) -> Path | None:
    """Cột nhóm R@1/5/10 và MRR cho ``t1_*`` + ``base``."""
    series: dict[str, list[float | None]] = {}
    for exp in _select(metrics_by_exp, ["t1_"]):
        vals = [_num(_get(metrics_by_exp[exp], "retrieval", key)) for key, _ in RETRIEVAL_METRICS]
        if any(v is not None for v in vals):
            series[exp] = vals
    if not series:
        return None
    fig = _grouped_bars(series, [lab for _, lab in RETRIEVAL_METRICS],
                        "So sánh truy xuất (T1)", "Điểm")
    return _save(fig, out_dir, "retrieval.png")


def plot_end2end(
    metrics_by_exp: Mapping[str, Any], prefix: str = "t2_", out_dir: Path | str = DEFAULT_OUT
) -> Path | None:
    """Cột nhóm các metric end-to-end cho ``<prefix>*`` + ``base``."""
    series: dict[str, list[float | None]] = {}
    for exp in _select(metrics_by_exp, [prefix]):
        vals = [_num(_get(metrics_by_exp[exp], "qa", *keys)) for keys, _ in END2END_METRICS]
        if any(v is not None for v in vals):
            series[exp] = vals
    if not series:
        return None
    label = prefix.rstrip("_").upper()
    fig = _grouped_bars(series, [lab for _, lab in END2END_METRICS],
                        f"So sánh end-to-end ({label})", "Điểm")
    return _save(fig, out_dir, f"end2end_{prefix.rstrip('_')}.png")


def plot_latency(metrics_by_exp: Mapping[str, Any], out_dir: Path | str = DEFAULT_OUT) -> Path | None:
    """Cột ngang xếp chồng p50 (ms) theo bước pipeline cho mỗi thí nghiệm."""
    data: dict[str, dict[str, float]] = {}
    for exp in sorted(metrics_by_exp, key=_exp_sort_key):
        steps = _get(metrics_by_exp[exp], "qa", "performance", "steps")
        if not isinstance(steps, Mapping):
            continue
        vals = {str(k): _num(v.get("p50")) for k, v in steps.items() if isinstance(v, Mapping)}
        vals = {k: v for k, v in vals.items() if v is not None}
        if vals:
            data[exp] = vals
    if not data:
        return None
    step_names: list[str] = []
    for vals in data.values():
        step_names.extend(k for k in vals if k not in step_names)
    rank = {name: i for i, name in enumerate(STEP_ORDER)}
    step_names.sort(key=lambda n: rank.get(n, len(STEP_ORDER)))
    exps = list(data)
    fig, ax = plt.subplots(figsize=(9, max(2.5, 0.7 * len(exps) + 1.8)))
    left = [0.0] * len(exps)
    for i, step in enumerate(step_names):
        widths = [data[e].get(step, 0.0) for e in exps]
        ax.barh(exps, widths, left=left, label=step, color=STEP_COLORS[i % len(STEP_COLORS)])
        left = [a + b for a, b in zip(left, widths)]
    ax.invert_yaxis()
    ax.set_xlabel("Độ trễ p50 (ms)")
    ax.set_title("Độ trễ theo bước pipeline (p50)")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    return _save(fig, out_dir, "latency.png")


def plot_abstention_curve(
    sweep_rows: Sequence[Mapping[str, Any]],
    op_point: Mapping[str, Any] | None = None,
    out_dir: Path | str = DEFAULT_OUT,
) -> Path | None:
    """F1 từ chối và coverage theo τ_text (tốt nhất trên các tham số còn lại) + scatter P–R."""
    rows = [r for r in sweep_rows if _num(r.get("abstain_f1")) is not None]
    if not rows:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    taus = sorted({float(r["tau_text"]) for r in rows})
    best = []
    for t in taus:
        group = [r for r in rows if float(r["tau_text"]) == t]
        best.append(max(group, key=lambda r: (_num(r.get("abstain_f1")) or 0.0)))
    ax1.plot(taus, [_num(b["abstain_f1"]) for b in best], "o-", color=PALETTE[0], label="F1 từ chối")
    ax1.plot(taus, [_num(b.get("coverage")) for b in best], "s--", color=PALETTE[2], label="Coverage")
    if op_point:
        ax1.axvline(float(op_point["tau_text"]), color=PALETTE[3], ls=":", label="Điểm vận hành")
        ax1.plot([float(op_point["tau_text"])], [_num(op_point.get("abstain_f1"))], "*",
                 color=PALETTE[3], markersize=14)
    ax1.set_xlabel("τ_text")
    ax1.set_ylabel("Điểm")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("F1 từ chối và coverage theo τ_text")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    pts = [r for r in rows if _num(r.get("abstain_precision")) is not None
           and _num(r.get("abstain_recall")) is not None]
    if pts:
        sc = ax2.scatter([r["abstain_recall"] for r in pts], [r["abstain_precision"] for r in pts],
                         c=[_num(r.get("coverage")) or 0.0 for r in pts], cmap="viridis",
                         s=22, alpha=0.8)
        fig.colorbar(sc, ax=ax2, label="Coverage")
    if op_point and _num(op_point.get("abstain_precision")) is not None:
        ax2.plot([op_point["abstain_recall"]], [op_point["abstain_precision"]], "*",
                 color=PALETTE[3], markersize=16, label="Điểm vận hành")
        ax2.legend(fontsize=8)
    ax2.set_xlabel("Recall từ chối")
    ax2.set_ylabel("Precision từ chối")
    ax2.set_title("Precision–Recall của các bộ ngưỡng")
    ax2.grid(alpha=0.3)
    return _save(fig, out_dir, "abstention_curve.png")


def plot_all(results_dir: Path | str = "results", out_dir: Path | str = DEFAULT_OUT) -> list[Path]:
    """Vẽ mọi hình có dữ liệu; hình thiếu dữ liệu bị bỏ qua kèm ghi chú."""
    metrics = collect(results_dir)
    written: list[Path] = []
    jobs = [
        ("retrieval", lambda: plot_retrieval(metrics, out_dir)),
        ("end2end_t2", lambda: plot_end2end(metrics, "t2_", out_dir)),
        ("end2end_t3", lambda: plot_end2end(metrics, "t3_", out_dir)),
        ("latency", lambda: plot_latency(metrics, out_dir)),
    ]
    for name, fn in jobs:
        path = fn()
        if path is None:
            print(f"Bỏ qua hình {name}: không có dữ liệu.")
        else:
            written.append(path)
    # Đường cong abstention: dựng lại từ calibration nếu có predictions t4_calib.
    cal_exp = Path(results_dir) / "t4_calib"
    if (cal_exp / "predictions_qa.jsonl").exists():
        try:
            from artrag.eval import calibrate  # noqa: PLC0415

            rows = calibrate.load_rows(results_dir, "t4_calib")
            sw = calibrate.sweep(rows)
            path = plot_abstention_curve(sw, calibrate.choose_operating_point(sw), out_dir)
            if path:
                written.append(path)
        except Exception as exc:  # noqa: BLE001
            print(f"Bỏ qua hình abstention_curve: {type(exc).__name__}: {exc}")
    else:
        print("Bỏ qua hình abstention_curve: chưa có results/t4_calib.")
    for path in written:
        print(f"Đã ghi {path}")
    return written


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="Vẽ biểu đồ kết quả (T8.2).")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    plot_all(args.results_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
