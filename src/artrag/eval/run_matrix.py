"""Chạy tuần tự ma trận đánh giá T1–T4 và tổng hợp kết quả."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

from artrag.config import load_config, paths
from artrag.eval import run_eval

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS_DIR = ROOT / "configs" / "experiments"
# Dùng entry point trực tiếp vì run_eval.main không nhận results-dir; registry dùng
# chung của create_registry vẫn tái sử dụng model giữa các cấu hình tương thích.
run_experiment = run_eval.run_experiment
TABLE_ORDER = ("T1", "T2", "T3", "T4")


def _csv_values(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def select_experiments(
    experiments_dir: Path,
    tables: Sequence[str] = ("T1", "T2", "T3"),
    exps: Sequence[str] | None = None,
) -> list[str]:
    """Chọn tên thí nghiệm; nhóm T1–T4 luôn được xếp theo thứ tự."""
    available = {path.stem for path in experiments_dir.glob("*.yaml")}
    if exps:
        selected = [name for name in exps if not name.startswith("chunk_")]
        missing = [name for name in selected if name not in available]
        if missing:
            raise ValueError(f"Không tìm thấy experiment: {', '.join(missing)}")
        return list(dict.fromkeys(selected))

    requested = {table.upper() for table in tables}
    unknown = requested.difference(TABLE_ORDER)
    if unknown:
        raise ValueError(f"Tables không hợp lệ: {', '.join(sorted(unknown))}")
    selected = ["base"] if "base" in available else []
    for table in TABLE_ORDER:
        if table not in requested:
            continue
        if table == "T4":
            matches = ["t4_calib"] if "t4_calib" in available else []
        else:
            prefix = table.lower() + "_"
            matches = sorted(name for name in available if name.startswith(prefix))
        if not matches:
            raise ValueError(f"Không có experiment cho {table} trong {experiments_dir}")
        selected.extend(matches)
    return list(dict.fromkeys(selected))


def _experiment_task(experiments_dir: Path, exp: str) -> str:
    config_path = experiments_dir / f"{exp}.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return str((data.get("eval_run") or {}).get("task", "both"))


def expected_item_counts(
    exp: str,
    split: str,
    limit: int | None,
    profile: str | None = None,
    overrides: list[str] | None = None,
) -> dict[str, int]:
    """Đếm trước các item mà run_eval sẽ xử lý, không nạp model."""
    cfg = load_config(profile=profile, experiment=exp, overrides=overrides)
    task = str((cfg.get("eval_run") or {}).get("task", "both")).lower()
    p = paths(cfg)
    counts: dict[str, int] = {}
    if task in ("qa", "both"):
        items = run_eval.select_items(run_eval.read_jsonl(p.eval / "qa.jsonl"), split, limit)
        counts["qa"] = len(items)
    if task in ("retrieval", "both"):
        items = run_eval.select_items(
            run_eval.read_jsonl(p.eval / "retrieval_visual.jsonl"), split, limit
        )
        counts["retrieval"] = len(items)
    return counts


def is_done(
    metrics_path: Path, split: str, expected_counts: dict[str, int]
) -> bool:
    """Bỏ qua metrics chỉ khi split và số lượng item đều khớp."""
    if not metrics_path.is_file():
        return False
    try:
        meta = json.loads(metrics_path.read_text(encoding="utf-8")).get("meta") or {}
    except (OSError, json.JSONDecodeError):
        return False
    actual_counts = meta.get("n") or {}
    return meta.get("split") == split and all(
        actual_counts.get(key) == count for key, count in expected_counts.items()
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chạy tuần tự ma trận thí nghiệm T1–T4.")
    parser.add_argument("--tables", default="T1,T2,T3", help="các bảng, ví dụ T1,T2,T3")
    parser.add_argument("--exps", default=None, help="danh sách tên experiment tường minh")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--groundedness", action="store_true")
    parser.add_argument("--skip-done", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], help="ghi đè config (lặp lại được)"
    )
    return parser


def _planned_command(
    exp: str,
    split: str,
    args: argparse.Namespace,
    results_dir: Path,
) -> str:
    parts = [
        "uv", "run", "python", "-m", "artrag.eval.run_eval",
        "--exp", exp, "--split", split, "--resume",
    ]
    if args.limit is not None:
        parts.extend(("--limit", str(args.limit)))
    if args.profile:
        parts.extend(("--profile", args.profile))
    for override in args.overrides:
        parts.extend(("--set", override))
    if args.groundedness:
        parts.append("--groundedness")
    # run_eval.main không có --results-dir; phần ghi chú thể hiện đường dẫn mà
    # runner trực tiếp dùng khi chạy thật.
    return f"{' '.join(parts)}  # output: {results_dir / exp}"


def _rebuild_aggregate(results_dir: Path, split: str) -> None:
    from artrag.eval import aggregate  # noqa: PLC0415

    aggregate.main(
        ["--results-dir", str(results_dir), "--out", str(results_dir / "tables"), "--split", split]
    )


def _rebuild_plots() -> None:
    try:
        from artrag.eval import plots  # noqa: PLC0415
    except ImportError:
        return
    plots.main([])


def _append_log(results_dir: Path, rows: list[dict[str, Any]]) -> None:
    log_path = results_dir / "run_matrix_log.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n## Lần chạy {timestamp}\n\n")
        handle.write("| Experiment | Status | Seconds |\n|---|---:|---:|\n")
        for row in rows:
            handle.write(f"| {row['exp']} | {row['status']} | {row['seconds']:.2f} |\n")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
    args = build_arg_parser().parse_args(argv)
    results_dir = Path(args.results_dir)
    requested_exps = _csv_values(args.exps)
    selected = select_experiments(
        EXPERIMENTS_DIR, _csv_values(args.tables), requested_exps or None
    )
    if not selected:
        raise ValueError("Không có experiment nào được chọn")

    plans: list[tuple[str, str]] = []
    for exp in selected:
        # T4 luôn chạy trên dev; calibrate sau đó là một CLI riêng.
        split = "dev" if exp == "t4_calib" else args.split
        plans.append((exp, split))
    if args.dry_run:
        for exp, split in plans:
            print(_planned_command(exp, split, args, results_dir))
        aggregate_split = "dev" if all(split == "dev" for _, split in plans) else args.split
        print(
            f"uv run python -m artrag.eval.aggregate --results-dir {results_dir} "
            f"--out {results_dir / 'tables'} --split {aggregate_split}"
        )
        print("uv run python -m artrag.eval.plots")
        return 0

    rows: list[dict[str, Any]] = []
    failed = False
    for exp, split in plans:
        started = time.perf_counter()
        status = "ok"
        try:
            if args.skip_done:
                counts = expected_item_counts(
                    exp, split, args.limit, profile=args.profile, overrides=args.overrides
                )
                if is_done(results_dir / exp / "metrics.json", split, counts):
                    status = "skipped"
            if status != "skipped":
                run_experiment(
                    exp,
                    split=split,
                    limit=args.limit,
                    resume=True,
                    profile=args.profile,
                    overrides=args.overrides,
                    groundedness=True if args.groundedness else None,
                    results_dir=results_dir,
                )
        except Exception as exc:  # noqa: BLE001 - lỗi một thí nghiệm không dừng ma trận
            status = "error"
            failed = True
            print(f"Lỗi {exp}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        seconds = time.perf_counter() - started
        rows.append({"exp": exp, "status": status, "seconds": seconds})
        print(f"{exp}: {status} ({seconds:.2f}s)", flush=True)

    print("\n| Experiment | Status | Seconds |\n|---|---:|---:|")
    for row in rows:
        print(f"| {row['exp']} | {row['status']} | {row['seconds']:.2f} |")
    _append_log(results_dir, rows)

    aggregate_split = "dev" if all(split == "dev" for _, split in plans) else args.split
    try:
        _rebuild_aggregate(results_dir, aggregate_split)
    except Exception as exc:  # noqa: BLE001 - vẫn thử vẽ và ghi lại lỗi tổng hợp
        failed = True
        print(f"Lỗi aggregate: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    try:
        _rebuild_plots()
    except Exception as exc:  # noqa: BLE001 - plotting là bước hậu xử lý độc lập
        failed = True
        print(f"Lỗi plots: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
