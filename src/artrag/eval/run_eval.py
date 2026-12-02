"""Chạy một thí nghiệm đánh giá (SYSTEM_DESIGN §8.3, task T6.6).

    uv run python -m artrag.eval.run_eval --exp base --task both --split dev --limit 10
    uv run python -m artrag.eval.run_eval --exp t2_no_rag --task qa --resume

Một thí nghiệm là file ``configs/experiments/<exp>.yaml`` (gộp bởi
``load_config(experiment=...)``). Khối ``eval_run:`` chỉ dành cho runner này:

    eval_run:
      description: "..."
      task: qa | retrieval | both
      mode: rag | no_rag | retrieval_only      # chế độ của RAGPipeline (QA)
      split: dev | test | all
      query_field: query_vi | query_en          # truy vấn retrieval
      rerank: true | false                      # rerank BLIP-ITM khi eval retrieval
      rerank_n: 20                              # số ứng viên đầu đem rerank
      top_n: 50                                 # xếp hạng tối đa (MRR có nghĩa)

Mọi tham số của pipeline (trọng số, prompt, context, backend...) là override
cấu hình thông thường trong cùng file. Đầu ra ``results/<exp>/``:
``predictions_qa.jsonl``, ``predictions_retrieval.jsonl``, ``metrics.json``,
``config.yaml``. Mỗi dòng prediction được ghi và flush ngay nên chạy tiếp được
(``--resume``).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import yaml

from artrag.config import Config, config_hash, load_config, paths
from artrag.eval import metrics as M

TASKS = ("qa", "retrieval", "both")
STATUS_OK = "ok"
STATUS_ERROR = "error"
DEFAULT_TOP_N = 50
DEFAULT_RERANK_N = 20


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Đọc JSONL; bỏ qua dòng rỗng/hỏng (file có thể bị ngắt giữa chừng)."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def dedupe_last(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Giữ dòng cuối cho mỗi ``qid`` (giữ thứ tự xuất hiện đầu tiên)."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        out[str(row.get("qid"))] = row
    return list(out.values())


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def select_items(
    items: Sequence[dict[str, Any]], split: str = "all", limit: int | None = None
) -> list[dict[str, Any]]:
    """Lọc theo ``split`` (dev|test|all) rồi lấy ``limit`` item đầu."""
    split = (split or "all").lower()
    chosen = [it for it in items if split == "all" or str(it.get("split")) == split]
    if limit is not None and limit >= 0:
        chosen = chosen[: int(limit)]
    return chosen


# ---------------------------------------------------------------------------
# Vòng lặp chạy từng item (nhận hàm tiêm vào -> test không cần GPU)
# ---------------------------------------------------------------------------


def _run_items(
    items: Sequence[dict[str, Any]],
    out_path: Path,
    fn: Callable[[dict[str, Any]], dict[str, Any]],
    resume: bool,
    log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Chạy ``fn(item)`` cho từng item, ghi mỗi kết quả thành một dòng ngay lập tức.

    ``fn`` trả về dict các trường bổ sung; ngoại lệ được bắt và ghi
    ``status="error"`` mà không dừng cả lượt chạy.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if resume:
        done = {
            str(r.get("qid"))
            for r in dedupe_last(read_jsonl(out_path))
            if r.get("status") == STATUS_OK
        }
    elif out_path.exists():
        out_path.unlink()
    stats = {"total": len(items), "skipped": 0, "ran": 0, "errors": 0}
    with out_path.open("a", encoding="utf-8") as fh:
        for index, item in enumerate(items, start=1):
            qid = str(item.get("qid"))
            if qid in done:
                stats["skipped"] += 1
                continue
            started = time.perf_counter()
            record: dict[str, Any] = {"qid": qid}
            try:
                record.update(fn(item))
                record.setdefault("status", STATUS_OK)
            except Exception as exc:  # noqa: BLE001 - một item lỗi không dừng cả lượt
                record["status"] = STATUS_ERROR
                record["error"] = f"{type(exc).__name__}: {exc}"[:500]
            record["wall_ms"] = int((time.perf_counter() - started) * 1000)
            if record["status"] == STATUS_ERROR:
                stats["errors"] += 1
            stats["ran"] += 1
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            if log:
                log(f"[{index}/{len(items)}] {qid} {record['status']} {record['wall_ms']} ms")
    return stats


def run_qa(
    items: Sequence[dict[str, Any]],
    answer_fn: Callable[[dict[str, Any]], Any],
    out_path: Path,
    resume: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Chạy QA. ``answer_fn(item)`` trả ``RAGResponse`` (hoặc dict tương đương)."""

    def _one(item: dict[str, Any]) -> dict[str, Any]:
        resp = answer_fn(item)
        data = resp.to_dict() if hasattr(resp, "to_dict") else dict(resp)
        out: dict[str, Any] = {"response": data}
        if data.get("abstain_reason") == "ERROR":
            out["status"] = STATUS_ERROR
            out["error"] = str(data.get("detail") or "pipeline ERROR")
        return out

    return _run_items(items, out_path, _one, resume, log)


def run_retrieval(
    items: Sequence[dict[str, Any]],
    rank_fn: Callable[[dict[str, Any]], dict[str, Any]],
    out_path: Path,
    resume: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Chạy retrieval. ``rank_fn(item)`` trả ``{"ranked": [{"artwork_id", "score"}...], ...}``."""

    def _one(item: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        out = dict(rank_fn(item))
        out.setdefault("latency_ms", (time.perf_counter() - started) * 1000.0)
        return out

    return _run_items(items, out_path, _one, resume, log)


# ---------------------------------------------------------------------------
# Groundedness (tuỳ chọn, T6.5 do module khác viết)
# ---------------------------------------------------------------------------


def apply_groundedness(
    predictions_path: Path,
    cfg: Config,
    registry: Any = None,
    log: Callable[[str], None] | None = None,
) -> int:
    """Gắn ``groundedness`` vào từng prediction QA chưa có; trả số dòng đã chấm.

    Không có module ``artrag.eval.groundedness`` (hoặc nạp lỗi) -> cảnh báo và bỏ qua.
    """
    log = log or (lambda msg: None)
    try:
        import importlib  # noqa: PLC0415

        G = importlib.import_module("artrag.eval.groundedness")

        nli_fn = G.make_nli_fn(cfg, registry)
        score = G.score_groundedness
    except Exception as exc:  # noqa: BLE001 - không chặn lượt chạy
        print(f"CẢNH BÁO: bỏ qua groundedness ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 0
    threshold = float(cfg.get("eval.groundedness.threshold", 0.5) or 0.5)
    rows = dedupe_last(read_jsonl(predictions_path))
    scored = 0
    for row in rows:
        if "groundedness" in row:
            continue
        resp = row.get("response") or {}
        if row.get("status") == STATUS_ERROR or resp.get("abstained") or not resp.get("answer"):
            row["groundedness"] = {"groundedness": None}
            continue
        try:
            row["groundedness"] = score(
                str(resp.get("answer")), list(resp.get("evidence") or []), nli_fn, threshold
            )
            scored += 1
        except Exception as exc:  # noqa: BLE001
            row["groundedness"] = {"groundedness": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
        log(f"groundedness {row.get('qid')}")
    write_jsonl(predictions_path, rows)
    return scored


# ---------------------------------------------------------------------------
# Bộ dựng hàm thật (pipeline / retriever)
# ---------------------------------------------------------------------------


def make_answer_fn(pipeline: Any, mode: str) -> Callable[[dict[str, Any]], Any]:
    from artrag.pipeline.rag import RAGRequest  # noqa: PLC0415

    def answer(item: dict[str, Any]) -> Any:
        return pipeline.answer(RAGRequest(question=str(item.get("question_vi") or ""), mode=mode))

    return answer


def make_rank_fn(cfg: Config, pipeline: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Retriever (+ rerank tuỳ chọn) xếp hạng tối đa ``eval_run.top_n`` tác phẩm."""
    from artrag.pipeline.query import build_query_plan, load_kb_titles  # noqa: PLC0415
    from artrag.pipeline.rerank import rerank_items  # noqa: PLC0415
    from artrag.pipeline.retrieve import retrieve  # noqa: PLC0415

    er = cfg.get("eval_run") or Config({})
    field = str(er.get("query_field", "query_vi"))
    top_n = int(er.get("top_n", DEFAULT_TOP_N) or DEFAULT_TOP_N)
    do_rerank = bool(er.get("rerank", False))
    rerank_n = int(er.get("rerank_n", DEFAULT_RERANK_N) or DEFAULT_RERANK_N)
    translator = pipeline.translator
    try:
        titles = load_kb_titles(cfg)
    except Exception:  # noqa: BLE001
        titles = []

    def rank(item: dict[str, Any]) -> dict[str, Any]:
        query = str(item.get(field) or "")
        plan = build_query_plan(
            query, cfg=cfg, translator=translator, has_image=False, kb_titles=titles
        )
        result = retrieve(cfg, query, top_n=top_n, plan=plan, translator=translator)
        found = list(result.items)
        ranked = [{"artwork_id": r.artwork_id, "score": float(r.s_fused)} for r in found]
        out: dict[str, Any] = {"qtype": plan.qtype, "clip_text": plan.clip_text}
        if do_rerank and found:
            rr = rerank_items(
                cfg, found[:rerank_n], clip_text=plan.clip_text, qtype=plan.qtype,
                mode="always", has_question=True,
            )
            head = [
                {"artwork_id": r.artwork_id, "score": float(r.s_final), "s_itm": r.s_itm}
                for r in sorted(rr.items, key=lambda x: x.rank)
            ]
            ranked = head + ranked[rerank_n:]
            out["rerank_skipped"] = bool(rr.skipped)
            if rr.skipped:
                out["rerank_reason"] = rr.reason
        out["ranked"] = ranked[:top_n]
        return out

    return rank


# ---------------------------------------------------------------------------
# Metadata + điều phối
# ---------------------------------------------------------------------------


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
            cwd=Path(__file__).resolve().parents[3],
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def _llm_info(cfg: Config) -> dict[str, Any]:
    backend = str(cfg.get("llm.backend", "") or "")
    model = cfg.get(f"backends.{backend}.model") or cfg.get("llm.model")
    return {"backend": backend, "model": str(model) if model else None}


def build_meta(cfg: Config, exp: str, split: str, n: dict[str, int], task: str) -> dict[str, Any]:
    return {
        "exp": exp,
        "task": task,
        "split": split,
        "n": n,
        "config_hash": config_hash(cfg),
        "profile": str(cfg.get("profile", "") or ""),
        "llm": _llm_info(cfg),
        "mode": str(cfg.get("eval_run.mode", "rag")),
        "description": str(cfg.get("eval_run.description", "") or ""),
        "run_date": _dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
    }


def run_experiment(
    exp: str,
    task: str | None = None,
    split: str | None = None,
    limit: int | None = None,
    resume: bool = False,
    profile: str | None = None,
    overrides: list[str] | None = None,
    groundedness: bool | None = None,
    cfg: Config | None = None,
    pipeline: Any = None,
    answer_fn: Callable[[dict[str, Any]], Any] | None = None,
    rank_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    qa_items: Sequence[dict[str, Any]] | None = None,
    retrieval_items: Sequence[dict[str, Any]] | None = None,
    results_dir: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Chạy trọn một thí nghiệm và ghi ``results/<exp>/``. Trả về nội dung metrics.json.

    ``answer_fn`` / ``rank_fn`` / ``qa_items`` / ``retrieval_items`` / ``results_dir``
    cho phép tiêm giả khi test; mặc định dựng một ``RAGPipeline`` duy nhất dùng chung.
    """
    log = log or (lambda msg: print(msg, flush=True))
    if cfg is None:
        cfg = load_config(profile=profile, experiment=exp, overrides=overrides)
    er = cfg.get("eval_run") or Config({})
    task = str(task or er.get("task", "both")).lower()
    if task not in TASKS:
        raise ValueError(f"task phải thuộc {TASKS}, nhận {task!r}")
    split = str(split or er.get("split", "all")).lower()
    mode = str(er.get("mode", "rag"))
    p = paths(cfg)
    out_dir = (Path(results_dir) if results_dir else Path(p.results_dir)) / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    do_qa, do_ret = task in ("qa", "both"), task in ("retrieval", "both")
    if qa_items is None and do_qa:
        qa_items = read_jsonl(p.eval / "qa.jsonl")
    if retrieval_items is None and do_ret:
        retrieval_items = read_jsonl(p.eval / "retrieval_visual.jsonl")

    if pipeline is None and ((do_qa and answer_fn is None) or (do_ret and rank_fn is None)):
        from artrag.pipeline.rag import RAGPipeline  # noqa: PLC0415

        pipeline = RAGPipeline(cfg)  # MỘT pipeline (và registry) cho cả lượt chạy

    metrics_path = out_dir / "metrics.json"
    result: dict[str, Any] = {}
    if resume and metrics_path.exists():
        try:
            result = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result = {}
    counts: dict[str, int] = dict((result.get("meta") or {}).get("n") or {})

    if do_qa:
        items = select_items(qa_items or [], split, limit)
        fn = answer_fn or make_answer_fn(pipeline, mode)
        pred_path = out_dir / "predictions_qa.jsonl"
        stats = run_qa(items, fn, pred_path, resume=resume, log=log)
        log(f"QA: {stats}")
        want_g = groundedness if groundedness is not None else bool(
            cfg.get("eval.groundedness.enabled", False)
        )
        if want_g:
            reg = getattr(pipeline, "_registry", None) if pipeline is not None else None
            apply_groundedness(pred_path, cfg, registry=reg, log=log)
        preds = dedupe_last(read_jsonl(pred_path))
        result["qa"] = M.compute_qa_metrics(preds, items)
        counts["qa"] = len(items)
        counts["qa_errors"] = result["qa"]["n_error"]
    if do_ret:
        items = select_items(retrieval_items or [], split, limit)
        fn = rank_fn or make_rank_fn(cfg, pipeline)
        pred_path = out_dir / "predictions_retrieval.jsonl"
        stats = run_retrieval(items, fn, pred_path, resume=resume, log=log)
        log(f"Retrieval: {stats}")
        preds = dedupe_last(read_jsonl(pred_path))
        result["retrieval"] = M.compute_retrieval_metrics(preds, items)
        counts["retrieval"] = len(items)
        counts["retrieval_errors"] = result["retrieval"]["n_error"]

    result["meta"] = build_meta(cfg, exp, split, counts, task)
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    log(f"Đã ghi {metrics_path}")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Chạy một thí nghiệm đánh giá (T6.6).")
    ap.add_argument("--exp", required=True, help="tên file trong configs/experiments (không đuôi)")
    ap.add_argument("--task", choices=TASKS, default=None)
    ap.add_argument("--split", choices=("dev", "test", "all"), default=None)
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N item đầu sau khi lọc split")
    ap.add_argument("--resume", action="store_true", help="bỏ qua qid đã có trong predictions")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="ghi đè config, vd. --set retrieval.fuse=rrf")
    ap.add_argument("--groundedness", action="store_true", default=None,
                    help="chấm groundedness (NLI) sau khi chạy QA")
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
    args = build_arg_parser().parse_args(argv)
    result = run_experiment(
        args.exp, task=args.task, split=args.split, limit=args.limit, resume=args.resume,
        profile=args.profile, overrides=args.overrides, groundedness=args.groundedness,
    )
    summary: dict[str, Any] = {}
    if "qa" in result:
        qa = result["qa"]
        summary["qa"] = {
            "n": qa["n"], "n_error": qa["n_error"],
            "answer_correct": qa["answer"]["answer_correct"],
            "coverage": qa["answer"]["coverage"],
            "abstention_f1": qa["abstention"]["f1"],
        }
    if "retrieval" in result:
        r = result["retrieval"]
        summary["retrieval"] = {k: r[k] for k in ("n", "recall_at_1", "recall_at_5", "recall_at_10", "mrr", "precision_at_5")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
