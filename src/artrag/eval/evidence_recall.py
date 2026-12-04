"""Đo tranh đúng (gold) có nằm trong bằng chứng không, theo nhóm câu hỏi QA (không cần LLM).

Dùng với các thí nghiệm ``mode: retrieval_only``: dự đoán chứa danh sách evidence (top-K sau rerank/cổng).

    uv run python -m artrag.eval.evidence_recall t2_retrieval_only t10_ret_new --split all --out results/t10_compare
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

from artrag.config import load_config, paths
from artrag.eval.run_eval import dedupe_last, read_jsonl


def evidence_recall(exp: str, items: list[dict]) -> dict[str, dict[str, float]]:
    preds = {str(p["qid"]): p for p in dedupe_last(read_jsonl(Path("results") / exp / "predictions_qa.jsonl"))}
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for it in items:
        gold = set(it.get("gold_artwork_ids") or [])
        p = preds.get(str(it["qid"]))
        if not gold or not p or p.get("error"):
            continue
        resp = p.get("response") or {}
        ev = [e["artwork_id"] for e in resp.get("evidence", [])]
        for key in (str(it["meta"].get("group")), "ALL_WITH_GOLD"):
            a = acc[key]
            a[0] += 1
            a[1] += bool(ev) and ev[0] in gold
            a[2] += any(x in gold for x in ev)
            a[3] += bool(resp.get("abstained"))
    return {k: {"n": v[0], "top1": v[1] / v[0], "in_evidence": v[2] / v[0], "abstained": v[3] / v[0]} for k, v in acc.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    items = read_jsonl(paths(load_config()).eval / "qa.jsonl")
    if a.split != "all":
        items = [i for i in items if i.get("split") == a.split]
    res = {e: evidence_recall(e, items) for e in a.exps}
    groups = sorted({g for r in res.values() for g in r}, key=lambda g: (g == "ALL_WITH_GOLD", g))
    lines = [f"# Tranh đúng trong bằng chứng, theo nhóm (split={a.split})", "",
             "Mỗi ô: top-1 đúng / có trong bằng chứng / tỉ lệ từ chối (n = số câu có gold).", "",
             "| Nhóm | n | " + " | ".join(a.exps) + " |", "|---|---|" + "---|" * len(a.exps)]
    for g in groups:
        n = next((r[g]["n"] for r in res.values() if g in r), 0)
        cells = [f"{r[g]['top1']:.2f} / {r[g]['in_evidence']:.2f} / {r[g]['abstained']:.2f}" if g in r else "–" for r in res.values()]
        lines.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "evidence_recall.md").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
