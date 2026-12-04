"""So sánh cặp thí nghiệm QA trên tập câu hỏi CHUNG mà cả hai đều chạy thành công (không lỗi).

Cần khi một lượt chạy bị lỗi hạ tầng (vd. hết hạn mức token/ngày của API) làm hai lượt có tập câu khác nhau.

    uv run python -m artrag.eval.compare_qa base t2_rag_api t10_full_api --split test --out results/t10_compare
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from artrag.config import load_config, paths
from artrag.eval import metrics as M
from artrag.eval.run_eval import dedupe_last, read_jsonl


def ok_qids(preds: list[dict[str, Any]]) -> set[str]:
    return {str(p["qid"]) for p in preds if not p.get("error") and p.get("response")}


def summarize(m: dict[str, Any]) -> dict[str, Any]:
    a, c, ab = m["answer"], m["citation"], m["abstention"]
    g = m.get("groundedness") or {}
    return {
        "n": m["n_scored"], "answer_correct": a["answer_correct_overall"], "coverage": a["coverage"],
        "citation_precision": c["citation_precision"], "groundedness": g.get("mean"),
        "abstain_acc": ab["abstention_accuracy"], "abstain_recall": ab["recall"], "abstain_precision": ab["precision"],
        "over_abstain": ab["over_abstain_rate"], "premise_accepted": ab.get("premise_accepted"),
        "by_group": {k: (v["n"], v["accuracy"], v["abstain_rate"]) for k, v in ab["by_group"].items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    cfg = load_config()
    items = read_jsonl(paths(cfg).eval / "qa.jsonl")
    if a.split != "all":
        items = [i for i in items if i.get("split") == a.split]
    preds = {e: dedupe_last(read_jsonl(Path("results") / e / "predictions_qa.jsonl")) for e in a.exps}
    common = set.intersection(*(ok_qids(p) for p in preds.values())) & {str(i["qid"]) for i in items}
    its = [i for i in items if str(i["qid"]) in common]
    res = {e: summarize(M.compute_qa_metrics([p for p in preds[e] if str(p["qid"]) in common], its)) for e in a.exps}
    lines = [f"# So sánh QA trên {len(common)} câu chung (split={a.split})", "",
             "| Chỉ số | " + " | ".join(a.exps) + " |", "|---|" + "---|" * len(a.exps)]
    for key in ("answer_correct", "coverage", "citation_precision", "groundedness", "abstain_acc", "abstain_recall",
                "abstain_precision", "over_abstain", "premise_accepted"):
        lines.append(f"| {key} | " + " | ".join("–" if res[e][key] is None else (f"{res[e][key]:.3f}" if isinstance(res[e][key], float) else str(res[e][key])) for e in a.exps) + " |")
    lines += ["", "Theo nhóm (n, đúng, tỉ lệ từ chối):", "", "| Nhóm | " + " | ".join(a.exps) + " |", "|---|" + "---|" * len(a.exps)]
    for g in res[a.exps[0]]["by_group"]:
        lines.append(f"| {g} | " + " | ".join("{}, {:.2f}, {:.2f}".format(*res[e]["by_group"].get(g, (0, 0, 0))) for e in a.exps) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "qa_common.md").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
