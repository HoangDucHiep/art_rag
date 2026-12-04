"""T9.2 - Đánh giá luật R6 CONTRADICTION trên dự đoán QA đã có (không sinh lại).

Luật R6 chạy SAU khi LLM đã sinh câu trả lời nên chỉ cần phát lại bộ lọc lên
``predictions_qa.jsonl`` của một thí nghiệm gốc (mặc định ``base``) rồi tính lại
metric. Ghi ``results/<out>/{predictions_qa.jsonl,metrics.json}``.

    uv run python -m artrag.eval.contradiction_eval --src base --out t9_contradiction --tau 0.8
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

from artrag.config import load_config, paths
from artrag.eval import metrics as M
from artrag.eval.run_eval import dedupe_last, read_jsonl
from artrag.pipeline.abstain import STANDARD_DECLINE_VI
from artrag.pipeline.contradiction import (
    REASON_CONTRADICTION,
    check_contradictions,
    make_contra_fn,
)


def apply_r6(pred: dict[str, Any], contra_fn: Any, tau: float, mode: str) -> dict[str, Any]:
    out = copy.deepcopy(pred)
    resp = out.get("response") or {}
    if resp.get("abstained") or not resp.get("answer"):
        return out
    res = check_contradictions(resp["answer"], resp.get("evidence") or [], contra_fn, tau=tau, mode=mode)
    resp["r6"] = res.to_trace()
    if res.abstained:
        resp.update(answer=STANDARD_DECLINE_VI, citations=[], abstained=True, abstain_reason=REASON_CONTRADICTION)
    elif res.flagged and res.text:
        resp["answer"] = res.text
    out["response"] = resp
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="base")
    ap.add_argument("--out", default="t9_contradiction")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--mode", default="drop")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

    cfg = load_config()
    p = paths(cfg)
    items = read_jsonl(p.eval / "qa.jsonl")
    src_dir = Path("results") / a.src
    preds = dedupe_last(read_jsonl(src_dir / "predictions_qa.jsonl"))
    if a.limit:
        preds = preds[: a.limit]
    contra_fn = make_contra_fn(cfg)
    new = [apply_r6(x, contra_fn, a.tau, a.mode) for x in preds]

    flagged = [x for x in new if (x.get("response") or {}).get("r6", {}).get("flagged")]
    changed_abs = [x for x in new if (x.get("response") or {}).get("abstain_reason") == REASON_CONTRADICTION]
    by_qid = {str(it["qid"]): it for it in items}
    before = M.compute_qa_metrics(preds, items)
    after = M.compute_qa_metrics(new, items)
    out_dir = Path("results") / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions_qa.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in new) + "\n", encoding="utf-8")
    summary = {
        "src": a.src, "tau": a.tau, "mode": a.mode, "n_preds": len(preds),
        "n_answers_with_flag": len(flagged), "n_new_abstain": len(changed_abs),
        "flagged_by_group": {},
        "qa_before": before, "qa": after,
    }
    for x in flagged:
        g = str(by_qid.get(str(x["qid"]), {}).get("group") or by_qid.get(str(x["qid"]), {}).get("expected_behavior"))
        summary["flagged_by_group"][g] = summary["flagged_by_group"].get(g, 0) + 1
    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for tag, m in (("before", before), ("after", after)):
        ans, ab = m["answer"], m["abstention"]
        print(tag, "answer_correct_overall=%.3f coverage=%.3f | abstention acc=%.3f fp=%d fn=%d premise_accepted=%s" % (
            ans["answer_correct_overall"], ans["coverage"], ab["abstention_accuracy"], ab["fp"], ab["fn"], ab.get("premise_accepted")))
    print("flagged answers:", len(flagged), "new abstains:", len(changed_abs), summary["flagged_by_group"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
