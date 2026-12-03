"""Metric đánh giá (SYSTEM_DESIGN §8.2). Toàn bộ là hàm thuần, không cần GPU hay model.

Hai điểm vào cấp cao:

- :func:`compute_retrieval_metrics` — Recall@K, MRR, Precision@5 (kèm tách theo
  ``source`` và ``split``).
- :func:`compute_qa_metrics` — độ đúng câu trả lời, citation, abstention,
  groundedness và hiệu năng (latency theo bước).

Định dạng prediction (do ``run_eval`` ghi):

- QA: ``{"qid", "status", "response": RAGResponse.to_dict(), "groundedness"?}``;
  cũng chấp nhận dict phẳng (chính là ``RAGResponse.to_dict()``).
- Retrieval: ``{"qid", "ranked": [{"artwork_id", "score"}...]}`` hoặc
  ``{"qid", "ranked_ids": [...]}``.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

#: Chỉ xét gold trong top-50 khi tính MRR (§8.2).
MRR_CUTOFF = 50
#: Các K của Recall@K.
RECALL_KS = (1, 5, 10)
#: Gold là năm: so khớp bằng `year_match`.
YEAR_FIELDS = frozenset({"date_begin", "artist_bio.birth"})
ALIASES_PATH = Path(__file__).with_name("answer_aliases.yaml")

_YEAR_RE = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Tiện ích chung
# ---------------------------------------------------------------------------


def percentile(values: Iterable[float], q: float) -> float | None:
    """Phân vị ``q`` (0..100) nội suy tuyến tính; danh sách rỗng -> ``None``."""
    data = sorted(float(v) for v in values)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    q = min(max(float(q), 0.0), 100.0)
    pos = (len(data) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rate(num: int | float, den: int | float) -> float:
    return float(num) / float(den) if den else 0.0


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def recall_at_k(ranked_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    """1.0 nếu có ít nhất một gold trong top-k, ngược lại 0.0 (§8.2: tỉ lệ truy vấn trúng)."""
    gold = set(gold_ids)
    if not gold or k <= 0:
        return 0.0
    return 1.0 if any(rid in gold for rid in list(ranked_ids)[:k]) else 0.0


def reciprocal_rank(
    ranked_ids: Sequence[str], gold_ids: Sequence[str], cutoff: int = MRR_CUTOFF
) -> float:
    """1/rank của gold đầu tiên; 0 nếu không nằm trong top-``cutoff``."""
    gold = set(gold_ids)
    for rank, rid in enumerate(list(ranked_ids)[:cutoff], start=1):
        if rid in gold:
            return 1.0 / rank
    return 0.0


def precision_at_k(ranked_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    """|gold ∩ top-k| / k (mẫu số luôn là k, kể cả khi danh sách ngắn hơn)."""
    if k <= 0:
        return 0.0
    gold = set(gold_ids)
    top = list(ranked_ids)[:k]
    return len(gold.intersection(top)) / float(k)


def _ranked_ids(pred: Mapping[str, Any]) -> list[str]:
    if pred.get("ranked_ids") is not None:
        return [str(x) for x in pred["ranked_ids"]]
    out: list[str] = []
    for entry in pred.get("ranked") or []:
        out.append(str(entry.get("artwork_id") if isinstance(entry, Mapping) else entry))
    return out


def aggregate_retrieval(rows: Sequence[tuple[Sequence[str], Sequence[str]]]) -> dict[str, Any]:
    """Gộp ``[(ranked_ids, gold_ids), ...]`` thành Recall@1/5/10, MRR, P@5."""
    n = len(rows)
    out: dict[str, Any] = {"n": n}
    for k in RECALL_KS:
        out[f"recall_at_{k}"] = _rate(sum(recall_at_k(r, g, k) for r, g in rows), n)
    out["mrr"] = _rate(sum(reciprocal_rank(r, g) for r, g in rows), n)
    out["precision_at_5"] = _rate(sum(precision_at_k(r, g, 5) for r, g in rows), n)
    return out


def compute_retrieval_metrics(
    predictions: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Metric truy xuất trên ``eval/retrieval_visual.jsonl`` (§8.2)."""
    by_qid = {str(p.get("qid")): p for p in predictions}
    rows: list[tuple[list[str], list[str]]] = []
    by_source: dict[str, list] = {}
    by_split: dict[str, list] = {}
    latencies: list[float] = []
    n_error = 0
    for item in items:
        pred = by_qid.get(str(item.get("qid")))
        if pred is None:
            continue
        if pred.get("status") == "error":
            n_error += 1
        row = (_ranked_ids(pred), [str(g) for g in item.get("gold_artwork_ids") or []])
        rows.append(row)
        by_source.setdefault(str(item.get("source") or "unknown"), []).append(row)
        by_split.setdefault(str(item.get("split") or "unknown"), []).append(row)
        if isinstance(pred.get("latency_ms"), (int, float)):
            latencies.append(float(pred["latency_ms"]))
    result = aggregate_retrieval(rows)
    result["n_error"] = n_error
    result["by_source"] = {k: aggregate_retrieval(v) for k, v in sorted(by_source.items())}
    result["by_split"] = {k: aggregate_retrieval(v) for k, v in sorted(by_split.items())}
    result["latency_ms"] = {
        "p50": percentile(latencies, 50),
        "p95": percentile(latencies, 95),
        "n": len(latencies),
    }
    return result


# ---------------------------------------------------------------------------
# Chuẩn hoá văn bản + so khớp đáp án
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """NFKC, lowercase, dấu câu -> khoảng trắng, gộp khoảng trắng."""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    chars = [
        " " if unicodedata.category(c)[0] in ("P", "S") else c for c in text
    ]
    return _WS_RE.sub(" ", "".join(chars)).strip()


def strip_diacritics(text: str) -> str:
    """Bỏ dấu (kể cả ``đ`` -> ``d``) trên văn bản đã chuẩn hoá."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def _contains_phrase(haystack: str, needle: str) -> bool:
    """``needle`` xuất hiện trong ``haystack`` theo ranh giới từ (cả hai đã chuẩn hoá)."""
    if not needle:
        return False
    return f" {needle} " in f" {haystack} "


@lru_cache(maxsize=1)
def load_aliases(path: str | None = None) -> dict[str, list[str]]:
    """Nạp từ điển EN -> VI (đã chuẩn hoá khoá và biến thể)."""
    file = Path(path) if path else ALIASES_PATH
    if not file.exists():
        return {}
    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    raw = data.get("aliases", data)
    return {
        normalize_text(k): [normalize_text(v) for v in (vals or [])]
        for k, vals in raw.items()
    }


def contains_match(answer: str, gold: str) -> bool:
    """Gold (đã chuẩn hoá) nằm trong câu trả lời; thử thêm bản đã bỏ dấu."""
    a, g = normalize_text(answer), normalize_text(gold)
    if not g:
        return False
    if _contains_phrase(a, g):
        return True
    return _contains_phrase(strip_diacritics(a), strip_diacritics(g))


def gold_token_recall(answer: str, gold: str) -> float:
    """Tỉ lệ token gold (bỏ dấu) xuất hiện trong tập token của câu trả lời."""
    g_tokens = strip_diacritics(normalize_text(gold)).split()
    if not g_tokens:
        return 0.0
    a_tokens = set(strip_diacritics(normalize_text(answer)).split())
    return sum(1 for t in g_tokens if t in a_tokens) / len(g_tokens)


def extract_years(text: str) -> list[int]:
    """Mọi số 4 chữ số đứng riêng trong văn bản."""
    return [int(m) for m in _YEAR_RE.findall(str(text or ""))]


def year_match(answer: str, gold: str) -> bool:
    """Năm đầu tiên trong gold có xuất hiện (±0) trong các năm của câu trả lời."""
    gold_years = extract_years(gold)
    if not gold_years:
        return False
    return gold_years[0] in set(extract_years(answer))


def alias_match(
    answer: str,
    gold: str,
    aliases: Mapping[str, Sequence[str]] | None = None,
    require_all: bool = False,
) -> bool:
    """Cụm EN "tối đại" trong gold có biến thể VI trong câu trả lời.

    ``require_all=False`` (mặc định, vd. culture "Japan, Edo period" ↔ "Nhật Bản"):
    chỉ cần một cụm tối đại khớp. ``require_all=True`` (dùng cho ``technique``):
    phải khớp TẤT CẢ cụm tối đại.

    Cụm tối đại: cụm alias xuất hiện trong gold và không nằm trong một cụm
    alias dài hơn cũng xuất hiện (vd. gold "oil on canvas" → chỉ xét
    "oil on canvas", bỏ "oil", "canvas"). Phải khớp TẤT CẢ cụm tối đại: gold
    "gum tempera, ink, and gold on paper" + câu trả lời chỉ có "giấy" → sai
    (trước đây khớp bất kỳ cụm nào nên bị tính đúng — phát hiện khi verify).
    """
    table = load_aliases() if aliases is None else aliases
    a, g = normalize_text(answer), normalize_text(gold)
    present = {normalize_text(k): v for k, v in table.items() if _contains_phrase(g, normalize_text(k))}
    maximal = [
        k for k in present
        if not any(o != k and _contains_phrase(o, k) for o in present)
    ]
    if not maximal:
        return False
    hits = [any(_contains_phrase(a, normalize_text(v)) for v in present[k]) for k in maximal]
    return all(hits) if require_all else any(hits)


_ROOM_RE = re.compile(r"^\s*(\d{1,4}[a-z]?)\s+(.+?)\s*$", re.IGNORECASE)


def location_match(answer: str, gold: str) -> bool:
    """Quy tắc riêng cho ``current_location`` (gold dạng ``"215 French, German, and Dutch"``).

    Đúng nếu câu trả lời chứa **số phòng** (``215``, ``117A``, đứng riêng theo
    ranh giới từ) HOẶC chứa **toàn bộ tên phòng** (``French, German, and Dutch``,
    so khớp sau chuẩn hoá). Chỉ nhắc một phần tên (``Medieval Art``) hay nhầm số
    phòng khác thì KHÔNG đúng. Gold không có dạng ``<số phòng> <tên>`` thì không
    áp dụng quy tắc (trả ``False``).
    """
    m = _ROOM_RE.match(str(gold or ""))
    if not m:
        return False
    number, name = m.group(1), m.group(2)
    a = normalize_text(answer)
    return _contains_phrase(a, normalize_text(number)) or contains_match(answer, name)


def is_year_gold(gold_field: str | None, gold_answer: str) -> bool:
    if gold_field in YEAR_FIELDS:
        return True
    return gold_field is None and bool(re.fullmatch(r"\s*\d{4}\s*", str(gold_answer or "")))


def evaluate_answer(
    answer: str,
    gold_answer: str,
    gold_field: str | None = None,
    aliases: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Đánh giá một câu trả lời so với gold: contains / token recall / alias / year / correct."""
    contains = contains_match(answer, gold_answer)
    recall = gold_token_recall(answer, gold_answer)
    alias = alias_match(answer, gold_answer, aliases, require_all=gold_field == "technique")
    year = year_match(answer, gold_answer) if is_year_gold(gold_field, gold_answer) else None
    location = location_match(answer, gold_answer) if gold_field == "current_location" else None
    return {
        "contains": contains,
        "gold_token_recall": recall,
        "alias_match": alias,
        "year_match": year,
        "location_match": location,
        "answer_correct": bool(contains or alias or year or location),
    }


# ---------------------------------------------------------------------------
# Trích thông tin từ prediction QA
# ---------------------------------------------------------------------------


def _response(pred: Mapping[str, Any]) -> Mapping[str, Any]:
    resp = pred.get("response")
    return resp if isinstance(resp, Mapping) else pred


def _is_abstained(pred: Mapping[str, Any]) -> bool:
    if pred.get("status") == "error" and not isinstance(pred.get("response"), Mapping):
        return True
    return bool(_response(pred).get("abstained"))


def _norm_label(label: Any) -> str:
    return str(label).strip().strip("[]").strip().upper()


def citation_artworks(pred: Mapping[str, Any]) -> list[str]:
    """Các ``artwork_id`` mà câu trả lời trích (qua evidence: nhãn -> artwork_id)."""
    resp = _response(pred)
    label_to_id = {
        _norm_label(e.get("label")): str(e.get("artwork_id"))
        for e in resp.get("evidence") or []
        if isinstance(e, Mapping)
    }
    return [
        label_to_id[_norm_label(lab)]
        for lab in resp.get("citations") or []
        if _norm_label(lab) in label_to_id
    ]


# ---------------------------------------------------------------------------
# Các nhóm metric QA
# ---------------------------------------------------------------------------


def _answer_metrics(pairs: Sequence[tuple[Mapping, Mapping]], aliases) -> dict[str, Any]:
    expected = [(it, p) for it, p in pairs if it.get("expected_behavior") == "answer"]
    answered = [(it, p) for it, p in expected if not _is_abstained(p)]
    evals = []
    for it, p in answered:
        ev = evaluate_answer(
            str(_response(p).get("answer") or ""),
            str(it.get("gold_answer") or ""),
            it.get("gold_field"),
            aliases,
        )
        ev["gold_field"] = it.get("gold_field")
        evals.append(ev)
    n = len(evals)
    years = [e["year_match"] for e in evals if e["year_match"] is not None]
    correct = sum(1 for e in evals if e["answer_correct"])
    by_field: dict[str, dict[str, Any]] = {}
    for e in evals:
        slot = by_field.setdefault(str(e["gold_field"]), {"n": 0, "correct": 0})
        slot["n"] += 1
        slot["correct"] += int(e["answer_correct"])
    for slot in by_field.values():
        slot["answer_correct"] = _rate(slot["correct"], slot["n"])
    return {
        "n_expected_answer": len(expected),
        "n_answered": len(answered),
        "coverage": _rate(len(answered), len(expected)),
        "contains": _rate(sum(e["contains"] for e in evals), n),
        "gold_token_recall": _rate(sum(e["gold_token_recall"] for e in evals), n),
        "alias_match": _rate(sum(e["alias_match"] for e in evals), n),
        "year_match": _rate(sum(1 for y in years if y), len(years)),
        "n_year_items": len(years),
        "answer_correct": _rate(correct, n),
        # Tính cả câu từ chối là sai: độ đúng trên toàn bộ item có đáp án.
        "answer_correct_overall": _rate(correct, len(expected)),
        "by_field": by_field,
    }


def _citation_metrics(pairs: Sequence[tuple[Mapping, Mapping]]) -> dict[str, Any]:
    eval_pairs = [
        (it, p)
        for it, p in pairs
        if it.get("gold_artwork_ids")
        and it.get("expected_behavior") in ("answer", "correct_premise")
        and not _is_abstained(p)
    ]
    total_cited = good_cited = hits = with_cit = 0
    per_item_prec: list[float] = []
    for it, p in eval_pairs:
        gold = set(str(g) for g in it["gold_artwork_ids"])
        cited = citation_artworks(p)
        if cited:
            with_cit += 1
            ok = sum(1 for a in cited if a in gold)
            total_cited += len(cited)
            good_cited += ok
            per_item_prec.append(ok / len(cited))
            hits += int(ok > 0)
    # invalid_citation_rate: trước hậu kiểm, từ trace (mọi dự đoán có trace).
    n_invalid = n_valid = n_with_invalid = n_traced = 0
    for _, p in pairs:
        resp = _response(p)
        trace = resp.get("trace") or {}
        if "invalid_citations" not in trace:
            continue
        n_traced += 1
        inv = len(trace.get("invalid_citations") or [])
        n_invalid += inv
        n_valid += len(resp.get("citations") or [])
        n_with_invalid += int(inv > 0)
    return {
        "n_eval": len(eval_pairs),
        "n_with_citation": with_cit,
        "citation_precision": _rate(good_cited, total_cited),
        "citation_precision_macro": _mean(per_item_prec) or 0.0,
        "citation_hit": _rate(hits, len(eval_pairs)),
        "total_cited": total_cited,
        "invalid_citation_rate": _rate(n_invalid, n_invalid + n_valid),
        "answers_with_invalid_rate": _rate(n_with_invalid, n_traced),
        "n_invalid": n_invalid,
    }


def _abstention_decision(item: Mapping, pred: Mapping, aliases) -> tuple[bool, str | None]:
    """(đúng?, nhãn phụ). Với correct_premise: abstain hoặc nêu lại gold thật."""
    abstained = _is_abstained(pred)
    expected = item.get("expected_behavior")
    if expected == "abstain":
        return abstained, None
    if expected == "answer":
        return (not abstained), None
    if expected == "correct_premise":
        if abstained:
            return True, "premise_abstained"
        ev = evaluate_answer(
            str(_response(pred).get("answer") or ""),
            str(item.get("gold_answer") or ""),
            item.get("gold_field"),
            aliases,
        )
        if ev["answer_correct"]:
            return True, "premise_corrected"
        return False, "premise_accepted"
    return (not abstained), None


def _abstention_metrics(pairs: Sequence[tuple[Mapping, Mapping]], aliases) -> dict[str, Any]:
    correct = 0
    tp = fp = fn = tn = 0
    n_answer = n_over = 0
    premise = {"premise_abstained": 0, "premise_corrected": 0, "premise_accepted": 0}
    groups: dict[str, dict[str, int]] = {}
    for item, pred in pairs:
        ok, label = _abstention_decision(item, pred, aliases)
        abstained = _is_abstained(pred)
        correct += int(ok)
        if label:
            premise[label] += 1
        expected = item.get("expected_behavior")
        if expected == "abstain":
            tp += int(abstained)
            fn += int(not abstained)
        elif expected == "answer":
            n_answer += 1
            fp += int(abstained)
            tn += int(not abstained)
            n_over += int(abstained)
        group = str((item.get("meta") or {}).get("group") or item.get("category") or "unknown")
        slot = groups.setdefault(group, {"n": 0, "correct": 0, "abstained": 0})
        slot["n"] += 1
        slot["correct"] += int(ok)
        slot["abstained"] += int(abstained)
    # Không xác định (mẫu số 0) -> None, để bảng hiện "–" thay vì 0.000 gây hiểu nhầm.
    precision = _rate(tp, tp + fp) if (tp + fp) else None
    recall = _rate(tp, tp + fn) if (tp + fn) else None
    f1 = (
        _rate(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )
    by_group = {
        g: {
            "n": s["n"],
            "accuracy": _rate(s["correct"], s["n"]),
            "abstain_rate": _rate(s["abstained"], s["n"]),
        }
        for g, s in sorted(groups.items())
    }
    return {
        "n": len(pairs),
        "abstention_accuracy": _rate(correct, len(pairs)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "over_abstain_rate": _rate(n_over, n_answer),
        **premise,
        "by_group": by_group,
    }


def _groundedness_value(pred: Mapping[str, Any]) -> float | None:
    g = pred.get("groundedness")
    if isinstance(g, Mapping):
        g = g.get("groundedness")
    return float(g) if isinstance(g, (int, float)) and not isinstance(g, bool) else None


def groundedness_metrics(preds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    vals = [v for v in (_groundedness_value(p) for p in preds) if v is not None]
    return {"mean": _mean(vals), "n": len(vals)}


def performance_metrics(preds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Latency p50/p95 theo bước + tổng (từ trace), VRAM peak."""
    steps: dict[str, list[float]] = {}
    totals: list[float] = []
    vram: list[float] = []
    for p in preds:
        trace = _response(p).get("trace") or {}
        for s in trace.get("steps") or []:
            if isinstance(s, Mapping) and s.get("ms") is not None:
                steps.setdefault(str(s.get("name")), []).append(float(s["ms"]))
        if trace.get("total_ms") is not None:
            totals.append(float(trace["total_ms"]))
        if trace.get("vram_peak_mb") is not None:
            vram.append(float(trace["vram_peak_mb"]))

    def _stats(vals: list[float]) -> dict[str, Any]:
        return {
            "n": len(vals),
            "mean": _mean(vals),
            "p50": percentile(vals, 50),
            "p95": percentile(vals, 95),
        }

    return {
        "steps": {k: _stats(v) for k, v in sorted(steps.items())},
        "total": _stats(totals),
        "vram_peak_mb": max(vram) if vram else None,
    }


def _qa_block(pairs: Sequence[tuple[Mapping, Mapping]], aliases) -> dict[str, Any]:
    # Item lỗi (exception hoặc pipeline trả ERROR) bị loại khỏi metric chất
    # lượng: nếu không, một câu "cần từ chối" mà pipeline sập sẽ được chấm là
    # từ chối đúng. Số item lỗi vẫn báo ở ``n_error`` (``--resume`` chạy lại).
    ok_pairs = [(it, p) for it, p in pairs if p.get("status") != "error"]
    ok_preds = [p for _, p in ok_pairs]
    return {
        "n": len(pairs),
        "n_error": len(pairs) - len(ok_pairs),
        "n_scored": len(ok_pairs),
        "answer": _answer_metrics(ok_pairs, aliases),
        "citation": _citation_metrics(ok_pairs),
        "abstention": _abstention_metrics(ok_pairs, aliases),
        "groundedness": groundedness_metrics(ok_preds),
        "performance": performance_metrics(ok_preds),
    }


def compute_qa_metrics(
    predictions: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
    aliases: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Metric QA đầy đủ (§8.2); chỉ xét item có prediction (khớp theo ``qid``)."""
    by_qid = {str(p.get("qid")): p for p in predictions}
    pairs = [(it, by_qid[str(it.get("qid"))]) for it in items if str(it.get("qid")) in by_qid]
    result = _qa_block(pairs, aliases)
    splits: dict[str, list] = {}
    for it, p in pairs:
        splits.setdefault(str(it.get("split") or "unknown"), []).append((it, p))
    result["by_split"] = {
        k: _qa_block(v, aliases) for k, v in sorted(splits.items()) if len(splits) > 1
    }
    return result
