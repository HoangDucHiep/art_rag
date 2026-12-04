"""T9.3 - Xếp hạng lại chunk văn bản bằng cross-encoder (bge-reranker-v2-m3).

Nhánh B (BGE-M3, bi-encoder) lấy `n_text` chunk; cross-encoder đọc cặp
(câu hỏi, chunk) cùng lúc nên phân biệt tốt hơn với câu mô tả nội dung. Chỉ
rerank `top_m` chunk đầu cho rẻ; điểm mới = trộn minmax(điểm dense) và
minmax(điểm cross-encoder). Hàm `blend_chunk_scores` là hàm thuần (test không cần GPU).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def _minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-12:
        return [1.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


def blend_chunk_scores(
    hits: Sequence[Mapping[str, Any]],
    ce_scores: Sequence[float],
    weight: float = 0.7,
) -> list[dict[str, Any]]:
    """Trộn điểm dense với điểm cross-encoder cho `len(ce_scores)` chunk đầu.

    - `hits[:len(ce_scores)]` được chấm lại; các chunk còn lại bị bỏ (đã ngoài top_m).
    - Trả về danh sách mới, sắp giảm theo điểm trộn, `rank` đánh lại từ 1,
      `score` = điểm trộn (thang 0-1), giữ `score_dense` và `score_ce`.
    """
    m = min(len(hits), len(ce_scores))
    weight = max(0.0, min(1.0, float(weight)))
    head = [dict(h) for h in hits[:m]]
    dense = _minmax([float(h.get("score") or 0.0) for h in head])
    ce = _minmax([float(x) for x in ce_scores[:m]])
    for item, d, c, raw in zip(head, dense, ce, ce_scores[:m]):
        item["score_dense"] = float(item.get("score") or 0.0)
        item["score_ce"] = float(raw)
        item["score"] = (1.0 - weight) * d + weight * c
    head.sort(key=lambda h: (-h["score"], int(h.get("rank") or 0)))
    for rank, item in enumerate(head, start=1):
        item["rank"] = rank
    return head


def apply_field_penalty(
    hits: Sequence[Mapping[str, Any]], penalty: Mapping[str, float] | None
) -> list[dict[str, Any]]:
    """Trừ điểm cosine của chunk theo loại (`field`), sắp lại và đánh lại `rank` (T10.3).

    Dùng để hạ trọng số chunk mô tả VLM vốn nghe giống nhau giữa nhiều tranh.
    ``penalty`` rỗng -> trả bản sao không đổi.
    """
    out = [dict(h) for h in hits]
    if not penalty:
        return out
    for item in out:
        cut = float(penalty.get(str(item.get("field") or ""), 0.0) or 0.0)
        if cut:
            item["score_before_penalty"] = float(item.get("score") or 0.0)
            item["score"] = float(item.get("score") or 0.0) - cut
    out.sort(key=lambda h: (-float(h.get("score") or 0.0), int(h.get("rank") or 0)))
    for rank, item in enumerate(out, start=1):
        item["rank"] = rank
    return out


def rerank_chunks(cfg: Any, query: str, hits: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Áp cross-encoder lên `hits` nếu `retrieval.chunk_rerank.enabled`; không thì trả nguyên."""
    conf = cfg.get("retrieval.chunk_rerank", {}) or {}
    if not conf.get("enabled") or not hits:
        return [dict(h) for h in hits]
    from artrag.models import loaders  # noqa: PLC0415,F401 - đăng ký loader
    from artrag.models.inference import cross_encoder_scores  # noqa: PLC0415
    from artrag.registry import create_registry  # noqa: PLC0415

    top_m = int(conf.get("top_m", 30) or 30)
    head = list(hits[:top_m])
    handle = create_registry(cfg).get("reranker")
    scores = cross_encoder_scores(
        handle, query, [str(h.get("text") or "") for h in head],
        batch_size=int(conf.get("batch_size", 8) or 8),
    )
    return blend_chunk_scores(head, scores, weight=float(conf.get("weight", 0.7)))
