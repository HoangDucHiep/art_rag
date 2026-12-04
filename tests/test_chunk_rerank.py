from artrag.pipeline.chunk_rerank import blend_chunk_scores


def _hits():
    return [{"chunk_id": f"c{i}", "score": s, "rank": i + 1} for i, s in enumerate([0.9, 0.8, 0.7, 0.6])]


def test_ce_can_promote_lower_dense_hit():
    out = blend_chunk_scores(_hits(), [0.0, 1.0, 0.0, 0.0], weight=0.9)
    assert out[0]["chunk_id"] == "c1" and out[0]["rank"] == 1


def test_weight_zero_keeps_dense_order():
    out = blend_chunk_scores(_hits(), [0.0, 5.0, 1.0, 9.0], weight=0.0)
    assert [h["chunk_id"] for h in out] == ["c0", "c1", "c2", "c3"]


def test_only_scored_prefix_is_kept_and_input_unmutated():
    hits = _hits()
    out = blend_chunk_scores(hits, [1.0, 2.0], weight=0.5)
    assert len(out) == 2 and "score_ce" not in hits[0]
    assert all("score_dense" in h for h in out)


def test_constant_scores_do_not_crash():
    out = blend_chunk_scores(_hits(), [1.0] * 4, weight=0.7)
    assert len(out) == 4 and all(0.0 <= h["score"] <= 1.0 for h in out)


def test_field_penalty_demotes_and_reranks():
    from artrag.pipeline.chunk_rerank import apply_field_penalty

    hits = [
        {"chunk_id": "a", "field": "vlm_caption", "score": 0.60, "rank": 1},
        {"chunk_id": "b", "field": "description", "score": 0.57, "rank": 2},
    ]
    out = apply_field_penalty(hits, {"vlm_caption": 0.05})
    assert [h["chunk_id"] for h in out] == ["b", "a"] and [h["rank"] for h in out] == [1, 2]
    assert hits[0]["score"] == 0.60 and apply_field_penalty(hits, {}) == hits
