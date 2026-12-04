import json
import time

import pandas as pd

from artrag.index import vlm_captions as V


def test_clean_caption_strips_preamble_markdown_and_whitespace():
    raw = "Here is a description:\n**The painting** shows   a river.\nIt has _warm_ colors."
    out = V.clean_caption(raw)
    assert out.startswith("The painting shows a river.") and "*" not in out and "_" not in out and "\n" not in out


def test_clean_caption_truncates_at_sentence_end():
    text = " ".join(["Sentence number %d is here." % i for i in range(60)])
    out = V.clean_caption(text, max_words=50)
    assert len(out.split()) <= 50 and out.endswith(".")


def test_clean_caption_empty():
    assert V.clean_caption(None) == "" and V.clean_caption("   ") == ""


def test_rate_limiter_spaces_calls():
    rl = V.RateLimiter(rpm=600)  # 0.1 s giữa hai lượt
    t = time.monotonic()
    for _ in range(4):
        rl.wait()
    assert time.monotonic() - t >= 0.25


def test_load_cache_skips_bad_and_empty_lines(tmp_path):
    f = tmp_path / "c.jsonl"
    f.write_text(json.dumps({"artwork_id": "a", "caption": "x y"}) + "\nnot json\n" + json.dumps({"artwork_id": "b", "caption": ""}) + "\n", encoding="utf-8")
    assert list(V.load_cache(f)) == ["a"]


def test_build_chunks_appends_one_vlm_chunk_per_artwork(tmp_path):
    kb = tmp_path / "kb"; kb.mkdir()
    pd.DataFrame([{"chunk_id": "a#overview#0", "artwork_id": "a", "artist_id": "x", "field": "overview", "text": "T", "source_url": "u", "n_words": 1, "strategy": "sentence"}]).to_parquet(kb / "chunks.parquet")
    pd.DataFrame([{"artwork_id": "a", "caption": "A boat on a river at dusk with calm water.", "model": "m", "n_words": 9}]).to_parquet(kb / "vlm_captions.parquet")
    pd.DataFrame([{"artwork_id": "a", "artist_id": "x", "source_url": "u"}]).to_parquet(kb / "artworks.parquet")

    class P:  # paths() giả
        pass

    from unittest import mock
    fake = mock.Mock(); fake.kb = kb
    with mock.patch.object(V, "paths", lambda cfg: fake):
        res = V.build_chunks(object())
    out = pd.read_parquet(kb / "chunks_vlm.parquet")
    assert res == {"base_chunks": 1, "vlm_chunks": 1, "total": 2}
    row = out[out.field == "vlm_caption"].iloc[0]
    assert row.chunk_id == "a#vlm_caption#0" and row.text.startswith("Visual description:")
