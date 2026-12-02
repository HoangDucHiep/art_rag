"""Test cho T6.3: sinh truy vấn thị giác (SYSTEM_DESIGN §8.1 A).

Các test ở đây KHÔNG cần mạng/GPU: backend LLM được giả lập bằng một object
trả về `LLMResult` cố định. Chỉ có một test CLI chạy thật (bỏ qua nếu KB chưa
build).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from artrag.config import REPO_ROOT, load_config, paths
from artrag.eval.build_visual_queries import (
    CACHE_SUBDIR,
    DEFAULT_KNOWN_ITEM_COUNT,
    DEFAULT_SEED,
    DEFAULT_VISUAL_COUNT,
    MAX_DESCRIPTION_WORDS,
    assign_splits,
    build_known_names,
    build_rewrite_prompt,
    build_shorten_prompt,
    build_visual_query_item,
    find_proper_nouns,
    generate_visual_queries,
    parse_rewrite,
    parse_rewrite_payload,
    proper_noun_candidates,
    sample_by_department,
)
from artrag.llm.base import LLMResult
from artrag.utils.io import read_jsonl

# ---------------------------------------------------------------------------
# Dữ liệu giả
# ---------------------------------------------------------------------------

DEPARTMENTS = ["American Painting", "Chinese Art", "Egypt and Ancient Near East"]


def _row(
    artwork_id: str,
    title: str = "A Quiet Scene",
    artist_name: str = "Vincent van Gogh",
    department: str = "American Painting",
    description: str = "A field with trees under a bright sky, painted in thick strokes of oil.",
) -> dict:
    return {
        "artwork_id": artwork_id,
        "title": title,
        "artist_name": artist_name,
        "department": department,
        "description": description,
    }


def _rows(n_per_dept: int = 6) -> list[dict]:
    rows: list[dict] = []
    for dept_index, dept in enumerate(DEPARTMENTS):
        for index in range(n_per_dept):
            rows.append(
                _row(
                    artwork_id=f"cma-{dept_index:02d}{index:03d}",
                    title=f"Scene {dept_index}-{index}",
                    department=dept,
                )
            )
    return rows


class FakeBackend:
    """Backend giả: trả về JSON cố định, đếm số lần gọi.

    ``payloads`` được dùng **theo thứ tự**; khi hết thì lặp lại payload cuối
    cùng (không xoay vòng từ đầu) để test "gọi lần 1 -> A, lần 2 -> B" hoạt
    động đúng ý nghĩa.
    """

    name = "fake"

    def __init__(self, payloads: list[str] | None = None) -> None:
        self.payloads = payloads
        self.calls: list[list[dict]] = []

    def generate(self, messages: list[dict], **gen) -> LLMResult:
        self.calls.append(messages)
        if self.payloads:
            index = min(len(self.calls) - 1, len(self.payloads) - 1)
            text = self.payloads[index]
        else:
            text = json.dumps(
                {
                    "vi": "Một người đàn ông mặc áo trắng đứng giữa vườn, trời xanh.",
                    "en": "A man in a white robe stands in a garden under a blue sky.",
                }
            )
        return LLMResult(text=text, model="fake-model", backend="fake")

    def count_tokens(self, text: str) -> int:
        return len(text) // 4


# ---------------------------------------------------------------------------
# sample_by_department
# ---------------------------------------------------------------------------


def test_sample_by_department_phu_deu_nhom():
    rows = _rows(6)
    picked = sample_by_department(rows, n_total=9, seed=42)
    assert len(picked) == 9
    counts: dict[str, int] = {}
    for row in picked:
        counts[row["department"]] = counts.get(row["department"], 0) + 1
    # Mỗi department có mặt và không bị dồn hết vào một chỗ.
    assert set(counts) == set(DEPARTMENTS)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_sample_by_department_tat_dinh_theo_seed():
    rows = _rows(6)
    first = sample_by_department(rows, n_total=9, seed=42)
    second = sample_by_department(rows, n_total=9, seed=42)
    assert [r["artwork_id"] for r in first] == [r["artwork_id"] for r in second]


def test_sample_by_department_seed_khac_sua_ket_qua():
    rows = _rows(6)
    first = sample_by_department(rows, n_total=9, seed=42)
    other = sample_by_department(rows, n_total=9, seed=7)
    assert [r["artwork_id"] for r in first] != [r["artwork_id"] for r in other]


def test_sample_by_department_khong_trung_id():
    rows = _rows(6)
    picked = sample_by_department(rows, n_total=12, seed=1)
    ids = [r["artwork_id"] for r in picked]
    assert len(ids) == len(set(ids))


def test_sample_by_department_n_total_am_raises():
    with pytest.raises(ValueError):
        sample_by_department(_rows(), n_total=-1)


def test_sample_by_department_n_total_bang_0_tra_rong():
    assert sample_by_department(_rows(), n_total=0) == []


def test_sample_by_department_qua_n_total_khong_loi():
    rows = _rows(2)
    picked = sample_by_department(rows, n_total=1000, seed=3)
    assert len(picked) == len(rows)


# ---------------------------------------------------------------------------
# Phát hiện tên riêng
# ---------------------------------------------------------------------------


def test_proper_noun_candidates_phat_hien_hoa_lien_tiep():
    found = proper_noun_candidates("A portrait of Van Gogh in Paris")
    assert "Van Gogh" in found
    assert "Paris" not in found  # một từ đơn -> không phải cụm chữ hoa liên tiếp


def test_proper_noun_candidates_bo_qua_tu_dau_cau():
    found = proper_noun_candidates("The Wild Hunt is a painting")
    assert found == []


def test_find_proper_nouns_bao_ten_da_biet():
    names = {"Sunflowers", "Claude Monet"}
    violations = find_proper_nouns("Mô tả giống tác phẩm Sunflowers của Claude Monet", names)
    assert "Sunflowers" in violations
    assert "Claude Monet" in violations


def test_find_proper_nouns_khong_bao_nguoi_dung_tu_thuong():
    names = {"Landscape", "Portrait"}
    violations = find_proper_nouns("A wide landscape with a portrait of a woman", names)
    assert violations == []


def test_find_proper_nouns_khong_bao_khi_dung_ngay_dau_cau():
    names = {"Calligraphy"}
    violations = find_proper_nouns("Ink strokes on paper. Calligraphy covers the scroll", names)
    assert violations == []


def test_find_proper_nouns_bao_ten_viet_co_dau():
    names = {"Tranh cảnh"}
    violations = find_proper_nouns("Một bức Tranh cảnh ngoài trời", names)
    assert violations == ["Tranh cảnh"]


def test_find_proper_nouns_ten_viet_thuong_khong_bao():
    names = {"Tranh cảnh"}
    assert find_proper_nouns("Một bức tranh cảnh ngoài trời", names) == []


def test_find_proper_nouns_ten_da_biet_khong_bao_khi_khong_khop():
    names = {"Claude Monet"}
    assert find_proper_nouns("A quiet meadow under blue sky", names) == []


def test_build_known_names_gom_title_va_artist():
    names = build_known_names([_row("cma-1", title="Sunflowers", artist_name="Claude Monet")])
    assert "Sunflowers" in names
    assert "Claude Monet" in names


# ---------------------------------------------------------------------------
# Prompt + parse
# ---------------------------------------------------------------------------


def test_build_rewrite_prompt_co_description_va_yeu_cau_json():
    prompt = build_rewrite_prompt(_row("cma-1"))
    assert isinstance(prompt, list)
    assert len(prompt) == 2
    user = prompt[-1]["content"]
    assert "A field with trees" in user
    assert "vi" in user and "en" in user
    assert "JSON" in user


def test_build_rewrite_prompt_raises_khi_thieu_description():
    with pytest.raises(ValueError):
        build_rewrite_prompt({"artwork_id": "cma-1", "description": ""})


def test_build_shorten_prompt_co_hai_ngon_ngu():
    prompt = build_shorten_prompt("mô tả việt", "english text")
    user = prompt[-1]["content"]
    assert "mô tả việt" in user
    assert "english text" in user


def test_parse_rewrite_doc_json():
    raw = json.dumps({"vi": "Một người đàn ông.", "en": "A man."})
    assert parse_rewrite(raw) == {"vi": "Một người đàn ông.", "en": "A man."}


def test_parse_rewrite_boc_code_fence():
    raw = '```json\n{"vi": "Một người.", "en": "A man."}\n```'
    assert parse_rewrite(raw) is not None


def test_parse_rewrite_tra_none_khong_phai_json():
    assert parse_rewrite("Xin chào, đây không phải JSON") is None


def test_parse_rewrite_tra_none_khi_thieu_ngon_ngu():
    assert parse_rewrite(json.dumps({"vi": "Một người."})) is None


def test_parse_rewrite_tra_none_khi_qua_dai():
    long_vi = " ".join(["từ"] * (MAX_DESCRIPTION_WORDS + 1))
    raw = json.dumps({"vi": long_vi, "en": "short"})
    assert parse_rewrite(raw) is None


def test_parse_rewrite_payload_bo_kiem_do_dai():
    long_vi = " ".join(["từ"] * (MAX_DESCRIPTION_WORDS + 5))
    raw = json.dumps({"vi": long_vi, "en": "short"})
    parsed = parse_rewrite_payload(raw)
    assert parsed is not None
    assert parsed["vi"] == long_vi


# ---------------------------------------------------------------------------
# assign_splits
# ---------------------------------------------------------------------------


def test_assign_splits_phan_tang_theo_source():
    items = [
        build_visual_query_item(f"cma-{i}", "vi", "en", "visual_rewrite") for i in range(10)
    ] + [build_visual_query_item(f"cma-x{i}", "vi", "en", "known_item") for i in range(10)]
    assigned = assign_splits(items, dev_ratio=0.3, seed=42)
    for source in ("visual_rewrite", "known_item"):
        subset = [item for item in assigned if item["source"] == source]
        devs = [item for item in subset if item["split"] == "dev"]
        assert len(devs) == 3
        assert len(subset) - len(devs) == 7


def test_assign_splits_tat_dinh_theo_seed():
    items = [build_visual_query_item(f"cma-{i}", "vi", "en", "visual_rewrite") for i in range(10)]
    first = assign_splits(items, dev_ratio=0.3, seed=42)
    second = assign_splits(items, dev_ratio=0.3, seed=42)
    assert [item["split"] for item in first] == [item["split"] for item in second]


def test_assign_splits_raises_khi_ratio_sai():
    with pytest.raises(ValueError):
        assign_splits([], dev_ratio=1.5)


def test_assign_splits_ratio_0_va_1():
    items = [build_visual_query_item(f"cma-{i}", "vi", "en", "visual_rewrite") for i in range(5)]
    assert all(item["split"] == "test" for item in assign_splits(items, dev_ratio=0.0))
    assert all(item["split"] == "dev" for item in assign_splits(items, dev_ratio=1.0))


# ---------------------------------------------------------------------------
# generate_visual_queries
# ---------------------------------------------------------------------------


def test_generate_visual_queries_tao_item_dung_schema():
    backend = FakeBackend()
    items, skipped = generate_visual_queries(
        _rows(6),
        backend=backend,
        visual_count=9,
        known_item_count=0,
        seed=42,
    )
    assert skipped == []
    assert len(items) == 9
    for item in items:
        assert set(item) == {
            "qid",
            "split",
            "query_vi",
            "query_en",
            "gold_artwork_ids",
            "source",
            "meta",
        }
        assert item["source"] == "visual_rewrite"
        assert len(item["gold_artwork_ids"]) == 1
        assert item["gold_artwork_ids"][0].startswith("cma-")
        assert item["split"] in ("dev", "test")


def test_generate_visual_queries_bo_quan_co_ten_rieng():
    payload = json.dumps(
        {
            "vi": "Bức tranh mô tả Van Gogh đang vẽ.",
            "en": "A painting of Van Gogh painting.",
        }
    )
    backend = FakeBackend([payload])
    items, skipped = generate_visual_queries(
        _rows(6),
        backend=backend,
        visual_count=3,
        known_item_count=0,
        seed=42,
    )
    assert items == []
    assert skipped
    assert all(reason.startswith("proper_noun") for _aid, reason in skipped)


def test_generate_visual_queries_bo_quan_khi_ten_rieng_tho():
    payload = json.dumps(
        {
            "vi": "Bức tranh mô tả Claude Monet đang vẽ.",
            "en": "A painting of Claude Monet painting.",
        }
    )
    backend = FakeBackend([payload])
    items, skipped = generate_visual_queries(
        _rows(6),
        backend=backend,
        visual_count=3,
        known_item_count=0,
        seed=42,
    )
    assert items == []
    assert skipped
    assert all(reason.startswith("proper_noun") for _aid, reason in skipped)


def test_generate_visual_queries_bo_quan_khi_json_hong():
    backend = FakeBackend(["không phải JSON"])
    items, skipped = generate_visual_queries(
        _rows(3),
        backend=backend,
        visual_count=3,
        known_item_count=0,
        seed=42,
    )
    assert items == []
    assert all(reason == "parse_failed" for _aid, reason in skipped)


def test_generate_visual_queries_rut_gon_khi_qua_dai():
    long_text = " ".join(["từ"] * (MAX_DESCRIPTION_WORDS + 10))
    too_long = json.dumps({"vi": long_text, "en": long_text})
    ok = json.dumps({"vi": "Ngắn gọn.", "en": "Short."})
    # 3 department x 1 tác phẩm = 3 tác phẩm, mỗi tác phẩm 2 call:
    # call 1 (viết lại) quá dài -> call 2 (rút gọn) OK.
    backend = FakeBackend([too_long, ok])
    items, skipped = generate_visual_queries(
        _rows(1),
        backend=backend,
        visual_count=3,
        known_item_count=0,
        seed=42,
    )
    assert len(items) == 3
    assert skipped == []
    # Tác phẩm đầu bị quá dài -> có lời gọi rút gọn (prompt "too long").
    assert len(backend.calls) >= 2
    assert "too long" in backend.calls[1][-1]["content"]
    # Các lời gọi sau đó nhận payload ngắn nên không cần rút gọn nữa.
    assert len(backend.calls) == 4


def test_generate_visual_queries_bo_quan_khi_rut_gon_van_qua_dai():
    long_text = " ".join(["từ"] * (MAX_DESCRIPTION_WORDS + 10))
    too_long = json.dumps({"vi": long_text, "en": long_text})
    backend = FakeBackend([too_long])
    items, skipped = generate_visual_queries(
        _rows(1),
        backend=backend,
        visual_count=3,
        known_item_count=0,
        seed=42,
    )
    assert items == []
    assert len(skipped) == 3
    assert all(reason == "too_long" for _aid, reason in skipped)

def test_generate_visual_queries_them_known_item():
    backend = FakeBackend()
    items, _skipped = generate_visual_queries(
        _rows(6),
        backend=backend,
        visual_count=3,
        known_item_count=4,
        seed=42,
    )
    known = [item for item in items if item["source"] == "known_item"]
    assert len(known) == 4
    for item in known:
        assert item["query_en"] == item["meta"]["title"]
        assert item["gold_artwork_ids"]


def test_generate_visual_queries_known_item_dung_tieu_de():
    backend = FakeBackend()
    items, _skipped = generate_visual_queries(
        _rows(6),
        backend=backend,
        visual_count=0,
        known_item_count=3,
        seed=42,
    )
    assert len(items) == 3
    assert all(item["source"] == "known_item" for item in items)


def test_generate_visual_queries_qid_duy_nhat():
    backend = FakeBackend()
    items, _skipped = generate_visual_queries(
        _rows(6),
        backend=backend,
        visual_count=5,
        known_item_count=5,
        seed=42,
    )
    qids = [item["qid"] for item in items]
    assert len(qids) == len(set(qids))


def test_generate_visual_queries_tat_dinh_theo_seed():
    backend = FakeBackend()
    first, _ = generate_visual_queries(
        _rows(6), backend=backend, visual_count=6, known_item_count=3, seed=42
    )
    second, _ = generate_visual_queries(
        _rows(6), backend=backend, visual_count=6, known_item_count=3, seed=42
    )
    assert [i["qid"] for i in first] == [i["qid"] for i in second]
    assert [i["split"] for i in first] == [i["split"] for i in second]


# ---------------------------------------------------------------------------
# Hằng số / cấu hình
# ---------------------------------------------------------------------------


def test_he_so_mac_dinh():
    assert DEFAULT_VISUAL_COUNT == 200
    assert DEFAULT_KNOWN_ITEM_COUNT == 50
    assert DEFAULT_SEED == 42
    assert CACHE_SUBDIR == "eval_visual"


def test_config_co_khoa_eval_visual():
    cfg = load_config(profile="local")
    assert int(cfg.get("eval.visual_count")) == 200
    assert int(cfg.get("eval.known_item_count")) == 50
    assert str(cfg.get("eval.visual_out_file")) == "retrieval_visual.jsonl"


def test_cache_tach_rieng_voi_chat_llm():
    cfg = load_config(profile="local")
    cache_root = paths(cfg).cache
    assert cache_root / CACHE_SUBDIR != cache_root / "llm"


# ---------------------------------------------------------------------------
# CLI (KB thật)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (paths(load_config(profile="local")).kb / "artworks.parquet").exists(),
    reason="Chưa build KB.",
)
def test_cli_giup_hien_tru_van_va_split(tmp_path: Path):
    out = tmp_path / "visual.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "artrag.eval.build_visual_queries",
            "--limit",
            "3",
            "--visual-count",
            "3",
            "--known-item-count",
            "0",
            "--out",
            str(out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        env={**_env_with_api(), "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr
    items = read_jsonl(out)
    assert len(items) == 3
    for item in items:
        assert set(item) == {
            "qid",
            "split",
            "query_vi",
            "query_en",
            "gold_artwork_ids",
            "source",
            "meta",
        }
        assert item["split"] in ("dev", "test")


def _env_with_api() -> dict[str, str]:
    import os

    env = dict(os.environ)
    env.setdefault("ARTRAG_PROFILE", "api")
    return env
