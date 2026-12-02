"""Test cho T6.1: sinh bộ câu hỏi có đáp án (SYSTEM_DESIGN §8.1 B).

Các test ở đây KHÔNG cần GPU/model: dùng dữ liệu KB giả lập (dict) để kiểm
tra logic thuần, và một test CLI chạy thật với KB thật (bỏ qua nếu KB chưa
được build).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from artrag.config import REPO_ROOT, load_config, paths
from artrag.eval.build_questions import (
    CATEGORY,
    DEFAULT_COUNT_PER_SUBTYPE,
    DEFAULT_DEV_RATIO,
    EXPECTED_BEHAVIOR,
    GOLD_FIELDS,
    ITEM_KEYS,
    SUBTYPES,
    TEMPLATES,
    assign_splits,
    build_question_item,
    eligible_rows,
    generate_answerable_questions,
    unique_title_rows,
    validate_question_types,
    validate_title_hints,
)
from artrag.pipeline.query import classify_qtype, extract_quoted_title
from artrag.utils.io import read_jsonl

# ---------------------------------------------------------------------------
# Dữ liệu giả
# ---------------------------------------------------------------------------


def _row(
    artwork_id: str,
    title: str,
    artist_name: str = "Vincent van Gogh",
    artist_id: str = "cma-artist-1",
    date_begin: int = 1889,
    technique: str = "oil on canvas",
    current_location: str | None = "214 European Painting",
    prev_owner: str | None = "Collection Durand",
    culture: str = "French",
    artist_birth: float = 1853.0,
) -> dict:
    return {
        "artwork_id": artwork_id,
        "title": title,
        "artist_name": artist_name,
        "artist_id": artist_id,
        "date_begin": date_begin,
        "technique": technique,
        "current_location": current_location,
        "prev_owner": prev_owner,
        "culture": culture,
        "artist_birth": artist_birth,
    }


@pytest.fixture()
def kb_rows() -> list[dict]:
    """KB giả: 10 tác phẩm tiêu đề duy nhất + 2 tác phẩm trùng tiêu đề."""
    rows = [_row(f"cma-{i:03d}", f"Tranh Số {i}") for i in range(10)]
    # tiêu đề trùng -> phải bị loại khỏi mọi subtype
    rows.append(_row("cma-dup1", "Landscape"))
    rows.append(_row("cma-dup2", "Landscape"))
    # thiếu current_location / prev_owner -> loại ở subtype tương ứng
    rows.append(
        _row("cma-noloc", "Không có phòng", current_location=None)
    )
    rows.append(
        _row("cma-noowner", "Không có chủ sở hữu", prev_owner=None)
    )
    return rows


@pytest.fixture()
def artist_rows() -> list[dict]:
    return [
        {"artist_id": "cma-artist-1", "name": "Vincent van Gogh", "birth": 1853.0},
    ]


# ---------------------------------------------------------------------------
# Template + phân loại QType
# ---------------------------------------------------------------------------
def test_every_subtype_has_template_and_gold_field():
    assert set(SUBTYPES) == set(TEMPLATES) == set(GOLD_FIELDS)
    assert len(SUBTYPES) == 7


def test_templates_classify_to_their_own_subtype():
    """Mỗi template phải khiến bộ phân loại của hệ thống trả đúng subtype."""
    for subtype in SUBTYPES:
        question = TEMPLATES[subtype].format(title="Một Bức Tranh")
        assert classify_qtype(question) == subtype, (
            f"template {subtype} bị phân loại thành "
            f"{classify_qtype(question)!r}"
        )


def test_validate_question_types_detects_broken_template():
    items = [
        {
            "qid": "ans-0001",
            "subtype": "DATE",
            "question_vi": 'Bức tranh "X" do ai vẽ?',
        }
    ]
    errors = validate_question_types(items)
    assert len(errors) == 1
    assert "DATE" in errors[0]


def test_title_hint_round_trip():
    items = [
        {
            "qid": "ans-0001",
            "question_vi": TEMPLATES["ARTIST"].format(title="Adeline Ravoux"),
            "meta": {"title": "Adeline Ravoux"},
        }
    ]
    assert validate_title_hints(items) == []


def test_title_hint_mismatch_is_reported():
    items = [
        {
            "qid": "ans-0001",
            "question_vi": TEMPLATES["ARTIST"].format(title="Khác"),
            "meta": {"title": "Adeline Ravoux"},
        }
    ]
    assert validate_title_hints(items)


# ---------------------------------------------------------------------------
# Lọc dữ liệu
# ---------------------------------------------------------------------------
def test_unique_title_rows_drops_duplicate_titles(kb_rows):
    kept = unique_title_rows(kb_rows)
    ids = {row["artwork_id"] for row in kept}
    assert "cma-dup1" not in ids
    assert "cma-dup2" not in ids
    assert "cma-000" in ids


def test_unique_title_rows_drops_quotes_and_long_titles(kb_rows):
    rows = kb_rows + [
        _row("cma-quote", 'Tranh "đặc biệt"'),
        _row("cma-long", "A" * 150),
    ]
    kept = unique_title_rows(rows)
    ids = {row["artwork_id"] for row in kept}
    assert "cma-quote" not in ids
    assert "cma-long" not in ids


def test_eligible_rows_requires_the_field_for_that_subtype(kb_rows, artist_rows):
    from artrag.eval.build_questions import _birth_by_artist

    births = _birth_by_artist(artist_rows)
    location = eligible_rows("LOCATION", kb_rows, births)
    assert "cma-noloc" not in {row["artwork_id"] for row in location}

    provenance = eligible_rows("PROVENANCE", kb_rows, births)
    assert "cma-noowner" not in {row["artwork_id"] for row in provenance}


# ---------------------------------------------------------------------------
# Item + schema
# ---------------------------------------------------------------------------
def test_build_question_item_has_all_required_keys(kb_rows, artist_rows):
    from artrag.eval.build_questions import _birth_by_artist

    births = _birth_by_artist(artist_rows)
    item = build_question_item(
        kb_rows[0], "ARTIST", births, qid="ans-0001", split="dev"
    )
    assert item is not None
    assert set(item.keys()) == set(ITEM_KEYS)
    assert item["category"] == CATEGORY == "answerable"
    assert item["expected_behavior"] == EXPECTED_BEHAVIOR == "answer"
    assert item["split"] == "dev"
    assert item["gold_field"] == "artist_name"
    assert item["gold_artwork_ids"] == ["cma-000"]
    assert item["gold_answer"] == "Vincent van Gogh"


def test_build_question_item_returns_none_when_gold_missing(kb_rows):
    row = _row("cma-x", "Không có gì", artist_name="")
    assert build_question_item(row, "ARTIST", {}, qid="ans-0001") is None


def test_build_question_item_rejects_unknown_subtype(kb_rows):
    with pytest.raises(ValueError):
        build_question_item(kb_rows[0], "KHONG_CO", {}, qid="ans-0001")


def test_gold_answer_matches_kb_verbatim(kb_rows, artist_rows):
    """gold_answer phải là giá trị nguyên văn trong KB."""
    from artrag.eval.build_questions import _birth_by_artist

    births = _birth_by_artist(artist_rows)
    for subtype, field in GOLD_FIELDS.items():
        row = kb_rows[0]
        item = build_question_item(row, subtype, births, qid=f"ans-{subtype}")
        assert item is not None, subtype
        gold = item["gold_answer"]
        assert gold
        if field == "artist_bio.birth":
            assert gold == "1853"
        else:
            assert gold == str(row[field])


# ---------------------------------------------------------------------------
# Sinh + chia split
# ---------------------------------------------------------------------------
def test_generate_produces_all_subtypes(kb_rows, artist_rows):
    items = generate_answerable_questions(
        kb_rows, artist_rows, seed=42, count_per_subtype=3
    )
    found = {item["subtype"] for item in items}
    assert found == set(SUBTYPES)
    assert len(items) == 7 * 3


def test_generate_is_deterministic_for_same_seed(kb_rows, artist_rows):
    a = generate_answerable_questions(kb_rows, artist_rows, seed=42, count_per_subtype=3)
    b = generate_answerable_questions(kb_rows, artist_rows, seed=42, count_per_subtype=3)
    assert a == b


def test_generate_changes_with_seed(kb_rows, artist_rows):
    a = generate_answerable_questions(kb_rows, artist_rows, seed=42, count_per_subtype=3)
    b = generate_answerable_questions(kb_rows, artist_rows, seed=7, count_per_subtype=3)
    assert a != b


def test_generate_deduplicates_titles(kb_rows, artist_rows):
    """Tiêu đề trùng bị loại; trong mỗi subtype mỗi tác phẩm chỉ xuất hiện 1 lần."""
    items = generate_answerable_questions(
        kb_rows, artist_rows, seed=42, count_per_subtype=DEFAULT_COUNT_PER_SUBTYPE
    )
    titles = [item["meta"]["title"] for item in items]
    assert "Landscape" not in titles
    # cùng một tác phẩm có thể hỏi ở nhiều subtype (khác câu hỏi) -> chỉ
    # đòi mỗi câu hỏi là duy nhất.
    questions = [item["question_vi"] for item in items]
    assert len(questions) == len(set(questions))
    by_subtype: dict[str, list[str]] = {}
    for item in items:
        by_subtype.setdefault(item["subtype"], []).append(item["meta"]["title"])
    for subtype, group in by_subtype.items():
        assert len(group) == len(set(group)), subtype


def test_generate_items_pass_classification_and_title_checks(kb_rows, artist_rows):
    items = generate_answerable_questions(
        kb_rows, artist_rows, seed=42, count_per_subtype=3
    )
    assert validate_question_types(items) == []
    assert validate_title_hints(items) == []


def test_split_ratio_is_30_70(kb_rows, artist_rows):
    items = generate_answerable_questions(
        kb_rows, artist_rows, seed=42, count_per_subtype=4, dev_ratio=DEFAULT_DEV_RATIO
    )
    dev = sum(1 for item in items if item["split"] == "dev")
    test = sum(1 for item in items if item["split"] == "test")
    assert dev + test == len(items)
    assert dev == round(len(items) * DEFAULT_DEV_RATIO)
    assert test == len(items) - dev


def test_split_is_stratified_by_subtype(kb_rows, artist_rows):
    """Mỗi subtype phải có cả dev và test (nếu đủ câu)."""
    items = generate_answerable_questions(
        kb_rows, artist_rows, seed=42, count_per_subtype=4, dev_ratio=DEFAULT_DEV_RATIO
    )
    by_subtype: dict[str, set[str]] = {}
    for item in items:
        by_subtype.setdefault(item["subtype"], set()).add(item["split"])
    for subtype, splits in by_subtype.items():
        assert splits == {"dev", "test"}, subtype


def test_assign_splits_is_deterministic():
    items = [
        {"qid": f"ans-{i:04d}", "subtype": "DATE"} for i in range(20)
    ]
    a = assign_splits(items, dev_ratio=0.3, seed=42)
    b = assign_splits(items, dev_ratio=0.3, seed=42)
    assert [x["split"] for x in a] == [x["split"] for x in b]
    assert sum(1 for x in a if x["split"] == "dev") == 6


def test_assign_splits_does_not_mutate_input():
    items = [{"qid": "a", "subtype": "DATE"}]
    assign_splits(items, dev_ratio=0.3, seed=42)
    assert "split" not in items[0]


def test_assign_splits_rejects_invalid_ratio():
    with pytest.raises(ValueError):
        assign_splits([{"qid": "a", "subtype": "DATE"}], dev_ratio=1.5)


# ---------------------------------------------------------------------------
# Regression cho các mutant đã bị phát hiện (verify lớp 2, T6.1)
# ---------------------------------------------------------------------------
def test_dev_target_uses_rounding_not_floor():
    """Số câu dev phải làm tròn (round), không phải floor (int).

    5 câu * 0.3 = 1.5 -> round = 2, floor = 1.
    """
    items = [{"qid": f"ans-{i:04d}", "subtype": "DATE"} for i in range(5)]
    out = assign_splits(items, dev_ratio=0.3, seed=42)
    assert sum(1 for x in out if x["split"] == "dev") == 2


def test_dev_target_rounds_up_at_half():
    items = [{"qid": f"ans-{i:04d}", "subtype": "DATE"} for i in range(15)]
    out = assign_splits(items, dev_ratio=0.3, seed=42)
    # 15 * 0.3 = 4.5 -> round = 4 (banker's rounding của Python: 4.5 -> 4)
    assert sum(1 for x in out if x["split"] == "dev") == round(15 * 0.3)


def test_split_is_not_merely_the_first_n_in_qid_order(kb_rows, artist_rows):
    """Dev KHÔNG được chỉ là N câu đầu theo thứ tự qid (phải xáo trộn có seed)."""
    items = generate_answerable_questions(
        kb_rows, artist_rows, seed=42, count_per_subtype=4, dev_ratio=DEFAULT_DEV_RATIO
    )
    dev_qids = [item["qid"] for item in items if item["split"] == "dev"]
    first_n = [item["qid"] for item in items[: len(dev_qids)]]
    assert dev_qids != first_n


def test_dev_set_differs_between_seeds_for_same_pool(kb_rows, artist_rows):
    """Hai seed khác phải cho tập dev khác (nếu seed không ảnh hưởng gì)."""
    a = generate_answerable_questions(kb_rows, artist_rows, seed=42, count_per_subtype=4)
    b = generate_answerable_questions(kb_rows, artist_rows, seed=7, count_per_subtype=4)
    dev_a = {item["qid"] for item in a if item["split"] == "dev"}
    dev_b = {item["qid"] for item in b if item["split"] == "dev"}
    assert dev_a != dev_b


def test_qid_format_is_sequential_and_unique(kb_rows, artist_rows):
    items = generate_answerable_questions(
        kb_rows, artist_rows, seed=42, count_per_subtype=3
    )
    qids = [item["qid"] for item in items]
    assert len(qids) == len(set(qids))
    assert qids == [f"ans-{i:04d}" for i in range(1, len(qids) + 1)]


def test_qid_is_stable_when_seed_changes(kb_rows, artist_rows):
    """qid gán theo thứ tự ổn định (không theo seed) -> qid không đổi khi đổi seed."""
    a = generate_answerable_questions(kb_rows, artist_rows, seed=42, count_per_subtype=3)
    b = generate_answerable_questions(kb_rows, artist_rows, seed=7, count_per_subtype=3)
    assert [x["qid"] for x in a] == [x["qid"] for x in b]


def test_qid_never_contains_subtype_name(kb_rows, artist_rows):
    items = generate_answerable_questions(
        kb_rows, artist_rows, seed=42, count_per_subtype=3
    )
    for item in items:
        assert item["subtype"] not in item["qid"]


def test_cli_fails_when_template_classifies_wrong(monkeypatch, tmp_path):
    """CLI phải báo lỗi (exit != 0) khi template phân loại sai subtype."""
    from artrag.eval import build_questions as bq

    def _bad(*_args, **_kwargs):
        return [
            {
                "qid": "ans-0001",
                "split": "test",
                "category": "answerable",
                "subtype": "DATE",
                "question_vi": 'Bức tranh "X" do ai vẽ?',
                "gold_artwork_ids": ["cma-1"],
                "gold_answer": "1760",
                "gold_field": "date_begin",
                "expected_behavior": "answer",
                "meta": {"title": "X"},
            }
        ]

    monkeypatch.setattr(bq, "generate_answerable_questions", _bad)
    monkeypatch.setattr(bq, "load_kb_rows", lambda cfg=None: ([], []))
    out = tmp_path / "qa.jsonl"
    assert bq.main(["--out", str(out)]) != 0
    assert not out.exists()


def test_cli_fails_when_title_hint_wrong(monkeypatch, tmp_path):
    """CLI phải báo lỗi (exit != 0) khi tiêu đề trong câu hỏi sai với meta."""
    from artrag.eval import build_questions as bq

    def _bad(*_args, **_kwargs):
        return [
            {
                "qid": "ans-0001",
                "split": "test",
                "category": "answerable",
                "subtype": "ARTIST",
                "question_vi": 'Bức tranh "Khac" do ai vẽ?',
                "gold_artwork_ids": ["cma-1"],
                "gold_answer": "Van Gogh",
                "gold_field": "artist_name",
                "expected_behavior": "answer",
                "meta": {"title": "Dung"},
            }
        ]

    monkeypatch.setattr(bq, "generate_answerable_questions", _bad)
    monkeypatch.setattr(bq, "load_kb_rows", lambda cfg=None: ([], []))
    out = tmp_path / "qa.jsonl"
    assert bq.main(["--out", str(out)]) != 0
    assert not out.exists()


def test_generate_rejects_non_positive_count(kb_rows):
    with pytest.raises(ValueError):
        generate_answerable_questions(kb_rows, [], count_per_subtype=0)


# ---------------------------------------------------------------------------
# Config / paths
# ---------------------------------------------------------------------------
def test_config_has_eval_block():
    cfg = load_config()
    assert cfg["eval"]["seed"] == 42
    assert cfg["eval"]["count_per_subtype"] == DEFAULT_COUNT_PER_SUBTYPE
    assert cfg["eval"]["dev_ratio"] == DEFAULT_DEV_RATIO
    assert cfg["paths"]["eval_dir"] == "./eval"


def test_paths_exposes_eval_dir():
    cfg = load_config()
    p = paths(cfg)
    assert p.eval.name == "eval"
    assert p.eval.parent == REPO_ROOT


def test_paths_eval_dir_can_be_overridden():
    cfg = load_config(overrides=["paths.eval_dir=./custom_eval"])
    assert paths(cfg).eval.name == "custom_eval"


# ---------------------------------------------------------------------------
# CLI (KB thật)
# ---------------------------------------------------------------------------
def _kb_available() -> bool:
    return (paths(load_config()).kb / "artworks.parquet").exists()


@pytest.mark.skipif(not _kb_available(), reason="KB chưa được build")
def test_cli_writes_jsonl_with_valid_schema(tmp_path):
    out = tmp_path / "qa.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "artrag.eval.build_questions",
            "--only",
            "answerable",
            "--seed",
            "42",
            "--out",
            str(out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(out)
    assert rows
    for row in rows:
        assert set(row.keys()) == set(ITEM_KEYS)
        assert row["category"] == "answerable"
        assert row["expected_behavior"] == "answer"
        assert row["split"] in {"dev", "test"}
        assert row["gold_artwork_ids"]
        assert row["gold_answer"]
        json.dumps(row, ensure_ascii=False)


@pytest.mark.skipif(not _kb_available(), reason="KB chưa được build")
def test_cli_output_matches_library_output(tmp_path):
    from artrag.eval.build_questions import load_kb_rows

    out = tmp_path / "qa.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "artrag.eval.build_questions",
            "--only",
            "answerable",
            "--seed",
            "42",
            "--out",
            str(out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(out)

    cfg = load_config()
    artworks, artists = load_kb_rows(cfg)
    expected = generate_answerable_questions(artworks, artists, seed=42)
    assert len(rows) == len(expected)
    assert [r["qid"] for r in rows] == [e["qid"] for e in expected]
    assert [r["question_vi"] for r in rows] == [e["question_vi"] for e in expected]


def test_cli_rejects_unknown_only_value():
    result = subprocess.run(
        [sys.executable, "-m", "artrag.eval.build_questions", "--only", "khong_co"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode != 0


def test_committed_qa_file_matches_schema_if_present():
    """Nếu ``eval/qa.jsonl`` đã được commit thì nó phải đúng schema."""
    path = REPO_ROOT / "eval" / "qa.jsonl"
    if not path.exists():
        pytest.skip("eval/qa.jsonl chưa được sinh")
    rows = read_jsonl(path)
    assert rows
    for row in rows:
        assert set(row.keys()) == set(ITEM_KEYS)
        assert row["category"] == "answerable"
        assert row["expected_behavior"] == "answer"
        assert row["split"] in {"dev", "test"}
        assert row["subtype"] in SUBTYPES
        assert row["gold_answer"]
        assert extract_quoted_title(row["question_vi"]) == row["meta"]["title"]
        assert classify_qtype(row["question_vi"]) == row["subtype"]
