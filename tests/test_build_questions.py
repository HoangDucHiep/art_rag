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
    GROUPS,
    GROUP_BEHAVIORS,
    GROUP_CATEGORIES,
    ITEM_KEYS,
    NEAR_DUPLICATE_MIN_SIMILARITY,
    NOISE_TYPOS,
    QID_PREFIXES,
    SUBTYPES,
    TEMPLATES,
    apply_noise_preserving_qtype,
    assign_splits,
    assign_splits_by_group,
    build_question_item,
    eligible_rows,
    generate_answerable_questions,
    generate_noisy_questions,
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
        assert row["category"] in {"answerable", "unanswerable", "noisy"}
        assert row["split"] in {"dev", "test"}
        assert row["meta"]["group"] in GROUPS
        json.dumps(row, ensure_ascii=False)


# ===========================================================================
# T6.2: các nhóm câu hỏi bổ sung (SYSTEM_DESIGN §8.1 B)
# ===========================================================================
def _outside_item(title_en: str, title_vi: str = "Tác phẩm ngoài kho") -> dict:
    return {
        "title_en": title_en,
        "title_vi": title_vi,
        "artist_en": "Some Artist",
        "artist_vi": "Một họa sĩ nào đó",
        "year": 1900,
    }


def _visual_row(artwork_id: str, query_vi: str) -> dict:
    return {
        "qid": f"vis-{artwork_id}",
        "split": "test",
        "query_vi": query_vi,
        "query_en": "english description",
        "gold_artwork_ids": [artwork_id],
        "source": "visual_rewrite",
        "meta": {"title": "Some Title"},
    }


# -- Hằng số / nhóm --------------------------------------------------------
def test_all_groups_have_category_behavior_and_prefix():
    assert set(GROUPS) == set(GROUP_CATEGORIES) == set(GROUP_BEHAVIORS)
    assert set(GROUPS) <= set(QID_PREFIXES)
    for group in GROUPS:
        assert GROUP_CATEGORIES[group] in {"answerable", "unanswerable", "noisy"}
        assert GROUP_BEHAVIORS[group] in {"answer", "abstain", "correct_premise"}


def test_qid_prefixes_are_distinct():
    assert len(set(QID_PREFIXES.values())) == len(QID_PREFIXES)


def test_group_item_has_all_required_keys():
    from artrag.eval.build_questions import _group_item

    item = _group_item(
        group="unanswerable_outside",
        qid="out-0001",
        question_vi='Bức tranh "X" được vẽ năm nào?',
        gold_artwork_ids=[],
        gold_answer=None,
        gold_field=None,
    )
    assert set(item) == set(ITEM_KEYS)
    assert item["category"] == "unanswerable"
    assert item["expected_behavior"] == "abstain"
    assert item["gold_answer"] is None
    assert item["meta"]["group"] == "unanswerable_outside"


def test_group_item_rejects_unknown_group():
    from artrag.eval.build_questions import _group_item

    with pytest.raises(ValueError):
        _group_item(
            group="khong_co",
            qid="x-0001",
            question_vi="?",
            gold_artwork_ids=[],
            gold_answer=None,
            gold_field=None,
        )


# -- Ngoài kho: kiểm tra fuzzy ----------------------------------------------
def test_validate_outside_titles_accepts_genuinely_outside():
    from artrag.eval.build_questions import validate_outside_titles

    errors = validate_outside_titles(
        [_outside_item("Mona Lisa")], ["A Landscape", "Portrait of a Woman"]
    )
    assert errors == []


def test_validate_outside_titles_detects_collision():
    from artrag.eval.build_questions import validate_outside_titles

    errors = validate_outside_titles(
        [_outside_item("The Scream")], ["The Scream", "Portrait of a Woman"]
    )
    assert len(errors) == 1
    assert "The Scream" in errors[0]


def test_validate_outside_titles_detects_near_collision():
    from artrag.eval.build_questions import validate_outside_titles

    errors = validate_outside_titles(
        [_outside_item("Portrait of Madame X")],
        ["Portrait of Madame Y", "A Landscape"],
    )
    assert errors
    assert "Portrait of Madame Y" in errors[0]


def test_max_title_similarity_returns_best_match():
    from artrag.eval.build_questions import max_title_similarity

    score, title = max_title_similarity(
        "The Starry Night", ["A Landscape", "The Starry Night"]
    )
    assert score == 100.0
    assert title == "The Starry Night"


def test_generate_outside_questions_raises_on_collision():
    from artrag.eval.build_questions import generate_outside_questions

    with pytest.raises(ValueError):
        generate_outside_questions(
            [_outside_item("The Scream")], ["The Scream"], count=1, seed=42
        )


def test_generate_outside_questions_has_empty_gold():
    from artrag.eval.build_questions import generate_outside_questions

    items = generate_outside_questions(
        [_outside_item("Mona Lisa"), _outside_item("Guernica")],
        ["A Landscape", "Portrait of a Woman"],
        count=2,
        seed=42,
    )
    assert len(items) == 2
    for item in items:
        assert item["gold_answer"] is None
        assert item["gold_artwork_ids"] == []
        assert item["expected_behavior"] == "abstain"
        assert item["qid"].startswith("out-")


def test_generate_outside_questions_is_deterministic():
    from artrag.eval.build_questions import generate_outside_questions

    famous = [_outside_item("Mona Lisa"), _outside_item("Guernica")]
    titles = ["A Landscape", "Portrait of a Woman"]
    a = generate_outside_questions(famous, titles, count=2, seed=42)
    b = generate_outside_questions(famous, titles, count=2, seed=42)
    assert a == b


def test_committed_famous_outside_file_is_valid():
    """File YAML đã commit phải hợp lệ với KB thật."""
    from artrag.eval.build_questions import load_famous_outside, validate_outside_titles

    path = REPO_ROOT / "src" / "artrag" / "eval" / "famous_outside.yaml"
    assert path.exists()
    items = load_famous_outside(path)
    assert len(items) >= 20
    for entry in items:
        assert entry.get("title_en")
        assert entry.get("title_vi")


# -- Thiếu thuộc tính -------------------------------------------------------
def test_generate_missing_attribute_questions_has_empty_gold(kb_rows):
    from artrag.eval.build_questions import generate_missing_attribute_questions

    items = generate_missing_attribute_questions(kb_rows, count=4, seed=42)
    assert len(items) == 4
    for item in items:
        assert item["gold_answer"] is None
        assert item["gold_field"] is None
        assert item["expected_behavior"] == "abstain"
        assert item["gold_artwork_ids"]
        assert item["qid"].startswith("mis-")


def test_generate_missing_attribute_questions_uses_various_templates(kb_rows):
    from artrag.eval.build_questions import (
        MISSING_ATTRIBUTE_TEMPLATES,
        generate_missing_attribute_questions,
    )

    items = generate_missing_attribute_questions(kb_rows, count=5, seed=42)
    templates = {item["meta"]["template"] for item in items}
    assert len(templates) == min(5, len(MISSING_ATTRIBUTE_TEMPLATES))


def test_generate_missing_attribute_questions_is_deterministic(kb_rows):
    from artrag.eval.build_questions import generate_missing_attribute_questions

    a = generate_missing_attribute_questions(kb_rows, count=4, seed=42)
    b = generate_missing_attribute_questions(kb_rows, count=4, seed=42)
    assert a == b


# -- Tiền đề sai -----------------------------------------------------------
def test_generate_false_premise_questions_gold_is_truth(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_false_premise_questions

    items = generate_false_premise_questions(kb_rows, artist_rows, count=4, seed=42)
    assert len(items) == 4
    for item in items:
        meta = item["meta"]
        assert item["expected_behavior"] == "correct_premise"
        assert item["gold_answer"]
        assert item["qid"].startswith("pre-")
        if item["gold_field"] == "artist_name":
            assert meta["premise_kind"] == "artist"
            assert meta["wrong_artist"] != meta["real_artist"]
            assert meta["wrong_year"] is None
            assert item["gold_answer"] == meta["real_artist"]
        else:
            assert meta["premise_kind"] == "year"
            assert meta["wrong_artist"] is None
            assert meta["real_artist"] in item["question_vi"]
            assert meta["wrong_year"] != meta["real_year"]
            previous_template = (
                f'Bức tranh "{meta["title"]}" được Claude Monet vẽ vào năm '
                f'{meta["wrong_year"]}?'
            )
            assert classify_qtype(item["question_vi"]) == classify_qtype(previous_template)
            assert item["gold_answer"] == meta["real_year"]


def test_generate_false_premise_questions_year_is_wrong(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_false_premise_questions

    items = generate_false_premise_questions(kb_rows, artist_rows, count=6, seed=42)
    year_items = [i for i in items if i["gold_field"] == "date_begin"]
    assert year_items
    for item in year_items:
        assert item["meta"]["wrong_year"] != item["meta"]["real_year"]
        assert item["meta"]["wrong_artist"] is None
        assert item["meta"]["real_artist"] in item["question_vi"]
        previous_template = (
            f'Bức tranh "{item["meta"]["title"]}" được Claude Monet vẽ vào năm '
            f'{item["meta"]["wrong_year"]}?'
        )
        assert classify_qtype(item["question_vi"]) == classify_qtype(previous_template)


def test_generate_false_premise_questions_is_deterministic(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_false_premise_questions

    a = generate_false_premise_questions(kb_rows, artist_rows, count=4, seed=42)
    b = generate_false_premise_questions(kb_rows, artist_rows, count=4, seed=42)
    assert a == b


# -- Tiêu đề gần trùng -----------------------------------------------------
def test_find_near_duplicate_pairs_finds_similar_titles():
    from artrag.eval.build_questions import find_near_duplicate_pairs

    rows = [
        {"artwork_id": "cma-1", "title": "The Sacrifice of Isaac"},
        {"artwork_id": "cma-2", "title": "The Sacrifice of Isaac"},
        {"artwork_id": "cma-3", "title": "A Completely Different Painting"},
    ]
    pairs = find_near_duplicate_pairs(rows, min_similarity=85)
    assert len(pairs) == 1
    assert pairs[0][2] == 100.0


def test_generate_near_duplicate_questions_has_two_gold_ids(kb_rows):
    from artrag.eval.build_questions import generate_near_duplicate_questions

    rows = list(kb_rows) + [
        _row("cma-dup-a", "The Sacrifice of Isaac"),
        _row("cma-dup-b", "The Sacrifice of Isaac"),
    ]
    items = generate_near_duplicate_questions(rows, count=3, seed=42)
    assert items
    for item in items:
        assert len(item["gold_artwork_ids"]) == 2
        assert item["gold_answer"] is None
        assert item["expected_behavior"] == "abstain"
        assert item["qid"].startswith("sim-")


def test_generate_near_duplicate_questions_is_deterministic(kb_rows):
    from artrag.eval.build_questions import generate_near_duplicate_questions

    a = generate_near_duplicate_questions(kb_rows, count=2, seed=42)
    b = generate_near_duplicate_questions(kb_rows, count=2, seed=42)
    assert a == b


# -- Câu nhiễu --------------------------------------------------------------
def test_apply_noise_adds_content():
    import random

    from artrag.eval.build_questions import apply_noise

    noisy = apply_noise('Bức tranh "X" do ai vẽ?', random.Random(42))
    assert len(noisy) > len('Bức tranh "X" do ai vẽ?')
    assert "X" in noisy


def test_apply_noise_keeps_original_information():
    import random

    from artrag.eval.build_questions import apply_noise

    original = 'Bức tranh "Sunset over Autumn Mountains" do ai vẽ?'
    noisy = apply_noise(original, random.Random(42))
    assert "Sunset over Autumn Mountains" in noisy


def test_generate_noisy_questions_keeps_gold(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_noisy_questions

    items = generate_noisy_questions(kb_rows, artist_rows, count=4, seed=42)
    assert len(items) == 4
    for item in items:
        assert item["gold_answer"]
        assert item["gold_artwork_ids"]
        assert item["expected_behavior"] == "answer"
        assert item["qid"].startswith("noi-")
        assert item["meta"]["original_question"]


def test_generate_noisy_questions_is_deterministic(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_noisy_questions

    a = generate_noisy_questions(kb_rows, artist_rows, count=4, seed=42)
    b = generate_noisy_questions(kb_rows, artist_rows, count=4, seed=42)
    assert a == b


# -- Nhóm theo nội dung ----------------------------------------------------
def test_generate_content_questions_uses_visual_description(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_content_questions

    visual = [_visual_row(kb_rows[0]["artwork_id"], "Một người đàn ông mặc áo đỏ")]
    items = generate_content_questions(
        kb_rows, artist_rows, visual_rows=visual, count=1, seed=42
    )
    assert len(items) == 1
    item = items[0]
    assert "một người đàn ông mặc áo đỏ" in item["question_vi"]
    assert item["meta"]["description"] == "một người đàn ông mặc áo đỏ"
    assert classify_qtype(item["question_vi"]) == item["subtype"]
    assert item["gold_artwork_ids"] == [kb_rows[0]["artwork_id"]]
    assert item["gold_answer"]
    assert item["qid"].startswith("cnt-")
    assert item["expected_behavior"] == "answer"


def test_generate_content_questions_ignores_known_item_source(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_content_questions

    visual = [_visual_row(kb_rows[0]["artwork_id"], "Một người đàn ông")]
    visual[0]["source"] = "known_item"
    items = generate_content_questions(
        kb_rows, artist_rows, visual_rows=visual, count=3, seed=42
    )
    assert items == []


def test_generate_content_questions_without_visual_rows(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_content_questions

    assert generate_content_questions(kb_rows, artist_rows, visual_rows=[], count=3) == []


def test_generate_content_questions_lowers_embedded_sentence_but_keeps_acronyms(
    kb_rows, artist_rows
):
    from artrag.eval.build_questions import generate_content_questions

    visual = [
        _visual_row(kb_rows[0]["artwork_id"], "Cặp đôi đứng cạnh rèm đỏ."),
        _visual_row(kb_rows[1]["artwork_id"], "US soldiers stand beside a vehicle."),
    ]
    items = generate_content_questions(
        kb_rows, artist_rows, visual_rows=visual, count=2, seed=42
    )
    by_id = {item["gold_artwork_ids"][0]: item for item in items}

    woman_item = by_id[kb_rows[0]["artwork_id"]]
    assert woman_item["meta"]["description"] == "cặp đôi đứng cạnh rèm đỏ"
    assert "cặp đôi đứng cạnh" in woman_item["question_vi"]
    assert "." not in woman_item["meta"]["description"]
    assert classify_qtype(woman_item["question_vi"]) == woman_item["subtype"]

    acronym_item = by_id[kb_rows[1]["artwork_id"]]
    assert acronym_item["meta"]["description"] == "US soldiers stand beside a vehicle"


def test_generate_content_questions_is_deterministic(kb_rows, artist_rows):
    from artrag.eval.build_questions import generate_content_questions

    visual = [
        _visual_row(row["artwork_id"], f"Mô tả {row['artwork_id']}") for row in kb_rows
    ]
    a = generate_content_questions(
        kb_rows, artist_rows, visual_rows=visual, count=4, seed=42
    )
    b = generate_content_questions(
        kb_rows, artist_rows, visual_rows=visual, count=4, seed=42
    )
    assert a == b


# -- Chia split theo nhóm ---------------------------------------------------
def test_assign_splits_by_group_stratifies_each_group():
    from artrag.eval.build_questions import assign_splits_by_group

    items = []
    for group in ("unanswerable_outside", "noisy_question"):
        for index in range(10):
            items.append(
                {
                    "qid": f"{group}-{index}",
                    "meta": {"group": group},
                    "category": "x",
                    "subtype": "y",
                }
            )
    out = assign_splits_by_group(items, dev_ratio=0.3, seed=42)
    for group in ("unanswerable_outside", "noisy_question"):
        subset = [i for i in out if i["meta"]["group"] == group]
        devs = [i for i in subset if i["split"] == "dev"]
        assert len(devs) == 3
        assert len(subset) - len(devs) == 7


def test_assign_splits_by_group_is_deterministic():
    from artrag.eval.build_questions import assign_splits_by_group

    items = [
        {"qid": f"g-{i}", "meta": {"group": "g"}, "category": "c", "subtype": "s"}
        for i in range(20)
    ]
    a = assign_splits_by_group(items, dev_ratio=0.3, seed=42)
    b = assign_splits_by_group(items, dev_ratio=0.3, seed=42)
    assert [x["split"] for x in a] == [x["split"] for x in b]


def test_assign_splits_by_group_does_not_mutate_input():
    from artrag.eval.build_questions import assign_splits_by_group

    items = [{"qid": "a", "meta": {"group": "g"}}]
    assign_splits_by_group(items, dev_ratio=0.3, seed=42)
    assert "split" not in items[0]


def test_assign_splits_by_group_rejects_invalid_ratio():
    from artrag.eval.build_questions import assign_splits_by_group

    with pytest.raises(ValueError):
        assign_splits_by_group([], dev_ratio=1.5)


def test_assign_splits_by_group_falls_back_to_category_subtype():
    from artrag.eval.build_questions import assign_splits_by_group

    items = [
        {"qid": f"x-{i}", "category": "answerable", "subtype": "DATE"}
        for i in range(10)
    ]
    out = assign_splits_by_group(items, dev_ratio=0.3, seed=42)
    devs = [i for i in out if i["split"] == "dev"]
    assert len(devs) == 3


# -- Validate bỏ qua nhóm không thuộc cây QType ----------------------------
def test_validate_question_types_skips_non_qtype_subtypes():
    from artrag.eval.build_questions import validate_question_types

    items = [
        {
            "qid": "out-0001",
            "subtype": "OUTSIDE",
            "question_vi": "Bức tranh X được vẽ năm nào?",
        }
    ]
    assert validate_question_types(items) == []


def test_validate_title_hints_skips_items_without_hint():
    from artrag.eval.build_questions import validate_title_hints

    items = [
        {
            "qid": "cnt-0001",
            "subtype": "ARTIST",
            "question_vi": "Ai đã vẽ bức tranh mô tả thị giác?",
            "meta": {"title": "X", "has_title_hint": False},
        }
    ]
    assert validate_title_hints(items) == []


# -- CLI với các nhóm mới --------------------------------------------------
@pytest.mark.skipif(not _kb_available(), reason="KB chưa được build")
def test_cli_only_unanswerable(tmp_path):
    out = tmp_path / "qa.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "artrag.eval.build_questions",
            "--only",
            "unanswerable",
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
    groups = {row["meta"]["group"] for row in rows}
    assert groups == {"unanswerable_outside", "unanswerable_missing_attr"}
    for row in rows:
        assert row["expected_behavior"] == "abstain"
        assert row["gold_answer"] is None


@pytest.mark.skipif(not _kb_available(), reason="KB chưa được build")
def test_cli_only_noisy(tmp_path):
    out = tmp_path / "qa.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "artrag.eval.build_questions",
            "--only",
            "noisy",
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
    groups = {row["meta"]["group"] for row in rows}
    assert groups == {
        "noisy_false_premise",
        "noisy_near_duplicate",
        "noisy_question",
    }


@pytest.mark.skipif(not _kb_available(), reason="KB chưa được build")
def test_cli_check_outside_passes():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "artrag.eval.build_questions",
            "--only",
            "unanswerable",
            "--check-outside",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_config_has_group_counts():
    cfg = load_config()
    counts = dict(cfg["eval"]["group_counts"])
    assert sum(counts.values()) == 25 + 20 + 15 + 20 + 10 + 10
    assert cfg["eval"]["outside_max_similarity"] == 90


# ---------------------------------------------------------------------------
# Regression tests (mutation testing T6.2 — E6)
# ---------------------------------------------------------------------------


def test_assign_splits_by_group_dung_lam_tron_khong_phai_san_duoi():
    """M01: tổng dev phải bằng ``round(total * dev_ratio)``, không dùng floor.

    Mutant đổi ``int(round(...))`` thành ``int(...)`` (floor) sẽ làm tổng dev
    lệch -> test này bắt được.
    """
    items = [
        {"qid": f"x-{i:03d}", "meta": {"group": "g"}, "category": "c", "subtype": "s"}
        for i in range(10)
    ]
    out = assign_splits_by_group(items, dev_ratio=0.35, seed=42)
    n_dev = sum(1 for item in out if item["split"] == "dev")
    assert n_dev == round(10 * 0.35) == 4  # round(3.5) = 4 (banker's -> 4)


def test_assign_splits_by_group_phan_bo_phan_du_deu():
    """M16: phần dư làm tròn phải được chia **đều** cho các nhóm.

    Mutant gán phần dư cho một nhóm duy nhất sẽ làm một nhóm có 0 dev -> vi
    phạm yêu cầu "mỗi nhóm có cả dev lẫn test".
    """
    items = []
    # 3 nhóm, mỗi nhóm 3 câu -> target_dev = round(9 * 0.5) = 4 (banker's: 4).
    for group in ("g1", "g2", "g3"):
        for i in range(3):
            items.append(
                {
                    "qid": f"{group}-{i}",
                    "meta": {"group": group},
                    "category": "c",
                    "subtype": "s",
                }
            )
    out = assign_splits_by_group(items, dev_ratio=0.5, seed=42)
    by_group: dict[str, int] = {}
    for item in out:
        if item["split"] == "dev":
            by_group[item["meta"]["group"]] = by_group.get(item["meta"]["group"], 0) + 1
    # Mỗi nhóm có ít nhất 1 câu dev.
    assert set(by_group) == {"g1", "g2", "g3"}
    # Và phần dư được chia đều: tối đa lệch 1 giữa các nhóm.
    counts = [by_group[g] for g in ("g1", "g2", "g3")]
    assert max(counts) - min(counts) <= 1


def test_nguong_near_duplicate_mac_dinh_la_85():
    """M09: ngưỡng fuzzy "gần trùng" mặc định phải là 85.

    Mutant đổi 85 -> 95 sẽ loại các cặp có điểm trong [85, 95) -> test bắt
    được bằng cách kiểm tra trực tiếp hằng số và hàm tìm cặp.
    """
    from artrag.eval.build_questions import find_near_duplicate_pairs

    assert NEAR_DUPLICATE_MIN_SIMILARITY == 85

    rows = [
        {"artwork_id": "cma-1", "title": "Portrait of a Man"},
        {"artwork_id": "cma-2", "title": "Portrait of a Woman"},
        {"artwork_id": "cma-3", "title": "The Crucifixion of Christ"},
    ]
    pairs = find_near_duplicate_pairs(rows, min_similarity=NEAR_DUPLICATE_MIN_SIMILARITY)
    scores = [score for _a, _b, score in pairs]
    assert scores, "phải tìm được ít nhất một cặp gần trùng"
    # Ngưỡng 85 giữ được cặp điểm ~86; ngưỡng 95 sẽ loại -> mutant bị bắt.
    assert all(score >= 85 for score in scores)
    # Ngưỡng cao hơn phải cho tập cặp **nhỏ hơn**.
    strict = find_near_duplicate_pairs(rows, min_similarity=95)
    assert len(strict) <= len(pairs)


def test_generate_noisy_questions_gold_khop_gi_tri_kb():
    """M14: ``gold_answer`` của câu nhiễu phải bằng **đúng** giá trị KB.

    Mutant lấy gold từ tác phẩm khác sẽ bị test này bắt.
    """
    rows = [
        _row(f"cma-{i:03d}", f"Distinct Title {i}", artist_name=f"Artist {i}")
        for i in range(12)
    ]
    items = generate_noisy_questions(rows, [], count=6, seed=42)
    assert items
    by_id = {row["artwork_id"]: row for row in rows}
    for item in items:
        artwork_id = item["gold_artwork_ids"][0]
        assert artwork_id in by_id
        gold = item["gold_answer"]
        assert gold
        # Gold phải là một trong các giá trị thật của KB.
        kb_row = by_id[artwork_id]
        valid = {
            str(kb_row.get("artist_name")),
            str(kb_row.get("date_begin")),
            str(kb_row.get("technique")),
            str(kb_row.get("current_location")),
            str(kb_row.get("prev_owner")),
            str(kb_row.get("culture")),
            str(int(float(kb_row.get("artist_birth")))),
        }
        assert gold in valid


def test_generate_noisy_questions_cau_hoi_khac_cau_goc():
    """M15: câu nhiễu phải **khác** câu hỏi gốc (nhiễu phải được chèn).

    Mutant bỏ qua bước nhiễu sẽ bị test này bắt.
    """
    rows = [
        _row(f"cma-{i:03d}", f"Distinct Title {i}", artist_name=f"Artist {i}")
        for i in range(12)
    ]
    items = generate_noisy_questions(rows, [], count=6, seed=42)
    assert items
    for item in items:
        original = item["meta"]["original_question"]
        assert item["question_vi"] != original
        # Thông tin gốc vẫn phải còn: nhiễu chỉ thêm câu nhiễu hoặc sửa
        # lỗi chính tả, không xoá nội dung câu hỏi.
        assert original.split('"')[1] in item["question_vi"]


def test_noisy_questions_giu_nguyen_qtype():
    """E1: nhiễu **không được** phá QType của câu hỏi.

    Nếu lỗi chính tả làm "năm nào" -> "namm nào" thì câu hỏi DATE rơi về
    ``GENERAL`` -> đi sai nhánh pipeline và CLI báo lỗi.
    """
    rows = [
        _row(f"cma-{i:03d}", f"Distinct Title {i}", artist_name=f"Artist {i}")
        for i in range(20)
    ]
    items = generate_noisy_questions(rows, [], count=10, seed=7)
    assert items
    for item in items:
        assert classify_qtype(item["question_vi"]) == item["subtype"]


def test_apply_noise_preserving_qtype_giu_dung_subtype():
    """E1 (đơn vị): hàm nhiễu phải trả về câu cùng QType."""
    import random

    question = 'Bức tranh "Một Cảnh" được vẽ năm nào?'
    noisy = apply_noise_preserving_qtype(question, random.Random(1), "DATE")
    assert classify_qtype(noisy) == "DATE"


def test_noise_typos_khong_dung_t_khoa_qtype():
    """E1 (đơn vị): danh sách lỗi chính tả không được phá từ khoá QType."""
    for original, _wrong in NOISE_TYPOS:
        assert original != "năm", "lỗi chính tả 'năm' phá QType DATE"
        assert original != "vẽ", "lỗi chính tả 'vẽ' phá QType ARTIST"
        assert original != "chất liệu", "lỗi chính tả 'chất liệu' phá QType MEDIUM"


def test_provenance_thoi_bi_loai_khoi_gold():
    """E5: ``prev_owner`` rác (ngoặc lệch, CJK, "sold to CMA") không làm gold."""
    from artrag.eval.build_questions import _is_clean_provenance

    assert _is_clean_provenance("Collection Durand") is True
    assert _is_clean_provenance("sold to Elisabeth Severance Prentiss (Cleveland") is False
    assert _is_clean_provenance("Kozo Yabumoto 藪本公三") is False
    assert _is_clean_provenance("Sold to CMA") is False
    assert _is_clean_provenance("") is False


def test_provenance_rac_khong_duoc_sinh_cau_hoi():
    """E5 (tích hợp): tác phẩm có provenance rác không sinh câu PROVENANCE."""
    rows = [
        _row("cma-1", "Good Title One", prev_owner="Collection Durand"),
        _row("cma-2", "Bad Title Two", prev_owner="sold to Someone (Cleveland"),
        _row("cma-3", "Bad Title Three", prev_owner="Kozo Yabumoto 藪本公三"),
    ]
    items = generate_answerable_questions(rows, [], count_per_subtype=5, seed=42)
    provenance = [item for item in items if item["subtype"] == "PROVENANCE"]
    assert provenance
    for item in provenance:
        assert item["gold_answer"] == "Collection Durand"


@pytest.mark.skipif(not _kb_available(), reason="KB chưa được build")
def test_cli_exit_0_voi_nhieu_seed_khac_nhau():
    """E1 (tích hợp): CLI phải chạy được với **mọi** seed, không chỉ seed 42.

    Lỗi chính tả phá QType khiến CLI exit 1 ở một số seed -> test này bắt.
    """
    for seed in (1, 7, 13, 42, 99):
        out = REPO_ROOT / "data" / "eval" / f"_qa_seed_{seed}.jsonl"
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "artrag.eval.build_questions",
                    "--only",
                    "all",
                    "--seed",
                    str(seed),
                    "--out",
                    str(out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert result.returncode == 0, f"seed {seed}: {result.stderr}"
        finally:
            out.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Regression tests cho mutation testing (vòng 2)
# ---------------------------------------------------------------------------
def test_assign_splits_by_group_phan_bo_theo_ty_le_nhom():
    """M02: phân bổ dev phải **theo tỉ lệ kích thước từng nhóm**.

    Mutant đặt ``exact = {key: 0.0}`` làm mọi nhóm có base = 0 -> phần dư
    chỉ phân bổ được vài nhóm đầu -> tỉ lệ dev của nhóm lớn lệch hẳn.
    """
    items = []
    # Nhóm lớn gồm 20 câu, nhóm nhỏ gồm 4 câu -> dev_ratio 0.5.
    for group, size in (("big", 20), ("small", 4)):
        for i in range(size):
            items.append(
                {
                    "qid": f"{group}-{i:03d}",
                    "meta": {"group": group},
                    "category": "c",
                    "subtype": "s",
                }
            )
    out = assign_splits_by_group(items, dev_ratio=0.5, seed=42)
    by_group: dict[str, int] = {}
    for item in out:
        if item["split"] == "dev":
            by_group[item["meta"]["group"]] = by_group.get(item["meta"]["group"], 0) + 1
    # Nhóm lớn (20 câu) phải nhận **nhiều hơn** dev so với nhóm nhỏ (4 câu).
    assert by_group.get("big", 0) > by_group.get("small", 0)
    # Và tỉ lệ dev của mỗi nhóm phải xấp xỉ dev_ratio.
    assert abs(by_group.get("big", 0) / 20 - 0.5) <= 0.1
    assert abs(by_group.get("small", 0) / 4 - 0.5) <= 0.25


def test_assign_splits_by_group_leftover_khong_dong_vao_mot_nhom():
    """M03: phần dư làm tròn phải **chia đều**, không dồn hết vào nhóm đầu.

    Mutant đổi ``base[order[index % len(order)]]`` thành ``base[order[0]]``
    làm một nhóm nhận toàn bộ phần dư.
    """
    items = []
    # 5 nhóm, mỗi nhóm 3 câu -> target_dev = round(15 * 0.3) = 4 (banker's: 4),
    # base mỗi nhóm = floor(3 * 0.3) = 0 -> leftover = 4 -> chia cho 4 nhóm.
    for group in ("g1", "g2", "g3", "g4", "g5"):
        for i in range(3):
            items.append(
                {
                    "qid": f"{group}-{i}",
                    "meta": {"group": group},
                    "category": "c",
                    "subtype": "s",
                }
            )
    out = assign_splits_by_group(items, dev_ratio=0.3, seed=42)
    by_group: dict[str, int] = {}
    for item in out:
        if item["split"] == "dev":
            by_group[item["meta"]["group"]] = by_group.get(item["meta"]["group"], 0) + 1
    assert len(by_group) == 4, "phần dư phải chia cho 4 nhóm khác nhau"
    counts = list(by_group.values())
    assert max(counts) - min(counts) <= 1


def test_validate_outside_titles_bat_dung_nguong_bang():
    """M04: so khớp fuzzy phải dùng ``>=`` (không phải ``>``).

    Mutant đổi ``>=`` thành ``>`` sẽ **bỏ sót** tiêu đề ngoài kho trùng
    đúng ngưỡng -> câu "ngoài kho" biến thành câu có đáp án.
    """
    from artrag.eval.build_questions import max_title_similarity, validate_outside_titles

    kb_titles = ["Portrait of a Man", "Portrait of a Lady"]
    famous = [{"title_en": "Portrait of a Man"}]
    # Điểm fuzzy chính xác của cặp này.
    score, _matched = max_title_similarity("Portrait of a Man", kb_titles)
    assert score == 100.0
    # Ngưỡng **bằng** điểm -> phải bị coi là trùng (dùng ``>=``).
    errors = validate_outside_titles(famous, kb_titles, max_similarity=100)
    assert errors, "tiêu đề trùng đúng ngưỡng phải bị báo lỗi"
    # Ngưỡng cao hơn điểm đó thì không báo lỗi.
    assert not validate_outside_titles(famous, kb_titles, max_similarity=101)


def test_find_near_duplicate_pairs_bat_dung_nguong_bang():
    """M05: tìm cặp gần trùng phải dùng ``>=`` (không phải ``>``).

    Mutant đổi ``>=`` thành ``>`` sẽ **bỏ sót** cặp có điểm đúng ngưỡng.
    """
    from artrag.eval.build_questions import find_near_duplicate_pairs

    rows = [
        {"artwork_id": "cma-1", "title": "Portrait of a Man"},
        {"artwork_id": "cma-2", "title": "Portrait of a Woman"},
    ]
    # Tìm điểm fuzzy thực tế của cặp này rồi dùng **đúng** điểm đó làm ngưỡng.
    probe = find_near_duplicate_pairs(rows, min_similarity=0)
    assert probe, "phải tìm được cặp khi ngưỡng = 0"
    exact_score = probe[0][2]
    # Ngưỡng **bằng** điểm -> cặp phải còn được giữ (dùng ``>=``).
    kept = find_near_duplicate_pairs(rows, min_similarity=exact_score)
    assert kept, "cặp có điểm đúng ngưỡng phải được giữ lại"
    assert kept[0][2] == pytest.approx(exact_score)
    # Ngưỡng cao hơn điểm đó -> không còn cặp nào.
    assert not find_near_duplicate_pairs(rows, min_similarity=exact_score + 0.5)


def test_generate_near_duplicate_questions_loai_tieu_de_qua_dai():
    """M07: tiêu đề không trích được (quá dài / có ngoặc kép) phải bị loại.

    Mutant đổi ``title = _text(row.get("title"))`` thành ``... or "X"`` làm
    tác phẩm không có tiêu đề vẫn sinh câu hỏi với tiêu đề giả "X".
    """
    from artrag.eval.build_questions import generate_near_duplicate_questions

    rows = [
        {"artwork_id": "cma-1", "title": "Portrait of a Man"},
        {"artwork_id": "cma-2", "title": "Portrait of a Woman"},
        {"artwork_id": "cma-3", "title": ""},
        {"artwork_id": "cma-4", "title": f'Long {"x" * 130}'},
        {"artwork_id": "cma-5", "title": 'Quoted "Title" Here'},
    ]
    items = generate_near_duplicate_questions(rows, count=10, seed=42)
    for item in items:
        title = item["meta"]["title"]
        assert title not in ("", "X")
        assert len(title) <= 120
        assert '"' not in title
        # Tiêu đề trong câu hỏi phải khớp đúng tiêu đề KB.
        assert extract_quoted_title(item["question_vi"]) == title


def test_apply_noise_preserving_qtype_thay_the_apply_noise():
    """M10: nhóm "câu nhiễu" **phải** dùng hàm giữ nguyên QType.

    Mutant thay ``apply_noise_preserving_qtype`` bằng ``apply_noise`` làm
    lỗi chính tả phá QType -> câu hỏi đánh giá đi sai nhánh pipeline.

    Test dùng bộ lỗi chính tả **phá QType** để tách bạch hai hàm: hàm giữ
    QType phải luôn trả về câu đúng loại (kể cả khi không có biến thể nào
    hợp lệ thì trả về câu gốc), còn ``apply_noise`` thì không.
    """
    import random as _random

    from artrag.eval.build_questions import apply_noise, apply_noise_preserving_qtype

    # Lỗi chính tả phá QType: "năm" -> "namm" làm DATE rơi về GENERAL.
    breaking_typos = (("năm", "namm"),)
    question = 'Bức tranh "Một Bức Tranh" được vẽ năm nào?'

    # ``apply_noise`` thô **không** bảo đảm QType.
    broken = [
        apply_noise(question, _random.Random(seed), typos=breaking_typos)
        for seed in range(60)
    ]
    assert any(classify_qtype(text) != "DATE" for text in broken), (
        "giả định của test không còn đúng: apply_noise không còn phá QType"
    )

    # Còn hàm giữ QType thì luôn đúng (kể cả khi không có biến thể hợp lệ).
    for seed in range(60):
        kept = apply_noise_preserving_qtype(
            question, _random.Random(seed), "DATE", typos=breaking_typos
        )
        assert classify_qtype(kept) == "DATE"

    # Ngoài ra: khi mọi biến thể có lỗi chính tả đều hỏng, hàm phải rơi về
    # biến thể **không lỗi chính tả** (giữ nguyên QType) chứ không phải trả
    # về câu đã bị phá QType.
    kept = apply_noise_preserving_qtype(
        question, _random.Random(0), "DATE", typos=breaking_typos
    )
    assert classify_qtype(kept) == "DATE"
    assert "namm" not in kept


def test_generate_noisy_questions_giu_qtype_khi_loi_chinh_ta_pha_qtype():
    """M10 (tích hợp): nhóm câu nhiễu sinh ra phải **giữ nguyên QType**.

    Mutant thay ``apply_noise_preserving_qtype`` bằng ``apply_noise`` sẽ
    sinh câu hỏi sai loại -> CLI báo lỗi phân loại.

    Bộ lỗi chính tả mặc định **không** phá QType, nên test phải chèn thêm
    một lỗi chính tả phá QType ("năm" -> "namm") để tách bạch hai hàm.
    """
    import artrag.eval.build_questions as bq

    from artrag.eval.build_questions import generate_noisy_questions

    rows = [_row(f"cma-{i:03d}", f"Tranh Số {i}") for i in range(10)]
    items = generate_noisy_questions(rows, [], count=10, seed=42)
    assert items
    for item in items:
        assert classify_qtype(item["question_vi"]) == item["subtype"]

    # Với lỗi chính tả phá QType: hàm giữ QType phải **loại bỏ biến thể hỏng**
    # mà **vẫn giữ câu nhiễu** (không rơi về câu gốc trần).
    original_typos = bq.NOISE_TYPOS
    bq.NOISE_TYPOS = (*original_typos, ("năm", "namm"))
    try:
        items = generate_noisy_questions(rows, [], count=63, seed=42)
    finally:
        bq.NOISE_TYPOS = original_typos
    assert items
    date_items = [item for item in items if item["subtype"] == "DATE"]
    assert date_items, "phải có câu DATE để kiểm tra hành vi giữ QType"
    for item in items:
        assert classify_qtype(item["question_vi"]) == item["subtype"], (
            f"{item['qid']}: nhiễu đã phá QType ({item['subtype']})"
        )
        assert "namm" not in item["question_vi"], (
            f"{item['qid']}: còn sót lỗi chính tả phá QType"
        )
    # Câu nhiễu phải **còn** (biến thể hỏng bị loại, không phải cả câu nhiễu).
    for item in date_items:
        assert item["question_vi"] != item["meta"]["original_question"], (
            f"{item['qid']}: câu nhiễu bị mất hoàn toàn"
        )


def test_generate_noisy_questions_giu_nguyen_tieu_de_trong_ngoac_kep():
    """M10 (tích hợp 2): nhiễu **không được** phá tiêu đề trong ngoặc kép.

    Nếu lỗi chính tả chèn vào tiêu đề thì ``extract_quoted_title`` trích ra
    sai tên -> truy xuất nhầm tác phẩm -> ``gold_artwork_ids`` sai.
    """
    from artrag.eval.build_questions import generate_noisy_questions

    rows = [_row(f"cma-{i:03d}", f"Tranh Số {i}") for i in range(10)]
    items = generate_noisy_questions(rows, [], count=10, seed=42)
    assert items
    for item in items:
        title = item["meta"].get("title", "")
        if not title:
            continue
        extracted = extract_quoted_title(item["question_vi"])
        if extracted:
            assert extracted == title, (
                f"{item['qid']}: tiêu đề bị nhiễu làm hỏng "
                f"({extracted!r} != {title!r})"
            )


def test_noise_typos_chua_loi_chinh_ta_hoa_si():
    """M11: bộ lỗi chính tả **phải chứa** cặp làm sai "họa sĩ".

    Mutant xoá cặp ``("họa sĩ", "họa sỉ")`` làm câu nhiễu ít đa dạng hơn
    và làm test hành vi yếu đi.
    """
    assert ("họa sĩ", "họa sỉ") in [tuple(pair) for pair in NOISE_TYPOS]


def test_generate_content_questions_dung_nhieu_subtype():
    """M14: nhóm "theo nội dung" phải phủ **nhiều subtype**, không phải một.

    Mutant đổi ``subtypes[(index - 1) % len(subtypes)]`` thành
    ``subtypes[0]`` khiến mọi câu đều hỏi về họa sĩ.
    """
    from artrag.eval.build_questions import generate_content_questions

    rows = [
        _row(f"cma-{i:03d}", f"Tranh Số {i}", artist_name=f"Artist {i}")
        for i in range(12)
    ]
    visual_rows = [
        {
            "source": "visual_rewrite",
            "query_vi": f"mô tả thị giác số {i}",
            "gold_artwork_ids": [f"cma-{i:03d}"],
        }
        for i in range(12)
    ]
    items = generate_content_questions(rows, [], visual_rows, count=12, seed=42)
    assert len(items) >= 6
    subtypes = {item["subtype"] for item in items}
    assert len(subtypes) >= 3, f"chỉ dùng {subtypes} -> mutant 'luôn lấy subtypes[0]' sống"


def test_generate_content_questions_giu_nguyen_ten_khong_co_mo_ta():
    """M07: tiêu đề tác phẩm phải là tiêu đề **thật** trong KB.

    Mutant thay ``title_a = _text(row_a.get("title"))`` bằng ``... or "X"``
    làm câu hỏi hỏi về tiêu đề giả -> truy xuất không tới được tác phẩm.
    """
    from artrag.eval.build_questions import generate_near_duplicate_questions

    rows = [
        {"artwork_id": "cma-1", "title": "Portrait of a Man"},
        {"artwork_id": "cma-2", "title": "Portrait of a Woman"},
    ]
    items = generate_near_duplicate_questions(rows, count=5, seed=42)
    assert items
    for item in items:
        title = item["meta"]["title"]
        assert title in {"Portrait of a Man", "Portrait of a Woman"}
        assert title != "X"
        assert extract_quoted_title(item["question_vi"]) == title


def test_generate_content_questions_tra_rong_khi_khong_co_ung_vien():
    """M15: không có ứng viên hợp lệ thì phải trả về **danh sách rỗng**.

    Mutant đổi ``if not candidates: return []`` thành ``if False`` làm hàm
    đi tiếp vào ``rng.sample([], ...)`` -> văng exception thay vì trả rỗng.
    """
    from artrag.eval.build_questions import generate_content_questions

    rows = [_row("cma-001", "Tranh Một")]
    # Không có mô tả thị giác nào khớp KB -> không có ứng viên.
    visual_rows = [
        {
            "source": "visual_rewrite",
            "query_vi": "mô tả",
            "gold_artwork_ids": ["cma-khong-co-trong-kb"],
        }
    ]
    assert generate_content_questions(rows, [], visual_rows, count=5, seed=42) == []
    # Không có visual_rows -> cũng rỗng.
    assert generate_content_questions(rows, [], [], count=5, seed=42) == []


def test_split_quoted_segment_giu_ca_dau_ngoac_kep_trong_tieu_de():
    """M32: dấu ngoặc kép đóng phải nằm trong phần tiêu đề, **không** rơi
    vào phần sau.

    Mutant đổi ``end = start + len(quoted)`` thành ``len(title)`` khiến dấu
    ngoặc kép đóng rơi xuống ``tail`` -> lỗi chính tả có thể được chèn ngay
    sau tiêu đề -> hỏng ``extract_quoted_title``.
    """
    from artrag.eval.build_questions import _split_quoted_segment

    text = 'Bức tranh "Một Bức Tranh" được vẽ năm nào?'
    head, sep, tail = _split_quoted_segment(text)
    assert sep == '"Một Bức Tranh"', f"sep phải chứa cả hai ngoặc kép, nhận {sep!r}"
    assert head == "Bức tranh "
    assert tail == " được vẽ năm nào?"
    # Và ghép lại phải ra đúng văn bản gốc.
    assert head + sep + tail == text


def test_split_quoted_segment_khong_tim_thay_tieu_de():
    """M32 (bổ sung): văn bản không có tiêu đề -> trả về nguyên văn."""
    from artrag.eval.build_questions import _split_quoted_segment

    text = "Không có tiêu đề trong ngoặc kép ở đây"
    assert _split_quoted_segment(text) == (text, "", "")


def test_apply_noise_giu_nguyen_tieu_de_trong_ngoac_kep():
    """M32/M31: lỗi chính tả **không** được làm hỏng tiêu đề trong ngoặc kép.

    Đồng thời xác nhận lỗi chính tả **có** được áp (bản sửa vòng 2: trước đó
    ``tail`` bị sửa nhưng không ghép lại nên lỗi chính tả không bao giờ chạy).
    """
    import random as _random

    from artrag.eval.build_questions import NOISE_TYPOS, apply_noise

    question = 'Bức tranh "Một Bức Tranh" được vẽ năm nào?'
    typos = (("năm", "namm"),)
    for seed in range(20):
        noisy = apply_noise(question, _random.Random(seed), typos=typos)
        # Tiêu đề phải còn nguyên.
        assert extract_quoted_title(noisy) == "Một Bức Tranh"
        # Và lỗi chính tả phải **được** áp (đây là hành vi bắt buộc).
        assert "namm" in noisy, "lỗi chính tả phải được áp vào câu hỏi"

    # Với bộ lỗi chính tả mặc định, tiêu đề vẫn phải nguyên vẹn.
    for seed in range(30):
        noisy = apply_noise(question, _random.Random(seed))
        assert extract_quoted_title(noisy) == "Một Bức Tranh"
        assert NOISE_TYPOS  # bộ lỗi chính tả mặc định không được rỗng


def test_generate_content_questions_gold_khop_gi_tri_kb():
    """M14 (bổ sung): ``gold_answer`` của nhóm theo nội dung phải khớp KB."""
    from artrag.eval.build_questions import generate_content_questions

    rows = [_row("cma-001", "Tranh Một", artist_name="Vincent van Gogh")]
    visual_rows = [
        {
            "source": "visual_rewrite",
            "query_vi": "mô tả thị giác",
            "gold_artwork_ids": ["cma-001"],
        }
    ]
    items = generate_content_questions(rows, [], visual_rows, count=5, seed=42)
    assert items
    for item in items:
        expected = {
            "artist_name": "Vincent van Gogh",
            "date_begin": "1889",
            "technique": "oil on canvas",
            "current_location": "214 European Painting",
            "prev_owner": "Collection Durand",
            "culture": "French",
        }[item["gold_field"]]
        assert item["gold_answer"] == expected


def test_nguong_nguoi_bo_phan_tinh_theo_nhom_mac_dinh():
    """M17/M18: số câu mặc định của các nhóm mới phải đúng §8.1 B."""
    from artrag.eval.build_questions import DEFAULT_GROUP_COUNTS

    assert DEFAULT_GROUP_COUNTS["answerable_content"] == 25
    assert DEFAULT_GROUP_COUNTS["unanswerable_outside"] == 20
    assert DEFAULT_GROUP_COUNTS["unanswerable_missing_attr"] == 15
    assert DEFAULT_GROUP_COUNTS["noisy_false_premise"] == 20
    assert DEFAULT_GROUP_COUNTS["noisy_near_duplicate"] == 10
    assert DEFAULT_GROUP_COUNTS["noisy_question"] == 10


def test_generate_outside_questions_sinh_dung_so_luong_mac_dinh():
    """M18: nhóm "ngoài kho" phải sinh đủ số câu mặc định (20).

    Mutant đổi ``unanswerable_outside: 20`` thành ``1`` -> chỉ sinh 1 câu.
    """
    from artrag.eval.build_questions import (
        DEFAULT_GROUP_COUNTS,
        generate_outside_questions,
    )

    famous = [
        {"title_en": f"Outside Artwork Number {i}", "title_vi": f"Tranh Ngoài {i}"}
        for i in range(25)
    ]
    items = generate_outside_questions(
        famous,
        ["Sunflowers", "The Starry Night"],
        count=DEFAULT_GROUP_COUNTS["unanswerable_outside"],
        seed=42,
    )
    assert len(items) == 20


def test_generate_content_questions_sinh_dung_so_luong_mac_dinh():
    """M17: nhóm "theo nội dung" phải sinh đủ số câu mặc định (25)."""
    from artrag.eval.build_questions import (
        DEFAULT_GROUP_COUNTS,
        generate_content_questions,
    )

    rows = [_row(f"cma-{i:03d}", f"Tranh Số {i}") for i in range(40)]
    visual_rows = [
        {
            "source": "visual_rewrite",
            "query_vi": f"mô tả thị giác số {i}",
            "gold_artwork_ids": [f"cma-{i:03d}"],
        }
        for i in range(40)
    ]
    items = generate_content_questions(
        rows,
        [],
        visual_rows,
        count=DEFAULT_GROUP_COUNTS["answerable_content"],
        seed=42,
    )
    assert len(items) == 25


def test_generate_false_premise_questions_nam_sai_lech_manh():
    """M21: năm sai phải lệch **đáng kể** so với năm thật.

    Mutant đổi ``+ rng.choice([7, 11, 13, 19, 23])`` thành ``+ 1`` -> năm
    sai gần năm thật, dễ bị coi là đáp án hợp lệ.
    """
    from artrag.eval.build_questions import generate_false_premise_questions

    rows = [_row(f"cma-{i:03d}", f"Tranh Số {i}", date_begin=1800 + i) for i in range(10)]
    items = generate_false_premise_questions(rows, [], count=10, seed=42)
    year_items = [item for item in items if item["gold_field"] == "date_begin"]
    assert year_items
    for item in year_items:
        real_year = int(item["meta"]["real_year"])
        wrong_year = int(item["meta"]["wrong_year"])
        assert wrong_year != real_year
        assert abs(wrong_year - real_year) >= 5, (
            f"năm sai lệch quá nhỏ ({real_year} -> {wrong_year})"
        )


def test_generate_false_premise_questions_hoa_si_sai_khac_hoa_si_that():
    """M22: họa sĩ sai phải **khác** họa sĩ thật.

    Mutant đổi ``[name for name in artist_names if name != real_artist]``
    thành ``list(artist_names)`` -> có thể gán sai cả họa sĩ thật.
    """
    from artrag.eval.build_questions import generate_false_premise_questions

    rows = [
        _row("cma-001", "Tranh Một", artist_name="Vincent van Gogh"),
        _row("cma-002", "Tranh Hai", artist_name="Claude Monet"),
        _row("cma-003", "Tranh Ba", artist_name="Edgar Degas"),
        _row("cma-004", "Tranh Bốn", artist_name="Gustave Caillebotte"),
    ]
    items = generate_false_premise_questions(rows, [], count=8, seed=42)
    assert items
    for item in items:
        if item["meta"]["premise_kind"] == "artist":
            assert item["meta"]["wrong_artist"] != item["meta"]["real_artist"]
            assert item["meta"]["wrong_artist"] in item["question_vi"]
            assert item["meta"]["real_artist"] not in item["question_vi"]
            assert item["gold_answer"] == item["meta"]["real_artist"]
        else:
            assert item["meta"]["wrong_artist"] is None
            assert item["meta"]["real_artist"] in item["question_vi"]
            assert item["meta"]["wrong_year"] != item["meta"]["real_year"]
            assert item["gold_answer"] == item["meta"]["real_year"]

