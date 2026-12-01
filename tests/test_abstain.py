# -*- coding: utf-8 -*-
"""Kiểm thử thuần cho cổng từ chối `artrag.pipeline.abstain` (T5.4, SYSTEM_DESIGN §5.5).

Toàn bộ test dùng `SimpleNamespace` làm ứng viên giả lập — không cần GPU hay model.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from artrag.pipeline.abstain import (
    DEFAULT_DELTA,
    DEFAULT_TAU_CLIP,
    DEFAULT_TAU_IMG,
    DEFAULT_TAU_TEXT,
    REASON_AMBIGUOUS,
    REASON_DISABLED,
    REASON_LOW_SCORE,
    REASON_MISSING_FIELD,
    AbstainDecision,
    _is_blank,
    check_abstain,
    check_r1_low_score,
    check_r2_ambiguous,
    check_r3_missing_field,
    final_scores,
    main,
    max_raw_score,
)
from artrag.pipeline.query import QType


def _make_candidate(
    artwork_id: str = "cma-1",
    *,
    s_text_raw: float | None = 0.60,
    s_clip_raw: float | None = 0.30,
    s_final: float | None = 0.80,
    s_fused: float | None = None,
) -> SimpleNamespace:
    """Tạo ứng viên giả lập bằng `SimpleNamespace` với các trường điểm cần thiết."""
    return SimpleNamespace(
        artwork_id=artwork_id,
        s_text_raw=s_text_raw,
        s_clip_raw=s_clip_raw,
        s_final=s_final,
        s_fused=s_fused,
    )


def test_abstain_decision_to_dict_copies_trace() -> None:
    """Kiểm tra `AbstainDecision.to_dict()` chuyển đúng trường và sao chép dict `trace`."""
    decision = AbstainDecision(
        abstained=True,
        reason=REASON_LOW_SCORE,
        detail="Chi tiết từ chối",
        rule="R1",
        trace={"rule": "R1", "max_raw_text": 0.1},
    )
    payload = decision.to_dict()
    assert payload == {
        "abstained": True,
        "reason": REASON_LOW_SCORE,
        "detail": "Chi tiết từ chối",
        "rule": "R1",
        "trace": {"rule": "R1", "max_raw_text": 0.1},
    }
    # Đảm bảo sửa bản dict trả về không làm thay đổi `decision.trace`.
    payload["trace"]["extra"] = 123
    assert "extra" not in decision.trace


def test_max_raw_score_and_final_scores_helpers() -> None:
    """Kiểm tra `max_raw_score` và `final_scores` xử lý giá trị thiếu và fallback `s_fused`."""
    items = [
        SimpleNamespace(s_text_raw=None, s_final=None, s_fused=0.42),
        SimpleNamespace(s_text_raw="bad", s_final=0.75, s_fused=0.50),
        SimpleNamespace(s_text_raw=0.51, s_final=None, s_fused=None),
    ]
    assert max_raw_score(items, "s_text_raw") == pytest.approx(0.51)
    assert max_raw_score([], "s_text_raw") == 0.0
    assert final_scores(items) == [pytest.approx(0.42), pytest.approx(0.75), 0.0]


def test_r1_abstains_when_both_text_and_clip_below_thresholds() -> None:
    """Luật R1 từ chối khi cả `max_raw_text < tau_text` lẫn `max_raw_clip < tau_clip`."""
    items = [
        _make_candidate("a1", s_text_raw=0.44, s_clip_raw=0.23),
        _make_candidate("a2", s_text_raw=0.10, s_clip_raw=0.15),
    ]
    decision = check_r1_low_score(items, qtype=QType.ARTIST)
    assert decision.abstained is True
    assert decision.reason == REASON_LOW_SCORE
    assert decision.rule == "R1"
    assert decision.trace["max_raw_text"] == pytest.approx(0.44)
    assert decision.trace["max_raw_clip"] == pytest.approx(0.23)


def test_r1_passes_when_either_text_or_clip_meets_threshold() -> None:
    """Luật R1 không từ chối nếu ít nhất một kênh đạt hoặc vượt ngưỡng (kể cả bằng ngưỡng)."""
    # Kênh text bằng đúng ngưỡng mặc định, kênh clip dưới ngưỡng.
    text_ok = [_make_candidate("a1", s_text_raw=DEFAULT_TAU_TEXT, s_clip_raw=0.05)]
    assert check_r1_low_score(text_ok, qtype=QType.ARTIST).abstained is False

    # Kênh clip bằng đúng ngưỡng mặc định, kênh text dưới ngưỡng.
    clip_ok = [_make_candidate("a2", s_text_raw=0.05, s_clip_raw=DEFAULT_TAU_CLIP)]
    assert check_r1_low_score(clip_ok, qtype=QType.ARTIST).abstained is False


def test_r1_abstains_on_empty_candidates_without_uploaded_image() -> None:
    """Luật R1 từ chối khi danh sách ứng viên rỗng và không có ảnh upload."""
    decision = check_r1_low_score([], qtype=QType.GENERAL)
    assert decision.abstained is True
    assert decision.reason == REASON_LOW_SCORE
    assert decision.rule == "R1"


def test_r1_uploaded_image_visual_exception_never_abstains() -> None:
    """Ngoại lệ ảnh upload: câu hỏi VISUAL không bị R1 từ chối dù `max_raw_img` rất thấp."""
    items = [_make_candidate("a1", s_text_raw=0.0, s_clip_raw=0.0)]
    for visual_qtype in (QType.VISUAL, "visual"):
        decision = check_r1_low_score(
            items,
            qtype=visual_qtype,
            has_uploaded_image=True,
            max_raw_img=0.10,
        )
        assert decision.abstained is False
        assert decision.trace["uploaded_image"] is True
        assert decision.trace["max_raw_img"] == pytest.approx(0.10)


@pytest.mark.parametrize(
    "qtype",
    [QType.ARTIST, QType.DATE, QType.LOCATION, QType.PROVENANCE, ""],
    ids=[
        "tác giả với ảnh upload điểm thấp",
        "niên đại với ảnh upload điểm thấp",
        "vị trí với ảnh upload điểm thấp",
        "xuất xứ với ảnh upload điểm thấp",
        "loại câu hỏi rỗng với ảnh upload điểm thấp",
    ],
)
def test_r1_uploaded_image_metadata_abstains_below_tau_img(qtype: str) -> None:
    """Ảnh upload với câu hỏi metadata bị R1 từ chối khi `max_raw_img < tau_img`."""
    items = [_make_candidate("a1", s_text_raw=0.95, s_clip_raw=0.95)]
    decision = check_r1_low_score(
        items,
        qtype=qtype,
        tau_img=DEFAULT_TAU_IMG,
        has_uploaded_image=True,
        max_raw_img=0.84,
    )
    assert decision.abstained is True
    assert decision.reason == REASON_LOW_SCORE
    assert decision.rule == "R1"


def test_r1_uploaded_image_metadata_passes_when_at_tau_img() -> None:
    """Ảnh upload với câu hỏi metadata qua được R1 khi `max_raw_img >= tau_img`."""
    items = [_make_candidate("a1", s_text_raw=0.10, s_clip_raw=0.10)]
    decision = check_r1_low_score(
        items,
        qtype=QType.ARTIST,
        tau_img=DEFAULT_TAU_IMG,
        has_uploaded_image=True,
        max_raw_img=DEFAULT_TAU_IMG,
    )
    assert decision.abstained is False


def test_r2_abstains_when_gap_small_and_field_values_differ() -> None:
    """Luật R2 từ chối khi `s_final[1]-s_final[2] < delta` và giá trị trường top-1/top-2 khác nhau."""
    items = [
        _make_candidate("a1", s_final=0.82),
        _make_candidate("a2", s_final=0.79),
    ]
    field_values = {
        "a1": {"artist_name": "Claude Monet"},
        "a2": {"artist_name": "Pierre-Auguste Renoir"},
    }
    decision = check_r2_ambiguous(
        items,
        qtype=QType.ARTIST,
        delta=DEFAULT_DELTA,
        field_values=field_values,
    )
    assert decision.abstained is True
    assert decision.reason == REASON_AMBIGUOUS
    assert decision.rule == "R2"
    assert decision.trace["gap"] == pytest.approx(0.03)


def test_r2_passes_when_gap_meets_delta_or_fewer_than_two_items() -> None:
    """Luật R2 không từ chối khi khoảng cách `>= delta` hoặc chỉ có 1 ứng viên."""
    items_wide = [
        _make_candidate("a1", s_final=0.90),
        _make_candidate("a2", s_final=0.80),
    ]
    items_exact_delta = [
        _make_candidate("a1", s_final=0.75),
        _make_candidate("a2", s_final=0.50),
    ]
    field_values = {
        "a1": {"creation_date": "1873"},
        "a2": {"creation_date": "1889"},
    }
    assert (
        check_r2_ambiguous(
            items_wide,
            qtype=QType.DATE,
            delta=DEFAULT_DELTA,
            field_values=field_values,
        ).abstained
        is False
    )
    assert (
        check_r2_ambiguous(
            items_exact_delta,
            qtype=QType.DATE,
            delta=0.25,
            field_values=field_values,
        ).abstained
        is False
    )
    assert (
        check_r2_ambiguous(
            [items_wide[0]],
            qtype=QType.DATE,
            delta=DEFAULT_DELTA,
            field_values=field_values,
        ).abstained
        is False
    )


def test_r2_passes_when_top1_and_top2_share_same_field_value() -> None:
    """Luật R2 không từ chối khi top-1 và top-2 có cùng giá trị trường (bỏ qua khoảng trắng đầu/cuối)."""
    items = [
        _make_candidate("a1", s_final=0.81),
        _make_candidate("a2", s_final=0.80),
    ]
    field_values = {
        "a1": {"technique": "Oil on canvas"},
        "a2": {"technique": "  Oil on canvas  "},
    }
    decision = check_r2_ambiguous(
        items,
        qtype=QType.MEDIUM,
        delta=DEFAULT_DELTA,
        field_values=field_values,
    )
    assert decision.abstained is False


@pytest.mark.parametrize(
    ("qtype", "field", "value1", "value2"),
    [
        (QType.ARTIST, "artist_name", "Claude Monet", "Pierre-Auguste Renoir"),
        (QType.DATE, "creation_date", "1873", "1889"),
        (QType.MEDIUM, "technique", "oil on canvas", "watercolor"),
        (QType.LOCATION, "current_location", "Gallery 221", "Gallery 118"),
        (QType.PROVENANCE, "provenance_text", "Gift, 1927", "Purchase, 1930"),
    ],
    ids=["họa sĩ", "ngày", "chất liệu", "vị trí", "nguồn gốc"],
)
def test_r2_uses_expected_kb_field_per_qtype(
    qtype: str, field: str, value1: str, value2: str
) -> None:
    """Mỗi QType một tác phẩm dùng đúng trường KB tương ứng để so sánh top-1/top-2."""
    items = [
        _make_candidate("a1", s_final=0.82),
        _make_candidate("a2", s_final=0.79),
    ]
    decision = check_r2_ambiguous(
        items,
        qtype=qtype,
        delta=DEFAULT_DELTA,
        field_values={"a1": {field: value1}, "a2": {field: value2}},
    )
    assert decision.abstained is True, f"R2 phải dùng trường '{field}' cho {qtype}"
    assert decision.reason == REASON_AMBIGUOUS
    assert decision.trace["field"] == field


def test_r2_passes_when_one_field_value_is_missing_or_blank() -> None:
    """Luật R2 không coi là mơ hồ nếu một trong hai tác phẩm thiếu giá trị trường."""
    items = [
        _make_candidate("a1", s_final=0.81),
        _make_candidate("a2", s_final=0.80),
    ]
    field_values = {
        "a1": {"artist_name": "Vincent van Gogh"},
        "a2": {"artist_name": "   "},
    }
    decision = check_r2_ambiguous(
        items,
        qtype=QType.ARTIST,
        delta=DEFAULT_DELTA,
        field_values=field_values,
    )
    assert decision.abstained is False


@pytest.mark.parametrize(
    "qtype",
    [
        QType.VISUAL,
        QType.CONTENT,
        QType.RELATED,
        QType.IDENTIFY,
        QType.GENERAL,
        QType.CULTURE,
        QType.ARTIST_BIO,
    ],
    ids=[
        "câu hỏi thị giác",
        "câu hỏi nội dung",
        "câu hỏi tác phẩm liên quan",
        "câu hỏi nhận diện",
        "câu hỏi tổng quát",
        "câu hỏi văn hóa",
        "câu hỏi tiểu sử họa sĩ",
    ],
)
def test_r2_skips_non_single_artwork_qtypes(qtype: str) -> None:
    """Luật R2 không áp dụng cho các QType không đòi hỏi đúng 1 tác phẩm."""
    items = [
        _make_candidate("a1", s_final=0.80),
        _make_candidate("a2", s_final=0.79),
    ]
    decision = check_r2_ambiguous(items, qtype=qtype, delta=DEFAULT_DELTA)
    assert decision.abstained is False
    assert decision.trace["applicable"] is False


@pytest.mark.parametrize(
    "null_location",
    [None, "", "   "],
    ids=[
        "vị trí trưng bày là None",
        "vị trí trưng bày chuỗi rỗng",
        "vị trí trưng bày toàn khoảng trắng",
    ],
)
def test_r2_location_null_exception_does_not_abstain(null_location: str | None) -> None:
    """Ngoại lệ LOCATION: `current_location` null/rỗng của top-1 không bị từ chối dù gap nhỏ."""
    items = [
        _make_candidate("a1", s_final=0.81),
        _make_candidate("a2", s_final=0.80),
    ]
    field_values = {
        "a1": {"current_location": null_location},
        "a2": {"current_location": "Gallery 221"},
    }
    decision = check_r2_ambiguous(
        items,
        qtype=QType.LOCATION,
        delta=DEFAULT_DELTA,
        field_values=field_values,
    )
    assert decision.abstained is False
    assert decision.trace.get("exception") == "LOCATION_NOT_ON_VIEW"


def test_r2_location_abstains_when_top1_and_top2_locations_both_present_and_differ() -> None:
    """Khi top-1 có `current_location` khác rỗng và khác top-2 trong khoảng `delta`, R2 vẫn từ chối."""
    items = [
        _make_candidate("a1", s_final=0.81),
        _make_candidate("a2", s_final=0.80),
    ]
    field_values = {
        "a1": {"current_location": "Gallery 210"},
        "a2": {"current_location": "Gallery 221"},
    }
    decision = check_r2_ambiguous(
        items,
        qtype=QType.LOCATION,
        delta=DEFAULT_DELTA,
        field_values=field_values,
    )
    assert decision.abstained is True
    assert decision.reason == REASON_AMBIGUOUS
    assert decision.rule == "R2"


def test_r2_uses_s_fused_fallback_and_supports_object_records() -> None:
    """Luật R2 hỗ trợ fallback `s_fused` khi thiếu `s_final` và record dạng object."""
    items = [
        _make_candidate("a1", s_final=None, s_fused=0.72),
        _make_candidate("a2", s_final=None, s_fused=0.70),
    ]
    field_values = {
        "a1": SimpleNamespace(provenance_text="Paris collection"),
        "a2": SimpleNamespace(provenance_text="London collection"),
    }
    decision = check_r2_ambiguous(
        items,
        qtype=QType.PROVENANCE,
        delta=DEFAULT_DELTA,
        field_values=field_values,
    )
    assert decision.abstained is True
    assert decision.reason == REASON_AMBIGUOUS


def test_r3_abstains_when_provenance_or_bio_missing_on_top1() -> None:
    """Luật R3 từ chối khi `PROVENANCE` thiếu `provenance_text` hoặc `ARTIST_BIO` thiếu `bio`."""
    items = [_make_candidate("a1")]
    prov_decision = check_r3_missing_field(
        items,
        qtype=QType.PROVENANCE,
        field_values={"a1": {"provenance_text": "  "}},
    )
    assert prov_decision.abstained is True
    assert prov_decision.reason == REASON_MISSING_FIELD
    assert prov_decision.rule == "R3"

    bio_decision = check_r3_missing_field(
        items,
        qtype=QType.ARTIST_BIO,
        field_values={"a1": {"bio": None}},
    )
    assert bio_decision.abstained is True
    assert bio_decision.reason == REASON_MISSING_FIELD
    assert bio_decision.rule == "R3"


def test_r3_abstains_when_candidates_empty_and_passes_when_field_present() -> None:
    """Luật R3 từ chối khi không có ứng viên và cho qua khi top-1 có đủ trường yêu cầu."""
    empty_decision = check_r3_missing_field([], qtype=QType.PROVENANCE)
    assert empty_decision.abstained is True
    assert empty_decision.reason == REASON_MISSING_FIELD

    ok_decision = check_r3_missing_field(
        [_make_candidate("a1")],
        qtype=QType.ARTIST_BIO,
        field_values={"a1": {"bio": "Họa sĩ trường phái Ấn tượng."}},
    )
    assert ok_decision.abstained is False


def test_r3_ignores_qtypes_without_required_field() -> None:
    """Luật R3 chỉ áp dụng cho PROVENANCE và ARTIST_BIO, các QType khác không bị từ chối."""
    items = [_make_candidate("a1")]
    for qtype in (
        QType.GENERAL,
        QType.VISUAL,
        QType.MEDIUM,
        QType.ARTIST,
        QType.DATE,
        QType.LOCATION,
        QType.CULTURE,
    ):
        decision = check_r3_missing_field(
            items,
            qtype=qtype,
            field_values={"a1": {"provenance_text": None, "bio": None}},
        )
        assert decision.abstained is False, f"R3 không được áp dụng cho {qtype}"
        assert decision.reason == ""
        assert decision.rule == ""
        assert decision.trace["field"] == ""


def test_check_abstain_does_not_apply_r3_to_unrelated_qtype() -> None:
    """QType không yêu cầu trường riêng thì `check_abstain` không kết luận MISSING_FIELD."""
    items = [
        _make_candidate("a1", s_text_raw=0.8, s_clip_raw=0.5, s_final=0.90),
        _make_candidate("a2", s_text_raw=0.5, s_clip_raw=0.3, s_final=0.70),
    ]
    decision = check_abstain(
        items,
        qtype=QType.GENERAL,
        field_values={"a1": {"provenance_text": None, "bio": None}},
    )
    assert decision.abstained is False
    assert decision.rule == ""
    assert decision.trace["rule"] == "none"


def test_check_abstain_disabled_skips_all_rules() -> None:
    """Khi `enabled=False`, cổng từ chối không kích hoạt bất kỳ luật nào."""
    items = [_make_candidate("a1", s_text_raw=0.0, s_clip_raw=0.0, s_final=0.1)]
    decision = check_abstain(
        items,
        qtype=QType.PROVENANCE,
        field_values={"a1": {"provenance_text": ""}},
        enabled=False,
    )
    assert decision.abstained is False
    assert decision.reason == REASON_DISABLED
    assert decision.trace == {"rule": "none", "enabled": False}


def test_check_abstain_rule_priority_r1_before_r2_and_r2_before_r3() -> None:
    """Kiểm tra thứ tự ưu tiên luật: R1 chạy trước R2, và R2 chạy trước R3."""
    # Trường hợp đồng thời vi phạm R1, R2 và R3 -> phải dừng ở R1.
    low_items = [
        _make_candidate("a1", s_text_raw=0.1, s_clip_raw=0.1, s_final=0.51),
        _make_candidate("a2", s_text_raw=0.1, s_clip_raw=0.1, s_final=0.50),
    ]
    r1_first = check_abstain(
        low_items,
        qtype=QType.PROVENANCE,
        field_values={
            "a1": {"provenance_text": ""},
            "a2": {"provenance_text": "Museum"},
        },
    )
    assert r1_first.abstained is True
    assert r1_first.rule == "R1"
    assert r1_first.reason == REASON_LOW_SCORE

    # Trường hợp qua R1 và vi phạm R2 trên PROVENANCE -> dừng ở R2 trước khi tới R3.
    ambig_items = [
        _make_candidate("a1", s_text_raw=0.8, s_clip_raw=0.5, s_final=0.81),
        _make_candidate("a2", s_text_raw=0.7, s_clip_raw=0.4, s_final=0.79),
    ]
    r2_first = check_abstain(
        ambig_items,
        qtype=QType.PROVENANCE,
        field_values={
            "a1": {"provenance_text": "Bộ sưu tập A"},
            "a2": {"provenance_text": "Bộ sưu tập B"},
        },
    )
    assert r2_first.abstained is True
    assert r2_first.rule == "R2"
    assert r2_first.reason == REASON_AMBIGUOUS

    # Trường hợp qua R1, top-1 thiếu provenance nên R2 không kết luận mơ hồ -> R3 bắt MISSING_FIELD.
    r3_after_r2 = check_abstain(
        ambig_items,
        qtype=QType.PROVENANCE,
        field_values={
            "a1": {"provenance_text": None},
            "a2": {"provenance_text": "Bộ sưu tập B"},
        },
    )
    assert r3_after_r2.abstained is True
    assert r3_after_r2.rule == "R3"
    assert r3_after_r2.reason == REASON_MISSING_FIELD


def test_check_abstain_passes_all_rules_when_evidence_is_clear() -> None:
    """Khi R1, R2, R3 đều đạt, `check_abstain` cho phép sinh câu trả lời với trace hợp lệ."""
    items = [
        _make_candidate("a1", s_text_raw=0.85, s_clip_raw=0.35, s_final=0.90),
        _make_candidate("a2", s_text_raw=0.40, s_clip_raw=0.20, s_final=0.60),
    ]
    decision = check_abstain(
        items,
        qtype=QType.PROVENANCE,
        field_values={"a1": {"provenance_text": "Bought in Paris, 1920."}},
    )
    assert decision.abstained is False
    assert decision.reason == ""
    assert decision.rule == ""
    assert decision.trace == {
        "rule": "none",
        "qtype": QType.PROVENANCE,
        "enabled": True,
        "candidates": 2,
    }


def test_is_blank_treats_nan_as_missing() -> None:
    """Giá trị `NaN` (pandas đọc null thành NaN) phải được coi là thiếu dữ liệu."""
    assert _is_blank(float("nan")) is True
    assert _is_blank(None) is True
    assert _is_blank("") is True
    assert _is_blank("   ") is True
    assert _is_blank("oil on canvas") is False
    assert _is_blank(0) is False


def test_r3_treats_nan_field_value_as_missing() -> None:
    """R3 phải từ chối khi trường của top-1 là NaN thay vì None."""
    items = [_make_candidate("a1")]
    decision = check_r3_missing_field(
        items,
        qtype=QType.PROVENANCE,
        field_values={"a1": {"provenance_text": float("nan")}},
    )
    assert decision.abstained is True
    assert decision.reason == REASON_MISSING_FIELD


def test_abstain_cli_main_runs_without_gpu() -> None:
    """CLI `main` của `abstain.py` chạy được ở chế độ `--demo` mà không cần GPU hay model."""
    exit_code = main(["--demo"])
    assert exit_code == 0


def test_abstain_cli_main_accepts_qtype() -> None:
    """CLI `main` chạy với `--qtype` và trả về mã 0."""
    exit_code = main(["--qtype", QType.PROVENANCE])
    assert exit_code == 0
