"""Cổng từ chối trước khi sinh câu trả lời (SYSTEM_DESIGN §5.5).

Các luật chạy **theo thứ tự**, gặp luật đầu tiên khớp thì dừng:

| Luật | Điều kiện (giá trị khởi điểm) |
|---|---|
| R1 LOW_SCORE | `max_raw_text < τ_text (0.45)` **và** `max_raw_clip < τ_clip (0.24)`; với ảnh upload: `max_raw_img < τ_img (0.85)` và câu hỏi không thuộc VISUAL |
| R2 AMBIGUOUS | QType cần đúng 1 tác phẩm, `s_final[1]-s_final[2] < δ (0.05)` **và** giá trị trường tương ứng của top-1 và top-2 khác nhau |
| R3 MISSING_FIELD | QType=PROVENANCE mà top-1 không có `provenance_text`; QType=ARTIST_BIO mà không có bio |

Ngoại lệ:

- **LOCATION**: nếu `current_location` null thì câu trả lời đúng là "hiện
  không trưng bày" → **không** từ chối.
- **Ảnh upload**: nếu câu hỏi là VISUAL thì vẫn chạy caption/VQA trên chính
  ảnh upload (evidence ``IMG-U``); mọi câu hỏi metadata trong trường hợp này
  đều bị từ chối.

Toàn bộ hàm trong module này là **hàm thuần** — không cần GPU hay model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from artrag.pipeline.query import QType, SINGLE_ARTWORK_QTYPES

#: Lý do từ chối.
REASON_LOW_SCORE = "LOW_SCORE"
REASON_AMBIGUOUS = "AMBIGUOUS"
REASON_MISSING_FIELD = "MISSING_FIELD"
REASON_DISABLED = "DISABLED"

#: Ngưỡng khởi điểm (§5.5) — hiệu chỉnh trên tập dev, xem §8.4.
DEFAULT_TAU_TEXT = 0.45
DEFAULT_TAU_CLIP = 0.24
DEFAULT_TAU_IMG = 0.85
DEFAULT_DELTA = 0.05

#: Trường KB dùng cho luật R2, theo QType.
R2_FIELD_BY_QTYPE: dict[str, str] = {
    QType.ARTIST: "artist_name",
    QType.DATE: "creation_date",
    QType.MEDIUM: "technique",
    QType.LOCATION: "current_location",
    QType.PROVENANCE: "provenance_text",
}

#: Trường KB dùng cho luật R3, theo QType.
R3_FIELD_BY_QTYPE: dict[str, str] = {
    QType.PROVENANCE: "provenance_text",
    QType.ARTIST_BIO: "bio",
}

#: Câu từ chối chuẩn (khớp ``configs/prompts/grounded_vi_v1.txt``).
STANDARD_DECLINE_VI = (
    "Tôi không tìm thấy đủ bằng chứng trong kho dữ liệu để trả lời câu hỏi này."
)

#: Câu từ chối chuẩn tiếng Anh (prompt ``grounded_en_flan``).
STANDARD_DECLINE_EN = (
    "I could not find enough evidence in the collection to answer this question."
)


@dataclass
class AbstainDecision:
    """Kết quả kiểm tra cổng từ chối."""

    abstained: bool = False
    reason: str = ""
    detail: str = ""
    rule: str = ""
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi trace / JSON."""
        return {
            "abstained": self.abstained,
            "reason": self.reason,
            "detail": self.detail,
            "rule": self.rule,
            "trace": dict(self.trace),
        }


def _as_float(value: Any, default: float = 0.0) -> float:
    """Ép giá trị sang float; giá trị thiếu/không hợp lệ trả `default`."""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _field_value(record: Mapping[str, Any] | None, name: str) -> Any:
    """Lấy giá trị một trường trong record (dict hoặc object)."""
    if not record:
        return None
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _is_blank(value: Any) -> bool:
    """Giá trị null/rỗng/khoảng trắng coi như không có dữ liệu.

    ``NaN`` (do pandas đọc cột object có null thành ``float('nan')``) cũng
    được coi là thiếu dữ liệu — nếu không, R2/R3 sẽ so sánh giá trị nan với
    nhau và kết luận sai.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, float) and value != value:  # NaN
        return True
    return False


def max_raw_score(items: Sequence[Any], attribute: str) -> float:
    """Điểm raw lớn nhất theo thuộc tính (thiếu giá trị coi như 0)."""
    best = 0.0
    for item in items or []:
        value = _as_float(getattr(item, attribute, None), 0.0)
        if value > best:
            best = value
    return best


def final_scores(items: Sequence[Any]) -> list[float]:
    """Danh sách điểm cuối (`s_final`, fallback `s_fused`) theo thứ tự ứng viên."""
    scores: list[float] = []
    for item in items or []:
        value = getattr(item, "s_final", None)
        if value is None:
            value = getattr(item, "s_fused", None)
        scores.append(_as_float(value, 0.0))
    return scores


def r1_from_scalars(
    max_text: float,
    max_clip: float,
    qtype: str = "",
    tau_text: float = DEFAULT_TAU_TEXT,
    tau_clip: float = DEFAULT_TAU_CLIP,
    tau_img: float = DEFAULT_TAU_IMG,
    has_uploaded_image: bool = False,
    max_raw_img: float = 1.0,
) -> AbstainDecision:
    """R1 LOW_SCORE từ các điểm đã tính sẵn (dùng chung cho cổng và hiệu chỉnh offline)."""
    key = str(qtype or "").strip().upper()
    trace: dict[str, Any] = {
        "rule": "R1",
        "max_raw_text": max_text,
        "max_raw_clip": max_clip,
        "uploaded_image": bool(has_uploaded_image),
    }

    if has_uploaded_image:
        trace["max_raw_img"] = max_raw_img
        trace["tau_img"] = tau_img
        if key == QType.VISUAL:
            # Ngoại lệ ảnh upload: câu hỏi thị giác vẫn được trả lời từ
            # chính ảnh người dùng (evidence IMG-U).
            return AbstainDecision(trace=trace)
        if max_raw_img < tau_img:
            return AbstainDecision(
                abstained=True,
                reason=REASON_LOW_SCORE,
                rule="R1",
                detail=(
                    f"Điểm ảnh upload {max_raw_img:.3f} < τ_img {tau_img:.3f} "
                    f"và câu hỏi ({key or '-'}) không phải VISUAL."
                ),
                trace=trace,
            )
        return AbstainDecision(trace=trace)

    trace["tau_text"] = tau_text
    trace["tau_clip"] = tau_clip
    if max_text < tau_text and max_clip < tau_clip:
        return AbstainDecision(
            abstained=True,
            reason=REASON_LOW_SCORE,
            rule="R1",
            detail=(
                f"max_raw_text {max_text:.3f} < τ_text {tau_text:.3f} "
                f"và max_raw_clip {max_clip:.3f} < τ_clip {tau_clip:.3f}."
            ),
            trace=trace,
        )
    return AbstainDecision(trace=trace)


def check_r1_low_score(
    items: Sequence[Any],
    qtype: str = "",
    tau_text: float = DEFAULT_TAU_TEXT,
    tau_clip: float = DEFAULT_TAU_CLIP,
    tau_img: float = DEFAULT_TAU_IMG,
    has_uploaded_image: bool = False,
    max_raw_img: float = 1.0,
) -> AbstainDecision:
    """R1 LOW_SCORE — không có tác phẩm liên quan (§5.5)."""
    return r1_from_scalars(
        max_raw_score(items, "s_text_raw"),
        max_raw_score(items, "s_clip_raw"),
        qtype=qtype,
        tau_text=tau_text,
        tau_clip=tau_clip,
        tau_img=tau_img,
        has_uploaded_image=has_uploaded_image,
        max_raw_img=max_raw_img,
    )


def r2_from_scalars(
    qtype: str,
    n_items: int,
    gap: float | None,
    delta: float = DEFAULT_DELTA,
    top1_blank: bool = True,
    top2_blank: bool = True,
    values_equal: bool = False,
) -> AbstainDecision:
    """R2 AMBIGUOUS từ các đại lượng đã tính sẵn (khoảng cách s_final, trạng thái trường)."""
    key = str(qtype or "").strip().upper()
    field = R2_FIELD_BY_QTYPE.get(key, "")
    trace: dict[str, Any] = {
        "rule": "R2",
        "qtype": key,
        "field": field,
        "delta": delta,
        "applicable": key in SINGLE_ARTWORK_QTYPES,
    }
    if key not in SINGLE_ARTWORK_QTYPES:
        return AbstainDecision(trace=trace)
    if n_items < 2 or gap is None:
        return AbstainDecision(trace=trace)
    trace["gap"] = gap

    # Ngoại lệ LOCATION: `current_location` null nghĩa là tác phẩm "hiện
    # không trưng bày" → đây là câu trả lời đúng, không phải mơ hồ.
    if key == QType.LOCATION and top1_blank:
        trace["exception"] = "LOCATION_NOT_ON_VIEW"
        return AbstainDecision(trace=trace)

    if gap >= delta:
        return AbstainDecision(trace=trace)

    # Chỉ từ chối khi giá trị trường của top-1 và top-2 thực sự khác nhau.
    if not field:
        return AbstainDecision(trace=trace)
    if top1_blank or top2_blank:
        # Thiếu dữ liệu ở một trong hai tác phẩm → không đủ cơ sở coi là mơ hồ.
        return AbstainDecision(trace=trace)
    if values_equal:
        # Hai tác phẩm có cùng giá trị trường → câu hỏi vẫn trả lời được.
        return AbstainDecision(trace=trace)
    return AbstainDecision(
        abstained=True,
        reason=REASON_AMBIGUOUS,
        rule="R2",
        detail=(
            f"Chênh lệch s_final[1]-s_final[2] = {gap:.4f} < δ {delta:.3f} "
            f"và trường '{field}' của top-1/top-2 khác nhau."
        ),
        trace=trace,
    )


def _top_values(
    items: Sequence[Any],
    field: str,
    field_values: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[Any, Any]:
    """Giá trị trường của top-1 và top-2 (``None`` nếu thiếu ứng viên)."""
    values = field_values or {}
    out: list[Any] = []
    for index in range(2):
        if index < len(items or []):
            artwork_id = str(getattr(items[index], "artwork_id", ""))
            out.append(_field_value(values.get(artwork_id), field))
        else:
            out.append(None)
    return out[0], out[1]


def check_r2_ambiguous(
    items: Sequence[Any],
    qtype: str = "",
    delta: float = DEFAULT_DELTA,
    field_values: Mapping[str, Mapping[str, Any]] | None = None,
) -> AbstainDecision:
    """R2 AMBIGUOUS — không xác định được câu hỏi nói về tác phẩm nào (§5.5)."""
    key = str(qtype or "").strip().upper()
    field = R2_FIELD_BY_QTYPE.get(key, "")
    scores = final_scores(items)
    gap = scores[0] - scores[1] if len(scores) >= 2 else None
    top1, top2 = _top_values(items, field, field_values) if field else (None, None)
    decision = r2_from_scalars(
        key,
        len(items or []),
        gap,
        delta=delta,
        top1_blank=_is_blank(top1),
        top2_blank=_is_blank(top2),
        values_equal=(
            not _is_blank(top1)
            and not _is_blank(top2)
            and str(top1).strip() == str(top2).strip()
        ),
    )
    # Giữ nguyên các khoá trace chi tiết như trước khi refactor.
    if gap is not None and key in SINGLE_ARTWORK_QTYPES:
        if key == QType.LOCATION or (gap < delta and field):
            decision.trace["top1_value"] = top1
        if gap < delta and field and "exception" not in decision.trace:
            decision.trace["top2_value"] = top2
    return decision


def r3_from_scalars(
    qtype: str, n_items: int, top1_blank: bool = True
) -> AbstainDecision:
    """R3 MISSING_FIELD từ các đại lượng đã tính sẵn."""
    key = str(qtype or "").strip().upper()
    field = R3_FIELD_BY_QTYPE.get(key, "")
    trace: dict[str, Any] = {"rule": "R3", "qtype": key, "field": field}
    if not field:
        return AbstainDecision(trace=trace)
    if n_items <= 0:
        return AbstainDecision(
            abstained=True,
            reason=REASON_MISSING_FIELD,
            rule="R3",
            detail=f"Không có ứng viên nào để kiểm tra trường '{field}'.",
            trace=trace,
        )
    if top1_blank:
        return AbstainDecision(
            abstained=True,
            reason=REASON_MISSING_FIELD,
            rule="R3",
            detail=f"Tác phẩm top-1 không có trường '{field}'.",
            trace=trace,
        )
    return AbstainDecision(trace=trace)


def check_r3_missing_field(
    items: Sequence[Any],
    qtype: str = "",
    field_values: Mapping[str, Mapping[str, Any]] | None = None,
) -> AbstainDecision:
    """R3 MISSING_FIELD — kho không có thông tin cần thiết (§5.5)."""
    key = str(qtype or "").strip().upper()
    field = R3_FIELD_BY_QTYPE.get(key, "")
    value = None
    if field and items:
        top1_id = str(getattr(items[0], "artwork_id", ""))
        value = _field_value((field_values or {}).get(top1_id), field)
    decision = r3_from_scalars(key, len(items or []), top1_blank=_is_blank(value))
    if field and items:
        decision.trace["value"] = value
    return decision


def compute_gate_signals(
    items: Sequence[Any],
    qtype: str = "",
    field_values: Mapping[str, Mapping[str, Any]] | None = None,
    has_uploaded_image: bool = False,
    max_raw_img: float = 1.0,
) -> dict[str, Any]:
    """Đầu vào (số vô hướng/bool, JSON được) của cổng từ chối, độc lập với ngưỡng.

    Ghi vào trace để hiệu chỉnh τ_text/τ_clip/δ offline bằng
    :func:`decide_from_signals` mà không chạy lại model.
    """
    key = str(qtype or "").strip().upper()
    field2 = R2_FIELD_BY_QTYPE.get(key, "")
    field3 = R3_FIELD_BY_QTYPE.get(key, "")
    scores = final_scores(items)
    n = len(items or [])
    top1, top2 = _top_values(items, field2, field_values) if field2 else (None, None)
    r3_value = (
        _field_value((field_values or {}).get(str(getattr(items[0], "artwork_id", ""))), field3)
        if field3 and n
        else None
    )
    r3 = r3_from_scalars(key, n, top1_blank=_is_blank(r3_value))
    return {
        "qtype": key,
        "n_candidates": n,
        "max_raw_text": max_raw_score(items, "s_text_raw"),
        "max_raw_clip": max_raw_score(items, "s_clip_raw"),
        "has_uploaded_image": bool(has_uploaded_image),
        "max_raw_img": float(max_raw_img) if has_uploaded_image else None,
        "s_final_top1": scores[0] if n >= 1 else None,
        "s_final_top2": scores[1] if n >= 2 else None,
        "gap": (scores[0] - scores[1]) if n >= 2 else None,
        "r2_applicable": key in SINGLE_ARTWORK_QTYPES,
        "r2_field": field2,
        "r2_top1_blank": _is_blank(top1),
        "r2_top2_blank": _is_blank(top2),
        "r2_values_equal": (
            not _is_blank(top1)
            and not _is_blank(top2)
            and str(top1).strip() == str(top2).strip()
        ),
        "r3_applicable": bool(field3),
        "r3_missing": bool(r3.abstained),
    }


def decide_from_signals(
    signals: Mapping[str, Any],
    tau_text: float = DEFAULT_TAU_TEXT,
    tau_clip: float = DEFAULT_TAU_CLIP,
    tau_img: float = DEFAULT_TAU_IMG,
    delta: float = DEFAULT_DELTA,
) -> AbstainDecision:
    """Chạy R1 → R2 → R3 từ ``signals`` (kết quả của :func:`compute_gate_signals`)."""
    qtype = str(signals.get("qtype") or "")
    uploaded = bool(signals.get("has_uploaded_image"))
    decision = r1_from_scalars(
        _as_float(signals.get("max_raw_text")),
        _as_float(signals.get("max_raw_clip")),
        qtype=qtype,
        tau_text=tau_text,
        tau_clip=tau_clip,
        tau_img=tau_img,
        has_uploaded_image=uploaded,
        max_raw_img=_as_float(signals.get("max_raw_img"), 1.0),
    )
    if decision.abstained:
        return decision
    gap = signals.get("gap")
    decision = r2_from_scalars(
        qtype,
        int(signals.get("n_candidates") or 0),
        None if gap is None else _as_float(gap),
        delta=delta,
        top1_blank=bool(signals.get("r2_top1_blank", True)),
        top2_blank=bool(signals.get("r2_top2_blank", True)),
        values_equal=bool(signals.get("r2_values_equal", False)),
    )
    if decision.abstained:
        return decision
    if signals.get("r3_missing"):
        return r3_from_scalars(qtype, int(signals.get("n_candidates") or 0), top1_blank=True)
    return AbstainDecision(trace={"rule": "none", "qtype": qtype, "enabled": True})


def check_abstain(
    items: Sequence[Any],
    qtype: str = "",
    field_values: Mapping[str, Mapping[str, Any]] | None = None,
    tau_text: float = DEFAULT_TAU_TEXT,
    tau_clip: float = DEFAULT_TAU_CLIP,
    tau_img: float = DEFAULT_TAU_IMG,
    delta: float = DEFAULT_DELTA,
    enabled: bool = True,
    has_uploaded_image: bool = False,
    max_raw_img: float = 1.0,
) -> AbstainDecision:
    """Chạy lần lượt R1 → R2 → R3, dừng ở luật đầu tiên khớp (§5.5).

    Args:
        items: ứng viên sau rerank/fuse, có ``artwork_id`` và các điểm.
        qtype: loại câu hỏi đã phân loại.
        field_values: map ``artwork_id -> {field: value}`` lấy từ KB, dùng
            cho R2 (so sánh trường top-1/top-2) và R3 (kiểm tra trường top-1).
        has_uploaded_image: người dùng có upload ảnh hay không.
        max_raw_img: điểm raw của ảnh upload (chỉ dùng khi có ảnh upload).
    """
    if not enabled:
        return AbstainDecision(
            reason=REASON_DISABLED,
            detail="Cổng từ chối bị tắt bởi cấu hình.",
            trace={"rule": "none", "enabled": False},
        )

    decision = check_r1_low_score(
        items,
        qtype=qtype,
        tau_text=tau_text,
        tau_clip=tau_clip,
        tau_img=tau_img,
        has_uploaded_image=has_uploaded_image,
        max_raw_img=max_raw_img,
    )
    if decision.abstained:
        return decision

    decision = check_r2_ambiguous(
        items, qtype=qtype, delta=delta, field_values=field_values
    )
    if decision.abstained:
        return decision

    decision = check_r3_missing_field(items, qtype=qtype, field_values=field_values)
    if decision.abstained:
        return decision

    return AbstainDecision(
        trace={
            "rule": "none",
            "qtype": str(qtype or ""),
            "enabled": True,
            "candidates": len(items or []),
        }
    )


def load_field_values(
    cfg: Any, artwork_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Đọc các trường KB cần cho R2/R3 từ ``artworks.parquet``.

    Hàm này có I/O (đọc Parquet) nên orchestrator T5.5 gọi riêng, không nằm
    trong luồng hàm thuần ở trên. Trả ``{}`` nếu thiếu file/cột.
    """
    if not artwork_ids:
        return {}
    try:
        import pandas as pd  # noqa: PLC0415
        from artrag.config import paths  # noqa: PLC0415
    except ImportError:
        return {}

    kb_path = paths(cfg).kb / "artworks.parquet"
    if not kb_path.exists():
        return {}
    wanted = {str(value) for value in artwork_ids}
    columns = [
        "artwork_id",
        "artist_id",
        "artist_name",
        "creation_date",
        "technique",
        "current_location",
        "provenance_text",
    ]
    try:
        frame = pd.read_parquet(kb_path)
    except Exception:
        return {}
    available = [name for name in columns if name in frame.columns]
    if "artwork_id" not in available:
        return {}
    subset = frame.loc[frame["artwork_id"].isin(wanted), available]
    out: dict[str, dict[str, Any]] = {
        str(record.get("artwork_id") or ""): record
        for record in subset.to_dict("records")
    }

    # Bio nằm ở artists.parquet, join theo artist_id cho luật R3 ARTIST_BIO.
    artist_path = paths(cfg).kb / "artists.parquet"
    if artist_path.exists():
        try:
            artists = pd.read_parquet(artist_path)
        except Exception:
            artists = None
        if artists is not None and "artist_id" in artists.columns:
            bio_column = next(
                (name for name in ("bio", "text", "cma_bio") if name in artists.columns),
                None,
            )
            if bio_column:
                artist_ids = {
                    str(record.get("artist_id") or "")
                    for record in out.values()
                    if record.get("artist_id")
                }
                selected = artists.loc[
                    artists["artist_id"].isin(artist_ids), ["artist_id", bio_column]
                ]
                bio_by_id = {
                    str(record["artist_id"]): record[bio_column]
                    for record in selected.to_dict("records")
                }
                for record in out.values():
                    artist_id = str(record.get("artist_id") or "")
                    bio = bio_by_id.get(artist_id)
                    if bio and str(bio).strip():
                        record["bio"] = bio
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI nhỏ để demo cổng từ chối (không dùng GPU/model)."""
    parser = argparse.ArgumentParser(
        description="Kiểm tra cổng từ chối trước khi sinh theo SYSTEM_DESIGN §5.5."
    )
    parser.add_argument("--qtype", default="GENERAL", help="Loại câu hỏi.")
    parser.add_argument(
        "--demo", action="store_true", help="Chạy các ví dụ có sẵn."
    )
    args = parser.parse_args(argv)

    def candidate(artwork_id: str, text: float, clip: float, final: float):
        return argparse.Namespace(
            artwork_id=artwork_id,
            s_text_raw=text,
            s_clip_raw=clip,
            s_final=final,
        )

    low = [candidate("cma-1", 0.1, 0.1, 0.1)]
    good = [candidate("cma-1", 0.8, 0.7, 0.9), candidate("cma-2", 0.7, 0.6, 0.89)]
    field_values = {
        "cma-1": {"technique": "oil on canvas", "provenance_text": "Gift, 1927"},
        "cma-2": {"technique": "watercolor", "provenance_text": "Purchase, 1930"},
    }
    if args.demo:
        cases = [
            ("R1 low score", low, "GENERAL", {}, False, 1.0),
            ("R2 ambiguous", good, "MEDIUM", field_values, False, 1.0),
            ("R3 missing", good[:1], "PROVENANCE", {}, False, 1.0),
            ("upload visual", [], "VISUAL", {}, True, 0.1),
            ("upload metadata", [], "DATE", {}, True, 0.1),
        ]
        for name, items, qtype, values, uploaded, image_score in cases:
            decision = check_abstain(
                items,
                qtype=qtype,
                field_values=values,
                has_uploaded_image=uploaded,
                max_raw_img=image_score,
            )
            print(name, "->", decision.to_dict())
        return 0

    result = check_abstain([], qtype=args.qtype)
    print(result.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
