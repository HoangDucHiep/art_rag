"""Fuse: hợp nhất điểm hai nhánh truy xuất (SYSTEM_DESIGN 5.3).

Toàn bo file này là **hàm thuần** (không cần GPU, không cần model) -> test được
ngay. Các hàm chính:

1. ``minmax_normalize`` - chuẩn hóa min-max trong một danh sách điểm.
2. ``rrf_score`` - Reciprocal Rank Fusion: ``sum 1/(k + rank)``.
3. ``branch_weights`` - lấy trọng số nhánh theo QType từ config.
4. ``propagate_bio`` - lan điểm chunk ``artist_bio`` sang các tác phẩm của
   cùng họa sĩ, nhận hệ số ``bio_propagation``.
5. ``fuse`` - hợp nhất hai nhánh thành điểm ``s_fused`` cấp tác phẩm.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from artrag.config import Config
from artrag.errors import ConfigError

#: Hằng số chuẩn hóa RRF mặc định (công thức kinh điện của Cormack et al.).
DEFAULT_RRF_K = 60

#: Trọng số mặc định khi không tìm thấy cấu hình cho QType.
DEFAULT_BRANCH_WEIGHTS = (0.5, 0.5)


class FuseError(ConfigError):
    """Lỗi khi tham số của fuse không hợp lệ."""


# ---------------------------------------------------------------------------
# Điểm và nhánh
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchHit:
    """Một kết quả trái từ một nhánh truy xuất.

    - ``artwork_id``: id tác phẩm (``cma-...``).
    - ``score``: điểm raw (cosine) của nhánh.
    - ``rank``: thứ tự trong danh sách kết quả của nhánh (1 = tốt nhất).
    - ``chunk_id``: chunk tốt nhất của tác phẩm (chỉ nhánh văn bản).
    """

    artwork_id: str
    score: float
    rank: int = 0
    chunk_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi vào trace / JSON."""
        return {
            "artwork_id": self.artwork_id,
            "score": self.score,
            "rank": self.rank,
            "chunk_id": self.chunk_id,
        }


@dataclass
class FusedCandidate:
    """Kết quả hợp nhất cho một tác phẩm.

    - ``artwork_id``: id tác phẩm.
    - ``s_fused``: điểm đã chuẩn hóa và ghép trọng số (dùng để xếp hạng).
    - ``s_clip_raw`` / ``s_text_raw``: điểm raw của từng nhánh (để gate
      abstention, theo 5.3 "Giữ lại điểm raw").
    - ``s_clip_norm`` / ``s_text_norm``: điểm đã chuẩn hóa của từng nhánh.
    - ``rank_clip`` / ``rank_text``: thứ tự của tác phẩm trong từng nhánh.
    - ``title_boost``: mức tăng điều chính độ khớp tiêu đề.
    """

    artwork_id: str
    s_fused: float = 0.0
    s_clip_raw: float | None = None
    s_text_raw: float | None = None
    s_clip_norm: float = 0.0
    s_text_norm: float = 0.0
    rank_clip: int | None = None
    rank_text: int | None = None
    chunk_id: str | None = None
    title_boost: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi vào trace / JSON."""
        return {
            "artwork_id": self.artwork_id,
            "s_fused": self.s_fused,
            "s_clip_raw": self.s_clip_raw,
            "s_text_raw": self.s_text_raw,
            "s_clip_norm": self.s_clip_norm,
            "s_text_norm": self.s_text_norm,
            "rank_clip": self.rank_clip,
            "rank_text": self.rank_text,
            "chunk_id": self.chunk_id,
            "title_boost": self.title_boost,
        }


# ---------------------------------------------------------------------------
# Chuẩn hóa
# ---------------------------------------------------------------------------


def minmax_normalize(scores: Sequence[float]) -> list[float]:
    """Chuẩn hóa min-max một danh sách điểm về [0, 1].

    - Danh sách rỗng -> ``[]``.
    - Chỉ một phần từ -> ``[1.0]`` (không chia cho 0).
    - Tất cả phần tử bằng nhau -> gán ``[1.0] ... [1.0]`` (không chia cho 0);
      nhỏ rất quan trọng vì trường hợp này xảy ra khi nhánh chỉ trả về một
      kết quả duy nhất.
    """
    values = [float(item) for item in scores]
    if not values:
        return []

    lowest = min(values)
    highest = max(values)
    span = highest - lowest
    if span <= 0.0:
        return [1.0 for _ in values]
    return [(item - lowest) / span for item in values]


def rrf_score(ranks: Iterable[int], k: int = DEFAULT_RRF_K) -> float:
    """Điểm Reciprocal Rank Fusion: ``sum 1/(k + rank)``.

    ``k`` phải > 0. ``rank`` bắt buộc >= 1.
    """
    if k < 1:
        raise FuseError(f"hệ số RRF phải lớn hơn 0, nhận {k}.")
    total = 0.0
    for rank in ranks:
        if rank < 1:
            raise FuseError(f"Rank RRF phải lớn hơn 0, nhận {rank}.")
        total += 1.0 / (k + rank)
    return total


# ---------------------------------------------------------------------------
# Trọng số nhánh theo QType
# ---------------------------------------------------------------------------


def branch_weights(
    qtype: str,
    weights: Mapping[str, Sequence[float]] | None = None,
    default: Sequence[float] = DEFAULT_BRANCH_WEIGHTS,
) -> tuple[float, float]:
    """Trả về trọng số (nhánh ảnh, nhánh văn bản) theo QType.

    - ``weights``: bằng config ``retrieval.branch_weights``; khoá ``default_meta``
      là trọng số dùng chung cho các QType không được liệt kê.
    - QType không có trong bảng -> ``default``.
    """
    fallback = _coerce_weights(default, "default")
    if not weights:
        return fallback

    key = str(qtype or "").strip()
    if key in weights:
        return _coerce_weights(weights[key], key)
    if "default_meta" in weights:
        return _coerce_weights(weights["default_meta"], "default_meta")
    return fallback


def _coerce_weights(value: Sequence[float], label: str) -> tuple[float, float]:
    """Ép một giá trị trọng số thành cấp (float, float) hợp lệ."""
    try:
        items = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise FuseError(f"Trọng số nhánh '{label}' không phải là danh sách số.") from exc
    if len(items) != 2:
        raise FuseError(
            f"Trọng số nhánh '{label}' phải có đúng 2 giá trị, nhận {len(items)}."
        )
    total = items[0] + items[1]
    if total <= 0:
        raise FuseError(f"Trọng số nhánh '{label}' phải có tổng lớn hơn 0.")
    return items[0] / total, items[1] / total


def weights_from_config(cfg: Config | None) -> dict[str, Sequence[float]]:
    """Đọc bảng trọng số nhánh từ config ``retrieval.branch_weights``."""
    if cfg is None:
        return {}
    raw = cfg.get("retrieval.branch_weights", None)
    if raw is None:
        return {}
    if isinstance(raw, Config):
        raw = raw.raw
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Sequence[float]] = {}
    for key, value in raw.items():
        if isinstance(value, (list, tuple)):
            out[str(key)] = [float(item) for item in value]
    return out


# ---------------------------------------------------------------------------
# Lan truyền bio
# ---------------------------------------------------------------------------


def propagate_bio(
    text_hits: Sequence[BranchHit],
    bio_scores: Mapping[str, float],
    artist_of_artwork: Mapping[str, str],
    factor: float = 0.8,
) -> list[BranchHit]:
    """Lan điểm chunk ``artist_bio`` sang các tác phẩm của cùng họa sĩ.

    Chunk ``artist_bio`` không gán artwork (chỉ gán artist), nên điểm của nó
    được "lan" sang mỗi tác phẩm của họa sĩ nhờ hệ số ``factor``
    (``bio_propagation`` mặc định 0.8 theo 5.3).

    - ``bio_scores``: ``artist_id -> điểm chunk bio tốt nhất`` của họa sĩ.
    - ``artist_of_artwork``: ``artwork_id -> artist_id`` (từ KB).
    - Điểm mới = max(điểm của tác phẩm, điểm_bio * factor).
    - Chỉ các tác phẩm **đã có** trong nhánh văn bản mới được xét; đây không
      phải là nguồn ứng viên mới, mà chỉ là điểm nâng cao thêm.
    - ``factor`` phải trong khoảng [0, 1].
    """
    if not 0.0 <= factor <= 1.0:
        raise FuseError(f"Hệ số lan truyền bio phải trong [0, 1], nhận {factor}.")
    if not bio_scores or not artist_of_artwork:
        return list(text_hits)

    # artist_id -> điểm bio lớn nhất
    best_bio: dict[str, float] = {}
    for artist_id, score in bio_scores.items():
        key = str(artist_id)
        value = float(score)
        if value > best_bio.get(key, float("-inf")):
            best_bio[key] = value

    # artwork_id -> điểm bio * factor
    boosted: dict[str, float] = {}
    for artwork_id, artist_id in artist_of_artwork.items():
        bio = best_bio.get(str(artist_id))
        if bio is None:
            continue
        candidate = bio * factor
        current = boosted.get(str(artwork_id))
        if current is None or candidate > current:
            boosted[str(artwork_id)] = candidate

    out: list[BranchHit] = []
    for hit in text_hits:
        new_score = max(hit.score, boosted.get(hit.artwork_id, hit.score))
        if new_score == hit.score:
            out.append(hit)
        else:
            out.append(
                BranchHit(
                    artwork_id=hit.artwork_id,
                    score=new_score,
                    rank=hit.rank,
                    chunk_id=hit.chunk_id,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Fuse
# ---------------------------------------------------------------------------


def fuse(
    clip_hits: Sequence[BranchHit],
    text_hits: Sequence[BranchHit],
    qtype: str = "",
    method: str = "minmax",
    weights: Mapping[str, Sequence[float]] | None = None,
    title_boost: float = 0.0,
    title_artwork_id: str | None = None,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[FusedCandidate]:
    """Hợp nhất hai nhánh thành danh sách ứng viên cấp tác phẩm (5.3).

    - ``method='minmax'`` (mặc định): chuẩn hóa min-max **riêng trong từng
      nhánh** (tác phẩm không có mặt ở nhánh nào thì nhận 0), rồi
      ``s_fused = w_clip * n_clip + w_text * n_text + title_boost``.
    - ``method='rrf'`` (ablation): ``s_fused = sum 1/(k + rank)`` của các nhánh
      mà tác phẩm xuất hiện, chưa chia lại cho trọng số.
    - điểm raw của từng nhánh luôn được giữ lại (``s_clip_raw``/``s_text_raw``)
      để gate abstention dùng điểm raw (5.3).
    - Kết quả trả về theo ``s_fused`` giảm dần (tie: ``artwork_id`` tăng dần
      để kết quả có định).
    """
    mode = str(method or "minmax").strip().lower()
    if mode not in ("minmax", "rrf"):
        raise FuseError(f"Phép hợp nhất không hợp lệ: {method!r}.")

    w_clip, w_text = branch_weights(qtype, weights)

    clip_map = _ordered_map(clip_hits)
    text_map = _ordered_map(text_hits)

    clip_norm = _normalize_map(clip_map, "clip")
    text_norm = _normalize_map(text_map, "text")

    artwork_ids = set(clip_map) | set(text_map)

    results: list[FusedCandidate] = []
    for artwork_id in artwork_ids:
        clip_hit = clip_map.get(artwork_id)
        text_hit = text_map.get(artwork_id)

        if mode == "rrf":
            ranks = []
            if clip_hit is not None:
                ranks.append(clip_hit.rank)
            if text_hit is not None:
                ranks.append(text_hit.rank)
            s_fused = rrf_score(ranks, k=rrf_k)
        else:
            s_fused = (
                w_clip * clip_norm.get(artwork_id, 0.0)
                + w_text * text_norm.get(artwork_id, 0.0)
            )

        boost = 0.0
        if title_artwork_id and artwork_id == title_artwork_id:
            boost = float(title_boost)
        s_fused += boost

        results.append(
            FusedCandidate(
                artwork_id=artwork_id,
                s_fused=s_fused,
                s_clip_raw=clip_hit.score if clip_hit else None,
                s_text_raw=text_hit.score if text_hit else None,
                s_clip_norm=clip_norm.get(artwork_id, 0.0),
                s_text_norm=text_norm.get(artwork_id, 0.0),
                rank_clip=clip_hit.rank if clip_hit else None,
                rank_text=text_hit.rank if text_hit else None,
                chunk_id=text_hit.chunk_id if text_hit else None,
                title_boost=boost,
            )
        )

    results.sort(key=lambda item: (-item.s_fused, item.artwork_id))
    return results


def _ordered_map(hits: Sequence[BranchHit]) -> dict[str, BranchHit]:
    """Chuyển danh sách hit thành map theo artwork_id, gán rank nếu chưa có."""
    out: dict[str, BranchHit] = {}
    for index, hit in enumerate(hits, start=1):
        key = str(hit.artwork_id)
        rank = hit.rank if hit.rank and hit.rank > 0 else index
        existing = out.get(key)
        if existing is None:
            out[key] = BranchHit(
                artwork_id=key,
                score=float(hit.score),
                rank=rank,
                chunk_id=hit.chunk_id,
            )
        else:
            # Trung artwork_id: giữ điểm tốt nhất và rank nhỏ nhất.
            if float(hit.score) > existing.score:
                out[key] = BranchHit(
                    artwork_id=key,
                    score=float(hit.score),
                    rank=min(existing.rank, rank),
                    chunk_id=hit.chunk_id or existing.chunk_id,
                )
    return out


def _normalize_map(mapping: Mapping[str, BranchHit], label: str) -> dict[str, float]:
    """chuẩn hóa min-max các điểm trong một nhánh."""
    if not mapping:
        return {}
    keys = list(mapping)
    values = [mapping[key].score for key in keys]
    normalized = minmax_normalize(values)
    return dict(zip(keys, normalized))


# ---------------------------------------------------------------------------
# API đưa trên config
# ---------------------------------------------------------------------------


def fuse_from_config(
    cfg: Config | None,
    clip_hits: Sequence[BranchHit],
    text_hits: Sequence[BranchHit],
    qtype: str = "",
    title_artwork_id: str | None = None,
) -> list[FusedCandidate]:
    """hợp nhất theo tham số lấy từ config (``retrieval.*``).

    Doc: ``retrieval.fuse`` (minmax|rrf), ``retrieval.branch_weights``,
    ``retrieval.title_boost`` và ``query.enable_title_boost``.
    """
    if cfg is None:
        from artrag.config import load_config  # noqa: PLC0415

        cfg = load_config()

    method = str(cfg.get("retrieval.fuse", "minmax"))
    weights = weights_from_config(cfg)
    boost = float(cfg.get("query.title_boost", 0.0) or 0.0)
    if not bool(cfg.get("query.enable_title_boost", True)):
        boost = 0.0
    rrf_k = int(cfg.get("retrieval.rrf_k", DEFAULT_RRF_K) or DEFAULT_RRF_K)
    return fuse(
        clip_hits=clip_hits,
        text_hits=text_hits,
        qtype=qtype,
        method=method,
        weights=weights,
        title_boost=boost,
        title_artwork_id=title_artwork_id,
        rrf_k=rrf_k,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Bộ tham số cho `python -m artrag.pipeline.fuse`."""
    parser = argparse.ArgumentParser(
        prog="python -m artrag.pipeline.fuse",
        description="hợp nhất điểm hai nhánh truy xuất (minmax / RRF).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fuse_parser = sub.add_parser("fuse", help="hợp nhất hai danh sách nhánh")
    fuse_parser.add_argument(
        "--clip",
        nargs="*",
        default=[],
        metavar="ARTWORK_ID:SCORE",
        help="kết quả nhánh CLIP, vd cma-1:0.31 cma-2:0.27",
    )
    fuse_parser.add_argument(
        "--text",
        nargs="*",
        default=[],
        metavar="ARTWORK_ID:SCORE",
        help="kết quả nhánh văn bản (BGE-M3), vd cma-3:0.72",
    )
    fuse_parser.add_argument("--qtype", default="", help="loại câu hỏi (xem QType)")
    fuse_parser.add_argument(
        "--method",
        default=None,
        help="minmax (mặc định) | rrf; ghi đè config retrieval.fuse",
    )
    fuse_parser.add_argument(
        "--profile", default=None, help="profile config (mặc định: local)"
    )
    fuse_parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="ghi đè config, vd. --set retrieval.fuse=rrf",
    )
    fuse_parser.add_argument("--top", type=int, default=20, help="số kết quả in ra")

    return parser


def _parse_hits(values: Sequence[str]) -> list[BranchHit]:
    """Parse danh sách `artwork_id:score` thành BranchHit."""
    hits: list[BranchHit] = []
    for index, raw in enumerate(values, start=1):
        item = str(raw).strip()
        if not item:
            continue
        if ":" not in item:
            raise FuseError(f"Không parse được kết quả '{item}' (can 'artwork_id:score').")
        artwork_id, _, score_text = item.partition(":")
        try:
            score = float(score_text)
        except ValueError as exc:
            raise FuseError(f"Điểm không hợp lệ trong '{item}'.") from exc
        hits.append(
            BranchHit(
                artwork_id=artwork_id.strip(),
                score=score,
                rank=index,
            )
        )
    return hits


def main(argv: list[str] | None = None) -> int:
    """Điểm vào của `python -m artrag.pipeline.fuse`."""
    args = build_arg_parser().parse_args(argv)
    from artrag.config import load_config  # noqa: PLC0415

    cfg = load_config(profile=args.profile, overrides=args.overrides)
    method = args.method or str(cfg.get("retrieval.fuse", "minmax"))
    results = fuse(
        clip_hits=_parse_hits(args.clip),
        text_hits=_parse_hits(args.text),
        qtype=args.qtype,
        method=method,
        weights=weights_from_config(cfg),
        title_boost=float(cfg.get("query.title_boost", 0.0) or 0.0),
    )
    print(f"Fuse ({method}, qtype={args.qtype or '-'})")
    for rank, item in enumerate(results[: max(1, int(args.top))], start=1):
        clip_raw = "-" if item.s_clip_raw is None else f"{item.s_clip_raw:.4f}"
        text_raw = "-" if item.s_text_raw is None else f"{item.s_text_raw:.4f}"
        print(
            f"{rank:>3}  {item.artwork_id:<14}  s_fused={item.s_fused:.4f}  "
            f"s_clip={clip_raw}  s_text={text_raw}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
