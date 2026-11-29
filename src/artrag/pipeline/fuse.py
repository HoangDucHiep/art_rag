"""Fuse: hop nhat diem hai nhanh truy xuat (SYSTEM_DESIGN 5.3).

Toan bo file nay la **ham thuan** (khong can GPU, khong can model) -> test duoc
ngay. Cac ham chinh:

1. ``minmax_normalize`` - chuan hoa min-max trong mot danh sach diem.
2. ``rrf_score`` - Reciprocal Rank Fusion: ``sum 1/(k + rank)``.
3. ``branch_weights`` - lay trong so nhanh theo QType tu config.
4. ``propagate_bio`` - lan diem chunk ``artist_bio`` sang cac tac pham cua
   cung hoa si, nhan he so ``bio_propagation``.
5. ``fuse`` - hop nhat hai nhanh thanh diem ``s_fused`` cap tac pham.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from artrag.config import Config
from artrag.errors import ConfigError

#: Hang so chuan hoa RRF mac dinh (cong thuc kinh dien cua Cormack et al.).
DEFAULT_RRF_K = 60

#: Trong so mac dinh khi khong tim thay cau hinh cho QType.
DEFAULT_BRANCH_WEIGHTS = (0.5, 0.5)


class FuseError(ConfigError):
    """Loi khi tham so cua fuse khong hop le."""


# ---------------------------------------------------------------------------
# Diem va nhanh
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchHit:
    """Mot ket qua trai tu mot nhanh truy xuat.

    - ``artwork_id``: id tac pham (``cma-...``).
    - ``score``: diem raw (cosine) cua nhanh.
    - ``rank``: thu tu trong danh sach ket qua cua nhanh (1 = tot nhat).
    - ``chunk_id``: chunk tot nhat cua tac pham (chi nhanh văn ban).
    """

    artwork_id: str
    score: float
    rank: int = 0
    chunk_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Chuyen sang dict de ghi vao trace / JSON."""
        return {
            "artwork_id": self.artwork_id,
            "score": self.score,
            "rank": self.rank,
            "chunk_id": self.chunk_id,
        }


@dataclass
class FusedCandidate:
    """Ket qua hop nhat cho mot tac pham.

    - ``artwork_id``: id tac pham.
    - ``s_fused``: diem da chuan hoa va ghep trong so (dung de xep hang).
    - ``s_clip_raw`` / ``s_text_raw``: diem raw cua tung nhanh (de gate
      abstention, theo 5.3 "Giu lai diem raw").
    - ``s_clip_norm`` / ``s_text_norm``: diem da chuan hoa cua tung nhanh.
    - ``rank_clip`` / ``rank_text``: thu tu cua tac pham trong tung nhanh.
    - ``title_boost``: muc tang dieu chinh do khop tieu de.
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
        """Chuyen sang dict de ghi vao trace / JSON."""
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
# Chuan hoa
# ---------------------------------------------------------------------------


def minmax_normalize(scores: Sequence[float]) -> list[float]:
    """Chuan hoa min-max mot danh sach diem ve [0, 1].

    - Danh sach rong -> ``[]``.
    - Chi mot phan tu -> ``[1.0]`` (khong chia cho 0).
    - Tat ca phan tu bang nhau -> gan ``[1.0] ... [1.0]`` (khong chia cho 0);
      nho rat quan trong vi truong hop nay xay ra khi nhanh chi tra ve mot
      ket qua duy nhat.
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
    """Diem Reciprocal Rank Fusion: ``sum 1/(k + rank)``.

    ``k`` phai > 0. ``rank`` bat buoc >= 1.
    """
    if k < 1:
        raise FuseError(f"He so RRF phai lon hon 0, nhan {k}.")
    total = 0.0
    for rank in ranks:
        if rank < 1:
            raise FuseError(f"Rank RRF phai lon hon 0, nhan {rank}.")
        total += 1.0 / (k + rank)
    return total


# ---------------------------------------------------------------------------
# Trong so nhanh theo QType
# ---------------------------------------------------------------------------


def branch_weights(
    qtype: str,
    weights: Mapping[str, Sequence[float]] | None = None,
    default: Sequence[float] = DEFAULT_BRANCH_WEIGHTS,
) -> tuple[float, float]:
    """Tra ve trong so (nhanh anh, nhanh van ban) theo QType.

    - ``weights``: bang config ``retrieval.branch_weights``; khoa ``default_meta``
      la trong so dung chung cho cac QType khong duoc liet ke.
    - QType khong co trong bang -> ``default``.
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
    """Ep mot gia tri trong so thanh cap (float, float) hop le."""
    try:
        items = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise FuseError(f"Trong so nhanh '{label}' khong phai la danh sach so.") from exc
    if len(items) != 2:
        raise FuseError(
            f"Trong so nhanh '{label}' phai co dung 2 gia tri, nhan {len(items)}."
        )
    total = items[0] + items[1]
    if total <= 0:
        raise FuseError(f"Trong so nhanh '{label}' phai co tong lon hon 0.")
    return items[0] / total, items[1] / total


def weights_from_config(cfg: Config | None) -> dict[str, Sequence[float]]:
    """Doc bang trong so nhanh tu config ``retrieval.branch_weights``."""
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
# Lan truyen bio
# ---------------------------------------------------------------------------


def propagate_bio(
    text_hits: Sequence[BranchHit],
    bio_scores: Mapping[str, float],
    artist_of_artwork: Mapping[str, str],
    factor: float = 0.8,
) -> list[BranchHit]:
    """Lan diem chunk ``artist_bio`` sang cac tac pham cua cung hoa si.

    Chunk ``artist_bio`` khong gan artwork (chi gan artist), nen diem cua no
    duoc "lan" sang moi tac pham cua hoa si do voi he so ``factor``
    (``bio_propagation`` mac dinh 0.8 theo 5.3).

    - ``bio_scores``: ``artist_id -> diem chunk bio tot nhat`` cua hoa si.
    - ``artist_of_artwork``: ``artwork_id -> artist_id`` (tu KB).
    - Diem moi = max(diem cua tac pham, diem_bio * factor).
    - Chi cac tac pham **da co** trong nhanh van ban moi duoc xet; day khong
      phai la nguon ung vien moi, ma chi la diem nang cao them.
    - ``factor`` phai trong khoang [0, 1].
    """
    if not 0.0 <= factor <= 1.0:
        raise FuseError(f"He so lan truyen bio phai trong [0, 1], nhan {factor}.")
    if not bio_scores or not artist_of_artwork:
        return list(text_hits)

    # artist_id -> diem bio lon nhat
    best_bio: dict[str, float] = {}
    for artist_id, score in bio_scores.items():
        key = str(artist_id)
        value = float(score)
        if value > best_bio.get(key, float("-inf")):
            best_bio[key] = value

    # artwork_id -> diem bio * factor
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
    """Hop nhat hai nhanh thanh danh sach ung vien cap tac pham (5.3).

    - ``method='minmax'`` (mac dinh): chuan hoa min-max **rieng trong tung
      nhanh** (tac pham khong co mat o nhanh nao thi nhan 0), roi
      ``s_fused = w_clip * n_clip + w_text * n_text + title_boost``.
    - ``method='rrf'`` (ablation): ``s_fused = sum 1/(k + rank)`` cua cac nhanh
      ma tac pham xuat hien, chua chia lai cho trong so.
    - Diem raw cua tung nhanh luon duoc giu lai (``s_clip_raw``/``s_text_raw``)
      de gate abstention dung diem raw (5.3).
    - Ket qua tra ve theo ``s_fused`` giam dan (tie: ``artwork_id`` tang dan
      de ket qua co dinh).
    """
    mode = str(method or "minmax").strip().lower()
    if mode not in ("minmax", "rrf"):
        raise FuseError(f"Phep hop nhat khong hop le: {method!r}.")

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
    """Chuyen danh sach hit thanh map theo artwork_id, gan rank neu chua co."""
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
            # Trung artwork_id: giu diem tot nhat va rank nho nhat.
            if float(hit.score) > existing.score:
                out[key] = BranchHit(
                    artwork_id=key,
                    score=float(hit.score),
                    rank=min(existing.rank, rank),
                    chunk_id=hit.chunk_id or existing.chunk_id,
                )
    return out


def _normalize_map(mapping: Mapping[str, BranchHit], label: str) -> dict[str, float]:
    """Chuan hoa min-max cac diem trong mot nhanh."""
    if not mapping:
        return {}
    keys = list(mapping)
    values = [mapping[key].score for key in keys]
    normalized = minmax_normalize(values)
    return dict(zip(keys, normalized))


# ---------------------------------------------------------------------------
# API dua tren config
# ---------------------------------------------------------------------------


def fuse_from_config(
    cfg: Config | None,
    clip_hits: Sequence[BranchHit],
    text_hits: Sequence[BranchHit],
    qtype: str = "",
    title_artwork_id: str | None = None,
) -> list[FusedCandidate]:
    """Hop nhat theo tham so lay tu config (``retrieval.*``).

    Doc: ``retrieval.fuse`` (minmax|rrf), ``retrieval.branch_weights``,
    ``retrieval.title_boost`` va ``query.enable_title_boost``.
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
        description="Hop nhat diem hai nhanh truy xuat (minmax / RRF).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fuse_parser = sub.add_parser("fuse", help="hop nhat hai danh sach nhanh")
    fuse_parser.add_argument(
        "--clip",
        nargs="*",
        default=[],
        metavar="ARTWORK_ID:SCORE",
        help="ket qua nhanh CLIP, vd cma-1:0.31 cma-2:0.27",
    )
    fuse_parser.add_argument(
        "--text",
        nargs="*",
        default=[],
        metavar="ARTWORK_ID:SCORE",
        help="ket qua nhanh van ban (BGE-M3), vd cma-3:0.72",
    )
    fuse_parser.add_argument("--qtype", default="", help="loai cau hoi (xem QType)")
    fuse_parser.add_argument(
        "--method",
        default=None,
        help="minmax (mac dinh) | rrf; ghi de config retrieval.fuse",
    )
    fuse_parser.add_argument(
        "--profile", default=None, help="profile config (mac dinh: local)"
    )
    fuse_parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="ghi de config, vd --set retrieval.fuse=rrf",
    )
    fuse_parser.add_argument("--top", type=int, default=20, help="so ket qua in ra")

    return parser


def _parse_hits(values: Sequence[str]) -> list[BranchHit]:
    """Parse danh sach `artwork_id:score` thanh BranchHit."""
    hits: list[BranchHit] = []
    for index, raw in enumerate(values, start=1):
        item = str(raw).strip()
        if not item:
            continue
        if ":" not in item:
            raise FuseError(f"Khong parse duoc ket qua '{item}' (can 'artwork_id:score').")
        artwork_id, _, score_text = item.partition(":")
        try:
            score = float(score_text)
        except ValueError as exc:
            raise FuseError(f"Diem khong hop le trong '{item}'.") from exc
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
