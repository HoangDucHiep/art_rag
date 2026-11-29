"""Retriever lai: CLIP + BGE-M3 -> fuse (SYSTEM_DESIGN 5.3).

File nay ghep hai nhanh truy xuat va hop nhat bang `artrag.pipeline.fuse`:

1. **Nhanh A** — CLIP text->image: encode `clip_text` -> FAISS anh -> top `n_clip`.
   Neu co **anh upload** thi nhanh A' (CLIP image->image) thay theo nhanh A.
2. **Nhanh B** — BGE-M3 -> chunks: encode **cau hoi goc** (BGE-M3 da ngon ngu
   nen khong can dich) -> top `n_text` chunk -> gom ve cap tac pham
   (`s_text(a) = max` diem cac chunk cua tac pham a).
3. Chunk `artist_bio` (khong gan artwork) duoc **lan truyen** sang cac tac pham
   cua cung hoa si voi he so `bio_propagation`.
4. **Fuse** cap tac pham -> `s_fused`, lay top `top_n`.

Ke mot index thi co the tra ra nhieu chunk cua cung mot tac pham; ham nay gom
ve cap tac pham va giu chunk tot nhat.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from artrag.config import Config, load_config
from artrag.errors import ArtragError
from artrag.pipeline.fuse import (
    BranchHit,
    FusedCandidate,
    fuse_from_config,
    propagate_bio,
    weights_from_config,
)

#: Khoi chunk `artist_bio` (khong gan artwork, chi gan artist).
BIO_FIELD = "artist_bio"


@dataclass
class RetrievedItem:
    """Mot tac pham sau khi gom tu hai nhanh va fuse.

    - ``s_clip_raw`` / ``s_text_raw``: diem raw (cosine) cua tung nhanh.
    - ``s_fused``: diem da chuẩn hoa va ghep trong so.
    - ``bio_score``: diem chunk `artist_bio` da lan toi tac pham nay (0 neu khong co).
    - ``chunk_id`` / ``chunk_field`` / ``chunk_text``: chunk tot nhat cua nhanh van ban.
    """

    artwork_id: str
    title: str = ""
    artist: str = ""
    s_fused: float = 0.0
    s_clip_raw: float | None = None
    s_text_raw: float | None = None
    s_clip_norm: float = 0.0
    s_text_norm: float = 0.0
    rank_clip: int | None = None
    rank_text: int | None = None
    chunk_id: str | None = None
    chunk_field: str = ""
    chunk_text: str = ""
    bio_score: float = 0.0
    title_boost: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyen sang dict de ghi vao trace / JSON."""
        return {
            "artwork_id": self.artwork_id,
            "title": self.title,
            "artist": self.artist,
            "s_fused": self.s_fused,
            "s_clip_raw": self.s_clip_raw,
            "s_text_raw": self.s_text_raw,
            "s_clip_norm": self.s_clip_norm,
            "s_text_norm": self.s_text_norm,
            "rank_clip": self.rank_clip,
            "rank_text": self.rank_text,
            "chunk_id": self.chunk_id,
            "chunk_field": self.chunk_field,
            "chunk_text": self.chunk_text,
            "bio_score": self.bio_score,
            "title_boost": self.title_boost,
        }


@dataclass
class RetrievalResult:
    """Ket qua trai cua retriever lai."""

    items: list[RetrievedItem] = field(default_factory=list)
    query: str = ""
    qtype: str = ""
    clip_text: str = ""
    translated_en: str = ""
    matched_title: str | None = None
    latency: dict[str, float] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyen sang dict de ghi vao trace / JSON."""
        return {
            "query": self.query,
            "qtype": self.qtype,
            "clip_text": self.clip_text,
            "translated_en": self.translated_en,
            "matched_title": self.matched_title,
            "items": [item.to_dict() for item in self.items],
            "latency": self.latency,
            "trace": self.trace,
        }


# ---------------------------------------------------------------------------
# Gom chunk ve cap tac pham
# ---------------------------------------------------------------------------


def group_text_hits(
    chunk_hits: Sequence[Mapping[str, Any]],
) -> tuple[list[BranchHit], dict[str, dict[str, Any]], dict[str, float]]:
    """Gom cac chunk theo tac pham va tach ra chunk `artist_bio`.

    - Tra ve: (a) danh sach `BranchHit` cap tac pham voi diem = **max** diem chunk
      cua tac pham do, (b) bang thong tin chunk tot nhat, (c) bang diem bio theo
      artist.
    - Chunk `artist_bio` khong gan artwork -> tach rieng, khong dua vao (a).
    """
    best: dict[str, tuple[float, int, str]] = {}
    chunk_info: dict[str, dict[str, Any]] = {}
    bio_scores: dict[str, float] = {}

    for position, hit in enumerate(chunk_hits, start=1):
        chunk_id = str(hit.get("chunk_id") or "")
        score = float(hit.get("score") or 0.0)
        artwork_id = str(hit.get("artwork_id") or "").strip()
        field = str(hit.get("field") or "")
        artist_id = str(hit.get("artist_id") or "").strip()
        # Ưu tiên `rank` do nhánh B gửi về; nếu thiếu thì dùng vị trí trong danh
        # sách (sau khi đã loại chunk bio, vị trí lệch so với rank gốc).
        raw_rank = hit.get("rank")
        try:
            rank = int(raw_rank) if raw_rank is not None else position
        except (TypeError, ValueError):
            rank = position
        if rank < 1:
            rank = position

        if chunk_id:
            chunk_info[chunk_id] = dict(hit)

        if field == BIO_FIELD:
            # Chunk bio khong gan artwork -> gom theo artist de lan truyen.
            if artist_id:
                current = bio_scores.get(artist_id)
                if current is None or score > current:
                    bio_scores[artist_id] = score
            continue

        if not artwork_id or artwork_id == "-":
            continue

        current = best.get(artwork_id)
        if current is None:
            best[artwork_id] = (score, rank, chunk_id)
        else:
            # Điểm = max, rank = nhỏ nhất, nhưng `chunk_id` luôn là chunk có
            # điểm CAO NHẤT (chunk điểm thấp không được đè lên chunk điểm cao).
            best_score, best_rank, best_chunk = current
            if score > best_score:
                best[artwork_id] = (score, min(best_rank, rank), chunk_id)
            elif rank < best_rank:
                best[artwork_id] = (best_score, rank, best_chunk)

    grouped: list[BranchHit] = [
        BranchHit(
            artwork_id=artwork_id,
            score=score,
            rank=rank,
            chunk_id=chunk_id,
        )
        for artwork_id, (score, rank, chunk_id) in best.items()
    ]
    grouped.sort(key=lambda item: (item.rank, item.artwork_id))
    return grouped, chunk_info, bio_scores


def artist_of_artwork(cfg: Config) -> dict[str, str]:
    """Bảng ``artwork_id -> artist_id`` từ KB (dùng cho lan truyền bio)."""
    import pandas as pd  # noqa: PLC0415

    from artrag.config import paths  # noqa: PLC0415

    kb_path = paths(cfg).kb / "artworks.parquet"
    if not kb_path.exists():
        return {}
    frame = pd.read_parquet(kb_path, columns=["artwork_id", "artist_id"])
    out: dict[str, str] = {}
    for record in frame.to_dict("records"):
        artwork_id = str(record.get("artwork_id") or "").strip()
        artist_id = str(record.get("artist_id") or "").strip()
        if artwork_id and artist_id:
            out[artwork_id] = artist_id
    return out


# ---------------------------------------------------------------------------
# Nhanh CLIP
# ---------------------------------------------------------------------------


def search_clip(
    cfg: Config,
    clip_text: str,
    top_k: int,
    image_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Nhanh A (CLIP text->image) hoac A' (CLIP image->image khi co anh upload).

    - Khi co `image_path`: nhanh A' thay theo A (5.3).
    """
    from artrag.index.clip_index import index_dir as clip_index_dir  # noqa: PLC0415
    from artrag.index.vector_index import VectorIndex, compute_kb_hash  # noqa: PLC0415
    from artrag.config import paths as config_paths  # noqa: PLC0415

    from artrag.models import loaders  # noqa: PLC0415,F401 - đăng ký loader
    from artrag.models.inference import embed_image, embed_text  # noqa: PLC0415
    from artrag.models.templates import DEFAULT_CLIP_TEMPLATE, render_clip_text  # noqa: PLC0415
    from artrag.registry import create_registry  # noqa: PLC0415

    p = config_paths(cfg)
    target = clip_index_dir(cfg)
    kb_hash = compute_kb_hash(p.data_dir)
    index = VectorIndex.load(target, expected_kb_hash=kb_hash)

    registry = create_registry(cfg)
    model_name = str(cfg.get("index.clip_model", "clip") or "clip")
    handle = registry.get(model_name)

    if image_path is not None:
        from PIL import Image  # noqa: PLC0415

        with Image.open(image_path) as image:
            vector = embed_image(handle, image.convert("RGB"))
    else:
        template = str(
            cfg.get("query.clip_template", DEFAULT_CLIP_TEMPLATE) or DEFAULT_CLIP_TEMPLATE
        )
        rendered = render_clip_text(clip_text, template)
        vector = embed_text(handle, rendered)

    import numpy as np  # noqa: PLC0415

    from artrag.index.vector_index import l2_normalize  # noqa: PLC0415

    query = l2_normalize(np.asarray(vector, dtype=np.float32))
    hits = index.search(query, k=top_k)

    return [
        {"rank": rank, "artwork_id": artwork_id, "score": float(score)}
        for rank, (artwork_id, score) in enumerate(hits, start=1)
    ]


# ---------------------------------------------------------------------------
# Nhanh BGE-M3
# ---------------------------------------------------------------------------


def search_text(
    cfg: Config,
    query: str,
    top_k: int,
    variants: bool = False,
) -> list[dict[str, Any]]:
    """Nhanh B (BGE-M3 -> chunks). Embed **cau hoi goc**, khong can dich."""
    from artrag.index.text_index import search_text as text_search  # noqa: PLC0415

    return text_search(cfg, query, top_k=top_k, variants=variants)


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


def retrieve(
    cfg: Config,
    query: str,
    top_n: int | None = None,
    n_clip: int | None = None,
    n_text: int | None = None,
    image_path: str | Path | None = None,
    qtype: str = "",
    clip_text: str | None = None,
    translated_en: str = "",
    matched_title: str | None = None,
    title_artwork_id: str | None = None,
    variants: bool = False,
    translator: Any = None,
    plan: Any = None,
) -> RetrievalResult:
    """Trai cuu lai va tra ve `RetrievalResult`.

    - `plan`: `QueryPlan` (tu T4.1) — neu co, dung `qtype`/`clip_text`/title cua
      plan thay vi gia tri truyen vao.
    - `translator`: dung khi `query` la tieng Viet va can dich cho nhanh CLIP.
    """
    p = config_paths_of(cfg)
    timings: dict[str, float] = {}

    # -- QueryPlan (T4.1) ------------------------------------------------
    if plan is not None:
        qtype = qtype or str(getattr(plan, "qtype", "") or "")
        clip_text = clip_text or str(getattr(plan, "clip_text", "") or "")
        translated_en = translated_en or str(getattr(plan, "translated_en", "") or "")
        matched_title = matched_title or getattr(plan, "matched_title", None)
        if title_artwork_id is None and matched_title:
            title_artwork_id = _artwork_id_for_title(p.kb, matched_title)
    elif translator is not None:
        from artrag.pipeline.query import build_query_plan  # noqa: PLC0415

        plan = build_query_plan(query, cfg=cfg, translator=translator)
        qtype = qtype or plan.qtype
        clip_text = clip_text or plan.clip_text
        translated_en = translated_en or plan.translated_en
        matched_title = matched_title or plan.matched_title
        if title_artwork_id is None and plan.matched_title:
            title_artwork_id = _artwork_id_for_title(p.kb, plan.matched_title)

    clip_text = clip_text or query
    top_n = int(top_n if top_n is not None else cfg.get("retrieval.top_n", 20) or 20)
    n_clip = int(n_clip if n_clip is not None else cfg.get("retrieval.n_clip", 50) or 50)
    n_text = int(n_text if n_text is not None else cfg.get("retrieval.n_text", 100) or 100)

    # -- Nhanh A / A': CLIP ------------------------------------------------
    clip_hits: list[BranchHit] = []
    started = time.perf_counter()
    try:
        raw_clip = search_clip(cfg, clip_text, n_clip, image_path=image_path)
        clip_hits = [
            BranchHit(
                artwork_id=str(item["artwork_id"]),
                score=float(item["score"]),
                rank=int(item["rank"]),
            )
            for item in raw_clip
        ]
        timings["clip"] = time.perf_counter() - started
    except Exception as exc:  # noqa: BLE001 - nhanh CLIP that -> van chay nhanh B
        timings["clip"] = time.perf_counter() - started
        timings["clip_error"] = str(exc)

    # -- Nhanh B: BGE-M3 ---------------------------------------------------
    started = time.perf_counter()
    chunk_hits: list[dict[str, Any]] = []
    try:
        chunk_hits = search_text(cfg, query, n_text, variants=variants)
        timings["text"] = time.perf_counter() - started
    except Exception as exc:  # noqa: BLE001 - nhanh B that -> van chay nhanh A
        timings["text"] = time.perf_counter() - started
        timings["text_error"] = str(exc)

    grouped, chunk_info, bio_scores = group_text_hits(chunk_hits)

    # -- Lan truyen bio ----------------------------------------------------
    bio_applied = 0.0
    if bio_scores and grouped:
        factor = float(cfg.get("retrieval.bio_propagation", 0.8) or 0.0)
        artist_map = artist_of_artwork(cfg)
        grouped = propagate_bio(grouped, bio_scores, artist_map, factor=factor)
        bio_applied = factor

    # -- Fuse --------------------------------------------------------------
    started = time.perf_counter()
    fused: list[FusedCandidate] = fuse_from_config(
        cfg,
        clip_hits,
        grouped,
        qtype=qtype,
        title_artwork_id=title_artwork_id,
    )
    timings["fuse"] = time.perf_counter() - started

    # -- Ghep thong tin tu KB ----------------------------------------------
    meta = _artwork_meta(p.kb)

    items: list[RetrievedItem] = []
    for candidate in fused[:top_n]:
        record = meta.get(candidate.artwork_id, {})
        chunk = chunk_info.get(candidate.chunk_id or "", {})
        items.append(
            RetrievedItem(
                artwork_id=candidate.artwork_id,
                title=str(record.get("title") or ""),
                artist=str(record.get("artist_name") or ""),
                s_fused=candidate.s_fused,
                s_clip_raw=candidate.s_clip_raw,
                s_text_raw=candidate.s_text_raw,
                s_clip_norm=candidate.s_clip_norm,
                s_text_norm=candidate.s_text_norm,
                rank_clip=candidate.rank_clip,
                rank_text=candidate.rank_text,
                chunk_id=candidate.chunk_id,
                chunk_field=str(chunk.get("field") or ""),
                chunk_text=str(chunk.get("text") or ""),
                title_boost=candidate.title_boost,
            )
        )

    # Diem bio da lan toi tung tac pham (de ghi ra trace).
    if bio_scores:
        artist_map = artist_of_artwork(cfg)
        bio_by_artwork: dict[str, float] = {}
        for artist_id, score in bio_scores.items():
            for artwork_id, aid in artist_map.items():
                if aid == artist_id:
                    current = bio_by_artwork.get(artwork_id)
                    if current is None or score * bio_applied > current:
                        bio_by_artwork[artwork_id] = score * bio_applied
        for item in items:
            item.bio_score = bio_by_artwork.get(item.artwork_id, 0.0)

    return RetrievalResult(
        items=items,
        query=query,
        qtype=qtype,
        clip_text=clip_text,
        translated_en=translated_en,
        matched_title=matched_title,
        latency=timings,
        trace={
            "n_clip": n_clip,
            "n_text": n_text,
            "top_n": top_n,
            "clip_candidates": len(clip_hits),
            "text_candidates": len(grouped),
            "bio_artists": len(bio_scores),
            "bio_propagation": bio_applied,
            "fused_candidates": len(fused),
            "weights": list(weights_from_config(cfg).get(qtype, ()) or []),
        },
    )


def config_paths_of(cfg: Config) -> Any:
    """`paths(cfg)` (tách hàm để giữ import cục bộ)."""
    from artrag.config import paths  # noqa: PLC0415

    return paths(cfg)


def _artwork_meta(kb_dir: Path) -> dict[str, dict[str, Any]]:
    """Đọc metadata tác phẩm (title, artist) từ KB."""
    import pandas as pd  # noqa: PLC0415

    kb_path = Path(kb_dir) / "artworks.parquet"
    if not kb_path.exists():
        return {}
    frame = pd.read_parquet(kb_path)
    columns = [c for c in ("artwork_id", "title", "artist_name") if c in frame.columns]
    if not columns:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for record in frame[columns].to_dict("records"):
        out[str(record.get("artwork_id"))] = record
    return out


def _artwork_id_for_title(kb_dir: Path, title: str) -> str | None:
    """Tìm `artwork_id` của tác phẩm có tiêu đề khớp `title`."""
    import pandas as pd  # noqa: PLC0415

    kb_path = Path(kb_dir) / "artworks.parquet"
    if not kb_path.exists():
        return None
    frame = pd.read_parquet(kb_path, columns=["artwork_id", "title"])
    target = str(title).strip().lower()
    for record in frame.to_dict("records"):
        if str(record.get("title") or "").strip().lower() == target:
            return str(record.get("artwork_id"))
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Bộ tham số cho `python -m artrag.pipeline.retrieve`."""
    parser = argparse.ArgumentParser(
        prog="python -m artrag.pipeline.retrieve",
        description="Truy xuat lai (CLIP + BGE-M3) va in bang ket qua.",
    )
    parser.add_argument("query", help="cau hoi (tieng Viet hoac tieng Anh)")
    parser.add_argument("--top", type=int, default=10, help="so ket qua in ra")
    parser.add_argument(
        "--image",
        default=None,
        help="duong dan anh upload (khi co, nhanh A' thay theo nhanh A)",
    )
    parser.add_argument("--profile", default=None, help="profile config (mac dinh: local)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="ghi de config, vd --set retrieval.top_n=20",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="in ket qua dang JSON thay vi bang",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào của `python -m artrag.pipeline.retrieve`."""
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(profile=args.profile, overrides=args.overrides)

    try:
        result = retrieve(
            cfg,
            args.query,
            top_n=args.top,
            image_path=args.image,
        )
    except ArtragError as exc:
        print(f"LOI: {exc}")
        return 1

    if args.json:
        import json  # noqa: PLC0415

        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"Cau hoi: {result.query}")
    print(f"QType  : {result.qtype or '-'}")
    print(f"clip_text: {result.clip_text}")
    latency = ", ".join(
        f"{key}={value:.3f}s" for key, value in result.latency.items() if "error" not in key
    )
    print(f"Do tre: {latency}")
    print()
    print(f"{'#':>3}  {'artwork_id':<14}  {'s_fused':>8}  {'s_clip':>7}  {'s_text':>7}  title")
    for rank, item in enumerate(result.items, start=1):
        clip_raw = "-" if item.s_clip_raw is None else f"{item.s_clip_raw:.4f}"
        text_raw = "-" if item.s_text_raw is None else f"{item.s_text_raw:.4f}"
        print(
            f"{rank:>3}  {item.artwork_id:<14}  {item.s_fused:>8.4f}  "
            f"{clip_raw:>7}  {text_raw:>7}  {item.title[:44]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
