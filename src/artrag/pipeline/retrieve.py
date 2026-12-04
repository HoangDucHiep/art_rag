"""Retriever lại: CLIP + BGE-M3 -> fuse (SYSTEM_DESIGN 5.3).

File này ghép hai nhánh truy xuất và hợp nhất bằng `artrag.pipeline.fuse`:

1. **Nhánh A** — CLIP text->image: encode `clip_text` -> FAISS ảnh -> top `n_clip`.
   Nếu có **ảnh upload** thì nhánh A' (CLIP image->image) thay theo nhánh A.
2. **Nhánh B** — BGE-M3 -> chunks: encode **câu hỏi gốc** (BGE-M3 đa ngôn ngữ
   nên không cần dịch) -> top `n_text` chunk -> gom về cấp tác phẩm
   (`s_text(a) = max` điểm các chunk của tác phẩm a).
3. Chunk `artist_bio` (không gán artwork) được **lan truyền** sang các tác phẩm
   của cùng họa sĩ với hệ số `bio_propagation`.
4. **Fuse** cấp tác phẩm -> `s_fused`, lấy top `top_n`.

Khi một index có thể trả ra nhiều chunk của cùng một tác phẩm; hàm này gom
về cấp tác phẩm và giữ chunk tốt nhất.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from artrag.config import Config, load_config
from artrag.errors import ArtragError
from artrag.pipeline.fuse import (
    BranchHit,
    FusedCandidate,
    fuse_from_config,
    propagate_bio,
    weights_from_config,
)

#: Khởi chunk `artist_bio` (không gán artwork, chỉ gán artist).
BIO_FIELD = "artist_bio"


@dataclass
class RetrievedItem:
    """Một tác phẩm sau khi gom từ hai nhánh và fuse.

    - ``s_clip_raw`` / ``s_text_raw``: điểm raw (cosine) của từng nhánh.
    - ``s_fused``: điểm đã chuẩn hóa và ghép trọng số.
    - ``bio_score``: điểm chunk `artist_bio` đã lan tới tác phẩm này (0 nếu không có).
    - ``chunk_id`` / ``chunk_field`` / ``chunk_text``: chunk tốt nhất của nhánh văn bản.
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
        """Chuyển sang dict để ghi vào trace / JSON."""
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
    """kết quả trái của retriever lại."""

    items: list[RetrievedItem] = field(default_factory=list)
    query: str = ""
    qtype: str = ""
    clip_text: str = ""
    translated_en: str = ""
    matched_title: str | None = None
    latency: dict[str, float] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi vào trace / JSON."""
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
# Gom chunk về cấp tác phẩm
# ---------------------------------------------------------------------------


def group_text_hits(
    chunk_hits: Sequence[Mapping[str, Any]],
) -> tuple[list[BranchHit], dict[str, dict[str, Any]], dict[str, float]]:
    """Gom các chunk theo tác phẩm và tách ra chunk `artist_bio`.

    - Trả về: (a) danh sách `BranchHit` cấp tác phẩm với điểm = **max** điểm chunk
      của tác phẩm đó, (b) bảng thông tin chunk tốt nhất, (c) bảng điểm bio theo
      artist.
    - Chunk `artist_bio` không gán artwork -> tách riêng, không đưa vào (a).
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
            # Chunk bio không gán artwork -> gom theo artist để lan truyền.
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
# Nhánh CLIP
# ---------------------------------------------------------------------------


#: QType mà trọng số mặc định nghiêng về văn bản vì câu hỏi hỏi thuộc tính của một tác phẩm đã biết tên.
DESCRIBE_FALLBACK_SKIP = {"VISUAL", "CONTENT", "IDENTIFY", "GENERAL", "RELATED", "UPLOAD"}


def use_description_weights(
    cfg: Config, qtype: str, query: str, matched_title: Any, has_image: bool
) -> bool:
    """Câu hỏi thuộc tính + mô tả dài + KHÔNG nêu tên tranh = nhận diện tranh theo nội dung (T10).

    Ví dụ "Ai vẽ bức tranh một thiên thần nhỏ kéo vị thần chân dê ...?": tranh phải được tìm
    bằng nội dung hình ảnh (nhánh CLIP) rồi mới tra họa sĩ, nên dùng trọng số của QType CONTENT.
    """
    conf = cfg.get("retrieval.describe_fallback", {}) or {}
    if not conf.get("enabled") or has_image or matched_title:
        return False
    if str(qtype or "").upper() in DESCRIBE_FALLBACK_SKIP:
        return False
    return len(str(query or "").split()) >= int(conf.get("min_words", 14) or 14)


def use_multilingual_clip(cfg: Config, raw_text: str | None) -> bool:
    """True khi cấu hình chọn text encoder CLIP đa ngôn ngữ và có câu hỏi gốc."""
    encoder = str(cfg.get("query.clip_text_encoder", "translate") or "translate")
    return encoder == "multilingual" and bool((raw_text or "").strip())


def search_clip(
    cfg: Config,
    clip_text: str,
    top_k: int,
    image_path: str | Path | None = None,
    raw_text: str | None = None,
) -> list[dict[str, Any]]:
    """Nhánh A (CLIP text->image) hoặc A' (CLIP image->image khi có ảnh upload).

    - Khi có `image_path`: nhánh A' thay theo A (5.3).
    - `query.clip_text_encoder: multilingual` (T9.1): encode **câu hỏi gốc** bằng
      text encoder đa ngôn ngữ cùng không gian với CLIP ảnh, bỏ qua dịch/template.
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
    use_multi = image_path is None and use_multilingual_clip(cfg, raw_text)
    handle = registry.get("clip_multi" if use_multi else model_name)

    if use_multi:
        vector = embed_text(handle, str(raw_text).strip())
    elif image_path is not None:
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
# Nhánh BGE-M3
# ---------------------------------------------------------------------------


def search_text(
    cfg: Config,
    query: str,
    top_k: int,
    variants: bool = False,
) -> list[dict[str, Any]]:
    """Nhánh B (BGE-M3 -> chunks). Embed **câu hỏi gốc**, không cần dịch."""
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
    """Truy xuất lại và trả về `RetrievalResult`.

    - `plan`: `QueryPlan` (từ T4.1) — nếu có, dùng `qtype`/`clip_text`/title của
      plan thay vì giá trị truyền vào.
    - `translator`: dùng khi `query` là tiếng Việt và cần dịch cho nhánh CLIP.
    """
    p = config_paths_of(cfg)
    timings: dict[str, float] = {}

    # -- QueryPlan (T4.1) ------------------------------------------------
    # Luôn dựng QueryPlan (kể cả khi không có translator) để lấy `qtype` và
    # `clip_text`: nhánh CLIP cần văn bản **tiếng Anh** đã qua template T1,
    # còn trọng số fuse và chế độ rerank phụ thuộc `qtype`.
    if plan is None:
        from artrag.pipeline.query import build_query_plan  # noqa: PLC0415

        plan = build_query_plan(
            query,
            cfg=cfg,
            translator=translator,
            kb_titles=_kb_titles_for(cfg),
        )

    qtype = qtype or str(getattr(plan, "qtype", "") or "")
    clip_text = clip_text or str(getattr(plan, "clip_text", "") or "")
    translated_en = translated_en or str(getattr(plan, "translated_en", "") or "")
    matched_title = matched_title or getattr(plan, "matched_title", None)
    if title_artwork_id is None and matched_title:
        title_artwork_id = _artwork_id_for_title(p.kb, matched_title)

    clip_text = clip_text or query
    top_n = int(top_n if top_n is not None else cfg.get("retrieval.top_n", 20) or 20)
    n_clip = int(n_clip if n_clip is not None else cfg.get("retrieval.n_clip", 50) or 50)
    n_text = int(n_text if n_text is not None else cfg.get("retrieval.n_text", 100) or 100)

    # -- Nhánh A / A': CLIP ------------------------------------------------
    clip_hits: list[BranchHit] = []
    started = time.perf_counter()
    try:
        raw_clip = search_clip(
            cfg,
            clip_text,
            n_clip,
            image_path=image_path,
            raw_text=str(getattr(plan, "raw", "") or query),
        )
        clip_hits = [
            BranchHit(
                artwork_id=str(item["artwork_id"]),
                score=float(item["score"]),
                rank=int(item["rank"]),
            )
            for item in raw_clip
        ]
        timings["clip"] = time.perf_counter() - started
    except Exception as exc:  # noqa: BLE001 - nhánh CLIP thất -> vẫn chạy nhánh B
        timings["clip"] = time.perf_counter() - started
        timings["clip_error"] = str(exc)

    # -- Nhánh B: BGE-M3 ---------------------------------------------------
    describe_mode = use_description_weights(cfg, qtype, query, matched_title or title_artwork_id, image_path is not None)
    text_query = query
    if describe_mode and getattr(plan, "description_vi", ""):
        text_query = str(plan.description_vi)  # T10: bỏ khung hỏi, chỉ giữ mô tả
    started = time.perf_counter()
    chunk_hits: list[dict[str, Any]] = []
    try:
        chunk_hits = search_text(cfg, text_query, n_text, variants=variants)
        penalty = cfg.get("retrieval.field_penalty", None)  # T10.3
        if penalty:
            from artrag.pipeline.chunk_rerank import apply_field_penalty  # noqa: PLC0415

            chunk_hits = apply_field_penalty(chunk_hits, dict(penalty))
        if cfg.get("retrieval.chunk_rerank.enabled", False):  # T9.3
            from artrag.pipeline.chunk_rerank import rerank_chunks  # noqa: PLC0415

            chunk_hits = rerank_chunks(cfg, str(getattr(plan, "raw", "") or query), chunk_hits)
        timings["text"] = time.perf_counter() - started
    except Exception as exc:  # noqa: BLE001 - nhánh B thất -> vẫn chạy nhánh A
        timings["text"] = time.perf_counter() - started
        timings["text_error"] = str(exc)

    grouped, chunk_info, bio_scores = group_text_hits(chunk_hits)

    # -- Lan truyền bio ----------------------------------------------------
    bio_applied = 0.0
    if bio_scores and grouped:
        factor = float(cfg.get("retrieval.bio_propagation", 0.8) or 0.0)
        artist_map = artist_of_artwork(cfg)
        grouped = propagate_bio(grouped, bio_scores, artist_map, factor=factor)
        bio_applied = factor

    # -- Fuse --------------------------------------------------------------
    started = time.perf_counter()
    # Có ảnh upload: dùng bộ trọng số riêng `UPLOAD` (nếu config có) để ảnh
    # quyết định top-1, tránh nhánh văn bản kéo lệch (SYSTEM_DESIGN §5.3).
    fuse_qtype = qtype
    if describe_mode:
        fuse_qtype = str((cfg.get("retrieval.describe_fallback", {}) or {}).get("weights_as", "CONTENT") or "CONTENT")
    if image_path is not None and "UPLOAD" in weights_from_config(cfg):
        fuse_qtype = "UPLOAD"
    fused: list[FusedCandidate] = fuse_from_config(
        cfg,
        clip_hits,
        grouped,
        qtype=fuse_qtype,
        title_artwork_id=title_artwork_id,
    )
    timings["fuse"] = time.perf_counter() - started

    # -- Ghép thông tin từ KB ----------------------------------------------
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

    # Điểm bio đã lan tới từng tác phẩm (để ghi ra trace).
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
            "weights": list(weights_from_config(cfg).get(fuse_qtype, ()) or []),
            "describe_mode": bool(describe_mode),
        },
    )


def config_paths_of(cfg: Config) -> Any:
    """`paths(cfg)` (tách hàm để giữ import cục bộ)."""
    from artrag.config import paths  # noqa: PLC0415

    return paths(cfg)


def _kb_titles_for(cfg: Config) -> list[str]:
    """Danh sách tiêu đề trong KB (dùng khớp tiêu đề trích trong ngoặc kép)."""
    from artrag.pipeline.query import load_kb_titles  # noqa: PLC0415

    try:
        return load_kb_titles(cfg)
    except Exception:  # noqa: BLE001 - thiếu KB thì bỏ qua khớp tiêu đề
        return []


def _build_cli_translator(cfg: Config) -> Any:
    """Dựng bộ dịch cho CLI theo `query.translator`.

    Nếu cấu hình dùng model dịch thật thì nạp (cần GPU/CPU); nếu lỗi thì bỏ
    qua — CLI vẫn chạy được, chỉ là nhánh CLIP dùng câu hỏi gốc.
    """
    from artrag.pipeline.query import build_translator  # noqa: PLC0415

    try:
        return build_translator(cfg)
    except Exception:  # noqa: BLE001 - không nạp được model dịch thì bỏ qua
        return None


def _force_utf8_stdout() -> None:
    """Ép stdout dùng UTF-8 (Windows console cp1252 không in được tiếng Việt)."""
    import sys  # noqa: PLC0415

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001 - stdout đặc biệt thì bỏ qua
            pass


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
        description="truy xuất lại (CLIP + BGE-M3) và in bảng kết quả.",
    )
    parser.add_argument("query", help="câu hỏi (tiếng Việt hoặc tiếng Anh)")
    parser.add_argument("--top", type=int, default=10, help="số kết quả in ra")
    parser.add_argument(
        "--image",
        default=None,
        help="đường dẫn ảnh upload (khi có, nhánh A' thay theo nhánh A)",
    )
    parser.add_argument("--profile", default=None, help="profile config (mặc định: local)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="ghi đè config, vd. --set retrieval.top_n=20",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="in kết quả dạng JSON thay vì bảng",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào của `python -m artrag.pipeline.retrieve`."""
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(profile=args.profile, overrides=args.overrides)
    _force_utf8_stdout()

    try:
        result = retrieve(
            cfg,
            args.query,
            top_n=args.top,
            image_path=args.image,
            translator=_build_cli_translator(cfg),
        )
    except ArtragError as exc:
        print(f"LỖI: {exc}")
        return 1

    if args.json:
        import json  # noqa: PLC0415

        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"Câu hỏi: {result.query}")
    print(f"QType  : {result.qtype or '-'}")
    print(f"clip_text: {result.clip_text}")
    latency = ", ".join(
        f"{key}={value:.3f}s" for key, value in result.latency.items() if "error" not in key
    )
    print(f"Độ trễ: {latency}")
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
