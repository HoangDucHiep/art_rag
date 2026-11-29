"""Rerank BLIP-ITM (SYSTEM_DESIGN 5.4).

- Với mỗi ứng viên trong top-N: `s_itm = softmax(itm_logits)[1]` trên cặp
  (ảnh, `clip_text` tiếng Anh).
- `s_final = w_clip·minmax(s_fused) + w_blip·minmax(s_itm)` **trong top-N**.
- `rerank.mode`:
  - `visual_only` (mặc định): chỉ rerank khi QType ∈ {VISUAL, CONTENT, GENERAL}
    hoặc IDENTIFY có câu hỏi — vì ITM đo mức khớp *nội dung ảnh*, vô nghĩa với
    câu hỏi kiểu "phòng trưng bày nào".
  - `always` / `never`: dùng cho ablation.
- Lỗi hoặc hết VRAM ở bước này → bỏ qua rerank, dùng `s_fused`, ghi
  `degraded` trong trace.

Phần **kết hợp điểm** là hàm thuần (`combine_scores`) nên test được không
cần GPU; phần chạy model nằm trong `rerank_items`.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from artrag.config import Config, load_config
from artrag.pipeline.fuse import minmax_normalize
from artrag.pipeline.query import QType

#: Các QType mà rerank hình ảnh có ý nghĩa (chế độ `visual_only`).
VISUAL_QTYPES: frozenset[str] = frozenset(
    {QType.VISUAL, QType.CONTENT, QType.GENERAL}
)

#: Trọng số rerank mặc định (`w_clip`, `w_blip`).
DEFAULT_W_CLIP = 0.5
DEFAULT_W_BLIP = 0.5


class RerankError(Exception):
    """Lỗi khi tham số rerank không hợp lệ."""


@dataclass
class RerankedItem:
    """Một ứng viên sau khi rerank."""

    artwork_id: str
    s_fused: float = 0.0
    s_itm: float | None = None
    s_final: float = 0.0
    norm_fused: float = 0.0
    norm_itm: float = 0.0
    rank: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi vào trace / JSON."""
        return {
            "artwork_id": self.artwork_id,
            "s_fused": self.s_fused,
            "s_itm": self.s_itm,
            "s_final": self.s_final,
            "norm_fused": self.norm_fused,
            "norm_itm": self.norm_itm,
            "rank": self.rank,
        }


@dataclass
class RerankResult:
    """Kết quả rerank."""

    items: list[RerankedItem] = field(default_factory=list)
    skipped: bool = False
    reason: str = ""
    latency_seconds: float = 0.0
    weights: tuple[float, float] = (DEFAULT_W_CLIP, DEFAULT_W_BLIP)
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi vào trace / JSON."""
        return {
            "items": [item.to_dict() for item in self.items],
            "skipped": self.skipped,
            "reason": self.reason,
            "latency_seconds": self.latency_seconds,
            "weights": list(self.weights),
            "trace": self.trace,
        }


# ---------------------------------------------------------------------------
# Hàm thuần
# ---------------------------------------------------------------------------


def should_rerank(
    qtype: str,
    mode: str = "visual_only",
    has_question: bool = True,
) -> bool:
    """Có nên rerank không (theo `rerank.mode`).

    - `always`: luôn rerank.
    - `never`: không rerank.
    - `visual_only` (mặc định): chỉ rerank khi QType ∈ {VISUAL, CONTENT,
      GENERAL} hoặc QType=IDENTIFY **có câu hỏi** (dùng QType IDENTIFY với
      ảnh upload thì câu hỏi rỗng → không rerank).
    """
    normalized = str(mode or "visual_only").strip().lower()
    if normalized == "always":
        return True
    if normalized == "never":
        return False
    if normalized != "visual_only":
        raise RerankError(f"Chế độ rerank không hợp lệ: {mode!r}.")
    if str(qtype) in VISUAL_QTYPES:
        return True
    if str(qtype) == QType.IDENTIFY:
        return bool(has_question)
    return False


def combine_scores(
    s_fused: Sequence[float],
    s_itm: Sequence[float],
    w_clip: float = DEFAULT_W_CLIP,
    w_blip: float = DEFAULT_W_BLIP,
) -> list[float]:
    """Kết hợp điểm fused và ITM trong top-N (hàm thuần).

    `s_final = w_clip·minmax(s_fused) + w_blip·minmax(s_itm)`.

    - Hai danh sách phải cùng độ dài.
    - Trọng số được chuẩn hóa về tổng 1 nếu khác 0 (để so sánh được giữa các
      cấu hình thí nghiệm).
    - `w_blip=0` → `s_final` chỉ phản ánh điểm fused (ablation CLIP-only).
    """
    fused = [float(value) for value in s_fused]
    itm = [float(value) for value in s_itm]
    if len(fused) != len(itm):
        raise RerankError(
            f"s_fused ({len(fused)}) và s_itm ({len(itm)}) phải cùng độ dài."
        )
    if not fused:
        return []

    total = float(w_clip) + float(w_blip)
    if total <= 0:
        raise RerankError("Tổng trọng số rerank phải lớn hơn 0.")
    a = float(w_clip) / total
    b = float(w_blip) / total

    norm_fused = minmax_normalize(fused)
    norm_itm = minmax_normalize(itm)
    return [a * f + b * i for f, i in zip(norm_fused, norm_itm)]


def rank_items(
    artwork_ids: Sequence[str],
    s_fused: Sequence[float],
    s_itm: Sequence[float],
    w_clip: float = DEFAULT_W_CLIP,
    w_blip: float = DEFAULT_W_BLIP,
) -> list[RerankedItem]:
    """Tính `s_final` và xếp hạng lại các ứng viên.

    - `minmax` chạy **trong top-N** (đúng §5.4).
    - Thứ hạng tính theo `s_final` giảm dần; tie-break theo `artwork_id` tăng
      dần để kết quả ổn định.
    """
    if not (len(artwork_ids) == len(s_fused) == len(s_itm)):
        raise RerankError("Danh sách artwork_id, s_fused và s_itm phải cùng độ dài.")

    final_scores = combine_scores(s_fused, s_itm, w_clip=w_clip, w_blip=w_blip)
    norm_fused = minmax_normalize([float(value) for value in s_fused])
    norm_itm = minmax_normalize([float(value) for value in s_itm])

    items = [
        RerankedItem(
            artwork_id=str(artwork_id),
            s_fused=float(fused),
            s_itm=float(itm),
            s_final=final,
            norm_fused=norm_fused[index],
            norm_itm=norm_itm[index],
        )
        for index, (artwork_id, fused, itm, final) in enumerate(
            zip(artwork_ids, s_fused, s_itm, final_scores)
        )
    ]
    items.sort(key=lambda item: (-item.s_final, item.artwork_id))
    for rank, item in enumerate(items, start=1):
        item.rank = rank
    return items


# ---------------------------------------------------------------------------
# Chạy model
# ---------------------------------------------------------------------------


def _image_path_for(cfg: Config, artwork_id: str) -> Path | None:
    """Tìm file ảnh của tác phẩm trong KB."""
    import pandas as pd  # noqa: PLC0415

    from artrag.config import paths  # noqa: PLC0415

    kb_path = paths(cfg).kb / "artworks.parquet"
    if not kb_path.exists():
        return None
    frame = pd.read_parquet(kb_path, columns=["artwork_id", "image_path"])
    data_dir = paths(cfg).data_dir
    for record in frame.to_dict("records"):
        if str(record.get("artwork_id")) != artwork_id:
            continue
        raw = str(record.get("image_path") or "").strip()
        if not raw:
            return None
        candidate = Path(data_dir) / raw
        return candidate if candidate.exists() else None
    return None


def rerank_items(
    cfg: Config,
    items: Sequence[Any],
    clip_text: str,
    qtype: str = "",
    mode: str = "visual_only",
    w_clip: float | None = None,
    w_blip: float | None = None,
    has_question: bool = True,
) -> RerankResult:
    """Rerank các ứng viên bằng BLIP-ITM.

    - `items`: các `RetrievedItem` (hoặc dict có `artwork_id`) của retriever.
    - Nếu không nên rerank (theo `mode`) → trả về kết quả `skipped=True` với
      `s_final = s_fused`.
    - Lỗi model/VRAM → `skipped=True`, `reason` ghi lỗi, `s_final = s_fused`.
    """
    if w_clip is None:
        w_clip = float(cfg.get("rerank.w_clip", DEFAULT_W_CLIP) or DEFAULT_W_CLIP)
    if w_blip is None:
        w_blip = float(cfg.get("rerank.w_blip", DEFAULT_W_BLIP) or DEFAULT_W_BLIP)

    artwork_ids = [str(getattr(item, "artwork_id", "")) for item in items]
    fused = [float(getattr(item, "s_fused", 0.0)) for item in items]

    if not should_rerank(qtype, mode=mode, has_question=has_question):
        skipped = [
            RerankedItem(artwork_id=aid, s_fused=value, s_final=value, rank=index)
            for index, (aid, value) in enumerate(zip(artwork_ids, fused), start=1)
        ]
        return RerankResult(
            items=skipped,
            skipped=True,
            reason=f"mode={mode}, qtype={qtype or '-'} -> khong rerank",
            weights=(float(w_clip), float(w_blip)),
        )

    if not items:
        return RerankResult(
            items=[],
            skipped=True,
            reason="khong co ung vien",
            weights=(float(w_clip), float(w_blip)),
        )

    # §5.4: "Lỗi hoặc hết VRAM ở bước này thì bỏ qua rerank và dùng `s_fused`
    # (ghi `degraded` trong trace)." -> mọi lỗi (nạp model, hết VRAM, ảnh hỏng)
    # đều phải degrade chứ không được làm sập pipeline.
    started = time.perf_counter()
    try:
        from artrag.models import loaders  # noqa: PLC0415,F401 - đăng ký loader
        from artrag.models.inference import itm_scores  # noqa: PLC0415
        from artrag.registry import create_registry  # noqa: PLC0415

        registry = create_registry(cfg)
        model_name = str(cfg.get("index.blip_itm_model", "blip_itm") or "blip_itm")
        handle = registry.get(model_name)

        from PIL import Image  # noqa: PLC0415

        batch_size = max(1, int(cfg.get("rerank.batch_size", 8) or 8))

        # Gom ứng viên có ảnh thành batch (§5.4: "Chạy theo batch 8").
        itm_values: list[float] = []
        missing_images: list[str] = []
        pending: list[tuple[int, Any]] = []
        for artwork_id in artwork_ids:
            image_path = _image_path_for(cfg, artwork_id)
            if image_path is None:
                missing_images.append(artwork_id)
                itm_values.append(0.0)
                continue
            with Image.open(image_path) as image:
                pending.append((len(itm_values), image.convert("RGB")))
                itm_values.append(0.0)

        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            scores = itm_scores(handle, [image for _, image in chunk], clip_text)
            for (position, _), score in zip(chunk, scores):
                itm_values[position] = float(score)
    except Exception as exc:  # noqa: BLE001 - degrade theo §5.4, không sập pipeline
        degraded = [
            RerankedItem(
                artwork_id=artwork_id,
                s_fused=value,
                s_final=value,
                rank=rank,
            )
            for rank, (artwork_id, value) in enumerate(zip(artwork_ids, fused), start=1)
        ]
        return RerankResult(
            items=degraded,
            skipped=True,
            reason=f"degraded: {exc}",
            latency_seconds=time.perf_counter() - started,
            weights=(float(w_clip), float(w_blip)),
            trace={"degraded": True, "error": f"{type(exc).__name__}: {exc}"},
        )

    ranked = rank_items(
        artwork_ids,
        fused,
        itm_values,
        w_clip=float(w_clip),
        w_blip=float(w_blip),
    )
    return RerankResult(
        items=ranked,
        skipped=False,
        reason="",
        latency_seconds=time.perf_counter() - started,
        weights=(float(w_clip), float(w_blip)),
        trace={
            "model": model_name,
            "device": getattr(handle, "device", ""),
            "n_candidates": len(artwork_ids),
            "missing_images": missing_images,
            "clip_text": clip_text,
            "degraded": False,
        },
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Bộ tham số cho `python -m artrag.pipeline.rerank`."""
    parser = argparse.ArgumentParser(
        prog="python -m artrag.pipeline.rerank",
        description="Rerank BLIP-ITM tren cac ung vien cua retriever.",
    )
    parser.add_argument("query", help="cau hoi (tieng Viet hoac tieng Anh)")
    parser.add_argument("--top", type=int, default=20, help="so ung vien dua vao rerank")
    parser.add_argument("--out", type=int, default=10, help="so ket qua in ra")
    parser.add_argument(
        "--mode",
        default=None,
        choices=["visual_only", "always", "never"],
        help="che do rerank (mac dinh theo config rerank.mode)",
    )
    parser.add_argument(
        "--w",
        nargs=2,
        type=float,
        metavar=("W_CLIP", "W_BLIP"),
        default=None,
        help="trong so khep diem, vd --w 0.5 0.5",
    )
    parser.add_argument("--profile", default=None, help="profile config (mac dinh: local)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="ghi de config, vd --set rerank.mode=always",
    )
    parser.add_argument("--json", action="store_true", help="in ket qua dang JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào của `python -m artrag.pipeline.rerank`."""
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(profile=args.profile, overrides=args.overrides)

    from artrag.pipeline.retrieve import (  # noqa: PLC0415
        _build_cli_translator,
        _force_utf8_stdout,
        retrieve,
    )

    _force_utf8_stdout()

    result = retrieve(
        cfg,
        args.query,
        top_n=args.top,
        translator=_build_cli_translator(cfg),
    )

    mode = args.mode or str(cfg.get("rerank.mode", "visual_only") or "visual_only")
    w_clip = args.w[0] if args.w else None
    w_blip = args.w[1] if args.w else None

    reranked = rerank_items(
        cfg,
        result.items,
        clip_text=result.clip_text,
        qtype=result.qtype,
        mode=mode,
        w_clip=w_clip,
        w_blip=w_blip,
        has_question=bool(result.query.strip()),
    )

    if args.json:
        import json  # noqa: PLC0415

        payload = reranked.to_dict()
        payload["query"] = result.query
        payload["qtype"] = result.qtype
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"Câu hỏi: {result.query}  (QType={result.qtype or '-'})")
    print(
        f"Rerank: mode={mode} w=({reranked.weights[0]:.2f}, {reranked.weights[1]:.2f}) "
        f"{'BỎ QUA' if reranked.skipped else ''} {reranked.reason}"
    )
    if not reranked.skipped:
        print(f"Độ trễ rerank: {reranked.latency_seconds:.2f}s")
    print()
    print(f"{'#':>3}  {'artwork_id':<14}  {'s_fused':>8}  {'s_itm':>7}  {'s_final':>8}")
    for item in reranked.items[: max(1, int(args.out))]:
        itm = "-" if item.s_itm is None else f"{item.s_itm:.4f}"
        print(
            f"{item.rank:>3}  {item.artwork_id:<14}  {item.s_fused:>8.4f}  "
            f"{itm:>7}  {item.s_final:>8.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
