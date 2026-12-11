"""Cầu nối OCR <-> kho tri thức (T9.6): evidence chữ ký/dòng chữ và nhận diện ảnh tải lên qua chữ."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

from artrag.ocr.reader import OCRReader, clean_lines, lines_text, match_kb_name, match_kb_text

#: Từ khoá (đã bỏ dấu) cho thấy câu hỏi hỏi về chữ trên tác phẩm.
TEXT_KEYWORDS = (
    "chu ky", "ky ten", "chu ky", "dong chu", "chu viet", "chu khac", "khac chu", "de tu",
    "chu han", "chu tren", "van ban tren", "ghi gi", "viet gi", "signature", "signed", "inscri",
    "monogram", "ky hieu",
)


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFKD", str(text or "").lower().replace("đ", "d"))
    return re.sub(r"\s+", " ", "".join(c for c in t if not unicodedata.combining(c)))


def asks_about_text(question: str) -> bool:
    q = _fold(question)
    return any(k in q for k in TEXT_KEYWORDS)


@lru_cache(maxsize=4)
def _inscriptions(path: str) -> dict[str, dict[str, str]]:
    import pandas as pd  # noqa: PLC0415

    f = Path(path)
    if not f.exists():
        return {}
    df = pd.read_parquet(f)
    return {r.artwork_id: {"inscription": r.inscription, "translation": r.translation} for r in df.itertuples()}


def inscription_snippet(cfg: Any, artwork_id: str, question: str) -> dict[str, Any] | None:
    """Snippet 'chữ ghi trên tác phẩm' từ metadata CMA, chỉ khi câu hỏi hỏi về chữ."""
    from artrag.config import paths  # noqa: PLC0415

    if not asks_about_text(question):
        return None
    rec = _inscriptions(str(paths(cfg).kb / "inscriptions.parquet")).get(artwork_id)
    if not rec:
        return None
    text = f"Inscriptions (chữ ký / dòng chữ ghi trên tác phẩm): {rec['inscription']}"
    if rec.get("translation"):
        text += f" | Translation: {rec['translation']}"
    return {"chunk_id": f"{artwork_id}#inscription#0", "field": "inscription", "text": text, "score": 1.0, "source_url": ""}


_READER: dict[str, OCRReader] = {}


@lru_cache(maxsize=16)
def _ocr_cached(cfg_key: str, image_path: str, mtime: float, regions: tuple, upscale: float, min_conf: float, min_chars: int) -> str:
    from PIL import Image  # noqa: PLC0415

    reader = _READER.setdefault(cfg_key, OCRReader(regions=regions, upscale=upscale))
    with Image.open(image_path) as im:
        return lines_text(clean_lines(reader.read(im), min_conf, min_chars))


def ocr_text_of_image(cfg: Any, image_path: str | Path) -> str:
    """Chữ đã lọc đọc được trên ảnh (rỗng nếu tắt OCR / lỗi)."""
    conf = cfg.get("ocr", {}) or {}
    if not conf.get("enabled"):
        return ""
    path = Path(image_path)
    try:
        return _ocr_cached(
            "default", str(path), path.stat().st_mtime, tuple(conf.get("regions", ["full"])),
            float(conf.get("upscale", 2.0)), float(conf.get("min_conf", 0.6)), int(conf.get("min_chars", 3)),
        )
    except Exception:  # noqa: BLE001 - OCR là bước tùy chọn
        return ""


@lru_cache(maxsize=2)
def _kb_names(kb_dir: str) -> tuple[dict[str, str], dict[str, str]]:
    import pandas as pd  # noqa: PLC0415

    df = pd.read_parquet(Path(kb_dir) / "artworks.parquet")
    titles = dict(zip(df.artwork_id, df.title.astype(str)))
    artists = {}
    for aid, name in zip(df.artwork_id, df.artist_name.astype(str)):
        artists.setdefault(name, aid)  # một tác phẩm đại diện cho họa sĩ; chỉ dùng để báo cáo
    return titles, {v: k for k, v in artists.items()}


@lru_cache(maxsize=2)
def _kb_descriptions(kb_dir: str) -> dict[str, str]:
    import pandas as pd  # noqa: PLC0415

    df = pd.read_parquet(Path(kb_dir) / "artworks.parquet", columns=["artwork_id", "description"])
    return {aid: str(d) for aid, d in zip(df.artwork_id, df.description) if isinstance(d, str) and d.strip()}


def identify_by_ocr(cfg: Any, image_path: str | Path) -> dict[str, Any]:
    """OCR ảnh tải lên rồi khớp với **tên tranh**, nếu không thấy thì với **mô tả** của tranh trong kho.

    Trả ``{text, artwork_id, score, matched_by}``. Chỉ khớp tên tranh/mô tả (đủ đặc thù);
    tên họa sĩ không đủ để định danh một tác phẩm.
    """
    from artrag.config import paths  # noqa: PLC0415

    text = ocr_text_of_image(cfg, image_path)
    out: dict[str, Any] = {"text": text, "artwork_id": None, "score": 0.0}
    if not text:
        return out
    conf = cfg.get("ocr", {}) or {}
    titles, _ = _kb_names(str(paths(cfg).kb))
    hit = match_kb_name(text, titles, min_score=float(conf.get("match_score", 92)), min_chars=8)
    out["matched_by"] = "title" if hit else None
    if not hit and bool(conf.get("match_description", True)):
        # Không thấy tên tranh -> thử đối chiếu chữ OCR (thơ, chú thích...) với mô tả của tranh.
        hit = match_kb_text(text, _kb_descriptions(str(paths(cfg).kb)),
                            min_score=float(conf.get("desc_match_score", 90)), min_chars=int(conf.get("desc_min_chars", 25)))
        out["matched_by"] = "description" if hit else None
    if hit:
        out["artwork_id"], out["score"] = hit
    return out
