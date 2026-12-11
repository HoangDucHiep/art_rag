"""OCR chữ trên ảnh (RapidOCR/ONNX, chạy CPU, không dùng torch) - T9.6.

Hàm thuần (`clean_lines`, `match_kb_name`, `inscription_score`, `has_cjk`,
`crop_regions`) test được không cần model. `OCRReader` nạp RapidOCR lười.
Bộ model mặc định của RapidOCR đọc được chữ Hán (giản/phồn, một phần kanji) và Latin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
_ALPHA_RE = re.compile(r"[A-Za-zÀ-ɏ぀-ヿ㐀-鿿가-힯0-9]")


@dataclass
class OCRLine:
    text: str
    conf: float
    region: str = "full"


def has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def crop_regions(image: Any, names: Sequence[str]) -> dict[str, Any]:
    """Cắt vùng quan tâm: ``full`` | ``bottom`` (35% dưới, nơi thường có chữ ký/nhãn) | ``top``."""
    w, h = image.size
    out: dict[str, Any] = {}
    for name in names:
        if name == "full":
            out[name] = image
        elif name == "bottom":
            out[name] = image.crop((0, int(h * 0.65), w, h))
        elif name == "top":
            out[name] = image.crop((0, 0, w, int(h * 0.35)))
    return out


def clean_lines(
    lines: Sequence[OCRLine], min_conf: float = 0.6, min_chars: int = 3, min_alnum_ratio: float = 0.6
) -> list[OCRLine]:
    """Giữ dòng đủ tin cậy: conf >= min_conf, đủ dài, phần lớn là chữ/số; bỏ trùng lặp."""
    kept: list[OCRLine] = []
    seen: set[str] = set()
    for line in lines:
        text = " ".join(str(line.text).split())
        if line.conf < min_conf or len(text) < (2 if has_cjk(text) else min_chars):
            continue
        ratio = len(_ALPHA_RE.findall(text)) / max(1, len(text.replace(" ", "")))
        key = text.lower()
        if ratio < min_alnum_ratio or key in seen:
            continue
        seen.add(key)
        kept.append(OCRLine(text, line.conf, line.region))
    return kept


def lines_text(lines: Sequence[OCRLine]) -> str:
    return " | ".join(l.text for l in lines)


def _fold(text: str) -> str:
    import unicodedata  # noqa: PLC0415

    t = unicodedata.normalize("NFKD", str(text or "").lower().replace("đ", "d"))
    return re.sub(r"[^a-z0-9぀-鿿]+", " ", "".join(c for c in t if not unicodedata.combining(c))).strip()


def inscription_score(ocr_text: str, gold: str) -> float:
    """Độ khớp (0-100) giữa chữ OCR và chữ ghi trong metadata; lấy từ gold dài >=4 ký tự khớp tốt nhất."""
    from rapidfuzz import fuzz  # noqa: PLC0415

    o = _fold(ocr_text)
    tokens = [t for t in _fold(gold).split() if len(t) >= 4 and not t.isdigit()]
    if not o or not tokens:
        return 0.0
    return max(fuzz.partial_ratio(t, o) for t in tokens)


def match_kb_text(
    ocr_text: str,
    texts: Mapping[str, str],
    min_score: float = 90.0,
    min_chars: int = 25,
) -> tuple[str, float] | None:
    """Tìm đoạn mô tả (``texts``: id -> mô tả dài) chứa chữ OCR (thơ, nhãn, chú thích...).

    Khác ``match_kb_name``: chữ OCR là chuỗi **ngắn** nằm trong mô tả **dài**, nên dùng
    ``partial_ratio`` của OCR trong mô tả. Bỏ dấu và khoảng trắng như ``match_kb_name``;
    OCR quá ngắn (< ``min_chars``) hoặc hoà điểm giữa hai tranh -> ``None`` (không đoán).
    """
    from rapidfuzz import fuzz  # noqa: PLC0415

    o = _fold(ocr_text).replace(" ", "")
    if len(o) < min_chars:
        return None
    scored: list[tuple[float, str]] = []
    for key, text in texts.items():
        d = _fold(text).replace(" ", "")
        if len(d) < len(o):
            continue
        score = fuzz.partial_ratio(o, d)
        if score >= min_score:
            scored.append((score, key))
    if not scored:
        return None
    scored.sort(key=lambda t: -t[0])
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 1e-6:
        return None
    return scored[0][1], float(scored[0][0])


def match_kb_name(
    ocr_text: str,
    names: Mapping[str, str],
    min_score: float = 92.0,
    min_chars: int = 6,
) -> tuple[str, float] | None:
    """Tìm tên (tranh/họa sĩ) trong kho xuất hiện trong chữ OCR. ``names``: id -> tên.

    - So khớp trên chuỗi đã bỏ dấu **và bỏ khoảng trắng** (OCR hay nuốt dấu cách).
    - Điểm = ``partial_ratio`` tên-trong-OCR; nếu OCR đủ dài (>= 12 ký tự) thì cũng
      chấp nhận OCR-là-tiền-tố-của-tên (nhãn bị cắt ở mép ảnh).
    - Hoà điểm giữa hai tranh (kể cả trùng tên) -> mơ hồ -> ``None`` (không đoán).
    """
    from rapidfuzz import fuzz  # noqa: PLC0415

    o = _fold(ocr_text).replace(" ", "")
    if len(o) < min_chars:
        return None
    scored: list[tuple[float, int, str, str]] = []
    for key, name in names.items():
        n = _fold(name).replace(" ", "")
        if len(n) < min_chars:
            continue
        score = fuzz.partial_ratio(n, o)
        if len(o) >= 12 and len(n) > len(o):
            score = max(score, fuzz.ratio(n[: len(o)], o))
        if score >= min_score:
            scored.append((score, len(n), key, n))
    if not scored:
        return None
    scored.sort(key=lambda t: (-t[0], -t[1]))
    top = scored[0]
    for other in scored[1:]:
        if other[0] >= top[0] - 1e-9 and other[1] == top[1]:
            return None
    return top[2], top[0]


class OCRReader:
    """Bọc RapidOCR, nạp lười."""

    def __init__(self, regions: Sequence[str] = ("full", "bottom"), upscale: float = 2.0) -> None:
        self.regions = tuple(regions)
        self.upscale = upscale
        self._engine: Any = None

    def _get(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

            self._engine = RapidOCR()
        return self._engine

    def read(self, image: Any) -> list[OCRLine]:
        import numpy as np  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        out: list[OCRLine] = []
        for name, crop in crop_regions(image.convert("RGB"), self.regions).items():
            if name != "full" and self.upscale != 1.0:
                crop = crop.resize((int(crop.width * self.upscale), int(crop.height * self.upscale)), Image.LANCZOS)
            result, _ = self._get()(np.asarray(crop))
            for item in result or []:
                out.append(OCRLine(str(item[1]), float(item[2]), name))
        return out
