"""T10 - Tách phần MÔ TẢ ra khỏi khung câu hỏi tiếng Việt ("Ai vẽ bức tranh <mô tả>?").

Văn bản dịch/embedding chỉ nên chứa mô tả hình ảnh; khung hỏi ("Ai vẽ", "thuộc nền văn hóa nào")
làm nhiễu CLIP và dịch máy. Hàm thuần, test được không cần model; mẫu nằm ở ``configs/qtype_rules.yaml``
(khoá ``vi_frame_patterns``).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

DEFAULT_MIN_WORDS = 6


@lru_cache(maxsize=2)
def _patterns(path: str) -> tuple[tuple[re.Pattern[str], ...], tuple[re.Pattern[str], ...]]:
    import yaml  # noqa: PLC0415

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    spec = data.get("vi_frame_patterns") or {}
    comp = lambda items: tuple(re.compile(str(p), re.IGNORECASE) for p in (items or []))  # noqa: E731
    return comp(spec.get("leading")), comp(spec.get("trailing"))


def strip_vi_frame(text: str, rules_path: str | Path | None = None, min_words: int = DEFAULT_MIN_WORDS) -> str:
    """Bỏ cụm mở đầu/kết thúc của câu hỏi; chỉ nhận kết quả nếu còn >= ``min_words`` từ, nếu không giữ nguyên."""
    from artrag.pipeline.query import QTYPE_RULES_PATH  # noqa: PLC0415

    original = " ".join(str(text or "").split())
    lead, trail = _patterns(str(rules_path or QTYPE_RULES_PATH))
    out = original
    for pat in lead:
        out = pat.sub("", out, count=1)
    for pat in trail:
        out = pat.sub("", out, count=1)
    out = out.strip(" ,.?!;:")
    return out if len(out.split()) >= min_words else original
