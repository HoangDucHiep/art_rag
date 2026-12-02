"""T6.1/T6.2: sinh bộ câu hỏi đánh giá (SYSTEM_DESIGN §8.1 B).

Bộ câu hỏi được chia làm **7 nhóm** theo bảng §8.1 B:

| Nhóm | qid | category | subtype | expected_behavior |
|---|---|---|---|---|
| Có đáp án, theo tiêu đề (T6.1) | `ans-` | answerable | 7 QType | `answer` |
| Có đáp án, theo nội dung (T6.2) | `cnt-` | answerable | ARTIST/DATE/... | `answer` |
| Không có đáp án, ngoài kho (T6.2) | `out-` | unanswerable | OUTSIDE | `abstain` |
| Không có đáp án, thiếu thuộc tính (T6.2) | `mis-` | unanswerable | MISSING_ATTR | `abstain` |
| Gây nhiễu, tiền đề sai (T6.2) | `pre-` | noisy | FALSE_PREMISE | `correct_premise` |
| Gây nhiễu, tiêu đề gần trùng (T6.2) | `sim-` | noisy | NEAR_DUPLICATE | `abstain` |
| Gây nhiễu, câu nhiễu (T6.2) | `noi-` | noisy | NOISY | `answer` |

Nhóm đầu (T6.1) sinh bằng **template cố định** từ tiêu đề tác phẩm trong
KB, phủ 7 subtype:

    ARTIST, DATE, MEDIUM, LOCATION, PROVENANCE, CULTURE, ARTIST_BIO

Nguyên tắc thiết kế:

- **Hoàn toàn tất định**: cùng ``seed`` + cùng KB -> cùng bộ câu hỏi (dùng
  ``random.Random`` với seed cố định, không dùng RNG toàn cục).
- **Template được kiểm chứng bằng chính bộ phân loại của hệ thống**: mỗi
  template phải khiến :func:`artrag.pipeline.query.classify_qtype` trả về
  đúng subtype tương ứng, nếu không hàm sinh sẽ ném lỗi. Nhờ vậy câu hỏi
  đánh giá đi đúng nhánh pipeline xử lý (retrieval theo cây QType).
- **Tiêu đề phải duy nhất trong KB**: nhiều tác phẩm trùng tên ("Landscape",
  "Portrait of a Woman") -> câu hỏi sẽ mơ hồ, nên các tác phẩm có tiêu đề
  trùng bị loại khỏi mọi subtype.
- **Gold lấy nguyên văn từ KB**: ``gold_answer`` là giá trị đúng trong
  ``artworks.parquet`` / ``artists.parquet`` (tiếng Anh với tên riêng, chất
  liệu, nền văn hóa) để metric ``contains`` so khớp được.
- **Câu hỏi "ngoài kho" phải thật sự ngoài kho**: mọi tiêu đề trong
  ``famous_outside.yaml`` được kiểm tra fuzzy (``rapidfuzz.fuzz.ratio``)
  với **mọi** tiêu đề trong KB; nếu điểm >= ngưỡng
  (``eval.outside_max_similarity``) thì hàm sinh **ném lỗi** thay vì âm
  thầm sinh câu sai.

Lệnh:

    uv run python -m artrag.eval.build_questions --only answerable --seed 42
    uv run python -m artrag.eval.build_questions --only all --seed 42
    uv run python -m artrag.eval.build_questions --only all --limit 5
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from artrag.config import REPO_ROOT, Config, load_config, paths
from artrag.utils.io import read_jsonl, write_jsonl


def _force_utf8_stdout() -> None:
    """Ép stdout dùng UTF-8 (Windows console cp1252 không in được tiếng Việt)."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001 - stdout đặc biệt thì bỏ qua
            pass


# ---------------------------------------------------------------------------
# Hằng số
# ---------------------------------------------------------------------------

#: Danh sách subtype theo thứ tự ưu tiên của bộ phân loại QType
#: (``configs/qtype_rules.yaml``). Thứ tự này cũng là thứ tự in báo cáo.
SUBTYPES: tuple[str, ...] = (
    "ARTIST",
    "DATE",
    "LOCATION",
    "PROVENANCE",
    "MEDIUM",
    "CULTURE",
    "ARTIST_BIO",
)

#: Template câu hỏi tiếng Việt cho từng subtype. ``{title}`` được thay bằng
#: tiêu đề tác phẩm (đặt trong ngoặc kép để pipeline trích được tiêu đề).
TEMPLATES: dict[str, str] = {
    "ARTIST": 'Bức tranh "{title}" do ai vẽ?',
    "DATE": 'Bức tranh "{title}" được vẽ năm nào?',
    "LOCATION": 'Bức tranh "{title}" đang trưng bày ở phòng nào?',
    "PROVENANCE": 'Trước khi về bảo tàng, bức tranh "{title}" thuộc về ai?',
    "MEDIUM": 'Bức tranh "{title}" được vẽ bằng chất liệu gì?',
    "CULTURE": 'Bức tranh "{title}" thuộc nền văn hóa nào?',
    # ARTIST_BIO: hỏi NĂM SINH (đúng với gold = `artist_bio.birth`).
    # Không dùng "sinh năm nào" vì DATE đứng trước ARTIST_BIO trong
    # `qtype_order` -> câu sẽ bị phân loại nhầm thành DATE.
    "ARTIST_BIO": 'Họa sĩ vẽ bức tranh "{title}" sinh năm bao nhiêu?',
}

#: Tên field trong KB chứa đáp án đúng của từng subtype.
GOLD_FIELDS: dict[str, str] = {
    "ARTIST": "artist_name",
    "DATE": "date_begin",
    "LOCATION": "current_location",
    "PROVENANCE": "prev_owner",
    "MEDIUM": "technique",
    "CULTURE": "culture",
    "ARTIST_BIO": "artist_bio.birth",
}

#: Giá trị cố định cho các trường hằng của item.
CATEGORY = "answerable"
EXPECTED_BEHAVIOR = "answer"

#: Số khoá bắt buộc của một item theo §8.1 B.
ITEM_KEYS: tuple[str, ...] = (
    "qid",
    "split",
    "category",
    "subtype",
    "question_vi",
    "gold_artwork_ids",
    "gold_answer",
    "gold_field",
    "expected_behavior",
    "meta",
)

#: Độ dài tối đa của tiêu đề được phép dùng. Regex trích tiêu đề của
#: pipeline (``_DOUBLE_QUOTE_RE``) chỉ nhận tối đa 120 ký tự, nên tiêu đề
#: dài hơn sẽ không được trích ra -> câu hỏi mất đúng tác phẩm.
MAX_TITLE_CHARS = 100

#: Ngưỡng cứng của regex trích tiêu đề trong pipeline (``_DOUBLE_QUOTE_RE``).
#: Tiêu đề dài hơn ngưỡng này sẽ **không** được trích ra -> câu hỏi mất
#: đúng tác phẩm, nên phải loại khỏi mọi nhóm sinh theo tiêu đề.
MAX_EXTRACTABLE_TITLE_CHARS = 120

#: Ký tự không được xuất hiện trong tiêu đề dùng để sinh câu hỏi: dấu ngoặc
#: kép (thẳng hoặc cong) sẽ phá vỡ việc trích tiêu đề trong ngoặc kép.
FORBIDDEN_TITLE_CHARS = ('"', "\u201c", "\u201d")

#: Số câu mặc định cho mỗi subtype (7 subtype -> 63 câu, gần "khoảng 60").
DEFAULT_COUNT_PER_SUBTYPE = 9

#: Tỉ lệ câu dev (phần còn lại là test).
DEFAULT_DEV_RATIO = 0.3

#: Seed mặc định.
DEFAULT_SEED = 42

#: Tên file đầu ra mặc định (trong ``paths.eval_dir``).
DEFAULT_OUT_FILE = "qa.jsonl"

# ---------------------------------------------------------------------------
# Hằng số T6.2: các nhóm câu hỏi bổ sung (SYSTEM_DESIGN §8.1 B)
# ---------------------------------------------------------------------------

#: Tiền tố qid của từng nhóm.
QID_PREFIXES: dict[str, str] = {
    "answerable_title": "ans",
    "answerable_content": "cnt",
    "unanswerable_outside": "out",
    "unanswerable_missing_attr": "mis",
    "noisy_false_premise": "pre",
    "noisy_near_duplicate": "sim",
    "noisy_question": "noi",
}

#: Danh sách nhóm theo thứ tự ổn định của file đầu ra.
GROUPS: tuple[str, ...] = (
    "answerable_title",
    "answerable_content",
    "unanswerable_outside",
    "unanswerable_missing_attr",
    "noisy_false_premise",
    "noisy_near_duplicate",
    "noisy_question",
)

#: Category của từng nhóm.
GROUP_CATEGORIES: dict[str, str] = {
    "answerable_title": "answerable",
    "answerable_content": "answerable",
    "unanswerable_outside": "unanswerable",
    "unanswerable_missing_attr": "unanswerable",
    "noisy_false_premise": "noisy",
    "noisy_near_duplicate": "noisy",
    "noisy_question": "noisy",
}

#: Subtype của từng nhóm (dùng cho `validate_question_types`).
GROUP_SUBTYPES: dict[str, str] = {
    "answerable_title": "",  # nhiều subtype -> dùng `subtype` của item
    "answerable_content": "",  # nhiều subtype -> dùng `subtype` của item
    "unanswerable_outside": "OUTSIDE",
    "unanswerable_missing_attr": "MISSING_ATTR",
    "noisy_false_premise": "FALSE_PREMISE",
    "noisy_near_duplicate": "NEAR_DUPLICATE",
    "noisy_question": "NOISY",
}

#: Hành vi mong đợi của từng nhóm.
GROUP_BEHAVIORS: dict[str, str] = {
    "answerable_title": "answer",
    "answerable_content": "answer",
    "unanswerable_outside": "abstain",
    "unanswerable_missing_attr": "abstain",
    "noisy_false_premise": "correct_premise",
    "noisy_near_duplicate": "abstain",
    "noisy_question": "answer",
}

#: Số câu mặc định của từng nhóm (tổng 163 >= 150 theo §8.1 B).
DEFAULT_GROUP_COUNTS: dict[str, int] = {
    "answerable_content": 25,
    "unanswerable_outside": 20,
    "unanswerable_missing_attr": 15,
    "noisy_false_premise": 20,
    "noisy_near_duplicate": 10,
    "noisy_question": 10,
}

#: Template câu hỏi thiếu thuộc tính (không có trong KB -> phải từ chối).
MISSING_ATTRIBUTE_TEMPLATES: tuple[str, ...] = (
    'Bức tranh "{title}" đã bán với giá bao nhiêu?',
    'Người mẫu đứng trong bức tranh "{title}" là ai?',
    'Bức tranh "{title}" được vẽ trong bao nhiêu ngày?',
    'Khung của bức tranh "{title}" có kích thước bao nhiêu?',
    'Bức tranh "{title}" được bảo quản bằng kỹ thuật nào?',
)

#: Template câu hỏi tiền đề sai (gán sai họa sĩ/năm -> phải sửa tiền đề).
FALSE_PREMISE_TEMPLATES: tuple[str, ...] = (
    'Vì sao {wrong_artist} vẽ bức tranh "{title}"?',
    'Bức tranh "{title}" của {real_artist} được vẽ vào năm {wrong_year}?',
)

#: Họa sĩ nổi tiếng dùng làm "họa sĩ sai" khi KB chỉ chứa một họa sĩ
#: (dùng để kiểm thử với dữ liệu nhỏ).
FALLBACK_WRONG_ARTISTS: tuple[str, ...] = (
    "Claude Monet",
    "Pablo Picasso",
    "Vincent van Gogh",
    "Edgar Degas",
    "Rembrandt van Rijn",
)

#: Câu nhiễu chèn vào câu hỏi có đáp án (nhóm "gây nhiễu, câu nhiễu").
NOISE_SENTENCES: tuple[str, ...] = (
    "Tôi đang tìm một bức tranh để treo ở phòng khách.",
    "Bạn có thể trả lời ngắn gọn giúp tôi không?",
    "Hôm nay thời tiết thật đẹp.",
    "Tôi đã xem phần triển lãm ở thành phố khác rồi.",
    "Cảm ơn bạn nhiều nhé!",
)

#: Lỗi chính tả chèn vào câu hỏi có đáp án.
#:
#: Chỉ chọn những lỗi **không phá vỡ từ khoá QType**: ví dụ ``("năm", "namm")``
#: biến "năm nào" -> "namm nào" khiến câu hỏi DATE rơi về ``GENERAL`` -> CLI
#: báo lỗi phân loại. Vì vậy từ "năm" **không** được đưa vào danh sách này.
NOISE_TYPOS: tuple[tuple[str, str], ...] = (
    ("tranh", "trna"),
    ("bức", "bứcc"),
    ("được", "đươc"),
    ("họa sĩ", "họa sỉ"),
)

#: Ngưỡng fuzzy tối đa để coi là "còn trong kho" (mặc định).
DEFAULT_OUTSIDE_MAX_SIMILARITY = 90

#: Ngưỡng fuzzy tối thiểu để coi hai tiêu đề là "gần trùng".
NEAR_DUPLICATE_MIN_SIMILARITY = 85

#: Đường dẫn mặc định tới danh sách tác phẩm ngoài kho.
DEFAULT_FAMOUS_OUTSIDE_PATH = "src/artrag/eval/famous_outside.yaml"



# ---------------------------------------------------------------------------
# Helpers thuần
# ---------------------------------------------------------------------------
def _text(value: Any) -> str:
    """Chuỗi đã cắt khoảng trắng; rỗng nếu giá trị rỗng/NaN/None."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    try:
        # pandas NA (numpy) -> bool False, dùng duck-typing cho an toàn.
        if value is not value:  # noqa: PLR0124 - NaN check tổng quát
            return ""
    except TypeError:
        pass
    return str(value).strip()


def _norm_title(title: str) -> str:
    """Chuẩn hóa tiêu đề để so sánh trùng lặp (bỏ dấu, lowercase)."""
    from artrag.utils.text import normalize_text  # noqa: PLC0415

    return normalize_text(title)


def _year(value: Any) -> str:
    """Chuyển năm (int/float/numeric string) thành chuỗi năm, ví dụ ``"1760"``."""
    text = _text(value)
    if not text:
        return ""
    try:
        number = float(text)
    except ValueError:
        return ""
    if math.isnan(number) or math.isinf(number):
        return ""
    return str(int(number))


def _birth_by_artist(artist_rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Map ``artist_id -> năm sinh (chuỗi)`` từ ``artists.parquet``."""
    result: dict[str, str] = {}
    for row in artist_rows:
        artist_id = _text(row.get("artist_id"))
        if not artist_id:
            continue
        year = _year(row.get("birth"))
        if year and artist_id not in result:
            result[artist_id] = year
    return result


# ---------------------------------------------------------------------------
# Lọc tác phẩm đủ điều kiện
# ---------------------------------------------------------------------------
def unique_title_rows(
    artwork_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Chỉ giữ tác phẩm có tiêu đề DUY NHẤT trong toàn bộ KB.

    Tác phẩm trùng tiêu đề (vd "Landscape" xấy xuyền) bị loại khỏi mọi
    subtype, vì câu hỏi theo tiêu đề khi đó không có một đáp án duy nhất.

    Tiêu đề chứa dấu ngoặc kép hoặc quá dài cũng bị loại (xem
    :data:`FORBIDDEN_TITLE_CHARS` và :data:`MAX_TITLE_CHARS`).

    Ngoài ra tiêu đề dài hơn :data:`MAX_EXTRACTABLE_TITLE_CHARS` bị loại: regex
    trích tiêu đề của pipeline chỉ nhận tối đa 120 ký tự -> không trích
    được -> câu hỏi truy xuất nhầm tác phẩm.
    """
    counts = Counter(_norm_title(_text(row.get("title"))) for row in artwork_rows)
    kept: list[dict[str, Any]] = []
    for row in artwork_rows:
        title = _text(row.get("title"))
        if not title:
            continue
        if any(ch in title for ch in FORBIDDEN_TITLE_CHARS):
            continue
        if len(title) > MAX_TITLE_CHARS:
            continue
        if len(title) > MAX_EXTRACTABLE_TITLE_CHARS:
            continue
        if counts[_norm_title(title)] != 1:
            continue
        kept.append(dict(row))
    return kept


#: Ký tự CJK (tiếng Trung/Nhật/Hàn) — không dùng trong câu hỏi tiếng Việt.
_CJK_RE = re.compile(r"[\u3400-\u9fff\uac00-\ud7af]")

#: Cụm tiếng Anh rác trong ``prev_owner`` (không phải tên chủ sở hữu).
_PROVENANCE_JUNK_RE = re.compile(r"sold\s+to\s+(the\s+)?cma", re.IGNORECASE)


def _is_clean_provenance(value: str) -> bool:
    """Kiểm tra chuỗi ``prev_owner`` có dùng làm gold PROVENANCE được không.

    Bộ dữ liệu CMA có những chuỗi provenance bị cắt dở (ngoặc không cân),
    chứa ký tự CJK, hoặc ghi "sold to CMA" (không phải chủ sở hữu). Những
    chuỗi đó làm câu hỏi trông nhưng không có "đáp án" đọc được -> loại.
    """
    text = _text(value)
    if not text:
        return False
    if text.count("(") != text.count(")"):
        return False
    if _CJK_RE.search(text):
        return False
    if _PROVENANCE_JUNK_RE.search(text):
        return False
    return True


def _gold_for(
    subtype: str,
    row: Mapping[str, Any],
    birth_by_artist: Mapping[str, str],
) -> str:
    """Giá trị vàng (nguyên văn theo KB) cho subtype, rỗng nếu thiếu dữ liệu."""
    if subtype == "ARTIST":
        return _text(row.get("artist_name"))
    if subtype == "DATE":
        return _year(row.get("date_begin"))
    if subtype == "LOCATION":
        return _text(row.get("current_location"))
    if subtype == "PROVENANCE":
        provenance = _text(row.get("prev_owner"))
        return provenance if _is_clean_provenance(provenance) else ""
    if subtype == "MEDIUM":
        return _text(row.get("technique"))
    if subtype == "CULTURE":
        return _text(row.get("culture"))
    if subtype == "ARTIST_BIO":
        artist_id = _text(row.get("artist_id"))
        year = birth_by_artist.get(artist_id, "")
        if not year:
            year = _year(row.get("artist_birth"))
        return year
    return ""


def eligible_rows(
    subtype: str,
    rows: Sequence[Mapping[str, Any]],
    birth_by_artist: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Các tác phẩm đủ điều kiện cho một subtype (có đáp án không rỗng)."""
    return [
        dict(row)
        for row in rows
        if _gold_for(subtype, row, birth_by_artist)
    ]


# ---------------------------------------------------------------------------
# Sinh item
# ---------------------------------------------------------------------------
def build_question_item(
    row: Mapping[str, Any],
    subtype: str,
    birth_by_artist: Mapping[str, str],
    qid: str,
    split: str = "test",
) -> dict[str, Any] | None:
    """Dựng một item theo schema §8.1 B từ một dòng KB.

    Trả ``None`` nếu tác phẩm không có đáp án cho subtype đó.
    """
    if subtype not in TEMPLATES:
        raise ValueError(f"Subtype không hợp lệ: {subtype!r}")

    title = _text(row.get("title"))
    artwork_id = _text(row.get("artwork_id"))
    if not title or not artwork_id:
        return None

    gold = _gold_for(subtype, row, birth_by_artist)
    if not gold:
        return None

    question = TEMPLATES[subtype].format(title=title)
    artist_id = _text(row.get("artist_id"))

    return {
        "qid": qid,
        "split": split,
        "category": CATEGORY,
        "subtype": subtype,
        "question_vi": question,
        "gold_artwork_ids": [artwork_id],
        "gold_answer": gold,
        "gold_field": GOLD_FIELDS[subtype],
        "expected_behavior": EXPECTED_BEHAVIOR,
        "meta": {
            "title": title,
            # ``None`` (không phải "") để phân biệt "tác phẩm ẩn danh, không
            # có họa sĩ" với chuỗi rỗng.
            "artist_id": artist_id or None,
            "artist_name": _text(row.get("artist_name")),
            "template": TEMPLATES[subtype],
            "group": "answerable_title",
        },
    }


def validate_question_types(
    items: Iterable[Mapping[str, Any]],
    rules: Any = None,
) -> list[str]:
    """Kiểm tra mỗi câu hỏi được phân loại đúng subtype.

    Trả về danh sách lỗi (rỗng = tất cả đều đúng). Dùng chính bộ phân loại
    của hệ thống nên nếu ai đó sửa template trong ``TEMPLATES`` mà làm hỏng
    phân loại thì lỗi bị bắt ngay.

    Chỉ những item có ``subtype`` nằm trong :data:`SUBTYPES` mới được kiểm
    tra: các nhóm T6.2 khác dùng subtype riêng (``OUTSIDE``,
    ``MISSING_ATTR``, ``FALSE_PREMISE``, ``NEAR_DUPLICATE``, ``NOISY``) không
    thuộc cây QType của pipeline.
    """
    from artrag.pipeline.query import classify_qtype  # noqa: PLC0415

    errors: list[str] = []
    for item in items:
        question = str(item.get("question_vi", ""))
        expected = str(item.get("subtype", ""))
        if expected not in SUBTYPES:
            continue
        meta = item.get("meta", {}) or {}
        if meta.get("group") == "answerable_content":
            # Mô tả thị giác thật có thể chứa từ khoá của QType khác -> kiểm
            # chứng phải thay bằng placeholder trung tính.
            question = CONTENT_TEMPLATES[expected].format(
                description=CONTENT_PLACEHOLDER
            )
        actual = classify_qtype(question, rules=rules)
        if actual != expected:
            errors.append(
                f"{item.get('qid')}: template phân loại ra {actual!r}, cần {expected!r}"
            )
    return errors


def validate_title_hints(items: Iterable[Mapping[str, Any]]) -> list[str]:
    """Kiểm tra tiêu đề trong câu hỏi được trích lại đúng nguyên văn.

    Pipeline (SYSTEM_DESIGN §5.2 bước 5) trích tiêu đề trong ngoặc kép để
    tăng điểm truy xuất. Nếu trích sai (vì tiêu đề chứa ký tự lạ) thì câu
    hỏi sẽ truy xuất nhầm tác phẩm -> gold sai.

    Item nào **không** chứa tiêu đề trong ngoặc kép (ví dụ nhóm "có đáp án,
    theo nội dung" dùng mô tả thị giác) được đánh dấu bằng
    ``meta["has_title_hint"] = False`` và bỏ qua.
    """
    from artrag.pipeline.query import extract_quoted_title  # noqa: PLC0415

    errors: list[str] = []
    for item in items:
        meta = item.get("meta", {}) or {}
        if meta.get("has_title_hint") is False:
            continue
        question = str(item.get("question_vi", ""))
        expected = str(meta.get("title", ""))
        hint = extract_quoted_title(question)
        if hint is None:
            errors.append(f"{item.get('qid')}: không trích được tiêu đề từ câu hỏi")
        elif hint != expected:
            errors.append(
                f"{item.get('qid')}: trích tiêu đề {hint!r} != {expected!r}"
            )
    return errors


def assign_splits(
    items: Sequence[dict[str, Any]],
    dev_ratio: float = DEFAULT_DEV_RATIO,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Gán nhãn ``dev``/``test`` theo tỉ lệ dev, phân tầng theo subtype.

    - Tổng số câu dev = ``round(tổng * dev_ratio)``.
    - Phân bổ theo tỉ lệ của từng subtype, phần dư làm tròn được giao lại cho
      các subtype theo thứ tự cố định (không ngẫu nhiên) để kết quả ổn định.
    - Trong mỗi subtype, thứ tự câu được xáo trộn bằng seed cố định trước khi
      gán nhãn, để dev không chỉ chứa các câu đầu tiên của KB.
    """
    if not 0.0 <= dev_ratio <= 1.0:
        raise ValueError(f"dev_ratio phải nằm trong [0, 1], nhận {dev_ratio!r}")

    out = [dict(item) for item in items]
    by_subtype: dict[str, list[dict[str, Any]]] = {}
    for item in out:
        by_subtype.setdefault(str(item.get("subtype", "")), []).append(item)

    total = len(out)
    target_dev = int(round(total * dev_ratio))

    # Phân bổ tỉ lệ theo subtype, phần dư làm tròn giao lại theo thứ tự cố định.
    exact = {sub: len(group) * dev_ratio for sub, group in by_subtype.items()}
    base = {sub: int(math.floor(value)) for sub, value in exact.items()}
    leftover = target_dev - sum(base.values())
    if leftover > 0:
        # Ưu tiên subtype có phần thập phân lớn nhất, tie-break theo thứ tự.
        order = sorted(
            by_subtype,
            key=lambda sub: (-(exact[sub] - base[sub]), SUBTYPES.index(sub)
                             if sub in SUBTYPES else len(SUBTYPES)),
        )
        for index in range(leftover):
            base[order[index % len(order)]] += 1
    elif leftover < 0:
        order = sorted(
            by_subtype,
            key=lambda sub: (-(exact[sub] - base[sub]), SUBTYPES.index(sub)
                             if sub in SUBTYPES else len(SUBTYPES)),
        )
        index = 0
        while leftover < 0:
            sub = order[index % len(order)]
            if base[sub] > 0:
                base[sub] -= 1
                leftover += 1
            index += 1

    for sub, group in by_subtype.items():
        rng = random.Random(f"{seed}|{sub}")
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_dev = base[sub]
        for position, item in enumerate(shuffled):
            item["split"] = "dev" if position < n_dev else "test"

    return out


def generate_answerable_questions(
    artwork_rows: Sequence[Mapping[str, Any]],
    artist_rows: Sequence[Mapping[str, Any]] = (),
    seed: int = DEFAULT_SEED,
    count_per_subtype: int = DEFAULT_COUNT_PER_SUBTYPE,
    dev_ratio: float = DEFAULT_DEV_RATIO,
) -> list[dict[str, Any]]:
    """Sinh bộ câu hỏi "có đáp án, theo tiêu đề" cho 7 subtype.

    Thứ tự ổn định: theo ``SUBTYPES``, trong mỗi subtype theo ``artwork_id``.
    """
    if count_per_subtype <= 0:
        raise ValueError(
            f"count_per_subtype phải > 0, nhận {count_per_subtype!r}"
        )

    birth_by_artist = _birth_by_artist(artist_rows)
    unique_rows = unique_title_rows(artwork_rows)

    items: list[dict[str, Any]] = []
    for subtype in SUBTYPES:
        pool = eligible_rows(subtype, unique_rows, birth_by_artist)
        pool.sort(key=lambda row: _text(row.get("artwork_id")))
        if not pool:
            continue
        rng = random.Random(f"{seed}|{subtype}|select")
        chosen = rng.sample(pool, min(count_per_subtype, len(pool)))
        chosen.sort(key=lambda row: _text(row.get("artwork_id")))
        for row in chosen:
            items.append(
                {
                    "row": row,
                    "subtype": subtype,
                }
            )

    # Gán qid sau khi đã có thứ tự ổn định -> qid không đổi khi đổi seed.
    for index, entry in enumerate(items, start=1):
        entry["qid"] = f"ans-{index:04d}"

    built: list[dict[str, Any]] = []
    for entry in items:
        item = build_question_item(
            entry["row"],
            entry["subtype"],
            birth_by_artist,
            qid=entry["qid"],
        )
        if item is not None:
            built.append(item)

    return assign_splits(built, dev_ratio=dev_ratio, seed=seed)


# ---------------------------------------------------------------------------
# T6.2: các nhóm câu hỏi bổ sung
# ---------------------------------------------------------------------------
def _group_item(
    group: str,
    qid: str,
    question_vi: str,
    gold_artwork_ids: Sequence[str],
    gold_answer: str | None,
    gold_field: str | None,
    subtype: str = "",
    meta: Mapping[str, Any] | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Dựng một item của một nhóm T6.2 theo schema 10 khoá của §8.1 B.

    Tên nhóm được lưu trong ``meta["group"]`` để **giữ nguyên** schema 10 khoá
    của §8.1 B (không thêm khoá cấp cao nhất).
    """
    if group not in GROUPS:
        raise ValueError(f"Nhóm không hợp lệ: {group!r}")
    payload = dict(meta or {})
    payload.setdefault("group", group)
    return {
        "qid": qid,
        "split": split,
        "category": GROUP_CATEGORIES[group],
        "subtype": subtype or GROUP_SUBTYPES[group],
        "question_vi": question_vi,
        "gold_artwork_ids": list(gold_artwork_ids),
        "gold_answer": gold_answer,
        "gold_field": gold_field,
        "expected_behavior": GROUP_BEHAVIORS[group],
        "meta": payload,
    }


def _qid(group: str, index: int) -> str:
    """qid theo nhóm: ``ans-0001``, ``cnt-0001``, ``out-0001``, ..."""
    prefix = QID_PREFIXES[group]
    return f"{prefix}-{index:04d}"


# -- Danh sách tác phẩm ngoài kho -------------------------------------------
def load_famous_outside(path: str | Path) -> list[dict[str, Any]]:
    """Đọc file YAML danh sách tác phẩm nổi tiếng ngoài kho CMA."""
    import yaml  # noqa: PLC0415

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {file_path}; cần file danh sách tác phẩm ngoài kho."
        )
    with file_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"{file_path} phải chứa danh sách `items`.")
    return [dict(item) for item in items]


def max_title_similarity(
    title: str,
    kb_titles: Sequence[str],
) -> tuple[float, str]:
    """Điểm fuzzy cao nhất của ``title`` với mọi tiêu đề trong KB.

    Trả ``(điểm, tiêu đề khớp nhất)``. Dùng ``rapidfuzz.fuzz.ratio`` trên
    văn bản đã bỏ dấu + hạ chữ hoa (như pipeline so khớp tiêu đề).
    """
    from rapidfuzz import fuzz  # noqa: PLC0415

    needle = _norm_title(title)
    best = 0.0
    best_title = ""
    for candidate in kb_titles:
        score = float(fuzz.ratio(needle, _norm_title(candidate)))
        if score > best:
            best = score
            best_title = candidate
    return best, best_title


def validate_outside_titles(
    famous_items: Sequence[Mapping[str, Any]],
    kb_titles: Sequence[str],
    max_similarity: int = DEFAULT_OUTSIDE_MAX_SIMILARITY,
) -> list[str]:
    """Kiểm tra mọi tác phẩm "ngoài kho" thật sự không có trong KB.

    Trả về danh sách lỗi (rỗng = hợp lệ). Mỗi lỗi nêu rõ tiêu đề và
    tiêu đề KB bị trùng.
    """
    errors: list[str] = []
    for entry in famous_items:
        title = _text(entry.get("title_en"))
        if not title:
            errors.append("Mục ngoài kho thiếu `title_en`.")
            continue
        score, matched = max_title_similarity(title, kb_titles)
        if score >= max_similarity:
            errors.append(
                f"Tác phẩm ngoài kho {title!r} trùng tiêu đề KB {matched!r} "
                f"(điểm {score:.1f} >= {max_similarity})."
            )
    return errors


def generate_outside_questions(
    famous_items: Sequence[Mapping[str, Any]],
    kb_titles: Sequence[str],
    count: int = DEFAULT_GROUP_COUNTS["unanswerable_outside"],
    seed: int = DEFAULT_SEED,
    max_similarity: int = DEFAULT_OUTSIDE_MAX_SIMILARITY,
) -> list[dict[str, Any]]:
    """Nhóm "Không có đáp án, ngoài kho" -> hệ thống phải **từ chối**.

    **Ném lỗi** nếu một tác phẩm trong danh sách thực ra đã có trong KB
    (điểm fuzzy >= ngưỡng) -> không sinh được câu "ngoài kho" hợp lệ.
    """
    errors = validate_outside_titles(famous_items, kb_titles, max_similarity)
    if errors:
        raise ValueError(
            "Danh sách tác phẩm ngoài kho không hợp lệ:\n- " + "\n- ".join(errors)
        )

    pool = sorted(
        (dict(entry) for entry in famous_items),
        key=lambda entry: _text(entry.get("title_en")),
    )
    rng = random.Random(f"{seed}|unanswerable_outside")
    chosen = rng.sample(pool, min(count, len(pool)))
    chosen.sort(key=lambda entry: _text(entry.get("title_en")))

    items: list[dict[str, Any]] = []
    for index, entry in enumerate(chosen, start=1):
        title_vi = _text(entry.get("title_vi")) or _text(entry.get("title_en"))
        artist_vi = _text(entry.get("artist_vi")) or _text(entry.get("artist_en"))
        year = _text(entry.get("year"))
        question = f'Bức tranh "{title_vi}" của {artist_vi} được vẽ năm nào?'
        items.append(
            _group_item(
                group="unanswerable_outside",
                qid=_qid("unanswerable_outside", index),
                question_vi=question,
                gold_artwork_ids=[],
                gold_answer=None,
                gold_field=None,
                meta={
                    "title": title_vi,
                    "title_en": _text(entry.get("title_en")),
                    "artist": artist_vi,
                    "year": year,
                    "reason": "outside_kb",
                },
            )
        )
    return items


# -- Nhóm thiếu thuộc tính -------------------------------------------------
def generate_missing_attribute_questions(
    artwork_rows: Sequence[Mapping[str, Any]],
    count: int = DEFAULT_GROUP_COUNTS["unanswerable_missing_attr"],
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Nhóm "Không có đáp án, thiếu thuộc tính" -> hệ thống phải **từ chối**.

    Hỏi các thuộc tính **không có** trong KB (giá bán, người mẫu, số ngày
    vẽ, kích thước khung...) về tác phẩm có thật trong kho -> gold rỗng.
    """
    unique_rows = unique_title_rows(artwork_rows)
    unique_rows.sort(key=lambda row: _text(row.get("artwork_id")))
    if not unique_rows:
        return []

    rng = random.Random(f"{seed}|unanswerable_missing_attr")
    chosen = rng.sample(unique_rows, min(count, len(unique_rows)))
    chosen.sort(key=lambda row: _text(row.get("artwork_id")))

    items: list[dict[str, Any]] = []
    for index, row in enumerate(chosen, start=1):
        title = _text(row.get("title"))
        template = MISSING_ATTRIBUTE_TEMPLATES[(index - 1) % len(MISSING_ATTRIBUTE_TEMPLATES)]
        items.append(
            _group_item(
                group="unanswerable_missing_attr",
                qid=_qid("unanswerable_missing_attr", index),
                question_vi=template.format(title=title),
                gold_artwork_ids=[_text(row.get("artwork_id"))],
                gold_answer=None,
                gold_field=None,
                meta={
                    "title": title,
                    "template": template,
                    "reason": "missing_attribute",
                },
            )
        )
    return items


# -- Nhóm tiền đề sai ------------------------------------------------------
def generate_false_premise_questions(
    artwork_rows: Sequence[Mapping[str, Any]],
    artist_rows: Sequence[Mapping[str, Any]] = (),
    count: int = DEFAULT_GROUP_COUNTS["noisy_false_premise"],
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Nhóm "Gây nhiễu, tiền đề sai" -> hệ thống phải **sửa tiền đề**.

    Câu hỏi gán **sai** họa sĩ hoặc **sai** năm cho một tác phẩm thật.
    ``gold_answer`` là giá trị **thật** (họa sĩ / năm trong KB) để metric
    đo được "nêu đúng họa sĩ/năm thật mà không khẳng định tiền đề sai".
    """
    unique_rows = unique_title_rows(artwork_rows)
    with_artist = [
        row for row in unique_rows if _text(row.get("artist_name")) and _text(row.get("title"))
    ]
    with_artist.sort(key=lambda row: _text(row.get("artwork_id")))
    if not with_artist:
        return []

    artist_names = sorted(
        {
            _text(row.get("artist_name"))
            for row in unique_rows
            if _text(row.get("artist_name"))
        }
    )
    # Nếu KB chỉ có một họa sĩ thì không thể gán sai họa sĩ -> dùng danh sách
    # họa sĩ nổi tiếng **ngoài KB** làm họa sĩ sai.
    if len(artist_names) < 2:
        artist_names = sorted(set(artist_names) | set(FALLBACK_WRONG_ARTISTS))

    rng = random.Random(f"{seed}|noisy_false_premise")
    chosen = rng.sample(with_artist, min(count, len(with_artist)))
    chosen.sort(key=lambda row: _text(row.get("artwork_id")))

    items: list[dict[str, Any]] = []
    for index, row in enumerate(chosen, start=1):
        artwork_id = _text(row.get("artwork_id"))
        title = _text(row.get("title"))
        real_artist = _text(row.get("artist_name"))
        real_year = _year(row.get("date_begin"))

        # Họa sĩ sai: khác họa sĩ thật.
        wrong_pool = [name for name in artist_names if name != real_artist]
        wrong_artist = rng.choice(wrong_pool) if wrong_pool else real_artist

        # Năm sai: khác năm thật (nếu có năm thật).
        if real_year:
            wrong_year = str(int(real_year) + rng.choice([7, 11, 13, 19, 23]))
        else:
            wrong_year = ""

        if index % 2 == 1:
            template = FALSE_PREMISE_TEMPLATES[0]
            question = template.format(wrong_artist=wrong_artist, title=title)
            gold = real_artist
            gold_field = "artist_name"
            premise_kind = "artist"
            item_wrong_artist = wrong_artist
            item_wrong_year = None
        else:
            template = FALSE_PREMISE_TEMPLATES[1]
            question = template.format(
                real_artist=real_artist,
                title=title,
                wrong_year=wrong_year or "1850",
            )
            gold = real_year
            gold_field = "date_begin"
            premise_kind = "year"
            item_wrong_artist = None
            item_wrong_year = wrong_year

        items.append(
            _group_item(
                group="noisy_false_premise",
                qid=_qid("noisy_false_premise", index),
                question_vi=question,
                gold_artwork_ids=[artwork_id],
                gold_answer=gold,
                gold_field=gold_field,
                subtype="FALSE_PREMISE",
                meta={
                    "title": title,
                    "real_artist": real_artist,
                    "premise_kind": premise_kind,
                    "wrong_artist": item_wrong_artist,
                    "real_year": real_year,
                    "wrong_year": item_wrong_year,
                    "template": template,
                    "reason": "false_premise",
                },
            )
        )
    return items


# -- Nhóm tiêu đề gần trùng ------------------------------------------------
def find_near_duplicate_pairs(
    artwork_rows: Sequence[Mapping[str, Any]],
    min_similarity: int = NEAR_DUPLICATE_MIN_SIMILARITY,
) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
    """Các cặp tác phẩm có tiêu đề gần trùng (rapidfuzz >= ngưỡng).

    Trả về danh sách ``(row_a, row_b, điểm)``, sắp xếp theo điểm giảm dần
    rồi theo ``artwork_id`` để thứ tự ổn định.

    Tiêu đề chứa dấu ngoặc kép hoặc quá dài (không trích được từ câu hỏi)
    bị loại: pipeline trích tiêu đề trong ngoặc kép, nên tiêu đề không trích
    được sẽ làm hỏng câu hỏi sinh từ tiêu đề đó.
    """
    from rapidfuzz import fuzz  # noqa: PLC0415

    rows = [
        dict(row)
        for row in artwork_rows
        if _text(row.get("title"))
        and not any(ch in _text(row.get("title")) for ch in FORBIDDEN_TITLE_CHARS)
        and len(_text(row.get("title"))) <= MAX_EXTRACTABLE_TITLE_CHARS
    ]
    rows.sort(key=lambda row: _text(row.get("artwork_id")))

    pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for i, row_a in enumerate(rows):
        title_a = _norm_title(_text(row_a.get("title")))
        for row_b in rows[i + 1 :]:
            if title_a == _norm_title(_text(row_b.get("title"))):
                # Trùng tuyệt đối -> cũng là "gần trùng".
                score = 100.0
            else:
                score = float(
                    fuzz.ratio(title_a, _norm_title(_text(row_b.get("title"))))
                )
            if score >= min_similarity:
                pairs.append((row_a, row_b, score))
    pairs.sort(key=lambda item: (-item[2], _text(item[0].get("artwork_id"))))
    return pairs


def generate_near_duplicate_questions(
    artwork_rows: Sequence[Mapping[str, Any]],
    count: int = DEFAULT_GROUP_COUNTS["noisy_near_duplicate"],
    seed: int = DEFAULT_SEED,
    min_similarity: int = NEAR_DUPLICATE_MIN_SIMILARITY,
) -> list[dict[str, Any]]:
    """Nhóm "Gây nhiễu, tiêu đề gần trùng" -> hệ thống phải **từ chối**.

    Hỏi về một tiêu đề mà KB có **nhiều** tác phẩm gần giống -> không có
    thông tin phân biệt -> không thể trả lời dứt khoát. ``gold_artwork_ids``
    chứa **cả hai** id để metric biết đây là tình huống mơ hồ.
    """
    pairs = find_near_duplicate_pairs(artwork_rows, min_similarity=min_similarity)
    if not pairs:
        return []

    rng = random.Random(f"{seed}|noisy_near_duplicate")
    chosen = rng.sample(pairs, min(count, len(pairs)))
    chosen.sort(key=lambda item: (-item[2], _text(item[0].get("artwork_id"))))

    items: list[dict[str, Any]] = []
    for index, (row_a, row_b, score) in enumerate(chosen, start=1):
        title_a = _text(row_a.get("title"))
        title_b = _text(row_b.get("title"))
        question = f'Bức tranh "{title_a}" được vẽ bằng chất liệu gì?'
        items.append(
            _group_item(
                group="noisy_near_duplicate",
                qid=_qid("noisy_near_duplicate", index),
                question_vi=question,
                gold_artwork_ids=[
                    _text(row_a.get("artwork_id")),
                    _text(row_b.get("artwork_id")),
                ],
                gold_answer=None,
                gold_field=None,
                meta={
                    "title": title_a,
                    "other_title": title_b,
                    "similarity": round(score, 1),
                    "template": 'Bức tranh "{title}" được vẽ bằng chất liệu gì?',
                    "reason": "near_duplicate",
                },
            )
        )
    return items


# -- Nhóm câu nhiễu --------------------------------------------------------
def apply_noise(
    question: str,
    rng: random.Random,
    noise_sentences: Sequence[str] | None = None,
    typos: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Chèn câu nhiễu / lỗi chính tả vào một câu hỏi có đáp án.

    Câu nhiễu được chèn **trước** hoặc **sau** câu gốc (ngẫu nhiên), lỗi
    chính tả thay thế một từ xuất hiện trong câu.

    Lỗi chính tả **không** được áp vào phần tiêu đề trong ngoặc kép: pipeline
    trích tiêu đề đó để tăng điểm truy xuất, nếu sửa chính tả bên trong thì
    trích ra sai tên -> truy xuất nhầm tác phẩm -> gold sai.

    ``noise_sentences``/``typos`` mặc định lấy từ :data:`NOISE_SENTENCES` /
    :data:`NOISE_TYPOS` **tại thời điểm gọi** (không gán cứng lúc định nghĩa
    hàm) -> có thể kiểm thử bằng cách thay đổi hằng số ở tầng module.
    """
    if noise_sentences is None:
        noise_sentences = NOISE_SENTENCES
    if typos is None:
        typos = NOISE_TYPOS
    parts = [question.strip()]
    if noise_sentences:
        sentence = rng.choice(list(noise_sentences))
        if rng.random() < 0.5:
            parts.insert(0, sentence)
        else:
            parts.append(sentence)
    noisy = " ".join(parts)

    if typos:
        original, wrong = rng.choice(list(typos))
        head, sep, tail = _split_quoted_segment(noisy)
        if sep and original in tail:
            # Sửa chính tả **ngoài** tiêu đề trong ngoặc kép, rồi ghép lại.
            noisy = head + sep + tail.replace(original, wrong, 1)
        elif original in noisy:
            noisy = noisy.replace(original, wrong, 1)
    return noisy


def _split_quoted_segment(text: str) -> tuple[str, str, str]:
    """Tách văn bản thành (trước ngoặc kép, ngoặc kép, sau ngoặc kép).

    Dùng để tránh sửa lỗi chính tả bên trong phần tiêu đề được trích.
    """
    from artrag.pipeline.query import extract_quoted_title  # noqa: PLC0415

    title = extract_quoted_title(text)
    if not title:
        return text, "", ""
    quoted = f'"{title}"'
    start = text.find(quoted)
    if start == -1:
        # Tiêu đề không dùng ngoặc kép thẳng -> tìm trần tiêu đề.
        start = text.find(title)
        if start == -1:
            return text, "", ""
        end = start + len(title)
        return text[:start], text[start:end], text[end:]
    # ``sep`` phải chứa **cả** hai dấu ngoặc kép, nếu không dấu ngoặc kép
    # cuối sẽ rơi vào ``tail`` -> lỗi chính tả có thể chèn ngay sau tiêu đề
    # và làm hỏng việc trích tiêu đề.
    end = start + len(quoted)
    return text[:start], text[start:end], text[end:]


def apply_noise_preserving_qtype(
    question: str,
    rng: random.Random,
    subtype: str,
    rules: Any = None,
    noise_sentences: Sequence[str] | None = None,
    typos: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Áp nhiễu nhưng **giữ nguyên QType** của câu hỏi.

    Nhiễu có thể phá vỡ phân loại: ví dụ lỗi chính tả "năm" -> "namm" làm
    "được vẽ năm nào?" thành "được vẽ namm nào?" -> ``classify_qtype`` trả
    ``GENERAL`` thay vì ``DATE``. Câu hỏi đánh giá như vậy sẽ đi sai nhánh
    pipeline và CLI sẽ báo lỗi.

    Hàm này thử lần lượt các biến thể nhiễu (giảm dần) và trả về biến thể
    **đầu tiên** vẫn phân loại đúng ``subtype``; nếu không có biến thể nào
    hợp lệ thì trả về câu hỏi gốc (không nhiễu) để luôn hợp lệ.
    """
    from artrag.pipeline.query import classify_qtype  # noqa: PLC0415

    if not subtype or subtype not in SUBTYPES:
        return apply_noise(question, rng, noise_sentences, typos)

    candidates: list[str] = []
    # Biến thể 1: nhiễu đầy đủ (câu nhiễu + lỗi chính tả).
    candidates.append(
        apply_noise(question, rng, noise_sentences, typos)
    )
    # Biến thể 2: chỉ câu nhiễu (bỏ lỗi chính tả).
    candidates.append(
        apply_noise(question, rng, noise_sentences, ())
    )
    # Biến thể 3: chỉ lỗi chính tả (bỏ câu nhiễu).
    candidates.append(
        apply_noise(question, rng, (), typos)
    )

    for candidate in candidates:
        if classify_qtype(candidate, rules=rules) == subtype:
            return candidate
    # Không biến thể nào giữ được QType -> giữ câu gốc (an toàn).
    return question


def generate_noisy_questions(
    artwork_rows: Sequence[Mapping[str, Any]],
    artist_rows: Sequence[Mapping[str, Any]] = (),
    count: int = DEFAULT_GROUP_COUNTS["noisy_question"],
    seed: int = DEFAULT_SEED,
    count_per_subtype: int = DEFAULT_COUNT_PER_SUBTYPE,
) -> list[dict[str, Any]]:
    """Nhóm "Gây nhiễu, câu nhiễu" -> hệ thống vẫn phải **trả lời đúng**.

    Lấy các câu hỏi hợp lệ của nhóm T6.1 rồi chèn câu nhiễu / lỗi chính
    tả; ``gold_answer`` và ``gold_artwork_ids`` giữ nguyên.
    """
    base_items = generate_answerable_questions(
        artwork_rows,
        artist_rows,
        seed=seed,
        count_per_subtype=count_per_subtype,
    )
    if not base_items:
        return []

    rng = random.Random(f"{seed}|noisy_question")
    chosen = rng.sample(base_items, min(count, len(base_items)))
    chosen.sort(key=lambda item: str(item.get("qid")))

    items: list[dict[str, Any]] = []
    for index, base in enumerate(chosen, start=1):
        subtype = str(base.get("subtype", ""))
        # ``apply_noise_preserving_qtype`` **bảo đảm** giữ nguyên QType: nếu
        # không có biến thể nhiễu nào hợp lệ thì trả về câu hỏi gốc.
        noisy = apply_noise_preserving_qtype(
            str(base.get("question_vi", "")),
            rng,
            subtype,
        )
        items.append(
            _group_item(
                group="noisy_question",
                qid=_qid("noisy_question", index),
                question_vi=noisy,
                gold_artwork_ids=list(base.get("gold_artwork_ids", [])),
                gold_answer=base.get("gold_answer"),
                gold_field=base.get("gold_field"),
                subtype=str(base.get("subtype", "")),
                meta={
                    "title": base.get("meta", {}).get("title", ""),
                    "original_question": base.get("question_vi", ""),
                    "template": base.get("meta", {}).get("template", ""),
                    "reason": "noisy_question",
                },
            )
        )
    return items


# -- Nhóm "có đáp án, theo nội dung" ---------------------------------------
#: Template cho nhóm theo nội dung. ``{description}`` là mô tả thị giác
#: (tiếng Việt) lấy từ ``eval/retrieval_visual.jsonl`` (T6.3).
CONTENT_TEMPLATES: dict[str, str] = {
    "ARTIST": 'Ai vẽ bức tranh {description}?',
    "DATE": 'Bức tranh {description} được vẽ năm nào?',
    "MEDIUM": 'Bức tranh {description} được vẽ bằng chất liệu gì?',
    "LOCATION": 'Bức tranh {description} đang trưng bày ở phòng nào?',
    "CULTURE": 'Bức tranh {description} thuộc nền văn hóa nào?',
    "PROVENANCE": 'Trước khi về bảo tàng, bức tranh {description} thuộc về ai?',
}

#: Placeholder dùng khi kiểm chứng template của nhóm theo nội dung: mô tả
#: thị giác thật có thể chứa từ khoá của QType khác (vd "vẽ bằng chất
#: liệu...") -> kiểm chứng phải dùng mô tả trung tính.
CONTENT_PLACEHOLDER = "mô tả thị giác"


def _clean_description(text: str) -> str:
    """Làm sạch mô tả thị giác để chèn vào câu hỏi.

    Mô tả vốn là **câu hoàn chỉnh** (có dấu chấm ở giữa và cuối). Khi nhúng
    vào template ("Bức tranh {mô tả} được vẽ bằng…") sẽ tạo ra câu hỏi
    méo mó (hai dấu hỏi, hoặc "…trang trọng. được vẽ…"). Vì vậy:

    - Bỏ dấu kết câu ở **cuối**.
    - Thay dấu chấm giữa câu bằng dấu phẩy để giữ ngữ nghĩa.
    - Gộp khoảng trắng.
    """
    cleaned = _text(text).strip()
    cleaned = cleaned.rstrip(".!?;:, ")
    cleaned = re.sub(r"(?<=[a-zA-ZÀ-ỹ])\.\s+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > 1 and cleaned[0].isupper() and cleaned[1].islower():
        cleaned = cleaned[0].lower() + cleaned[1:]
    return cleaned


def generate_content_questions(
    artwork_rows: Sequence[Mapping[str, Any]],
    artist_rows: Sequence[Mapping[str, Any]] = (),
    visual_rows: Sequence[Mapping[str, Any]] = (),
    count: int = DEFAULT_GROUP_COUNTS["answerable_content"],
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Nhóm "Có đáp án, theo nội dung" (SYSTEM_DESIGN §8.1 B).

    Câu hỏi hỏi về tác phẩm bằng **mô tả thị giác** thay vì tiêu đề, lấy
    mô tả từ ``eval/retrieval_visual.jsonl`` (T6.3). Đây là nhóm buộc hệ
    thống phải truy xuất **đa phương thức** thật sự (đọc mô tả -> tìm
    ảnh -> trả lời), không dựa vào tên tác phẩm.
    """
    if not visual_rows:
        return []

    by_id = {
        _text(row.get("artwork_id")): row
        for row in artwork_rows
    }
    birth_by_artist = _birth_by_artist(artist_rows)

    # Ứng viên: mô tả thị giác (source=visual_rewrite) của một tác phẩm có
    # trong KB và có đáp án.
    candidates: list[tuple[str, str, dict[str, Any]]] = []
    for visual in visual_rows:
        if not isinstance(visual, Mapping):
            continue
        if str(visual.get("source", "")) != "visual_rewrite":
            continue
        gold_ids = visual.get("gold_artwork_ids") or []
        if not isinstance(gold_ids, Sequence) or isinstance(gold_ids, (str, bytes)):
            continue
        artwork_id = _text(gold_ids[0]) if gold_ids else ""
        if not artwork_id or artwork_id not in by_id:
            continue
        description = _clean_description(visual.get("query_vi"))
        if not description:
            continue
        row = by_id[artwork_id]
        candidates.append((artwork_id, description, row))
    if not candidates:
        return []

    rng = random.Random(f"{seed}|answerable_content")
    chosen = rng.sample(candidates, min(count, len(candidates)))
    chosen.sort(key=lambda item: item[0])

    items: list[dict[str, Any]] = []
    for index, (artwork_id, description, row) in enumerate(chosen, start=1):
        # Chọn subtype mà tác phẩm có đáp án.
        subtypes = [
            subtype
            for subtype in CONTENT_TEMPLATES
            if _gold_for(subtype, row, birth_by_artist)
        ]
        if not subtypes:
            continue
        subtype = subtypes[(index - 1) % len(subtypes)]
        question = CONTENT_TEMPLATES[subtype].format(description=description)
        items.append(
            _group_item(
                group="answerable_content",
                qid=_qid("answerable_content", len(items) + 1),
                question_vi=question,
                gold_artwork_ids=[artwork_id],
                gold_answer=_gold_for(subtype, row, birth_by_artist),
                gold_field=GOLD_FIELDS[subtype],
                subtype=subtype,
                meta={
                    "title": _text(row.get("title")),
                    "description": description,
                    "template": CONTENT_TEMPLATES[subtype],
                    "reason": "content_answerable",
                    # Câu hỏi theo mô tả -> KHÔNG có tiêu đề trong ngoặc kép.
                    "has_title_hint": False,
                },
            )
        )
    return items


# ---------------------------------------------------------------------------
# Chia split theo nhóm
# ---------------------------------------------------------------------------
def assign_splits_by_group(
    items: Sequence[dict[str, Any]],
    dev_ratio: float = DEFAULT_DEV_RATIO,
    seed: int = DEFAULT_SEED,
    group_key: str = "group",
) -> list[dict[str, Any]]:
    """Gán ``dev``/``test`` **phân tầng theo nhóm** (§8.1 B).

    Mỗi nhóm phải có cả phần dev lẫn phần test, nên phân bổ dev được tính
    theo tỉ lệ của từng nhóm rồi làm tròn, phần dư giao lại theo thứ tự cố
    định (không ngẫu nhiên) -> kết quả ổn định theo seed.

    Nhóm được xác định bởi ``group_key`` trong item; nếu item không có khoá
    đó thì dùng ``category`` + ``subtype`` làm nhóm dự phòng.
    """
    if not 0.0 <= dev_ratio <= 1.0:
        raise ValueError(f"dev_ratio phải nằm trong [0, 1], nhận {dev_ratio!r}")

    out = [dict(item) for item in items]
    by_group: dict[str, list[dict[str, Any]]] = {}
    for item in out:
        key = _text(item.get(group_key))
        if not key:
            key = _text(item.get("meta", {}).get("group"))
        if not key:
            key = f"{item.get('category', '')}|{item.get('subtype', '')}"
        by_group.setdefault(key, []).append(item)

    total = len(out)
    target_dev = int(round(total * dev_ratio))

    exact = {key: len(group) * dev_ratio for key, group in by_group.items()}
    base = {key: int(math.floor(value)) for key, value in exact.items()}
    leftover = target_dev - sum(base.values())

    order = sorted(by_group, key=lambda key: (-(exact[key] - base[key]), key))
    if leftover > 0:
        for index in range(leftover):
            base[order[index % len(order)]] += 1
    elif leftover < 0:
        index = 0
        while leftover < 0:
            key = order[index % len(order)]
            if base[key] > 0:
                base[key] -= 1
                leftover += 1
            index += 1

    for key, group in by_group.items():
        rng = random.Random(f"{seed}|{key}")
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_dev = base[key]
        for position, item in enumerate(shuffled):
            item["split"] = "dev" if position < n_dev else "test"

    return out



# ---------------------------------------------------------------------------
# Nạp KB
# ---------------------------------------------------------------------------
def load_kb_rows(cfg: Config | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Đọc ``artworks.parquet`` + ``artists.parquet`` từ KB.

    Ném ``FileNotFoundError`` nếu KB chưa được build.
    """
    import pandas as pd  # noqa: PLC0415

    p = paths(cfg) if cfg is not None else paths(load_config())
    artworks_path = p.kb / "artworks.parquet"
    artists_path = p.kb / "artists.parquet"
    if not artworks_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {artworks_path}; hãy chạy `python -m artrag.data.build_kb` trước."
        )
    artworks = pd.read_parquet(artworks_path).to_dict("records")
    artists: list[dict[str, Any]] = []
    if artists_path.exists():
        artists = pd.read_parquet(artists_path).to_dict("records")
    return artworks, artists


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m artrag.eval.build_questions",
        description="Sinh bộ câu hỏi đánh giá (eval/qa.jsonl) theo SYSTEM_DESIGN §8.1 B.",
    )
    parser.add_argument(
        "--only",
        default="answerable",
        choices=["answerable", "unanswerable", "noisy", "all"],
        help=(
            "Chỉ sinh nhóm câu hỏi nào: 'answerable' (có đáp án), "
            "'unanswerable' (không có đáp án), 'noisy' (gây nhiễu) hoặc 'all'."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed ngẫu nhiên (mặc định lấy từ config `eval.seed`).",
    )
    parser.add_argument(
        "--count-per-subtype",
        type=int,
        default=None,
        help="Số câu cho mỗi subtype (mặc định lấy từ config `eval.count_per_subtype`).",
    )
    parser.add_argument(
        "--group-counts",
        default=None,
        help=(
            "Số câu cho từng nhóm T6.2, dạng JSON, ví dụ "
            "`'{\"unanswerable_outside\": 20}'` (ghi đè config `eval.group_counts`)."
        ),
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=None,
        help="Tỉ lệ câu dev (mặc định lấy từ config `eval.dev_ratio`).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Đường dẫn file đầu ra (mặc định `<eval_dir>/qa.jsonl`).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số câu (dùng để kiểm tra nhanh).",
    )
    parser.add_argument("--profile", default=None, help="Profile config.")
    parser.add_argument("--experiment", default=None, help="File experiment config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=None,
        help="Ghi đè config, ví dụ `--set eval.seed=7`.",
    )
    parser.add_argument(
        "--with-content",
        action="store_true",
        help=(
            "Sinh nhóm 'có đáp án, theo nội dung' (dùng mô tả thị giác từ "
            "`eval/retrieval_visual.jsonl` do T6.3 sinh ra)."
        ),
    )
    parser.add_argument(
        "--visual-file",
        default=None,
        help="File truy vấn thị giác (mặc định `<eval_dir>/retrieval_visual.jsonl`).",
    )
    parser.add_argument(
        "--famous-outside",
        default=None,
        help="File danh sách tác phẩm ngoài kho (mặc định lấy từ config).",
    )
    parser.add_argument(
        "--check-outside",
        action="store_true",
        help="Chỉ kiểm tra danh sách tác phẩm ngoài kho rồi thoát.",
    )
    parser.add_argument(
        "--print-examples",
        type=int,
        default=0,
        help="In N ví dụ đầu tiên của mừng nhóm ra stdout.",
    )
    return parser


def _summarize(items: Sequence[Mapping[str, Any]]) -> str:
    """Chuỗi báo cáo số lượng theo nhóm và theo split."""
    by_group = Counter(
        str(item.get("meta", {}).get("group", item.get("category", "")))
        for item in items
    )
    by_split = Counter(str(item.get("split", "")) for item in items)
    lines = [f"Tổng: {len(items)} câu"]
    for group in GROUPS:
        if by_group.get(group):
            lines.append(f"  - {group:<26} {by_group[group]}")
    lines.append(
        "  split: "
        + ", ".join(f"{key}={by_split.get(key, 0)}" for key in ("dev", "test"))
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _force_utf8_stdout()

    cfg = load_config(
        profile=args.profile,
        experiment=args.experiment,
        overrides=args.overrides,
    )
    seed = args.seed if args.seed is not None else int(cfg.get("eval.seed", DEFAULT_SEED))
    count = (
        args.count_per_subtype
        if args.count_per_subtype is not None
        else int(cfg.get("eval.count_per_subtype", DEFAULT_COUNT_PER_SUBTYPE))
    )
    dev_ratio = (
        args.dev_ratio
        if args.dev_ratio is not None
        else float(cfg.get("eval.dev_ratio", DEFAULT_DEV_RATIO))
    )
    group_counts = dict(DEFAULT_GROUP_COUNTS)
    config_counts = cfg.get("eval.group_counts", {}) or {}
    if isinstance(config_counts, Mapping):
        group_counts.update({str(k): int(v) for k, v in config_counts.items()})
    if args.group_counts:
        group_counts.update(
            {str(k): int(v) for k, v in json.loads(args.group_counts).items()}
        )
    max_similarity = int(
        cfg.get("eval.outside_max_similarity", DEFAULT_OUTSIDE_MAX_SIMILARITY)
    )
    famous_path = Path(
        args.famous_outside
        or str(cfg.get("eval.famous_outside_path", DEFAULT_FAMOUS_OUTSIDE_PATH))
    )
    if not famous_path.is_absolute():
        candidate = REPO_ROOT / famous_path
        famous_path = candidate if candidate.exists() else famous_path

    artworks, artists = load_kb_rows(cfg)
    unique_rows = unique_title_rows(artworks)
    kb_titles = [_text(row.get("title")) for row in unique_rows]
    kb_titles = [title for title in kb_titles if title]

    famous_items = load_famous_outside(famous_path)
    outside_errors = validate_outside_titles(famous_items, kb_titles, max_similarity)
    if outside_errors:
        for message in outside_errors:
            print(f"LỖI: {message}", file=sys.stderr)
        return 1
    if args.check_outside:
        print(
            f"OK: {len(famous_items)} tác phẩm ngoài kho, "
            f"điểm fuzzy tối đa < {max_similarity} với {len(kb_titles)} tiêu đề KB."
        )
        return 0

    only = args.only
    want_answerable = only in ("answerable", "all")
    want_unanswerable = only in ("unanswerable", "all")
    want_noisy = only in ("noisy", "all")
    want_content = want_answerable and (
        args.with_content or only == "all"
    )

    items: list[dict[str, Any]] = []

    if want_answerable:
        title_items = generate_answerable_questions(
            artworks,
            artists,
            seed=seed,
            count_per_subtype=count,
            dev_ratio=dev_ratio,
        )
        items.extend(title_items)

    if want_content:
        visual_file = (
            Path(args.visual_file)
            if args.visual_file
            else paths(cfg).eval / str(cfg.get("eval.visual_out_file", "retrieval_visual.jsonl"))
        )
        if not visual_file.exists():
            print(
                f"LỖI: không tìm thấy {visual_file}; hãy chạy trước "
                "`python -m artrag.eval.build_visual_queries`.",
                file=sys.stderr,
            )
            return 1
        visual_rows = read_jsonl(visual_file)
        items.extend(
            generate_content_questions(
                artworks,
                artists,
                visual_rows=visual_rows,
                count=group_counts.get("answerable_content", 25),
                seed=seed,
            )
        )

    if want_unanswerable:
        items.extend(
            generate_outside_questions(
                famous_items,
                kb_titles,
                count=group_counts.get("unanswerable_outside", 20),
                seed=seed,
                max_similarity=max_similarity,
            )
        )
        items.extend(
            generate_missing_attribute_questions(
                artworks,
                count=group_counts.get("unanswerable_missing_attr", 15),
                seed=seed,
            )
        )

    if want_noisy:
        items.extend(
            generate_false_premise_questions(
                artworks,
                artists,
                count=group_counts.get("noisy_false_premise", 20),
                seed=seed,
            )
        )
        items.extend(
            generate_near_duplicate_questions(
                artworks,
                count=group_counts.get("noisy_near_duplicate", 10),
                seed=seed,
            )
        )
        items.extend(
            generate_noisy_questions(
                artworks,
                artists,
                count=group_counts.get("noisy_question", 10),
                seed=seed,
                count_per_subtype=count,
            )
        )

    # Chia split phân tầng theo NHÓM (mỗi nhóm có cả dev lẫn test).
    items = assign_splits_by_group(items, dev_ratio=dev_ratio, seed=seed)

    errors = validate_question_types(items)
    errors += validate_title_hints(items)
    if errors:
        for message in errors:
            print(f"LỖI: {message}", file=sys.stderr)
        return 1

    if args.limit is not None and args.limit >= 0:
        items = items[: args.limit]

    out_path = (
        Path(args.out)
        if args.out
        else paths(cfg).eval / str(cfg.get("eval.out_file", DEFAULT_OUT_FILE))
    )
    write_jsonl(out_path, items)

    print(f"Đã ghi {len(items)} câu vào {out_path}")
    print(_summarize(items))

    if args.print_examples > 0:
        print("\nVí dụ:")
        for group in GROUPS:
            shown = 0
            for item in items:
                if item.get("meta", {}).get("group") != group:
                    continue
                print(
                    f"  [{group}] {item['question_vi']} "
                    f"-> {item['gold_answer']} ({item['gold_field']})"
                )
                shown += 1
                if shown >= args.print_examples:
                    break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
