"""T6.3: sinh truy vấn thị giác cho đánh giá (SYSTEM_DESIGN §8.1 A).

Tạo ``eval/retrieval_visual.jsonl``: khoảng 200 truy vấn mô tả **thị giác**
(tiếng Việt + tiếng Anh) để đo Recall@K / MRR / Precision@5 của nhánh truy xuất.

Quy trình (§8.1 A):

1. **Lấy mẫu phân tầng theo `department`** để bộ truy vấn phủ đều 11 bộ sưu
   tập (không dồn vào bộ sưu tập lớn nhất).
2. **LLM viết lại `description`** thành mô tả thị giác ngắn, **không chứa tên
   riêng** — vì mục tiêu là buộc nhánh CLIP phải so khớp hình ảnh, không phải
   tra cứu tên tác phẩm.
3. **Kiểm tra tên riêng**: mô tả sinh ra không được chứa tên tác phẩm hay tên
   họa sĩ đã biết (so khớp chuẩn hóa với `title` / `artist_name` trong KB).
4. **Thêm ~50 truy vấn *known-item*** lấy từ tiêu đề đã dịch (đây là truy vấn
   *có* tên, dùng để đo nhánh văn bản).

Backend LLM: mặc định **Groq API** (``--profile api``) vì tốc độ; có thể đổi
bằng ``--set llm.backend=hf_local``. Mọi lần gọi đều được cache đĩa trong
``data/cache/eval_visual`` nên chạy lại không tốn phí.

Lệnh:

    uv run python -m artrag.eval.build_visual_queries --limit 10 --profile api
    uv run python -m artrag.eval.build_visual_queries --profile api --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from artrag.config import Config, load_config, paths
from artrag.utils.io import write_jsonl

# ---------------------------------------------------------------------------
# Hằng số
# ---------------------------------------------------------------------------

#: Tên file đầu ra mặc định (trong ``paths.eval_dir``).
DEFAULT_OUT_FILE = "retrieval_visual.jsonl"

#: Thư mục cache riêng cho module này (không dùng chung cache chat LLM).
CACHE_SUBDIR = "eval_visual"

#: Số truy vấn mô tả thị giác (nhóm chính).
DEFAULT_VISUAL_COUNT = 200

#: Số truy vấn *known-item* (lấy từ tiêu đề đã dịch).
DEFAULT_KNOWN_ITEM_COUNT = 50

#: Seed mặc định.
DEFAULT_SEED = 42

#: Tỉ lệ câu dev (phần còn lại là test).
DEFAULT_DEV_RATIO = 0.3

#: Số từ tối đa của một mô tả thị giác (mỗi ngôn ngữ). Tiếng Việt dài hơn
#: tiếng Anh ~15% nên ngưỡng 40 vẫn là "mô tả ngắn" nhưng đủ rộng để LLM
#: (mô hình dịch cảm xúc) không bị loại hàng loạt.
MAX_DESCRIPTION_WORDS = 40

#: Regex nhận dạnh chuỗi chữ viết hoa liên tiếp (nghi vấn tên riêng).
#: ``"Van Gogh"`` -> khop; ``"A Boy"`` -> khop nhiều nhưng sẽ bị loại bởi
#: danh sách tên đã biết; ``"the"`` -> khong khop.
_PROPER_NOUN_RE = re.compile(r"(?<![A-Za-z'])([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)(?![A-Za-z'])")

#: Regex nhận dạng **một từ** viết hoa giữa câu (nghi vấn tên riêng).
#:
#: Chỉ khớp **tiếng Anh** (A-Z): tiếng Việt viết hoa đầu từ rất phổ biến
#: ("Một người", "Ba nhân vật") -> quy tắc này sẽ báo động giả hàng loạt.
#: Dấu nháy đơn cũng bị loại trừ ("Ge'ez" không phải tên riêng).
_SINGLE_CAPITALIZED_RE = re.compile(r"(?<![A-Za-z'])([A-Z][a-z]+)(?![A-Za-z'])")

#: Regex nhận dạng ký tự có dấu tiếng Việt.
_VIETNAMESE_DIACRITIC_RE = re.compile(r"[À-ỹĐđ]")

#: Tính từ màu sắc -> được phép viết hoa giữa câu, không phải tên riêng.
_CAPITALIZED_ALLOWLIST: frozenset[str] = frozenset(
    {
        "black",
        "white",
        "red",
        "blue",
        "green",
        "brown",
        "gray",
        "grey",
        "golden",
        "gold",
        "silver",
        "pink",
        "purple",
        "orange",
        "yellow",
    }
)

#: Tính từ văn hoá / dân tộc / trường phái -> được phép viết hoa giữa câu
#: trong mô tả thị giác (mô tả tranh theo trường phái là hợp lệ, vd "Mughal
#: painting", "a Chinese landscape"). KHÔNG phải tên riêng.
_CULTURAL_ADJECTIVES: frozenset[str] = frozenset(
    {
        "chinese",
        "japanese",
        "indian",
        "tibetan",
        "roman",
        "greek",
        "european",
        "african",
        "american",
        "russian",
        "italian",
        "french",
        "german",
        "dutch",
        "spanish",
        "islamic",
        "hindu",
        "daoist",
        "buddhist",
        "mughal",
        "rococo",
        "baroque",
        "gothic",
        "renaissance",
        "impressionist",
        "indigenous",
        "mediterranean",
        "persian",
        "ottoman",
        "byzantine",
        "nepalese",
        "burmese",
        "khmer",
        "vietnamese",
        "korean",
        "mongolian",
        "florentine",
        "venetian",
        "sicilian",
        "catalan",
        "flemish",
        "polish",
        "hungarian",
        "austrian",
        "swedish",
        "norwegian",
        "danish",
        "finnish",
        "portuguese",
        "asian",
        "arab",
        "modern",
        "contemporary",
        "folk",
        "tribal",
        "northern",
        "southern",
        "eastern",
        "western",
        "central",
    }
)

#: Từ chức năng trong tiêu đề ("The", "of"...) -> không làm tiêu đề đặc trưng.
_TITLE_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "with",
        "and",
        "at",
        "from",
        "to",
        "for",
        "by",
        "or",
        "de",
        "la",
        "le",
        "van",
        "von",
    }
)

#: Từ chung trong tiêu đề -> tiêu đề chỉ gồm các từ này là **không đặc
#: trưng** (vd "Portrait of a Man") -> không coi là rò tên tác phẩm.
_GENERIC_TITLE_WORDS: frozenset[str] = frozenset(
    {
        "landscape",
        "landscapes",
        "portrait",
        "portraits",
        "view",
        "views",
        "scene",
        "scenes",
        "figure",
        "figures",
        "study",
        "design",
        "drawing",
        "drawings",
        "painting",
        "paintings",
        "photograph",
        "photographs",
        "poster",
        "posters",
        "print",
        "prints",
        "illustration",
        "illustrations",
        "interior",
        "interiors",
        "exterior",
        "exteriors",
        "building",
        "buildings",
        "city",
        "river",
        "boat",
        "boats",
        "horse",
        "horses",
        "dog",
        "dogs",
        "woman",
        "women",
        "man",
        "men",
        "girl",
        "girls",
        "boy",
        "boys",
        "night",
        "day",
        "untitled",
        "self",
        "portrait",
    }
)

#: Từ viết hoa giữa câu là **danh từ tôn thừng / nhân vật lịch sử** -> phải
#: loại khỏi mô tả thị giác (mục tiêu §8.1 A: mô tả không có tên riêng).
#: (Được xử lý chung bởi :func:`find_single_capitalized`: mọi từ đơn viết
#: hoa giữa câu đều bị coi là nghi vấn trừ khi nằm trong danh sách cho phép.)

#: Từ tiếng Anh hay xuất hiện ở đầu câu -> bỏ qua khi săn tên riêng.
_COMMON_SENTENCE_STARTERS = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "two",
        "three",
        "four",
        "several",
        "many",
        "some",
        "his",
        "her",
        "their",
        "its",
        "one",
        "on",
        "in",
        "at",
        "it",
        "he",
        "she",
        "they",
        "we",
        "you",
        "i",
        "there",
        "here",
        "under",
        "over",
        "with",
        "wearing",
        "holding",
        "riding",
        "standing",
        "sitting",
        "looking",
        "against",
        "beside",
        "behind",
        "above",
        "below",
        "near",
        "next",
        "left",
        "right",
        "front",
        "back",
    }
)

#: Từ tiếng Anh hay viết hoa giữa câu nhưng **không phải** tên riêng (số
#: từ, từ chỉ định, danh từ chung). Dùng để giảm báo động giả khi săn từ
#: đơn viết hoa giữa câu.
_ALLOWED_MID_SENTENCE_CAPITALIZED: frozenset[str] = frozenset(
    {
        "both",
        "several",
        "various",
        "many",
        "few",
        "other",
        "others",
        "another",
        "such",
        "same",
        "different",
        "another",
        "half",
        "third",
        "quarter",
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "last",
        "next",
        "front",
        "back",
        "left",
        "right",
        "top",
        "bottom",
        "middle",
        "center",
        "centre",
        "upper",
        "lower",
        "inside",
        "outside",
        "behind",
        "above",
        "below",
        "near",
        "far",
        "beneath",
        "beside",
        "between",
        "among",
        "against",
        "toward",
        "towards",
        "along",
        "across",
        "around",
        "behind",
        "beyond",
        "without",
        "within",
        "under",
        "over",
        "while",
        "when",
        "where",
        "which",
        "who",
        "whose",
        "and",
        "but",
        "so",
        "then",
        "now",
        "also",
        "still",
        "yet",
        "even",
        "not",
        "no",
        "yes",
        "perhaps",
        "maybe",
        "however",
        "therefore",
        "meanwhile",
        "moreover",
        "besides",
        "instead",
        "indeed",
        "almost",
        "only",
        "just",
        "even",
        "his",
        "her",
        "their",
        "its",
        "our",
        "your",
        "my",
        "some",
        "any",
        "all",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "both",
        "there",
        "here",
        "now",
        "then",
        "today",
        "tonight",
        "yesterday",
        "front",
        "god",
        "gods",
        "heaven",
        "hell",
    }
)


#: Tiêu đề KB một từ nhưng quá chung -> không dùng làm "tên riêng" (tránh báo
#: động giả khi mô tả vô tình dùng đúng từ đó).
_GENERIC_SINGLE_WORDS = frozenset(
    {
        "landscape",
        "portrait",
        "view",
        "still life",
        "study",
        "design",
        "drawing",
        "painting",
        "photograph",
        "poster",
        "print",
        "illustration",
        "interior",
        "exterior",
        "figure",
        "figures",
        "scene",
        "building",
        "city",
        "river",
        "boat",
        "horse",
        "dog",
        "woman",
        "man",
        "girl",
        "boy",
        "night",
        "day",
        "untitled",
        "self portrait",
        "self-portrait",
    }
)


# ---------------------------------------------------------------------------
# Helpers thuần
# ---------------------------------------------------------------------------
def _text(value: Any) -> str:
    """Chuỗi đã cắt khoảng trắng; rỗng nếu giá trị rỗng/NaN/None."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _norm(text: str) -> str:
    """Chuẩn hóa để so sánh: lowercase, bỏ dấu, gộp khoảng trắng."""
    from artrag.utils.text import normalize_text  # noqa: PLC0415

    return normalize_text(text)


def _word_count(text: str) -> int:
    return len(_text(text).split())


def _contains_phrase(haystack_norm: str, needle_norm: str) -> bool:
    """Kiểm tra cụm ``needle`` có nằm trong ``haystack`` (đã chuẩn hóa)."""
    if not needle_norm:
        return False
    return f" {needle_norm} " in f" {haystack_norm} "


def _contains_capitalized_token(text: str, word: str) -> bool:
    """Kiểm tra ``word`` có xuất hiện **viết hoa** trong ``text``.

    Bỏ qua lần xuất hiện ở đầu câu (sau ``.``/xuống dòng) vì đó gần như
    chắc chắn là từ thường được viết hoa theo quy tắc câu, không phải tên.
    """
    if not word:
        return False
    pattern = re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)")
    for match in pattern.finditer(text):
        prefix = text[: match.start()].rstrip()
        if not prefix or prefix[-1] in ".!?:\n":
            continue
        return True
    return False


def _matches_capitalized(text: str, phrase: str) -> bool:
    """So khớp cụm ``phrase`` trong ``text`` theo **dấu tiếng Việt**.

    Regex ``[A-Z]`` của Python chỉ khớp ASCII, nên "Tranh cảnh" (tiếng Việt)
    không được xử lý đúng. Hàm này so từng từ: mỗi từ của ``phrase`` phải
    khớp với một từ trong ``text`` theo so khớp không phân biệt hoa/thường,
    đồng thời **giữ nguyên dấu tiếng Việt** (không bỏ dấu), và từ đầu tiên
    của cụm phải viết hoa.
    """
    phrase_words = phrase.strip().split()
    if not phrase_words:
        return False
    text_words = text.split()
    if len(text_words) < len(phrase_words):
        return False
    for start in range(len(text_words) - len(phrase_words) + 1):
        window = text_words[start : start + len(phrase_words)]
        if all(
            _fold_case(word) == _fold_case(target)
            for word, target in zip(window, phrase_words)
        ):
            prefix = " ".join(text_words[:start]).rstrip()
            if prefix and prefix[-1] in ".!?:\n":
                continue
            first = window[0]
            if not first[:1].isupper():
                continue
            return True
    return False


def find_single_capitalized(text: str) -> list[str]:
    """Từ **một từ** viết hoa giữa câu (nghi vấn tên riêng).

    Regex ``_PROPER_NOUN_RE`` chỉ bắt được cụm **từ 2 từ trở lên** viết hoa
    liên tiếp, nên bỏ lọt các tên riêng một từ nằm giữa câu (vd "Christ",
    "Buddha", "Shiva"). Mô tả thị giác §8.1 A phải **không có tên riêng**,
    nên mọi từ viết hoa giữa câu đều bị coi là nghi vấn, trừ:

    - từ ở đầu câu (quy tắc viết hoa câu, không phải tên riêng),
    - từ trong :data:`_CAPITALIZED_ALLOWLIST` (màu sắc).

    Quy tắc này **chỉ áp cho văn bản tiếng Anh**: tiếng Việt viết hoa đầu
    từ rất phổ biến ("Một người đàn ông", "Trên bàn có") nên quy tắc sẽ báo
    động giả hàng loạt. Tên riêng trong mô tả tiếng Việt vẫn được bắt bằng
    so khớp với tên đã biết trong KB (hàm ``_matches_capitalized`` giữ
    nguyên dấu tiếng Việt).
    """
    raw = _text(text)
    if _VIETNAMESE_DIACRITIC_RE.search(raw):
        # Văn bản tiếng Việt -> không dùng quy tắc viết hoa giữa câu.
        return []
    found: list[str] = []
    for match in _SINGLE_CAPITALIZED_RE.finditer(raw):
        word = match.group(1)
        prefix = raw[: match.start()].rstrip()
        if not prefix or prefix[-1] in ".!?:\n":
            # Đầu câu -> quy tắc viết hoa câu.
            continue
        if word.lower() in _CAPITALIZED_ALLOWLIST:
            continue
        if word.lower() in _CULTURAL_ADJECTIVES:
            continue
        if word.lower() in _ALLOWED_MID_SENTENCE_CAPITALIZED:
            continue
        found.append(word)
    return found


def is_distinctive_title(title: str) -> bool:
    """Tiêu đề KB có **đặc trưng** hay không (dùng để phát hiện rò tiêu đề).

    Tiêu đề chỉ gồm các từ chung ("Portrait of a Man", "Landscape") thì rất
    dễ xuất hiện vô tình trong một mô tả thị giác -> không coi là rò.
    Ngược lại "The Crucifixion" hay "Seasonal Landscapes" là tiêu đề **đặc
    trưng** -> mô tả chứa cụm đó là rò tên tác phẩm.
    """
    words = [word for word in _norm(title).split() if word]
    if not words:
        return False
    distinctive = [
        word
        for word in words
        if word not in _TITLE_FUNCTION_WORDS and word not in _GENERIC_TITLE_WORDS
    ]
    return bool(distinctive)


def build_distinctive_title_phrases(
    kb_titles: Sequence[str],
) -> list[tuple[str, str]]:
    """Chuẩn bị **cụm chuẩn hóa đầy đủ** của các tiêu đề KB đặc trưng.

    Trả về danh sách ``(tiêu đề gốc, cụm đã chuẩn hóa)``. Cụm phải xuất
    hiện **liên tiếp, đầy đủ** trong văn bản -> tránh báo động giả kiểu
    mô tả "a young man" khớp với tiêu đề "Portrait of a Young Man".

    Tính **một lần** rồi dùng lại cho nhiều văn bản -> tránh normalize lại
    toàn bộ KB cho mỗi mô tả.
    """
    prepared: list[tuple[str, str]] = []
    for title in kb_titles:
        title_text = _text(title)
        if not title_text or not is_distinctive_title(title_text):
            continue
        phrase = _norm(title_text)
        # Cụm nhiều từ mới đủ đặc trưng.
        if len(phrase.split()) < 2:
            continue
        prepared.append((title_text, phrase))
    return prepared


def find_leaked_titles(
    text: str,
    kb_titles: Sequence[str] | Sequence[tuple[str, str]],
) -> list[str]:
    """Tiêu đề KB **đặc trưng** xuất hiện trong văn bản (kể cả viết thường).

    Tiêu đề phải xuất hiện **đầy đủ, liên tiếp** (đã bỏ dấu, hạ chữ hoa) để
    bị coi là rò tên tác phẩm. Nhờ vậy:

    - bắt được rò viết **thường** ("seasonal landscapes" trong mô tả),
    - không báo động giả với mô tả thị giác chung ("a young man" **không**
      khớp "Portrait of a Young Man" vì thiếu các từ "portrait of a").

    Tiêu đề chỉ gồm từ chung ("Portrait of a Man", "Landscape") được loại
    bởi :func:`is_distinctive_title`.

    ``kb_titles`` có thể là danh sách tiêu đề thô **hoặc** kết quả của
    :func:`build_distinctive_title_phrases` (dùng để tiết kiệm thời gian khi
    kiểm tra nhiều văn bản).
    """
    norm = _norm(_text(text))
    if not norm:
        return []
    prepared: Sequence[tuple[str, str]]
    first = kb_titles[0] if kb_titles else None
    if isinstance(first, tuple):
        prepared = list(kb_titles)  # type: ignore[arg-type]
    else:
        prepared = build_distinctive_title_phrases(kb_titles)  # type: ignore[arg-type]
    violations: list[str] = []
    for title_text, phrase in prepared:
        if _contains_phrase(norm, phrase):
            violations.append(title_text)
    return violations





def _fold_case(word: str) -> str:
    """Hạ chữ hoa nhưng **giữ nguyên dấu tiếng Việt**."""
    return word.lower()



# ---------------------------------------------------------------------------
# Lấy mẫu phân tầng theo department
# ---------------------------------------------------------------------------
def sample_by_department(
    artwork_rows: Sequence[Mapping[str, Any]],
    n_total: int,
    seed: int = DEFAULT_SEED,
    department_key: str = "department",
) -> list[dict[str, Any]]:
    """Lấy mẫu phân tầng theo ``department`` (SYSTEM_DESIGN §8.1 A).

    Mỗi department được lấy cùng số lượng (làm tròn phân bổ theo tỉ lệ
    quy mô, nhưng tối thiểu 1 nếu còn suất). Thứ tự kết quả ổn định theo
    ``artwork_id`` để cùng seed -> cùng kết quả.
    """
    if n_total < 0:
        raise ValueError(f"n_total phải >= 0, nhận {n_total!r}")
    if n_total == 0:
        return []

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in artwork_rows:
        department = _text(row.get(department_key)) or "(unknown)"
        buckets[department].append(dict(row))

    if not buckets:
        return []

    # Phân bổ: mỗi department nhận tối thiểu 1, phần dư chia theo quy mô.
    departments = sorted(buckets)
    total = sum(len(rows) for rows in buckets.values())
    quota: dict[str, int] = {}
    for department in departments:
        share = len(buckets[department]) / total
        quota[department] = max(1, int(round(share * n_total)))

    # Cắt bớt nếu vượt tổng (do làm tròn) — theo thứ tự ưu tiên cố định.
    while sum(quota.values()) > n_total:
        # bỏ ở department có quota lớn nhất (giữ tối thiểu 1)
        candidates = [d for d in departments if quota[d] > 1]
        if not candidates:
            break
        victim = max(candidates, key=lambda d: (quota[d], d))
        quota[victim] -= 1

    # Bù thêm nếu còn thiếu (department còn hàng).
    while sum(quota.values()) < n_total:
        candidates = [d for d in departments if len(buckets[d]) > quota[d]]
        if not candidates:
            break
        target = max(candidates, key=lambda d: (len(buckets[d]) - quota[d], d))
        quota[target] += 1

    chosen: list[dict[str, Any]] = []
    for department in departments:
        rows = sorted(buckets[department], key=lambda r: _text(r.get("artwork_id")))
        rng = random.Random(f"{seed}|{department}")
        picked = rng.sample(rows, min(quota[department], len(rows)))
        chosen.extend(picked)

    chosen.sort(key=lambda r: _text(r.get("artwork_id")))
    return chosen


# ---------------------------------------------------------------------------
# Kiểm tra tên riêng
# ---------------------------------------------------------------------------
def proper_noun_candidates(text: str) -> list[str]:
    """Các cụm chữ viết hoa liên tiếp trong văn bản (nghi vấn tên riêng).

    Bỏ qua cụm bắt đầu bằng từ thường dùng đầu câu.

    Quy tắc này **chỉ áp cho tiếng Anh**: tiếng Việt viết hoa đầu từ rất
    phổ biến ("Một người", "Ba nhân vật") -> sẽ báo động giả hàng loạt.
    Tên riêng trong mô tả tiếng Việt vẫn được bắt bằng so khớp với tên đã
    biết trong KB (hàm ``_matches_capitalized`` giữ nguyên dấu).
    """
    raw = _text(text)
    if _VIETNAMESE_DIACRITIC_RE.search(raw):
        return []
    found: list[str] = []
    for match in _PROPER_NOUN_RE.finditer(raw):
        phrase = match.group(1)
        first = phrase.split()[0].lower()
        if first in _COMMON_SENTENCE_STARTERS:
            continue
        found.append(phrase)
    return found


def find_proper_nouns(
    text: str,
    known_names: Iterable[str],
    kb_titles: Sequence[str] | Sequence[tuple[str, list[str]]] | None = None,
) -> list[str]:
    """Tên riêng trong văn bản mà KHÔNG nên xuất hiện.

    Ba nguồn vi phạm:

    1. **Cụm chữ viết hoa liên tiếp** không bắt đầu bằng từ thường đầu câu
       (vd "Van Gogh", "New York").
    2. **Từ đơn viết hoa giữa câu** (vd "Christ", "Buddha", "Shiva") — regex
       cụm viết hoa bỏ lọt trường hợp này.
    3. **Cụm khớp với tên đã biết** trong KB (`title` / `artist_name`) hoặc
       **rò tiêu đề tác phẩm** (tiêu đề đặc trưng xuất hiện trong mô tả).

    Quy tắc giảm báo động giả:

    - Tên đã biết nhiều hơn một từ: so khớp **phân biệt hoa thường** — mô tả
      "a wide landscape" không phải nhắc tới tác phẩm tên "Landscape".
    - Tên đã biết chỉ một từ: chỉ báo nếu từ đó **hiện diện dạng hoa** trong
      văn bản và **không phải từ chung** (`Landscape`, `Portrait`, `View`...).
    """
    raw = _text(text)
    violations: list[str] = []

    for phrase in proper_noun_candidates(raw):
        violations.append(phrase)

    for word in find_single_capitalized(raw):
        violations.append(word)

    for name in known_names:
        name = _text(name)
        if not name:
            continue
        if " " in name:
            # Cụm nhiều từ: chỉ khớp nếu viết hoa đúng mẫu (vd "Portrait of a Man").
            if _matches_capitalized(raw, name):
                violations.append(name)
        elif name.lower() in _GENERIC_SINGLE_WORDS:
            continue
        elif _contains_capitalized_token(raw, name):
            violations.append(name)

    if kb_titles:
        violations.extend(find_leaked_titles(raw, kb_titles))

    # Loại trùng, giữ thứ tự.
    seen: set[str] = set()
    unique: list[str] = []
    for item in violations:
        key = _norm(item)
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def build_known_names(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """Tập tên đã biết (tiêu đề + họa sĩ) để kiểm mô tả không chứa tên riêng."""
    names: set[str] = set()
    for row in rows:
        for key in ("title", "artist_name"):
            value = _text(row.get(key))
            if value:
                names.add(value)
    return names


# ---------------------------------------------------------------------------
# Prompt + parse
# ---------------------------------------------------------------------------
REWRITE_SYSTEM_PROMPT = (
    "You rewrite museum artwork descriptions into SHORT VISUAL descriptions "
    "for an image-retrieval benchmark. Reply with JSON only, no commentary."
)

REWRITE_USER_TEMPLATE = """Rewrite this artwork description into a short visual description of what is literally visible in the image.

Rules:
- Maximum {max_words} words per language. Aim for 15 to 30 words.
- Describe only what is visible: people, clothing, objects, pose, setting, colours.
- Do NOT mention the artist's name, the artwork title, the museum, dates, or any proper name of a person or place.
- Do NOT use the words "painting", "canvas", "artwork", "artist", "museum", "collection".
- The Vietnamese and English descriptions must describe the SAME scene.

Description to rewrite:
{description}

Reply with JSON exactly in this shape:
{{"vi": "<mô tả tiếng Việt>", "en": "<english description>"}}"""


def build_rewrite_prompt(row: Mapping[str, Any], max_words: int = MAX_DESCRIPTION_WORDS) -> list[dict[str, str]]:
    """Prompt cho LLM viết lại ``description`` thành mô tả thị giác (VI + EN)."""
    description = _text(row.get("description"))
    if not description:
        raise ValueError(f"Tác phẩm {row.get('artwork_id')!r} không có mô tả.")
    user = REWRITE_USER_TEMPLATE.format(max_words=max_words, description=description)
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Trích JSON object từ phần trả lời của LLM (bỏ code fence nếu có)."""
    text = _text(raw)
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def parse_rewrite_payload(raw: str) -> dict[str, str] | None:
    """Parse JSON ``{"vi": ..., "en": ...}`` mà không kiểm tra độ dài.

    Trả ``None`` nếu phản hồi không phải JSON hợp lệ hoặc thiếu một trong hai
    ngôn ngữ.
    """
    payload = _extract_json_object(raw)
    if payload is None:
        return None
    vi = _text(payload.get("vi"))
    en = _text(payload.get("en"))
    if not vi or not en:
        return None
    return {"vi": vi, "en": en}


def parse_rewrite(raw: str, max_words: int = MAX_DESCRIPTION_WORDS) -> dict[str, str] | None:
    """Parse phần trả lời LLM thành ``{"vi": ..., "en": ...}``.

    Trả ``None`` nếu phản hồi không đúng JSON, thiếu một trong hai ngôn ngữ,
    hoặc mô tả quá dài quá ngưỡng.
    """
    payload = parse_rewrite_payload(raw)
    if payload is None:
        return None
    if _word_count(payload["vi"]) > max_words or _word_count(payload["en"]) > max_words:
        return None
    return payload


SHORTEN_USER_TEMPLATE = """The descriptions below are too long. Rewrite each one to be at most {max_words} words, keeping only what is visually visible. Keep the same meaning and the same language. Do NOT add any proper name.

Vietnamese: {vi}
English: {en}

Reply with JSON exactly in this shape:
{{"vi": "<mô tả tiếng Việt>", "en": "<english description>"}}"""


def build_shorten_prompt(
    vi: str,
    en: str,
    max_words: int = MAX_DESCRIPTION_WORDS,
) -> list[dict[str, str]]:
    """Prompt yêu cầu rút gọn mô tả quá dài (lần gọi LLM thứ hai)."""
    user = SHORTEN_USER_TEMPLATE.format(max_words=max_words, vi=vi, en=en)
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Sinh truy vấn
# ---------------------------------------------------------------------------
def _known_item_query_vi(title: str, translator: Any) -> str:
    """Dịch tiêu đề sang tiếng Việt (dùng cho truy vấn known-item)."""
    if translator is None:
        return title
    try:
        return _text(translator.en_to_vi(title)) or title
    except Exception:  # noqa: BLE001 - lỗi dịch -> giữ nguyên tiêu đề
        return title


#: Chỉ dẫn cho LLM khi dịch tiêu đề tác phẩm sang tiếng Việt.
TRANSLATE_TITLE_INSTRUCTION = (
    "Dịch tiêu đề tác phẩm này sang tiếng Việt một cách tự nhiên, "
    "giữ nguyên nghĩa và giữ dạng tiêu đề (không thêm mô tả, không giải thích). "
    "Chỉ trả về bản dịch."
)


def looks_vietnamese(text: str) -> bool:
    """Văn bản có dấu tiếng Việt hay không (dùng để kiểm tra bản dịch)."""
    return bool(re.search(r"[À-ỹĐđ]", _text(text)))


def translate_title_with_llm(title: str, backend: Any) -> str:
    """Dịch tiêu đề sang tiếng Việt bằng backend LLM (Groq).

    Model dịch cục bộ (``vinai-translate-en2vi-v2``) dịch **kém** tiêu đề
    dài: nhiều tiêu đề CMA là câu phức tạp ("Con vẹt nói chuyện với Khujasta
    tại Beginning của Fifteenth Night, từ Tuti-nama") -> bản dịch rối hoặc
    giữ nguyên tiếng Anh. Backend LLM cho bản dịch tự nhiên hơn nhiều.

    Trả ``""`` nếu không dịch được (thiếu backend, lỗi mạng, hoặc bản dịch
    không có dấu tiếng Việt) -> khi đó người gọi dùng bộ dịch cục bộ.
    """
    title = _text(title)
    if not title or backend is None:
        return ""
    try:
        result = backend.generate(
            [
                {"role": "system", "content": TRANSLATE_TITLE_INSTRUCTION},
                {"role": "user", "content": title},
            ],
            max_new_tokens=160,
            temperature=0.0,
        )
    except Exception:  # noqa: BLE001 - lỗi mạng -> thử bộ dịch cục bộ
        return ""
    translated = _text(getattr(result, "text", ""))
    # Bỏ dấu ngoặc kép / dấu ngoặc kép kép mà LLM hay thêm.
    translated = translated.strip().strip('"').strip("'").strip()
    if not translated or not looks_vietnamese(translated):
        return ""
    return translated


def build_known_item_query(
    title: str,
    translator: Any,
    backend: Any = None,
) -> tuple[str, str]:
    """Dựng truy vấn known-item (tiêu đề đã dịch) + nguồn dịch.

    Thứ tự ưu tiên:

    1. **LLM** (Groq) — bản dịch tự nhiên, giữ được tiêu đề dài.
    2. **Bộ dịch cục bộ** (``seq2seq`` vinai) — dự phòng khi LLM lỗi.
    3. **Tiêu đề gốc** — dự phòng cuối cùng.

    Trả ``(query_vi, nguồn)`` với nguồn là ``"llm"``, ``"seq2seq"`` hoặc
    ``"original"``.
    """
    translated = translate_title_with_llm(title, backend)
    if translated:
        return translated, "llm"
    local = _known_item_query_vi(title, translator)
    if local and local != _text(title) and looks_vietnamese(local):
        return local, "seq2seq"
    return _text(title), "original"



def build_visual_query_item(
    artwork_id: str,
    query_vi: str,
    query_en: str,
    source: str,
    split: str = "test",
    qid: str = "",
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Dựng một item của ``eval/retrieval_visual.jsonl``."""
    return {
        "qid": qid,
        "split": split,
        "query_vi": query_vi,
        "query_en": query_en,
        "gold_artwork_ids": [artwork_id],
        "source": source,
        "meta": dict(meta or {}),
    }


def assign_splits(
    items: Sequence[dict[str, Any]],
    dev_ratio: float = DEFAULT_DEV_RATIO,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Gán ``dev``/``test`` theo tỉ lệ dev, phân tầng theo ``source``."""
    if not 0.0 <= dev_ratio <= 1.0:
        raise ValueError(f"dev_ratio phải nằm trong [0, 1], nhận {dev_ratio!r}")

    out = [dict(item) for item in items]
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in out:
        by_source.setdefault(str(item.get("source", "")), []).append(item)

    total = len(out)
    target_dev = int(round(total * dev_ratio))

    exact = {src: len(group) * dev_ratio for src, group in by_source.items()}
    base = {src: int(math.floor(value)) for src, value in exact.items()}
    leftover = target_dev - sum(base.values())
    order = sorted(by_source, key=lambda src: (-(exact[src] - base[src]), src))
    index = 0
    while leftover > 0 and order:
        base[order[index % len(order)]] += 1
        leftover -= 1
        index += 1
    while leftover < 0 and order:
        src = order[index % len(order)]
        if base[src] > 0:
            base[src] -= 1
            leftover += 1
        index += 1

    for src, group in by_source.items():
        rng = random.Random(f"{seed}|{src}")
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_dev = base[src]
        for position, item in enumerate(shuffled):
            item["split"] = "dev" if position < n_dev else "test"

    return out


def generate_visual_queries(
    artwork_rows: Sequence[Mapping[str, Any]],
    backend: Any,
    visual_count: int = DEFAULT_VISUAL_COUNT,
    known_item_count: int = DEFAULT_KNOWN_ITEM_COUNT,
    seed: int = DEFAULT_SEED,
    max_words: int = MAX_DESCRIPTION_WORDS,
    translator: Any = None,
    strict_names: bool = True,
    on_progress: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sinh truy vấn thị giác + known-item.

    Trả ``(items, skipped)``:

    - ``items``: các truy vấn dùng được.
    - ``skipped``: danh sách ``(artwork_id, lý do)`` cho các tác phẩm bị bỏ
      (LLM trả về JSON sai, mô tả quá dài, hoặc còn sót tên riêng).
    """
    known_names = build_known_names(artwork_rows)
    kb_titles = [
        _text(row.get("title"))
        for row in artwork_rows
        if _text(row.get("title"))
    ]
    # Chuẩn bị cụm tiêu đề đặc trưng **một lần** cho toàn bộ KB.
    title_windows = build_distinctive_title_phrases(kb_titles)
    selected = sample_by_department(artwork_rows, visual_count, seed=seed)
    # Dự phòng: nếu một số tác phẩm bị loại (LLM rác / còn tên riêng / quá
    # dài) thì lấy thêm từ các department còn hàng để đủ `visual_count`.
    selected_ids = {_text(row.get("artwork_id")) for row in selected}
    reserve = sample_by_department(
        [row for row in artwork_rows if _text(row.get("artwork_id")) not in selected_ids],
        max(visual_count, DEFAULT_VISUAL_COUNT),
        seed=seed + 1,
    )

    items: list[dict[str, Any]] = []
    skipped: list[tuple[str, str]] = []
    processed: set[str] = set()
    used_query_vi: set[str] = set()
    used_query_en: set[str] = set()

    def _process(row: Mapping[str, Any]) -> bool:
        """Sinh một truy vấn cho ``row``; trả ``True`` nếu thành công."""
        nonlocal processed
        artwork_id = _text(row.get("artwork_id"))
        processed.add(artwork_id)
        prompt = build_rewrite_prompt(row, max_words=max_words)
        result = backend.generate(prompt, max_new_tokens=220, temperature=0.0)
        parsed = parse_rewrite_payload(result.text)

        if parsed is not None and (
            _word_count(parsed["vi"]) > max_words or _word_count(parsed["en"]) > max_words
        ):
            # Mô tả quá dài -> yêu cầu LLM rút gọn (một lần gọi bổ sung).
            shorten = backend.generate(
                build_shorten_prompt(parsed["vi"], parsed["en"], max_words=max_words),
                max_new_tokens=220,
                temperature=0.0,
            )
            shortened = parse_rewrite_payload(shorten.text)
            if shortened is not None:
                parsed = shortened
                result = shorten

        if parsed is None:
            skipped.append((artwork_id, "parse_failed"))
            return False
        if _word_count(parsed["vi"]) > max_words or _word_count(parsed["en"]) > max_words:
            skipped.append((artwork_id, "too_long"))
            return False

        if strict_names:
            violations = find_proper_nouns(parsed["vi"], known_names, title_windows)
            violations += find_proper_nouns(parsed["en"], known_names, title_windows)
            if violations:
                skipped.append((artwork_id, f"proper_noun: {violations[0]}"))
                return False

        normalized_vi = _norm(parsed["vi"])
        normalized_en = _norm(parsed["en"])
        if normalized_vi in used_query_vi or normalized_en in used_query_en:
            skipped.append((artwork_id, "duplicate_query"))
            return False

        items.append(
            build_visual_query_item(
                artwork_id=artwork_id,
                query_vi=parsed["vi"],
                query_en=parsed["en"],
                source="visual_rewrite",
                qid=f"vis-{len(items) + 1:04d}",
                meta={
                    "title": _text(row.get("title")),
                    "department": _text(row.get("department")),
                    "model": str(getattr(result, "model", "")),
                    "backend": str(getattr(result, "backend", "")),
                },
            )
        )
        used_query_vi.add(normalized_vi)
        used_query_en.add(normalized_en)
        return True

    for row in selected:
        _process(row)
        if on_progress is not None and len(items) % 25 == 0:
            on_progress(len(items), len(selected) + len(reserve), len(skipped))

    # Bù lại phần thiếu do các tác phẩm bị loại.
    if len(items) < visual_count:
        for row in reserve:
            if len(items) >= visual_count:
                break
            artwork_id = _text(row.get("artwork_id"))
            if artwork_id in processed:
                continue
            _process(row)
            if on_progress is not None and len(items) % 25 == 0:
                on_progress(len(items), len(selected) + len(reserve), len(skipped))

    # -- truy vấn known-item: lấy từ tiêu đề đã dịch ------------------------
    all_known_pool = [
        dict(row)
        for row in sorted(artwork_rows, key=lambda r: _text(r.get("artwork_id")))
        if _text(row.get("title")) and _text(row.get("description"))
    ]
    title_counts = Counter(
        _norm(_text(row.get("title")))
        for row in artwork_rows
        if _text(row.get("title"))
    )
    known_pool = [
        row for row in all_known_pool
        if title_counts[_norm(_text(row.get("title")))] == 1
    ]
    rng = random.Random(f"{seed}|known_item")
    known_picked = rng.sample(known_pool, min(known_item_count, len(known_pool)))
    known_picked.sort(key=lambda r: _text(r.get("artwork_id")))
    picked_ids = {_text(row.get("artwork_id")) for row in known_picked}
    known_reserve = [
        row for row in known_pool
        if _text(row.get("artwork_id")) not in picked_ids
    ]

    known_added = 0
    for row in (*known_picked, *known_reserve):
        if known_added >= known_item_count:
            break
        title = _text(row.get("title"))
        artwork_id = _text(row.get("artwork_id"))
        query_vi, translation_source = build_known_item_query(
            title,
            translator,
            backend=backend,
        )
        normalized_vi = _norm(query_vi)
        normalized_en = _norm(title)
        if normalized_vi in used_query_vi or normalized_en in used_query_en:
            skipped.append((artwork_id, "duplicate_query"))
            continue
        items.append(
            build_visual_query_item(
                artwork_id=artwork_id,
                query_vi=query_vi,
                query_en=title,
                source="known_item",
                qid=f"vis-{len(items) + 1:04d}",
                meta={
                    "title": title,
                    "department": _text(row.get("department")),
                    "translation_source": translation_source,
                },
            )
        )
        used_query_vi.add(normalized_vi)
        used_query_en.add(normalized_en)
        known_added += 1

    return assign_splits(items, seed=seed), skipped


# ---------------------------------------------------------------------------
# Nạp KB
# ---------------------------------------------------------------------------
def load_artwork_rows(cfg: Config | None = None) -> list[dict[str, Any]]:
    """Đọc ``artworks.parquet`` từ KB."""
    import pandas as pd  # noqa: PLC0415

    p = paths(cfg) if cfg is not None else paths(load_config())
    artworks_path = p.kb / "artworks.parquet"
    if not artworks_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {artworks_path}; hãy chạy `python -m artrag.data.build_kb` trước."
        )
    return pd.read_parquet(artworks_path).to_dict("records")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m artrag.eval.build_visual_queries",
        description="Sinh truy vấn thị giác cho đánh giá (eval/retrieval_visual.jsonl).",
    )
    parser.add_argument(
        "--visual-count",
        type=int,
        default=None,
        help="Số truy vấn mô tả thị giác (mặc định lấy từ config `eval.visual_count`).",
    )
    parser.add_argument(
        "--known-item-count",
        type=int,
        default=None,
        help="Số truy vấn known-item (mặc định lấy từ config `eval.known_item_count`).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed ngẫu nhiên (mặc định lấy từ config `eval.seed`).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số truy vấn (dùng để kiểm tra nhanh).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Đường dẫn file đầu ra (mặc định `<eval_dir>/retrieval_visual.jsonl`).",
    )
    parser.add_argument("--profile", default=None, help="Profile config (mặc định `api`).")
    parser.add_argument("--experiment", default=None, help="File experiment config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=None,
        help="Ghi đè config, ví dụ `--set eval.visual_count=10`.",
    )
    parser.add_argument(
        "--no-known-item",
        action="store_true",
        help="Không sinh truy vấn known-item (chỉ mô tả thị giác).",
    )
    parser.add_argument(
        "--print-examples",
        type=int,
        default=0,
        help="In N ví dụ đầu tiên ra stdout.",
    )
    parser.add_argument(
        "--allow-proper-nouns",
        action="store_true",
        help="Không loại các mô tả còn sót tên riêng (mặc định loại).",
    )
    return parser


def _force_utf8_stdout() -> None:
    """Ép stdout dùng UTF-8 (Windows console cp1252 không in được tiếng Việt)."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001 - stdout đặc biệt thì bỏ qua
            pass


def _summarize(items: Sequence[Mapping[str, Any]]) -> str:
    by_source = Counter(str(item.get("source", "")) for item in items)
    by_split = Counter(str(item.get("split", "")) for item in items)
    lines = [f"Tổng: {len(items)} truy vấn"]
    for source in sorted(by_source):
        lines.append(f"  - {source:<16} {by_source[source]}")
    lines.append(
        "  split: "
        + ", ".join(f"{key}={by_split.get(key, 0)}" for key in ("dev", "test"))
    )
    return "\n".join(lines)


def _build_backend(cfg: Config):
    """Dựng backend LLM theo config (mặc định profile `api` -> Groq)."""
    from artrag.llm import get_backend  # noqa: PLC0415

    cache_dir = paths(cfg).cache / CACHE_SUBDIR
    return get_backend(cfg, cache_dir=cache_dir, use_cache=True)


def _build_translator(cfg: Config):
    """Dựng bộ dịch cho truy vấn known-item (có thể tắt).

    Model dịch nằm trong registry cục bộ nên **luôn** dựng với profile
    ``local`` (profile của LLM API không cần thiết cho registry và có thể
    không nạp được model trên máy không có GPU).
    """
    if str(cfg.get("eval.visual_known_item_translate", "true")).lower() in (
        "false",
        "0",
        "no",
        "off",
    ):
        return None
    from artrag.pipeline.query import build_translator  # noqa: PLC0415

    try:
        local_cfg = load_config(profile="local")
    except Exception:  # noqa: BLE001 - config lỗi -> giữ tiêu đề gốc
        local_cfg = cfg
    try:
        return build_translator(local_cfg)
    except Exception:  # noqa: BLE001 - không nạp được model dịch -> giữ tiêu đề
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _force_utf8_stdout()

    profile = args.profile or "api"
    cfg = load_config(
        profile=profile,
        experiment=args.experiment,
        overrides=args.overrides,
    )
    seed = args.seed if args.seed is not None else int(cfg.get("eval.seed", DEFAULT_SEED))
    visual_count = (
        args.visual_count
        if args.visual_count is not None
        else int(cfg.get("eval.visual_count", DEFAULT_VISUAL_COUNT))
    )
    known_item_count = (
        args.known_item_count
        if args.known_item_count is not None
        else int(cfg.get("eval.known_item_count", DEFAULT_KNOWN_ITEM_COUNT))
    )

    artworks = load_artwork_rows(cfg)
    backend = _build_backend(cfg)
    translator = _build_translator(cfg)

    def _progress(done: int, total: int, skipped: int) -> None:
        print(f"  ... {done}/{total} (bỏ qua {skipped})", flush=True)

    items, skipped = generate_visual_queries(
        artworks,
        backend=backend,
        visual_count=visual_count,
        known_item_count=0 if args.no_known_item else known_item_count,
        seed=seed,
        translator=translator,
        strict_names=not args.allow_proper_nouns,
        on_progress=_progress,
    )

    if args.limit is not None and args.limit >= 0:
        items = items[: args.limit]

    out_path = (
        Path(args.out)
        if args.out
        else paths(cfg).eval / str(cfg.get("eval.visual_out_file", DEFAULT_OUT_FILE))
    )
    write_jsonl(out_path, items)

    print(f"Đã ghi {len(items)} truy vấn vào {out_path}")
    print(_summarize(items))
    if skipped:
        reasons = Counter(reason.split(":")[0] for _aid, reason in skipped)
        print(f"Bỏ qua {len(skipped)} tác phẩm: {dict(reasons)}")

    if args.print_examples > 0:
        print("\nVí dụ:")
        for item in items[: args.print_examples]:
            print(f"  [{item['source']}] {item['query_vi']}")
            print(f"      EN: {item['query_en']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
