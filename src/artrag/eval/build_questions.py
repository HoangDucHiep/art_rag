"""T6.1: sinh bộ câu hỏi có đáp án cho đánh giá (SYSTEM_DESIGN §8.1 B).

Nhóm "Có đáp án, theo tiêu đề" của bảng §8.1 B: khoảng 60 câu hỏi tiếng Việt
được sinh bằng **template cố định** từ tiêu đề tác phẩm trong KB, phủ 7
subtype:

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

Lệnh:

    uv run python -m artrag.eval.build_questions --only answerable --seed 42
    uv run python -m artrag.eval.build_questions --only answerable --limit 5
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from artrag.config import Config, load_config, paths
from artrag.utils.io import write_jsonl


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
        if counts[_norm_title(title)] != 1:
            continue
        kept.append(dict(row))
    return kept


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
        return _text(row.get("prev_owner"))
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
    """
    from artrag.pipeline.query import classify_qtype  # noqa: PLC0415

    errors: list[str] = []
    for item in items:
        question = str(item.get("question_vi", ""))
        actual = classify_qtype(question, rules=rules)
        expected = str(item.get("subtype", ""))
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
    """
    from artrag.pipeline.query import extract_quoted_title  # noqa: PLC0415

    errors: list[str] = []
    for item in items:
        question = str(item.get("question_vi", ""))
        expected = str(item.get("meta", {}).get("title", ""))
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
        choices=["answerable"],
        help="Chỉ sinh nhóm câu hỏi nào (T6.1: chỉ 'answerable').",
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
        "--print-examples",
        type=int,
        default=0,
        help="In N ví dụ đầu tiên của mỗi subtype ra stdout.",
    )
    return parser


def _summarize(items: Sequence[Mapping[str, Any]]) -> str:
    """Chuỗi báo cáo số lượng theo subtype và theo split."""
    by_subtype = Counter(str(item.get("subtype", "")) for item in items)
    by_split = Counter(str(item.get("split", "")) for item in items)
    lines = []
    lines.append(f"Tổng: {len(items)} câu")
    for subtype in SUBTYPES:
        lines.append(f"  - {subtype:<12} {by_subtype.get(subtype, 0)}")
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

    artworks, artists = load_kb_rows(cfg)
    items = generate_answerable_questions(
        artworks,
        artists,
        seed=seed,
        count_per_subtype=count,
        dev_ratio=dev_ratio,
    )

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
        for subtype in SUBTYPES:
            shown = 0
            for item in items:
                if item["subtype"] != subtype:
                    continue
                print(
                    f"  [{subtype}] {item['question_vi']} "
                    f"-> {item['gold_answer']} ({item['gold_field']})"
                )
                shown += 1
                if shown >= args.print_examples:
                    break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
