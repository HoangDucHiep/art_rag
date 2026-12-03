"""Hậu kiểm citation sau khi sinh câu trả lời (SYSTEM_DESIGN §5.9).

1. Parse bằng regex ``\\[IMG-(\\d{2}|U)\\]``, chấp nhận biến thể
   ``[IMG-1]`` và ``[IMG 01]`` rồi chuẩn hóa về ``[IMG-01]`` / ``[IMG-U]``.
2. Citation không có trong tập evidence thì bị xóa khỏi câu trả lời và ghi
   vào ``trace['invalid_citations']``.
3. Tách câu, đếm số câu không có citation (*metric*, không sửa câu trả lời).
4. Khớp mẫu từ chối → ``abstained=True``, ``reason=LLM_DECLINED``.
5. Không từ chối nhưng không còn citation hợp lệ và
   ``force_on_no_citation=true`` → thay bằng câu từ chối chuẩn,
   ``reason=NO_VALID_CITATION``; câu gốc giữ trong trace.
6. Trả ``citations`` để UI tô sáng ảnh tương ứng trong gallery.

Bước **sửa citation** (``repair_citations``, quyết định 2026-12-03) chạy giữa
khoản 4 và 5: nếu câu trả lời không từ chối nhưng thiếu citation hợp lệ, gắn
nhãn dựa trên tên tranh / tên họa sĩ xuất hiện trong từng câu.

Tất cả hàm ở đây là **hàm thuần**, không cần GPU hay model.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from rapidfuzz import fuzz

from artrag.pipeline.abstain import STANDARD_DECLINE_VI
from artrag.utils.text import split_sentences

#: Mẫu citation chính thức (§5.9): ``[IMG-01]``, ``[IMG-U]``.
CANONICAL_CITATION_RE = re.compile(r"\[IMG-(\d{2}|U)\]", re.IGNORECASE)

#: Mẫu chấp nhận cả biến thể ``[IMG-1]``, ``[IMG 01]``, ``[img-u]``.
CITATION_RE = re.compile(
    r"\[\s*IMG[\s-]*(\d{1,2}|U)\s*\]",
    re.IGNORECASE,
)

#: Mẫu câu trả lời từ chối (§5.9 khoản 4).
DECLINE_PATTERN = re.compile(
    r"không\s+tìm\s+thấy\s+đủ\s+bằng\s+chứng"
    r"|không\s+có\s+thông\s+tin"
    r"|không\s+thể\s+xác\s+định"
    r"|could\s+not\s+find\s+enough\s+evidence"
    r"|no\s+(?:enough\s+)?(?:evidence|information)",
    re.IGNORECASE,
)

REASON_LLM_DECLINED = "LLM_DECLINED"
REASON_NO_VALID_CITATION = "NO_VALID_CITATION"

#: Lý do mặc định khi không có gì đáng chú ý.
REASON_NONE = ""


@dataclass
class CitationResult:
    """Kết quả hậu kiểm citation."""

    text: str = ""
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    uncited_sentences: int = 0
    abstained: bool = False
    reason: str = REASON_NONE
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi trace / JSON."""
        return {
            "text": self.text,
            "citations": list(self.citations),
            "invalid_citations": list(self.invalid_citations),
            "uncited_sentences": self.uncited_sentences,
            "abstained": self.abstained,
            "reason": self.reason,
            "trace": dict(self.trace),
        }


def normalize_label(value: Any) -> str:
    """Chuẩn hóa nhãn citation về dạng ``IMG-01`` / ``IMG-U``.

    Args:
        value: nhãn đầy đủ như ``IMG-01``, ``img 1``, ``IMG-U`` hoặc phần
            bắt được từ regex như ``01``, ``1``, ``U``.
    """
    text = str(value or "").strip().upper()
    if not text:
        return ""
    match = re.fullmatch(r"(?:IMG[\s-]*)?(\d{1,2}|U)", text)
    if not match:
        return ""
    token = match.group(1)
    if token == "U":
        return "IMG-U"
    number = int(token)
    if not 1 <= number <= 99:
        return ""
    return f"IMG-{number:02d}"


def normalize_valid_labels(valid_labels: Iterable[Any] | None) -> set[str]:
    """Chuẩn hóa tập nhãn hợp lệ, bỏ giá trị không hợp lệ."""
    result: set[str] = set()
    for label in valid_labels or ():
        normalized = normalize_label(label)
        if normalized:
            result.add(normalized)
    return result


def parse_citations(text: str) -> list[str]:
    """Trích citation từ văn bản, đã chuẩn hóa, giữ thứ tự xuất hiện."""
    result: list[str] = []
    for match in CITATION_RE.finditer(str(text or "")):
        normalized = normalize_label(match.group(1))
        if normalized:
            result.append(normalized)
    return result


def _replace_invalid(
    text: str, valid_labels: set[str]
) -> tuple[str, list[str]]:
    """Xóa citation không hợp lệ, trả (văn bản mới, danh sách nhãn bị xóa)."""
    invalid: list[str] = []

    def replace(match: re.Match[str]) -> str:
        label = normalize_label(match.group(1))
        if label and label in valid_labels:
            return f"[{label}]"
        invalid.append(match.group(0))
        return ""

    cleaned = CITATION_RE.sub(replace, str(text or ""))
    # Gộp khoảng trắng thừa sinh ra khi xóa citation (vd. "... từ [IMG-99].").
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip(), invalid


_LEADING_TAGS_RE = re.compile(
    r"^(?:\s*(?:" + CITATION_RE.pattern + r")[\s.,;:!?…]*)+", CITATION_RE.flags
)


def attach_trailing_citations(sentences: Sequence[str]) -> list[str]:
    """Chuyển các thẻ citation đứng ĐẦU một câu về cuối câu đứng trước.

    LLM thường đặt citation SAU dấu chấm (``"... vẽ. [IMG-01] Câu sau."``);
    ``split_sentences`` khi đó gắn ``[IMG-01]`` vào đầu câu sau (hoặc tách
    thành "câu" riêng nếu đứng cuối): câu nội dung bị coi là không có
    citation, còn câu sau lại nhận nhầm citation.
    """
    merged: list[str] = []
    for sentence in sentences or []:
        text = str(sentence).strip()
        lead = _LEADING_TAGS_RE.match(text)
        if lead and merged:
            tags = " ".join(m.group(0) for m in CITATION_RE.finditer(lead.group(0)))
            merged[-1] = f"{merged[-1]} {tags}"
            text = text[lead.end():].strip()
        if text:
            merged.append(text)
    return merged


def count_uncited_sentences(
    sentences: Sequence[str], valid_labels: set[str] | None = None
) -> int:
    """Đếm số câu không chứa citation hợp lệ nào."""
    labels = valid_labels if valid_labels is not None else set()
    count = 0
    for sentence in sentences or []:
        if not str(sentence).strip():
            continue
        if not any(label in str(sentence) for label in labels):
            count += 1
    return count


def is_declined(text: str) -> bool:
    """Câu trả lời có khớp mẫu từ chối (§5.9 khoản 4) hay không."""
    return bool(DECLINE_PATTERN.search(str(text or "")))


# ---------------------------------------------------------------------------
# Sửa citation tất định (SYSTEM_DESIGN §5.9, ghi chú 2026-12-03)
# ---------------------------------------------------------------------------

#: Độ dài tối thiểu (sau chuẩn hóa) của tên tranh / họa sĩ để được so khớp mờ.
REPAIR_MIN_NAME_CHARS = 4

_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")


def _fold(text: Any) -> str:
    """Chuẩn hóa để so khớp tên: casefold, bỏ dấu, gộp nháy/dấu câu/khoảng trắng."""
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    value = value.replace("đ", "d")
    value = "".join(
        c for c in unicodedata.normalize("NFD", value) if unicodedata.category(c) != "Mn"
    )
    return _NON_ALNUM_RE.sub(" ", value).strip()


def _name_in_sentence(name_norm: str, sentence_norm: str, min_ratio: float) -> float:
    """Điểm khớp mờ của ``name_norm`` trong câu (0 nếu quá ngắn / không khớp)."""
    if len(name_norm) < REPAIR_MIN_NAME_CHARS or not sentence_norm:
        return 0.0
    if f" {name_norm} " in f" {sentence_norm} ":
        return 100.0
    score = float(fuzz.partial_ratio(name_norm, sentence_norm))
    return score if score >= min_ratio else 0.0


def _prune_hits(
    hits: list[tuple[str, str, float]], refs: Sequence[dict[str, str]]
) -> list[tuple[str, str, float]]:
    """Giữ các khớp tốt nhất: bỏ điểm thấp hơn điểm cao nhất và tên là con của tên dài hơn."""
    if len(hits) < 2:
        return hits
    best = max(score for _, _, score in hits)
    kept = [h for h in hits if h[2] >= best]
    title_of = {ref["label"]: ref["title"] for ref in refs}
    return [
        h
        for h in kept
        if h[1] != "title"
        or not any(
            o[0] != h[0]
            and o[1] == "title"
            and title_of[h[0]] != title_of[o[0]]
            and title_of[h[0]] in title_of[o[0]]
            for o in kept
        )
    ]


def repair_citations(
    text: str,
    evidence_refs: Sequence[dict[str, Any]] | None,
    min_ratio: float = 90.0,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Gắn nhãn ``[IMG-xx]`` vào các câu nhắc tới tranh trong evidence.

    Hàm thuần, tất định. Với từng câu: tìm evidence có **tên tranh** xuất hiện
    trong câu (khớp mờ ``partial_ratio >= min_ratio``, tên >= 4 ký tự) hoặc có
    chuỗi ``artwork_id`` (``cma-135512``). Nếu không câu nào khớp tên tranh thì
    dự phòng bằng **tên họa sĩ**, chỉ khi đúng một evidence có họa sĩ đó.
    Nhãn được chèn ở cuối câu (sau dấu câu, dạng ``"... 1869. [IMG-01]"`` mà
    ``attach_trailing_citations`` đọc được). Không bao giờ tạo nhãn ngoài
    ``evidence_refs``; không khớp gì thì trả nguyên văn bản.

    Args:
        text: câu trả lời (đã dọn citation không hợp lệ).
        evidence_refs: danh sách ``{label, title, artist, artwork_id}``.
        min_ratio: ngưỡng ``partial_ratio`` (0-100).

    Returns:
        ``(văn bản mới, nhãn đã thêm theo thứ tự, chi tiết từng khớp)``;
        mỗi chi tiết là ``{sentence, label, by, score}`` với ``by`` thuộc
        ``title`` | ``artwork_id`` | ``artist``.
    """
    original = str(text or "")
    refs: list[dict[str, str]] = []
    for ref in evidence_refs or []:
        label = normalize_label(ref.get("label"))
        # IMG-U (ảnh upload) không có tên tranh để khớp.
        if not label or label == "IMG-U":
            continue
        refs.append(
            {
                "label": label,
                "title": _fold(ref.get("title")),
                # "nan" là giá trị rỗng của pandas trong KB.
                "artist": "" if _fold(ref.get("artist")) == "nan" else _fold(ref.get("artist")),
                "artwork_id": str(ref.get("artwork_id") or "").strip().casefold(),
            }
        )
    if not original.strip() or not refs:
        return original, [], []

    sentences = attach_trailing_citations(split_sentences(original))
    folded = [_fold(s) for s in sentences]
    sentence_raw = [s.casefold() for s in sentences]

    # matched[i] = danh sách (label, by, score) cho câu i
    def collect(kind: str) -> list[list[tuple[str, str, float]]]:
        out: list[list[tuple[str, str, float]]] = []
        artist_count: dict[str, int] = {}
        for ref in refs:
            if ref["artist"]:
                artist_count[ref["artist"]] = artist_count.get(ref["artist"], 0) + 1
        for idx, sent in enumerate(folded):
            hits: list[tuple[str, str, float]] = []
            for ref in refs:
                if kind == "title":
                    if ref["artwork_id"] and ref["artwork_id"] in sentence_raw[idx]:
                        hits.append((ref["label"], "artwork_id", 100.0))
                        continue
                    score = _name_in_sentence(ref["title"], sent, min_ratio)
                    if score:
                        hits.append((ref["label"], "title", score))
                else:
                    if artist_count.get(ref["artist"], 0) != 1:
                        continue
                    score = _name_in_sentence(ref["artist"], sent, min_ratio)
                    if score:
                        hits.append((ref["label"], "artist", score))
            out.append(_prune_hits(hits, refs))
        return out

    matched = collect("title")
    if not any(matched):
        matched = collect("artist")
    if not any(matched):
        # Bộ tách câu có thể cắt giữa tên tranh (vd. "Mme. Dufresne"): thử trên
        # cả văn bản, gắn nhãn vào cuối câu cuối cùng.
        whole = _fold(original)
        tail = [
            (ref["label"], "title", _name_in_sentence(ref["title"], whole, min_ratio))
            for ref in refs
        ]
        tail = _prune_hits([h for h in tail if h[2]], refs)
        if tail and sentences:
            matched = [[] for _ in sentences]
            matched[-1] = tail
    if not any(matched):
        return original, [], []

    # Chèn nhãn tại đúng vị trí cuối mỗi câu trong văn bản gốc.
    pieces: list[str] = []
    cursor = 0
    added: list[str] = []
    details: list[dict[str, Any]] = []
    for sentence, hits in zip(sentences, matched):
        if not hits:
            continue
        pos = original.find(sentence, cursor)
        if pos < 0:
            continue
        end = pos + len(sentence)
        labels: list[str] = []
        for label, by, score in hits:
            if label not in labels:
                labels.append(label)
                details.append(
                    {"sentence": sentence, "label": label, "by": by, "score": round(score, 1)}
                )
        tags = " ".join(f"[{label}]" for label in labels)
        pieces.append(original[cursor:end])
        pieces.append(f" {tags}")
        cursor = end
        for label in labels:
            if label not in added:
                added.append(label)
    if not added:
        return original, [], []
    pieces.append(original[cursor:])
    return "".join(pieces), added, details


def check_citations(
    text: str,
    valid_labels: Iterable[Any] | None = (),
    force_on_no_citation: bool = True,
    decline_pattern: re.Pattern[str] | None = None,
    decline_text: str = STANDARD_DECLINE_VI,
    repair_refs: Sequence[dict[str, Any]] | None = None,
    repair: bool = False,
    repair_min_ratio: float = 90.0,
) -> CitationResult:
    """Hậu kiểm citation theo §5.9.

    Khi ``repair=True`` và có ``repair_refs`` (``{label, title, artist,
    artwork_id}``), câu trả lời không từ chối mà thiếu citation hợp lệ sẽ được
    thử gắn nhãn bằng :func:`repair_citations` **trước** quyết định
    ``force_on_no_citation``. Kết quả ghi ở ``trace['citation_repair']``.
    """
    original = str(text or "").strip()
    valid = normalize_valid_labels(valid_labels)
    cleaned, invalid = _replace_invalid(original, valid)

    citations: list[str] = []
    for label in parse_citations(cleaned):
        if label in valid and label not in citations:
            citations.append(label)

    sentences = attach_trailing_citations(split_sentences(cleaned))
    uncited = count_uncited_sentences(sentences, set(citations))

    pattern = decline_pattern if decline_pattern is not None else DECLINE_PATTERN
    declined = bool(pattern.search(original))

    trace: dict[str, Any] = {
        "original_answer": original,
        "valid_labels": sorted(valid),
        "sentences": len(sentences),
    }
    if invalid:
        trace["invalid_citations"] = list(invalid)

    result = CitationResult(
        text=cleaned,
        citations=citations,
        invalid_citations=invalid,
        uncited_sentences=uncited,
        trace=trace,
    )

    if declined:
        result.abstained = True
        result.reason = REASON_LLM_DECLINED
        return result

    if repair and not citations and repair_refs:
        fixed, added, details = repair_citations(cleaned, repair_refs, repair_min_ratio)
        trace["citation_repair"] = {
            "applied": bool(added),
            "added": list(added),
            "matches": details,
        }
        if added:
            cleaned = fixed
            result.text = fixed
            citations = [
                label for label in parse_citations(fixed)
                if label in valid and label not in citations
            ]
            citations = list(dict.fromkeys(citations))
            result.citations = citations
            sentences = attach_trailing_citations(split_sentences(fixed))
            result.uncited_sentences = count_uncited_sentences(sentences, set(citations))
            trace["sentences"] = len(sentences)

    if not citations and force_on_no_citation:
        result.text = str(decline_text).strip()
        result.abstained = True
        result.reason = REASON_NO_VALID_CITATION
        trace["replaced_answer"] = cleaned
        return result

    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI nhỏ để demo hậu kiểm citation (không dùng GPU/model)."""
    parser = argparse.ArgumentParser(
        description="Hậu kiểm citation [IMG-xx] theo SYSTEM_DESIGN §5.9."
    )
    parser.add_argument("text", nargs="?", help="Câu trả lời cần kiểm tra.")
    parser.add_argument(
        "--labels",
        default="IMG-01,IMG-02",
        help="Danh sách nhãn hợp lệ, phân cách bằng dấu phẩy.",
    )
    parser.add_argument(
        "--no-force",
        action="store_true",
        help="Không thay câu trả lời khi không có citation hợp lệ.",
    )
    parser.add_argument(
        "--demo", action="store_true", help="Chạy vài ví dụ có sẵn."
    )
    args = parser.parse_args(argv)

    labels = [item.strip() for item in args.labels.split(",") if item.strip()]
    examples = [
        "Bức tranh này vẽ năm 1873 [IMG-01]. Nó thuộc bộ sưu tập [IMG-99].",
        ("Tôi không tìm thấy đủ bằng chứng trong kho dữ liệu để trả lời câu hỏi này."),
        "Đây là câu trả lời không có trích dẫn hợp lệ.",
    ]
    texts = examples if args.demo else [args.text or ""]
    for item in texts:
        result = check_citations(
            item,
            valid_labels=labels,
            force_on_no_citation=not args.no_force,
        )
        print(result.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
