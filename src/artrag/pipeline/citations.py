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

Tất cả hàm ở đây là **hàm thuần**, không cần GPU hay model.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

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


def check_citations(
    text: str,
    valid_labels: Iterable[Any] | None = (),
    force_on_no_citation: bool = True,
    decline_pattern: re.Pattern[str] | None = None,
    decline_text: str = STANDARD_DECLINE_VI,
) -> CitationResult:
    """Hậu kiểm citation theo §5.9."""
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
