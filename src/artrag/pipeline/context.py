"""Dựng ngữ cảnh có ngân sách cho LLM từ evidence của T5.1 (SYSTEM_DESIGN §5.7).

Nguyên tắc (§5.7):

1. **Thứ tự lấp đầy** (dừng khi hết ngân sách): header + overview của mọi IMG
   → snippet tốt nhất của mỗi IMG → caption + VQA → snippet còn lại.
2. **Ép header + overview của mọi IMG** — kể cả khi vượt ngân sách; ghi cờ
   ``trace['forced'] = True`` để pipeline/T6 biết phần này vượt ngân sách.
3. **Cắt snippet** ở ``max_snippet_words`` (mặc định 120 từ).

Bố cục output: **gộp theo từng IMG** (quyết định của user) — mỗi tác phẩm
một khối, thứ tự các dòng trong khối khớp ví dụ của §5.7. Thứ tự lấp đầy ở
trên chỉ quyết định phần nào được **giữ lại** khi hết ngân sách.

Tất cả hàm ở đây đều thuần — không nạp model hay đọc file; hàm đếm token có
thể truyền vào từ `backend.count_tokens` của LLM (§5.7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from artrag.llm.base import estimate_tokens
from artrag.pipeline.evidence import EvidenceItem

#: Nhận diện snippet overview (§5.6 luôn đưa snippet này lên đầu).
OVERVIEW_FIELD = "overview"

#: Bộ phận của một item, theo thứ tự ưu tiên lấp đầy (§5.7).
PARTS_BY_PRIORITY: tuple[str, ...] = ("header", "overview", "best", "caption", "vqa", "rest")


@dataclass
class ContextResult:
    """Kết quả dựng ngữ cảnh."""

    text: str = ""
    tokens: int = 0
    dropped: list[str] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Hàm thuần
# ---------------------------------------------------------------------------


def count_tokens(text: str, counter: Callable[[str], int] | None = None) -> int:
    """Đếm token bằng `counter` nếu có, nếu không dùng ước lượng `len//4`."""
    if not text:
        return 0
    if counter is not None:
        return max(0, int(counter(text)))
    return estimate_tokens(text)


def truncate_words(text: str, max_words: int) -> str:
    """Cắt văn bản còn tối đa `max_words` từ, chuẩn hóa khoảng trắng (§5.7)."""
    words = str(text or "").split()
    limit = max(0, int(max_words))
    return " ".join(words[:limit])


def _snippets(item: EvidenceItem) -> list[dict[str, Any]]:
    """Trích danh sách snippet của item, bỏ qua phần tử không phải dict."""
    return [snippet for snippet in (item.snippets or []) if isinstance(snippet, Mapping)]


def _overview_snippet(item: EvidenceItem) -> dict[str, Any] | None:
    """Lấy snippet `overview` đầu tiên (nếu có)."""
    for snippet in _snippets(item):
        if str(snippet.get("field") or "") == OVERVIEW_FIELD:
            return snippet
    return None


def _best_snippet(item: EvidenceItem) -> dict[str, Any] | None:
    """Lấy snippet điểm cao nhất **ngoài** overview (§5.7 tầng 2)."""
    candidates: list[dict[str, Any]] = []
    for snippet in _snippets(item):
        if str(snippet.get("field") or "") == OVERVIEW_FIELD:
            continue
        score = snippet.get("score", 0.0)
        try:
            numeric = float(score) if score is not None else 0.0
        except (TypeError, ValueError):
            numeric = 0.0
        candidates.append((numeric, snippet))
    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[0])[1]


def _rest_snippets(item: EvidenceItem) -> list[dict[str, Any]]:
    """Các snippet còn lại (ngoài overview và snippet tốt nhất)."""
    overview = _overview_snippet(item)
    best = _best_snippet(item)
    result: list[dict[str, Any]] = []
    for snippet in _snippets(item):
        if snippet is overview or snippet is best:
            continue
        result.append(snippet)
    return result


def _vqa_lines(item: EvidenceItem) -> list[str]:
    """Định dạng các cặp VQA, gắn nhãn '(không chắc chắn)' khi conf thấp."""
    lines: list[str] = []
    for qa in item.vqa or []:
        if not isinstance(qa, Mapping):
            continue
        question = str(qa.get("q") or "").strip()
        answer = str(qa.get("a") or "").strip()
        if not question and not answer:
            continue
        try:
            confidence = float(qa.get("conf", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        uncertain = " (không chắc chắn)" if confidence < 0.3 else ""
        lines.append(
            f'• VQA: "{question}" → "{answer}" (conf {confidence:.2f}){uncertain}'
        )
    return lines


def format_item_block(
    item: EvidenceItem,
    max_snippet_words: int = 120,
    parts: set[str] | frozenset[str] | None = None,
) -> str:
    """Render một khối evidence theo đúng thứ tự §5.7.

    `parts` giới hạn phần nào được render — dùng khi ngân sách chỉ cho phép
    giữ lại tầng cao hơn. Khi `parts=None`, render toàn bộ.
    """
    selected = set(PARTS_BY_PRIORITY) if parts is None else set(parts)
    lines: list[str] = []

    if "header" in selected:
        title = f'"{item.title}" ({item.artwork_id})' if item.title else item.artwork_id
        meta = ", ".join(value for value in (item.artist, item.date) if value)
        header = f"[{item.label}] {title} — {meta}".strip(" —")
        lines.append(header)
        if item.source_url:
            lines.append(f"Nguồn: {item.source_url}")

    if "overview" in selected:
        overview = _overview_snippet(item)
        if overview is not None:
            text = truncate_words(str(overview.get("text") or ""), max_snippet_words)
            if text:
                lines.append(f"• Thông tin: {text}")

    if "best" in selected:
        best = _best_snippet(item)
        if best is not None:
            text = truncate_words(str(best.get("text") or ""), max_snippet_words)
            if text:
                lines.append(f"• Mô tả: {text}")

    if "caption" in selected and item.caption:
        lines.append(f"• Mô tả ảnh tự động (BLIP): {item.caption}")

    if "vqa" in selected:
        lines.extend(_vqa_lines(item))

    if "rest" in selected:
        for snippet in _rest_snippets(item):
            text = truncate_words(str(snippet.get("text") or ""), max_snippet_words)
            if text:
                field = str(snippet.get("field") or "") or "chi tiết"
                lines.append(f"• {field}: {text}")

    return "\n".join(lines)


def build_context(
    items: Sequence[EvidenceItem],
    max_tokens: int = 1500,
    counter: Callable[[str], int] | None = None,
    max_snippet_words: int = 120,
    query: str = "",
) -> ContextResult:
    """Dựng ngữ cảnh từ evidence, ưu tiên theo §5.7.

    Thuật toán: lấp đầy **từng tầng** (xác định phần nào được giữ) rồi render
    lại theo khối từng IMG (để giữ thứ tự dòng như ví dụ §5.7). Tầng 1 luôn
    được giữ; nếu chi phí của nó vượt ngân sách thì đặt ``trace['forced']``.
    """
    if not items:
        return ContextResult()

    budget = max(0, int(max_tokens))
    selected: dict[int, set[str]] = {index: set() for index in range(len(items))}
    dropped: list[str] = []
    forced = False

    def measure(candidate: dict[int, set[str]], prefix: str = "") -> tuple[int, str]:
        """Đo chi phí của cấu hình `candidate` (gồm cả dòng query nếu có)."""
        blocks = [
            format_item_block(item, max_snippet_words, candidate[index])
            for index, item in enumerate(items)
        ]
        text = prefix + "\n\n".join(block for block in blocks if block.strip())
        return count_tokens(text, counter), text

    prefix = f"Câu hỏi: {query}\n" if str(query or "").strip() else ""
    prefix_cost = count_tokens(prefix, counter) if prefix else 0

    # Tầng 1: header + overview của MỌI IMG — luôn giữ (bắt buộc).
    for index, item in enumerate(items):
        selected[index].update({"header", "overview"})
    used, _ = measure(selected, prefix)
    if used > budget:
        forced = True

    # Các tầng tiếp theo: thêm từng phần, giữ nếu còn ngân sách.
    for part in PARTS_BY_PRIORITY[2:]:  # best, caption, vqa, rest
        for index, item in enumerate(items):
            candidate = {key: set(value) for key, value in selected.items()}
            candidate[index].add(part)
            cost, _ = measure(candidate, prefix)
            # Tầng 1 đã vượt ngân sách thì không thêm phần tùy chọn nào nữa.
            if cost <= budget:
                selected[index].add(part)
            else:
                dropped.append(f"{item.label}:{part}")

    text = prefix + "\n\n".join(
        block
        for index, item in enumerate(items)
        if (block := format_item_block(item, max_snippet_words, selected[index])).strip()
    )
    tokens = count_tokens(text, counter)
    if tokens > budget:
        forced = True
    trace: dict[str, Any] = {
        "forced": forced,
        "budget": budget,
        "parts": {
            str(item.label): sorted(selected[index]) for index, item in enumerate(items)
        },
        "query": str(query or ""),
    }
    return ContextResult(text=text, tokens=tokens, dropped=dropped, trace=trace)
