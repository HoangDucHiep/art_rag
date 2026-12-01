"""Hai chế độ baseline end-to-end: `no_rag` và `retrieval_only` (T5.6).

Bảng thí nghiệm **T2** trong SYSTEM_DESIGN §8.3 yêu cầu ba hệ thống để so
sánh: `no-RAG`, `retrieval-only` và `full grounded RAG`. Ba hệ thống này tạo
thành một thang đo:

```
no-RAG  ⊂  retrieval-only  ⊂  full RAG
 (LLM trần)   (LLM bị cắt)     (đầy đủ)
```

- **no-RAG**: chỉ có LLM, không retrieval, không evidence, không citation.
  Dùng prompt `no_rag_vi` (đã có ở `configs/prompts/`). Đo được mức độ
  "bịa" của LLM khi không có bằng chứng.
- **retrieval-only**: có retrieval + rerank + cổng từ chối, nhưng **không** có
  LLM. Trả về câu tóm tắt `overview` của tác phẩm top-1 kèm nhãn `[IMG-01]`
  (§8.3: *"trả về câu tóm tắt overview của top-1 kèm [IMG-01], không có LLM"*).

Module này chỉ chứa **hàm thuần** — dựng câu trả lời và dựng prompt — nên
test được không cần GPU hay model. Việc điều phối (chạy bước nào, dừng sớm
ở đâu) nằm trong `artrag.pipeline.rag`.

Lưu ý phân biệt với **ablation** (bảng T1/T3 của §8.3): ablation cắt bỏ
*đúng một* lớp của hệ thống RAG để đo đóng góp của lớp đó (bỏ rerank, bỏ
VQA, CLIP-only…). Baseline ở đây bỏ *toàn bộ* RAG. Các ablation không cần
code mới vì đã có sẵn knob trong config (`rerank.mode`, `retrieval.fuse`,
`retrieval.branch_weights`, `evidence.vqa`, `abstain.enabled`).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from artrag.pipeline.context import OVERVIEW_FIELD, truncate_words
from artrag.pipeline.evidence import EvidenceItem
from artrag.pipeline.prompts import PromptMessages, render_prompt

#: Chế độ không dùng RAG: chỉ LLM, không retrieval/evidence/citation.
MODE_NO_RAG = "no_rag"

#: Chế độ chỉ dùng retrieval: có bằng chứng, không có LLM.
MODE_RETRIEVAL_ONLY = "retrieval_only"

#: Tên prompt dùng cho chế độ `no_rag` (§5.8, file `configs/prompts/no_rag_vi.txt`).
NO_RAG_PROMPT = "no_rag_vi"

#: Khoá config cho phép đổi prompt của chế độ `no_rag`.
NO_RAG_PROMPT_KEY = "llm.no_rag_prompt"

#: Nhãn evidence của tác phẩm top-1 trong chế độ `retrieval_only`.
TOP1_LABEL = "IMG-01"

#: Số từ tối đa cho phần mô tả của câu trả lời `retrieval_only`.
DEFAULT_MAX_SNIPPET_WORDS = 120


# ---------------------------------------------------------------------------
# Hàm thuần
# ---------------------------------------------------------------------------


def overview_text(item: EvidenceItem | None) -> str:
    """Lấy nội dung snippet ``overview`` của một evidence item.

    Trả chuỗi rỗng nếu item không có hoặc snippet ``overview`` rỗng.
    """
    if item is None:
        return ""
    for snippet in item.snippets or []:
        if not isinstance(snippet, Mapping):
            continue
        if str(snippet.get("field") or "") != OVERVIEW_FIELD:
            continue
        text = str(snippet.get("text") or "").strip()
        if text:
            return text
    return ""


def top1_label(evidence: Sequence[EvidenceItem] | None) -> str:
    """Lấy nhãn evidence của tác phẩm top-1.

    Thường là ``IMG-01``, nhưng có thể là ``IMG-U`` khi ảnh người dùng tải
    lên đứng đầu bảng evidence. Trả chuỗi rỗng nếu không có evidence.
    """
    items = [item for item in (evidence or []) if item is not None]
    if not items:
        return ""
    return str(getattr(items[0], "label", "") or "").strip()


def summarize_top1(
    evidence: Sequence[EvidenceItem] | None,
    max_snippet_words: int = DEFAULT_MAX_SNIPPET_WORDS,
) -> str:
    """Dựng câu trả lời cho chế độ `retrieval_only` (§8.3 bảng T2).

    Lấy ``overview`` của tác phẩm **top-1** (evidence đầu tiên) và gắn nhãn
    ``[IMG-01]`` — nhãn luôn hợp lệ vì ``IMG-01`` chính là label của evidence
    đầu tiên. Câu trả lời không do LLM sinh ra nên không cần hậu kiểm citation.

    - Không có evidence → trả chuỗi rỗng.
    - Có evidence nhưng thiếu ``overview`` → trả chuỗi rỗng (không bịa nội dung).
    - Phần mô tả bị cắt còn tối đa ``max_snippet_words`` từ.
    """
    items = [item for item in (evidence or []) if item is not None]
    if not items:
        return ""
    top1 = items[0]
    text = overview_text(top1)
    if not text:
        return ""
    label = str(getattr(top1, "label", "") or "").strip() or TOP1_LABEL
    summary = truncate_words(text, max_snippet_words)
    if not summary:
        return ""
    return f"{summary} [{label}]"


def build_no_rag_prompt(
    question: str,
    prompt_name: str = NO_RAG_PROMPT,
    prompts_dir: str | None = None,
) -> PromptMessages:
    """Dựng messages cho chế độ `no_rag` (không có bằng chứng trong prompt).

    Prompt ``no_rag_vi`` không có placeholder ``{context}`` nên ngữ cảnh được
    truyền là chuỗi rỗng.
    """
    return render_prompt(
        prompt_name,
        context="",
        question=str(question or ""),
        prompts_dir=prompts_dir,
    )


def no_rag_prompt_name(cfg: Any = None, default: str = NO_RAG_PROMPT) -> str:
    """Đọc tên prompt của chế độ `no_rag` từ config (``llm.no_rag_prompt``)."""
    if cfg is None:
        return default
    getter = getattr(cfg, "get", None)
    if getter is None:
        return default
    try:
        value = getter(NO_RAG_PROMPT_KEY, default)
    except (KeyError, TypeError):
        return default
    text = str(value or "").strip()
    return text or default


__all__ = [
    "DEFAULT_MAX_SNIPPET_WORDS",
    "MODE_NO_RAG",
    "MODE_RETRIEVAL_ONLY",
    "NO_RAG_PROMPT",
    "NO_RAG_PROMPT_KEY",
    "TOP1_LABEL",
    "build_no_rag_prompt",
    "no_rag_prompt_name",
    "overview_text",
    "summarize_top1",
]
