# -*- coding: utf-8 -*-
"""Hàm thuần dựng nội dung hiển thị cho giao diện (SYSTEM_DESIGN §7.1).

Không import gradio hay model ở mức module: mọi hàm nhận dict của
`RAGResponse.to_dict()` (hoặc list evidence dạng dict) nên test được không cần
GPU. Lớp `gradio_app` chỉ ghép các hàm này vào component.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from artrag.pipeline.citations import CITATION_RE, normalize_label

#: Mã lý do từ chối (abstain.py, citations.py, rag.py) → nhãn tiếng Việt.
REASON_LABELS_VI: dict[str, str] = {
    "LOW_SCORE": "bằng chứng truy xuất có điểm quá thấp",
    "AMBIGUOUS": "có nhiều tác phẩm gần giống nhau, chưa đủ chắc chắn",
    "MISSING_FIELD": "kho dữ liệu không có thông tin được hỏi",
    "LLM_DECLINED": "mô hình ngôn ngữ cho rằng bằng chứng không đủ để trả lời",
    "NO_VALID_CITATION": "câu trả lời không có citation hợp lệ",
    "ERROR": "hệ thống gặp lỗi khi xử lý",
    "DISABLED": "cổng từ chối đã tắt",
}

#: Bảng màu badge (xoay vòng theo thứ tự nhãn).
BADGE_COLORS: tuple[str, ...] = (
    "#2563eb",
    "#16a34a",
    "#d97706",
    "#9333ea",
    "#db2777",
)

_SNIPPET_MAX_CHARS = 160


def _text(value: Any, default: str = "") -> str:
    """Chuỗi hiển thị; ``None``/NaN (giá trị trống từ parquet) → ``default``."""
    if value is None or (isinstance(value, float) and value != value):
        return default
    text = str(value).strip()
    return default if not text or text.lower() == "nan" else text


def _label_index(label: str) -> int:
    match = re.search(r"(\d+)$", label)
    return int(match.group(1)) - 1 if match else len(BADGE_COLORS) - 1


def badge_color(label: str) -> str:
    """Màu cố định theo nhãn (``IMG-01`` luôn cùng màu)."""
    return BADGE_COLORS[_label_index(label) % len(BADGE_COLORS)]


def _evidence_labels(evidence: Sequence[Mapping[str, Any]]) -> set[str]:
    return {normalize_label(item.get("label")) for item in evidence or [] if item.get("label")}


def render_answer_html(answer: str, evidence: Sequence[Mapping[str, Any]]) -> str:
    """Biến câu trả lời thành HTML, citation hợp lệ thành badge có link.

    Văn bản được escape trước; nhãn không có trong evidence giữ nguyên dạng chữ.
    """
    text = str(answer or "")
    valid = _evidence_labels(evidence)
    parts: list[str] = []
    pos = 0
    for match in CITATION_RE.finditer(text):
        parts.append(html.escape(text[pos : match.start()]))
        label = normalize_label(match.group(1))
        raw = html.escape(match.group(0))
        if label and label in valid:
            parts.append(
                f'<span class="cite" title="Xem {label} trong gallery và bảng bằng chứng" '
                f'style="background:{badge_color(label)};color:#fff;'
                "padding:1px 6px;border-radius:8px;font-size:0.85em;"
                f'white-space:nowrap">[{label}]</span>'
            )
        else:
            parts.append(raw)
        pos = match.end()
    parts.append(html.escape(text[pos:]))
    body = "".join(parts).replace("\n", "<br>")
    return f'<div class="answer" style="line-height:1.6">{body}</div>'


def reason_text(reason: str | None) -> str:
    """Lý do từ chối dạng tiếng Việt (mã lạ trả về nguyên mã)."""
    code = str(reason or "").strip()
    if not code:
        return "không rõ lý do"
    return REASON_LABELS_VI.get(code, code)


def status_badge(response: Mapping[str, Any]) -> str:
    """Dòng trạng thái: có dẫn chứng hay từ chối kèm lý do."""
    if response.get("abstained"):
        text = f"⛔ Từ chối — {reason_text(response.get('abstain_reason'))}"
        detail = str(response.get("detail") or "").strip()
        return f"{text} ({detail})" if detail else text
    n = len(response.get("citations") or [])
    return f"✅ Có dẫn chứng ({n} citation)"


def _final_score(item: Mapping[str, Any]) -> float | None:
    scores = item.get("scores") or {}
    for key in ("final", "fused", "itm", "clip_raw", "text_raw"):
        if scores.get(key) is not None:
            return float(scores[key])
    return None


def _fmt_score(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def gallery_items(
    evidence: Sequence[Mapping[str, Any]],
    kb_image_resolver: Callable[[Mapping[str, Any]], str | None] | None = None,
    citations: Sequence[str] | None = None,
) -> list[tuple[str, str]]:
    """Danh sách ``(đường dẫn ảnh, chú thích)``; ảnh không tìm thấy bị bỏ qua.

    Mục được citation trong câu trả lời có dấu ``★`` đầu chú thích.
    """
    cited = {normalize_label(c) for c in citations or []}
    result: list[tuple[str, str]] = []
    for item in evidence or []:
        path = kb_image_resolver(item) if kb_image_resolver else item.get("image_path")
        if not path:
            continue
        label = str(item.get("label") or "")
        mark = "★ " if normalize_label(label) in cited else ""
        caption = (
            f"{mark}[{label}] {_text(item.get('title'), '?')} — "
            f"{_text(item.get('artist'), '?')} ({_fmt_score(_final_score(item))})"
        )
        result.append((str(path), caption))
    return result


def make_image_resolver(images_dir: str | Path) -> Callable[[Mapping[str, Any]], str | None]:
    """Resolver ảnh: ưu tiên `image_path` của evidence, sau đó `images/{id}.jpg`."""
    root = Path(images_dir)

    def resolve(item: Mapping[str, Any]) -> str | None:
        raw = str(item.get("image_path") or "")
        if raw and Path(raw).is_file():
            return raw
        candidate = root / f"{item.get('artwork_id', '')}.jpg"
        return str(candidate) if candidate.is_file() else None

    return resolve


def _trim(text: str, limit: int = _SNIPPET_MAX_CHARS) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


EVIDENCE_HEADERS = [
    "Nhãn", "Mã", "Tiêu đề", "Họa sĩ", "Điểm", "Caption", "VQA", "Đoạn trích", "Nguồn",
]


def evidence_rows(evidence: Sequence[Mapping[str, Any]]) -> list[list[Any]]:
    """Hàng cho `gr.Dataframe` (khớp `EVIDENCE_HEADERS`)."""
    rows: list[list[Any]] = []
    for item in evidence or []:
        vqa = "; ".join(
            f"{qa.get('q', '')} → {qa.get('a', '')}" for qa in item.get("vqa") or []
        )
        snippets = " | ".join(
            _trim(s.get("text", ""), 120) for s in item.get("snippets") or []
        )
        rows.append(
            [
                item.get("label", ""),
                item.get("artwork_id", ""),
                _text(item.get("title")),
                _text(item.get("artist")),
                _fmt_score(_final_score(item)),
                item.get("caption") or "",
                _trim(vqa),
                _trim(snippets),
                item.get("source_url", ""),
            ]
        )
    return rows


TRACE_HEADERS = ["Bước", "ms", "Trạng thái", "Thông tin"]


def trace_step_rows(trace: Mapping[str, Any]) -> list[list[Any]]:
    """Hàng bảng thời gian theo bước; dòng cuối là tổng."""
    rows: list[list[Any]] = []
    for step in (trace or {}).get("steps") or []:
        info = step.get("info") or {}
        info_text = (
            ", ".join(f"{k}={v}" for k, v in info.items())
            if isinstance(info, Mapping)
            else str(info)
        )
        rows.append(
            [step.get("name", ""), step.get("ms", 0), step.get("status", ""), _trim(info_text, 100)]
        )
    if trace and trace.get("total_ms") is not None:
        rows.append(["TỔNG", trace.get("total_ms"), "", ""])
    return rows


def history_label(question: str, response: Mapping[str, Any]) -> str:
    """Nhãn một dòng cho danh sách lịch sử phiên."""
    q = " ".join(str(question or "").split()) or "(chỉ ảnh)"
    q = q if len(q) <= 60 else q[:59] + "…"
    icon = "⛔" if response.get("abstained") else "✅"
    return f"{icon} {q}"


def build_overrides(
    k: int,
    n: int,
    weight_preset: str,
    backend: str | None,
    use_vqa: bool,
    use_gate: bool,
    presets: Mapping[str, Sequence[float]],
) -> tuple[int, dict[str, Any]]:
    """Đổi giá trị điều khiển UI thành ``(top_k, overrides)`` theo khoá config thật."""
    overrides: dict[str, Any] = {
        "retrieval": {"top_n": int(n)},
        "evidence": {"vqa": bool(use_vqa)},
        "abstain": {"enabled": bool(use_gate)},
    }
    weights = presets.get(weight_preset)
    if weights is not None:
        overrides["rerank"] = {"w_clip": float(weights[0]), "w_blip": float(weights[1])}
    if backend:
        overrides["llm"] = {"backend": str(backend)}
    return max(1, min(5, int(k))), overrides
