"""Đo độ bám bằng chứng (groundedness) của câu trả lời bằng NLI (T6.5, §8.2).

Với mỗi câu trong câu trả lời có ít nhất một citation ``[IMG-xx]`` hợp lệ
(tồn tại trong ``evidence``), ghép văn bản bằng chứng của các mục được trích
làm ``premise``, bỏ thẻ citation khỏi câu làm ``hypothesis``, rồi gọi hàm NLI
để lấy ``P(entailment)``. Câu được tính là grounded khi ``P(entailment) > threshold``.

Các hàm thuần (`evidence_text`, `split_answer_sentences`, `score_groundedness`)
test được mà không cần GPU hay model; `make_nli_fn` nạp model ``nli`` lười qua
``ModelRegistry`` và cache theo ``(premise, hypothesis)``.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from artrag.config import Config, load_config
from artrag.models.inference import nli_probs
from artrag.pipeline.citations import (
    CITATION_RE,
    attach_trailing_citations,
    normalize_label,
    parse_citations,
)
from artrag.registry import ModelRegistry, create_registry
from artrag.utils.text import split_sentences

DEFAULT_THRESHOLD = 0.5
DEFAULT_MAX_WORDS = 300
DEFAULT_NLI_MODEL = "nli"

_DEMO_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "entail",
        (
            "Title: Water Lilies. Artist: Claude Monet. Date: 1906. "
            "The painting depicts a calm pond covered with floating water lilies."
        ),
        "Bức tranh Hoa súng được Claude Monet vẽ vào năm 1906.",
    ),
    (
        "contradict",
        (
            "Title: The Starry Night. Artist: Vincent van Gogh. Date: 1889. "
            "The canvas shows a swirling night sky above a quiet village."
        ),
        "Bức tranh này do Pablo Picasso sáng tác vào thế kỷ 21.",
    ),
    (
        "neutral",
        (
            "Title: Portrait of a Lady. Artist: Frans Hals. Date: 1635. "
            "The portrait shows a woman in a black dress with a wide white lace collar."
        ),
        "Bức tranh hiện đang được trưng bày tại bảo tàng Louvre ở Paris.",
    ),
)


# ---------------------------------------------------------------------------
# Hàm thuần
# ---------------------------------------------------------------------------


def _truncate_words(text: str, max_words: int) -> str:
    """Cắt văn bản còn tối đa ``max_words`` từ, chuẩn hóa khoảng trắng."""
    limit = max(0, int(max_words))
    if limit == 0 or not text:
        return ""
    return " ".join(text.split()[:limit])


def _strip_citations(sentence: str) -> str:
    """Xóa các thẻ citation ``[IMG-xx]`` khỏi câu và dọn khoảng trắng thừa."""
    cleaned = CITATION_RE.sub("", str(sentence or ""))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?…])", r"\1", cleaned)
    return cleaned.strip()


def evidence_text(evidence_item: dict[str, Any], max_words: int = DEFAULT_MAX_WORDS) -> str:
    """Tạo văn bản premise cho một mục evidence: metadata + snippets + caption + VQA."""
    if not isinstance(evidence_item, Mapping):
        return ""

    parts: list[str] = []

    meta_fields = (
        ("Title", evidence_item.get("title")),
        ("Artist", evidence_item.get("artist")),
        ("Date", evidence_item.get("date")),
    )
    meta_parts = [f"{name}: {str(val).strip()}" for name, val in meta_fields if str(val or "").strip()]
    if meta_parts:
        parts.append(". ".join(meta_parts) + ".")

    for snippet in evidence_item.get("snippets") or []:
        if isinstance(snippet, Mapping):
            text = str(snippet.get("text") or "").strip()
        else:
            text = str(snippet or "").strip()
        if text:
            parts.append(text)

    caption = str(evidence_item.get("caption") or "").strip()
    if caption:
        parts.append(f"Image caption: {caption}.")

    for qa in evidence_item.get("vqa") or []:
        if not isinstance(qa, Mapping):
            continue
        question = str(qa.get("q") or "").strip()
        answer = str(qa.get("a") or "").strip()
        if question and answer:
            parts.append(f"Q: {question} A: {answer}.")
        elif answer:
            parts.append(answer)

    return _truncate_words(" ".join(parts), max_words)


def split_answer_sentences(answer: str) -> list[str]:
    """Tách câu; citation đứng sau dấu chấm (``"... vẽ. [IMG-01]"``) được gộp vào câu trước."""
    cleaned = str(answer or "").strip()
    if not cleaned:
        return []
    return attach_trailing_citations(split_sentences(cleaned))


def _index_evidence(evidence: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Ánh xạ nhãn chuẩn hóa (``IMG-01``…) sang dict bằng chứng tương ứng."""
    by_label: dict[str, dict[str, Any]] = {}
    for item in evidence or ():
        if not isinstance(item, Mapping):
            continue
        raw_label = str(item.get("label") or "").strip()
        norm = normalize_label(raw_label)
        payload = dict(item)
        if norm:
            by_label.setdefault(norm, payload)
        if raw_label:
            by_label.setdefault(raw_label.upper(), payload)
    return by_label


def score_groundedness(
    answer: str,
    evidence: list[dict[str, Any]],
    nli_fn: Callable[[str, str], float],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Tính điểm groundedness mức câu dựa trên NLI cho câu có citation hợp lệ.

    - Câu không có citation hợp lệ nào (hoặc chỉ có citation không nằm trong
      ``evidence``) được đếm vào ``n_uncited_sentences`` và loại khỏi phép tính.
    - Nếu câu trả lời rỗng hoặc không có câu nào trích bằng chứng hợp lệ thì
      ``groundedness`` trả về ``None``.
    - Câu được coi là grounded khi ``P(entailment) > threshold``.
    """
    sentences = split_answer_sentences(answer)
    if not sentences:
        return {
            "groundedness": None,
            "n_cited_sentences": 0,
            "n_grounded": 0,
            "n_uncited_sentences": 0,
            "sentences": [],
        }

    evidence_by_label = _index_evidence(evidence)
    cutoff = float(threshold)
    scored_sentences: list[dict[str, Any]] = []
    n_uncited = 0

    for sentence in sentences:
        valid_citations: list[str] = []
        seen: set[str] = set()
        for label in parse_citations(sentence):
            if label in evidence_by_label and label not in seen:
                seen.add(label)
                valid_citations.append(label)

        if not valid_citations:
            n_uncited += 1
            continue

        premises = [
            text
            for label in valid_citations
            if (text := evidence_text(evidence_by_label[label]))
        ]
        premise = "\n".join(premises)
        hypothesis = _strip_citations(sentence)
        p_entail = float(nli_fn(premise, hypothesis))
        grounded = p_entail > cutoff

        scored_sentences.append(
            {
                "text": hypothesis,
                "citations": valid_citations,
                "p_entail": p_entail,
                "grounded": grounded,
            }
        )

    n_cited = len(scored_sentences)
    n_grounded = sum(1 for item in scored_sentences if item["grounded"])
    groundedness = (n_grounded / n_cited) if n_cited > 0 else None

    return {
        "groundedness": groundedness,
        "n_cited_sentences": n_cited,
        "n_grounded": n_grounded,
        "n_uncited_sentences": n_uncited,
        "sentences": scored_sentences,
    }


# ---------------------------------------------------------------------------
# Kết nối model NLI qua ModelRegistry
# ---------------------------------------------------------------------------


def default_threshold(cfg: Config | None = None) -> float:
    """Đọc ngưỡng groundedness từ ``cfg['eval.groundedness.threshold']`` (mặc định 0.5)."""
    active_cfg = cfg if cfg is not None else load_config()
    raw = active_cfg.get("eval.groundedness.threshold", None)
    return float(raw) if raw is not None else DEFAULT_THRESHOLD


def _load_nli_handle(
    cfg: Config | None = None,
    registry: ModelRegistry | None = None,
) -> Any:
    """Nạp handle model ``nli`` qua ``ModelRegistry``."""
    from artrag.models import loaders  # noqa: PLC0415,F401

    active_cfg = cfg
    if registry is None:
        if active_cfg is None:
            active_cfg = load_config()
        active_registry = create_registry(active_cfg)
    else:
        active_registry = registry

    model_name = DEFAULT_NLI_MODEL
    if active_cfg is not None:
        model_name = str(
            active_cfg.get("eval.groundedness.model", DEFAULT_NLI_MODEL) or DEFAULT_NLI_MODEL
        )
    return active_registry.get(model_name)


def make_nli_fn(
    cfg: Config | None = None,
    registry: ModelRegistry | None = None,
) -> Callable[[str, str], float]:
    """Tạo hàm ``(premise, hypothesis) -> P(entailment)`` nạp lười và cache trong RAM."""
    state: dict[str, Any] = {"handle": None}

    def _get_handle() -> Any:
        if state["handle"] is None:
            state["handle"] = _load_nli_handle(cfg=cfg, registry=registry)
        return state["handle"]

    @lru_cache(maxsize=4096)
    def _entail_prob(premise: str, hypothesis: str) -> float:
        probs = nli_probs(_get_handle(), premise, hypothesis)
        return float(probs.get("entailment", 0.0))

    return _entail_prob


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Bộ tham số cho ``python -m artrag.eval.groundedness``."""
    parser = argparse.ArgumentParser(
        prog="python -m artrag.eval.groundedness",
        description="Kiểm tra groundedness bằng NLI đa ngôn ngữ (§8.2).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Chạy 3 cặp mẫu (entail / contradict / neutral) với model NLI thật.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ngưỡng P(entailment) để tính grounded (mặc định từ config hoặc 0.5).",
    )
    parser.add_argument("--profile", default=None, help="profile config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="ghi đè config a.b=c",
    )
    return parser


def _run_demo(cfg: Config, threshold: float) -> int:
    """Chạy 3 cặp EN premise vs VI hypothesis bằng model thật và in xác suất."""
    handle = _load_nli_handle(cfg=cfg)
    print(f"Model NLI: {handle.name} (device={handle.device}, threshold={threshold:.2f})\n")
    for idx, (expected, premise, hypothesis) in enumerate(_DEMO_PAIRS, start=1):
        probs = nli_probs(handle, premise, hypothesis)
        p_entail = float(probs.get("entailment", 0.0))
        p_neutral = float(probs.get("neutral", 0.0))
        p_contra = float(probs.get("contradiction", 0.0))
        grounded = p_entail > threshold
        print(f"[{idx}] Kỳ vọng: {expected}")
        print(f"    Premise (EN)   : {premise}")
        print(f"    Hypothesis (VI): {hypothesis}")
        print(
            f"    P(entailment)={p_entail:.4f}  "
            f"P(neutral)={p_neutral:.4f}  "
            f"P(contradiction)={p_contra:.4f}  "
            f"-> grounded={grounded}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI của module groundedness."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = load_config(profile=args.profile, overrides=args.overrides)
    threshold = float(args.threshold) if args.threshold is not None else default_threshold(cfg)

    if args.demo:
        return _run_demo(cfg, threshold)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
