"""T9.2 - Luật R6 CONTRADICTION: bắt câu trả lời mâu thuẫn với bằng chứng được trích.

Sau khi sinh và hậu kiểm citation, mỗi câu có citation hợp lệ được so với bằng
chứng mà nó trích bằng model NLI (``premise`` = bằng chứng, ``hypothesis`` =
câu đã bỏ thẻ ``[IMG-xx]``). Nếu ``P(contradiction) >= tau`` thì câu bị coi là
mâu thuẫn: chế độ ``drop`` bỏ câu đó; nếu mọi câu có trích đều mâu thuẫn thì
từ chối với lý do ``CONTRADICTION``; chế độ ``flag`` chỉ ghi vào trace.

Các hàm thuần (`check_contradictions`) test được không cần model; `make_contra_fn`
nạp model ``nli`` lười qua ``ModelRegistry``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from artrag.eval.groundedness import (
    _index_evidence,
    _strip_citations,
    evidence_text,
    split_answer_sentences,
)
from artrag.pipeline.citations import parse_citations

REASON_CONTRADICTION = "CONTRADICTION"
DEFAULT_TAU = 0.8


@dataclass
class ContradictionResult:
    text: str
    flagged: list[dict[str, Any]] = field(default_factory=list)
    n_checked: int = 0
    abstained: bool = False
    reason: str = ""

    def to_trace(self) -> dict[str, Any]:
        return {
            "n_checked": self.n_checked,
            "n_flagged": len(self.flagged),
            "flagged": self.flagged,
            "abstained": self.abstained,
        }


def check_contradictions(
    answer: str,
    evidence: Sequence[Mapping[str, Any]],
    contra_fn: Callable[[str, str], float],
    tau: float = DEFAULT_TAU,
    mode: str = "drop",
) -> ContradictionResult:
    """Kiểm tra từng câu có citation hợp lệ; ``contra_fn(premise, hyp) -> P(contradiction)``."""
    sentences = split_answer_sentences(answer)
    by_label = _index_evidence(list(evidence))
    kept: list[str] = []
    flagged: list[dict[str, Any]] = []
    n_checked = 0
    n_cited_kept = 0
    for sentence in sentences:
        labels = [lb for lb in dict.fromkeys(parse_citations(sentence)) if lb in by_label]
        if not labels:
            kept.append(sentence)
            continue
        n_checked += 1
        premise = "\n".join(t for lb in labels if (t := evidence_text(by_label[lb])))
        p = float(contra_fn(premise, _strip_citations(sentence)))
        if p >= tau:
            flagged.append({"text": _strip_citations(sentence), "citations": labels, "p_contradiction": round(p, 4)})
            if mode != "drop":
                kept.append(sentence)
        else:
            kept.append(sentence)
            n_cited_kept += 1
    if mode == "drop" and flagged and n_cited_kept == 0:
        return ContradictionResult(text="", flagged=flagged, n_checked=n_checked, abstained=True, reason=REASON_CONTRADICTION)
    text = " ".join(kept).strip() if (mode == "drop" and flagged) else str(answer)
    return ContradictionResult(text=text, flagged=flagged, n_checked=n_checked)


def make_contra_fn(cfg: Any) -> Callable[[str, str], float]:
    """Hàm ``(premise, hypothesis) -> P(contradiction)`` dùng model ``nli`` qua registry."""
    from artrag.models import loaders  # noqa: PLC0415,F401
    from artrag.models.inference import nli_probs  # noqa: PLC0415
    from artrag.registry import create_registry  # noqa: PLC0415

    state: dict[str, Any] = {}

    @lru_cache(maxsize=2048)
    def _p(premise: str, hypothesis: str) -> float:
        if "h" not in state:
            state["h"] = create_registry(cfg).get("nli")
        return float(nli_probs(state["h"], premise, hypothesis).get("contradiction", 0.0))

    return _p
