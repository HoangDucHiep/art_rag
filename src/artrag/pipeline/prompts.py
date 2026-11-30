"""Nạp và render prompt cho pipeline RAG (SYSTEM_DESIGN §5.8).

Mỗi prompt là một file `.txt` trong ``configs/prompts/`` gồm hai phần phân
bằng dòng ``---SYSTEM---`` và ``---USER---``. Chỉ các placeholder
``{context}`` / ``{question}`` được phép; mọi nội dung khác được giữ nguyên.

Module này **thuần**: chỉ đọc file và dựng messages. T5.5 (orchestrator) sẽ
gọi `LLMBackend.generate(messages, **gen)`, không gọi model ở đây.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from artrag.config import REPO_ROOT

#: Thư mục chứa file prompt, tương đối với gốc repo.
DEFAULT_PROMPTS_DIR = "configs/prompts"

#: Dòng phân tách hai phần system/user trong file prompt.
SYSTEM_SEPARATOR = "---SYSTEM---"
USER_SEPARATOR = "---USER---"

#: Placeholder hợp lệ (§5.8).
ALLOWED_PLACEHOLDERS: frozenset[str] = frozenset({"context", "question"})

#: Tham số sinh mặc định theo §5.8: greedy + repetition penalty.
DEFAULT_GEN: dict[str, Any] = {
    "temperature": 0,
    "max_new_tokens": 256,
    "repetition_penalty": 1.05,
}

#: Evidence giả cho CLI `--demo` (không cần model hay file index).
DEMO_CONTEXT = (
    '[IMG-01] "The Biglin Brothers Turning the Stake" — Thomas Eakins, 1873\n'
    "Nguồn: https://www.clevelandart.org/art/1927.1984\n"
    "• Thông tin: oil on canvas, Hinman B. Hurlbut Collection\n"
    "• Mô tả ảnh tự động (BLIP): two men rowing a boat on a river"
)
DEMO_QUESTION = "Ai vẽ bức tranh hai anh em chèo thuyền đua?"

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


class PromptError(Exception):
    """Lỗi khi nạp hoặc render prompt."""


@dataclass
class PromptMessages:
    """Kết quả render: messages cho LLM + tham số sinh."""

    name: str
    messages: list[dict[str, str]] = field(default_factory=list)
    gen: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_GEN))

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi trace / JSON."""
        return {
            "name": self.name,
            "messages": [dict(message) for message in self.messages],
            "gen": dict(self.gen),
        }


def _resolve_dir(prompts_dir: str | Path | None) -> Path:
    """Resolve thư mục prompt (mặc định ``configs/prompts`` trong repo)."""
    if prompts_dir is None:
        return (REPO_ROOT / DEFAULT_PROMPTS_DIR).resolve()
    target = Path(prompts_dir).expanduser()
    if not target.is_absolute():
        target = (REPO_ROOT / target).resolve()
    return target


def _prompt_path(name: str, prompts_dir: str | Path | None = None) -> Path:
    """Đường dẫn tới file prompt theo tên (chặn traversal ra khỏi thư mục)."""
    if not str(name or "").strip():
        raise PromptError("Tên prompt không được rỗng.")
    if Path(str(name)).name != str(name) or str(name) in {".", ".."}:
        raise PromptError(f"Tên prompt không hợp lệ: {name!r}.")
    return _resolve_dir(prompts_dir) / f"{name}.txt"


def available_prompts(prompts_dir: str | Path | None = None) -> list[str]:
    """Liệt kê tên file `.txt` trong thư mục prompt (đã sort)."""
    target = _resolve_dir(prompts_dir)
    if not target.is_dir():
        return []
    return sorted(path.stem for path in target.glob("*.txt") if path.is_file())


def load_prompt(name: str, prompts_dir: str | Path | None = None) -> str:
    """Đọc nội dung prompt, chuẩn hóa CRLF về LF để tách phần ổn định."""
    path = _prompt_path(name, prompts_dir)
    try:
        return path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except FileNotFoundError as exc:
        raise PromptError(f"Không tìm thấy prompt {name!r} tại {path}.") from exc


def extract_placeholders(template: str) -> list[str]:
    """Trích placeholder theo thứ tự xuất hiện, đã loại trùng (§5.8)."""
    result: list[str] = []
    for match in _PLACEHOLDER_RE.finditer(str(template or "")):
        key = match.group(1)
        if key not in result:
            result.append(key)
    return result


def _split_sections(text: str) -> tuple[str, str]:
    """Tách nội dung thành (system, user) theo hai dòng phân cách."""
    if SYSTEM_SEPARATOR not in text or USER_SEPARATOR not in text:
        raise PromptError(
            "File prompt phải có cả hai dòng '---SYSTEM---' và '---USER---'."
        )
    _, remainder = text.split(SYSTEM_SEPARATOR, 1)
    system, user = remainder.split(USER_SEPARATOR, 1)
    return system.strip("\n"), user.strip("\n")


def _safe_format(template: str, values: dict[str, str]) -> str:
    """`str.format_map` với dict an toàn: placeholder lạ trả chuỗi rỗng.

    ``{{`` / ``}}`` được `str.format_map` xử lý thành literal `{` / `}` như
    Python chuẩn, nhưng test yêu cầu giữ dạng `{{context}}` — nên ta bảo vệ
    các cặp ngoặc nhọn kép trước khi format rồi khôi phục sau.
    """
    sentinel_open = "\x00ARTRAG_LBRACE\x00"
    sentinel_close = "\x00ARTRAG_RBRACE\x00"
    protected = template.replace("{{", sentinel_open).replace("}}", sentinel_close)
    formatted = protected.format_map(defaultdict(str, values))
    return formatted.replace(sentinel_open, "{{").replace(sentinel_close, "}}")


def validate_prompt(name: str, prompts_dir: str | Path | None = None) -> list[str]:
    """Trả về danh sách lỗi của prompt; `[]` nếu hợp lệ."""
    try:
        text = load_prompt(name, prompts_dir)
    except (PromptError, OSError) as exc:
        return [f"{name}: {exc}"]
    system, user = "", ""
    try:
        system, user = _split_sections(text)
    except PromptError as exc:
        return [f"{name}: {exc}"]
    errors: list[str] = []
    if not system.strip():
        errors.append(f"{name}: phần SYSTEM rỗng.")
    if not user.strip():
        errors.append(f"{name}: phần USER rỗng.")
    for placeholder in extract_placeholders(text):
        if placeholder not in ALLOWED_PLACEHOLDERS:
            errors.append(f"{name}: placeholder không hợp lệ '{{{placeholder}}}'.")
    return errors


def render_prompt(
    name: str,
    context: str = "",
    question: str = "",
    prompts_dir: str | Path | None = None,
) -> PromptMessages:
    """Render prompt thành cặp messages system/user kèm tham số sinh."""
    text = load_prompt(name, prompts_dir)
    system, user = _split_sections(text)
    values = {
        "context": str(context or ""),
        "question": str(question or ""),
    }
    return PromptMessages(
        name=str(name),
        messages=[
            {"role": "system", "content": _safe_format(system, values)},
            {"role": "user", "content": _safe_format(user, values)},
        ],
        gen=dict(DEFAULT_GEN),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Bộ tham số cho ``python -m artrag.pipeline.prompts``."""
    parser = argparse.ArgumentParser(
        prog="python -m artrag.pipeline.prompts",
        description="Nạp/render prompt RAG (SYSTEM_DESIGN §5.8).",
    )
    parser.add_argument("--name", default="grounded_vi_v1", help="tên prompt")
    parser.add_argument("--list", action="store_true", help="liệt kê tên prompt")
    parser.add_argument("--demo", action="store_true", help="in messages với evidence giả")
    parser.add_argument("--question", default=None, help="câu hỏi (mặc định: câu demo)")
    parser.add_argument("--context", default=None, help="evidence (mặc định: evidence giả)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI của prompts."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001 - bỏ qua stdout đặc biệt
            pass
    args = build_arg_parser().parse_args(argv)

    if args.list:
        for name in available_prompts():
            print(name)
        return 0

    errors = validate_prompt(args.name)
    if errors:
        for error in errors:
            print(f"LỖI: {error}", file=sys.stderr)
        return 1

    context = DEMO_CONTEXT if args.context is None else args.context
    question = DEMO_QUESTION if args.question is None else args.question
    rendered = render_prompt(args.name, context=context, question=question)
    for message in rendered.messages:
        print(f"=== {message['role'].upper()} ===")
        print(message["content"])
        print()
    if args.demo:
        print(f"Prompt: {rendered.name} · gen={rendered.gen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
