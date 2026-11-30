# -*- coding: utf-8 -*-
"""Test cho API contract của module `artrag.pipeline.prompts` (SYSTEM_DESIGN §5.8).

Các test này KHÔNG cần GPU hay model — chỉ đọc file prompt trong
`configs/prompts/` và kiểm tra hợp đồng API của module.
"""

from __future__ import annotations

import re

import pytest

from artrag.pipeline.prompts import (
    PromptMessages,
    available_prompts,
    extract_placeholders,
    load_prompt,
    main,
    render_prompt,
    validate_prompt,
)

#: Tên đủ 5 prompt phải có trong `configs/prompts/`.
EXPECTED_PROMPT_NAMES: set[str] = {
    "grounded_vi_v1",
    "grounded_vi_v2_fewshot",
    "grounded_vi_v3_structured",
    "no_rag_vi",
    "grounded_en_flan",
}

#: Câu từ chối chuẩn của hệ thống (SYSTEM_DESIGN §5.9).
DECLINE_VI = "Tôi không tìm thấy đủ bằng chứng trong kho dữ liệu để trả lời câu hỏi này."

#: Câu từ chối chuẩn của prompt tiếng Anh (dùng cho FLAN-T5).
DECLINE_EN = (
    "I could not find enough evidence in the collection to answer this question."
)

#: Ký tự tiếng Việt (dấu thanh + dấu phụ) — dùng để kiểm tra prompt tiếng Anh.
VIETNAMESE_PATTERN = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"
)


def test_available_prompts_lists_all_five_names() -> None:
    """`available_prompts()` trả về đúng 5 tên prompt, không phụ thuộc thứ tự."""
    assert set(available_prompts()) == EXPECTED_PROMPT_NAMES


def test_load_prompt_v1_contains_refusal_and_six_rules() -> None:
    """Prompt v1 chứa câu từ chối chuẩn và đủ 6 quy tắc."""
    text = load_prompt("grounded_vi_v1")
    assert DECLINE_VI in text
    assert "Quy tắc:" in text
    for number in range(1, 7):
        assert f"{number}." in text


def test_extract_placeholders_detects_context_and_question() -> None:
    """Placeholder được trích theo thứ tự xuất hiện, không lặp, không theo thứ tự alphabet."""
    assert extract_placeholders("a {context} b {question} c {context}") == [
        "context",
        "question",
    ]
    assert extract_placeholders("") == []


def test_render_prompt_v1_fills_placeholders_and_returns_messages() -> None:
    """Render v1 điền placeholder và trả về cấu trúc messages + tham số sinh."""
    result = render_prompt(
        "grounded_vi_v1", context="[IMG-01] evidence", question="Ai vẽ?"
    )
    assert isinstance(result, PromptMessages)
    assert result.messages[0]["role"] == "system"
    assert result.messages[1]["role"] == "user"
    user_content = result.messages[1]["content"]
    assert "[IMG-01] evidence" in user_content
    assert "Ai vẽ?" in user_content
    assert "{context}" not in user_content
    assert "{question}" not in user_content
    assert result.gen == {
        "temperature": 0,
        "max_new_tokens": 256,
        "repetition_penalty": 1.05,
    }


def test_render_prompt_no_rag_ignores_context() -> None:
    """Prompt no-RAG không có `{context}` nên tham số context bị bỏ qua."""
    result = render_prompt("no_rag_vi", context="IGNORED", question="Ai vẽ?")
    user_content = result.messages[1]["content"]
    assert "Ai vẽ?" in user_content
    assert "IGNORED" not in user_content


@pytest.mark.parametrize("name", sorted(EXPECTED_PROMPT_NAMES))
def test_validate_prompt_accepts_all_real_prompts(name: str) -> None:
    """Cả 5 prompt thật đều hợp lệ — không có lỗi nào được báo."""
    assert validate_prompt(name) == []


def test_validate_prompt_reports_unknown_name() -> None:
    """Tên prompt không tồn tại phải báo lỗi (list khác rỗng)."""
    errors = validate_prompt("khong_ton_tai")
    assert isinstance(errors, list)
    assert errors != []


def test_v2_contains_answer_example_and_refusal_example() -> None:
    """Prompt v2 có cả ví dụ trả lời (có citation) lẫn ví dụ từ chối."""
    text = load_prompt("grounded_vi_v2_fewshot")
    assert "[IMG-01]" in text
    assert DECLINE_VI in text


def test_v3_contains_structured_output_markers() -> None:
    """Prompt v3 bắt buộc định dạng "Trả lời:" và "Nguồn:"."""
    text = load_prompt("grounded_vi_v3_structured")
    assert "Trả lời:" in text
    assert "Nguồn:" in text


def test_english_flan_prompt_has_no_vietnamese_and_both_placeholders() -> None:
    """Prompt FLAN-T5 viết hoàn toàn bằng tiếng Anh và có cả hai placeholder."""
    text = load_prompt("grounded_en_flan")
    assert not VIETNAMESE_PATTERN.search(text)
    assert "{context}" in text
    assert "{question}" in text


def test_render_prompt_keeps_literal_braces(tmp_path) -> None:
    """Dấu ngoặc nhọn literal `{{` / `}}` được giữ nguyên sau khi render."""
    prompt_path = tmp_path / "brace_prompt.txt"
    prompt_path.write_text(
        "---SYSTEM---\nSử dụng ngoặc nhọn: {{context}}\n"
        "---USER---\n{context}\n\n{question}\n",
        encoding="utf-8",
    )
    result = render_prompt(
        "brace_prompt",
        context="EVIDENCE",
        question="QUESTION?",
        prompts_dir=tmp_path,
    )
    user_content = result.messages[1]["content"]
    system_content = result.messages[0]["content"]
    assert "{{context}}" in system_content
    assert "EVIDENCE" in user_content
    assert "{context}" not in user_content


def test_cli_list_prints_all_names_alphabetically(capsys) -> None:
    """`--list` in đúng 5 tên prompt, theo thứ tự alphabet, không tiền tố rác."""
    assert main(["--list"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == sorted(EXPECTED_PROMPT_NAMES)
    assert len(lines) == 5
    for name in EXPECTED_PROMPT_NAMES:
        assert name in lines
    # Không được thêm tiền tố/bọc ngoài (mutant in tên khác).
    for line in lines:
        assert line.strip() == line
        assert line in EXPECTED_PROMPT_NAMES


def test_cli_demo_prints_system_user_and_prompt_header(capsys) -> None:
    """`--demo` in cả hai phần SYSTEM/USER kèm dòng tiêu đề `Prompt: <tên>` và `gen=`."""
    assert main(["--name", "grounded_vi_v1", "--demo"]) == 0
    out = capsys.readouterr().out
    assert "=== SYSTEM ===" in out
    assert "=== USER ===" in out
    # Dòng tiêu đề phải chứa đúng tên prompt và tham số sinh.
    assert "Prompt: grounded_vi_v1" in out
    assert "gen=" in out


def test_cli_unknown_prompt_returns_error_code(capsys) -> None:
    """Tên prompt không tồn tại phải trả về mã lỗi 1 (không phải 0)."""
    assert main(["--name", "khong_ton_tai"]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() != ""


def test_english_flan_prompt_contains_exact_refusal_sentence() -> None:
    """Prompt FLAN-T5 phải chứa NGUYÊN VĂN câu từ chối chuẩn tiếng Anh."""
    text = load_prompt("grounded_en_flan")
    assert DECLINE_EN in text


def test_v3_sources_marker_starts_a_line() -> None:
    """Marker `Nguồn:` phải nằm ở đầu một dòng (bắt mutant đổi dòng định dạng)."""
    text = load_prompt("grounded_vi_v3_structured")
    assert re.search(r"^Nguồn:", text, re.M)
    assert re.search(r"^Trả lời:", text, re.M)


def test_v2_refusal_example_is_inside_examples_section() -> None:
    """Câu từ chối phải nằm trong phần VÍ DỤ, không chỉ ở phần quy tắc."""
    text = load_prompt("grounded_vi_v2_fewshot")
    assert "VÍ DỤ:" in text
    examples = text.split("VÍ DỤ:", 1)[1]
    assert DECLINE_VI in examples
    assert "[IMG-01]" in examples
