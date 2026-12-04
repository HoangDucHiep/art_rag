"""Interface suy luận thống nhất cho các model (T2.2).

Mỗi hàm nhận một `ModelHandle` (từ `artrag.registry`) và **dispatch theo
`handle.task`**. Nhờ vậy pipeline ở T3–T5 không cần biết model cụ thể nào
đang được nạp, và cùng một hàm phục vụ được cả `clip` lẫn `sbert` khi tác vụ
trùng nhau (embed text).

Các hàm ở đây là wrapper mỏng quanh model — không chứa logic nghiệp vụ.
"""

from __future__ import annotations

from typing import Any

from artrag.errors import ModelLoadError
from artrag.registry import ModelHandle


def _unsupported(handle: ModelHandle, func: str) -> ModelLoadError:
    return ModelLoadError(
        f"{func}() không hỗ trợ task {handle.task!r} (model {handle.name!r}).",
        hint="kiểm tra task của model trong configs/models.yaml",
    )


def _require(handle: ModelHandle, func: str, *tasks: str) -> None:
    if handle.task not in tasks:
        raise _unsupported(handle, func)


def _as_numpy(array: Any) -> Any:
    """Chuyển tensor sang numpy (float32) để FAISS dùng được."""
    if hasattr(array, "detach"):
        return array.detach().cpu().float().numpy()
    return array


def _l2_normalize(vector: Any) -> Any:
    """Chuẩn hoá L2 một vector numpy."""
    norm = float((vector**2).sum() ** 0.5) or 1.0
    return vector / norm


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def embed_image(handle: ModelHandle, image: Any) -> Any:
    """Vector ảnh (CLIP). Kết quả đã L2-normalize."""
    _require(handle, "embed_image", "clip")
    import torch  # noqa: PLC0415

    with torch.no_grad():
        inputs = handle.processor(images=image, return_tensors="pt").to(handle.device)
        features = handle.model.get_image_features(**inputs)
    return _l2_normalize(_as_numpy(features)[0])


def embed_text(handle: ModelHandle, text: str) -> Any:
    """Vector văn bản. CLIP dùng template (§5.2), sbert dùng tokenizer gốc."""
    _require(handle, "embed_text", "clip", "sbert")
    import torch  # noqa: PLC0415

    with torch.no_grad():
        if handle.task == "clip":
            inputs = handle.processor(
                text=[text], return_tensors="pt", padding=True, truncation=True
            ).to(handle.device)
            features = handle.model.get_text_features(**inputs)
            return _l2_normalize(_as_numpy(features)[0])

        # sbert: SentenceTransformer.encode đã trả về numpy float32.
        vector = handle.model.encode(
            [text], convert_to_numpy=True, normalize_embeddings=True
        )
        return _as_numpy(vector)[0]


def embed_texts(handle: ModelHandle, texts: list[str]) -> Any:
    """Vector văn bản cho **nhiều** chuỗi cùng lúc (ma trận numpy float32).

    Dùng khi dựng index hàng loạt: encode từng chuỗi một rất chậm (BGE-M3 mất
    ~3 s/chunk trên CPU), còn gọi theo batch giảm thời gian xuống còn vài
    giây cho hàng nghìn chuỗi.

    - CLIP: dùng chung template với `embed_text` để kết quả nhất quán.
    - sbert: `SentenceTransformer.encode` với `batch_size` mặc định của model.
    """
    _require(handle, "embed_texts", "clip", "sbert")
    import torch  # noqa: PLC0415

    items = [str(item) for item in texts]
    if not items:
        import numpy as np  # noqa: PLC0415

        return np.zeros((0, 0), dtype=np.float32)

    with torch.no_grad():
        if handle.task == "clip":
            inputs = handle.processor(
                text=items, return_tensors="pt", padding=True, truncation=True
            ).to(handle.device)
            features = handle.model.get_text_features(**inputs)
            return _l2_normalize_rows(_as_numpy(features))

        # sbert: SentenceTransformer.encode đã trả về numpy float32.
        matrix = handle.model.encode(
            items, convert_to_numpy=True, normalize_embeddings=True
        )
        return _as_numpy(matrix)


def _l2_normalize_rows(matrix: Any) -> Any:
    """Chuẩn hoá L2 từng hàng của một ma trận numpy."""
    import numpy as np  # noqa: PLC0415

    array = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return array / norms


# ---------------------------------------------------------------------------
# BLIP
# ---------------------------------------------------------------------------


def itm_score(handle: ModelHandle, image: Any, text: str) -> float:
    """Điểm khớp nội dung ảnh–text của BLIP-ITM.

    `BlipForImageTextRetrieval` với `use_itm_head=True` trả về `itm_score` là
    logits 2 lớp (không phải không phải) -> lấy softmax rồi chọn lớp 1.
    """
    _require(handle, "itm_score", "blip_itm")
    import torch  # noqa: PLC0415

    with torch.no_grad():
        inputs = handle.processor(
            images=image, text=text, return_tensors="pt", truncation=True
        ).to(handle.device)
        outputs = handle.model(**inputs, use_itm_head=True)
        scores = outputs.itm_score
        if scores.dim() == 1:
            scores = scores.unsqueeze(0)
        probs = torch.softmax(scores.float(), dim=-1)
    return float(probs[0, 1])


def itm_scores(handle: ModelHandle, images: list[Any], text: str) -> list[float]:
    """Điểm ITM cho nhiều ảnh với **cùng một** văn bản (batch).

    §5.4 yêu cầu chạy theo batch 8. Ở đây mọi ảnh dùng chung `text` (cùng
    `clip_text`) nên chỉ cần nhân bản văn bản theo số ảnh.

    - Trả về danh sách điểm cùng thứ tự với `images`.
    - Nếu `images` rỗng -> trả `[]`.
    """
    _require(handle, "itm_score", "blip_itm")
    import torch  # noqa: PLC0415

    if not images:
        return []

    with torch.no_grad():
        inputs = handle.processor(
            images=list(images),
            text=[str(text)] * len(images),
            return_tensors="pt",
            truncation=True,
        ).to(handle.device)
        outputs = handle.model(**inputs, use_itm_head=True)
        scores = outputs.itm_score
        if scores.dim() == 1:
            scores = scores.unsqueeze(0)
        probs = torch.softmax(scores.float(), dim=-1)
    return [float(value) for value in probs[:, 1]]


def caption(handle: ModelHandle, image: Any, **gen: Any) -> str:
    """Sinh caption cho ảnh bằng BLIP."""
    _require(handle, "caption", "blip_cap")
    import torch  # noqa: PLC0415

    defaults: dict[str, Any] = {"max_new_tokens": 30, "num_beams": 3}
    defaults.update(gen)
    with torch.no_grad():
        inputs = handle.processor(images=image, return_tensors="pt").to(handle.device)
        output = handle.model.generate(**inputs, **defaults)
    return handle.processor.decode(output[0], skip_special_tokens=True).strip()


def vqa(handle: ModelHandle, image: Any, question: str, **gen: Any) -> str:
    """Trả lời câu hỏi về ảnh bằng BLIP-VQA.

    `BlipForQuestionAnswering.generate` bắt buộc có `input_ids` (câu hỏi đã
    tokenize) nên ta gọi `generate` với `input_ids` + `pixel_values` tường minh.

    `max_new_tokens` được đặt tường minh, nếu không transformers sẽ cảnh báo và
    dùng mặc định `max_length=20` (không ổn định giữa các phiên bản).
    """
    _require(handle, "vqa", "blip_vqa")
    import torch  # noqa: PLC0415

    defaults: dict[str, Any] = {"max_new_tokens": 20}
    defaults.update(gen)
    with torch.no_grad():
        inputs = handle.processor(
            images=image, text=question, return_tensors="pt", truncation=True
        ).to(handle.device)
        output = handle.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            **defaults,
        )
    return handle.processor.decode(output[0], skip_special_tokens=True).strip()


def vqa_conf(
    handle: ModelHandle, image: Any, question: str, **gen: Any
) -> tuple[str, float]:
    """Trả lời BLIP-VQA kèm độ tin cậy trung bình của các token được sinh.

    `conf` = trung bình xác suất của token được chọn ở **mỗi bước giải mã**
    (SYSTEM_DESIGN §5.6). Khác với `vqa()`, hàm này bật
    `output_scores=True, return_dict_in_generate=True` để lấy logits của từng
    bước; không dùng `max` hay `min` vì token đầu của BLIP thường thấp hơn
    (đo thực tế: 0,28–0,37 so với 0,85–0,90 ở token cuối).

    Giữ nguyên `vqa()` để tương thích `models/smoke.py` và các test cũ.
    """
    _require(handle, "vqa", "blip_vqa")
    import torch  # noqa: PLC0415

    defaults: dict[str, Any] = {
        "max_new_tokens": 20,
        "output_scores": True,
        "return_dict_in_generate": True,
    }
    defaults.update(gen)
    with torch.no_grad():
        inputs = handle.processor(
            images=image, text=question, return_tensors="pt", truncation=True
        ).to(handle.device)
        output = handle.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            **defaults,
        )
    answer = handle.processor.decode(output.sequences[0], skip_special_tokens=True).strip()
    scores = getattr(output, "scores", ()) or ()
    if not scores:
        return answer, 0.0
    probabilities = [float(torch.softmax(step.float(), dim=-1).max()) for step in scores]
    return answer, sum(probabilities) / len(probabilities)


# ---------------------------------------------------------------------------
# Seq2seq và NLI
# ---------------------------------------------------------------------------


def translate(handle: ModelHandle, text: str, **gen: Any) -> str:
    """Dịch hoặc sinh câu trả lời bằng model seq2seq."""
    _require(handle, "translate", "seq2seq")
    import torch  # noqa: PLC0415

    defaults: dict[str, Any] = {"max_new_tokens": 128}
    defaults.update(gen)
    with torch.no_grad():
        inputs = handle.processor(
            [text], return_tensors="pt", truncation=True
        ).to(handle.device)
        output = handle.model.generate(**inputs, **defaults)
    return handle.processor.batch_decode(output, skip_special_tokens=True)[0].strip()


def nli_label(handle: ModelHandle, premise: str, hypothesis: str) -> str:
    """Nhãn NLI: 'entailment' | 'contradiction' | 'neutral'."""
    _require(handle, "nli_label", "nli")
    import torch  # noqa: PLC0415

    with torch.no_grad():
        inputs = handle.processor(
            [premise], [hypothesis], return_tensors="pt", truncation=True
        ).to(handle.device)
        logits = handle.model(**inputs).logits
    index = int(logits[0].argmax())
    id2label = getattr(handle.model.config, "id2label", {}) or {}
    label = id2label.get(index, index)
    return str(label).lower()


def nli_probs(handle: ModelHandle, premise: str, hypothesis: str) -> dict[str, float]:
    """Phân phối xác suất NLI theo nhãn chữ thường (``entailment``, ``neutral``, ``contradiction``)."""
    _require(handle, "nli_probs", "nli")
    import torch  # noqa: PLC0415

    with torch.no_grad():
        # Chỉ cắt premise (evidence ghép nhiều IMG có thể vượt 512 token);
        # hypothesis là câu đang chấm nên phải giữ nguyên.
        inputs = handle.processor(
            [premise], [hypothesis], return_tensors="pt",
            truncation="only_first", max_length=512,
        )
        if hasattr(inputs, "to"):
            inputs = inputs.to(handle.device)
        elif isinstance(inputs, dict):
            inputs = {
                key: value.to(handle.device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
        logits = handle.model(**inputs).logits
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    probs = torch.softmax(logits[0].float(), dim=-1)
    id2label = getattr(getattr(handle.model, "config", None), "id2label", {}) or {}
    result: dict[str, float] = {}
    for index, prob in enumerate(probs):
        label = id2label.get(index, id2label.get(str(index), index))
        result[str(label).lower()] = float(prob)
    return result


def cross_encoder_scores(
    handle: ModelHandle,
    query: str,
    passages: list[str],
    batch_size: int = 8,
    max_length: int = 512,
) -> list[float]:
    """Logit liên quan của từng (query, passage); cao hơn = liên quan hơn (T9.3)."""
    _require(handle, "cross_encoder_scores", "cross_encoder")
    import torch  # noqa: PLC0415

    scores: list[float] = []
    for start in range(0, len(passages), max(1, batch_size)):
        batch = passages[start : start + max(1, batch_size)]
        with torch.no_grad():
            inputs = handle.processor(
                [query] * len(batch), batch, return_tensors="pt", padding=True,
                truncation="only_second", max_length=max_length,
            )
            inputs = {k: v.to(handle.device) for k, v in inputs.items()}
            logits = handle.model(**inputs).logits.reshape(len(batch), -1)[:, 0]
        scores.extend(float(x) for x in logits.float().cpu())
    return scores


def generate_text(handle: ModelHandle, prompt: str, **gen: Any) -> str:
    """Sinh văn bản tự do bằng model causal LM (Qwen).

    Dùng `apply_chat_template` nếu model có chat template, nếu không thì dùng
    định dạng phẳng `user: ...\nassistant:`.
    """
    _require(handle, "generate_text", "causal_lm")
    import torch  # noqa: PLC0415

    defaults: dict[str, Any] = {"max_new_tokens": 32}
    defaults.update(gen)

    tokenizer = handle.processor
    text = prompt
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template:
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:  # noqa: BLE001 - template lỗi thì dùng định dạng phẳng
            text = f"user: {prompt}\nassistant:"

    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    inputs = {k: v.to(handle.device) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[-1])

    generation_kwargs: dict[str, Any] = dict(defaults)
    generation_kwargs["do_sample"] = bool(defaults.get("temperature", 0.0))
    if not generation_kwargs["do_sample"]:
        for key in ("temperature", "top_p", "top_k"):
            generation_kwargs[key] = None
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    generation_kwargs["pad_token_id"] = int(pad_id)

    with torch.no_grad():
        outputs = handle.model.generate(**inputs, **generation_kwargs)
    generated = outputs[0][prompt_len:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
