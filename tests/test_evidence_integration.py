"""Kiểm thử tích hợp cho build_evidence và vqa_conf (vá các test gap từ verify T5.1).

Ba test dưới đây giết các mutant mà bộ test hàm thuần không bắt được:
- M4: `vqa_conf` trả conf hằng;
- M5: bỏ cache VQA (luôn gọi model);
- M6: xếp hạng evidence theo `s_fused` thay vì `s_final`.

Dùng fake model/cache nên chạy nhanh, không cần GPU hay file index thật.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import artrag.config as config_paths_module
from artrag.config import Config
from artrag.pipeline import evidence as evidence_module
from artrag.pipeline.evidence import EvidenceItem
from artrag.pipeline.rerank import RerankResult, RerankedItem


class _FakeScoresModel:
    """Fake BLIP-VQA: trả logits cố định để kiểm tra cách tính conf."""

    def generate(self, **kwargs: Any) -> Any:
        import torch

        return SimpleNamespace(
            sequences=[[30522, 1018, 102]],
            scores=(
                torch.tensor([[0.0, 2.0, 0.0]]),
                torch.tensor([[0.0, 0.0, 4.0]]),
            ),
        )


class _FakeProcessor:
    """Fake processor: trả tensor giả cho khâu tokenize ảnh/câu hỏi."""

    def __call__(self, **kwargs: Any) -> Any:
        import torch

        return SimpleNamespace(
            to=lambda _device: {
                "input_ids": torch.tensor([[1]]),
                "pixel_values": torch.zeros((1, 3, 16, 16)),
            }
        )

    def decode(self, _ids: Any, skip_special_tokens: bool = True) -> str:
        return "4"


def test_vqa_conf_uses_mean_token_probability_not_constant(monkeypatch: Any) -> None:
    """M4: conf phải là trung bình xác suất token thực, không phải hằng 0.5."""
    import torch

    from artrag.models import inference

    # Fake model/processor trả logits cố định; vqa_conf tự import torch.no_grad
    # nên không cần monkeypatch ở đây.
    handle = SimpleNamespace(
        task="blip_vqa",
        model=_FakeScoresModel(),
        processor=_FakeProcessor(),
        device="cpu",
    )
    answer, confidence = inference.vqa_conf(handle, object(), "how many people?")
    assert answer == "4"
    # softmax(0,2,0) -> ~0.88; softmax(0,0,4) -> ~0.98; trung bình ~0.93.
    assert confidence > 0.8
    assert abs(confidence - 0.5) > 0.2


class _FakeCache:
    """Cache giả lưu trong dict, đếm số lần truy cập."""

    def __init__(self, store: dict[str, Any] | None = None) -> None:
        self.store = store if store is not None else {}
        self.get_calls = 0
        self.set_calls = 0

    def get(self, key: str) -> Any:
        self.get_calls += 1
        return self.store.get(key)

    def set(self, key: str, value: Any) -> None:
        self.set_calls += 1
        self.store[key] = value

    def close(self) -> None:
        return None


def test_build_evidence_uses_vqa_cache_on_second_call(monkeypatch: Any) -> None:
    """M5: lần 2 phải lấy VQA từ cache, không gọi model."""
    cfg = Config(
        {
            "evidence": {
                "top_k": 1,
                "vqa": True,
                "vqa_model": "blip_vqa",
                "vqa_questions_path": "configs/vqa_questions.yaml",
                "vqa_max_questions": 1,
                "max_snippets": 0,
            }
        }
    )
    store: dict[str, Any] = {}
    monkeypatch.setattr(evidence_module, "_open_vqa_cache", lambda _cfg: _FakeCache(store))
    monkeypatch.setattr(evidence_module, "_caption_lookup", lambda _cfg: {})
    monkeypatch.setattr(evidence_module, "_chunks_for_artworks", lambda _cfg, _ids: {})
    monkeypatch.setattr(
        evidence_module,
        "_artwork_meta",
        lambda _cfg, _ids: {
            "cma-1": {"image_path": "images/fake.jpg", "title": "T", "artist": "A"}
        },
    )
    monkeypatch.setattr(
        evidence_module,
        "load_vqa_prompts",
        lambda _cfg: ({}, {"VISUAL": ["how many people?"]}),
    )
    # Fake registry: nạp handle giả, vqa_conf giả ghi nhận số lần gọi inference.
    calls: list[str] = []
    import artrag.registry as registry_module

    class _Registry:
        def get(self, _name: str) -> Any:
            calls.append("load")
            return object()

    monkeypatch.setattr(registry_module, "create_registry", lambda _cfg: _Registry())

    import artrag.models.inference as inference_module

    def fake_vqa_conf(_handle: Any, _image: Any, _question: str) -> tuple[str, float]:
        calls.append("infer")
        return "4", 0.8

    monkeypatch.setattr(inference_module, "vqa_conf", fake_vqa_conf)

    # Fake registry: nạp handle giả, vqa_conf giả ghi nhận số lần gọi inference.
    import tempfile

    temp_dir = tempfile.TemporaryDirectory()
    monkeypatch.setattr(
        evidence_module,
        "config_paths",
        lambda _cfg: SimpleNamespace(
            data_dir=Path(temp_dir.name),
            cache=Path(temp_dir.name) / "cache",
            kb=Path(temp_dir.name) / "kb",
        ),
    )
    # Tạo ảnh JPEG thật trong thư mục tạm để with Image.open(...) chạy được.
    image_file = Path(temp_dir.name) / "images" / "fake.jpg"
    image_file.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image as PilImage

    PilImage.new("RGB", (1, 1)).save(image_file, format="JPEG")

    item = SimpleNamespace(
        artwork_id="cma-1",
        s_fused=0.5,
        s_text_raw=0.4,
        s_clip_raw=0.6,
        title="T",
        artist="A",
    )
    first = evidence_module.build_evidence(cfg, "q", qtype="VISUAL", items=[item])
    second = evidence_module.build_evidence(cfg, "q", qtype="VISUAL", items=[item])
    assert first.trace["vqa"]["model_calls"] == 1
    assert second.trace["vqa"]["cache_hits"] == 1
    assert second.trace["vqa"]["model_calls"] == 0
    assert calls.count("infer") == 1


def test_build_evidence_orders_by_s_final_not_s_fused(monkeypatch: Any) -> None:
    """M6: nhãn IMG-01..K phải theo s_final (sau rerank), không phải s_fused."""
    cfg = Config(
        {
            "evidence": {
                "top_k": 3,
                "vqa": False,
                "max_snippets": 0,
                "vqa_questions_path": "configs/vqa_questions.yaml",
            }
        }
    )
    monkeypatch.setattr(evidence_module, "_caption_lookup", lambda _cfg: {})
    monkeypatch.setattr(evidence_module, "_chunks_for_artworks", lambda _cfg, _ids: {})
    monkeypatch.setattr(evidence_module, "_artwork_meta", lambda _cfg, _ids: {})
    monkeypatch.setattr(evidence_module, "_chunk_scores_from_embeddings", lambda *_a, **_k: {})

    # retriever trả A, B, C theo s_fused giảm dần; rerank đảo C lên đầu.
    items = [
        SimpleNamespace(artwork_id=aid, s_fused=score, s_text_raw=0.4)
        for aid, score in (("cma-A", 0.9), ("cma-B", 0.8), ("cma-C", 0.7))
    ]
    reranked = RerankResult(
        items=[
            RerankedItem(artwork_id="cma-C", s_fused=0.7, s_final=0.95, rank=1),
            RerankedItem(artwork_id="cma-A", s_fused=0.9, s_final=0.6, rank=2),
            RerankedItem(artwork_id="cma-B", s_fused=0.8, s_final=0.5, rank=3),
        ],
        skipped=False,
    )
    result = evidence_module.build_evidence(cfg, "q", qtype="ARTIST", items=items, reranked=reranked)
    assert [item.artwork_id for item in result.items] == ["cma-C", "cma-A", "cma-B"]
    assert [item.label for item in result.items] == ["IMG-01", "IMG-02", "IMG-03"]


def test_caption_lookup_filters_by_model_and_params(monkeypatch: Any) -> None:
    """§6.4: đổi params_hash thì caption cũ không được dùng."""
    import pandas as pd

    from artrag.config import paths as config_paths

    cfg = Config({"index": {"caption_model": "blip_cap"}})
    cache_dir = config_paths(cfg).cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [
            {
                "artwork_id": "cma-1",
                "caption": "old params caption",
                "model": "blip_cap",
                "params_hash": "stale-hash",
            }
        ]
    )
    target = cache_dir / "captions-stale-test.parquet"
    try:
        frame.to_parquet(target, index=False)
        assert evidence_module._caption_lookup(cfg).get("cma-1") is None
    finally:
        target.unlink(missing_ok=True)


def test_format_evidence_table_marks_low_conf(monkeypatch: Any) -> None:
    """conf < vqa_low_conf phải có nhãn '(không chắc chắn)' (§5.6)."""
    item = EvidenceItem(
        label="IMG-01",
        artwork_id="cma-1",
        title="T",
        artist="A",
        date="1873",
        vqa=[{"q": "q?", "a": "a", "conf": 0.17}],
    )
    table = evidence_module.format_evidence_table([item])
    assert "(không chắc chắn)" in table
