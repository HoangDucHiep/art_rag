# -*- coding: utf-8 -*-
"""Logic của tab "Tìm kiếm ảnh" và "Caption & VQA" (SYSTEM_DESIGN §7.2, §7.3).

`ImageTools` KHÔNG tự tạo `ModelRegistry`: nhận `registry_getter` từ
`AppService` để mọi model (CLIP, BLIP-ITM, BLIP caption/VQA, dịch) dùng chung
một registry. Vì `search_clip`/`rerank_items` trong pipeline tự gọi
`create_registry(cfg)` (tạo registry thứ hai), module này ghép trực tiếp các
hàm cấp thấp (`embed_text`, `itm_scores`, `rank_items`, `VectorIndex`).

Mọi bước nặng đi qua `components` nên test được bằng đối tượng giả:
``kb``, ``index``, ``embed_text``, ``itm_scores``, ``caption``, ``vqa_conf``,
``translate``, ``load_image``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping

from artrag.app import render

#: Nhãn ngôn ngữ truy vấn → mã.
LANG_CHOICES: tuple[str, ...] = ("auto", "vi", "en")

TEMPLATE_CHOICES: tuple[str, ...] = ("T0", "T1", "T2")


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


class ImageTools:
    """Tìm kiếm ảnh, caption và VQA trên model dùng chung của app."""

    def __init__(
        self,
        cfg: Any,
        registry_getter: Callable[[], Any],
        components: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.cfg = cfg
        self._get_registry = registry_getter
        self.components: dict[str, Callable[..., Any]] = dict(components or {})
        self._kb: dict[str, dict[str, Any]] | None = None
        self._index: Any = None
        self._translator: Any = None

    # -- tiện ích ---------------------------------------------------------
    def _cfg(self, key: str, default: Any = None) -> Any:
        getter = getattr(self.cfg, "get", None)
        value = getter(key, default) if callable(getter) else default
        return default if value is None else value

    def _model(self, key: str, default: str) -> Any:
        """Handle model từ registry dùng chung."""
        from artrag.models import loaders  # noqa: PLC0415,F401 - đăng ký loader

        return self._get_registry().get(str(self._cfg(key, default)))

    # -- KB ---------------------------------------------------------------
    def kb(self) -> dict[str, dict[str, Any]]:
        """``artwork_id → {title, artist, image_path (tuyệt đối hoặc "")}`` (cache)."""
        if self._kb is None:
            override = self.components.get("kb")
            self._kb = dict(override()) if override else self._load_kb()
        return self._kb

    def _load_kb(self) -> dict[str, dict[str, Any]]:
        try:
            import pandas as pd  # noqa: PLC0415

            from artrag.config import paths  # noqa: PLC0415

            p = paths(self.cfg)
            path = p.kb / "artworks.parquet"
            if not path.exists():
                return {}
            frame = pd.read_parquet(path, columns=["artwork_id", "title", "artist_name", "image_path"])
        except Exception:  # noqa: BLE001 - thiếu KB thì tab vẫn mở được
            return {}
        result: dict[str, dict[str, Any]] = {}
        for rec in frame.to_dict("records"):
            raw = render._text(rec.get("image_path"))
            image = p.data_dir / raw if raw else None
            result[str(rec["artwork_id"])] = {
                "title": render._text(rec.get("title")),
                "artist": render._text(rec.get("artist_name")),
                "image_path": str(image) if image is not None and image.is_file() else "",
            }
        return result

    def choices(self) -> list[tuple[str, str]]:
        return render.artwork_choices(self.kb())

    def resolve_artwork(self, text: Any) -> str | None:
        """Nhận ``artwork_id`` hoặc tiêu đề (đúng hoàn toàn, rồi chứa chuỗi con)."""
        query = str(text or "").strip()
        if not query:
            return None
        kb = self.kb()
        if query in kb:
            return query
        lowered = query.lower()
        for aid, rec in kb.items():
            if rec["title"].lower() == lowered:
                return aid
        for aid, rec in kb.items():
            if lowered in rec["title"].lower():
                return aid
        return None

    def preview(self, kb_choice: Any) -> str | None:
        """Đường dẫn ảnh của tác phẩm đang chọn (cho khung xem trước)."""
        aid = self.resolve_artwork(kb_choice)
        return (self.kb()[aid]["image_path"] or None) if aid else None

    def _row(self, artwork_id: str, rank: int, scores: dict[str, float]) -> dict[str, Any]:
        rec = self.kb().get(artwork_id, {})
        return {
            "rank": rank,
            "artwork_id": artwork_id,
            "title": rec.get("title", ""),
            "artist": rec.get("artist", ""),
            "image_path": rec.get("image_path", ""),
            "scores": scores,
        }

    # -- ảnh --------------------------------------------------------------
    def load_image(self, path: str | Path) -> Any:
        override = self.components.get("load_image")
        if override:
            return override(path)
        from PIL import Image  # noqa: PLC0415

        with Image.open(path) as image:
            image.load()  # ảnh cắt cụt/hỏng ném lỗi tại đây thay vì ở model
            return image.convert("RGB")

    def pick_image(self, kb_choice: Any, upload: Any) -> tuple[str, str]:
        """``(khoá ảnh, đường dẫn)``; ảnh upload được ưu tiên hơn ảnh trong kho."""
        if upload:
            return f"upload:{upload}", str(upload)
        aid = self.resolve_artwork(kb_choice)
        if aid is None and str(kb_choice or "").strip():
            raise ValueError(f"Không tìm thấy tác phẩm {str(kb_choice).strip()!r} trong kho (thử mã cma-… hoặc tiêu đề).")
        if aid is None:
            raise ValueError("Hãy chọn một tác phẩm trong kho (mã hoặc tiêu đề) hoặc tải ảnh lên.")
        path = self.kb()[aid]["image_path"]
        if not path:
            raise ValueError(f"Tác phẩm {aid} chưa có ảnh trong thư mục data/images.")
        return aid, path

    # -- tìm kiếm (§7.2) --------------------------------------------------
    def _vector_index(self) -> Any:
        override = self.components.get("index")
        if override:
            return override()
        if self._index is None:
            from artrag.config import paths  # noqa: PLC0415
            from artrag.index.clip_index import index_dir  # noqa: PLC0415
            from artrag.index.vector_index import VectorIndex, compute_kb_hash  # noqa: PLC0415

            self._index = VectorIndex.load(
                index_dir(self.cfg), expected_kb_hash=compute_kb_hash(paths(self.cfg).data_dir)
            )
        return self._index

    def translate(self, text: str, lang: str) -> str:
        """Dịch VI→EN bằng translator dùng registry chung (``lang``: auto/vi/en)."""
        override = self.components.get("translate")
        if override:
            return override(text, lang)
        from artrag.pipeline.query import detect_language  # noqa: PLC0415

        if lang == "en" or (lang != "vi" and detect_language(text) != "vi"):
            return text
        if self._translator is None:
            from artrag.config import paths  # noqa: PLC0415
            from artrag.pipeline.translate import DEFAULT_CACHE_DIR, Translator  # noqa: PLC0415

            self._translator = Translator(
                registry=self._get_registry(), cache_dir=paths(self.cfg).cache / DEFAULT_CACHE_DIR
            )
        return (self._translator.vi_to_en(text) or "").strip() or text

    def _embed_text(self, text: str) -> Any:
        override = self.components.get("embed_text")
        if override:
            return override(text)
        from artrag.models.inference import embed_text  # noqa: PLC0415

        return embed_text(self._model("index.clip_model", "clip"), text)

    def _itm_scores(self, images: list[Any], text: str) -> list[float]:
        override = self.components.get("itm_scores")
        if override:
            return list(override(images, text))
        from artrag.models.inference import itm_scores  # noqa: PLC0415

        handle = self._model("index.blip_itm_model", "blip_itm")
        batch = max(1, int(self._cfg("rerank.batch_size", 8)))
        out: list[float] = []
        for i in range(0, len(images), batch):
            out.extend(itm_scores(handle, images[i : i + batch], text))
        return out

    def search(
        self,
        query: str,
        k: int,
        template: str,
        lang: str,
        n: int,
        weights: tuple[float, float],
    ) -> dict[str, Any]:
        """Hai lưới kết quả: CLIP-only và CLIP+BLIP-ITM rerank trong top-N.

        Trả ``{"clip": [...], "rerank": [...], "latency": {"clip": {...},
        "rerank": {...}}, "clip_text": str, "warning": str}``.
        Lỗi của BLIP chỉ làm lưới rerank rỗng kèm `warning` (degrade §5.4).
        """
        import numpy as np  # noqa: PLC0415

        from artrag.index.vector_index import l2_normalize  # noqa: PLC0415
        from artrag.models.templates import render_clip_text  # noqa: PLC0415
        from artrag.pipeline.rerank import rank_items  # noqa: PLC0415

        query = str(query or "").strip()
        if not query:
            raise ValueError("Hãy nhập truy vấn.")
        k = max(1, int(k))
        n = max(k, int(n))

        t = time.perf_counter()
        english = self.translate(query, lang)
        translate_ms = _ms(t)
        clip_text = render_clip_text(english, template)

        t = time.perf_counter()
        vector = l2_normalize(np.asarray(self._embed_text(clip_text), dtype=np.float32))
        hits = self._vector_index().search(vector, k=n)
        clip_ms = _ms(t)

        clip_rows = [
            self._row(aid, rank, {"clip": score}) for rank, (aid, score) in enumerate(hits[:k], 1)
        ]
        result: dict[str, Any] = {
            "clip": clip_rows,
            "rerank": [],
            "clip_text": clip_text,
            "english": english,
            "warning": "",
            "latency": {
                "clip": {"translate": translate_ms, "clip": clip_ms},
                "rerank": {"translate": translate_ms, "clip": clip_ms},
            },
        }

        t = time.perf_counter()
        try:
            ids = [aid for aid, _ in hits]
            images, missing = [], []
            for aid in ids:
                path = self.kb().get(aid, {}).get("image_path")
                if path:
                    images.append(self.load_image(path))
                else:
                    missing.append(aid)
            scores = dict(hits)
            if missing:  # không có ảnh thì không chấm ITM được → bỏ khỏi rerank
                ids = [a for a in ids if a not in missing]
            itm = self._itm_scores(images, english) if images else []
            ranked = rank_items(ids, [scores[a] for a in ids], itm, w_clip=weights[0], w_blip=weights[1])
            by_id = {a: (scores[a], s) for a, s in zip(ids, itm)}
            result["rerank"] = [
                self._row(
                    it.artwork_id, it.rank,
                    {"clip": by_id[it.artwork_id][0], "itm": by_id[it.artwork_id][1], "final": it.s_final},
                )
                for it in ranked[:k]
            ]
        except Exception as exc:  # noqa: BLE001 - BLIP lỗi thì giữ lưới CLIP-only
            result["warning"] = f"BLIP-ITM lỗi, bỏ qua rerank: {type(exc).__name__}: {str(exc)[:200]}"
        result["latency"]["rerank"]["blip"] = _ms(t)
        return result

    # -- caption (§7.3) ---------------------------------------------------
    def caption(self, kb_choice: Any, upload: Any, gen: Mapping[str, Any]) -> dict[str, Any]:
        """Caption một ảnh; trả ``{"key", "path", "caption", "ms", "params"}``."""
        key, path = self.pick_image(kb_choice, upload)
        image = self.load_image(path)
        t = time.perf_counter()
        override = self.components.get("caption")
        if override:
            text = override(image, **gen)
        else:
            from artrag.models.inference import caption  # noqa: PLC0415

            text = caption(self._model("index.caption_model", "blip_cap"), image, **gen)
        return {"key": key, "path": path, "caption": str(text), "ms": _ms(t), "params": dict(gen)}

    def vqa(self, kb_choice: Any, upload: Any, question: str, max_new_tokens: int) -> dict[str, Any]:
        """Một lượt VQA; trả ``{"key", "q", "a", "conf", "ms"}``."""
        question = str(question or "").strip()
        if not question:
            raise ValueError("Hãy nhập câu hỏi về ảnh.")
        key, path = self.pick_image(kb_choice, upload)
        image = self.load_image(path)
        t = time.perf_counter()
        gen = {"max_new_tokens": max(1, int(max_new_tokens))}
        override = self.components.get("vqa_conf")
        if override:
            answer, conf = override(image, question, **gen)
        else:
            from artrag.models.inference import vqa_conf  # noqa: PLC0415

            answer, conf = vqa_conf(self._model("evidence.vqa_model", "blip_vqa"), image, question, **gen)
        return {"key": key, "q": question, "a": str(answer), "conf": float(conf), "ms": _ms(t)}
