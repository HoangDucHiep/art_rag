"""Xây dựng evidence cho câu trả lời (SYSTEM_DESIGN §5.6).

Với mỗi tác phẩm trong top-K (sau rerank), module này gom:

1. **Snippet**: luôn có `overview`, cộng tối đa ``max_snippets`` chunk điểm cao
   nhất. Nếu tác phẩm chỉ đến từ nhánh CLIP thì điểm chunk được tính bằng dot
   product giữa query embedding và vector đã lưu trong ``index/text`` — không
   encode lại (§5.6).
2. **Caption**: đọc từ parquet trong ``data/cache``; nếu thiếu thì sinh online
   bằng BLIP-CAP và ghi vào cache.
3. **VQA có mục tiêu**: BLIP-VQA với câu hỏi lấy từ
   ``configs/vqa_questions.yaml``, kèm ``conf`` (xác suất token trung bình).
   Cache đĩa theo ``(artwork_id, question, model)`` (§6.4).

Các hàm thuần (`label_for`, `vqa_questions_for`, `select_snippets`,
`format_evidence_table`) test được mà không cần GPU hay model. Phần chạy model
nằm ở `build_evidence`, có degrade an toàn khi VQA lỗi (§3.2).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from artrag.config import Config, load_config, paths as config_paths
from artrag.utils.hashing import sha256_text

#: Các QType mà VQA có ý nghĩa (§5.6).
VQA_QTYPES: frozenset[str] = frozenset({"VISUAL", "CONTENT", "IDENTIFY", "GENERAL"})

#: Tên thư mục cache VQA (dưới ``data/cache/``), theo §6.4.
VQA_CACHE_DIR = "vqa"


@dataclass
class EvidenceItem:
    """Một dòng bằng chứng trong evidence table (§5.1)."""

    label: str
    artwork_id: str
    title: str = ""
    artist: str = ""
    date: str = ""
    scores: dict[str, float] = field(default_factory=dict)
    caption: str | None = None
    vqa: list[dict[str, Any]] = field(default_factory=list)
    snippets: list[dict[str, Any]] = field(default_factory=list)
    source_url: str = ""
    image_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi trace / JSON / predictions."""
        return {
            "label": self.label,
            "artwork_id": self.artwork_id,
            "title": self.title,
            "artist": self.artist,
            "date": self.date,
            "scores": dict(self.scores),
            "caption": self.caption,
            "vqa": [dict(item) for item in self.vqa],
            "snippets": [dict(item) for item in self.snippets],
            "source_url": self.source_url,
            "image_path": self.image_path,
        }


@dataclass
class EvidenceResult:
    """Kết quả xây evidence cho toàn bộ top-K."""

    items: list[EvidenceItem] = field(default_factory=list)
    latency: dict[str, float] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi trace / JSON."""
        return {
            "items": [item.to_dict() for item in self.items],
            "latency": dict(self.latency),
            "trace": dict(self.trace),
        }


# ---------------------------------------------------------------------------
# Hàm thuần
# ---------------------------------------------------------------------------


def label_for(index: int) -> str:
    """Đổi chỉ số 0-based sang nhãn ``IMG-01``, ``IMG-02``… (§5.6)."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("Chỉ số evidence phải là số nguyên không âm.")
    return f"IMG-{index + 1:02d}"


def vqa_questions_for(
    qtype: str,
    groups: Mapping[str, Any] | None = None,
    by_qtype: Mapping[str, Any] | None = None,
    user_question_en: str = "",
) -> list[str]:
    """Chọn danh sách câu hỏi VQA cho QType (§5.6).

    - ``VISUAL``: câu hỏi người dùng (đã dịch sang EN) đứng đầu; nếu rỗng thì
      lấy danh sách ``by_qtype['VISUAL']``.
    - Các QType khác: lấy ``by_qtype[qtype]``; QType không có trong bảng → [].
    - ``groups`` chỉ để kiểm tra cấu hình hợp lệ (5 nhóm theo thiết kế); câu
      hỏi mẫu trong ``groups`` không tự động đưa vào kết quả.
    """
    key = str(qtype or "").strip().upper()
    if not by_qtype:
        return []
    raw = by_qtype.get(key) or []
    if not isinstance(raw, (list, tuple)):
        return []
    questions = [str(item).strip() for item in raw if str(item).strip()]
    if key == "VISUAL" and str(user_question_en or "").strip():
        user_question = str(user_question_en).strip()
        return [user_question, *[item for item in questions if item != user_question]]
    return questions


def select_snippets(
    chunks: Sequence[Mapping[str, Any]],
    scores: Mapping[str, float] | None = None,
    qtype: str = "",
    max_snippets: int = 2,
) -> list[dict[str, Any]]:
    """Chọn snippet cho một tác phẩm (§5.6).

    - Chunk ``overview`` luôn đứng đầu (kể cả ``max_snippets=0``).
    - Các chunk còn lại xếp theo điểm giảm dần, lấy tối đa ``max_snippets``.
    - ``PROVENANCE`` ưu tiên chunk ``provenance``; ``ARTIST_BIO`` ưu tiên chunk
      ``artist_bio`` (được đưa vào từ chunks của artist khi gọi hàm này).
    """
    score_map = dict(scores or {})
    overview: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id") or "")
        record = {
            "chunk_id": chunk_id,
            "field": str(chunk.get("field") or ""),
            "text": str(chunk.get("text") or ""),
            "score": float(score_map.get(chunk_id, 0.0) or 0.0),
            "source_url": str(chunk.get("source_url") or ""),
        }
        if record["field"] == "overview":
            overview.append(record)
        else:
            others.append(record)

    key = str(qtype or "").strip().upper()
    preferred = "provenance" if key == "PROVENANCE" else "artist_bio" if key == "ARTIST_BIO" else ""

    def sort_key(item: dict[str, Any]) -> tuple[int, float, str]:
        priority = 1 if preferred and item["field"] == preferred else 0
        return (priority, item["score"], item["chunk_id"])

    others.sort(key=sort_key, reverse=True)
    limit = max(0, int(max_snippets))
    return overview[:1] + others[:limit]


def format_evidence_table(items: Sequence[EvidenceItem]) -> str:
    """Định dạng evidence table dạng văn bản để CLI và UI hiển thị (§5.6)."""
    if not items:
        return "Không có evidence để hiển thị."
    lines: list[str] = []
    for item in items:
        title_part = f"{item.title} ({item.artwork_id})" if item.artwork_id else item.title
        header = f"[{item.label}] {title_part} — {item.artist}, {item.date}"
        lines.append(header.strip(" ,—"))
        if item.source_url:
            lines.append(f"  Nguồn: {item.source_url}")
        if item.caption:
            lines.append(f"  Caption (BLIP): {item.caption}")
        for qa in item.vqa:
            conf = float(qa.get("conf", 0.0) or 0.0)
            suffix = " (không chắc chắn)" if conf < 0.3 else ""
            lines.append(
                f'  VQA: "{qa.get("q", "")}" -> "{qa.get("a", "")}" '
                f"(conf {conf:.2f}){suffix}"
            )
        for snippet in item.snippets:
            lines.append(f'  • {snippet.get("field", "")}: {snippet.get("text", "")}')
        lines.append("")
    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------------------
# Đọc cấu hình và cache
# ---------------------------------------------------------------------------


def _cfg_get(cfg: Config, key: str, default: Any) -> Any:
    value = cfg.get(key, None)
    return default if value is None else value


def load_vqa_prompts(cfg: Config) -> tuple[dict[str, Any], dict[str, Any]]:
    """Đọc ``groups`` và ``by_qtype`` từ file YAML cấu hình (không hardcode)."""
    import yaml  # noqa: PLC0415

    raw_path = str(
        _cfg_get(cfg, "evidence.vqa_questions_path", "configs/vqa_questions.yaml")
    )
    target = Path(raw_path)
    if not target.is_absolute():
        from artrag.config import REPO_ROOT  # noqa: PLC0415

        target = (REPO_ROOT / target).resolve()
    if not target.exists():
        return {}, {}
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        return {}, {}
    groups = payload.get("groups") or {}
    by_qtype = payload.get("by_qtype") or {}
    return (
        groups if isinstance(groups, dict) else {},
        by_qtype if isinstance(by_qtype, dict) else {},
    )


def _open_vqa_cache(cfg: Config) -> Any:
    """Mở diskcache VQA tại ``data/cache/vqa`` (trả None nếu diskcache lỗi)."""
    try:
        import diskcache  # noqa: PLC0415

        cache_dir = config_paths(cfg).cache / VQA_CACHE_DIR
        cache_dir.mkdir(parents=True, exist_ok=True)
        return diskcache.Cache(str(cache_dir))
    except Exception:  # noqa: BLE001 - cache hỏng thì vẫn chạy VQA trực tiếp
        return None


def _caption_lookup(cfg: Config) -> dict[str, str]:
    """Đọc caption từ các parquet ``cache/captions-*.parquet`` (§5.6)."""
    import pandas as pd  # noqa: PLC0415

    if str(_cfg_get(cfg, "evidence.caption_source", "blip") or "blip") == "vlm":  # T10.3
        vlm_path = config_paths(cfg).kb / "vlm_captions.parquet"
        if vlm_path.exists():
            frame = pd.read_parquet(vlm_path, columns=["artwork_id", "caption"])
            return {str(a): str(c).strip() for a, c in zip(frame["artwork_id"], frame["caption"]) if str(c).strip()}

    cache_dir = config_paths(cfg).cache
    try:
        from artrag.index.captions import (  # noqa: PLC0415
            caption_params_hash,
            generation_params,
        )

        expected_model, expected_params = generation_params(cfg)
        expected_hash = caption_params_hash(expected_params)
    except Exception:  # noqa: BLE001 - config lỗi thì không dùng caption cũ
        return {}
    frames: list[Any] = []
    for target in sorted(cache_dir.glob("captions*.parquet")):
        try:
            frame = pd.read_parquet(
                target,
                columns=["artwork_id", "caption", "model", "params_hash"],
            )
        except Exception:  # noqa: BLE001 - bỏ file hư hoặc file thiếu cột
            continue
        frames.append(frame)
    if not frames:
        return {}
    combined = pd.concat(frames, ignore_index=True)
    # §6.4: chỉ dùng caption của đúng model + bộ tham số hiện hành; đổi
    # max_new_tokens/num_beams thì caption cũ phải tự động vô hiệu hóa.
    combined = combined.loc[
        (combined["model"].astype(str) == expected_model)
        & (combined["params_hash"].astype(str) == expected_hash)
    ]
    out: dict[str, str] = {}
    for record in combined.to_dict("records"):
        artwork_id = str(record.get("artwork_id") or "")
        caption = record.get("caption")
        if artwork_id and caption is not None and str(caption).strip():
            out.setdefault(artwork_id, str(caption).strip())
    return out


def _online_caption(cfg: Config, image_path: Path) -> str:
    """Sinh caption online khi parquet thiếu (bước tùy chọn, §3.2)."""
    if str(_cfg_get(cfg, "evidence.caption_source", "blip") or "blip") == "vlm":  # T10.3
        try:
            from artrag.index.vlm_captions import VLMClient  # noqa: PLC0415

            return VLMClient(cfg).caption(Path(image_path))
        except Exception:  # noqa: BLE001 - lùi về BLIP
            pass
    from artrag.models import loaders  # noqa: PLC0415,F401
    from artrag.models.inference import caption as generate_caption  # noqa: PLC0415
    from artrag.registry import create_registry  # noqa: PLC0415

    handle = create_registry(cfg).get(
        str(_cfg_get(cfg, "index.caption_model", "blip_cap"))
    )
    return str(generate_caption(handle, image_path)).strip()


def _chunk_scores_from_embeddings(
    cfg: Config, query: str, artwork_ids: Sequence[str]
) -> dict[str, float]:
    """Tính điểm chunk bằng dot product giữa query embedding và ``emb.npy``.

    Dùng khi tác phẩm chỉ đến từ nhánh CLIP (không có điểm chunk từ nhánh B).
    Không encode lại toàn bộ corpus — chỉ encode một câu hỏi.
    """
    if not artwork_ids:
        return {}
    try:
        import numpy as np  # noqa: PLC0415

        from artrag.index.text_index import index_dir  # noqa: PLC0415
        from artrag.index.vector_index import (  # noqa: PLC0415
            IDS_FILENAME,
            VECTORS_FILENAME,
            VectorIndex,
            compute_kb_hash,
        )
        from artrag.models import loaders  # noqa: PLC0415,F401
        from artrag.models.inference import embed_text  # noqa: PLC0415
        from artrag.registry import create_registry  # noqa: PLC0415

        target = index_dir(cfg)
        if not (target / VECTORS_FILENAME).exists() or not (target / IDS_FILENAME).exists():
            return {}
        index = VectorIndex.load(target, expected_kb_hash=compute_kb_hash(config_paths(cfg).data_dir))
        ids_path = target / IDS_FILENAME
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if not isinstance(ids, list):
            return {}
        wanted = {str(value) for value in artwork_ids}
        positions = [pos for pos, chunk_id in enumerate(ids) if str(chunk_id).split("#")[0] in wanted]
        if not positions:
            return {}
        model_name = str(_cfg_get(cfg, "index.text_model", "text_embed"))
        handle = create_registry(cfg).get(model_name)
        query_vector = np.asarray(embed_text(handle, query), dtype=np.float32).reshape(-1)
        matrix = np.asarray(index.vectors, dtype=np.float32)
        result: dict[str, float] = {}
        for pos in positions:
            chunk_id = str(ids[pos])
            score = float(np.dot(query_vector, matrix[pos]))
            previous = result.get(chunk_id)
            if previous is None or score > previous:
                result[chunk_id] = score
        return result
    except Exception:  # noqa: BLE001 - fallback: không có điểm chunk
        return {}


def _chunks_for_artworks(cfg: Config, artwork_ids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Đọc chunk của các tác phẩm từ KB (chỉ các cột cần thiết)."""
    import pandas as pd  # noqa: PLC0415

    kb_path = config_paths(cfg).kb / str(_cfg_get(cfg, "index.chunks_file", "chunks.parquet") or "chunks.parquet")
    if not kb_path.exists() or not artwork_ids:
        return {}
    frame = pd.read_parquet(
        kb_path, columns=["chunk_id", "artwork_id", "artist_id", "field", "text", "source_url"]
    )
    out: dict[str, list[dict[str, Any]]] = {str(value): [] for value in artwork_ids}
    for record in frame.to_dict("records"):
        artwork_id = str(record.get("artwork_id") or "")
        if artwork_id in out:
            out[artwork_id].append(
                {
                    "chunk_id": str(record.get("chunk_id") or ""),
                    "field": str(record.get("field") or ""),
                    "text": str(record.get("text") or ""),
                    "source_url": str(record.get("source_url") or ""),
                    "artist_id": str(record.get("artist_id") or ""),
                }
            )
    return out


def _artwork_meta(cfg: Config, artwork_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Đọc metadata (title/artist/date/image...) cho các tác phẩm cần thiết."""
    import pandas as pd  # noqa: PLC0415

    kb_path = config_paths(cfg).kb / "artworks.parquet"
    if not kb_path.exists() or not artwork_ids:
        return {}
    wanted = {str(value) for value in artwork_ids}
    columns = [
        "artwork_id", "title", "artist_name", "creation_date", "image_path", "source_url"
    ]
    frame = pd.read_parquet(kb_path)
    available = [column for column in columns if column in frame.columns]
    out: dict[str, dict[str, Any]] = {}
    for record in frame.loc[frame["artwork_id"].isin(wanted), available].to_dict("records"):
        out[str(record.get("artwork_id") or "")] = record
    return out


# ---------------------------------------------------------------------------
# Build evidence
# ---------------------------------------------------------------------------


def build_evidence(
    cfg: Config,
    query: str,
    qtype: str = "",
    translated_en: str = "",
    items: Sequence[Any] = (),
    reranked: Any = None,
) -> EvidenceResult:
    """Dựng evidence table cho top-K tác phẩm (§5.6).

    - ``items``: ``RetrievedItem`` từ T4.3 (có ``s_fused``, ``chunk_id``…).
    - ``reranked``: ``RerankResult`` từ T4.4; nếu có thì dùng ``s_final`` để xếp
      hạng và gán nhãn ``IMG-01..K`` (§5.6 "theo s_final").
    - VQA lỗi thì degrade an toàn: giữ snippet + caption, ghi trace (§3.2).
    """
    started = time.perf_counter()
    top_k = int(_cfg_get(cfg, "evidence.top_k", 3) or 3)
    max_snippets = int(_cfg_get(cfg, "evidence.max_snippets", 2) or 2)
    vqa_enabled = bool(_cfg_get(cfg, "evidence.vqa", True))
    low_conf = float(_cfg_get(cfg, "evidence.vqa_low_conf", 0.3) or 0.3)
    max_questions = int(_cfg_get(cfg, "evidence.vqa_max_questions", 3) or 3)
    vqa_model = str(_cfg_get(cfg, "evidence.vqa_model", "blip_vqa"))

    # Xếp theo s_final (nếu có rerank) rồi mới cắt top-K và gán nhãn.
    by_id: dict[str, Any] = {}
    for item in items:
        artwork_id = str(getattr(item, "artwork_id", "") or "")
        if artwork_id:
            by_id[artwork_id] = item
    final_by_id: dict[str, float] = {}
    itm_by_id: dict[str, float | None] = {}
    if reranked is not None:
        for ranked in getattr(reranked, "items", []) or []:
            artwork_id = str(getattr(ranked, "artwork_id", "") or "")
            final_by_id[artwork_id] = float(getattr(ranked, "s_final", 0.0) or 0.0)
            itm = getattr(ranked, "s_itm", None)
            itm_by_id[artwork_id] = None if itm is None else float(itm)
    ordered_ids = sorted(
        by_id,
        key=lambda aid: (final_by_id.get(aid, float(getattr(by_id[aid], "s_fused", 0.0))),),
        reverse=True,
    )[:top_k]

    trace: dict[str, Any] = {
        "top_k": top_k,
        "candidates": len(by_id),
        "reranked": reranked is not None and not bool(getattr(reranked, "skipped", True)),
    }
    latency: dict[str, float] = {}

    meta = _artwork_meta(cfg, ordered_ids)
    chunk_map = _chunks_for_artworks(cfg, ordered_ids)
    caption_map = _caption_lookup(cfg)
    _, by_qtype = load_vqa_prompts(cfg)
    questions = vqa_questions_for(
        qtype,
        {},
        by_qtype,
        user_question_en=translated_en if str(qtype or "").upper() == "VISUAL" else "",
    )[:max_questions]
    run_vqa = vqa_enabled and bool(questions)

    cache = _open_vqa_cache(cfg) if run_vqa else None
    handle: Any = None
    if run_vqa:
        try:
            from artrag.models import loaders  # noqa: PLC0415,F401
            from artrag.registry import create_registry  # noqa: PLC0415

            handle = create_registry(cfg).get(vqa_model)
        except Exception as exc:  # noqa: BLE001 - VQA là bước tùy chọn
            trace["vqa"] = {"degraded": True, "error": f"{type(exc).__name__}: {exc}"}
            run_vqa = False

    results: list[EvidenceItem] = []
    cache_hits = 0
    model_calls = 0
    for position, artwork_id in enumerate(ordered_ids):
        source = by_id[artwork_id]
        record = meta.get(artwork_id, {})
        image_relative = str(record.get("image_path") or "")
        image_path = (
            (config_paths(cfg).data_dir / image_relative)
            if image_relative
            else Path("")
        )

        snippets: list[dict[str, Any]] = []
        chunk_score_map: dict[str, float] = {}
        for chunk in chunk_map.get(artwork_id, []):
            chunk_score_map[str(chunk.get("chunk_id") or "")] = float(
                getattr(source, "s_text_raw", 0.0) or 0.0
            )
        # Hạn chế gọi model: chỉ embed query khi có ít nhất một tác phẩm không
        # có điểm text (tức là chỉ đến từ nhánh CLIP).
        missing_text = any(
            getattr(source, "s_text_raw", None) is None
            for source in (by_id[aid] for aid in ordered_ids)
        )
        if missing_text:
            missing_ids = [
                aid for aid in ordered_ids if getattr(by_id[aid], "s_text_raw", None) is None
            ]
            chunk_score_map.update(_chunk_scores_from_embeddings(cfg, query, missing_ids))
        snippets = select_snippets(
            chunk_map.get(artwork_id, []), chunk_score_map, qtype, max_snippets
        )
        if bool(_cfg_get(cfg, "evidence.inscription", True)):  # T9.6
            from artrag.ocr.kb import inscription_snippet  # noqa: PLC0415

            extra = inscription_snippet(cfg, artwork_id, query)
            if extra:
                snippets.append(extra)

        caption = caption_map.get(artwork_id)
        if not caption and image_path.exists():
            try:
                caption = _online_caption(cfg, image_path)
            except Exception:  # noqa: BLE001 - caption online là bước tùy chọn
                caption = None

        vqa_results: list[dict[str, Any]] = []
        if run_vqa and handle is not None and image_path.exists():
            from artrag.models.inference import vqa_conf  # noqa: PLC0415

            for question in questions:
                key = sha256_text(f"{artwork_id}|{question}|{vqa_model}")
                hit = cache.get(key) if cache is not None else None
                if hit is not None:
                    cache_hits += 1
                    answer, confidence = str(hit.get("a", "")), float(hit.get("conf", 0.0))
                else:
                    try:
                        from PIL import Image  # noqa: PLC0415

                        with Image.open(image_path) as image:
                            answer, confidence = vqa_conf(handle, image.convert("RGB"), question)
                        model_calls += 1
                        if cache is not None:
                            cache.set(key, {"a": answer, "conf": confidence})
                    except Exception as exc:  # noqa: BLE001 - degrade từng câu
                        trace.setdefault("vqa", {})["degraded"] = True
                        trace["vqa"]["error"] = f"{type(exc).__name__}: {exc}"
                        break
                vqa_results.append(
                    {
                        "q": question,
                        "a": answer,
                        "conf": round(confidence, 4),
                        "uncertain": bool(confidence < low_conf),
                    }
                )

        scores: dict[str, float] = {}
        for key, attr in (
            ("clip_raw", "s_clip_raw"),
            ("text_raw", "s_text_raw"),
            ("clip_norm", "s_clip_norm"),
            ("text_norm", "s_text_norm"),
            ("fused", "s_fused"),
        ):
            value = getattr(source, attr, None)
            if value is not None:
                scores[key] = float(value)
        if artwork_id in itm_by_id and itm_by_id[artwork_id] is not None:
            scores["itm"] = float(itm_by_id[artwork_id] or 0.0)
        if artwork_id in final_by_id:
            scores["final"] = final_by_id[artwork_id]

        results.append(
            EvidenceItem(
                label=label_for(position),
                artwork_id=artwork_id,
                title=str(record.get("title") or getattr(source, "title", "") or ""),
                artist=str(record.get("artist_name") or getattr(source, "artist", "") or ""),
                date=str(record.get("creation_date") or ""),
                scores=scores,
                caption=caption,
                vqa=vqa_results,
                snippets=snippets,
                source_url=str(record.get("source_url") or ""),
                image_path=image_relative,
            )
        )

    latency["total"] = time.perf_counter() - started
    trace["vqa"] = {
        **(trace.get("vqa") or {}),
        "enabled": run_vqa,
        "questions": questions,
        "cache_hits": cache_hits,
        "model_calls": model_calls,
        "degraded": bool((trace.get("vqa") or {}).get("degraded", False)),
    }
    if cache is not None:
        try:
            cache.close()
        except Exception:  # noqa: BLE001
            pass
    return EvidenceResult(items=results, latency=latency, trace=trace)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Bộ tham số cho ``python -m artrag.pipeline.evidence``."""
    parser = argparse.ArgumentParser(
        prog="python -m artrag.pipeline.evidence",
        description="Xây evidence table (caption, VQA, snippet) cho câu hỏi (§5.6).",
    )
    parser.add_argument("question", nargs="?", default="", help="câu hỏi của người dùng")
    parser.add_argument("--image", default=None, help="đường dẫn ảnh tải lên (nếu có)")
    parser.add_argument("--top-k", type=int, default=None, help="số evidence (1..5)")
    parser.add_argument("--json", action="store_true", help="in toàn bộ kết quả dạng JSON")
    parser.add_argument("--profile", default=None, help="profile config")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], help="ghi đè config a.b=c"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI của evidence builder."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(profile=args.profile, overrides=args.overrides)
    if args.top_k is not None:
        cfg.raw.setdefault("evidence", {})["top_k"] = int(args.top_k)

    from artrag.pipeline.query import build_query_plan  # noqa: PLC0415
    from artrag.pipeline.query import build_translator  # noqa: PLC0415
    from artrag.pipeline.query import load_kb_titles  # noqa: PLC0415
    from artrag.pipeline.retrieve import retrieve  # noqa: PLC0415

    query = str(args.question or "")
    if not query and not args.image:
        print("Cần cung cấp câu hỏi hoặc --image.")
        return 2
    try:
        titles = load_kb_titles(cfg)
    except Exception:  # noqa: BLE001 - thiếu KB thì bỏ qua title boost
        titles = []
    try:
        translator = build_translator(cfg)
    except Exception:  # noqa: BLE001 - không nạp được dịch thì dùng câu gốc
        translator = None
    plan = build_query_plan(query, cfg=cfg, translator=translator, kb_titles=titles)
    retrieved = retrieve(cfg, query, plan=plan, translator=translator, image_path=args.image)
    result = build_evidence(
        cfg,
        query,
        qtype=plan.qtype,
        translated_en=plan.translated_en,
        items=retrieved.items,
        reranked=None,
    )
    if args.json:
        payload = result.to_dict()
        payload["query"] = {
            "raw": query,
            "qtype": plan.qtype,
            "translated_en": plan.translated_en,
            "clip_text": plan.clip_text,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(f"Câu hỏi: {query}  (QType={plan.qtype or '-'})")
    print(f"Thời gian xây evidence: {result.latency.get('total', 0.0):.2f}s")
    vqa_trace = result.trace.get("vqa") or {}
    print(
        f"VQA: cache_hits={vqa_trace.get('cache_hits', 0)} "
        f"model_calls={vqa_trace.get('model_calls', 0)} "
        f"degraded={vqa_trace.get('degraded', False)}"
    )
    print()
    print(format_evidence_table(result.items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
