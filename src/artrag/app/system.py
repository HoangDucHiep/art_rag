# -*- coding: utf-8 -*-
"""Thu thập thông tin cho tab "Hệ thống" (SYSTEM_DESIGN §7 mục 4).

Mọi thao tác đều rẻ: đếm dòng parquet bằng metadata, liệt kê thư mục, đọc
`meta.json`; không nạp model. `torch` chỉ được hỏi khi đã được import (do
registry nạp model), tránh tốn vài giây import torch chỉ để xem thống kê.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping

from artrag.config import config_hash, paths

_MB = 1024 * 1024


def _parquet_rows(path: Path) -> int | None:
    """Số dòng của file parquet (chỉ đọc metadata); ``None`` nếu thiếu/hỏng."""
    if not path.is_file():
        return None
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415

        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # noqa: BLE001 - file hỏng thì chỉ báo "không rõ"
        return None


def _dir_mb(directory: Path) -> dict[str, Any]:
    """Dung lượng từng file trong thư mục index (MB) + meta.json nếu đọc được."""
    if not directory.is_dir():
        return {"exists": False, "files_mb": {}, "total_mb": 0.0, "meta": {}}
    files = {p.name: round(p.stat().st_size / _MB, 2) for p in sorted(directory.iterdir()) if p.is_file()}
    meta: dict[str, Any] = {}
    meta_path = directory / "meta.json"
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            meta = loaded if isinstance(loaded, dict) else {}
        except Exception:  # noqa: BLE001
            meta = {}
    return {
        "exists": True,
        "files_mb": files,
        "total_mb": round(sum(files.values()), 2),
        "meta": {k: meta.get(k) for k in ("model", "n", "dim", "kb_hash", "created_at") if k in meta},
    }


def cuda_info() -> dict[str, Any]:
    """Thông tin CUDA nếu torch đã được import; không thì báo ``available=None``."""
    torch = sys.modules.get("torch")
    if torch is None:
        return {"available": None, "note": "torch chưa được nạp (chưa có model nào chạy)"}
    try:
        if not torch.cuda.is_available():
            return {"available": False}
        return {
            "available": True,
            "device": torch.cuda.get_device_name(0),
            "allocated_mb": round(torch.cuda.memory_allocated() / _MB, 1),
            "reserved_mb": round(torch.cuda.memory_reserved() / _MB, 1),
            "peak_mb": round(torch.cuda.max_memory_allocated() / _MB, 1),
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": None, "note": f"{type(exc).__name__}: {exc}"}


def collect_system_info(
    cfg: Any,
    registry_stats: Mapping[str, Any] | None = None,
    default_backend: str = "",
) -> dict[str, Any]:
    """Gói thống kê KB, index, model đã nạp, CUDA và cấu hình."""
    p = paths(cfg)
    kb_hash = None
    try:
        from artrag.index.vector_index import compute_kb_hash  # noqa: PLC0415

        kb_hash = compute_kb_hash(p.data_dir)
    except Exception:  # noqa: BLE001
        kb_hash = None
    images = len(list(p.images.glob("*.jpg"))) if p.images.is_dir() else 0
    return {
        "profile": str(cfg.get("profile", "") if hasattr(cfg, "get") else ""),
        "config_hash": config_hash(cfg),
        "backend_default": default_backend,
        "data_dir": str(p.data_dir),
        "kb": {
            "artworks": _parquet_rows(p.kb / "artworks.parquet"),
            "chunks": _parquet_rows(p.kb / "chunks.parquet"),
            "artists": _parquet_rows(p.kb / "artists.parquet"),
            "images_on_disk": images,
            "kb_hash": kb_hash,
        },
        "indexes": {
            "clip": _dir_mb(p.index / "clip"),
            "text": _dir_mb(p.index / "text"),
        },
        "registry": dict(registry_stats or {}),
        "cuda": cuda_info(),
    }
