"""T10.3 - Mô tả tranh chi tiết bằng model thị giác-ngôn ngữ lớn (NIM) và chunk `vlm_caption`.

Caption BLIP-base chỉ có một câu ngắn ("a painting of trees in a field"). Một VLM lớn cho đoạn
3-4 câu (chủ thể, nhân vật, bối cảnh, màu sắc, bố cục, chữ nhìn thấy). Đoạn này:
  1. thành chunk `vlm_caption` trong ``chunks_vlm.parquet`` (nhánh BGE-M3 tìm được theo nội dung);
  2. thay caption BLIP trong evidence khi ``evidence.caption_source: vlm``.

    uv run python -m artrag.index.vlm_captions generate --limit 5
    uv run python -m artrag.index.vlm_captions generate            # tiếp tục được (resume)
    uv run python -m artrag.index.vlm_captions chunks              # -> data/kb/chunks_vlm.parquet
    uv run python -m artrag.index.vlm_captions index --set models.text_embed.devices=[cuda]   # -> data/index/text_vlm
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from artrag.config import load_config, paths

PROMPT = (
    "Describe this painting in 3-4 sentences for a museum search index. Cover: the main subject and any "
    "people, animals or objects; the setting; dominant colors; composition; style or technique. "
    "If any text, signature or inscription is visible, quote it. Do not guess the title or the artist. "
    "Write plain English prose, no lists, no markdown."
)
_PREAMBLE_RE = re.compile(r"^(here(?:'s| is)[^:\n]*:|sure[,!.]?[^\n]*\n|\*\*[^*]+\*\*:?)\s*", re.I)


def clean_caption(text: Any, max_words: int = 120) -> str:
    """Bỏ lời dẫn/markdown, gộp khoảng trắng, cắt tối đa ``max_words`` từ (cắt ở cuối câu nếu được)."""
    t = str(text or "").strip()
    t = _PREAMBLE_RE.sub("", t)
    t = re.sub(r"[*_`#>]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    words = t.split()
    if len(words) > max_words:
        cut = " ".join(words[:max_words])
        last = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        t = cut[: last + 1] if last > len(cut) * 0.5 else cut
    return t


class RateLimiter:
    """Giới hạn ``rpm`` request/phút dùng chung giữa các luồng."""

    def __init__(self, rpm: float) -> None:
        self.gap = 60.0 / max(1.0, rpm)
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.gap
        if delay:
            time.sleep(delay)


def encode_image(path: Path, max_side: int = 768) -> str:
    from PIL import Image  # noqa: PLC0415

    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:
            scale = max_side / max(im.size)
            im = im.resize((int(im.width * scale), int(im.height * scale)))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


class VLMClient:
    def __init__(self, cfg: Any) -> None:
        import requests  # noqa: PLC0415
        from dotenv import find_dotenv, load_dotenv  # noqa: PLC0415

        load_dotenv(find_dotenv(usecwd=True))
        c = cfg.get("vlm", {}) or {}
        self.requests = requests
        self.url = str(c.get("base_url", "https://integrate.api.nvidia.com/v1")).rstrip("/") + "/chat/completions"
        self.model = str(c.get("model", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"))
        self.keys = [os.environ[k] for k in c.get("api_key_envs", ["NVIDIA_API_KEY", "SECOND_NVIDIA_API_KEY"]) if os.environ.get(k)]
        if not self.keys:
            raise RuntimeError("Thiếu khoá API (NVIDIA_API_KEY) trong môi trường/.env")
        self.max_tokens = int(c.get("max_tokens", 700))
        self.temperature = float(c.get("temperature", 0.2))
        self.timeout = float(c.get("timeout_s", 120))
        self.retries = int(c.get("max_retries", 5))
        self.max_side = int(c.get("max_side", 768))
        self.limiter = RateLimiter(float(c.get("rpm_limit", 30)))
        self._k = 0
        self._lock = threading.Lock()

    def caption(self, image_path: Path, prompt: str = PROMPT) -> str:
        b64 = encode_image(image_path, self.max_side)
        last = ""
        for attempt in range(self.retries):
            self.limiter.wait()
            with self._lock:
                key = self.keys[self._k % len(self.keys)]
            body = {
                "model": self.model, "max_tokens": self.max_tokens * (1 + attempt // 2), "temperature": self.temperature,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}],
            }
            try:
                r = self.requests.post(self.url, headers={"Authorization": "Bearer " + key}, json=body, timeout=self.timeout)
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"; time.sleep(2 ** attempt); continue
            if r.status_code in (429, 401, 403):
                with self._lock:
                    self._k += 1
                last = f"HTTP {r.status_code}"; time.sleep(min(30, 2 ** attempt * 2)); continue
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"; time.sleep(2 ** attempt); continue
            try:
                choice = r.json()["choices"][0]
                text = clean_caption(choice["message"].get("content"))
            except Exception:  # noqa: BLE001
                last = "bad response: " + r.text[:120]; continue
            if text and len(text.split()) >= 12:
                return text
            last = f"empty/short content (finish={choice.get('finish_reason')})"
        raise RuntimeError(last or "unknown error")


def cache_path(cfg: Any) -> Path:
    return paths(cfg).cache / "vlm_captions.jsonl"


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                if rec.get("caption"):
                    out[rec["artwork_id"]] = rec
            except json.JSONDecodeError:
                pass
    return out


def generate(cfg: Any, limit: int = 0, workers: int | None = None) -> dict[str, Any]:
    import pandas as pd  # noqa: PLC0415

    p = paths(cfg)
    ids = list(pd.read_parquet(p.kb / "artworks.parquet", columns=["artwork_id"]).artwork_id)
    cpath = cache_path(cfg); cpath.parent.mkdir(parents=True, exist_ok=True)
    done = load_cache(cpath)
    todo = [a for a in ids if a not in done][: limit or None]
    client = VLMClient(cfg)
    n_workers = int(workers or (cfg.get("vlm", {}) or {}).get("workers", 4))
    lock = threading.Lock(); errors: list[tuple[str, str]] = []; count = [0]

    def work(aid: str) -> None:
        try:
            text = client.caption(p.data_dir / "images" / f"{aid}.jpg")
            rec = {"artwork_id": aid, "caption": text, "model": client.model}
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append((aid, str(exc)[:200]))
            return
        with lock:
            with cpath.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count[0] += 1
            if count[0] % 25 == 0:
                print(f"  {count[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(work, todo))
    done = load_cache(cpath)
    df = pd.DataFrame([{"artwork_id": a, "caption": done[a]["caption"], "model": done[a]["model"],
                        "n_words": len(done[a]["caption"].split())} for a in ids if a in done])
    df.to_parquet(p.kb / "vlm_captions.parquet", index=False)
    return {"requested": len(todo), "ok": count[0], "errors": len(errors), "total_cached": len(done), "error_examples": errors[:3]}


def build_chunks(cfg: Any) -> dict[str, Any]:
    """Nối chunk `vlm_caption` (mỗi tranh một chunk) vào bản sao của chunks.parquet -> chunks_vlm.parquet."""
    import pandas as pd  # noqa: PLC0415

    p = paths(cfg)
    chunks = pd.read_parquet(p.kb / "chunks.parquet")
    caps = pd.read_parquet(p.kb / "vlm_captions.parquet")
    art = pd.read_parquet(p.kb / "artworks.parquet", columns=["artwork_id", "artist_id", "source_url"]).set_index("artwork_id")
    rows = []
    for r in caps.itertuples():
        a = art.loc[r.artwork_id]
        text = f"Visual description: {r.caption}"
        rows.append({"chunk_id": f"{r.artwork_id}#vlm_caption#0", "artwork_id": r.artwork_id, "artist_id": a.artist_id,
                     "field": "vlm_caption", "text": text, "source_url": a.source_url,
                     "n_words": len(text.split()), "strategy": "vlm"})
    out = pd.concat([chunks, pd.DataFrame(rows)], ignore_index=True)
    out.to_parquet(p.kb / "chunks_vlm.parquet", index=False)
    return {"base_chunks": len(chunks), "vlm_chunks": len(rows), "total": len(out)}


def extend_text_index(cfg: Any, batch_size: int = 32) -> dict[str, Any]:
    """Dựng index văn bản ``text_vlm`` = index ``text`` hiện có + vector của các chunk `vlm_caption`.

    Vector của 10.575 chunk cũ không đổi nên không embed lại; chỉ embed các chunk mới
    (nhanh hơn nhiều so với dựng lại toàn bộ trên máy không có GPU cho BGE-M3).
    """
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    from artrag.index.text_index import index_dir as _unused  # noqa: PLC0415,F401
    from artrag.index.vector_index import VectorIndex, compute_kb_hash, l2_normalize  # noqa: PLC0415
    from artrag.models import loaders  # noqa: PLC0415,F401
    from artrag.models.inference import embed_texts  # noqa: PLC0415
    from artrag.registry import create_registry  # noqa: PLC0415

    p = paths(cfg)
    base = VectorIndex.load(p.index / "text", expected_kb_hash=compute_kb_hash(p.data_dir))
    chunks = pd.read_parquet(p.kb / "chunks_vlm.parquet")
    new = chunks[chunks.field == "vlm_caption"]
    new = new[~new.chunk_id.isin(set(base.ids))]
    handle = create_registry(cfg).get(str(cfg.get("index.text_model", "text_embed") or "text_embed"))
    texts = [str(t).strip() for t in new.text]
    vecs = []
    for i in range(0, len(texts), batch_size):
        vecs.append(np.asarray(embed_texts(handle, texts[i : i + batch_size]), dtype=np.float32))
        if (i // batch_size) % 10 == 0:
            print(f"  {min(i + batch_size, len(texts))}/{len(texts)} (device={handle.device})", flush=True)
    matrix = l2_normalize(np.vstack([base.vectors, np.vstack(vecs)]))
    meta = dict(base.meta)
    meta.update({"n": int(matrix.shape[0]), "source_file": "chunks_vlm.parquet", "extended_from": "text",
                 "n_added": len(texts), "device": handle.device})
    out = VectorIndex.build(matrix, list(base.ids) + list(new.chunk_id), meta=meta)
    out.save(p.index / str(cfg.get("index.text_subdir", "text_vlm") or "text_vlm"))
    return {"base": len(base.ids), "added": len(texts), "total": int(matrix.shape[0]), "device": handle.device}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["generate", "chunks", "index"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--set", action="append", dest="overrides", default=[])
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    cfg = load_config(profile=a.profile, overrides=a.overrides)
    fn = {"generate": lambda: generate(cfg, a.limit, a.workers or None), "chunks": lambda: build_chunks(cfg),
          "index": lambda: extend_text_index(cfg)}[a.cmd]
    print(json.dumps(fn(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
