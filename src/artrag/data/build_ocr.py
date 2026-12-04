"""T9.6 - Dựng dữ liệu chữ trên tranh: ``inscriptions.parquet`` (metadata CMA) và ``ocr.parquet`` (OCR).

    uv run python -m artrag.data.build_ocr inscriptions
    uv run python -m artrag.data.build_ocr ocr --limit 20        # smoke
    uv run python -m artrag.data.build_ocr ocr                    # toàn bộ 2.210 ảnh
    uv run python -m artrag.data.build_ocr report                 # thống kê + đối chiếu metadata
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from artrag.config import load_config, paths
from artrag.ocr.reader import OCRReader, OCRLine, clean_lines, has_cjk, inscription_score, lines_text

IGNORE = ("not signed", "unsigned")


def build_inscriptions(cfg: Any) -> pd.DataFrame:
    p = paths(cfg)
    kb = pd.read_parquet(p.kb / "artworks.parquet")
    ids = dict(zip(kb.cma_id.astype(int), kb.artwork_id))
    rows: list[dict[str, Any]] = []
    for f in sorted(glob.glob(str(p.data_dir / "raw" / "cma" / "page_*.json"))):
        for rec in json.load(open(f, encoding="utf-8")).get("data", []):
            aid = ids.get(int(rec["id"]))
            if not aid:
                continue
            parts = [str(x.get("inscription") or "").strip() for x in (rec.get("inscriptions") or []) if isinstance(x, dict)]
            trans = [str(x.get("inscription_translation") or "").strip() for x in (rec.get("inscriptions") or []) if isinstance(x, dict)]
            text = " | ".join(" ".join(t.split()) for t in parts if t)
            if not text or text.lower().strip(" .") in IGNORE:
                continue
            rows.append({"artwork_id": aid, "inscription": text, "translation": " | ".join(t for t in trans if t)})
    df = pd.DataFrame(rows).drop_duplicates("artwork_id")
    df.to_parquet(p.kb / "inscriptions.parquet", index=False)
    return df


def build_ocr(cfg: Any, limit: int = 0) -> pd.DataFrame:
    from PIL import Image  # noqa: PLC0415
    from tqdm import tqdm  # noqa: PLC0415

    p = paths(cfg)
    kb = pd.read_parquet(p.kb / "artworks.parquet")
    ids = list(kb.artwork_id)[: limit or None]
    conf = cfg.get("ocr", {}) or {}
    reader = OCRReader(regions=tuple(conf.get("regions", ["full", "bottom"])), upscale=float(conf.get("upscale", 2.0)))
    rows = []
    for aid in tqdm(ids, desc="ocr"):
        img_path = p.data_dir / "images" / f"{aid}.jpg"
        try:
            with Image.open(img_path) as im:
                raw = reader.read(im)
        except Exception as exc:  # noqa: BLE001
            rows.append({"artwork_id": aid, "text": "", "n_raw": 0, "mean_conf": 0.0, "has_cjk": False, "error": str(exc)})
            continue
        kept = clean_lines(raw, float(conf.get("min_conf", 0.6)), int(conf.get("min_chars", 3)))
        text = lines_text(kept)
        rows.append({
            "artwork_id": aid, "text": text, "n_raw": len(raw),
            "mean_conf": float(sum(l.conf for l in kept) / len(kept)) if kept else 0.0,
            "has_cjk": has_cjk(text), "error": "",
        })
    df = pd.DataFrame(rows)
    out = p.kb / ("ocr.parquet" if not limit else "ocr_sample.parquet")
    df.to_parquet(out, index=False)
    return df


def report(cfg: Any) -> dict[str, Any]:
    p = paths(cfg)
    kb = pd.read_parquet(p.kb / "artworks.parquet")
    ocr = pd.read_parquet(p.kb / "ocr.parquet")
    ins = pd.read_parquet(p.kb / "inscriptions.parquet")
    cjk_culture = kb.culture.astype(str).str.contains("Chinese|Japan|Korea", case=False)
    meta_cjk = int(ins.inscription.map(has_cjk).sum())
    merged = ocr.merge(ins, on="artwork_id", how="left")
    with_gold = merged[merged.inscription.notna()]
    scores = [inscription_score(t, g) if t else 0.0 for t, g in zip(with_gold.text, with_gold.inscription)]
    hit80 = sum(s >= 80 for s in scores)
    has_text = ocr.text.str.len() > 0
    # Chữ Hán: so theo ký tự (metadata CMA có phiên âm + chữ Hán xen kẽ).
    from artrag.ocr.reader import CJK_RE  # noqa: PLC0415

    cjk_gold = merged[merged.inscription.fillna("").map(has_cjk)]
    prec_hit = prec_tot = rec_hit = rec_tot = n_read = n_any_hit = 0
    for text, gold in zip(cjk_gold.text.fillna(""), cjk_gold.inscription):
        o = CJK_RE.findall(text)
        g = set(CJK_RE.findall(gold))
        rec_tot += len(g)
        if o:
            n_read += 1
            hits = sum(c in g for c in o)
            prec_hit += hits; prec_tot += len(o); rec_hit += len(set(o) & g)
            n_any_hit += hits > 0
    res = {
        "n_images": int(len(ocr)),
        "n_with_ocr_text": int(has_text.sum()),
        "pct_with_ocr_text": round(float(has_text.mean()), 4),
        "n_ocr_cjk": int(ocr.has_cjk.sum()),
        "n_cjk_culture_works": int(cjk_culture.sum()),
        "n_metadata_inscription": int(len(ins)),
        "n_metadata_inscription_cjk": meta_cjk,
        "n_gold_for_recall": int(len(with_gold)),
        "ocr_recall_vs_metadata_at80": round(hit80 / max(1, len(with_gold)), 4),
        "cjk_gold_works": int(len(cjk_gold)),
        "cjk_gold_works_ocr_read_cjk": n_read,
        "cjk_gold_works_ocr_char_hit": n_any_hit,
        "cjk_char_precision": round(prec_hit / max(1, prec_tot), 3),
        "cjk_char_recall": round(rec_hit / max(1, rec_tot), 3),
        "mean_conf_when_text": round(float(ocr[has_text].mean_conf.mean()), 3) if has_text.any() else 0.0,
    }
    out = Path("results") / "t9_ocr"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    examples = merged[has_text.values].head(40)[["artwork_id", "text", "inscription"]]
    examples.to_csv(out / "ocr_examples.csv", index=False, encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["inscriptions", "ocr", "report"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    cfg = load_config()
    if a.cmd == "inscriptions":
        df = build_inscriptions(cfg)
        print("inscriptions:", len(df))
    elif a.cmd == "ocr":
        df = build_ocr(cfg, a.limit)
        print("ocr rows:", len(df), "with text:", int((df.text.str.len() > 0).sum()))
    else:
        print(json.dumps(report(cfg), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
