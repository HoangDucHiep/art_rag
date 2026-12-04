"""T9.6 - Đánh giá OCR trên ảnh tổng hợp (vì tranh thật trong kho gần như không có chữ đọc được).

1. ``placard``: ghép thêm dải nhãn trắng ghi **tên tranh** dưới ảnh tranh (như nhãn bảo tàng) rồi
   kiểm tra `identify_by_ocr` có tìm đúng tên tranh trong kho không; đối chứng: ảnh gốc không nhãn
   (đo tỉ lệ nhận nhầm).
2. ``cjk``: vẽ chuỗi chữ Hán lên nền giấy, đo tỉ lệ ký tự đọc đúng.

    uv run python -m artrag.eval.ocr_eval --n 100
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from artrag.config import load_config, paths

CJK_SAMPLES = ["山水圖", "花鳥畫冊", "松下高士", "清乾隆年製", "觀音菩薩像", "寒江獨釣", "春山行旅圖", "墨竹圖軸", "江山萬里", "秋林讀書"]
FONT_CANDIDATES = {
    "latin": ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "cjk": ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simsun.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"],
}


def find_font(kind: str, size: int) -> ImageFont.FreeTypeFont | None:
    for f in FONT_CANDIDATES[kind]:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return None


def with_placard(img: Image.Image, text: str) -> Image.Image:
    img = img.convert("RGB")
    font = find_font("latin", max(16, img.width // 22))
    strip_h = int(img.width / 22 * 2.4)
    out = Image.new("RGB", (img.width, img.height + strip_h), "white")
    out.paste(img, (0, 0))
    ImageDraw.Draw(out).text((12, img.height + strip_h // 4), text, fill="black", font=font)
    return out


def char_accuracy(pred: str, gold: str) -> float:
    pred_chars = [c for c in pred if not c.isspace() and c not in "|"]
    return sum(1 for c in gold if c in pred_chars) / max(1, len(gold))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    cfg = load_config(overrides=["ocr.enabled=true"])
    p = paths(cfg)
    from artrag.ocr.kb import identify_by_ocr  # noqa: PLC0415
    from artrag.ocr.reader import OCRReader, clean_lines, lines_text  # noqa: PLC0415

    kb = pd.read_parquet(p.kb / "artworks.parquet")
    kb = kb[kb.title.astype(str).str.len() >= 12]
    rng = random.Random(a.seed)
    ids = rng.sample(list(kb.artwork_id), min(a.n, len(kb)))
    tmp = Path("results/t9_ocr/_tmp"); tmp.mkdir(parents=True, exist_ok=True)
    title_of = dict(zip(kb.artwork_id, kb.title.astype(str)))
    ok = read = false_match = 0
    for aid in ids:
        src = Image.open(p.data_dir / "images" / f"{aid}.jpg")
        f = tmp / f"{aid}_placard.png"; with_placard(src, title_of[aid]).save(f)
        res = identify_by_ocr(cfg, f)
        read += bool(res["text"]); ok += res["artwork_id"] == aid
        g = tmp / f"{aid}_plain.png"; src.convert("RGB").save(g)
        r2 = identify_by_ocr(cfg, g)
        false_match += bool(r2["artwork_id"])
    reader = OCRReader(regions=("full",))
    cjk_acc, cjk_exact = [], 0
    font_ok = find_font("cjk", 40) is not None
    for s in (CJK_SAMPLES if font_ok else []):
        for size in (32, 56):
            im = Image.new("RGB", (len(s) * size + 80, size + 60), "white")
            ImageDraw.Draw(im).text((40, 30), s, fill="black", font=find_font("cjk", size))
            txt = lines_text(clean_lines(reader.read(im), 0.3, 1))
            cjk_acc.append(char_accuracy(txt, s)); cjk_exact += s in txt.replace(" ", "").replace("|", "")
    n = len(ids)
    res = {
        "n_placard": n, "placard_text_read_rate": round(read / n, 3), "placard_title_top1_acc": round(ok / n, 3),
        "plain_false_match_rate": round(false_match / n, 3),
        "cjk_synthetic_n": len(cjk_acc), "cjk_char_acc": round(sum(cjk_acc) / max(1, len(cjk_acc)), 3),
        "cjk_exact_string_rate": round(cjk_exact / max(1, len(cjk_acc)), 3), "cjk_font_found": font_ok,
    }
    Path("results/t9_ocr/synthetic_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
