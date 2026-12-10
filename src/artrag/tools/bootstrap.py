"""Tự dựng dữ liệu lần đầu và đọc lại từ cache ở các lần chạy sau.

Một lệnh (hoặc một ô notebook) bảo đảm có đủ: kho tri thức (KB), ảnh, chỉ mục ảnh, chỉ mục văn bản
và caption. Thứ tự ưu tiên:

1. ``data/`` đã đủ  -> dùng luôn (không làm gì).
2. Có gói cache (``--cache-pack``) -> giải nén vào ``data/``.
3. Chưa có gì -> dựng từng bước (tải CMA, KB, tiểu sử Wikipedia, ảnh, chỉ mục, caption),
   mỗi bước bỏ qua nếu kết quả đã có (chạy tiếp được sau khi mất kết nối), rồi
   lưu gói cache để lần sau đọc lại.

Hàm ``component_status`` và ``plan_steps`` là hàm thuần, kiểm thử được không cần GPU hay mạng.

Lệnh:
    uv run python -m artrag.tools.bootstrap --profile local --cache-pack ./cache_pack.zip
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

#: Ảnh coi là đủ khi có ít nhất tỉ lệ này so với số tác phẩm (một số ảnh nguồn lỗi, không tải được).
IMAGE_COVERAGE = 0.95

COMPONENTS: tuple[str, ...] = ("kb", "images", "clip_index", "text_index", "captions")


@dataclass(frozen=True)
class Step:
    """Một bước dựng: tên thành phần, lệnh module và tham số."""

    component: str
    module: str
    args: tuple[str, ...] = ()

    def label(self) -> str:
        return f"{self.module.rsplit('.', 1)[-1]} {' '.join(self.args)}".strip()


@dataclass
class BootstrapResult:
    source: str  # "ready" | "cache_pack" | "built"
    timings: dict[str, float] = field(default_factory=dict)
    status: dict[str, bool] = field(default_factory=dict)


# ---------------------------------------------------------------- hàm thuần
def component_status(data_dir: str | Path) -> dict[str, bool]:
    """Thành phần nào của ``data_dir`` đã có (chỉ dựa trên file, không nạp model)."""
    root = Path(data_dir)
    status = {name: False for name in COMPONENTS}

    artworks = root / "kb" / "artworks.parquet"
    chunks = root / "kb" / "chunks.parquet"
    n_artworks = 0
    if artworks.is_file() and chunks.is_file():
        try:
            import pandas as pd  # noqa: PLC0415

            n_artworks = len(pd.read_parquet(artworks, columns=["artwork_id"]))
            fields = pd.read_parquet(chunks, columns=["field"])["field"]
            # KB đủ khi đã có chunk tiểu sử họa sĩ (bước làm giàu Wikipedia đã chạy).
            status["kb"] = n_artworks > 0 and bool((fields == "artist_bio").any())
        except Exception:  # noqa: BLE001 - file hỏng coi như chưa có
            status["kb"] = False

    images = root / "images"
    if n_artworks and images.is_dir():
        n_images = sum(1 for _ in images.glob("*.jpg"))
        status["images"] = n_images >= IMAGE_COVERAGE * n_artworks

    status["clip_index"] = (root / "index" / "clip" / "emb.npy").is_file()
    status["text_index"] = (root / "index" / "text" / "emb.npy").is_file()
    status["captions"] = any((root / "cache").glob("captions-*.parquet")) if (root / "cache").is_dir() else False
    return status


def plan_steps(status: dict[str, bool], profile: str, limit: int | None = None) -> list[Step]:
    """Các bước còn phải làm, theo đúng thứ tự phụ thuộc."""
    lim = ("--limit", str(limit)) if limit else ()
    prof = ("--profile", profile)
    steps: list[Step] = []
    if not status.get("kb"):
        steps += [
            Step("kb", "artrag.data.fetch_cma", (*lim, *prof)),
            Step("kb", "artrag.data.build_kb", (*lim, *prof)),
            Step("kb", "artrag.data.enrich_wiki", (*lim, *prof)),
            Step("kb", "artrag.data.build_kb", ("--with-bio", *lim, *prof)),
        ]
    if not status.get("images"):
        steps.append(Step("images", "artrag.data.images", (*lim, *prof)))
    if not status.get("clip_index"):
        steps.append(Step("clip_index", "artrag.index.clip_index", ("build", *lim, *prof)))
    if not status.get("text_index"):
        steps.append(Step("text_index", "artrag.index.text_index", ("build", *lim, *prof)))
    if not status.get("captions"):
        steps.append(Step("captions", "artrag.index.captions", ("build", *lim, *prof)))
    return steps


def is_ready(status: dict[str, bool]) -> bool:
    return all(status.get(name, False) for name in COMPONENTS)


# ---------------------------------------------------------------- thực thi
def _run(step: Step, python: str, log: Callable[[str], None]) -> float:
    cmd = [python, "-m", step.module, *step.args]
    log("$ " + " ".join(cmd))
    start = time.perf_counter()
    proc = subprocess.run(cmd, check=False)  # noqa: S603 - lệnh do chương trình dựng
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"Bước '{step.label()}' lỗi (mã {proc.returncode}) sau {elapsed:.0f}s.")
    return elapsed


def ensure(
    data_dir: str | Path,
    profile: str,
    cache_pack: str | Path | None = None,
    limit: int | None = None,
    python: str | None = None,
    log: Callable[[str], None] = print,
) -> BootstrapResult:
    """Bảo đảm ``data_dir`` đủ dữ liệu; dựng và lưu cache khi chưa có."""
    py = python or sys.executable
    root = Path(data_dir)
    status = component_status(root)
    if is_ready(status):
        log(f"Đã có đủ dữ liệu trong {root} (đọc từ cache cục bộ), bỏ qua bước dựng.")
        return BootstrapResult("ready", {}, status)

    pack = Path(cache_pack) if cache_pack else None
    if pack is not None and pack.is_file():
        log(f"Tìm thấy gói cache {pack} -> giải nén vào {root}.")
        _run(Step("cache", "artrag.tools.artifacts", ("unpack", str(pack), "--dest", str(root))), py, log)
        status = component_status(root)
        if is_ready(status):
            log("Đã đọc xong từ gói cache.")
            return BootstrapResult("cache_pack", {}, status)
        log("Gói cache chưa đủ -> dựng phần còn thiếu.")

    steps = plan_steps(status, profile, limit)
    log(f"Lần đầu chạy: dựng {len(steps)} bước (thời gian dài, kết quả được lưu lại để lần sau đọc cache).")
    timings: dict[str, float] = {}
    for step in steps:
        timings[step.label()] = _run(step, py, log)
        log(f"  xong '{step.label()}' sau {timings[step.label()]:.0f}s")

    status = component_status(root)
    missing = [name for name, ok in status.items() if not ok]
    if missing and not limit:
        raise RuntimeError(f"Dựng xong nhưng còn thiếu: {', '.join(missing)}")

    if pack is not None:
        pack.parent.mkdir(parents=True, exist_ok=True)
        _run(
            Step("cache", "artrag.tools.artifacts",
                 ("pack", "--profile", profile, "--only", "kb,images,index,cache", "--out", str(pack))),
            py,
            log,
        )
        log(f"Đã lưu gói cache: {pack}")
    return BootstrapResult("built", timings, status)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m artrag.tools.bootstrap", description=__doc__.split("\n")[0])
    parser.add_argument("--profile", default="local")
    parser.add_argument("--data-dir", default=None, help="mặc định: paths.data_dir của cấu hình")
    parser.add_argument("--cache-pack", default=None, help="file zip cache (đọc nếu có, ghi sau khi dựng xong)")
    parser.add_argument("--limit", type=int, default=None, help="chỉ dựng N phần tử (dùng để thử nhanh)")
    parser.add_argument("--status", action="store_true", help="chỉ in trạng thái các thành phần")
    args = parser.parse_args(argv)

    data_dir = args.data_dir
    if data_dir is None:
        from artrag.config import load_config, paths  # noqa: PLC0415

        data_dir = paths(load_config(profile=args.profile)).data_dir
    if args.status:
        for name, ok in component_status(data_dir).items():
            print(f"{name:12s} {'OK' if ok else 'THIẾU'}")
        return 0
    result = ensure(data_dir, args.profile, args.cache_pack, args.limit)
    print(f"bootstrap: {result.source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
