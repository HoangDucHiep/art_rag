# -*- coding: utf-8 -*-
"""Hàm hiển thị cho notebook nộp bài `final_end_to_end.ipynb` (T8.5).

Mọi hàm đều thuần: nhận dữ liệu/đường dẫn, trả về chuỗi HTML, `DataFrame` hoặc
figure matplotlib; notebook chỉ việc `display(...)`. Không import model, torch
hay IPython ở mức module nên test được mà không cần GPU.
"""

from __future__ import annotations

import base64
import contextlib
import html
import io
import json
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

import pandas as pd

from artrag.app import render

THUMB_PX = 200
STYLE = (
    "font-family:sans-serif;border:1px solid #d0d7de;border-radius:8px;"
    "padding:10px;margin:6px 0;background:#fff;color:#111"
)


# ---------------------------------------------------------------------------
# Tiện ích chung
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def section(name: str) -> Iterator[None]:
    """Bọc một mục của notebook: lỗi chỉ in thông báo tiếng Việt rồi chạy tiếp."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - mục lỗi không được chặn buổi demo
        print(f"[!] Mục '{name}' gặp lỗi và được bỏ qua: {type(exc).__name__}: {exc}")
        tail = traceback.format_exc().strip().splitlines()[-3:]
        print("    " + "\n    ".join(tail))


def sh(command: str) -> int:
    """Chạy lệnh shell, in output trực tiếp (UTF-8); trả mã thoát."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    print(f"$ {command}", flush=True)
    proc = subprocess.Popen(
        command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    code = proc.wait()
    if code:
        print(f"[!] Lệnh kết thúc với mã {code}")
    return code


def _esc(value: Any, default: str = "") -> str:
    return html.escape(render._text(value, default))


def image_b64(path: str | Path, size: int = THUMB_PX) -> str:
    """Ảnh thu nhỏ (cạnh dài ``size`` px) dạng data-URI JPEG; lỗi → chuỗi rỗng."""
    try:
        from PIL import Image  # noqa: PLC0415

        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((size, size))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # noqa: BLE001
        return ""


def _img_tag(path: str | Path | None, size: int = THUMB_PX) -> str:
    uri = image_b64(path, size) if path else ""
    if not uri:
        return (
            f'<div style="width:{size}px;height:{size * 3 // 4}px;background:#eee;'
            'display:flex;align-items:center;justify-content:center;color:#888">không có ảnh</div>'
        )
    return f'<img src="{uri}" style="max-width:{size}px;max-height:{size}px;border-radius:4px"/>'


def _df_html(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:
    if not rows:
        return "<i>(trống)</i>"
    frame = pd.DataFrame(list(rows), columns=list(headers))
    return frame.to_html(index=False, escape=True, border=0, classes="rag-table")


def _read_kb(data_dir: str | Path, name: str = "artworks") -> pd.DataFrame:
    return pd.read_parquet(Path(data_dir) / "kb" / f"{name}.parquet")


# ---------------------------------------------------------------------------
# Phiên làm việc dùng chung (một registry)
# ---------------------------------------------------------------------------
def make_session(profile: str, overrides: Sequence[str] | None = None) -> SimpleNamespace:
    """Dựng cấu hình + một `ModelRegistry` dùng chung cho pipeline và công cụ ảnh."""
    from artrag.app.tools import ImageTools  # noqa: PLC0415
    from artrag.config import load_config, paths  # noqa: PLC0415
    from artrag.pipeline.rag import RAGPipeline  # noqa: PLC0415
    from artrag.registry import create_registry  # noqa: PLC0415

    cfg = load_config(profile=profile, overrides=list(overrides or []))
    registry = create_registry(cfg)
    return SimpleNamespace(
        cfg=cfg,
        registry=registry,
        pipeline=RAGPipeline(cfg, registry=registry),
        tools=ImageTools(cfg, lambda: registry),
        data_dir=paths(cfg).data_dir,
    )


def free_models(session: Any) -> int:
    """Giải phóng mọi model của phiên (RAM/VRAM) trước khi chạy tiến trình con tự nạp model.

    Registry nạp lại lazy khi cần, nên các ô phía sau vẫn dùng được `session`.
    """
    import gc  # noqa: PLC0415

    names = list(getattr(session.registry, "_handles", {}) or {})
    for name in names:
        session.registry.unload(name)
    gc.collect()
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - không có torch/CUDA thì bỏ qua
        pass
    return len(names)


def ask(session: Any, question: str, image: str | None = None, top_k: int | None = None) -> dict[str, Any]:
    """Hỏi pipeline và trả `RAGResponse.to_dict()`."""
    from artrag.pipeline.rag import RAGRequest  # noqa: PLC0415

    return session.pipeline.answer(RAGRequest(question=question, image=image, top_k=top_k)).to_dict()


def unpack_results_zip(zip_path: str | Path, dest: str | Path = ".") -> int:
    """Giải nén bản kết quả tính sẵn (tuỳ chọn); zip chứa thư mục ``results/``. Trả số file."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        zf.extractall(dest)
    return len(names)


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------
_COVERAGE_FIELDS = (
    ("description", "Mô tả"),
    ("did_you_know", "Did you know"),
    ("provenance_text", "Provenance"),
    ("exhibitions_text", "Triển lãm"),
    ("technique", "Chất liệu"),
    ("creation_date", "Niên đại"),
    ("culture", "Văn hoá"),
    ("current_location", "Vị trí"),
)


def _filled(series: pd.Series) -> pd.Series:
    return series.notna() & (series.astype(str).str.strip().replace({"nan": ""}) != "")


def kb_overview(data_dir: str | Path) -> tuple[pd.DataFrame, Any]:
    """Thống kê KB và figure (số tranh theo department + độ phủ trường).

    Trả ``(DataFrame thống kê, matplotlib Figure)``.
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt  # noqa: PLC0415

    data_dir = Path(data_dir)
    art = _read_kb(data_dir)
    stats: list[tuple[str, Any]] = [("Số tác phẩm", len(art))]
    for name, label in (("chunks", "Số chunk văn bản"), ("artists", "Số họa sĩ")):
        try:
            stats.append((label, len(_read_kb(data_dir, name))))
        except Exception:  # noqa: BLE001
            stats.append((label, "n/a"))
    img_dir = data_dir / "images"
    stats.append(("Ảnh trên đĩa", len(list(img_dir.glob("*.jpg"))) if img_dir.is_dir() else 0))
    if "artist_id" in art:
        stats.append(("Họa sĩ khác nhau", int(art["artist_id"].nunique())))
    if "department" in art:
        stats.append(("Department", int(art["department"].nunique())))
    try:
        artists = _read_kb(data_dir, "artists")
        col = "bio" if "bio" in artists else "wiki_summary"
        stats.append(("Họa sĩ có tiểu sử", int(_filled(artists[col]).sum())))
    except Exception:  # noqa: BLE001
        artists = None
    table = pd.DataFrame(stats, columns=["Chỉ số", "Giá trị"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    if "department" in art:
        counts = art["department"].fillna("(trống)").value_counts().head(12)[::-1]
        ax1.barh(counts.index, counts.values, color="#2563eb")
        for y, v in enumerate(counts.values):
            ax1.text(v, y, f" {v}", va="center", fontsize=8)
    ax1.set_title("Số tác phẩm theo department")
    cov = {label: float(_filled(art[c]).mean() * 100) for c, label in _COVERAGE_FIELDS if c in art}
    if artists is not None:
        col = "bio" if "bio" in artists else "wiki_summary"
        cov["Tiểu sử họa sĩ"] = float(_filled(artists[col]).mean() * 100)
    names = list(cov)[::-1]
    vals = [cov[n] for n in names]
    ax2.barh(names, vals, color="#16a34a")
    for y, v in enumerate(vals):
        ax2.text(min(v, 100), y, f" {v:.0f}%", va="center", fontsize=8)
    ax2.set_xlim(0, 115)
    ax2.set_title("Độ phủ trường dữ liệu (%)")
    fig.tight_layout()
    return table, fig


def sample_artworks_html(data_dir: str | Path, n: int = 8, seed: int = 0) -> str:
    """Lưới thumbnail (base64) kèm tiêu đề, họa sĩ, niên đại và link nguồn."""
    data_dir = Path(data_dir)
    art = _read_kb(data_dir)
    if "image_path" in art:
        has = art["image_path"].map(lambda p: bool(render._text(p)) and (data_dir / str(p)).is_file())
        art = art[has]
    if art.empty:
        return "<i>Không có tác phẩm nào có ảnh.</i>"
    sample = art.sample(n=min(int(n), len(art)), random_state=seed)
    cells = []
    for rec in sample.to_dict("records"):
        link = render._text(rec.get("source_url"))
        src = f'<a href="{html.escape(link)}" target="_blank">nguồn CMA</a>' if link else ""
        cells.append(
            '<div style="width:220px;margin:6px;font:13px sans-serif;vertical-align:top">'
            f'{_img_tag(data_dir / str(rec["image_path"]))}'
            f'<div><b>{_esc(rec.get("title"), "?")}</b></div>'
            f'<div>{_esc(rec.get("artist_name"), "?")}</div>'
            f'<div style="color:#555">{_esc(rec.get("creation_date"))} · {_esc(rec.get("artwork_id"))}</div>'
            f"<div>{src}</div></div>"
        )
    return '<div style="display:flex;flex-wrap:wrap">' + "".join(cells) + "</div>"


# ---------------------------------------------------------------------------
# Câu hỏi demo
# ---------------------------------------------------------------------------
def default_demo_questions() -> list[dict[str, str]]:
    """5 câu hỏi demo (lấy từ ``eval/qa.jsonl``, trùng ví dụ của giao diện Gradio)."""
    return [
        {"kind": "Trả lời được (metadata)", "question": 'Bức tranh "Mount Sainte-Victoire" do ai vẽ?'},
        {
            "kind": "Mô tả thị giác",
            "question": "Ai vẽ bức tranh một thiên thần nhỏ kéo vị thần chân dê trong rừng rậm xanh mướt "
            "về phía nữ thần, Cảnh vật yên bình với cây cối và ánh sáng tự nhiên?",
        },
        {
            "kind": "Ngoài kho (phải từ chối)",
            "question": 'Bức tranh "Chiều Chủ Nhật trên đảo La Grande Jatte" của Georges Seurat được vẽ năm nào?',
        },
        {"kind": "Tiền đề sai", "question": 'Vì sao Hubert Robert vẽ bức tranh "George III"?'},
        {"kind": "Thiếu trường dữ liệu", "question": 'Bức tranh "Antelope and deer hunt" đã bán với giá bao nhiêu?'},
    ]


def demo_image_path(data_dir: str | Path) -> str | None:
    """Một ảnh trong KB dùng cho demo upload (ảnh đầu tiên theo tên)."""
    images = sorted((Path(data_dir) / "images").glob("*.jpg"))
    return str(images[0]) if images else None


# ---------------------------------------------------------------------------
# Thẻ kết quả pipeline
# ---------------------------------------------------------------------------
def response_html(response: Mapping[str, Any], data_dir: str | Path, question: str = "") -> str:
    """Thẻ đầy đủ: câu hỏi, trạng thái, câu trả lời, gallery, bảng bằng chứng, trace."""
    evidence = list(response.get("evidence") or [])
    resolver = render.make_image_resolver(Path(data_dir) / "images")
    cited = {render.normalize_label(c) for c in response.get("citations") or []}
    tiles = []
    for item in evidence:
        label = str(item.get("label") or "")
        star = "★ " if render.normalize_label(label) in cited else ""
        tiles.append(
            '<div style="width:210px;margin:4px;font:12px sans-serif">'
            f"{_img_tag(resolver(item))}"
            f'<div>{star}<b style="color:{render.badge_color(label)}">[{html.escape(label)}]</b> '
            f'{_esc(item.get("title"), "?")} — {_esc(item.get("artist"), "?")} '
            f"({render._fmt_score(render._final_score(item))})</div></div>"
        )
    gallery = '<div style="display:flex;flex-wrap:wrap">' + "".join(tiles) + "</div>" if tiles else ""
    q = f'<div><b>Câu hỏi:</b> {html.escape(question)}</div>' if question else ""
    color = "#b91c1c" if response.get("abstained") else "#15803d"
    return (
        f'<div style="{STYLE}">{q}'
        f'<div style="margin:6px 0;color:{color};font-weight:bold">{html.escape(render.status_badge(response))}</div>'
        f"{render.render_answer_html(response.get('answer', ''), evidence)}"
        f"<h4>Gallery bằng chứng</h4>{gallery or '<i>(không có)</i>'}"
        f"<h4>Bảng bằng chứng</h4>{_df_html(render.evidence_rows(evidence), render.EVIDENCE_HEADERS)}"
        f"<h4>Trace theo bước</h4>{_df_html(render.trace_step_rows(response.get('trace') or {}), render.TRACE_HEADERS)}"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Retrieval, caption, VQA
# ---------------------------------------------------------------------------
def _hit_cards(rows: Sequence[Mapping[str, Any]], score_keys: Sequence[str]) -> str:
    out = []
    for r in rows:
        sc = r.get("scores") or {}
        text = " · ".join(f"{k}={sc[k]:.3f}" for k in score_keys if sc.get(k) is not None)
        out.append(
            '<div style="display:inline-block;width:170px;margin:3px;vertical-align:top;font:12px sans-serif">'
            f"{_img_tag(r.get('image_path'), 160)}"
            f'<div><b>#{r.get("rank")}</b> {_esc(r.get("title"), "?")}</div>'
            f'<div style="color:#555">{_esc(r.get("artist"))}</div><div>{html.escape(text)}</div></div>'
        )
    return "".join(out) or "<i>(không có kết quả)</i>"


def search_compare_html(result: Mapping[str, Any], query: str = "") -> str:
    """Hai cột: CLIP-only và CLIP+BLIP-ITM từ `ImageTools.search`."""
    lat = result.get("latency") or {}

    def ms(key: str) -> str:
        parts = lat.get(key) or {}
        return ", ".join(f"{k}={v}ms" for k, v in parts.items())

    warn = f'<div style="color:#b45309">⚠ {_esc(result.get("warning"))}</div>' if result.get("warning") else ""
    head = f"<div><b>Truy vấn:</b> {html.escape(query)} → <i>{_esc(result.get('clip_text'))}</i></div>" if query else ""
    col = 'style="width:50%;vertical-align:top;padding:4px;border:1px solid #ddd"'
    return (
        f'<div style="{STYLE}">{head}{warn}<table style="width:100%"><tr>'
        f"<td {col}><h4>CLIP-only</h4><small>{html.escape(ms('clip'))}</small><br>"
        f"{_hit_cards(result.get('clip') or [], ('clip',))}</td>"
        f"<td {col}><h4>CLIP + BLIP-ITM</h4><small>{html.escape(ms('rerank'))}</small><br>"
        f"{_hit_cards(result.get('rerank') or [], ('clip', 'itm', 'final'))}</td>"
        "</tr></table></div>"
    )


def caption_compare_table(results: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> pd.DataFrame:
    """Bảng so sánh decoding caption: nhãn, caption, thời gian (ms)."""
    return pd.DataFrame(
        [{"Decoding": lab, "Caption": r.get("caption", ""), "ms": r.get("ms")} for lab, r in zip(labels, results)]
    )


def vqa_html(image_path: str | Path, caption_result: Mapping[str, Any] | None, vqa_rows: Sequence[Mapping[str, Any]]) -> str:
    """Ảnh + caption + bảng hỏi đáp VQA (câu hỏi, trả lời, độ tin cậy, thời gian)."""
    cap = (caption_result or {}).get("caption", "")
    rows = [[r.get("q", ""), r.get("a", ""), f"{float(r.get('conf', 0)):.3f}", r.get("ms", "")] for r in vqa_rows]
    return (
        f'<div style="{STYLE};display:flex;gap:16px"><div>{_img_tag(image_path, 280)}</div>'
        f"<div><div><b>Caption:</b> {_esc(cap)}</div><h4>VQA</h4>"
        f'{_df_html(rows, ["Câu hỏi", "Trả lời", "Tin cậy", "ms"])}</div></div>'
    )


# ---------------------------------------------------------------------------
# Kết quả đánh giá
# ---------------------------------------------------------------------------
def results_tables(results_dir: str | Path) -> dict[str, pd.DataFrame]:
    """``tên bảng → DataFrame`` từ ``results/tables/*.csv`` (sắp theo tên)."""
    out: dict[str, pd.DataFrame] = {}
    for path in sorted((Path(results_dir) / "tables").glob("*.csv")):
        try:
            out[path.stem] = pd.read_csv(path)
        except Exception:  # noqa: BLE001 - CSV rỗng/hỏng thì bỏ qua
            continue
    return out


def show_figures(results_dir: str | Path) -> list[Path]:
    """Danh sách PNG trong ``results/figures`` (sắp theo tên)."""
    return sorted((Path(results_dir) / "figures").glob("*.png"))


def read_text_file(path: str | Path) -> str:
    """Đọc file văn bản UTF-8; thiếu file → chuỗi rỗng."""
    p = Path(path)
    return p.read_text(encoding="utf-8") if p.is_file() else ""


def error_examples(results_dir: str | Path, exp: str, n_ok: int = 3, n_fail: int = 3) -> pd.DataFrame:
    """Mẫu thành công (``primary_label == OK``) và thất bại từ ``error_analysis.csv``."""
    path = Path(results_dir) / exp / "error_analysis.csv"
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    ok = df[df["primary_label"] == "OK"].head(n_ok)
    fail = df[df["primary_label"] != "OK"].head(n_fail)
    cols = [c for c in ("qid", "group", "question_vi", "primary_label", "answer", "gold_answer") if c in df]
    return pd.concat([ok, fail])[cols].reset_index(drop=True)


def prediction_response(results_dir: str | Path, exp: str, qid: str) -> dict[str, Any] | None:
    """Phản hồi đã lưu của một ``qid`` trong ``predictions_qa.jsonl`` (mục cuối thắng)."""
    path = Path(results_dir) / exp / "predictions_qa.jsonl"
    if not path.is_file():
        return None
    found = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("qid") == qid and isinstance(rec.get("response"), dict):
            found = rec["response"]
    return found


# ---------------------------------------------------------------------------
# Gradio
# ---------------------------------------------------------------------------
def launch_gradio(session: Any, share: bool = False, block: bool = False) -> Any:
    """Dựng và mở giao diện Gradio, dùng lại pipeline/registry của phiên.

    ``block=False`` (`prevent_thread_lock`) để ô lệnh không treo khi chạy local.
    In link local và link public (nếu có); trả về đối tượng `gr.Blocks`.
    """
    from artrag.app.gradio_app import build_app  # noqa: PLC0415
    from artrag.config import Config, deep_merge  # noqa: PLC0415
    from artrag.pipeline.rag import RAGPipeline  # noqa: PLC0415

    default_backend = str(session.cfg.get("llm.backend", ""))

    def factory(cfg: Any, backend: str) -> Any:
        if backend == default_backend:
            return session.pipeline
        raw = cfg.raw if isinstance(cfg, Config) else dict(cfg)
        return RAGPipeline(Config(deep_merge(raw, {"llm": {"backend": backend}})), registry=session.registry)

    demo = build_app(session.cfg, pipeline_factory=factory)
    _, local_url, share_url = demo.launch(share=share, prevent_thread_lock=not block, show_error=True)
    print(f"Local URL: {local_url}")
    if share_url:
        print(f"Link công khai (gửi cho giảng viên): {share_url}")
    return demo
