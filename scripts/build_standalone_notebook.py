#!/usr/bin/env python
"""Sinh `notebooks/final_end_to_end_standalone.ipynb`: notebook tự chứa NGUYÊN VĂN mã nguồn đã đo trong báo cáo.

Mỗi file của gói `artrag` (và `configs/`, `eval/*.jsonl`, một phần `results/`) được nhúng vào notebook:
mỗi file mã là một ô `%%writefile` byte-giống bản trong repo, ghi ra `<WORK>/art_rag/` đúng cấu trúc repo
(vì `REPO_ROOT` của `artrag.config` = cha của `src/`). Ô kiểm hash in "N/N file khớp".
Phần còn lại của notebook (dựng dữ liệu + demo + đánh giá) lấy từ `scripts/standalone_skeleton.ipynb`.

    python scripts/build_standalone_notebook.py            # ghi notebooks/final_end_to_end_standalone.ipynb
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
OUT = REPO / "notebooks" / "final_end_to_end_standalone.ipynb"
SKELETON = REPO / "scripts" / "standalone_skeleton.ipynb"

ENTRIES = [
    "artrag.report.notebook", "artrag.app.gradio_app", "artrag.app.system", "artrag.tools.bootstrap", "artrag.tools.artifacts",
    "artrag.eval.run_eval", "artrag.eval.aggregate", "artrag.eval.error_analysis", "artrag.eval.ocr_eval",
    "artrag.data.fetch_cma", "artrag.data.build_kb", "artrag.data.enrich_wiki", "artrag.data.images", "artrag.index.clip_index", "artrag.index.text_index", "artrag.index.captions",
    "artrag.pipeline.rag",
]
RESULT_DIRS = ["tables", "figures", "t9_ocr"]                  # + một phần results/base (xem build())
BASE_KEEP = ["config.yaml", "metrics.json", "error_analysis.csv", "error_summary.md"]
CONFIG_KEEP = ["default.yaml", "models.yaml", "qtype_rules.yaml", "vqa_questions.yaml", "experiments/base.yaml"]
CONFIG_KEEP_DIRS = ["profiles", "prompts"]
MAX_CELL_BYTES = 110_000                                       # tách ô mã lớn hơn ngưỡng này


def _mod_path(mod: str) -> Path | None:
    p = SRC / (mod.replace(".", "/") + ".py")
    if p.exists():
        return p
    p = SRC / mod.replace(".", "/") / "__init__.py"
    return p if p.exists() else None


def _docstring_only_init(p: Path) -> bool:
    if p.name != "__init__.py" or p.parent == SRC / "artrag":
        return False
    return all(isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)
               for n in ast.parse(p.read_text(encoding="utf-8")).body)


def closure() -> list[Path]:
    seen: dict[str, Path] = {}
    stack = list(ENTRIES)
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        p = _mod_path(m)
        if p is None:
            continue
        seen[m] = p
        parts = m.split(".")
        stack += [".".join(parts[:i]) for i in range(1, len(parts))]
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Import):
                stack += [a.name for a in n.names if a.name.startswith("artrag")]
            elif isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    pk = m.split(".")
                    pk = pk if p.name == "__init__.py" else pk[:-1]
                    pk = pk[: len(pk) - (n.level - 1)]
                    base = ".".join(pk + ([n.module] if n.module else []))
                if base.startswith("artrag"):
                    stack.append(base)
                    stack += [base + "." + a.name for a in n.names]
    keep = [p for p in set(seen.values()) if not _docstring_only_init(p)]
    return sorted(keep, key=lambda p: p.as_posix())


def norm_hash(text: str) -> str:
    """SHA-256 của nội dung đã chuẩn hoá xuống dòng (CRLF->LF) và bỏ dòng trống cuối (khác biệt do %%writefile/hệ điều hành)."""
    return hashlib.sha256(text.replace("\r\n", "\n").rstrip("\n").encode("utf-8")).hexdigest()


def sha(path: Path) -> str:
    return norm_hash(path.read_text(encoding="utf-8"))


_cell_n = 0


def _cell(kind: str, text: str) -> dict:
    global _cell_n
    _cell_n += 1
    cid = hashlib.sha1(f"{_cell_n}:{text[:80]}".encode()).hexdigest()[:8]
    base = {"cell_type": kind, "id": cid, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


def md(text: str) -> dict:
    return _cell("markdown", text)


def code(text: str) -> dict:
    return _cell("code", text)


def skeleton_cells() -> list[dict]:
    nb = json.loads(SKELETON.read_text(encoding="utf-8"))
    return [{"cell_type": c["cell_type"], "text": "".join(c["source"])} for c in nb["cells"]]


def base_predictions_subset() -> str:
    """Chỉ giữ dự đoán `base` của các câu notebook thực sự dùng: 14 câu test đầu (mục 11, --limit 10) + các ca minh hoạ ở mục 9."""
    sys.path.insert(0, str(SRC))
    import os
    os.chdir(REPO)
    from artrag.report import notebook as nb  # noqa: PLC0415

    keep = [json.loads(l)["qid"] for l in (REPO / "eval" / "qa.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l)["split"] == "test"][:14]
    keep += list(nb.error_examples("results", "base", n_ok=3, n_fail=3)["qid"])
    keep = set(keep)
    lines = [l for l in (REPO / "results/base/predictions_qa.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip() and json.loads(l)["qid"] in keep]
    return "\n".join(lines) + "\n"


def appendix_cells(files: list[Path]) -> list[dict]:
    """Phụ lục A: mỗi file là một khối <details> (thu gọn) chứa mã nguyên văn; gom theo thư mục, mỗi ô markdown <= MAX_CELL_BYTES."""
    groups: dict[str, list[Path]] = {}
    for p in files:
        parts = p.relative_to(SRC / "artrag").parts
        groups.setdefault(parts[0] if len(parts) > 1 else "(gốc)", []).append(p)
    cells = [md("---\n## Phụ lục A. Mã nguồn hệ thống\n\n"
                f"Toàn bộ {len(files)} file mã của package `artrag` (đúng nội dung mà ô nạp mã ở mục 2c ghi ra đĩa, đã kiểm hash). "
                "Chỉ để **đọc**, không cần chạy. Bấm vào tên file để mở. Gom theo thư mục: " + ", ".join(f"`{g}`" for g in sorted(groups)) + ".")]
    for name in sorted(groups):
        buf, size, part = [], 0, 1

        def flush():
            nonlocal buf, size, part
            if buf:
                cells.append(md(f"### artrag/{name}" + (f" (phần {part})" if part > 1 or len(groups[name]) > len(buf) else "") + "\n\n" + "\n".join(buf)))
                buf, size, part = [], 0, part + 1

        for p in groups[name]:
            text = p.read_text(encoding="utf-8").replace("\r\n", "\n")
            n = len(text.encode())
            if buf and size + n > MAX_CELL_BYTES:
                flush()
            fence = "~~~~" if "```" in text else "```"
            buf.append(f"<details><summary><code>{p.relative_to(SRC).as_posix()}</code> ({text.count(chr(10)) + 1} dòng)</summary>\n\n{fence}python\n{text.rstrip(chr(10))}\n{fence}\n\n</details>\n")
            size += n
        flush()
    return cells


def group_cells(files: list[Path]) -> list[dict]:
    """(không còn dùng) Gộp các file mã theo thư mục thành ô ẩn (form)."""
    groups: dict[str, list[Path]] = {}
    for p in files:
        parts = p.relative_to(SRC / "artrag").parts
        groups.setdefault(parts[0] if len(parts) > 1 else "(gốc)", []).append(p)
    cells: list[dict] = []
    for name in sorted(groups):
        batch, size, part = [], 0, 1
        paths = groups[name]
        for i, p in enumerate(paths):
            n = len(p.read_bytes())
            if batch and size + n > MAX_CELL_BYTES:
                cells.append(_src_cell(name, batch, part)); batch, size, part = [], 0, part + 1
            batch.append(p); size += n
        if batch:
            cells.append(_src_cell(name, batch, part if part > 1 else 0))
    return cells


def raw_body(text: str, where) -> str:
    """Nội dung dạng chuỗi thô r\'\'\'...\'\'\' (code hiện nguyên dạng, đọc được). Dừng nếu không nhúng an toàn được."""
    if "\'\'\'" in text or text.endswith("\\") or "\r" in text:
        raise SystemExit(f"{where}: không nhúng được dạng chuỗi thô (chứa ba dấu nháy đơn / kết thúc bằng backslash / CR)")
    return text if text.endswith("\n") else text + "\n"


def _src_cell(group: str, batch: list[Path], part: int) -> dict:
    title = f"Mã nguồn: artrag/{group}" + (f" (phần {part})" if part else "")
    body = [f'#@title {title} ({len(batch)} file) — bấm "Show code" để xem {{ display-mode: "form" }}', "_FILES = {"]
    for p in batch:
        text = p.read_text(encoding="utf-8")
        body.append(f"  {p.relative_to(REPO).as_posix()!r}: r\'\'\'" + raw_body(text, p) + "\'\'\',")
    body.append("}")
    body += ["for _rel, _text in _FILES.items():",
             "    _p = Path(WORK) / \"art_rag\" / _rel",
             "    _p.parent.mkdir(parents=True, exist_ok=True)",
             "    with open(_p, \"w\", encoding=\"utf-8\", newline=\"\\n\") as _f:",
             "        _f.write(_text)",
             f"print(\"Đã ghi {len(batch)} file: artrag/{group}\")"]
    return code("\n".join(body) + "\n")


def build() -> dict:
    sk = skeleton_cells()
    files = closure()
    rel = lambda p: p.relative_to(REPO).as_posix()  # noqa: E731
    manifest = {rel(p): sha(p) for p in files}
    cfg_paths = [REPO / "configs" / k for k in CONFIG_KEEP] + [q for d in CONFIG_KEEP_DIRS for q in sorted((REPO / "configs" / d).rglob("*")) if q.is_file()]
    cfg_files = {p.relative_to(REPO).as_posix(): p.read_text(encoding="utf-8") for p in cfg_paths}
    eval_files = {"eval/qa.jsonl": (REPO / "eval" / "qa.jsonl").read_text(encoding="utf-8")}
    for k in list(cfg_files) + list(eval_files):
        manifest[k] = norm_hash(cfg_files.get(k) or eval_files[k])

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for d in RESULT_DIRS:
            for p in sorted((REPO / "results" / d).rglob("*")):
                if p.is_file():
                    if p.suffix == ".png":                      # biểu đồ: giảm bảng màu để notebook nhẹ (nội dung không đổi)
                        from PIL import Image
                        bio = io.BytesIO()
                        Image.open(p).convert("RGB").quantize(colors=96).save(bio, "PNG", optimize=True)
                        z.writestr(p.relative_to(REPO).as_posix(), bio.getvalue())
                    else:
                        z.write(p, p.relative_to(REPO).as_posix())
        for name in BASE_KEEP:
            z.write(REPO / "results" / "base" / name, f"results/base/{name}")
        z.writestr("results/base/predictions_qa.jsonl", base_predictions_subset())
    results_b64 = base64.b64encode(buf.getvalue()).decode()

    cells: list[dict] = []

    # --- 0. Giới thiệu -----------------------------------------------------------------
    intro = sk[0]["text"]
    intro = intro.replace("(bản tự dựng dữ liệu + cache)", "(bản độc lập: tự chứa mã nguồn + tự dựng dữ liệu + cache)")
    intro = intro.replace("> Bản này không cần tải sẵn `artifacts.zip`: lần chạy đầu tự dựng dữ liệu, chỉ mục và caption rồi lưu cache; các lần sau đọc lại cache.",
                          "> Bản **độc lập**: không cần clone repo, không cần tải `artifacts.zip`. **Toàn bộ mã nguồn của hệ thống được nhúng nguyên văn trong mục 2c** "
                          "(byte-giống bản đã dùng để đo kết quả trong báo cáo, có ô kiểm hash). Lần chạy đầu tự dựng dữ liệu, chỉ mục và caption rồi lưu cache; các lần sau đọc lại cache.")
    intro = intro.replace("Mọi ô lệnh chỉ gọi hàm trong package `artrag` hoặc CLI `python -m artrag...`; hàm hiển thị nằm ở `artrag.report.notebook`.",
                          "Mã của package `artrag` được ghi ra đĩa từ các ô ở mục 2c rồi các ô sau gọi lại đúng các hàm/CLI đó; hàm hiển thị nằm ở `artrag.report.notebook`.")
    intro = intro.replace("8. Đánh giá: chạy nhỏ, ma trận đầy đủ (tuỳ chọn), bảng và biểu đồ\n9. Phân tích lỗi\n10. Giao diện Gradio\n11. Kết luận",
                          "8. Đánh giá: chạy nhỏ, ma trận đầy đủ (tuỳ chọn), bảng và biểu đồ\n9. Phân tích lỗi\n10. OCR chữ trên ảnh\n11. Đối chiếu với kết quả báo cáo\n12. Giao diện Gradio\n13. Kết luận")
    intro = intro.replace("2. Cài đặt môi trường (chỉ Colab)", "2. Cài đặt môi trường và mã nguồn nhúng (2c)")
    cells.append(md(intro))

    # --- 1. Cấu hình -------------------------------------------------------------------
    cells.append(md(sk[1]["text"].replace("Notebook tự tải dữ liệu", "Notebook tự tải dữ liệu") + "\n\n`BUILD_LIMIT` nhỏ (ví dụ 20) chỉ để chạy thử; **đặt `None` để dựng đủ ~2.210 tranh**. "
                    "Nếu cache cũ không khớp `BUILD_LIMIT`, notebook tự xoá và dựng lại."))
    cfg = sk[2]["text"]
    cfg = cfg.replace('REPO_URL = "https://github.com/HoangDucHiep/art_rag.git"\n', "")
    cfg = cfg.replace("cache_pack.zip", "cache_pack_standalone.zip")
    cfg = cfg.replace("else None)", 'else os.environ.get("SA_CACHE"))')
    cfg = cfg.replace('RESULTS_PATH = ""                      # (tuỳ chọn) results.zip chứa thư mục results/ tính sẵn, trên Drive\n', "")
    cfg = "\n".join(l for l in cfg.splitlines() if not l.startswith(("RUN_FULL_MATRIX", "REGENERATE_TABLES"))) + "\n"
    cfg += (
        '\nWORK = "/kaggle/working" if IN_KAGGLE else "/content" if IN_COLAB else os.environ.get("SA_WORK", str(Path.cwd()))\n'
        "Path(WORK).mkdir(parents=True, exist_ok=True)\n"
        "os.chdir(WORK)                                      # các ô %%writefile ở mục 2c ghi tương đối từ thư mục này\n"
        'ROOT = Path(WORK) / "art_rag"                       # gốc \'repo\' được dựng lại từ mã nhúng\n'
        'EXTRA_OVERRIDES = []                                # ví dụ ["llm.backend=flan_t5", "llm.model=flan_t5"]\n'
        'if PROFILE == "api" and not (os.environ.get("NVIDIA_API_KEY") or os.environ.get("SECOND_NVIDIA_API_KEY")):\n'
        '    EXTRA_OVERRIDES.append("llm.fallback=null")      # profile api mặc định dự phòng NVIDIA NIM; không có khoá NIM thì chỉ dùng Groq\n'
        'SET_ARGS = " ".join(f"--set {x}" for x in EXTRA_OVERRIDES)\n'
    )
    cells.append(code(cfg))

    # --- 2. Cài đặt --------------------------------------------------------------------
    cells.append(md("## 2. Cài đặt môi trường\n\nKiểm tra GPU, cài các thư viện còn thiếu (giữ torch có sẵn của Colab), gắn Google Drive (nơi lưu cache). "
                    "`protobuf>=7.36.1` cần runtime khởi động lại một lần: nếu notebook tự ngắt thì chọn *Runtime → Run all* một lần nữa. "
                    "*Tiêu chí:* khả năng tái lập (reproducibility)."))
    cells.append(code(
        "import subprocess\n\n"
        "def sh(cmd):\n"
        '    """Chạy lệnh shell và in output trực tiếp (dùng trước khi mã nhúng được ghi ra đĩa nên không import từ package)."""\n'
        '    print("$", cmd, flush=True)\n'
        "    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding=\"utf-8\", errors=\"replace\")\n"
        "    for line in p.stdout:\n"
        '        print(line, end="")\n'
        "    return p.wait()\n\n"
        "def sh_ok(cmd):\n"
        '    """Như sh nhưng dừng ngay (kèm mã lỗi) nếu lệnh thất bại, để không dựng thiếu thành phần mà không biết."""\n'
        "    rc = sh(cmd)\n"
        "    if rc != 0:\n"
        '        raise RuntimeError(f"Lệnh thất bại (mã {rc}): {cmd}. Xem log ngay phía trên để biết nguyên nhân.")\n'
        "    return rc\n\n"
        "if IN_COLAB or IN_KAGGLE:\n"
        '    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")\n'
        "    sh(f\"{sys.executable} -m pip install -q 'transformers>=4.46,<4.47' 'accelerate>=1.1,<1.6' 'sentence-transformers>=4.1,<5' \"\n"
        '       "faiss-cpu diskcache rapidfuzz bitsandbytes python-dotenv sentencepiece \'protobuf>=7.36.1\' pyyaml pydantic pandas pyarrow "\n'
        "       \"'gradio>=6.17' matplotlib rapidocr-onnxruntime tqdm\")\n"
        "    import google.protobuf as _gp\n"
        "    if tuple(int(x) for x in _gp.__version__.split(\".\")[:2]) < (7, 36):\n"
        '        print(f"protobuf đang nạp là {_gp.__version__} (< 7.36). Runtime sẽ tự khởi động lại; hãy chọn Runtime -> Run all một lần nữa.")\n'
        "        os.kill(os.getpid(), 9)\n"
        "    if IN_COLAB:\n"
        "        from google.colab import drive\n"
        '        drive.mount("/content/drive")          # nơi lưu file cache giữa các phiên\n'
        "        Path(CACHE_PACK).parent.mkdir(parents=True, exist_ok=True)\n"
        "else:\n"
        '    print("Chạy local: dùng môi trường Python hiện tại (cần đã cài các thư viện của dự án). Thư mục làm việc:", WORK)\n'))

    # --- 2c. Mã nguồn nhúng ------------------------------------------------------------
    cells.append(md(
        "## 2c. Mã nguồn hệ thống (nhúng nguyên văn)\n\n"
        f"Các ô dưới đây (**{len(files)} file mã**) là toàn bộ mã của package `artrag` mà hệ thống dùng, nhúng **nguyên văn, không chỉnh sửa**: "
        "đó chính là mã đã chạy ra kết quả trong báo cáo. Để notebook nhẹ, mã được **nén vào một ô ẩn** (ghi ra `art_rag/src/artrag/...`); "
        "cấu hình (`configs/`), bộ câu hỏi đánh giá (`eval/`) và kết quả đã đo (`results/`) cũng được ghi ra, rồi ô kiểm hash xác nhận từng file khớp bản gốc. "
        "**Muốn đọc mã: xem Phụ lục A ở cuối notebook** (mỗi file một khối, bấm để mở). Các mục phía sau chỉ gọi lại các hàm/CLI này."))
    # gói mã + cấu hình + bộ câu hỏi thành một zip nén (ô ẩn); phụ lục cuối notebook hiển thị cùng các file đó dạng đọc được
    cbuf = io.BytesIO()
    with zipfile.ZipFile(cbuf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            z.writestr(rel(p), p.read_text(encoding="utf-8").replace("\r\n", "\n"))
        for k, v in {**cfg_files, **eval_files}.items():
            z.writestr(k, v.replace("\r\n", "\n"))
    with zipfile.ZipFile(io.BytesIO(cbuf.getvalue())) as z:           # kiểm: giải nén ra đúng hash đã khai
        assert all(norm_hash(z.read(k).decode("utf-8")) == h for k, h in manifest.items()), "gói mã không khớp manifest"
    cells.append(md("### Nạp mã nguồn, cấu hình và kết quả đã đo\n\nHai ô **thu gọn** bên dưới chứa gói mã nén (`zlib`) và gói kết quả đã đo; chúng chỉ ghi file ra đĩa. "
                    "Mã nguồn đọc được ở **Phụ lục A** cuối notebook (từng file một)."))
    cells.append(code(
        f'#@title Gói mã nguồn nén ({len(files)} file mã + cấu hình + bộ câu hỏi) — đọc code ở Phụ lục A cuối notebook {{ display-mode: "form" }}\n'
        "import base64, io, zipfile\n"
        "_C = (\n" + "\n".join(f'    "{c}"' for c in (lambda s: [s[i:i + 120] for i in range(0, len(s), 120)])(base64.b64encode(cbuf.getvalue()).decode())) + "\n)\n"
        "with zipfile.ZipFile(io.BytesIO(base64.b64decode(_C))) as _z:\n"
        "    _z.extractall(Path(WORK) / \"art_rag\")\n"
        "    print(\"Đã ghi\", len(_z.namelist()), \"file mã nguồn/cấu hình\")\n"))
    chunks = [results_b64[i:i + 120] for i in range(0, len(results_b64), 120)]
    cells.append(code(
        '#@title Kết quả đã đo (results/: bảng T1-T5, biểu đồ, dự đoán của thí nghiệm base, OCR) — dữ liệu nhúng sẵn { display-mode: "form" }\n'
        "import base64, io, zipfile\n"
        "_R = (\n" + "\n".join(f'    "{c}"' for c in chunks) + "\n)\n"
        "with zipfile.ZipFile(io.BytesIO(base64.b64decode(_R))) as _z:\n"
        "    _z.extractall(Path(WORK) / \"art_rag\")\n"
        "    print(\"Đã giải nén\", len(_z.namelist()), \"file kết quả đã đo\")\n"))
    cells.append(code(
        "# Kiểm tra: từng file mã/cấu hình vừa ghi phải trùng SHA-256 với bản đã dùng để đo kết quả.\n"
        "import hashlib\n"
        "def _nh(t):  # chuẩn hoá CRLF->LF và dòng trống cuối (khác biệt do %%writefile/hệ điều hành), nội dung giữ nguyên\n"
        "    return hashlib.sha256(t.replace(\"\\r\\n\", \"\\n\").rstrip(\"\\n\").encode(\"utf-8\")).hexdigest()\n"
        "MANIFEST = " + json.dumps(manifest, indent=1) + "\n"
        "bad = [k for k, h in MANIFEST.items() if not (Path(WORK) / \"art_rag\" / k).is_file()\n"
        "       or _nh((Path(WORK) / \"art_rag\" / k).read_text(encoding=\"utf-8\")) != h]\n"
        "print(f\"{len(MANIFEST) - len(bad)}/{len(MANIFEST)} file khớp bản đã đo\" + (\"  -> LỆCH: \" + \", \".join(bad[:5]) if bad else \"  ✔\"))\n"
        "assert not bad, \"Mã nhúng không khớp bản gốc\"\n\n"
        "# Đưa package vào đường dẫn (cả cho các lệnh `python -m artrag...` chạy bằng tiến trình con)\n"
        "os.chdir(ROOT)\n"
        "sys.path.insert(0, str(ROOT / \"src\"))\n"
        "os.environ[\"PYTHONPATH\"] = str(ROOT / \"src\") + os.pathsep + os.environ.get(\"PYTHONPATH\", \"\")\n"
        "import artrag.config as _cfgmod\n"
        "print(\"REPO_ROOT của hệ thống:\", _cfgmod.REPO_ROOT)\n"))

    # --- 2b. Dựng dữ liệu (từ skeleton) -----------------------------------------------
    body = sk[5:]
    body = [c for c in body if not (c["cell_type"] == "code" and (c["text"].startswith("if RUN_FULL_MATRIX:")
            or c["text"].startswith('with section("Tổng hợp, hiệu chỉnh, biểu đồ")')))]
    for c in body:
        t = c["text"]
        t = t.replace("--task both", "--task qa")
        if c["cell_type"] == "code" and ("artrag.index." in t or "artrag.data." in t or "artrag.tools.artifacts" in t) and "sh_ok" not in t:
            t = t.replace('sh(f"{PY}', 'sh_ok(f"{PY}')
        if c["cell_type"] == "code" and t.startswith('if not component_status(DATA)["images"]:'):
            t = (
                "def _images_linked(d):    # bảng KB phải có cột image_path trỏ tới file ảnh (build_kb dựng lại bảng sẽ làm mất cột này)\n"
                "    f = Path(d) / \"kb\" / \"artworks.parquet\"\n"
                "    if not f.is_file():\n"
                "        return False\n"
                "    import pandas as pd\n"
                "    fr = pd.read_parquet(f)\n"
                "    return \"image_path\" in fr and fr[\"image_path\"].notna().mean() > 0.9\n\n"
                "if not component_status(DATA)[\"images\"] or not _images_linked(DATA):\n"
                "    BUILT_SOMETHING = True\n"
                "    sh_ok(f\"{PY} -m artrag.data.images {LIM} --profile {BUILD_PROFILE}\")   # ảnh đã tải thì bỏ qua, chỉ điền lại image_path\n"
                "else:\n"
                "    print(\"Ảnh đã có và đã gắn vào KB -> bỏ qua\")\n")
        t = t.replace("(b) Ma trận thí nghiệm đầy đủ chỉ chạy khi `RUN_FULL_MATRIX = True`.\n(c) Tổng hợp bảng, hiệu chỉnh ngưỡng từ chối, vẽ biểu đồ.\n(d) Hiển thị",
                      "(b) Hiển thị")
        if c["cell_type"] == "code" and t.startswith("from artrag.tools.bootstrap import component_status, is_ready"):
            t = (
                "from artrag.tools.bootstrap import component_status, is_ready\n\n"
                "DATA = Path(\"data\").resolve()\n"
                "LIM = f\"--limit {BUILD_LIMIT}\" if BUILD_LIMIT else \"\"     # chạy thử nhanh khi đặt BUILD_LIMIT\n"
                "PY = sys.executable\n\n"
                "def _kb_rows(d):\n"
                "    f = Path(d) / \"kb\" / \"artworks.parquet\"\n"
                "    if not f.is_file():\n"
                "        return 0\n"
                "    import pandas as pd\n"
                "    return len(pd.read_parquet(f, columns=[\"artwork_id\"]))\n\n"
                "def _cache_matches(d):\n"
                "    n = _kb_rows(d)\n"
                "    return (n == BUILD_LIMIT) if BUILD_LIMIT else n >= 1500    # dựng đủ => phải có >= 1.500 tranh\n\n"
                "# Có file cache mà dữ liệu chưa đủ -> đọc lại từ cache\n"
                "if CACHE_PACK and Path(CACHE_PACK).is_file() and not is_ready(component_status(DATA)):\n"
                "    print(\"Tìm thấy file cache -> giải nén:\", CACHE_PACK)\n"
                "    sh(f\"{PY} -m artrag.tools.artifacts unpack {CACHE_PACK} --dest {DATA}\")\n"
                "# Dữ liệu cũ không khớp BUILD_LIMIT (ví dụ cache của lần chạy thử 20 tranh) -> xoá sạch để dựng lại\n"
                "if _kb_rows(DATA) and not _cache_matches(DATA):\n"
                "    import shutil\n"
                "    print(f\"Dữ liệu hiện có ({_kb_rows(DATA)} tranh) không khớp BUILD_LIMIT={BUILD_LIMIT} -> xoá và dựng lại.\")\n"
                "    shutil.rmtree(DATA, ignore_errors=True); DATA.mkdir(parents=True, exist_ok=True)\n"
                "STATUS = component_status(DATA)\n"
                "BUILT_SOMETHING = False\n"
                "print(\"Trạng thái:\", {k: (\"có\" if v else \"THIẾU\") for k, v in STATUS.items()})\n")
        t = t.replace("session = nb.make_session(PROFILE)", "session = nb.make_session(PROFILE, EXTRA_OVERRIDES)")
        t = t.replace('f"--profile {PROFILE} --set paths.results_dir={LIVE_DIR}")', 'f"--profile {PROFILE} --set paths.results_dir={LIVE_DIR} {SET_ARGS}")')
        t = t.replace("## 10. Giao diện Gradio", "## 12. Giao diện Gradio").replace("## 11. Kết luận", "## 13. Kết luận")
        c["text"] = t

    gradio_idx = next(i for i, c in enumerate(body) if c["text"].startswith("## 12. Giao diện Gradio"))
    for c in body[:gradio_idx]:
        cells.append(md(c["text"]) if c["cell_type"] == "markdown" else code(c["text"]))

    # --- 10. OCR, 11. Đối chiếu ---------------------------------------------------------
    cells.append(md(
        "## 10. OCR chữ trên ảnh tải lên\n\n"
        "Khi tải ảnh lên, hệ thống có thể bật OCR (RapidOCR, chạy CPU; cấu hình `ocr.enabled=true`): đọc chữ trên ảnh (nhãn bảo tàng, chữ ký, chữ Hán), "
        "khớp với **tên tranh** trong kho để tăng điểm cho đúng tranh, và đưa chữ đọc được vào bằng chứng. OCR mặc định **tắt** vì trên tranh thật nó đọc được rất ít "
        "(xem số đo bên dưới), nên được thử trên **ảnh tổng hợp**: ghép dải nhãn ghi tên tranh dưới ảnh, và chữ Hán vẽ lên nền giấy. *Tiêu chí:* mở rộng chức năng và đo đạc."))
    cells.append(code(
        "from PIL import Image\n"
        "import pandas as pd\n"
        "from artrag.eval.ocr_eval import with_placard\n\n"
        "with section(\"OCR: ảnh có nhãn ghi tên tranh\"):\n"
        "    print(\"Đã giải phóng\", nb.free_models(session), \"model của phiên chính\")\n"
        "    ocr_session = nb.make_session(PROFILE, EXTRA_OVERRIDES + [\"ocr.enabled=true\"])\n"
        "    art = pd.read_parquet(Path(DATA_DIR) / \"kb\" / \"artworks.parquet\")\n"
        "    row = art[art.title.str.len().between(12, 45)].iloc[0]\n"
        "    plac = with_placard(Image.open(Path(DATA_DIR) / \"images\" / f\"{row.artwork_id}.jpg\"), row.title)\n"
        "    plac.save(\"placard_demo.jpg\")\n"
        "    display(Markdown(f\"**Ảnh có nhãn ghi tên tranh: “{row.title}”**\"))\n"
        "    display(plac.resize((plac.width // 2, plac.height // 2)))\n"
        "    resp = nb.ask(ocr_session, \"Đây là bức tranh nào? Ai vẽ?\", image=\"placard_demo.jpg\")\n"
        "    display(HTML(nb.response_html(resp, DATA_DIR, \"Đây là bức tranh nào? Ai vẽ? (ảnh có nhãn, bật OCR)\")))\n"
        "    nb.free_models(ocr_session)\n"))
    cells.append(code(
        "with section(\"OCR: đo trực tiếp trên ảnh tổng hợp\"):\n"
        "    sh(f\"{sys.executable} -m artrag.eval.ocr_eval --n 30\")\n"
        "    import json as _json\n"
        "    display(Markdown(\"**Kết quả OCR đã đo của dự án** (ảnh tổng hợp và OCR trên 2.210 tranh thật)\"))\n"
        "    for _f in (\"synthetic_metrics\", \"metrics\"):\n"
        "        _p = Path(\"results/t9_ocr\") / f\"{_f}.json\"\n"
        "        if _p.is_file():\n"
        "            display(pd.DataFrame([_json.loads(_p.read_text(encoding=\"utf-8\"))]).T.rename(columns={0: _f}))\n"))
    cells.append(md(
        "## 11. Đối chiếu với kết quả trong báo cáo\n\n"
        "Cùng mã nguồn, cùng dữ liệu thì **bằng chứng truy xuất phải trùng**. Ô dưới so sánh lượt chạy trực tiếp ở mục 8 (`results_live/`) với dự đoán đã lưu của thí nghiệm `base` "
        "dùng trong báo cáo (`results/base/`) trên các câu hỏi chung: số câu có **top-1 trùng**, **bằng chứng trùng hoàn toàn**, và cùng quyết định từ chối/trả lời. "
        "Câu trả lời của LLM có thể khác chữ (LLM khác, giải mã khác); phần truy xuất, xếp hạng lại và cổng từ chối thì phải trùng."))
    cells.append(code(
        "import json as _json\n\n"
        "def _load(p):\n"
        "    out = {}\n"
        "    for line in open(p, encoding=\"utf-8\"):\n"
        "        if line.strip():\n"
        "            r = _json.loads(line); out[r[\"qid\"]] = r[\"response\"]\n"
        "    return out\n\n"
        "with section(\"Đối chiếu với báo cáo\"):\n"
        "    ref, live = _load(\"results/base/predictions_qa.jsonl\"), _load(f\"{LIVE_DIR}/base/predictions_qa.jsonl\")\n"
        "    common = sorted(set(ref) & set(live))\n"
        "    ev = lambda r: [e[\"artwork_id\"] for e in r.get(\"evidence\", [])]\n"
        "    rows = [{\"qid\": q, \"top1 trùng\": ev(ref[q])[:1] == ev(live[q])[:1], \"bằng chứng trùng\": ev(ref[q]) == ev(live[q]),\n"
        "             \"cùng quyết định (trả lời/từ chối)\": bool(ref[q][\"abstained\"]) == bool(live[q][\"abstained\"])} for q in common]\n"
        "    df = pd.DataFrame(rows)\n"
        "    print(f\"{len(common)} câu chung giữa bản báo cáo và lượt chạy trực tiếp\")\n"
        "    if len(df):\n"
        "        display(df.set_index(\"qid\"))\n"
        "        display(df.drop(columns=\"qid\").mean().rename(\"tỉ lệ trùng\").to_frame().round(2))\n"))

    for c in body[gradio_idx:]:
        t = c["text"]
        if c["cell_type"] == "markdown" and t.startswith("## 13. Kết luận"):
            t = t.split("**Tái lập.**")[0].rstrip() + (
                "\n\n**Tái lập.** Notebook này chứa toàn bộ mã nguồn (mục 2c, có kiểm hash) nên chạy độc lập từ đầu đến cuối: cài thư viện → ghi mã → "
                "dựng dữ liệu và cache (lần đầu) → demo → đánh giá → Gradio. Kết quả đã đo của báo cáo được nhúng sẵn ở mục 8–9 và đối chiếu ở mục 11.")
        cells.append(md(t) if c["cell_type"] == "markdown" else code(t))

    cells += appendix_cells(files)

    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> int:
    nb = build()
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    print(f"{len(nb['cells'])} ô ({n_code} ô code) -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
