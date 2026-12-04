# Kế hoạch triển khai: chia task nhỏ, verify được

> Thiết kế chi tiết nằm ở [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) (mỗi task trỏ về § tương ứng).
> Trạng thái: `[ ]` chưa làm · `[~]` đang làm · `[x]` xong (ghi ngày). Mỗi task xong thì cập nhật checkbox và commit.

## Quy trình cho mỗi task (để tiết kiệm token)
1. Mở đúng **một** task. Chỉ đọc § thiết kế được dẫn và các file liệt kê trong "Files". Không quét lại toàn repo.
2. Code phần tối thiểu để đạt "Done khi". Không làm trước phần của task sau.
3. Chạy lệnh **Verify**. Pass thì tick `[x]`, commit `T<id>: <mô tả>`. Fail thì sửa trong phạm vi task.
4. Nếu phát hiện thiết kế cần đổi: sửa SYSTEM_DESIGN.md (ghi ngắn lý do) **trước** khi code tiếp.
5. Lệnh chạy model thật hoặc mạng chỉ dùng `--limit` nhỏ khi verify. Chạy toàn bộ là bước riêng, ghi rõ trong task.
6. Task đánh dấu ☁️ chạy trên Colab/Kaggle qua notebook mỏng. Local chỉ verify với `--limit` trên CPU.

Quy ước lệnh: mọi lệnh chạy từ gốc repo bằng `uv run …`; Python 3.11; module chạy bằng `python -m artrag.<…>`.

---

## M0. Khung dự án (tuần 1)

### [x] T0.1 Khởi tạo repo (2026-11-25)
- **Files**: `pyproject.toml`, `.gitignore`, `.env.example`, `src/artrag/__init__.py`, `tests/test_smoke.py`, `README.md` (khung).
- **Nội dung**:
  - `git init`; `uv init --package --python 3.11`;
  - deps lõi: `pyyaml pydantic pandas pyarrow requests tqdm python-dotenv rapidfuzz diskcache`; dev: `pytest`;
  - `.gitignore` gồm `data/ .env results/**/predictions.jsonl .venv/`.
- **Verify**: `uv run pytest -q` → 1 passed; `uv run python -c "import artrag; print(artrag.__version__)"`.
- **Done khi**: hai lệnh trên chạy được, commit đầu tiên.

### [x] T0.2 Config loader (§6.1, §9.1) (2026-11-25)
- **Files**: `src/artrag/config.py`, `configs/default.yaml`, `configs/profiles/{local,colab,kaggle,api}.yaml`, `tests/test_config.py`.
- **Nội dung**:
  - `load_config(profile=None, experiment=None, overrides=list[str]) -> Config` (dict truy cập kiểu thuộc tính, hoặc pydantic);
  - deep-merge theo thứ tự §6.1, xử lý `${env:VAR,default}`, `--set a.b=c`;
  - `config_hash()`; `paths()` trả về các thư mục con của data.
- **Verify**: `uv run pytest tests/test_config.py -q` (merge, override, env, hash ổn định).

### [x] T0.3 Trace + errors + utils (§6.5, §6.6) (2026-11-25)
- **Files**: `src/artrag/trace.py`, `errors.py`, `utils/{io.py,text.py,hashing.py}`, `tests/test_trace.py`.
- **Nội dung**:
  - `Trace.step(name, required)` là context manager: đo thời gian, bắt lỗi (step tùy chọn → `degraded`, step bắt buộc → ném lại); `to_dict()`;
  - utils: đọc/ghi jsonl, `strip_html`, `normalize_text`, `split_sentences`, `sha256_json`.
- **Verify**: `uv run pytest tests/test_trace.py -q`.

---

## M1. Dữ liệu (CPU, local, tuần 1)

### [x] T1.1 Fetch CMA (§2.1, §4 bước 1) (2026-11-25)
- **Files**: `src/artrag/data/fetch_cma.py`.
- **Nội dung**:
  - phân trang `limit=1000&skip=…` với `type=Painting&cc0=1&has_image=1`;
  - lưu `raw/cma/page_*.json`; bỏ qua trang đã có; retry/backoff; `--limit` (chỉ lấy N bản ghi đầu, dùng để thử).
- **Verify**:
  - `uv run python -m artrag.data.fetch_cma --limit 50` → tạo 1 file, in "50 records";
  - sau đó chạy đầy đủ `uv run python -m artrag.data.fetch_cma` → in tổng 3.964 (±, dữ liệu có thể đổi).
- **Done khi**: chạy lại lần 2 không gọi mạng (in "cached").

### [x] T1.2 Parse bản ghi CMA (§2.3) (2026-11-25)
- **Files**: `src/artrag/data/cma_parse.py`, `tests/fixtures/cma_sample.json` (3 bản ghi thật cắt từ raw: 1 bản đủ trường, 1 bản thiếu provenance, 1 bản tranh châu Á), `tests/test_cma_parse.py`.
- **Nội dung**:
  - `parse_artwork(rec) -> dict` theo schema `artworks`;
  - `provenance_text`, `prev_owner` (entry ngay trước entry "Cleveland Museum of Art"; lấy phần tên trước dấu `[`, `,`);
  - `exhibitions_text`; `overview_text(row)`.
- **Verify**: `uv run pytest tests/test_cma_parse.py -q` (Eakins: `prev_owner` chứa "Susan MacDowell Eakins"; HTML đã bị strip).

### [x] T1.3 Build KB: artworks + chunks (§2.3, §4 bước 2) (2026-11-25)
- **Files**: `src/artrag/data/build_kb.py`, `src/artrag/data/chunking.py`, `tests/test_chunking.py`.
- **Nội dung**:
  - đọc raw → lọc có description → `artworks.parquet`;
  - `chunks.parquet` (overview, description, did_you_know, provenance, exhibitions) theo quy tắc chunking;
  - `--check` in số tác phẩm, độ phủ từng trường, phân bố department, số chunk theo field.
- **Verify**:
  - `uv run pytest tests/test_chunking.py -q`;
  - `uv run python -m artrag.data.build_kb --check` → ≥2.000 tác phẩm, ≥10 department, không có chunk rỗng hoặc vượt 250 từ.

### [x] T1.4 Enrich Wikipedia (§2.1, §4 bước 3)
- **Files**: `src/artrag/data/enrich_wiki.py`.
- **Nội dung**:
  - với mỗi artist duy nhất: Wikidata `wbsearchentities` (tên + năm sinh để chọn đúng: kiểm tra `P31=Q5` và `P569` nếu có) → enwiki title → REST summary;
  - cache `raw/wiki/{artist_id}.json` (kể cả not_found); giới hạn tốc độ; `--limit`.
- **Verify**: `uv run python -m artrag.data.enrich_wiki --limit 30` → in tỉ lệ tìm thấy (mục tiêu ≥60%), in 3 ví dụ (tên → wiki_url).
- **Chạy đầy đủ**: không giới hạn (khoảng 1.000 artist, khoảng 10 phút).

### [x] T1.5 Artists + chunk tiểu sử
- **Files**: `build_kb.py` (thêm `--with-bio`), `src/artrag/data/artists.py`, `scripts/audit_t15.py`, `tests/test_artists.py`.
- **Nội dung**: `artists.parquet` (ưu tiên `cma_bio`, sau đó `wiki_summary`); thêm chunk `artist_bio` (artwork_id null, có artist_id).
- **Verify**: `uv run python -m artrag.data.build_kb --with-bio --check` → in số artist có bio theo nguồn (`cma`/`wikipedia`/`none`).
- **Ghi chú 2026-11-26 (giai đoạn sửa lỗi)**: sửa `split_sentences` trong `src/artrag/utils/text.py` — dữ liệu thật viết `(q.v.)` (không khoảng trắng) và `."1` (footnote marker) khiến 124 chunk tiểu sử bị cắt vỡ. Bổ sung bộ quy tắc: chữ viết tắt, hấp thụ dấu ngoặc kép, footnote marker, độ sâu ngoặc, số hiệu mục chú thích. Bất biến bắt buộc: `" ".join(split_sentences(text)) == text`. Kết quả: 0/562 bio lệch nguyên văn, 854 chunk `artist_bio` (thay vì 846), `scripts/audit_t15.py` PASS.

### [x] T1b Chunking strategies + ablation so sánh
- **Files**: `src/artrag/data/chunk_strategies.py` (MỚI), `src/artrag/data/chunking.py` (thêm cột `strategy`), `src/artrag/data/artists.py`, `src/artrag/data/build_kb.py` (thêm `--with-variants`), `src/artrag/eval/chunk_eval.py` (MỚI), `configs/experiments/chunk_{sentence,item,semantic,both}.yaml` (MỚI), `tests/test_chunk_strategies.py` (MỚI).
- **Nội dung**: ba chiến lược — C1 `sentence` (baseline: theo câu, gộp 180 từ, overlap 1 câu), C2 `item` (theo mục tự nhiên `"; "`, áp cho `provenance`/`exhibitions`), C3 `semantic` (theo đoạn văn 120 từ, không overlap, áp cho `artist_bio`/`description`). Chiến lược theo field nằm ở config `data.chunking.strategy_<field>`. `chunks.parquet` giữ nguyên baseline; `chunks_variants.parquet` (17.352 chunk) chứa đầy đủ biến thể với hậu tố `#<strategy>`.
- **Verify**: `uv run python -m artrag.eval.chunk_eval` → bảng Markdown so sánh 3 chiến lược (proxy metrics, không cần GPU). `uv run pytest -q` → xanh.
- **Kết quả 2026-11-26**: C2 `item` cắt giữa mục **0,00%** (C1: 2,24%) — loại triệt để lỗi cắt 83/1697 tác phẩm `exhibitions` và 1/2054 `provenance`. C3 `semantic` cắt giữa câu **0,88%** (C1: 37,59%) và redundancy **1,29%** (C1: 13,19%) nhờ không overlap. Tầng 2 (Recall@10 / MRR) **deferred** tới M6/M8.
- **Ghi chú sửa lỗi sau verify**: `chunk_items` ban đầu mất dấu `;` ở ranh giới giữa 2 chunk, vi phạm bất biến "ghép lại chunk phải khớp nguyên văn". Đã sửa bằng `_split_keep_separator` (tách regex giữ separator) + tách token `\S+\s*` khi cắt cứng mục quá dài. Sau sửa: 0/6.523 bản ghi lệch nguyên văn, `verbatim_rate` của C2 tăng 99,97% → 100,00%.

### [x] T1.6 Tải ảnh (§4 bước 5) (2026-11-26)
- **Files**: `src/artrag/data/images.py`, `tests/test_images.py`.
- **Nội dung**: tải song song (8 thread) → RGB → resize cạnh dài 512px → JPEG q90; bỏ qua file đã có; ghi `images_failed.json`; điền `image_path` vào artworks.
- **Verify**: `uv run python -m artrag.data.images --limit 20` → 20 file, kích thước max 512px; sau đó chạy đầy đủ và `--check` in số ảnh = số tác phẩm (trừ ảnh lỗi) và tổng dung lượng.
- **Lưu ý (chốt 2026-11-26)**: tác phẩm tải ảnh lỗi **vẫn giữ trong KB** với `image_path = null` — KHÔNG loại khỏi KB và KHÔNG rebuild với `--require-image`. Lý do: cột `image_path` nullable theo §2.3; nhánh BGE-M3 vẫn phục vụ câu hỏi metadata; nhánh CLIP chỉ trả tác phẩm có ảnh và §5.3 quy định "vắng ở nhánh nào thì nhận 0"; `abstain.py` R3 MISSING_FIELD từ chối câu hỏi VISUAL thiếu ảnh. Thêm `--retry-failed` để tải lại nhóm lỗi mà không tải lại toàn bộ. `build_kb` phải giữ `image_path` cũ nếu file ảnh còn tồn tại.
- **Kết quả 2026-11-26 (verify độc lập bằng subagent)**: tải đủ **2.210/2.210 ảnh**, **0 lỗi**, tổng **110,6 MB**. Mọi file đều là JPEG/RGB với cạnh dài ≤ 512px; `artworks.parquet` có cột `image_path` khớp 1-1 với file trên đĩa. `uv run pytest -q` → **243 passed**.

### [x] T1.7 Đóng gói artefact (2026-11-26)
- **Files**: `src/artrag/tools/artifacts.py`, `src/artrag/tools/__init__.py`, `tests/test_artifacts.py`.
- **Nội dung**: `pack` (zip các thư mục kb, images, index, cache/captions*) và `unpack <zip>`; in kích thước; kèm `manifest.json` trong zip (parts/files/bytes/kb_hash) để `unpack` đối chiếu.
- **Verify**: `uv run python -m artrag.tools.artifacts pack --only kb,images` → tạo zip; `unpack` vào thư mục tạm thì số file khớp.
- **Sau task**: upload zip lên Google Drive và tạo Kaggle Dataset (thủ công, người dùng làm).
- **Kết quả 2026-11-26 (verify độc lập bằng subagent)**: `pack --only kb,images` → **2.214 file** (kb 4 · images 2.210), dung lượng gốc 117,8 MB → zip 116,7 MB; `unpack` đối chiếu manifest → **khớp hoàn toàn**. `cache/` chỉ gom `cache/captions*` (đã kiểm chứng `cache/llm`, `cache/vqa` bị loại). `unpack --strict` trả exit code 1 với thông báo lỗi rõ ràng khi zip lệch manifest. `uv run pytest -q` → **263 passed**.

---

## M2. Registry và backend LLM (tuần 1–2)

### [x] T2.1 Registry lõi, không có model thật (§6.2) (2026-11-26)
- **Files**: `src/artrag/registry.py`, `configs/models.yaml`, `tests/test_registry.py`.
- **Nội dung**: `ModelSpec`, `ModelHandle`; `@register_loader(task)`; `DeviceManager` (interface có `available()`, `mem_allocated()`, `empty_cache()`, có bản giả để test); lazy get, khóa theo tên, LRU với ngân sách và pinned, OOM → evict → thử lại → CPU; `stats()`.
- **Verify**: `uv run pytest tests/test_registry.py -q`. Các test dùng loader giả và GPU giả: (a) chỉ nạp một lần, (b) vượt ngân sách thì evict đúng model LRU, không evict model pinned, (c) OOM thì fallback sang cpu, (d) `stats()` đúng.
- **Kết quả 2026-11-26 (verify độc lập bằng subagent)**: `tests/test_registry.py` → **26 passed**; toàn bộ suite → **289 passed** (263 cũ + 26 mới). `src/artrag/registry.py` **không import torch ở thời điểm import** (torch chỉ được import lazy trong `TorchDeviceManager`) nên module import được khi chưa cài torch — torch sẽ thêm ở T2.2. `configs/models.yaml` khớp **100%** với bảng model trong §6.2 (11 model, cùng `task`/`hf_id`/`est_vram_mb`).
- **Ghi chú thiết kế**: thêm khối `models:` (chỉ có `evict_to: cpu`) vào `configs/default.yaml`; `configs/models.yaml` nằm **ngoài** chuỗi gộp §6.1 và được nạp riêng bởi `load_model_specs(cfg)`, thứ tự `configs/models.yaml` < `cfg["models"]` (profile/experiment/--set) — `configs/profiles/local.yaml` đã có sẵn khối `models:` (ghim `clip`, đẩy `text_embed`/`vi2en`/`en2vi` về CPU) và nay được dùng thật.

### [x] T2.2 Loader thật cho model thị giác và embedding (2026-11-27)
- **Files**: `src/artrag/models/loaders.py` (đăng ký clip, sbert, blip_itm, blip_cap, blip_vqa, seq2seq, nli), `src/artrag/registry.py` (`--smoke`).
- **Deps**: thêm `torch` (index cu121 cho Windows), `transformers`, `sentence-transformers`, `faiss-cpu`, `pillow`.
- **Verify** (local): `uv run python -m artrag.registry --smoke clip blip_itm text_embed` → mỗi model in device/dtype, VRAM thực, thời gian nạp và một lần infer thử (ảnh fixture + câu "a painting").
- **Done khi**: chạy được trên GTX 1650. Nếu model nào không vừa thì ghi lại vào profile `local` (devices: cpu).
- **Kết quả 2026-11-27 (verify độc lập bằng subagent)**: `--smoke` nạp + suy luận thử **cả 7 loader** thành công trên GTX 1650: `clip` (fp16/cuda, 296 MB, dim 512, cos 0.287), `text_embed` (BGE-M3 fp32/cpu, dim 1024), `blip_itm` (fp16/cuda, itm_score 0.684), `blip_cap` (fp16/cuda, caption "a painting of two men rowing on a lake" — đúng với tranh Eakins trong KB), `blip_vqa` (fp16/cuda, trả lời "4"), `vi2en` (fp32/cpu, "Xin chào" → "Good afternoon, sir."), `nli` (fp16/cuda, entailment). `en2vi` cũng đã kiểm riêng ("Hello" → "Xin chào"). `tests/test_loaders.py` → **25 passed**; toàn bộ suite → **314 passed**. Cross-check `configs/models.yaml` với bảng §6.2 của design: **11/11 khớp tuyệt đối**.
- **Ghi chú phụ thuộc (quan trọng cho máy khác)**: `transformers` phải ghim `>=4.46,<4.47` — từ 4.47 trở đi, transformers chặn `torch.load` khi torch < 2.6 (CVE-2025-32434), mà index cu121 chỉ có torch tới 2.5.1, nên các checkpoint chỉ có `.bin` (CLIP, BGE-M3, BLIP-ITM/CAP, vinai) sẽ không nạp được. Thêm `accelerate` (bắt buộc cho `low_cpu_mem_usage=True`), `protobuf` + `sentencepiece` (tokenizer MBart của vinai).
- **Ghi chú thiết kế**: thêm `src_lang`/`tgt_lang` vào `configs/models.yaml` cho model dịch vinai — MBart **bắt buộc** set `src_lang` cho tokenizer và `decoder_start_token_id` = token ngôn ngữ đích khi generate, nếu không sinh ra chuỗi lặp vô nghĩa ("Xin Xin Xin ..."). Số đo thực tế ghi ở §6.2.1 của SYSTEM_DESIGN.
- **Profile `local`**: `text_embed` (BGE-M3) và `vi2en`/`en2vi` giữ ở CPU; `nli` chuyển sang fp16 (539 MB thay vì 1 065 MB, nhãn dự đoán không đổi); `est_vram_mb` của `blip_vqa` nâng 750 → 800 theo số đo.

### [x] T2.3 Interface LLM + cache + retry + openai_compat (§6.3) (2026-11-27)
- **Files**: `src/artrag/llm/{base.py,cache.py,openai_compat.py,__init__.py}` (`get_backend(cfg)`), `tests/test_llm_cache.py`.
- **Deps**: `httpx` (hoặc `openai`).
- **Nội dung**: `LLMResult`; `CachedBackend`, `RetryBackend` (backoff, rpm limiter); client openai-compat chung cho Groq/NIM.
- **Verify**:
  - `uv run pytest tests/test_llm_cache.py -q` (mock HTTP: gọi lần 2 thì `cached=True`; 429 thì retry);
  - lời gọi thật (cần key trong `.env`): `uv run python -m artrag.llm --backend groq --prompt "Xin chào"` → có câu trả lời, in latency; chạy lại thì in `cached`.
- **Kết quả 2026-11-27 (verify độc lập bằng subagent)**: `tests/test_llm_cache.py` → **23 passed**; toàn bộ suite → **337 passed** (314 cũ + 23 mới). Gọi thật: Groq (`qwen/qwen3.8-27b`) trả lời tiếng Việt, lần 2 in `cached=True`; NVIDIA NIM (`nvidia/nemotron-3.5-bolt-e4b`) trả lời sau ~2,3 s. Chuỗi fallback `groq -> nim` hoạt động: khi ép `base_url` của groq thành URL sai, nim tiếp quản.
- **Ghi chú thiết kế**: dùng `requests` (đã có dependency) thay vì `httpx`; thêm `retry.py` (RateLimiter + RetryBackend), `fallback.py` (FallbackBackend) và `__main__.py` (CLI). `api_key_env` nay nhận danh sách qua `api_key_envs` → client xoay vòng key khi provider trả 401/429. `BackendError` mang `status_code`; lỗi 429/5xx → `RetryableBackendError` (retry), 4xx khác → `BackendError` (không retry).
- **Ghi chú tên model**: tên model cũ trong design đã hết hạn — Groq không còn `llama-3.3-70b-versatile`, NIM trả HTTP 410 cho `meta/llama-3.3-70b-instruct`. Đã cập nhật `configs/default.yaml` và `configs/profiles/api.yaml` theo danh sách model hiện hành (đọc 2026-11-27).

### [x] T2.4 Backend hf_local (Qwen) (2026-11-27)
- **Files**: `src/artrag/llm/hf_local.py`, `src/artrag/models/loaders.py` (loader `causal_lm`), `src/artrag/llm/__init__.py`, `src/artrag/llm/__main__.py`, `src/artrag/models/{inference,smoke}.py`, `tests/test_llm_hf_local.py`.
- **Deps**: thêm `bitsandbytes>=0.45`.
- **Verify** (local): `uv run python -m artrag.llm --backend hf_local --model qwen3b --prompt "Thủ đô của Việt Nam là gì?"` → câu trả lời tiếng Việt, in VRAM và tokens/giây.
- **Nếu lỗi bitsandbytes**: đổi sang `qwen1_5b` fp16, ghi vào `profiles/local.yaml` và vào §10 của design.
- **Kết quả 2026-11-27 (verify độc lập bằng subagent)**:
  - `uv run pytest -q` → **361 passed** (337 cũ + 24 mới trong `tests/test_llm_hf_local.py`).
  - Lệnh verify → `Thủ đô của Việt Nam là Hà Nội.` · `device=cuda | dtype=fp16 | quant=4bit | vram_mb=1960.0 | tokens_per_s=1.81–3.57`.
  - `uv run python -m artrag.registry --smoke qwen3b` → OK, sinh "The capital of Vietnam is Hanoi."
  - **bitsandbytes 0.50.2 chạy tốt trên Windows + GTX 1650** → **không cần** đường lùi `qwen1_5b` fp16. Đường lùi vẫn được giữ trong `configs/profiles/local.yaml` và đã kiểm chạy thành công (cuda/fp16, 2 945 MB VRAM, cùng câu trả lời đúng).
- **Ghi chú thiết kế**:
  - Backend local **không** bọc `RetryBackend` (chỉ `CachedBackend`) — lỗi cục bộ không hết khi thử lại mà mỗi lần thử lại tốn hàng chục giây nạp model. Xem `LOCAL_BACKENDS` trong `src/artrag/llm/__init__.py`.
  - Lượng tử hoá 4-bit (NF4) dùng `device_map={"": device}` (không `device_map="auto"` — registry là nguồn sự thật duy nhất về thiết bị) và **bắt buộc phải trên GPU**; loader ném `ModelLoadError` nếu registry chọn CPU.
  - Greedy (`temperature = 0`) phải xoá `temperature`/`top_p`/`top_k` khỏi tham số sinh, nếu không transformers cảnh báo xung đột với `do_sample=False`.
  - Thứ tự ưu tiên tên model: `llm.model` → `backends.hf_local.model` → `qwen3b`. `llm.model` ưu tiên vì profile ghi đè khoá này.
  - Thêm `dtype: fp16` cho `qwen3b` trong `configs/models.yaml` (thiếu thì registry ép `fp32` và báo sai dtype).
  - `qwen3b` 4-bit tiết kiệm hơn `qwen1_5b` fp16 gần 1 GB VRAM (1 960 vs 2 945 MB) → giữ `qwen3b` làm mặc định profile `local`.

### [x] T2.5 Backend flan_t5 + bảo vệ citation khi dịch (2026-11-27)
- **Files**: `src/artrag/llm/flan_t5.py`, `src/artrag/pipeline/translate.py` (vi2en/en2vi, cache, placeholder), `tests/test_translate_placeholder.py`.
- **Verify**: `uv run pytest tests/test_translate_placeholder.py -q` (dùng dịch giả: `[IMG-01]` được giữ nguyên); smoke `uv run python -m artrag.llm --backend flan_t5 --prompt "..."`.
- **Kết quả 2026-11-27 (verify độc lập bằng subagent)**: `tests/test_translate_placeholder.py` → **36 passed**; toàn bộ suite → **395 passed**. Smoke: `flan_t5` nạp cuda/fp32, VRAM đo **947 MB**, sinh ~1,7–1,9 token/giây. Câu trả lời tiếng Việt **không rỗng**, nhãn `[IMG-01]` sống sót qua sinh → chọn nhãn → dịch (`labels=["[IMG-01]"]`). Cache đĩa hoạt động: `cached=True` (latency 0 ms), `data/cache/translate` có 10 entry.
- **Bổ sung 2026-11-28 (verify độc lập bằng subagent)**: sau verify đầu tiên phát hiện `en2vi` dịch sai tên riêng đứng một mình -> thêm cơ chế **bảo vệ danh tính** (`protect_names`/`restore_names`). Verify lần 2 phát hiện **hồi quy**: `vi2en` xoá placeholder ở đầu đoạn, làm mất title/artist/năm của evidence -> giới hạn cơ chế chỉ cho hướng EN→VI, hướng VI→EN giữ nguyên nội dung tiếng Anh. Verify lần 3 **PASS** (mutation testing 5/5 mutant bị test bắt). Kết quả cuối: `tests/test_translate_placeholder.py` → **51 passed**; toàn bộ suite → **412 passed**. Smoke `flan_t5` với 5 câu hỏi (VI + EN): tên riêng giữ nguyên, nhãn `[IMG-xx]` luôn có thật trong context, dòng header evidence **không bị mất**. Placeholder dùng sentinel `§` (đo thực tế sống sót qua cả hai model dịch), phân nhánh theo **hướng** dịch chứ không theo tên model.
- **Ghi chú thiết kế (2 điểm quan trọng)**:
  - **Cắt output của model encoder-decoder**: FLAN-T5 là encoder-decoder nên output có dạng `[decoder_start_token] + token_sinh_moi`, **không** phải `prompt + token_sinh_moi`. Phải cắt từ vị trí 1 — cắt theo độ dài prompt làm mất token sinh đầu tiên (prompt ngắn -> chuỗi rỗng).
  - **Cơ chế hai lượt**: FLAN-T5-base **không tự phát lại** nhãn `[IMG-xx]` (đo thực tế 0/11 mẫu prompt trả lời có nhãn). Vì vậy lượt 1 sinh câu trả lời, lượt 2 hỏi riêng "câu trả lời này đến từ nhãn bằng chứng nào" rồi chèn nhãn vào (chỉ giữ nhãn có thật trong context, tránh bịa citation).
  - **Chỉ dẫn lượt 1 KHÔNG được nhắc trích nhãn**: câu "cite the evidence labels exactly as written" làm model chỉ phát nhãn (`[IMG-01]. [IMG-01]`) — 8/15 mẫu rỗng nội dung. Chỉ dẫn dùng *"Answer the question in a short sentence, using only the evidence."* -> 15/15 câu hỏi có nội dung đúng. Prompt phải kết thúc bằng `Answer:`.
  - **Bảo vệ citation khi dịch**: văn bản được chia đoạn theo nhãn `[IMG-xx]`; chỉ đoạn thuần mới đưa qua máy dịch, đoạn chứa nhãn giữ nguyên -> nhãn không bao giờ bị máy dịch làm hỏng. Bất biến `join_segments(split_segments(t)) == t`.
  - **Bảo vệ danh tính khi dịch** (bổ sung sau verify): `en2vi` dịch sai tên riêng đứng một mình (`"Thomas Eakins"` -> `"Thich Nhat Hanh"`). Thay cụm danh tính bằng placeholder `§n§` trước khi dịch, khôi phục sau. **Chỉ áp dụng cho hướng EN→VI** — `vi2en` xoá placeholder ở đầu đoạn, làm mất title/artist/năm của evidence (hồi quy so với commit `529248c`). Hướng VI→EN chỉ dịch nội dung tiếng Việt; evidence tiếng Anh giữ nguyên. Regex không nối từ qua `" - "` (định dạng evidence `{title} - {artist}`); có danh sách từ thường gặp để "Two men rowing a boat" không bị chặn. Phân nhánh theo **hướng** dịch, không theo tên model.
  - **Hạn chế của FLAN-T5-base**: không từ chối được, với bằng chứng thiếu nó **bịa** (vd. đấu giá "$500.000"). Logic abstain **không** được đặt trong prompt mà phải ở tầng quy tắc của pipeline (§5.9).

---

## M3. Index offline ☁️ (tuần 1–2)

### [x] T3.1 VectorIndex + CLIP index (§4 bước 6) (2026-11-28)
- **Files**: `src/artrag/index/{vector_index.py,clip_index.py}`, `tests/test_vector_index.py`.
- **Nội dung**:
  - `VectorIndex` (build từ npy, lưu/đọc, `search(q,k)`, `meta.json` có `kb_hash`, `StaleIndexError`);
  - `clip_index build|check|search "text"`.
- **Verify**:
  - `uv run pytest tests/test_vector_index.py -q` (vector ngẫu nhiên, top-1 của chính nó);
  - local: `uv run python -m artrag.index.clip_index build --limit 100` rồi `search "two men rowing a boat"` → in top-5 kèm điểm.
- **Chạy đầy đủ** ☁️: notebook (T3.4).
- **Kết quả 2026-11-28 (verify độc lập bằng subagent)**: `tests/test_vector_index.py` → **25 passed**; toàn bộ suite → **448 passed**. `build --limit 100` trên cuda (dim 512, 5,6 s) → `search "two men rowing a boat"` **top-1 = `cma-151904`** (*The Biglin Brothers Turning the Stake*, Thomas Eakins) — đúng tranh hai người chèo thuyền. `check` → OK, `kb_hash` (`c41408c331b36d47`) khớp `artifacts.kb_fingerprint`. Idempotent (build lại không `--force` → bỏ qua) và STALE đã kiểm thật (sửa `kb_hash` trong `meta.json` → `check` báo STALE, `search` exit code 1). **Mutation testing 10/10 mutant bị test bắt** (đảo thứ tự `ids`, bỏ L2-normalize, bỏ kiểm tra `kb_hash`, `IndexFlatL2` thay `IndexFlatIP`, …).
- **Ghi chú thiết kế (2 điểm)**:
  - **Không serialize file FAISS**: §2.4 ghi `index/clip-{tag}/{emb.npy, ids.json, faiss.index, meta.json}` nhưng code dựng lại `IndexFlatIP` từ `emb.npy` mỗi lần load (vài ms) — với ~2.210 vector tìm kiếm chính xác dưới 1 ms nên không cần. **Đã sửa §2.4** thành `index/clip/{emb.npy, ids.json, meta.json}` và `index/text/{...}`. Nếu mở rộng ≥100k vector thì chuyển sang serialize `faiss.index`.
  - Thêm khoá config `index.batch_size_cpu: 16` (thay vì hardcode 16 trong code) — §4 ghi "batch 64 (GPU) / 16 (CPU)".
  - `kb_hash` của index **tái sử dụng đúng** `artrag.tools.artifacts.kb_fingerprint()` → khớp `kb_hash` trong `manifest.json` của artefact.

### [x] T3.2 Text index BGE-M3 (§4 bước 7) (2026-11-28)
- **Files**: `src/artrag/index/text_index.py`, `tests/test_text_index.py`.
- **Verify**: `build --limit 500` (CPU) rồi `search "ai vẽ tranh hai anh em chèo thuyền"` → top chunk thuộc `cma-151904` (nếu nằm trong 500 chunk đầu; không thì chạy với `--ids cma-151904`).
- **Kết quả 2026-11-28 (verify độc lập bằng subagent)**: `tests/test_text_index.py` → **8 passed**; toàn bộ suite → **448 passed**. `build --limit 500` trên **CPU fp32** mất **557–638 s** (~1,2 s/chunk) → n=500, dim=1024, `kb_hash` khớp. `search "ai vẽ tranh hai anh em chèo thuyền"` → **top-1 = `cma-151904#description#0`** (0,4942), top-5 đều thuộc `cma-151904` (đúng yêu cầu "nếu không nằm trong 500 chunk đầu thì chạy `--ids cma-151904`" — cả hai đường đều cho top-1 đúng). `check` → OK.
- **Ghi chú (quan trọng cho vận hành)**: BGE-M3 chạy CPU fp32 theo profile `local` → build **toàn bộ 10.575 chunk cần ~3,7 giờ**. Vì vậy bước build full offline **bắt buộc chạy trên GPU (Colab/Kaggle T4)** qua notebook T3.4. Profile `colab`/`kaggle` đã ép `text_embed` về `cuda`.

### [x] T3.3 Caption toàn bộ (§4 bước 8) (2026-11-28)
- **Files**: `src/artrag/index/captions.py`, `tests/test_captions.py`.
- **Verify**: `build --limit 10` → parquet 10 dòng, in 3 caption và ms/ảnh. Chạy lại thì 0 ảnh mới.
- **Kết quả 2026-11-28 (verify độc lập bằng subagent)**: `tests/test_captions.py` → **3 passed**; toàn bộ suite → **448 passed**. `build --limit 10` → parquet 10 dòng, **5 cột đúng schema** `artwork_id, model, params_hash, caption, ms`, 3 caption mẫu hợp lý ("a painting of a man with a book", "a painting of a woman in a blue dress sitting on a chair", "a painting of two boxers fighting in a boxing ring"), trung bình **3.403 ms/ảnh**. Chạy lại → **"Caption mới: 0"** (idempotent). `check` → độ phủ 10/2.210 ảnh (0,5%).
- **Ghi chú vận hành**: 3,4 s/ảnh trên GTX 1650 (beam 3, 30 token) → caption toàn bộ 2.210 ảnh mất ~**2 giờ**, nên chạy trên Colab/Kaggle (T4) qua notebook T3.4. Tham số sinh đặt trong config (`index.caption_model` / `index.caption_num_beams` / `index.caption_max_new_tokens`); `params_hash` = hash tham số → đổi tham số thì sinh lại sang file caption riêng, không đè lên bản cũ.

### [x] T3.4 Notebook offline mỏng ☁️ (2026-11-28)
- **Files**: `notebooks/colab_offline.ipynb` (dùng được cho cả Kaggle).
- **Nội dung** (chỉ các cell gọi lệnh): clone repo → `pip install -e .` → mount Drive hoặc đọc input Kaggle → `unpack` KB và ảnh → `clip_index build` → `text_index build` → `captions build` → `artifacts pack` → lưu lên Drive.
- **Verify**: chạy hết trên Colab T4 và ghi thời gian từng bước vào `results/offline_build.md`. Ở local, `unpack` rồi chạy `clip_index check` và `text_index check` → OK, `kb_hash` khớp.
- **Kết quả 2026-11-28 (verify độc lập bằng subagent)**: notebook JSON hợp lệ, **16 cell**, 11 cell Python parse OK (`ast.parse`). Mọi cờ CLI trong notebook đã đối chiếu với `--help` của CLI thật → **không có cờ nào thiếu**. Chuỗi `artifacts pack --only kb,images,index,cache` (2.221 file) → `unpack --strict` → **"Khớp manifest: OK"**, `kb_hash` giữ nguyên trong `meta.json` của cả `index/clip` và `index/text`.
- **Ghi chú (2 điểm cần lưu ý)**:
  - **Biến Python không nhìn thấy trong cell `!`**: bản đầu tiên của notebook dùng `$PROFILE`/`$BUILD_LIMIT_ARGS` trong lệnh shell → shell **không** đọc được biến Python → `--profile ""` và `git clone ""`. Đã sửa: cell cấu hình xuất biến qua `os.environ[...]`, các cell build/check/search dùng `subprocess.run` với **list args** (không phụ thuộc shell expansion) → **0 biến `$VAR` trong lệnh shell**.
  - **Đo thời gian bằng `time.perf_counter()`** quanh `subprocess.run` (hàm tiện ích `run_step`) thay vì `/usr/bin/time` — không phụ thuộc `/usr/bin/time` có sẵn trên Colab/Kaggle hay không, và vẫn ghi được trạng thái lỗi vào `results/offline_build.md`.
  - `pyproject.toml`: nới `requires-python` từ `>=3.11,<3.12` thành `>=3.11,<3.13` để `pip install -e .` chạy được trên runtime Python 3.12 của Colab/Kaggle. Ghim `transformers>=4.46,<4.47` **giữ nguyên** (không nâng phiên bản).
  - `REPO_URL` trong cell cấu hình là placeholder — phải thay bằng URL Git thật (cell có `raise ValueError` nếu chưa thay).

---

## M4. Truy xuất và rerank (tuần 2)

### [x] T4.1 Query understanding (§5.2)
- **Files**: `src/artrag/pipeline/query.py`, `configs/qtype_rules.yaml`, `tests/test_query.py`.
- **Verify**: `uv run pytest tests/test_query.py -q`, gồm ≥20 câu VI/EN và QType mong đợi; phát hiện ngôn ngữ; strip cụm nghi vấn; trích tiêu đề trong ngoặc kép. Dùng dịch giả nên không cần model.
- **Kết quả verify (2026-11-29)**: `tests/test_query.py` **93 passed**; toàn suite **541 passed**. Mutation testing 18 mutant → **18/18 KILLED** (harness: `.agent_tmp/mutate.py`, kiểm tra thêm tính duy nhất của pattern để loại trừ false kill). Audit khớp §5.2 đủ 5 bước; bất biến T2.5 (`split/join`, `protect/restore`) còn nguyên.

### [x] T4.2 Fuse (hàm thuần) (§5.3)
- **Files**: `src/artrag/pipeline/fuse.py`, `tests/test_fuse.py`.
- **Verify**: `uv run pytest tests/test_fuse.py -q` (minmax với 1 phần tử hoặc tất cả bằng nhau, tác phẩm vắng mặt ở một nhánh, RRF, trọng số theo QType, lan truyền bio, giữ điểm raw).
- **Kết quả verify (2026-11-29)**: `tests/test_fuse.py` **46 passed**; toàn suite **587 passed** (541 + 46). API gồm `minmax_normalize`, `rrf_score`, `branch_weights`, `weights_from_config`, `propagate_bio`, `fuse`, `fuse_from_config` + CLI `python -m artrag.pipeline.fuse fuse --clip ... --text ... --qtype ...`.
- **Đối chiếu §5.3**: minmax chuẩn hóa **riêng trong từng nhánh** (tác phẩm vắng mặt ở nhánh nào → 0 ở nhánh đó); danh sách 1 phần tử hoặc tất cả bằng nhau → 1.0 (không chia cho 0); RRF `Σ 1/(k+rank)` với `k=60`; trọng số theo QType đọc từ `retrieval.branch_weights` (`VISUAL/CONTENT 0.6/0.4`, `IDENTIFY 0.8/0.2`, `GENERAL 0.5/0.5`, còn lại `default_meta 0.2/0.8`); `bio_propagation=0.8` lan điểm chunk `artist_bio` (854 chunk, không gắn artwork) sang tác phẩm cùng họa sĩ bằng `max(diểm_cũ, điểm_bio×0.8)` — **không** tạo ứng viên mới; điểm **raw** luôn được giữ (`s_clip_raw`/`s_text_raw`) cho gate abstention §5.5.

### [x] T4.3 Retriever lai (§5.3)
- **Files**: `src/artrag/pipeline/retrieve.py`, `tests/test_retrieve.py`.
- **Verify**: `uv run python -m artrag.pipeline.retrieve "Ai vẽ bức tranh hai anh em chèo thuyền đua?" --top 10` → in bảng (rank, artwork_id, title, s_clip, s_text, s_fused); `cma-151904` nằm trong top-3. Thêm `--image tests/fixtures/eakins.jpg` → top-1 là `cma-151904`.
- **Kết quả verify (2026-11-29)**: `tests/test_retrieve.py` **27 passed**. API: `retrieve(cfg, query, ...) -> RetrievalResult`, `group_text_hits`, `artist_of_artwork`, `search_clip` (nhánh A/A'), `search_text` (nhánh B), CLI `python -m artrag.pipeline.retrieve "<câu hỏi>" --top N [--image PATH] [--json]`.
- **Đối chiếu §5.3**: nhiều chunk cùng tác phẩm → `s_text(a) = max` điểm chunk (giữ `chunk_id` của chunk điểm cao nhất); chunk `artist_bio` (854 chunk, không gắn artwork) tách riêng theo artist rồi **lan truyền** `× bio_propagation=0.8` sang tác phẩm cùng họa sĩ bằng `max(diểm_cũ, điểm_bio×0.8)` — không tạo ứng viên mới; nhánh CLIP dùng `clip_text` (template T1) và **thay bằng** nhanh A' (CLIP image→image) khi có ảnh upload; nhánh B embed **câu hỏi gốc** bằng BGE-M3 (đa ngôn ngữ, không cần dịch); fuse theo `retrieval.*` + `query.title_boost`; điểm raw (`s_clip_raw`/`s_text_raw`) được giữ cho gate abstention §5.5. **Nhánh lỗi không làm sập pipeline**: lỗi một nhánh được ghi vào `latency["*_error"]` và nhánh còn lại vẫn trả kết quả.
- **Bổ sung sau verify độc lập**: CLI **luôn** dựng `QueryPlan` (trước đó chỉ dựng khi có `translator`) → `qtype` và `clip_text` không còn rỗng; nhánh A không còn embed tiếng Việt. Thêm test khẳng định `search_clip` nhận `clip_text` (không phải câu hỏi thô), `search_text` nhận câu hỏi gốc, `image_path` được truyền xuống, `embed_image`/`embed_text` được chọn đúng.

### [x] T4.4 BLIP-ITM rerank (§5.4)
- **Files**: `src/artrag/pipeline/rerank.py`, `tests/test_rerank_combine.py` (phần kết hợp điểm là hàm thuần).
- **Verify**: pytest; CLI `retrieve … --rerank --w 0.5 0.5` in thêm cột s_itm và s_final, kèm latency rerank.
- **Kết quả verify (2026-11-29)**: `tests/test_rerank_combine.py` **34 passed** + `tests/test_rerank_items.py` **7 passed**. API: `should_rerank(qtype, mode)`, `combine_scores(s_fused, s_itm, w_clip, w_blip)` (hàm thuần), `rank_items(...)`, `rerank_items(cfg, items, clip_text, ...)` + CLI `python -m artrag.pipeline.rerank "<câu hỏi>" --top N --out M [--mode ...] [--w W_CLIP W_BLIP] [--json]`.
- **Đối chiếu §5.4**: `s_itm = softmax(itm_logits)[1]` trên cặp (ảnh, `clip_text` tiếng Anh); `s_final = w_clip·minmax(s_fused) + w_blip·minmax(s_itm)` với **minmax chạy trong top-N**; trọng số được chuẩn hóa về tổng 1 nên `(1,1)` ≡ `(0.5,0.5)`, và `(1,0)` cho ablation CLIP-only; `rerank.mode` = `visual_only` (mặc định: chỉ rerank cho QType VISUAL/CONTENT/GENERAL, hoặc IDENTIFY **có câu hỏi**) / `always` / `never`; lỗi model hoặc hết VRAM → `skipped=True` + `trace["degraded"]=True`, `s_final = s_fused` (không sập pipeline).
- **Bổ sung sau verify độc lập**: `inference.itm_scores()` chạy **theo batch** (`rerank.batch_size=8`, §5.4) thay vì gọi `itm_score()` từng ảnh — E2E 10 ứng viên: 23,4 s → batch xong nhanh hơn nhiều; `s_itm` cho `cma-151904` = 0,9940.

---

## M5. Từ evidence đến câu trả lời (tuần 2)

### [x] T5.1 Evidence builder + VQA (§5.6) (2026-11-30)
- **Files**: `src/artrag/pipeline/evidence.py`, `configs/vqa_questions.yaml`.
- **Verify**: `uv run python -m artrag.pipeline.evidence "Trong tranh hai anh em chèo thuyền có bao nhiêu người?"` → in evidence table (IMG-01..03, caption, VQA kèm conf, snippet). Chạy lại thì VQA lấy từ cache.
- **Kết quả (2026-11-30)**: 685 test pass; verify độc lập bằng subagent PASS, mutation 6/6 bị giết; CLI thật IMG-01 = `cma-151904`, `cache_hits=9, model_calls=0`. `conf` lấy từ `output_scores` của BLIP-VQA (trung bình xác suất token).

### [x] T5.2 Context builder (§5.7) (2026-11-30)
- **Files**: `src/artrag/pipeline/context.py`, `tests/test_context.py`.
- **Verify**: pytest (không vượt ngân sách; thứ tự ưu tiên đúng; overview của mọi IMG luôn có mặt; cắt snippet).
- **Kết quả (2026-11-30)**: 710 test pass; verify độc lập PASS, mutation 13/14 bị giết (1 mutant tương đương). Context thật từ evidence T5.1: budget 1500 → 841 tokens, `forced=False`; budget 300 → vượt ngân sách có chủ đích, overview cả 3 IMG vẫn có mặt. Bố cục grouped theo quyết định của user.

### [x] T5.3 Prompts + generate (§5.8) (2026-11-30)
- **Files**: `configs/prompts/{grounded_vi_v1,grounded_vi_v2_fewshot,grounded_vi_v3_structured,no_rag_vi,grounded_en_flan}.txt`, `src/artrag/pipeline/prompts.py`.
- **Verify**: `uv run python -m artrag.pipeline.prompts --name grounded_vi_v1 --demo` in ra messages hoàn chỉnh với evidence giả.
- **Kết quả (2026-11-30)**: 731 test pass; verify độc lập PASS, mutation **18/18 killed** (sau khi vá test gap CLI). `prompts.py` thuần — không gọi LLM; T5.5 sẽ gọi `LLMBackend.generate()`.

### [x] T5.4 Citations + abstention (§5.5, §5.9) (2026-12-01)
- **Files**: `src/artrag/pipeline/{citations.py,abstain.py}`, `tests/test_citations.py`, `tests/test_abstain.py`.
- **Verify**: pytest. Bao phủ: các biến thể `[IMG-1]`, citation không hợp lệ bị xóa, nhận diện câu từ chối, `force_on_no_citation`, R1/R2/R3, ngoại lệ LOCATION, ảnh upload VISUAL.
- **Kết quả (2026-12-01)**: 816 test pass (T5.4 thêm 85: `test_abstain.py` 44 + `test_citations.py` 41). Verify độc lập PASS, mutation **22/22 killed** (13 mutant `abstain.py` + 9 mutant `citations.py`), audit đọc §5.5/§5.9 không phát hiện sai lệch. Hai lỗi nhỏ do audit chỉ ra đã vá: `_is_blank` coi `NaN` là thiếu dữ liệu, thêm test cho CLI `abstain.py`. `abstain.py` còn `load_field_values()` đọc Parquet cho T5.5.

### [x] T5.5 Orchestrator `RAGPipeline` + CLI (§5.1) (2026-12-01)
- **Files**: `src/artrag/pipeline/rag.py`, `tests/test_rag.py`.
- **Verify** (với backend đang chạy được, ưu tiên hf_local, không thì groq):
  - `uv run python -m artrag.pipeline.rag "Ai đã vẽ bức tranh hai anh em chèo thuyền đua?"` → câu trả lời có `[IMG-01]` trỏ tới `cma-151904`, in trace tóm tắt;
  - `uv run python -m artrag.pipeline.rag "Bức Mona Lisa đang trưng bày ở phòng nào?"` → từ chối, `reason=LOW_SCORE` hoặc `LLM_DECLINED`;
  - `--json` in toàn bộ `RAGResponse`.
- **Done khi**: cả hai câu cho kết quả đúng; tổng latency local được ghi vào ghi chú.
- **Kết quả (2026-12-01)**: 863 test pass (T5.5 thêm 50 test trong `tests/test_rag.py`; baseline 813).
  Verify độc lập PASS qua 3 vòng mutation testing: **20/20 mutant killed** (vòng 3), audit 12 invariant
  theo §5.1/§5.5/§5.9/§6.5/§6.6 PASS. Verify end-to-end với `hf_local` (Qwen2.5-3B 4-bit):
  1. "Ai đã vẽ bức tranh hai anh em chèo thuyền đua?" → trả lời có `[IMG-01]` → `cma-151904`
     ("The Biglin Brothers Turning the Stake", Thomas Eakins, 1873); latency tổng **90.5 s**
     (query_plan 4.0 s, retrieve 50.9 s, rerank 26.0 s, abstain_gate 0.08 s, evidence 9.4 s,
     context 0.06 s, prompt 0.001 s, generate 0.022 s, citations 0.001 s) — lần chạy đầu có
     generate 126.0 s do nạp model lần đầu.
  2. "Bức Mona Lisa đang trưng bày ở phòng nào?" → **từ chối**, `abstain_reason=LLM_DECLINED`,
     `citations=[]`; latency tổng **87.9 s** (retrieve 82.5 s, rerank 0 s do `rerank.mode` skip).
  Bài học từ 3 vòng verify: (1) `Trace.step(required=False)` ghi `status="ok"` nếu exception bị bắt
  bên trong `with` → phải để ngoại lệ thoát ra rồi xử lý sau; (2) `Config.raw` là **property**,
  gọi `cfg.raw()` sẽ `TypeError`; (3) mọi tham số phải đọc từ config, không hardcode trong helper.
  Cổng từ chối chạy **trước** bước evidence (khớp sơ đồ §3.1) để không tốn caption/VQA cho câu chắc
  chắn bị từ chối. `mode` `no_rag`/`retrieval_only` báo lỗi rõ ràng và trả exit code 2 (T5.6).

### [x] T5.6 Hai baseline: no-RAG và retrieval-only
- **Files**: `src/artrag/pipeline/baselines.py`.
- **Verify**: `uv run python -m artrag.pipeline.rag "…" --mode no_rag` và `--mode retrieval_only` cho ra output đúng định dạng `RAGResponse`.
- **Kết quả (2026-12-01)**:
  - Module mới `src/artrag/pipeline/baselines.py`: `MODE_NO_RAG`, `MODE_RETRIEVAL_ONLY`, `NO_RAG_PROMPT`, `overview_text()`, `top1_label()`, `summarize_top1()`, `build_no_rag_prompt()`, `no_rag_prompt_name()`.
  - `src/artrag/pipeline/rag.py`: `SUPPORTED_MODES = (rag, no_rag, retrieval_only)`, `PENDING_MODES = ()`; tách helper dùng chung `_do_query_plan` / `_do_retrieve` / `_do_rerank` / `_do_gate` / `_set_query_trace`; thêm `_run_no_rag()` và `_run_retrieval_only()`; `answer()` phân nhánh 3 mode; CLI `--mode` nhận cả 3 chế độ, mode sai → exit 2.
  - `no_rag`: chỉ gọi LLM (prompt `no_rag_vi`, `context=""`), **không** retrieval/evidence/citation; lỗi backend → `abstained=True`, `reason=ERROR` (§6.5).
  - `retrieval_only`: giữ retrieve + rerank + gate abstention, **không** gọi LLM; trả tóm tắt `overview` của top-1 kèm nhãn thật của evidence top-1 (thường `IMG-01`, `IMG-U` nếu có ảnh upload); giữ nguyên evidence table top-K; dừng sớm khi gate từ chối.
  - Config: thêm `llm.no_rag_prompt: no_rag_vi` vào `configs/default.yaml`.
  - Test: `tests/test_baselines.py` (37 test) + sửa `tests/test_rag.py`. **Tổng suite: 902 test pass.**
  - Verify lớp 1 (E2E `hf_local`, câu "Ai đã vẽ bức tranh hai anh em chèo thuyền đua?"):
    | Mode | Kết quả | Latency |
    |---|---|---|
    | `no_rag` | trả lời "không biết" (không bịa), `evidence=[]`, `citations=[]` | query_plan 1.475 s + generate 92.6 s (LLM load lần đầu) |
    | `retrieval_only` | `answer` = *The Biglin Brothers Turning the Stake* — Thomas Eakins, 1873 + `[IMG-01]`, 3 evidence | retrieve 42.1 s + rerank 23.6 s + evidence 10.6 s ≈ 80.6 s (không gọi LLM) |
    | `retrieval_only` + `abstain.tau_text=0.99` | `abstained=true`, `reason=LOW_SCORE` (rule R1), dừng trước evidence | — |
  - Verify lớp 2 (subagent độc lập): 29 mutant lần đầu → 22 KILT / 7 SURVIVED; 11/11 invariant §5.1/§5.5/§5.8/§5.9/§6.5/§6.6 ĐẠT. Đã sửa 1 lỗi thật (thiếu evidence `IMG-U` trong `retrieval_only`) + bổ sung 11 test; chạy lại mutation → **9/9 mutant mới đều KILT**.
  - Ghi nhận: câu "Bức Mona Lisa đang trưng bày ở phòng nào?" **không** bị gate từ chối với ngưỡng mặc định (`max_raw_text=0.545 > τ_text=0.45`); đây là hành vi sẵn có của gate, không phải hồi quy của T5.6. Việc hiệu chỉnh lại ngưỡng thuộc T6/T8 (bảng T4 §8.3).

---

## M6. Đánh giá (tuần 3)

### [x] T6.1 Câu hỏi có đáp án (§8.1 B)
- **Files**: `src/artrag/eval/build_questions.py`, `tests/test_build_questions.py`.
- **Verify**: `uv run python -m artrag.eval.build_questions --only answerable --seed 42` → `eval/qa.jsonl`, in số lượng theo subtype. Pytest: gold khớp KB, có chia dev/test.
- **Phạm vi (đã duyệt)**: chỉ nhóm "Có đáp án, theo tiêu đề" (`title_only`), template VI **cố định** 1 template/subtype — hoàn toàn tất định, không cần LLM. 7 subtype × 9 câu = **63 câu** (khớp "khoảng 60" của §8.1 B).
- **Cấu hình**: khối `eval:` trong `configs/default.yaml` (`seed: 42`, `count_per_subtype: 9`, `dev_ratio: 0.3`) + `paths.eval_dir` (mặc định `./eval`); `Paths.eval` trong `src/artrag/config.py`.
- **Quy tắc sinh**:
  - Mỗi template được kiểm chứng bằng chính `classify_qtype` của hệ thống (`configs/qtype_rules.yaml`) — sinh sai loại -> CLI exit 1. Vì vậy `ARTIST_BIO` dùng "sinh năm **bao nhiêu**" (không dùng "sinh năm nào" vì `DATE` đứng trước trong `qtype_order`).
  - Tiêu đề phải **duy nhất** trong KB (loại tiêu đề trùng như "Landscape"), không chứa dấu ngoặc kép, dài ≤ 100 ký tự (regex trích tiêu đề của pipeline chỉ nhận ≤ 120 ký tự).
  - `LOCATION` chỉ lấy tác phẩm on-view (`current_location` khác null), `PROVENANCE` chỉ lấy tác phẩm có `prev_owner` khác null.
  - `gold_answer` là giá trị **nguyên văn** trong KB; `ARTIST_BIO` = năm sinh (`artists.birth`, fallback `artworks.artist_birth`).
  - Split dev/test 30/70 **phân tầng theo subtype**, seed cố định; `qid` gán theo thứ tự ổn định (`ans-0001`…) nên không đổi khi đổi seed.
- **Kết quả verify lớp 1**: CLI sinh 63 câu (ARTIST/DATE/LOCATION/PROVENANCE/MEDIUM/CULTURE/ARTIST_BIO × 9; dev=19, test=44); `uv run pytest -q` → **941 passed**.
- **Verify lớp 2 (subagent độc lập)**: audit **ĐẠT** — schema đúng 10 khoá 63/63; **gold khớp KB 63/63** (đối chiếu parquet thật); LOCATION on-view 9/9; PROVENANCE 9/9; `classify_qtype` đúng 63/63; `extract_quoted_title` đúng 63/63; tất định theo seed (cùng seed → md5 giống, seed khác → khác); 0 tiêu đề mơ hồ; CLI đầy đủ flag, không side-effect. Mutation testing **20 mutant: 15 KILLED sẵn + 5 SURVIVED** → đã bổ sung 9 test regression (bắt M02/M09/M11/M13/M19) và chạy lại: **20/20 KILLED**.

### [x] T6.2 Câu hỏi không có đáp án và câu gây nhiễu
- **Files**: `build_questions.py` (thêm), `src/artrag/eval/famous_outside.yaml`.
- **Verify**: chạy đầy đủ → ≥150 câu; in 2 ví dụ mỗi subtype; danh sách ngoài kho đã được fuzzy check, không có tiêu đề nào khớp ≥90.
- **Kết quả (2026-12-02)**: `eval/qa.jsonl` có **163 câu** chia làm **7 nhóm** theo §8.1 B — `answerable_title` 63 (7 QType × 9), `answerable_content` 25 (mô tả thị giác lấy từ T6.3), `unanswerable_outside` 20 (tác phẩm ngoài kho), `unanswerable_missing_attr` 15, `noisy_false_premise` 20, `noisy_near_duplicate` 10, `noisy_question` 10. Split dev/test = 49/114 (30/70), **mỗi nhóm đều có cả dev lẫn test**. Schema giữ nguyên 10 khoá; `qid` theo nhóm: `ans-`, `cnt-`, `out-`, `mis-`, `pre-`, `sim-`, `noi-`.
- **Mở rộng T6.2**: `src/artrag/eval/famous_outside.yaml` (26 tác phẩm nổi tiếng ngoài CMA, EN + VI) — điểm fuzzy cao nhất với KB là **76.2** (`Sunflowers` <-> `Ink Flowers`) < ngưỡng 90. Thêm `assign_splits_by_group` (phân tầng theo **nhóm** thay vì theo subtype) để mỗi nhóm đều có dev lẫn test.
- **Sửa sau audit độc lập (lớp 2)**:
  - Lỗi chính tả `"năm" -> "namm"` phá QType `DATE` -> `GENERAL` (CLI exit 1 với 9/25 seed). Đã bỏ khỏi `NOISE_TYPOS` và thêm `apply_noise_preserving_qtype` (thử lần lượt các biến thể nhiễu, giữ biến thể đầu tiên còn đúng QType).
  - Lỗi chính tả không được áp vào phần tiêu đề trong ngoặc kép (sẽ hỏng `extract_quoted_title` -> truy xuất nhầm tác phẩm).
  - Tiêu đề dài hơn 120 ký tự (giới hạn regex trích của pipeline) hoặc chứa ngoặc kép bị loại khỏi mọi nhóm sinh theo tiêu đề (`MAX_EXTRACTABLE_TITLE_CHARS`).
  - `prev_owner` rác (ngoặc không cân, ký tự CJK, "sold to CMA") không làm gold `PROVENANCE` (`_is_clean_provenance`).
- **Lỗi thật phát hiện qua mutation testing vòng 2**: `apply_noise` sửa lỗi chính tả trong biến `tail` nhưng **không ghép lại vào `noisy`** -> lỗi chính tả **không bao giờ** được áp (nhóm "câu nhiễu" chỉ có câu nhiễu, không có lỗi chính tả). Đã sửa (`noisy = head + sep + tail.replace(...)`). Kèm lỗi lệch 1 ký tự trong `_split_quoted_segment` (dấu ngoặc kép đóng rơi vào `tail` -> lỗi chính tả có thể chèn ngay sau tiêu đề). Cả `eval/qa.jsonl` đã **sinh lại** sau khi sửa.
- **Verify lớp 1**: `uv run python -m artrag.eval.build_questions --only all --seed 42 --with-content` → 163 câu, 7 nhóm, dev=49/test=114; `uv run python scripts/audit_t62.py` → **PASS** (đối chiếu gold với `artworks.parquet`/`artists.parquet`, phân tầng split, fuzzy ngoài kho, `classify_qtype`, `extract_quoted_title`); `uv run pytest -q` → **1048 passed**.
- **Verify lớp 2 (subagent độc lập)**: audit phát hiện 7 lỗi (E1–E7) → đã sửa hết. Mutation testing **vòng 1: 30 mutant → chỉ 12/30 KILLED (40%)** (16 mutant sống, 2 lỗi pattern) → đã bổ sung **18 test regression** + sửa 2 lỗi thật trong `apply_noise`/`_split_quoted_segment` → **vòng 2: 32 mutant → 32/32 KILLED (100%)**.
### [x] T6.3 Truy vấn thị giác (LLM rewrite, có cache) (§8.1 A)
- **Files**: `src/artrag/eval/build_visual_queries.py`.
- **Verify**: `--limit 10` → in 10 cặp (description rút gọn → query VI/EN); kiểm tra không có tên riêng (regex các chữ viết hoa liên tiếp); sau đó chạy đầy đủ khoảng 250 câu.
- **Kết quả (2026-12-02)**: `eval/retrieval_visual.jsonl` có **250** truy vấn (200 `visual_rewrite` + 50 `known_item`), split dev/test = 75/175 (30/70). Mô tả thị giác VI+EN được LLM (Groq `qwen/qwen3.8-27b`) viết lại, cache riêng `data/cache/eval_visual`. Kiểm tra tên riêng dùng `find_proper_nouns` (cụm chữ hoa liên tiếp + so khớp phân biệt hoa thường với `title`/`artist_name` trong KB) → **0** vi phạm còn lại. LLM hay viết mô tả >40 từ nên có bước gọi thứ hai yêu cầu rút gọn; tác phẩm bị loại (18 do còn tên riêng, 5 do quá dài) được bù lại từ mẫu dự phòng.
- **Sửa sau audit độc lập (lớp 2)**:
  - **Tên riêng một từ** (Christ, Buddha, Shiva…) nằm giữa câu bị bỏ lọt (regex cũ chỉ bắt cụm ≥2 từ). Thêm `find_single_capitalized`. Quy tắc này **chỉ áp cho tiếng Anh** — tiếng Việt viết hoa đầu từ rất phổ biến ("Một người") nên sẽ báo động giả hàng loạt; tên riêng trong mô tả tiếng Việt vẫn bị bắt bằng so khớp với tên đã biết trong KB.
  - **Rò tiêu đề tác phẩm** (viết thường): "seasonal landscapes" trong mô tả khớp tiêu đề KB "Seasonal Landscapes". Thêm `is_distinctive_title` + `build_distinctive_title_phrases` (so khớp **cụm đầy đủ**, không phải cửa sổ 2 từ — cửa sổ 2 từ báo động giả với "a young man" vs "Portrait of a Young Man").
  - **Dịch known-item**: model `seq2seq` cục bộ dịch kém tiêu đề dài (14/50 còn nguyên tiếng Anh, 19/50 dịch nửa). Chuyển sang dịch bằng **LLM (Groq)** trước, fallback `seq2seq`, cuối cùng giữ tiêu đề gốc; nguồn dịch ghi trong `meta.translation_source`. Kết quả: **49/50** dịch bằng LLM, 1 giữ nguyên (tên riêng "Adeline Ravoux" không có bản dịch).
- **Kết quả sau sửa**: `eval/retrieval_visual.jsonl` — 250 truy vấn, **0** tên riêng còn sót, **0** rò tiêu đề, dev/test 75/175; `uv run python scripts/audit_t62.py` → **PASS**.

### [x] T6.4 Metric (§8.2)
- **Files**: `src/artrag/eval/metrics.py`, `tests/test_metrics.py`.
- **Verify**: pytest với các ví dụ tính tay cho Recall@K, MRR, P@5, contains, gold_token_recall, year_match, citation precision/hit, abstention P/R/F1, xử lý correct_premise, p50/p95.
- **Kết quả (2026-12-03)**: `metrics.py` (`compute_qa_metrics`, `compute_retrieval_metrics`) + `answer_aliases.yaml` (68 cụm EN→VI cho chất liệu/văn hóa). Item lỗi bị loại khỏi metric chất lượng (báo ở `n_error`); abstain P/R/F1 không xác định → `None`. 21 test.

### [x] T6.5 Groundedness bằng NLI
- **Files**: `src/artrag/eval/groundedness.py`.
- **Verify**: `uv run python -m artrag.eval.groundedness --demo` → 3 cặp (entail / contradict / neutral) cho xác suất hợp lý.
- **Kết quả (2026-12-03)**: `nli_probs` (inference, chỉ cắt premise ở 512 token), `score_groundedness`, `make_nli_fn`. Demo: entail 0,95 / contradict 0,9994 / neutral 0,99. **Sửa lỗi thật**: LLM đặt citation sau dấu chấm (`… vẽ. [IMG-01]`) làm câu nội dung bị coi là không có citation → thêm `citations.attach_trailing_citations` (dùng cho cả `uncited_sentences` của T5.4).

### [x] T6.6 Chạy eval
- **Files**: `src/artrag/eval/run_eval.py`, `configs/experiments/` (`base.yaml` và một file mỗi ô của ma trận §8.3).
- **Nội dung**: `--exp <name> --set split=dev --limit N --resume`; ghi `predictions.jsonl` từng dòng (chạy tiếp được nếu bị ngắt); chạy riêng `--task retrieval` hoặc `--task qa`.
- **Verify**: `uv run python -m artrag.eval.run_eval --exp base --task qa --limit 10` → `results/base/metrics.json` có đủ các khóa metric; chạy lại với `--resume` thì không chạy lại 10 câu cũ.
- **Kết quả (2026-12-03)**: output `results/{exp}/predictions_{qa,retrieval}.jsonl`, `metrics.json`, `config.yaml`; khối `eval_run:` trong file thí nghiệm; 31 file `configs/experiments/` (base, t1_*, t2_*, t3_*). `--groundedness` chấm NLI sau khi sinh. Verify: retrieval `--limit 10` R@1/5/10 = 0,5/0,7/0,8, MRR 0,62; QA `--limit 3` (Qwen local) đúng 3/3, groundedness 0,67; `--resume` bỏ qua đủ. Chậm: ~27 s/truy vấn retrieval có rerank, 45–85 s/câu QA local → chạy đầy đủ nên dùng Kaggle hoặc `--profile api`.

### [x] T6.7 Tổng hợp bảng và phân tích lỗi (§8.5)
- **Files**: `src/artrag/eval/{aggregate.py,error_analysis.py}`.
- **Verify**: sau 2 thí nghiệm nhỏ, `aggregate` sinh `results/tables/T2_end2end.md`; `error_analysis --exp base` sinh csv có cột nhãn lỗi.
- **Kết quả (2026-12-03)**: `aggregate` → `results/tables/{T1_retrieval,T2_end2end,T3_ablation,T5_performance}.{md,csv}` (`--split`); `error_analysis` → `error_analysis.csv` (9 nhãn + `primary_label` + cột gắn tay) và `error_summary.md`. Năm lấy từ câu hỏi không bị tính là bịa.

---

## M7. Giao diện Gradio (tuần 3)

### [x] T7.1 Tab Hỏi đáp (§7.1)
- **Files**: `src/artrag/app/gradio_app.py`, `src/artrag/app/render.py` (render citation thành markdown/HTML, hàm thuần, có test).
- **Verify**: `uv run python -m artrag.app.gradio_app` rồi kiểm tra tay theo checklist:
  - [x] câu trả lời có citation tô màu;
  - [x] gallery khớp nhãn;
  - [x] câu từ chối hiển thị lý do;
  - [x] trace và thời gian theo bước;
  - [x] slider K và preset trọng số có tác dụng (preset chỉ có tác dụng khi rerank chạy; mặc định `rerank.mode=visual_only`);
  - [x] đổi backend;
  - [x] upload ảnh;
  - [x] lịch sử phiên.
- **Kết quả (2026-12-03)**: verify bằng `gradio_client` trên app thật (`/ask`, `/restore`): Mount Sainte-Victoire → Cézanne [IMG-01] (qwen-local và groq); câu giá bán → ⛔ LLM_DECLINED; upload ảnh có [IMG-U]; câu rỗng → cảnh báo; restore lịch sử OK. 22 test app. Sửa kèm: `openai_compat` bỏ tham số không chuẩn OpenAI (`repetition_penalty` làm Groq trả HTTP 400 → T2 `t2_rag_api` cũng bị ảnh hưởng); hiển thị NaN họa sĩ; badge citation là `<span>` (gallery không có anchor).
- **Lỗi pipeline phát hiện (chưa sửa, ngoài phạm vi T7.1)**: (1) upload ảnh kèm câu "Bức tranh này do ai vẽ?" → top-1 sai (nhánh text kéo lệch fuse), chỉ ảnh thì đúng; (2) chỉ ảnh, không câu hỏi → NO_VALID_CITATION; (3) câu Seurat ngoài kho không bị từ chối, LLM suy năm từ một bản nghiên cứu (cần T8.2 hiệu chỉnh τ).

### [x] T7.2 Tab Tìm kiếm ảnh và tab Caption/VQA (§7.2, §7.3)
- **Verify**: checklist:
  - [x] lưới CLIP và lưới +BLIP đặt cạnh nhau;
  - [x] đổi template;
  - [x] caption với greedy/beam có hiện thời gian;
  - [x] hỏi nhiều câu VQA trên một ảnh, có lịch sử.
- **Kết quả (2026-12-03)**: verify bằng `gradio_client` (`/search`, `/caption`, `/vqa`): "two men rowing a boat" T2 → CLIP-only xếp Eakins #2, +BLIP đẩy lên #1 (itm 0,989); truy vấn VI qua dịch → Eakins #1 ở cả hai lưới; caption greedy/beam3/beam5 có ms (beam 5 dài hơn); VQA 3 câu trên cùng ảnh → lịch sử 3 dòng, đổi ảnh → reset; truy vấn rỗng → thông báo lỗi. 59 test app/render/llm. Lần dịch đầu tiên ~60 s (nạp vinai trên CPU).

### [x] T7.3 Ổn định
- **Nội dung**: queue, thông báo lỗi thân thiện (thử: tắt mạng khi dùng backend groq, ảnh hỏng, câu hỏi rỗng), tab Hệ thống, `--share`, `--profile`.
- **Verify**: checklist lỗi ở trên không làm sập app; latency của câu hỏi thứ hai thấp hơn câu đầu (nhờ cache và model đã nạp).
- **Kết quả (2026-12-03)**: verify bằng `gradio_client` trên app thật: tab Hệ thống (2.210 tác phẩm, 10.575 chunk, index 4,36/41,62 MB, model đã nạp, VRAM GTX 1650); groq mất mạng (`--set backends.groq.base_url=http://127.0.0.1:9`) → ⛔ ERROR kèm gợi ý đổi backend, app không sập; id không có → thông báo rõ; ảnh hỏng bị Gradio chặn ở preprocess → bật `show_error=True` để toast hiện lý do; câu thứ 2, 3 nhanh hơn câu đầu (79 → 46 → 37 s). 70 test app; full suite 1184 passed.
- **Sửa lỗi lớn kèm theo**: `create_registry()` tạo registry mới mỗi lần gọi → retrieve/rerank/evidence/query nạp lại model mỗi truy vấn, ngân sách VRAM/LRU vô tác dụng. Nay dùng chung instance theo config (SYSTEM_DESIGN §6.2). Bước retrieve từ câu thứ 2: 11–31 s → ~1–1,5 s.

---

## M8. Thí nghiệm và báo cáo (tuần 4–5)

### [x] T8.1 ☁️ Chạy ma trận thí nghiệm T1–T5 (§8.3) bằng `notebooks/kaggle_eval.ipynb` (mỏng). Verify: đủ file `metrics.json` cho mọi exp; chạy `aggregate`.
- Kết quả (2026-12-03): T1 (13 exp, 175 truy vấn test) chạy local; T2 (`base`, `t2_no_rag`, `t2_rag_flan`, `t2_rag_qwen`, `t2_retrieval_only`) và T3 (11 ablation) chạy trên Kaggle T4 qua kernel `art-rag-eval-t2/t3` (114 câu test), gộp vào `results/`. `t2_rag_api` (Groq) chưa chạy. Lưu ý: `t2_rag_qwen` trùng `base` (cache LLM) nên latency của nó và của các ablation dùng lại cache (no_gate, no_repair, no_vqa, rerank_never) không phản ánh thời gian sinh thật; dùng latency của `base`.
### [x] T8.2 Hiệu chỉnh τ, δ trên dev → cập nhật `default.yaml` → chạy test. Verify: bảng T4 và hình đường cong.
- Kết quả (2026-12-03): `t4_calib` dev 49 câu sau citation repair: điểm vận hành τ_text=0.30, τ_clip=0.18, δ=0 cho F1 từ chối 0.526 (mặc định 0.45/0.24/0.05: 0.500), recall từ chối chỉ 0.385. Chưa cập nhật `default.yaml` vì chênh lệch nhỏ và T2/T3 trên test đã chạy với mặc định cũ; ghi cả hai vào báo cáo. Bảng `results/tables/T4_abstention.md`, hình `results/figures/abstention_curve.png`.
### [x] T8.3 Phân tích lỗi: chọn ≥10 thành công và ≥10 thất bại, chấm tay 30 mẫu groundedness theo rubric. Verify: `docs/report/error_cases.md`.
- Xong 2026-12-03: `docs/report/error_cases.md` (12 ca thành công, 12 ca thất bại theo nhóm nguyên nhân, 30 mẫu groundedness chấm theo rubric: điểm trung bình 0,70, NLI 0,57, đồng ý 70%). **Lưu ý:** 30 mẫu do trợ lý AI chấm, chưa có người kiểm tra độc lập; điểm từng mẫu ở `results/base/groundedness_manual.json`.
### [x] T8.4 README: hướng dẫn tái tạo (cài đặt → tải artefact hoặc build lại từ đầu → chạy app → chạy eval). — xong 2026-12-03 (lệnh đã đối chiếu với `--help` của từng CLI).
### [x] T8.5 Notebook nộp bài `notebooks/final_end_to_end.ipynb`: chỉ gọi package (unpack artefact → demo pipeline 5 câu → tải bảng kết quả → mở Gradio). Verify: Restart & Run All chạy hết trên máy local.
- Xong 2026-12-03: `nbconvert --execute` chạy hết 31 ô trên máy local, 0 lỗi (kể cả lỗi bị `section()` nuốt); lượt eval trực tiếp 10 mẫu ghi vào `results_live/` (gitignore). Đã sửa: giải phóng model trước lượt eval (tránh nạp model hai lần gây crash), cài đặt Colab chịu Python mới, kết luận theo số liệu thật. **Chưa chạy trên Colab thật** (cần push GitHub + artifacts.zip trên Drive).
### [x] T8.6 Báo cáo (dàn ý: use case, kiến trúc, dữ liệu, phương pháp, thí nghiệm, phân tích lỗi, hạn chế, hướng phát triển).
- Xong 2026-12-03: `docs/report/REPORT.md` (bản nháp đầy đủ, số liệu lấy từ `results/tables`). Chưa có số đo `t2_rag_api` (Groq).

---

## M9. Điểm cộng (chỉ khi M0–M7 xong) (§10.2)
- [x] T9.1 CLIP multilingual text encoder (dùng lại index ảnh) + ablation so với dịch máy.
  - Xong 2026-12-04, kết quả âm tính (test 175 truy vấn): CLIP-only R@5 0,166 (dịch máy 0,211); hybrid+BLIP R@5 0,566 (0,571). Giữ mặc định `translate`. Exp: `t9_clip_multi`, `t9_hybrid_multi_blip`.
- [x] T9.2 Kiểm tra mâu thuẫn bằng NLI (luật R6). Xong 2026-12-04, kết quả âm tính (phát lại lên dự đoán `base`): tau 0,8 bắt 2 câu (đều là từ chối thừa), tau 0,5 làm answer_correct 0,515 -> 0,441, tiền đề sai bị chấp nhận vẫn 2. Mặc định tắt. Files: `pipeline/contradiction.py`, `eval/contradiction_eval.py`, `configs/experiments/t9_contradiction.yaml`.
- [x] T9.3 Cross-encoder `bge-reranker-v2-m3` cho chunk. Xong 2026-12-04, kết quả âm tính (test 175): hybrid+BLIP R@5 0,554 (cơ sở 0,571), text-only R@5 0,463 (0,503), độ trễ tăng mạnh. Mặc định tắt. Exp: `t9_hybrid_ce_blip`, `t9_text_ce`. Files: `pipeline/chunk_rerank.py`.
- [ ] ~~T9.4 Giọng nói (PhoWhisper + MMS-TTS).~~ Bỏ theo yêu cầu (2026-12-03).
- [x] T9.6 OCR chữ trên tranh (RapidOCR) + chữ ghi/inscriptions của CMA vào evidence; OCR ảnh tải lên -> khớp tên tranh. Xong 2026-12-04 (số liệu ở SYSTEM_DESIGN §10.2 mục 6; `results/t9_ocr/`). Files: `ocr/`, `data/build_ocr.py`, `eval/ocr_eval.py`.
- [ ] T9.5 Thí nghiệm decoding caption (T6 của §8.3).

---

## M10. Nâng cấp ba thành phần (LLM lớn, truy xuất mạnh, VLM caption)
- [x] T10.1 LLM lớn qua API (Groq Qwen3.8-27B): exp `t2_rag_api`. Test 114 câu: answer_correct 0,515 -> 0,632, citation precision 0,764 -> 0,984, groundedness 0,494 -> 0,706, abstain recall 0,50 -> 0,78; đổi lại over-abstain 0,074 -> 0,235 (nhóm mô tả nội dung bị từ chối nhiều vì truy xuất không tìm ra tranh).
- [x] T10.2 CLIP ViT-L/14 (`clip_l`): exp `t10_clip_l`, `t10_hybrid_clip_l`, `t10_hybrid_clip_l_blip`. SigLIP không thử.
- [x] T10.3 Caption VLM (NIM Nemotron Omni) -> chunk `vlm_caption` + evidence + phạt điểm trường: `index/vlm_captions.py`, `pipeline/chunk_rerank.py::apply_field_penalty`. Tốt nhất hybrid+BLIP+CLIP-L+VLM (phạt 0,06): R@1 0,371, R@5 0,669, R@10 0,731, MRR 0,499 (cơ sở 0,309 / 0,571 / 0,640 / 0,427). Exp `t10_text_vlm*`, `t10_hybrid_vlm*`.
- [x] T10.4 Câu hỏi nhận diện theo mô tả: `describe_fallback`, cắt khung câu hỏi (`pipeline/frame.py`), top_k=5. Gold trong bằng chứng (nhóm mô tả nội dung, 17 câu): 0,18 -> 0,28; tổng 0,81 -> 0,83. Cải thiện nhỏ, mẫu nhỏ (1 câu = 0,06). Exp `t10_ret_*`, `t10_full_api`.
- Verify: `uv run pytest -q`; công cụ `eval/compare_qa.py`, `eval/evidence_recall.py`.

---

## Mốc thời gian
| Tuần | Task | Mốc kiểm tra |
|---|---|---|
| 1 | T0.1–T1.7, T2.1 | KB ≥2.000 tác phẩm, có ảnh, đã đóng gói |
| 2 | T2.2–T2.5, T3.x ☁️, T4.x, T5.1–T5.3 | index xong; CLI retrieve đúng câu Eakins |
| 3 | T5.4–T5.6, T6.x, T7.x | CLI RAG trả lời/từ chối đúng; app chạy; eval chạy được 10 câu |
| 4 | T8.1–T8.3 | đủ bảng kết quả và phân tích lỗi |
| 5 | T8.4–T8.6, M9 nếu còn thời gian | nộp bài |
