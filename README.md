# Trợ lý Bảo tàng Thông minh

Trợ lý Multimodal RAG giúp tra cứu khoảng 2.210 tranh CC0 của Cleveland Museum of Art (CMA), kèm tiểu sử họa sĩ từ Wikipedia. Người dùng có thể hỏi bằng tiếng Việt hoặc tải ảnh lên; câu trả lời dựa trên bằng chứng, dẫn nguồn bằng `[IMG-xx]`, hoặc từ chối khi bằng chứng không đủ.

```mermaid
flowchart LR
  subgraph Offline["Offline: chuẩn bị dữ liệu và artefact"]
    CMA["CMA"] --> KB["Fetch, enrich, build KB"]
    Wiki["Wikipedia"] --> KB
    KB --> Images["Tải ảnh"]
    Images --> Clip["CLIP / FAISS ảnh"]
    KB --> BGE["BGE-M3 / FAISS văn bản"]
    Images --> Captions["Caption BLIP"]
  end
  subgraph Online["Online: CLI / Gradio / đánh giá"]
    Q["Câu hỏi hoặc ảnh"] --> Hybrid["Truy xuất lai"]
    Hybrid --> Rerank["Rerank BLIP-ITM"]
    Rerank --> Evidence["Evidence: caption / VQA / snippets"]
    Evidence --> Gate{"Đủ bằng chứng?"}
    Gate -- "Không" --> Abstain["Từ chối"]
    Gate -- "Có" --> LLM["LLM"]
    LLM --> Check["Kiểm tra citation"]
    Check --> Answer["Câu trả lời + [IMG-xx]"]
  end
  Clip --> Hybrid
  BGE --> Hybrid
  Captions --> Evidence
  KB --> Evidence
```

## Cấu trúc repo

- `src/artrag/` — package Python: dữ liệu, index, pipeline, LLM, app và eval.
- `configs/` — cấu hình mặc định, profile, prompt và thí nghiệm.
- `notebooks/` — notebook Colab/Kaggle dạng wrapper gọi package.
- `tests/` — kiểm thử.
- `data/` — dữ liệu và artefact cục bộ (không commit).
- `results/` — kết quả đánh giá và hình.

## Cài đặt

Yêu cầu Python 3.11 (project hỗ trợ Python `>=3.11,<3.13`) và `uv`:

```bash
uv sync
```

Máy cá nhân dùng profile `local` (model GPU chạy fp16 khi phù hợp, ngân sách VRAM cấu hình được). Colab/Kaggle với GPU T4 dùng profile tương ứng:

```bash
uv run python -m artrag.pipeline.rag --profile local --help
# Trên Colab:
uv run python -m artrag.pipeline.rag --profile colab --help
# Trên Kaggle: dùng --profile kaggle
```

Tạo `.env` từ mẫu. Điền `GROQ_API_KEY` hoặc `NVIDIA_API_KEY` nếu dùng LLM API; không ghi khóa thật vào README hay commit `.env`. Có thể đặt `ARTRAG_PROFILE` và `ARTRAG_DATA_DIR` tại đây.

```powershell
Copy-Item .env.example .env
```

## Dữ liệu và artefact

**A. Giải nén artefact đã đóng gói** (ví dụ `artifacts.zip` trong thư mục hiện tại):

```bash
uv run python -m artrag.tools.artifacts unpack artifacts.zip
```

**B. Tạo lại từ đầu.** Tạo KB lần đầu để có danh sách họa sĩ, bổ sung tiểu sử Wikipedia, rồi dựng lại KB có biography và tải ảnh. Các bước fetch/enrich cần truy cập mạng:

```bash
uv run python -m artrag.data.fetch_cma
uv run python -m artrag.data.build_kb
uv run python -m artrag.data.enrich_wiki
uv run python -m artrag.data.build_kb --with-bio
uv run python -m artrag.data.images
```

Sau đó mở `notebooks/colab_offline.ipynb` trên Colab/Kaggle để tạo các artefact nặng: index ảnh `clip_index`, index văn bản `text_index` và captions. Đóng gói các phần cần phân phối:

```bash
uv run python -m artrag.tools.artifacts pack --only kb,images,index,cache
```

## Chạy ứng dụng

Hỏi bằng CLI; có thể truyền ảnh bằng `--image`:

```bash
uv run python -m artrag.pipeline.rag "Ai vẽ bức tranh này?" --json --profile local
uv run python -m artrag.pipeline.rag "Mô tả bức tranh trong ảnh" --image path/to/image.jpg --profile local
```

Mở Gradio (4 tab cho hỏi đáp, tìm kiếm ảnh, caption/VQA và xem evidence/trace). `--share` tạo link truy cập công khai; chỉ bật khi cần chia sẻ:

```bash
uv run python -m artrag.app.gradio_app --profile local
uv run python -m artrag.app.gradio_app --profile colab --share --set retrieval.top_n=20
```

`--profile` chọn cấu hình thiết bị/backend; `--set a.b=c` ghi đè một giá trị cấu hình.

## Đánh giá

Mỗi thí nghiệm là một file YAML trong `configs/experiments/`; `--exp` nhận tên file không có đuôi `.yaml`. Chạy thử một thí nghiệm với giới hạn số mẫu:

```bash
uv run python -m artrag.eval.run_eval --exp base --split dev --limit 10
```

Ngưỡng chỉ hiệu chỉnh trên **dev** (T4 luôn chạy `t4_calib` trên dev); bảng cuối báo cáo trên **test** (§8.4). Chạy ma trận (lượt đầy đủ tốn thời gian; dùng Kaggle cho T2/T3 với Qwen local):

```bash
uv run python -m artrag.eval.run_matrix --tables T4 --split dev        # t4_calib: tín hiệu cổng + câu trả lời chưa gate
uv run python -m artrag.eval.calibrate --exp t4_calib                   # bảng T4, in ngưỡng đề xuất
uv run python -m artrag.eval.run_matrix --tables T1,T2,T3 --split test --skip-done --groundedness
```

`run_matrix` tự chạy `aggregate` và `plots` khi xong. Có thể chạy lại riêng, kèm phân tích lỗi:

```bash
uv run python -m artrag.eval.aggregate --results-dir results --out results/tables --split test
uv run python -m artrag.eval.plots --results-dir results --out results/figures
uv run python -m artrag.eval.error_analysis --exp base --results-dir results
```

Sau hiệu chỉnh, chép các ngưỡng được in ra vào `configs/default.yaml`. `notebooks/kaggle_eval.ipynb` là notebook dùng cho các lượt đánh giá nặng.

## Notebook nộp bài (Kaggle / Colab)

Có hai notebook nộp bài, cùng nội dung 31 ô và khác nhau ở cách lấy dữ liệu:

- `notebooks/final_end_to_end.ipynb`: lấy dữ liệu từ gói `artifacts.zip` dựng sẵn (Colab: đặt trên Google Drive; Kaggle: Add Input một Dataset). Đây là bản đi kèm báo cáo.
- `notebooks/final_end_to_end_cache.ipynb`: **không cần tải sẵn dữ liệu**, lần đầu tự dựng rồi lưu cache (mô tả bên dưới).
- `notebooks/final_end_to_end_standalone.ipynb`: **độc lập hoàn toàn**, không import `artrag`, không cần clone repo; tự tải dữ liệu CMA/Wikipedia, dựng chỉ mục và caption lần đầu, lưu cache zip (Drive trên Colab), lần sau đọc lại cache. Là bản viết lại gọn: luật từ chối đơn giản hơn package, không có bảng kết quả 114 câu.

Các hướng dẫn Colab/Kaggle và bảng biến ở dưới áp dụng cho `final_end_to_end_cache.ipynb`. Mỗi notebook chạy từ đầu đến cuối (31 ô): kiểm tra kho, thống kê, demo pipeline, truy xuất ảnh, caption/VQA, đánh giá trực tiếp 10 mẫu, bảng và biểu đồ kết quả, phân tích lỗi, Gradio. Cả hai chỉ gọi package `artrag`, tự nhận môi trường (Kaggle, Colab hoặc local) và chọn profile tương ứng.

**Không cần tải sẵn dữ liệu.** Ô cài đặt gọi `artrag.tools.bootstrap`:
- **Lần chạy đầu:** tải dữ liệu CMA, dựng KB kèm tiểu sử Wikipedia, tải ảnh, dựng chỉ mục ảnh (CLIP) và văn bản (BGE-M3), sinh caption (BLIP), rồi lưu tất cả thành một file cache (khoảng 25–40 phút trên GPU T4; con số ước lượng).
- **Các lần chạy sau:** đọc lại file cache (vài giây), không dựng lại. Mỗi bước dựng bỏ qua phần đã có nên chạy tiếp được sau khi mất kết nối.

### Google Colab

1. Mở notebook từ GitHub: **File → Open notebook → GitHub**, dán `https://github.com/HoangDucHiep/art_rag`, chọn `notebooks/final_end_to_end_cache.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. (Tuỳ chọn) API LLM: biểu tượng chìa khoá (**Secrets**) → thêm `GROQ_API_KEY`, bật quyền truy cập notebook; đặt `USE_API_LLM = True`.
4. **Runtime → Run all**; cho phép gắn Google Drive khi được hỏi. File cache được lưu tại `MyDrive/art_rag/cache_pack.zip`; lần chạy sau (kể cả phiên Colab mới) đọc lại file này.

### Kaggle

1. Tạo Notebook mới: **File → Import Notebook** và chọn `notebooks/final_end_to_end_cache.ipynb` (hoặc dán link GitHub của repo).
2. Cột bên phải: **Accelerator = GPU T4 x2** (hoặc P100), **Internet = On** (cần xác minh số điện thoại).
3. (Tuỳ chọn) LLM qua API: **Add-ons → Secrets**, thêm `GROQ_API_KEY`; đặt `USE_API_LLM = True`.
4. **Run All**. Cache nằm trong `/kaggle/working/cache_pack.zip` (giữ lại khi **Save Version**).

### Các biến ở ô cấu hình

| Biến | Ý nghĩa |
|---|---|
| `USE_API_LLM` | `True`: dùng profile `api` (LLM qua Groq) thay Qwen2.5 cục bộ |
| `CACHE_PACK` | Đường dẫn file cache (Colab: Drive; Kaggle: `/kaggle/working`). Có file thì đọc, chưa có thì dựng rồi lưu |
| `BUILD_LIMIT` | `None`: dựng đầy đủ; số nguyên (ví dụ 50): chạy thử nhanh với ít tranh |
| `RUN_LIVE_EVAL_LIMIT` | Số mẫu của lượt đánh giá chạy trực tiếp (mặc định 10) |
| `RUN_FULL_MATRIX` | `True`: chạy lại toàn bộ ma trận thí nghiệm (rất lâu) |
| `REGENERATE_TABLES` | `True`: tổng hợp lại bảng và biểu đồ trong `results/` |

Ghi chú: cache do notebook dựng chứa chỉ mục cơ sở (CLIP ViT-B/32, BGE-M3, caption BLIP). Các nâng cấp T10 (CLIP ViT-L/14, caption VLM) cần dựng lại chỉ mục cục bộ (`python -m artrag.index.vlm_captions`, xem `configs/experiments/t10_*.yaml`) và cần khoá `NVIDIA_API_KEY`; mặc định bị tắt nên notebook chạy được mà không cần chúng.

## Kiểm thử

```bash
uv run pytest -q
uv run pytest tests/test_fuse.py::test_name -q
```

## Giấy phép và nguồn dữ liệu

Dữ liệu và ảnh CMA Open Access phát hành theo CC0; nội dung tiểu sử từ Wikipedia theo CC BY-SA và cần ghi nguồn bài viết. Giấy phép model phụ thuộc từng checkpoint và backend—hãy kiểm tra model card/điều khoản tương ứng trước khi phân phối hoặc sử dụng.
