# Báo cáo: Trợ lý Bảo tàng Thông minh (Multimodal RAG có dẫn chứng)

Bài tập lớn Project 3, một người thực hiện. Mã nguồn, cấu hình và kết quả nằm trong repo; mọi số liệu dưới đây lấy từ `results/` (bảng `results/tables/`, hình `results/figures/`) và có thể tái lập bằng `README.md`.

## 1. Bài toán và phạm vi

Người dùng hỏi bằng tiếng Việt, hoặc tải ảnh lên, về bộ sưu tập tranh của Cleveland Museum of Art (CMA). Hệ thống truy xuất bằng chứng rồi trả lời **kèm trích dẫn `[IMG-xx]`**, hoặc **từ chối** khi bằng chứng không đủ.

- **Loại câu hỏi:** tra cứu theo tên tranh (họa sĩ, năm, chất liệu, văn hóa, chủ sở hữu trước, phòng trưng bày), mô tả nội dung ảnh, hỏi bằng ảnh tải lên, câu hỏi nhiễu, câu có tiền đề sai, câu ngoài bộ sưu tập hoặc thiếu trường dữ liệu.
- **Ngoài phạm vi:** tranh không thuộc CMA, ý kiến chủ quan, nhận dạng ảnh ngoài kho.

## 2. Dữ liệu

| Thành phần | Số liệu |
|---|---|
| Tranh CMA (CC0, có ảnh và mô tả ≥200 ký tự) | 2.210 |
| Chunk văn bản | 10.575 (description 2.303; overview 2.210; provenance 2.055; exhibitions 1.781; did_you_know 1.372; artist_bio 854) |
| Tiểu sử họa sĩ | Wikipedia, tra qua Wikidata; gắn nguồn URL |
| Ảnh | 116 MB (resize cạnh dài 512 px) |
| Chỉ mục CLIP / văn bản | 4,4 MB / 42 MB (FAISS `IndexFlatIP`, vài nghìn vector nên Flat là đủ) |

Giấy phép: dữ liệu CMA là CC0; tiểu sử Wikipedia theo CC BY-SA và luôn có link nguồn.

**Bộ đánh giá** (tự sinh từ metadata, có seed, không gán nhãn tay): 163 câu QA (49 dev để hiệu chỉnh ngưỡng, 114 test để báo cáo) gồm các nhóm tra cứu theo tên, theo nội dung ảnh, nhiễu, tiền đề sai, ngoài kho, thiếu trường, trùng tiêu đề; cùng 175 truy vấn thị giác trên tập test để đo riêng truy xuất.

## 3. Kiến trúc

```
Câu hỏi VI / ảnh upload
 → Query plan: dịch VI→EN (vinai), phân loại câu hỏi, nhận diện tên tranh
 → Truy xuất lai: CLIP text→image (hoặc image→image) + BGE-M3 trên chunk, hợp nhất minmax
 → Rerank BLIP-ITM trên top-N (chỉ với câu hỏi thị giác)
 → Cổng từ chối R1/R2/R3 (trước khi sinh)
 → Evidence: caption BLIP + VQA có mục tiêu + snippet văn bản
 → Qwen2.5-3B (4-bit), prompt tiếng Việt, bắt buộc trích dẫn
 → Hậu kiểm citation (loại nhãn không hợp lệ, sửa citation tất định, từ chối nếu không còn)
```

Điểm thiết kế đáng chú ý:
- **Config-driven:** ngưỡng, trọng số, model, backend nằm trong `configs/` (default ← profile ← experiment ← `--set`); mỗi thí nghiệm là một file YAML.
- **`ModelRegistry`:** nạp lazy, ngân sách VRAM, giải phóng LRU, fallback CPU; dùng chung cho pipeline, tìm kiếm ảnh, caption và VQA.
- **LLM qua interface `LLMBackend`** (`hf_local` Qwen2.5, `openai_compat` cho Groq/NVIDIA NIM, `flan_t5`), luôn có cache đĩa và retry.
- **Một pipeline** cho CLI, Gradio và đánh giá: `RAGPipeline.answer(RAGRequest)`.
- **Ảnh upload:** trọng số fuse riêng (`UPLOAD: [0.95, 0.05]`) để ảnh quyết định kết quả; chỉ có ảnh thì dùng câu hỏi mặc định.

## 4. Phương pháp đánh giá

- **Truy xuất:** Recall@1/5/10, MRR, Precision@5 trên 175 truy vấn thị giác (test).
- **End-to-end (114 câu test):** độ đúng đáp án trên câu có đáp án (`answer_correct`) và trên toàn bộ câu (`answer_correct_overall`), coverage, citation precision và hit, groundedness (NLI mDeBERTa), abstention accuracy/precision/recall/F1, tỷ lệ từ chối nhầm, độ trễ p50/p95 từng bước, VRAM peak.
- **Ba hệ thống bắt buộc:** no-RAG, retrieval-only, RAG đầy đủ; ablation: LLM, VQA, rerank, K, độ dài context, prompt, cổng từ chối, citation repair.
- **Môi trường chạy:** độ trễ trong T5 đo trên Kaggle T4.

## 5. Kết quả

### 5.1 Truy xuất (T1, 175 truy vấn, `results/tables/T1_retrieval.md`)

| Cấu hình | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| CLIP-only (template T0, EN) | 0,103 | 0,257 | 0,320 | 0,179 |
| CLIP-only (template T0, VI) | 0,131 | 0,240 | 0,297 | 0,183 |
| CLIP + BLIP-ITM 30/70 | 0,160 | 0,286 | 0,337 | 0,221 |
| Chỉ nhánh BGE-M3 | **0,337** | 0,503 | 0,554 | 0,415 |
| Hybrid minmax | 0,314 | 0,560 | 0,611 | 0,422 |
| Hybrid RRF | 0,223 | 0,406 | 0,531 | 0,319 |
| **Hybrid + BLIP-ITM** | 0,309 | **0,571** | **0,640** | **0,427** |
| CLIP-only, CLIP đa ngôn ngữ (T9.1, câu hỏi VI gốc) | 0,080 | 0,166 | 0,223 | 0,127 |
| Hybrid + BLIP-ITM, CLIP đa ngôn ngữ (T9.1) | 0,337 | 0,566 | 0,629 | 0,438 |
| Hybrid + cross-encoder chunk + BLIP-ITM (T9.3) | 0,291 | 0,554 | 0,634 | 0,413 |
| Text-only + cross-encoder chunk (T9.3; cơ sở text-only 0,337 / 0,503 / 0,554 / 0,415) | 0,309 | 0,463 | 0,520 | 0,385 |

**T9.1 (kết quả âm tính).** Text encoder `clip-ViT-B-32-multilingual-v1` (bỏ dịch VI→EN cho nhánh CLIP, dùng lại index ảnh) không cải thiện: CLIP-only R@5 tụt từ 0,211 (dịch máy, template T1) xuống 0,166, còn hybrid + BLIP-ITM gần như không đổi (R@5 0,566 so với 0,571, R@1 0,337 so với 0,309; chênh lệch nằm trong nhiễu với 175 truy vấn). Giữ mặc định `query.clip_text_encoder: translate`.

**T9.3 (kết quả âm tính).** Cross-encoder `bge-reranker-v2-m3` xếp lại 30 chunk đầu của nhánh văn bản làm R@5 giảm (hybrid + BLIP 0,571 → 0,554; text-only 0,503 → 0,463) và tăng độ trễ (p50 text-only 0,9 s → 11 s). Giữ mặc định tắt.

**T9.2 (kết quả âm tính).** Luật R6 CONTRADICTION (NLI giữa câu trả lời và bằng chứng được trích), phát lại trên dự đoán của `base`: ngưỡng 0,8 chỉ bắt 2 câu và cả hai đều là từ chối thừa; ngưỡng 0,5 làm độ đúng 0,515 → 0,441; số câu tiền đề sai bị chấp nhận không đổi (2/14). Giữ mặc định tắt.

**T9.6 OCR chữ trên tranh.** Khảo sát toàn bộ 2.210 ảnh: metadata CMA có chữ ghi (`inscriptions`) ở 1.004 tranh, trong đó 225 có chữ Hán (389 tranh thuộc văn hoá Trung/Nhật/Hàn). OCR (RapidOCR) trên ảnh 512 px chỉ cho chữ qua bộ lọc ở 158 ảnh (7,2%); với 225 tranh có chữ Hán trong metadata, OCR đọc được chữ Hán ở 52 tranh nhưng độ chính xác ký tự chỉ 25% và recall 1,6% (chữ ký và dấu triện rất nhỏ). Vì vậy hệ thống dùng **chữ trong metadata** làm bằng chứng cho câu hỏi về chữ ký/dòng chữ, còn OCR dùng cho **ảnh người dùng tải lên** (đọc nhãn/biển tên và khớp tên tranh trong kho). Trên 100 ảnh tổng hợp có nhãn bảo tàng, OCR đọc được chữ 99%, khớp đúng tên tranh 70%, nhận nhầm 0% trên ảnh không nhãn; chữ Hán tổng hợp đọc đúng 91% ký tự.

Nhánh văn bản là nguồn chính của truy xuất; CLIP đơn lẻ yếu với mô tả tiếng Việt. BLIP-ITM cải thiện CLIP (R@1 từ 0,10 lên 0,16) và giúp hybrid ở R@5/R@10. Truy vấn tiếng Việt không kém nhiều so với tiếng Anh. Minmax tốt hơn RRF.

### 5.2 End-to-end (T2, 114 câu test, `results/tables/T2_end2end.md`)

| Hệ thống | Đúng (câu có đáp án) | Coverage | Citation precision | Groundedness | Abstention acc. |
|---|---:|---:|---:|---:|---:|
| no-RAG (Qwen) | 0,044 | 1,00 | 0 | – | 0,596 |
| RAG + FLAN-T5 + dịch | 0,158 | 0,279 | 0,227 | 0,517 | 0,482 |
| **RAG đầy đủ (Qwen)** | 0,556 | 0,926 | 0,764 | 0,494 | **0,798** |
| Retrieval-only (không LLM) | **0,656** | 0,941 | 0,821 | 0,159 | 0,649 |

- Truy xuất tăng độ đúng từ 0,04 lên 0,56. FLAN-T5 từ chối tới 72% câu nên không dùng được.
- **Retrieval-only trả lời đúng nhiều hơn RAG đầy đủ** vì phần lớn câu hỏi là tra cứu thuộc tính mà top-1 chứa sẵn đáp án; Qwen đôi khi chọn nhầm trường. Giá trị của RAG nằm ở **từ chối** (F1 0,60 so với 0,15) và **groundedness** (0,49 so với 0,16), không nằm ở độ đúng thô.

### 5.3 Ablation (T3, `results/tables/T3_ablation.md`)

| Biến thể | Đúng toàn bộ | Coverage | Citation precision | Từ chối nhầm |
|---|---:|---:|---:|---:|
| base | 0,515 | 0,926 | 0,764 | 0,074 |
| **bỏ citation repair** | 0,426 | **0,676** | 0,764 | **0,324** |
| prompt v3 | 0,529 | 0,941 | **0,447** | 0,059 |
| K=1 | 0,485 | 0,868 | **0,881** | 0,132 |
| K=5 | 0,544 | 0,912 | 0,797 | 0,088 |
| prompt v2 | 0,559 | 0,926 | 0,794 | 0,074 |
| bỏ cổng từ chối | 0,544 | 0,985 | 0,709 | 0,015 |
| bỏ VQA | 0,544 | 0,926 | 0,747 | 0,074 |
| rerank luôn bật | 0,471 | 0,882 | 0,714 | 0,118 |

Chỉ hai khác biệt đủ rõ: **citation repair** (bỏ đi thì coverage tụt từ 0,93 xuống 0,68, vì Qwen hay quên gắn `[IMG-xx]`) và **prompt v3** (citation precision và groundedness sụp). Các chênh lệch khoảng 0,03 giữa còn lại **chưa có ý nghĩa thống kê** với 114 câu. Bỏ cổng từ chối hay bỏ VQA gần như không đổi độ đúng.

### 5.4 Hiệu chỉnh ngưỡng từ chối (T4, 49 câu dev)

Điểm vận hành tìm được τ_text = 0,30, τ_clip = 0,18, δ = 0 cho F1 từ chối 0,526 (cấu hình mặc định 0,45/0,24/0,05: 0,500); recall từ chối chỉ 0,385 với bất kỳ bộ ngưỡng nào. Giữ cấu hình mặc định để các bảng T2/T3 nhất quán. Đường cong ở `results/figures/abstention_curve.png`.

### 5.5 Hiệu năng (T5, Kaggle T4, hệ thống đầy đủ)

Độ trễ p50 5,25 s, p95 10,1 s mỗi câu. Phần lớn là sinh câu trả lời (p50 4,2 s); query plan 0,36 s; truy xuất 0,26 s; evidence 0,10 s; cổng từ chối 27 ms. VRAM peak khoảng 5,4 GB cho hệ thống đầy đủ. Độ trễ của các dòng chạy lại bằng cache LLM (như `t2_rag_qwen`, `t3_no_gate`) không phản ánh thời gian sinh thật nên không dùng.

### 5.6 Nâng cấp ba thành phần (T10)

Ba thay đổi được đo riêng trên cùng bộ test, với các cờ mới đều tắt ở cấu hình mặc định.

**(a) LLM lớn qua API.** Thay Qwen2.5 cục bộ bằng Qwen3.8-27B qua Groq (`t2_rag_api`, 114 câu test; bảng T2 báo cả 163 câu nên số hơi khác, ví dụ answer_correct_overall 0,622; số test lấy từ `results/t2_rag_api/metrics.json`): answer_correct 0,515 → 0,632; citation precision 0,764 → 0,984; groundedness 0,494 → 0,706; abstain recall 0,50 → 0,78. Đổi lại over-abstain tăng 0,074 → 0,235: ở nhóm câu hỏi nhận diện tranh theo mô tả, truy xuất không đưa tranh đúng vào bằng chứng nên LLM chặt chẽ hơn từ chối nhiều hơn (tỉ lệ từ chối nhóm này 0,24 → 0,88). Mặt trái: số câu tiền đề sai bị chấp nhận tăng từ 2 lên 5 (trong 14 câu), tức LLM lớn dễ thuận theo tiền đề sai hơn.

**(b) Bộ truy xuất mạnh hơn (CLIP ViT-L/14).** Thay CLIP ViT-B/32 (T1, 175 truy vấn):

| Cấu hình | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| CLIP-only B/32 (dịch EN) | 0,103 | 0,257 | 0,320 | 0,179 |
| CLIP-only L/14 | 0,154 | 0,331 | 0,406 | 0,242 |
| hybrid + BLIP-ITM, B/32 | 0,309 | 0,571 | 0,640 | 0,427 |
| hybrid + BLIP-ITM, L/14 | 0,343 | 0,623 | 0,669 | 0,466 |

SigLIP chưa thử.

**(c) Caption bằng VLM lớn.** `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (NVIDIA NIM) mô tả chi tiết 2.208/2.210 tranh; mô tả trở thành chunk `vlm_caption` trong chỉ mục văn bản và là caption trong evidence. Chunk VLM dài và dày từ khoá nên lấn át chunk metadata (text-only R@1 0,337 → 0,274); trừ 0,06 điểm cho trường này (chọn trên dev trong các mức 0/0,03/0,06/0,10, `results/t10_sweep/field_penalty_dev.md`) khắc phục được:

| Cấu hình | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| text-only (cơ sở) | 0,337 | 0,503 | 0,554 | 0,415 |
| text-only + chunk VLM, không phạt | 0,274 | 0,480 | 0,554 | 0,373 |
| text-only + chunk VLM, phạt 0,06 | 0,343 | 0,531 | 0,617 | 0,432 |
| hybrid + BLIP-ITM + CLIP-L/14 | 0,343 | 0,623 | 0,669 | 0,466 |
| **hybrid + BLIP-ITM + CLIP-L/14 + chunk VLM (phạt 0,06)** | **0,371** | **0,669** | **0,731** | **0,499** |

So với hybrid+BLIP gốc, R@5 tăng 0,571 → 0,669 và R@10 tăng 0,640 → 0,731.

**Câu hỏi nhận diện theo mô tả.** Đây vẫn là nhóm yếu nhất (17 câu, dạng "Ai vẽ bức tranh <mô tả>?"). Hai biện pháp (dùng trọng số CONTENT khi câu hỏi không nêu tên; cắt khung câu hỏi tiếng Việt trước khi dịch) cùng việc giữ 5 bằng chứng đưa tỉ lệ tranh đúng nằm trong bằng chứng từ 0,18 lên 0,28 (tổng các nhóm có đáp án 0,81 → 0,83; `results/t10_compare/`). Cỡ mẫu nhỏ (một câu = 0,06) nên đây là cải thiện nhỏ, chưa kết luận chắc. Trên 94 câu test chung, cấu hình đầy đủ (`t10_full_api`, 30 câu cuối chưa chạy xong do hết hạn mức token/ngày của API) không tốt hơn `t2_rag_api` ở answer_correct (0,615 so với 0,635) và nhóm mô tả nội dung vẫn bị từ chối nhiều (0,92); các cải thiện truy xuất ở trên chưa chuyển hết sang mức hỏi đáp.

## 6. Phân tích lỗi

Chi tiết ở `docs/report/error_cases.md` (12 ca thành công, 12 ca thất bại, chấm groundedness 30 mẫu).

- **Nhãn tự động (`base`):** OK 40,4%; HALLUCINATION 21,9% (cận trên, vì NLI âm tính giả nhiều); RETRIEVAL_MISS 14,0%; UNDER_ABSTAIN 14,0%; WRONG_ANSWER 7,9%; PREMISE_ACCEPTED 1,8%.
- **Điểm yếu lớn nhất:** truy xuất theo mô tả nội dung ảnh (14/17 câu hỏng).
- **Từ chối:** gần như hoàn toàn nhờ LLM tự từ chối; các luật R1/R2/R3 hiếm khi kích hoạt. Câu ngoài kho nhưng cùng họa sĩ với một tranh trong kho (Van Gogh) vẫn bị trả lời.
- **Groundedness chấm theo rubric (30 mẫu):** điểm trung bình 0,70 (60% mẫu đạt điểm tối đa), NLI tự động 0,57; hai cách đồng ý trên 70% mẫu. NLI có 5 âm tính giả và 2 dương tính giả.
- **Lỗi khác:** lẫn chữ Hán trong câu trả lời tiếng Việt; chọn nhầm phần tử trong chuỗi provenance; một số nhãn vàng lệch dữ liệu.

## 7. Hạn chế

- Kho chỉ có khoảng 2.200 tranh của một bảo tàng; câu hỏi ngoài kho bị từ chối (khi cổng hoạt động) thay vì trả lời bằng kiến thức chung.
- Bộ đánh giá tự sinh, nhỏ (114 câu test), nên khoảng tin cậy rộng; chênh lệch dưới khoảng 0,03 không kết luận được.
- Cổng từ chối yếu (recall 0,38), hiệu chỉnh trên chỉ 49 câu dev.
- Đo bằng NLI có âm tính giả và dương tính giả đáng kể.
- BLIP caption/VQA sai ở chi tiết nhỏ; dịch VI→EN có thể làm lệch tên riêng.
- Độ trễ cao khi sinh bằng LLM cục bộ; số đo T5 là của Kaggle T4. LLM qua API bị giới hạn token/ngày nên một số lượt chạy phải chia nhiều đợt.
- Câu hỏi nhận diện tranh theo mô tả nội dung vẫn là điểm yếu (tranh đúng nằm trong bằng chứng ở 28% trong 17 câu).

## 8. Hướng phát triển

1. Cải thiện truy xuất theo mô tả ảnh: dùng caption BLIP làm văn bản phụ cho nhánh BGE-M3 và mở rộng truy vấn bằng bản dịch.
2. Thêm luật từ chối dựa trên đối chiếu tên tranh và họa sĩ trong câu hỏi với bằng chứng; kiểm tra tiền đề trước khi sinh.
3. Lọc chữ Hán trong câu trả lời; thử SigLIP và VLM hỏi đáp thị giác (VQA) tại thời điểm truy vấn.
4. Hiệu chỉnh hoặc thay NLI (so câu trả lời với trường được hỏi).
5. Mở rộng bộ đánh giá (thêm câu hỏi, thêm mẫu chấm groundedness) để tăng độ tin cậy.
6. Điểm cộng đã thử và cho kết quả âm tính: CLIP đa ngôn ngữ (T9.1), cross-encoder rerank chunk (T9.3), kiểm tra mâu thuẫn bằng NLI (T9.2); OCR (T9.6) hữu ích cho ảnh tải lên và chữ ghi trong metadata, yếu trên ảnh kho độ phân giải thấp. Giọng nói nằm ngoài phạm vi.

## 9. Tái lập

`README.md` mô tả đầy đủ: cài đặt (`uv sync`), giải nén hoặc dựng lại artefact, chạy CLI và Gradio, chạy ma trận thí nghiệm và hiệu chỉnh. Notebook nộp bài `notebooks/final_end_to_end.ipynb` chạy từ đầu đến cuối trên Google Colab (hoặc local); thiết kế chi tiết ở `docs/SYSTEM_DESIGN.md`, từng bước và lệnh kiểm tra ở `docs/IMPLEMENTATION_PLAN.md`.
