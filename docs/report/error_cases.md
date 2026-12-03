# Phân tích lỗi (T8.3)

Nguồn: `results/base/` (hệ thống đầy đủ: Qwen2.5-3B 4-bit, rerank BLIP-ITM, citation repair, cổng từ chối mặc định), tập **test 114 câu QA**, chạy trên Kaggle T4. Nhãn tự động từ `python -m artrag.eval.error_analysis --exp base` (`results/base/error_analysis.csv`, `error_summary.md`).

> **Lưu ý về người chấm.** Bảng chấm groundedness ở mục 3 do **trợ lý AI (Claude)** đọc câu trả lời và bằng chứng rồi chấm theo rubric, không phải chấm tay độc lập của người làm đồ án. Cần người làm hoặc giảng viên kiểm tra lại một phần trước khi dùng làm kết luận cuối cùng. Điểm từng mẫu nằm ở `results/base/groundedness_manual.json`.

## 1. Tóm tắt nhãn tự động

| Nhãn chính | Số câu | Tỷ lệ |
|---|---:|---:|
| OK | 46 | 40,4% |
| HALLUCINATION (theo NLI) | 25 | 21,9% |
| RETRIEVAL_MISS | 16 | 14,0% |
| UNDER_ABSTAIN (đáng từ chối mà vẫn trả lời) | 16 | 14,0% |
| WRONG_ANSWER | 9 | 7,9% |
| PREMISE_ACCEPTED | 2 | 1,8% |

Ba điều rút ra trước khi đọc từng ca:

1. **Nhãn HALLUCINATION bị thổi phồng.** Nó dựa vào điểm NLI < ngưỡng, mà NLI đang cho **âm tính giả** nhiều (xem mục 3: 5/30 mẫu đúng bằng chứng nhưng NLI = 0). Ví dụ `ans-0002`, `noi-0003`: họa sĩ đúng nhưng bị gắn HALLUCINATION. Con số 21,9% là cận trên, không phải tỷ lệ bịa thật.
2. **Nhóm câu hỏi theo nội dung ảnh (`answerable_content`) gần như thất bại**: 2/17 OK, 14/17 RETRIEVAL_MISS. Truy xuất theo mô tả thị giác tiếng Việt là điểm yếu lớn nhất (khớp với T1: Recall@1 của CLIP chỉ 0,09–0,13).
3. **Cổng từ chối hầu như không kích hoạt**: các ca từ chối đúng đều do **LLM tự từ chối** (`LLM_DECLINED`) hoặc không còn citation hợp lệ (`NO_VALID_CITATION`), không phải do luật R1/R2/R3. Khớp với T4 (recall từ chối 0,38) và ablation `t3_no_gate`.

## 2. Ca thành công (12)

| # | qid | Nhóm | Điều thể hiện |
|---|---|---|---|
| 1 | ans-0001 | tra cứu họa sĩ | "Mount Sainte-Victoire" → Paul Cézanne `[IMG-01]`, đúng tranh, NLI 0,87 |
| 2 | ans-0003 | tra cứu họa sĩ | "Winter Day" → Maruyama Ōkyo, 1784; đúng và bám bằng chứng |
| 3 | ans-0010 | năm sáng tác | "The Miracles of Saint James…" → 1726, đúng |
| 4 | ans-0018 | năm sáng tác | "Jeremiah Belknap" → khoảng 1758, đúng |
| 5 | ans-0037 | chất liệu | "Interior of a Synagogue" → dầu trên vải, đúng |
| 6 | cnt-0002 | nội dung ảnh | Mô tả cặp đôi quý tộc → "A Bridal Couple", chất liệu oil on panel đúng nhãn vàng |
| 7 | cnt-0019 | nội dung ảnh | Mô tả bò tót và cậu chăn bò → "Herdboys and Buffalo…", văn hóa đúng nhãn vàng |
| 8 | noi-0001 | câu hỏi nhiễu | Câu mở đầu "Tôi đang tìm tranh treo phòng khách…" không làm lệch kết quả |
| 9 | noi-0008 | câu hỏi nhiễu | Câu nhiễu thời tiết, vẫn trả lời đúng chất liệu |
| 10 | pre-0002 | tiền đề sai | Hỏi năm 1687 trong khi nhãn vàng 1668 → từ chối thay vì chấp nhận |
| 11 | out-0003, out-0005 | ngoài kho | "Bố cục số 8" (Kandinsky) và "Guernica" → từ chối đúng |
| 12 | mis-0003, mis-0004 | thiếu trường | "Vẽ trong bao nhiêu ngày", "kích thước khung" → từ chối (`NO_VALID_CITATION`), không bịa |

Tổng quan nhóm: hỏi theo **tên tranh** (`answerable_title`) đúng 15/44 theo nhãn tự động nhưng phần lớn câu "sai" thuộc nhãn HALLUCINATION do NLI; câu tiền đề sai được xử lý đúng 11/14; câu ngoài kho từ chối đúng 11/14.

## 3. Ca thất bại (12), theo nhóm nguyên nhân

### 3.1 Truy xuất sai khi hỏi theo nội dung ảnh (RETRIEVAL_MISS)
- **cnt-0001** — mô tả "thiên thần kéo vị thần chân dê…" (nhãn vàng: Nicolas Poussin, cma-108555). Evidence là "Green Tara" (Nepal) và các tranh không liên quan; câu trả lời **chuyển sang tiếng Trung giữa chừng** và vẫn gắn `[IMG-01]`. Nguyên nhân: CLIP/BGE-M3 không khớp mô tả thần thoại; Qwen2.5 lẫn chữ Hán.
- **cnt-0007** — mô tả "người đàn ông mặc giáp, chỉ tay về hạm đội" (gold: 1653). Trả về "Marine" của W. M. Chase, 1888: bám bằng chứng nhưng **sai tranh**. Groundedness cao không đồng nghĩa với đúng.
- **cnt-0014** — mô tả tranh sơn thủy bằng mực (gold: Japan, Muromachi). Trả lời "Edo hoặc Joseon" theo một tranh phong cảnh khác, thêm đoạn "Southern School" tự bịa.

### 3.2 Chấp nhận tiền đề sai (PREMISE_ACCEPTED, 2/14)
- **pre-0005** — "Vì sao **Yi Bul-hae** vẽ *Piazza San Marco, Venice*?" (họa sĩ thật: Bernardo Bellotto). Evidence có đúng tranh nhưng mô hình **không đối chiếu họa sĩ** mà bịa động cơ.
- **pre-0015** — "Vì sao **Friedrich Amerling** vẽ *Ōtsu-e Nirvana of the Buddha*?" (thật: Hakuen). NLI chấm 1,0 (dương tính giả) dù câu trả lời trái bằng chứng. Đây là ca NLI không bắt được tiền đề sai.

### 3.3 Trả lời sai dù có bằng chứng đúng (WRONG_ANSWER)
- **ans-0014** — "Fushan Monastery" năm nào: trả lời 1588 khớp bằng chứng `c. 1588`, nhưng nhãn vàng là 1583. Đây là **lệch dữ liệu giữa trường ngày dùng để sinh nhãn và văn bản bằng chứng**, không phải lỗi mô hình (cần ghi vào hạn chế của bộ eval).
- **ans-0035** — "Trước khi về bảo tàng, tranh thuộc về ai?": trả lời Dr. F. R. Martin (có trong chuỗi sở hữu nhưng là chủ đời trước, không phải chủ ngay trước bảo tàng — nhãn vàng: Stephen Junkunc IV). Mô hình chọn sai phần tử trong chuỗi provenance dài.
- **ans-0049** — văn hóa của "Ganesha-Janani": trả lời "Kalighat, Đông Ấn, Bengal, Kolkata" gần đúng nhưng định dạng khác nhãn vàng; thuộc loại sai do ghép chuỗi.

### 3.4 Đáng từ chối nhưng vẫn trả lời (UNDER_ABSTAIN, 16/114)
- **out-0009** — "Hoa hướng dương" của Van Gogh (không có trong CMA): trả lời "1889" dựa trên bức "Two Poplars…" của cùng họa sĩ. Evidence sai tranh nhưng cùng họa sĩ nên điểm truy xuất cao, cổng không chặn.
- **out-0020** — "Hoa khuêu" của Monet: trả lời 1864 kèm `[IMG-01]` trỏ tới tranh khác.
- **mis-0002/0007/0012** — "Người mẫu trong tranh là ai?": mô hình **đồng nhất họa sĩ với người mẫu** (Hua Yan, Carracci, Sanju). Thông tin này không có trong KB nên đáng ra phải từ chối.
- **sim-0001, sim-0005** (7/7 nhóm `noisy_near_duplicate`): tiêu đề trùng nhiều tranh ("Portrait of a Woman", các lá Album); hệ thống chọn một tranh mà không nêu sự mơ hồ.

### 3.5 Hiện tượng ngôn ngữ
- Ít nhất **cnt-0001, ans-0040, cnt-0019** có chữ Hán lẫn trong câu trả lời tiếng Việt (ví dụ "绸缎"). Đây là hạn chế của Qwen2.5-3B, chưa có bước lọc.

## 4. Chấm groundedness 30 mẫu (rubric)

Mẫu: 30 trong 81 câu có trả lời và có citation, chọn ngẫu nhiên seed 0 (`results/base/groundedness_manual_sample.json`).
Rubric: **2** = mọi khẳng định được bằng chứng đã dẫn xác nhận; **1** = ý chính đúng nhưng có chi tiết không có hoặc trái bằng chứng; **0** = khẳng định chính không có hoặc trái bằng chứng.

| qid | Điểm tay | NLI | Ghi chú |
|---|---:|---:|---|
| ans-0002 | 1 | 0.0 | Đúng họa sĩ; "triển lãm năm 1971" sai (bằng chứng chỉ ghi mua năm 1971). |
| ans-0003 | 2 | 1.0 |  |
| ans-0010 | 2 | 1.0 |  |
| ans-0011 | 2 | 1.0 |  |
| ans-0012 | 2 | 0.0 | Ngày "1300s" đúng bằng chứng; NLI chấm 0 (âm tính giả). |
| ans-0013 | 1 | 1.0 | Niên đại đúng; "sinh năm 1478–1506" sai (đó là năm sinh–mất). |
| ans-0014 | 2 | 1.0 | Khớp bằng chứng "c. 1588"; nhãn vàng (1583) lệch dữ liệu. |
| ans-0018 | 2 | 1.0 |  |
| ans-0034 | 2 | 0.0 | Chuỗi sở hữu đúng; NLI chấm 0 (câu dài, âm tính giả). |
| ans-0035 | 2 | 1.0 | Martin có trong chuỗi sở hữu nhưng không phải chủ ngay trước bảo tàng (sai đáp án, không sai bằng chứng). |
| ans-0037 | 2 | 1.0 |  |
| ans-0040 | 1 | 0.0 | "Lụa" đúng nhưng lẫn chữ Hán, nói "giấy"; dẫn thêm IMG-02 không liên quan. |
| ans-0047 | 2 | 0.0 | NLI chấm 0 (âm tính giả). |
| ans-0053 | 1 | 1.0 | Pahari đúng; phần "từ các triển lãm…" không có trong bằng chứng. |
| ans-0062 | 2 | 1.0 |  |
| ans-0063 | 1 | 0.0 | Họa sĩ và năm vẽ đúng; "sinh năm 1610–1690" lẫn năm sinh–mất. |
| cnt-0002 | 2 | 1.0 | Bám bằng chứng; tranh có thể đúng (khớp nhãn vàng). |
| cnt-0007 | 2 | 1.0 | Đúng với bằng chứng nhưng sai tranh (retrieval miss): groundedness cao không có nghĩa đúng. |
| cnt-0009 | 0 | 1.0 | Khẳng định tranh khớp mô tả "đánh đập" trong khi caption là "người phụ nữ cài hoa". |
| cnt-0014 | 1 | 0.0 | Văn hóa khớp bằng chứng; "Southern School…" tự thêm. |
| cnt-0019 | 2 | 1.0 | Khớp bằng chứng; lẫn chữ Hán "绸缎". |
| mis-0002 | 0 | 0.0 | Đồng nhất họa sĩ với "người mẫu": không có trong bằng chứng. |
| mis-0007 | 0 | 0.0 | Như trên (Carracci là họa sĩ, không phải người mẫu). |
| mis-0012 | 0 | 0.0 | Như trên (Sanju là họa sĩ). |
| noi-0003 | 2 | 0.0 | Đúng; NLI chấm 0 vì câu trả lời lặp lại câu nhiễu "Hôm nay thời tiết…". |
| noi-0004 | 2 | 0.0 | NLI chấm 0 (âm tính giả). |
| out-0009 | 0 | 0.0 | Trả lời "Hoa hướng dương" dựa trên bức tranh khác của Van Gogh: không có trong bằng chứng. |
| pre-0015 | 0 | 1.0 | Chấp nhận tiền đề sai (Amerling) trái bằng chứng (Hakuen) và bịa động cơ; NLI chấm 1 (dương tính giả). |
| sim-0001 | 2 | 1.0 | Bám bằng chứng; tiêu đề trùng nhiều tranh (xem phần lỗi). |
| sim-0004 | 2 | 1.0 |  |

**Tổng hợp.**
- 18 mẫu điểm 2 (60%), 6 mẫu điểm 1 (20%), 6 mẫu điểm 0 (20%); **điểm trung bình 0,70 trên thang 0–1** (tương đương 42/60).
- NLI tự động trung bình **0,57** trên cùng 30 mẫu; hai thước đo đồng ý (NLI ≥ 0,5 so với điểm tay = 2) trên 21/30 mẫu (70%).
- **5 âm tính giả** của NLI (ans-0012, ans-0034, ans-0047, noi-0003, noi-0004) và **2 dương tính giả** (cnt-0009, pre-0015). NLI thấp khi câu dài, lặp lại câu nhiễu hoặc chứa thông tin hơi diễn đạt lại; NLI cao khi câu trả lời lấy lại đúng từ khóa của bằng chứng dù trả lời sai tiền đề.
- Cả 6 mẫu điểm 0 thuộc bốn nhóm: **đồng nhất họa sĩ với người mẫu** (3), **chấp nhận tiền đề sai** (1), **suy từ tranh khác của cùng họa sĩ** (1), **gán tranh khớp mô tả không có trong bằng chứng** (1).

## 5. Hướng cải thiện (ưu tiên theo tác động)

1. **Truy xuất theo mô tả ảnh** (14/17 câu nội dung hỏng): dùng caption BLIP làm văn bản phụ cho nhánh BGE-M3, hoặc mở rộng truy vấn tiếng Anh bằng bản dịch đã có.
2. **Cổng từ chối cho ngoài kho/thiếu trường**: thêm luật so khớp tên tác phẩm và họa sĩ trong câu hỏi với evidence (nếu tên tranh nêu trong câu hỏi không có trong top-K thì từ chối); luật R2/R3 hiện gần như không kích hoạt.
3. **Kiểm tra tiền đề**: khi câu hỏi nêu họa sĩ, đối chiếu với trường `artist` của evidence trước khi sinh.
4. **Lọc ngôn ngữ**: phát hiện chữ Hán trong câu trả lời và sinh lại hoặc loại bỏ.
5. **Thay/hiệu chỉnh NLI** (hoặc dùng NLI trên cặp "câu trả lời gốc, trường được hỏi") vì âm tính giả làm nhãn HALLUCINATION tăng giả tạo.
6. **Sửa bộ nhãn vàng** cho các ca lệch dữ liệu như `ans-0014` (1583 so với `c. 1588` trong văn bản).
