# T10.3 quét hệ số phạt điểm cho chunk `vlm_caption` (text-only, tập dev, 75 truy vấn)

| Cấu hình | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| Chỉ mục text gốc (không có chunk VLM) | 0.387 | 0.507 | 0.587 | 0.447 |
| Có chunk VLM, không phạt | 0.387 | 0.520 | 0.573 | 0.454 |
| Phạt 0,03 | 0.427 | 0.520 | 0.627 | 0.482 |
| Phạt 0,06 (được chọn) | 0.400 | 0.533 | 0.640 | 0.470 |
| Phạt 0,10 | 0.413 | 0.533 | 0.627 | 0.476 |
