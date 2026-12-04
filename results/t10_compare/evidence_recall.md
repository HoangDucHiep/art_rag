# Tranh đúng trong bằng chứng, theo nhóm (split=all)

Mỗi ô: top-1 đúng / có trong bằng chứng / tỉ lệ từ chối (n = số câu có gold).

| Nhóm | n | t2_retrieval_only | t10_ret_frame | t10_ret_frame_k5 |
|---|---|---|---|---|
| answerable_content | 17 | 0.18 / 0.18 / 0.18 | 0.16 / 0.20 / 0.24 | 0.16 / 0.28 / 0.24 |
| answerable_title | 44 | 0.98 / 0.98 / 0.02 | 0.97 / 0.97 / 0.03 | 0.97 / 0.97 / 0.03 |
| noisy_false_premise | 14 | 0.79 / 0.93 / 0.00 | 0.80 / 0.85 / 0.00 | 0.80 / 0.85 / 0.00 |
| noisy_near_duplicate | 7 | 0.86 / 1.00 / 0.00 | 0.90 / 0.90 / 0.00 | 0.90 / 1.00 / 0.00 |
| noisy_question | 7 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 |
| unanswerable_missing_attr | 11 | 0.36 / 0.73 / 0.00 | 0.60 / 0.73 / 0.00 | 0.60 / 0.93 / 0.00 |
| ALL_WITH_GOLD | 100 | 0.74 / 0.81 / 0.04 | 0.76 / 0.79 / 0.06 | 0.76 / 0.83 / 0.06 |
