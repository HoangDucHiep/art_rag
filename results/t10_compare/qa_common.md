# So sánh QA trên 94 câu chung (split=test)

| Chỉ số | base | t2_rag_api | t10_full_api |
|---|---|---|---|
| answer_correct | 0.500 | 0.635 | 0.615 |
| coverage | 0.923 | 0.788 | 0.731 |
| citation_precision | 0.754 | 0.980 | 1.000 |
| groundedness | 0.438 | 0.684 | 0.519 |
| abstain_acc | 0.787 | 0.755 | 0.734 |
| abstain_recall | 0.500 | 0.750 | 0.750 |
| abstain_precision | 0.778 | 0.656 | 0.600 |
| over_abstain | 0.077 | 0.212 | 0.269 |
| premise_accepted | 2 | 5 | 4 |

Theo nhóm (n, đúng, tỉ lệ từ chối):

| Nhóm | base | t2_rag_api | t10_full_api |
|---|---|---|---|
| answerable_content | 12, 0.75, 0.25 | 12, 0.17, 0.83 | 12, 0.08, 0.92 |
| answerable_title | 36, 0.97, 0.03 | 36, 0.97, 0.03 | 36, 0.92, 0.08 |
| noisy_false_premise | 14, 0.86, 0.86 | 14, 0.64, 0.36 | 14, 0.71, 0.43 |
| noisy_near_duplicate | 7, 0.00, 0.00 | 7, 0.00, 0.00 | 7, 0.00, 0.00 |
| noisy_question | 4, 1.00, 0.00 | 4, 1.00, 0.00 | 4, 1.00, 0.00 |
| unanswerable_missing_attr | 11, 0.45, 0.45 | 11, 1.00, 1.00 | 11, 1.00, 1.00 |
| unanswerable_outside | 10, 0.90, 0.90 | 10, 1.00, 1.00 | 10, 1.00, 1.00 |
