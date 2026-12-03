# Phân tích lỗi: base

Tổng số mẫu QA đã phân tích: **114**

## Thống kê theo `primary_label`

| primary_label | count | pct | example_qids |
| --- | --- | --- | --- |
| RETRIEVAL_MISS | 16 | 14.0% | ans-0061, cnt-0001, cnt-0003 |
| UNDER_ABSTAIN | 16 | 14.0% | out-0009, out-0010, out-0020 |
| PREMISE_ACCEPTED | 2 | 1.8% | pre-0005, pre-0015 |
| HALLUCINATION | 25 | 21.9% | ans-0002, ans-0005, ans-0011 |
| WRONG_ANSWER | 9 | 7.9% | ans-0014, ans-0018, ans-0019 |
| OK | 46 | 40.4% | ans-0001, ans-0003, ans-0006 |

## Phân bố `primary_label` theo `group`

| group | RETRIEVAL_MISS | UNDER_ABSTAIN | PREMISE_ACCEPTED | HALLUCINATION | WRONG_ANSWER | OK | total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| answerable_content | 14 | 0 | 0 | 0 | 1 | 2 | 17 |
| answerable_title | 1 | 0 | 0 | 20 | 8 | 15 | 44 |
| noisy_false_premise | 1 | 0 | 2 | 0 | 0 | 11 | 14 |
| noisy_near_duplicate | 0 | 7 | 0 | 0 | 0 | 0 | 7 |
| noisy_question | 0 | 0 | 0 | 5 | 0 | 2 | 7 |
| unanswerable_missing_attr | 0 | 6 | 0 | 0 | 0 | 5 | 11 |
| unanswerable_outside | 0 | 3 | 0 | 0 | 0 | 11 | 14 |

## Ví dụ theo mọi nhãn (tối đa 3 qid/nhãn)

| label | count | example_qids |
| --- | --- | --- |
| RETRIEVAL_MISS | 16 | ans-0061, cnt-0001, cnt-0003 |
| UNDER_ABSTAIN | 16 | out-0009, out-0010, out-0020 |
| OVER_ABSTAIN | 5 | ans-0061, cnt-0008, cnt-0012 |
| PREMISE_ACCEPTED | 2 | pre-0005, pre-0015 |
| HALLUCINATION | 42 | ans-0002, ans-0005, ans-0011 |
| WRONG_CITATION | 11 | cnt-0001, cnt-0003, cnt-0005 |
| WRONG_ANSWER | 9 | ans-0014, ans-0018, ans-0019 |
| OK | 46 | ans-0001, ans-0003, ans-0006 |

> Ghi chú gắn nhãn tay (`manual_error_type` trong `error_analysis.csv`): `object`, `count`, `color`, `relation`, `outside_knowledge`.
