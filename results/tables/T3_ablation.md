| exp | description | split | n | answer_correct | answer_correct_overall | coverage | citation_precision | citation_hit | groundedness | abstention_accuracy | abstain_f1 | over_abstain_rate | premise_corrected | premise_accepted | latency_p50_ms | latency_p95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | Baseline: full grounded RAG, cấu hình mặc định (Qwen local, rerank BLIP-ITM) | test | 114 | 0.556 | 0.515 | 0.926 | 0.764 | 0.846 | 0.494 | 0.798 | 0.604 | 0.074 | 0 | 2 | 5250.000 | 10106.150 |
| t3_ctx3000 | T3 ablation: context 3000 token | test | 114 | 0.587 | 0.544 | 0.926 | 0.743 | 0.846 | 0.457 | 0.789 | 0.577 | 0.074 | 0 | 2 | 5637.000 | 10532.750 |
| t3_ctx800 | T3 ablation: context 800 token | test | 114 | 0.581 | 0.529 | 0.912 | 0.757 | 0.828 | 0.500 | 0.807 | 0.643 | 0.088 | 0 | 2 | 4390.000 | 8438.800 |
| t3_k1 | T3 ablation: evidence top_k = 1 | test | 114 | 0.559 | 0.485 | 0.868 | 0.881 | 0.881 | 0.596 | 0.798 | 0.610 | 0.132 | 0 | 0 | 3095.500 | 8206.300 |
| t3_k5 | T3 ablation: evidence top_k = 5 | test | 114 | 0.597 | 0.544 | 0.912 | 0.797 | 0.846 | 0.531 | 0.798 | 0.618 | 0.088 | 1 | 2 | 3759.500 | 9562.800 |
| t3_no_gate | T3 ablation: tắt gate abstention | test | 114 | 0.552 | 0.544 | 0.985 | 0.709 | 0.812 | 0.465 | 0.825 | 0.625 | 0.015 | 0 | 2 | 466.000 | 6481.650 |
| t3_no_repair | T3 ablation: tắt sửa citation (citations.repair=false) | test | 114 | 0.630 | 0.426 | 0.676 | 0.764 | 0.913 | 0.527 | 0.728 | 0.597 | 0.324 | 0 | 0 | 440.000 | 1333.350 |
| t3_no_vqa | T3 ablation: bỏ VQA | test | 114 | 0.587 | 0.544 | 0.926 | 0.747 | 0.848 | 0.463 | 0.816 | 0.655 | 0.074 | 1 | 2 | 445.000 | 6525.250 |
| t3_prompt_v2 | T3 ablation: prompt grounded_vi_v2_fewshot | test | 114 | 0.603 | 0.559 | 0.926 | 0.794 | 0.844 | 0.555 | 0.789 | 0.549 | 0.074 | 0 | 1 | 3251.000 | 7051.450 |
| t3_prompt_v3 | T3 ablation: prompt grounded_vi_v3_structured | test | 114 | 0.562 | 0.529 | 0.941 | 0.447 | 0.833 | 0.174 | 0.746 | 0.400 | 0.059 | 0 | 2 | 4006.500 | 6913.750 |
| t3_rerank_always | T3 ablation: luôn rerank | test | 114 | 0.533 | 0.471 | 0.882 | 0.714 | 0.806 | 0.483 | 0.781 | 0.596 | 0.118 | 0 | 2 | 3570.500 | 9569.050 |
| t3_rerank_never | T3 ablation: không rerank | test | 114 | 0.587 | 0.544 | 0.926 | 0.743 | 0.846 | 0.458 | 0.781 | 0.549 | 0.074 | 0 | 2 | 450.000 | 5699.750 |
