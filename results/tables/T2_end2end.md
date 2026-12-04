| exp | description | split | n | answer_correct | answer_correct_overall | coverage | citation_precision | citation_hit | groundedness | abstention_accuracy | abstain_f1 | over_abstain_rate | premise_corrected | premise_accepted | latency_p50_ms | latency_p95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | Baseline: full grounded RAG, cấu hình mặc định (Qwen local, rerank BLIP-ITM) | test | 114 | 0.556 | 0.515 | 0.926 | 0.764 | 0.846 | 0.494 | 0.798 | 0.604 | 0.074 | 0 | 2 | 5250.000 | 10106.150 |
| t2_no_rag | T2: no-RAG (chỉ LLM, prompt no_rag_vi) | test | 114 | 0.044 | 0.044 | 1.000 | 0.000 | 0.000 | – | 0.596 | – | 0.000 | 0 | 14 | 4615.500 | 8129.000 |
| t2_rag_api | T2: full grounded RAG, Groq API | all | 163 | 0.824 | 0.622 | 0.755 | 0.988 | 0.988 | 0.731 | 0.761 | 0.673 | 0.245 | 4 | 5 | 4334.000 | 54184.700 |
| t2_rag_flan | T2: full RAG, FLAN-T5 + dịch EN/VI | test | 114 | 0.158 | 0.044 | 0.279 | 0.227 | 0.227 | 0.517 | 0.482 | 0.472 | 0.721 | 0 | 3 | 5802.000 | 6852.200 |
| t2_rag_qwen | T2: full grounded RAG, Qwen local | test | 114 | 0.556 | 0.515 | 0.926 | 0.764 | 0.846 | 0.494 | 0.798 | 0.604 | 0.074 | 0 | 2 | 438.000 | 1264.050 |
| t2_retrieval_only | T2: retrieval-only (tóm tắt top-1, không LLM) | test | 114 | 0.656 | 0.618 | 0.941 | 0.821 | 0.821 | 0.159 | 0.649 | 0.154 | 0.059 | 7 | 7 | 411.500 | 1222.350 |
