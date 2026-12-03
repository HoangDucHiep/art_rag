| exp | description | split | n | recall@1 | recall@5 | recall@10 | mrr | p@5 | latency_p50_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | Baseline: full grounded RAG, cấu hình mặc định (Qwen local, rerank BLIP-ITM) | test | 175 | 0.314 | 0.566 | 0.640 | 0.429 | 0.113 | – |
| t1_clip_blip_30_70 | T1: CLIP + BLIP-ITM rerank, w_clip=0.3, w_blip=0.7 | test | 175 | 0.160 | 0.286 | 0.337 | 0.221 | 0.057 | – |
| t1_clip_blip_50_50 | T1: CLIP + BLIP-ITM rerank, w_clip=0.5, w_blip=0.5 | test | 175 | 0.131 | 0.286 | 0.343 | 0.204 | 0.057 | – |
| t1_clip_blip_70_30 | T1: CLIP + BLIP-ITM rerank, w_clip=0.7, w_blip=0.3 | test | 175 | 0.114 | 0.269 | 0.331 | 0.186 | 0.054 | – |
| t1_clip_t0_en | T1: CLIP-only, template T0, truy vấn EN | test | 175 | 0.103 | 0.257 | 0.320 | 0.179 | 0.051 | – |
| t1_clip_t0_vi | T1: CLIP-only, template T0, truy vấn VI | test | 175 | 0.131 | 0.240 | 0.297 | 0.183 | 0.048 | – |
| t1_clip_t1_en | T1: CLIP-only, template T1, truy vấn EN | test | 175 | 0.086 | 0.269 | 0.320 | 0.162 | 0.054 | – |
| t1_clip_t1_vi | T1: CLIP-only, template T1, truy vấn VI | test | 175 | 0.091 | 0.211 | 0.286 | 0.157 | 0.042 | – |
| t1_clip_t2_en | T1: CLIP-only, template T2, truy vấn EN | test | 175 | 0.097 | 0.246 | 0.326 | 0.168 | 0.049 | – |
| t1_clip_t2_vi | T1: CLIP-only, template T2, truy vấn VI | test | 175 | 0.097 | 0.206 | 0.269 | 0.160 | 0.041 | – |
| t1_hybrid_blip | T1: hybrid minmax + BLIP-ITM rerank | test | 175 | 0.309 | 0.571 | 0.640 | 0.427 | 0.114 | – |
| t1_hybrid_minmax | T1: hybrid CLIP + BGE-M3, hợp nhất minmax | test | 175 | 0.314 | 0.560 | 0.611 | 0.422 | 0.112 | – |
| t1_hybrid_rrf | T1: hybrid CLIP + BGE-M3, hợp nhất RRF | test | 175 | 0.223 | 0.406 | 0.531 | 0.319 | 0.081 | – |
| t1_text_only | T1: chỉ nhánh BGE-M3 (text-only) | test | 175 | 0.337 | 0.503 | 0.554 | 0.415 | 0.101 | – |
