| exp | description | split | n | recall@1 | recall@5 | recall@10 | mrr | p@5 | latency_p50_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | Baseline: full grounded RAG, cấu hình mặc định (Qwen local, rerank BLIP-ITM) | test | 175 | 0.314 | 0.566 | 0.640 | 0.429 | 0.113 | 1448.380 |
| t10_clip_l | T10.2: CLIP-only, CLIP ViT-L/14 (so với t1_clip_t1_vi) | test | 175 | 0.154 | 0.331 | 0.406 | 0.242 | 0.066 | 1163.238 |
| t10_hybrid_clip_l | T10.2: hybrid minmax, CLIP ViT-L/14 (so với t1_hybrid_minmax) | test | 175 | 0.354 | 0.594 | 0.657 | 0.464 | 0.119 | 1039.854 |
| t10_hybrid_clip_l_blip | T10.2: hybrid + BLIP-ITM, CLIP ViT-L/14 (so với t1_hybrid_blip) | test | 175 | 0.343 | 0.623 | 0.669 | 0.466 | 0.125 | 12880.502 |
| t10_hybrid_vlm | T10.3: hybrid + chunk mô tả VLM (so với t1_hybrid_minmax) | test | 175 | 0.246 | 0.526 | 0.606 | 0.374 | 0.105 | 889.196 |
| t10_hybrid_vlm_clip_l_blip | T10.2+T10.3: hybrid + BLIP-ITM, CLIP-L + chunk mô tả VLM | test | 175 | 0.326 | 0.646 | 0.697 | 0.462 | 0.129 | 11495.659 |
| t10_hybrid_vlm_pen_clip_l_blip | T10.2+T10.3: hybrid + BLIP-ITM, CLIP-L + chunk VLM phạt 0,06 | test | 175 | 0.371 | 0.669 | 0.731 | 0.499 | 0.134 | 13030.503 |
| t10_text_vlm | T10.3: text-only + chunk mô tả VLM (so với t1_text_only) | test | 175 | 0.274 | 0.480 | 0.554 | 0.373 | 0.096 | 926.438 |
| t10_text_vlm_pen | T10.3: text-only + chunk VLM, phạt 0,06 | test | 175 | 0.343 | 0.531 | 0.617 | 0.432 | 0.106 | 1380.755 |
| t1_clip_blip_30_70 | T1: CLIP + BLIP-ITM rerank, w_clip=0.3, w_blip=0.7 | test | 175 | 0.160 | 0.286 | 0.337 | 0.221 | 0.057 | 13929.183 |
| t1_clip_blip_50_50 | T1: CLIP + BLIP-ITM rerank, w_clip=0.5, w_blip=0.5 | test | 175 | 0.131 | 0.286 | 0.343 | 0.204 | 0.057 | 13860.406 |
| t1_clip_blip_70_30 | T1: CLIP + BLIP-ITM rerank, w_clip=0.7, w_blip=0.3 | test | 175 | 0.114 | 0.269 | 0.331 | 0.186 | 0.054 | 12731.364 |
| t1_clip_t0_en | T1: CLIP-only, template T0, truy vấn EN | test | 175 | 0.103 | 0.257 | 0.320 | 0.179 | 0.051 | 958.572 |
| t1_clip_t0_vi | T1: CLIP-only, template T0, truy vấn VI | test | 175 | 0.131 | 0.240 | 0.297 | 0.183 | 0.048 | 7533.226 |
| t1_clip_t1_en | T1: CLIP-only, template T1, truy vấn EN | test | 175 | 0.086 | 0.269 | 0.320 | 0.162 | 0.054 | 872.079 |
| t1_clip_t1_vi | T1: CLIP-only, template T1, truy vấn VI | test | 175 | 0.091 | 0.211 | 0.286 | 0.157 | 0.042 | 882.459 |
| t1_clip_t2_en | T1: CLIP-only, template T2, truy vấn EN | test | 175 | 0.097 | 0.246 | 0.326 | 0.168 | 0.049 | 860.019 |
| t1_clip_t2_vi | T1: CLIP-only, template T2, truy vấn VI | test | 175 | 0.097 | 0.206 | 0.269 | 0.160 | 0.041 | 871.908 |
| t1_hybrid_blip | T1: hybrid minmax + BLIP-ITM rerank | test | 175 | 0.309 | 0.571 | 0.640 | 0.427 | 0.114 | 15177.973 |
| t1_hybrid_minmax | T1: hybrid CLIP + BGE-M3, hợp nhất minmax | test | 175 | 0.314 | 0.560 | 0.611 | 0.422 | 0.112 | 1173.237 |
| t1_hybrid_rrf | T1: hybrid CLIP + BGE-M3, hợp nhất RRF | test | 175 | 0.223 | 0.406 | 0.531 | 0.319 | 0.081 | 1040.125 |
| t1_text_only | T1: chỉ nhánh BGE-M3 (text-only) | test | 175 | 0.337 | 0.503 | 0.554 | 0.415 | 0.101 | 875.658 |
| t9_clip_multi | T9.1: CLIP-only, CLIP đa ngôn ngữ, truy vấn VI | test | 175 | 0.080 | 0.166 | 0.223 | 0.127 | 0.033 | 973.500 |
| t9_hybrid_ce_blip | T9.3: hybrid + cross-encoder chunk + BLIP-ITM | test | 175 | 0.291 | 0.554 | 0.634 | 0.413 | 0.111 | 20474.695 |
| t9_hybrid_multi_blip | T9.1: hybrid + BLIP-ITM, CLIP đa ngôn ngữ | test | 175 | 0.337 | 0.566 | 0.629 | 0.438 | 0.113 | 12817.483 |
| t9_text_ce | T9.3: text-only + cross-encoder chunk | test | 175 | 0.309 | 0.463 | 0.520 | 0.385 | 0.093 | 11200.481 |
