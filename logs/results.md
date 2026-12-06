# Results: cross-layer KV reuse (blog runs), 2026-12-04

6 layers x 384, dense, week2, plain FineWeb, 20M tokens = 1,220 steps on the Mac.
Val loss on the same 244 batches (999,424 tokens) in every run. Logs: kv_on_2.log, kv_off_2.log, kv_off_1337.log.

| Run | Sharing | Seed | Layers that build K, V | Cache per token | Parameters | Val loss, step 1220 | vs run 1 |
|---|---|---|---|---|---|---|---|
| 1 | off | 2    | 6 | 4,608 | 29,938,560 | 5.4863 | |
| 2 | on  | 2    | 3 | 2,304 | 29,053,824 | 5.4901 | +0.0038 |
| 3 | off | 1337 | 6 | 4,608 | 29,938,560 | 5.4595 | -0.0268 |

Gap (on - off, seed 2): +0.0038 nats (+0.38% perplexity).
Noise (off seed 2 vs off seed 1337): 0.0268 nats (2.7% perplexity).
Gap / noise: 0.14. The gap is about 7x smaller than the seed noise.

Val loss by step, minus run 1:

| Step | on, seed 2 | off, seed 1337 |
|---|---|---|
| 250  | -0.0206 | -0.0251 |
| 500  | -0.0103 | -0.0213 |
| 750  | -0.0055 | -0.0220 |
| 1000 | +0.0090 | -0.0182 |
| 1220 | +0.0038 | -0.0268 |

Against prediction.md: gap predicted +0.5 to +1.0 (off by more than 100x); noise predicted 0.02 to 0.05 (right).
Not measured: run time. ms/step moved with load on the Mac (2.7 to 6 s), not with the switch.

## Added 5 Dec: two more runs (same setup, seed 2)

| Run | Model | Layers that build K, V | Cache per token | Parameters | Val loss, step 1220 | vs run 1 |
|---|---|---|---|---|---|---|
| 4 | no attention (each block is only its MLP) | 0 | 0 | 26,397,312 | 6.1862 | +0.6999 |
| 5 | sharing from layer 1: layers 2-6 reuse layer 1's K, V | 1 | 768 | 28,464,000 | 5.4655 | -0.0208 |

Run 4: attention matters at this scale, by 0.70, about 26x the seed noise (0.0268), so the sharing runs measure a model that uses attention.
Run 5: five of six layers borrowing one layer's K, V (1/6 of the cache) also lands inside the seed noise.
Logs: no_attn_2.log, kv_on0_2.log. Run 5 was saved as ckpt_kv_on_2.pt, the same name as run 2, so that checkpoint now holds run 5's weights.
