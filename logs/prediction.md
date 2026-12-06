# Prediction: cross-layer KV reuse (blog run)

Written 2026-12-04 17:52 Asia/Jerusalem, while kv_on seed 2 was in its first 100 steps.
No kv_off run had started, so no comparison had been seen.

Setup: train_gpt2.py, 6 layers x 384, 6 heads, dense, week2, plain FineWeb, 20M tokens = 1,220 steps.
Switch on: layer 3 builds K, V; layers 4-6 reuse them (index_reuse=2). 29,053,824 vs 29,938,560 parameters.
Measured: val loss after step 1,220, on the same 244 val batches (999,424 tokens) in every run.

1. Gap:   kv_on seed 2 minus kv_off seed 2          = +0.5 to +1.0 nats
2. Noise: kv_off seed 2 minus kv_off seed 1337 (abs) =  0.02 to 0.05 nats
3. Implied: the gap is 10x to 50x the noise.
