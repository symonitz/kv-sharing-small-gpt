# Sharing keys and values across layers in a small GPT

Code and logs for the post ["I bet sharing keys and values across layers would hurt my small GPT. It didn't"](https://orsymonitz.com/blog/sharing-keys-and-values-across-layers/).

DeepSeek-V4.1 lets most of its layers borrow the long-range keys and values that another layer built. This repo
tries the simplest version of that idea on a 6-layer GPT, on a MacBook. A borrowing layer reads an earlier layer's
keys and values and keeps only its own query. There is no indexer and no local window.

## Results

6 layers, 384 wide, 6 heads, about 30M parameters, trained on 20M tokens of FineWeb (1,220 steps).
Validation loss is measured on the same 999,424 tokens in every run.

| Run | Command | Layers that build K, V | Cache per token | Parameters | Val loss | Gap to run 1 |
|---|---|---|---|---|---|---|
| 1. No sharing | `kv_off seed=2` | 6 of 6 | 4,608 | 29,938,560 | 5.4863 | |
| 2. No sharing, other seed | `kv_off seed=1337` | 6 of 6 | 4,608 | 29,938,560 | 5.4595 | -0.0268 |
| 3. Layers 4-6 borrow from layer 3 | `kv_on seed=2` | 3 of 6 | 2,304 | 29,053,824 | 5.4901 | +0.0038 |
| 4. Layers 2-6 borrow from layer 1 | `kv_on0 seed=2` | 1 of 6 | 768 | 28,464,000 | 5.4655 | -0.0208 |
| 5. No attention at all | `no_attn seed=2` | 0 of 6 | 0 | 26,397,312 | 6.1862 | +0.6999 |

Run 2 is the noise between two identical runs. Runs 3 and 4 are inside it. Run 5 is about 26 times outside it.

This is a small model trained briefly, with one seed for each sharing setup. Read it as intuition, not as proof.
The post lists the limits.

## Run it

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

The data is two files of GPT-2 tokens from FineWeb, 200 MB each: the first validation shard and the first
training shard. They come from the dataset that modded-nanogpt uses:

    python -c "from huggingface_hub import hf_hub_download as get; [get(repo_id='kjj0/fineweb10B-gpt2', filename=f, repo_type='dataset', local_dir='data/fineweb10B') for f in ('fineweb_val_000000.bin', 'fineweb_train_000001.bin')]"

Then, from this folder:

    python train_gpt2.py kv_off smoke        # a few minutes: 30 steps, to see that everything runs
    python train_gpt2.py kv_off seed=2       # run 1
    python train_gpt2.py kv_off seed=1337    # run 2
    python train_gpt2.py kv_on seed=2        # run 3
    python train_gpt2.py kv_on0 seed=2       # run 4
    python train_gpt2.py no_attn seed=2      # run 5

Each full run took between one and two hours on my MacBook (MPS). A run prints its settings, the validation loss
every 250 steps, and a text sample at the end, and saves a checkpoint.

## Where the switch is

- `config.py`: `index_reuse` and `without_attn` in `ModelConfig`, and the four setups in `RUNS`.
- `model.py`: `GPT.forward` hands the keys and values of one block to the blocks after it.
- `layers/attention.py`: a borrowing layer has no `wk` and `wv` of its own. It still has its own `wq` and `wo`.

## Training details

- AdamW, peak learning rate 6e-4, weight decay 0.1 on the matrices, betas (0.9, 0.95), gradient clipping at 1.0.
- 16 sequences of 1,024 tokens per optimizer step, as 4 micro-batches of 4.
- Learning rate: linear warmup over the first 8% of the steps, constant until 80%, then multiplied by 0.316 at 80%
  and again at 90% (`training.py`). The cosine function and the `warmup` and `min_lr` settings are not used.
- The model uses RMSNorm, a SwiGLU MLP and RoPE. In the code this is the `week2=True` mode; the name comes from my
  study plan.

## The logs

`logs/` holds the output of the five runs as they ran, the prediction I wrote before the first comparison
(`prediction.md`), and the summary (`results.md`).

- `no_attn_2.log` is missing its first line and `kv_on_2.log` its first two, because I pasted them from the terminal.
  Those lines only hold the settings, which are in `results.md`.
- `kv_on0_2.log` says `run kv_on_2` in its first line. For that run I changed `index_reuse` of `kv_on` to 0 in the
  config. Here it has its own name, `kv_on0`.
- The logs name the data folder `modded-nanogpt/data/fineweb10B`. It is the same data as `data/fineweb10B` here.

## Where this code comes from

I cut this out of a larger study project. The model and layer files are unchanged. From the training script and
the config I removed what these runs do not use: a Mixture-of-Experts option, a reference model, and the other runs.
The model follows Andrej Karpathy's GPT lessons (nanoGPT, build-nanogpt), and the data shards are the ones
modded-nanogpt uses.

## License

MIT, see `LICENSE`.
