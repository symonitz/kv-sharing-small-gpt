"""Every setting of train_gpt2.py in one place. Edit here, not in the script.

train_gpt2.py takes a run name (python train_gpt2.py kv_off) and reads RUNS[name]; TRAIN holds what all runs share.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainConfig:
    data: str = 'data/fineweb10B'                     # the token shards (README.md says how to get them)
    vocab: int = 50304                  # GPT-2's 50,257 padded to a multiple of 64
    seq_len: int = 1024                 # T
    batch_cuda: int = 64                # sequences per micro-batch on the H100
    batch_mac: int = 4                  # ... and on the Mac
    step_seqs_cuda: int = 512           # sequences per optimizer step: GPT-2's 524,288 tokens on the H100
    step_seqs_mac: int = 16             # 16,384 tokens on the Mac
    lr: float = 6e-4
    min_lr: float = 6e-5                # cosine decay from lr down to min_lr
    warmup: int = 100                   # linear warmup steps
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    run_every: int = 250
    eval_tokens_cuda: int = 10_000_000
    eval_tokens_mac:int =  1_000_000
    log_every: int = 10
    seed: int = 1337
    eval_every: int = 250



@dataclass
class ModelConfig:
    n_layer: int = 12
    n_heads: int = 12
    dim: int = 768
    hidden: int = 2048
    week2: bool = False                 # RMSNorm, SwiGLU and RoPE
    index_reuse: Optional[int] = None   # None: no sharing. i: the blocks after block i reuse block i's K, V
    without_attn: Optional[bool] = False

@dataclass
class RunConfig:
    model: ModelConfig
    total_tokens: int = 1_000_000_000
    data: Optional[str] = None



TRAIN = TrainConfig()

# One model for every run: 6 layers, 384 wide, 6 heads, a SwiGLU MLP of 1024, with RMSNorm and RoPE (week2=True).
SMALL = dict(n_layer=6, n_heads=6, dim=384, hidden=1024, week2=True)
RUNS = {
    'kv_off': RunConfig(ModelConfig(**SMALL), total_tokens=20_000_000),                        # no sharing
    'kv_on': RunConfig(ModelConfig(**SMALL, index_reuse=2), total_tokens=20_000_000),          # layers 4-6 reuse layer 3's K, V
    'kv_on0': RunConfig(ModelConfig(**SMALL, index_reuse=0), total_tokens=20_000_000),         # layers 2-6 reuse layer 1's K, V
    'no_attn': RunConfig(ModelConfig(**SMALL, without_attn=True), total_tokens=20_000_000),    # each block is only its MLP
}
