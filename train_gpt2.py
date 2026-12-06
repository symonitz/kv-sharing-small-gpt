"""Train a small GPT on FineWeb, with a switch for sharing keys and values across layers.

Run from this folder. RUN picks the model; every setting lives in config.py:
    kv_off     no sharing: every layer builds its own keys and values
    kv_on      layers 4-6 reuse the keys and values of layer 3
    kv_on0     layers 2-6 reuse the keys and values of layer 1
    no_attn    no attention at all: each block is only its MLP

    python train_gpt2.py RUN seed=2     # train, save ckpt_RUN_2.pt at the end, print a sample from it
    python train_gpt2.py RUN smoke      # 30 steps and a 2-batch eval: the whole script in a few minutes
    python train_gpt2.py RUN overfit    # sanity check: memorize 4 sequences, loss should fall below 0.5
    python train_gpt2.py RUN sample     # no training: load the checkpoint and print a sample
"""
import math
import sys
import time
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from tiktoken import get_encoding
from config import RUNS, TRAIN, RunConfig
from fineweb import Fineweb
from model import GPT
from training import lr_at
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'
cuda = device == 'cuda'

# ---------- settings: from config.py ----------
RUN = next((a for a in sys.argv[1:] if a in RUNS), None)
if RUN is None:                                   # no silent fallback: a mistyped run name must not start another run
    sys.exit(f'name a run: python train_gpt2.py <run>, one of: {", ".join(RUNS)}')
run_cfg = RUNS[RUN]
SEED = next((int(a.split('=', 1)[1]) for a in sys.argv[1:] if a.startswith('seed=')), TRAIN.seed)   # seed=2 on the command line, else TRAIN.seed
LR_ARG = next((float(a.split('=', 1)[1]) for a in sys.argv[1:] if a.startswith('lr=')), None)       # lr=3e-4 for the pilot, else TRAIN.lr
TOKENS_ARG = next((int(float(a.split('=', 1)[1])) for a in sys.argv[1:] if a.startswith('tokens=')), None)   # tokens=200e6 for the pilot
SMOKE = 'smoke' in sys.argv[1:]                   # 30 steps and a 2-batch eval: runs the whole script and prices a step
NAME = RUN + f'_{SEED}' + (f'_lr{LR_ARG:g}' if LR_ARG is not None else '') + (f'_{TOKENS_ARG // 1_000_000}M' if TOKENS_ARG is not None else '') + ('_smoke' if SMOKE else '')
CKPT = f'ckpt_{NAME}.pt'

VOCAB, T =  TRAIN.vocab, TRAIN.seq_len
DATA = run_cfg.data if run_cfg.data is not None else TRAIN.data       # this run's data, else the shared default
GPT2_TOKEN_VOCAB = 50257
# the ids the tokenizer can decode
B = TRAIN.batch_cuda if cuda else TRAIN.batch_mac
tokens_for_eval = TRAIN.eval_tokens_cuda if cuda else TRAIN.eval_tokens_mac
EVAL_BATCH = tokens_for_eval // (B * T)


# sequences per micro-batch
TOKENS_PER_STEP = (TRAIN.step_seqs_cuda if cuda else TRAIN.step_seqs_mac) * T     # tokens per optimizer step
assert TOKENS_PER_STEP % (B * T) == 0
GRAD_ACCUM_STEPS = TOKENS_PER_STEP // (B * T)     # micro-batches per optimizer step: 8 on the H100, 4 on the Mac
MAX_STEPS = (TOKENS_ARG if TOKENS_ARG is not None else run_cfg.total_tokens) // TOKENS_PER_STEP                               # an int: range() needs one
LR, MIN_LR, WARMUP = (LR_ARG if LR_ARG is not None else TRAIN.lr), TRAIN.min_lr, TRAIN.warmup
WEIGHT_DECAY, BETAS, GRAD_CLIP = TRAIN.weight_decay, TRAIN.betas, TRAIN.grad_clip
EVAL_EVERY, LOG_EVERY = TRAIN.eval_every, TRAIN.log_every
if SMOKE:                                         # start, train, eval, save: everything a long run does, in minutes
    MAX_STEPS = min(MAX_STEPS, 30)
    EVAL_BATCH, EVAL_EVERY = min(EVAL_BATCH, 2), MAX_STEPS   # evals only at step 0 and the end: step 20's ms/step is clean

# ---------- setup ----------
torch.manual_seed(SEED)
enc = get_encoding('gpt2')
train_loader = Fineweb(f'{DATA}/fineweb_train_*.bin', B, T)
val_loader = Fineweb(f'{DATA}/fineweb_val_*.bin', B, T)


def build_model(m):
    return GPT(n_layer=m.n_layer, n_heads=m.n_heads, vocab=VOCAB, dim=m.dim, hidden=m.hidden, week2=m.week2, index_reuse=m.index_reuse,
               moe=None, without_attn=m.without_attn)


raw_model = build_model(run_cfg.model).to(device)
# raw_model: for state_dict and generate()
model = torch.compile(raw_model) if cuda else raw_model
amp = torch.autocast('cuda', dtype=torch.bfloat16) if cuda else nullcontext()


# weight decay on matrices only (embeddings and Linear weights), not on norm gains or biases
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW(
    [{'params': decay, 'weight_decay': WEIGHT_DECAY},
     {'params': no_decay, 'weight_decay': 0.0}],
    lr=LR, betas=BETAS)

print(f'run {NAME} | device {device} | params {sum(p.numel() for p in model.parameters()):,} '
      f'| {MAX_STEPS} steps of {GRAD_ACCUM_STEPS} micro-batches of {B}x{T}')
print(f'data {DATA} | seed {torch.initial_seed()} | peak lr {LR:g} | eval {EVAL_BATCH} batches = {EVAL_BATCH * B * T:,} tokens '
      f'| ckpt {CKPT}')                     # what this run really reads, seeds and writes: check before a long run
#

def cosine_lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, MAX_STEPS - WARMUP)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def forward_out(m, x):
    """-> (logits, aux). aux is always 0 here: these runs have no auxiliary loss."""
    return m(x), 0.0


def logits_of(m, x):
    return forward_out(m, x)[0]                          # eval, generate, overfit: cross-entropy only, never aux


def loss_fn(logits, y):
    return F.cross_entropy(logits.view(-1, VOCAB), y.view(-1))


@torch.no_grad()
def estimate_loss():
    model.eval()
    val_loader.reset()
    # the same val tokens at every eval
    total = 0.0
    for _ in range(EVAL_BATCH):
        x, y = val_loader.next_batch()
        with amp:
            total += loss_fn(logits_of(model, x.to(device)), y.to(device)).item()
    model.train()
    return total / EVAL_BATCH


def train_step(step):
    """One optimizer step over GRAD_ACCUM_STEPS micro-batches. Returns the step's mean (ce, aux), as tensors."""
    for group in optimizer.param_groups:
        group['lr'] = lr_at(step, MAX_STEPS, LR)
    step_loss = torch.zeros((), device=device)
    step_aux = torch.zeros((), device=device)
    for _ in range(GRAD_ACCUM_STEPS):
        x, y = train_loader.next_batch()
        with amp:
            logits, aux = forward_out(model, x.to(device))
            ce = loss_fn(logits, y.to(device))
        loss = (ce + aux) / GRAD_ACCUM_STEPS              # aux trains the routers; ce and aux are logged apart
        loss.backward()
        step_loss += ce.detach() / GRAD_ACCUM_STEPS      # no .item() in here: it would make the CPU wait for the GPU
        if torch.is_tensor(aux):                         # the dense runs return a plain 0.0: nothing to add, no copy to the GPU
            step_aux += aux.detach() / GRAD_ACCUM_STEPS
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return step_loss, step_aux


def log_val(step, t_start):
    print(f'step {step:5d} | val {estimate_loss():.4f} | lr {lr_at(step, MAX_STEPS, LR):.2e} | {time.time() - t_start:.0f}s')


def train():
    t_start = t_last = time.time()
    for step in range(MAX_STEPS):
        if step % EVAL_EVERY == 0:
            log_val(step, t_start)
        loss, aux = train_step(step)
        if step % LOG_EVERY == 0 and step > 0:
            ms = (time.time() - t_last) / LOG_EVERY * 1000      # .item() below waits for the GPU
            print(f'step {step:5d} | loss {loss.item():.4f} | {ms:.0f} ms/step')
            t_last = time.time()
    log_val(MAX_STEPS, t_start)                          # final val, after the last step
    torch.save(raw_model.state_dict(), CKPT)
    print(f'saved {CKPT}')


@torch.no_grad()
def generate(n_tokens=500, temperature=1.0):
    model.eval()
    idx = torch.tensor([enc.encode('\n')], dtype=torch.long, device=device)      # [1, 1]
    for _ in range(n_tokens):
        logits = logits_of(raw_model, idx[:, -T:])[:, -1, :GPT2_TOKEN_VOCAB] / temperature   # last position only
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
    model.train()
    return enc.decode(idx[0].tolist())


def overfit(steps=300):
    x, y = train_loader.next_batch()
    x, y = x[:4].to(device), y[:4].to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps + 1):
        loss = loss_fn(logits_of(model, x), y)
        if step % 25 == 0:
            print(f'step {step:4d} | loss {loss.item():.4f}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


if __name__ == '__main__':
    if 'overfit' in sys.argv[1:]:
        overfit()
    elif 'sample' in sys.argv[1:]:                       # no training, just generate
        missing, unexpected = raw_model.load_state_dict(torch.load(CKPT, map_location=device), strict=False)
        assert not missing and not unexpected, f'checkpoint mismatch: missing {missing}, unexpected {unexpected}'
        print(generate())
    else:
        train()
        print(generate())                                # the model in memory is the final, saved one
