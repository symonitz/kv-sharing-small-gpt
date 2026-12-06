"""GPT and its Block, put together from layers/. The MoE comes from moe.py, passed in as a template."""
import torch
import torch.nn as nn
import math
from copy import deepcopy

from layers import MLP, Attention, RMSNorm, SwiGLU


class Block(nn.Module):
    def __init__(self, dim, n_heads, hidden, week2=True, moe=None,reuse=False, without_attn=False):
        super().__init__()
        self.without_attn = without_attn
        self.attn = Attention(dim, n_heads, week2=week2, reuse=reuse) if not self.without_attn else None
        if not self.without_attn:
            self.norm1 = RMSNorm(dim, eps=1e-6) if week2 else nn.LayerNorm(dim, eps=1e-5)
        self.norm2 = RMSNorm(dim, eps=1e-6) if week2 else nn.LayerNorm(dim, eps=1e-5)
        self.reuse = reuse
        if moe is not None:
            self.moe = moe
            self.mlp = None
        else:
            self.moe = None
            self.mlp = SwiGLU(dim, hidden) if week2 else MLP(dim)

    def forward(self, x, K=None, V=None):
        aux = 0

        if self.without_attn:
            return  x + self.mlp(self.norm2(x)), aux
        if self.reuse:

            h = x + self.attn(self.norm1(x), K, V)
        else:
            h = x + self.attn(self.norm1(x))
        if self.moe is not None:
            moe_out, aux =  self.moe(self.norm2(h))
            out = h + moe_out
        else:
            out = h + self.mlp(self.norm2(h))
        return out, aux


class GPT(nn.Module):
    def __init__(self, vocab=65, dim=384, n_layer=6, n_heads=6, hidden=1024,
                 week2=True, moe=None, index_reuse=None, without_attn=False):
        super().__init__()
        self.reuse = index_reuse is not None
        if index_reuse is None:
            index_reuse = n_layer
        def init_weights(m):
            if type(m) == nn.Linear or type(m) == nn.Embedding:
                nn.init.normal_(m.weight, mean=0, std=0.02)
                if not week2:
                    if type(m) != nn.Embedding and  m.bias is not None:
                        nn.init.constant_(m.bias, 0)
        self.embed = nn.Embedding(vocab, dim)
        self.drop1 = nn.Dropout(p=0.2)
        self.week2 = week2
        self.index_reuse = index_reuse
        self.with_moe = True if moe is not None else False
        self.blocks = nn.ModuleList([Block(dim, n_heads, hidden, week2=week2, moe=deepcopy(moe), reuse=self.index_reuse < i, without_attn=without_attn) for i in range(n_layer)])
        self.norm = RMSNorm(dim, eps=1e-6) if week2 else nn.LayerNorm(dim, eps=1e-5)
        self.head  = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.embed.weight
        self.without_attn = without_attn

        if not week2:
            self.position_emb = nn.Embedding(1024, dim)
        self.apply(init_weights)


        for block in self.blocks:
            if not self.without_attn:
                nn.init.normal_(block.attn.wo.weight, mean=0, std=0.02 / math.sqrt(2 * n_layer))
            if moe is None:
                nn.init.normal_(block.mlp.down.weight, mean=0, std=0.02 / math.sqrt(2 * n_layer))
            else:
                if block.moe.n_shared > 0:
                    nn.init.normal_(block.moe.shared.down.weight, mean=0, std=0.02 / math.sqrt(2 * n_layer))
                for glu in block.moe.routed.experts:
                    nn.init.normal_(glu.down.weight, mean=0, std=0.02 / math.sqrt(2 * n_layer))

        # embed, blocks (nn.ModuleList), norm, head; tie: head.weight is embed.weight
        # init: N(0, 0.02) for every Linear and Embedding weight,
        #       then attn wo and mlp down get N(0, 0.02 / sqrt(2 * n_layer))


    def forward(self, idx):       # -> logits, loss (loss is None without targets)
        embedding = self.embed(idx)
        if not self.week2:
            embedding = embedding + self.position_emb(torch.arange(idx.shape[1], device=idx.device))  # [T, dim], broadcast over B (GPT-2 mode only)


        # embedding = self.drop1(embedding)
        loss = 0
        if self.reuse and not self.without_attn:
            K, V = None, None
            for i, block in enumerate(self.blocks):
                if i <= self.index_reuse:
                    embedding, aux = block(embedding)
                    K, V = block.attn.K, block.attn.V
                if i > self.index_reuse:
                    embedding, aux = block(embedding, K, V)
                loss += aux
        else:
            for block in self.blocks:
                embedding, aux = block(embedding)
                loss += aux
        norm = self.norm(embedding)
        logits = self.head(norm)
        if self.with_moe:
            return logits, loss
        else:
            return logits
