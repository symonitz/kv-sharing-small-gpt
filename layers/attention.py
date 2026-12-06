"""Causal multi-head self-attention (RoPE in week-2 mode), and AttnHeadFn: one head with a hand-written backward."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import apply_rope


class Attention(nn.Module):

    def __init__(self, dim, n_heads, device='cpu', week2=True, reuse=False):
        super().__init__()
        self.n_heads = n_heads
        self.device = device
        self.wq = nn.Linear(dim, dim, bias=False) if week2 else nn.Linear(dim, dim, bias=True)
        if not reuse:
            self.wk = nn.Linear(dim, dim, bias=False) if week2 else nn.Linear(dim, dim, bias=True)
            self.wv = nn.Linear(dim, dim, bias=False) if week2 else nn.Linear(dim, dim, bias=True)
        self.wo = nn.Linear(dim, dim, bias=False) if week2 else nn.Linear(dim, dim, bias=True)
        self.dropout1 = nn.Dropout(p=0.2)
        self.dropout2 = nn.Dropout(p=0.2)
        self.is_week2 = week2
        self.K, self.V = None, None
    def forward(self, x, K=None, V=None):

        Q = self.wq(x)
        if K is None and V is None:
            K = self.wk(x)
            V = self.wv(x)
            self.K, self.V = K, V

        head_size = int(Q.shape[2] / self.n_heads)  # Now Q V K [B, T, n_heads, D/n_heads (or head_size)]
        Q = torch.reshape(Q, (Q.shape[0], Q.shape[1], self.n_heads, head_size))
        V = torch.reshape(V, (V.shape[0], V.shape[1], self.n_heads, head_size))
        K = torch.reshape(K, (K.shape[0], K.shape[1], self.n_heads, head_size))
        if self.is_week2:
            Q = apply_rope(Q, torch.arange(Q.shape[1], device=Q.device))
            K = apply_rope(K, torch.arange(K.shape[1], device=K.device))
        K, Q, V = K.transpose(1,2), Q.transpose(1,2), V.transpose(1,2)
        O = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        # S = torch.einsum('bjnh, btnh ->bntj', K, Q)
        # mask = torch.tril(torch.ones(S.shape, device=x.device), diagonal=0)
        # S = S.masked_fill(mask == 0, -torch.inf)
        # S = S / torch.sqrt(torch.tensor(head_size))
        # A = torch.softmax(S, dim=-1)
        # A = self.dropout1(A)
        # O = torch.einsum('bntj, bjnh-> btnh', A, V)
        O = O.transpose(1,2)
        O = torch.reshape(O, (O.shape[0], O.shape[1], int(O.shape[2] * O.shape[3])))
        res = self.wo(O)
        return res
        # return self.dropout2(res)


class AttnHeadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        # q: [B, T, D], k : [B, T, D], v : [B, T, D]
        ctx.scale = q.shape[-1] ** -0.5  # forward, next to save_for_backward
        S = q @ k.transpose(-2, -1) * ctx.scale # -> S =  [B, T, D ] @ [B, D, T] -> [B, T, T]
        mask = torch.tril(torch.ones(S.shape, device=q.device), diagonal=0)
        S = S.masked_fill(mask == 0, -torch.inf) # S: [B, T, T]
        A = torch.softmax(S, dim=-1) # A : [B, T, T]
        O = A @ v # [B, T, T] @ [B, T, D] -> [B, T, D]
        ctx.save_for_backward(q, k, v, A)
        # each [B,T,hs]; causal; one head, no projections
        return O                     # [B,T,hs]

    @staticmethod
    def backward(ctx, dO):
        q, k , v, A = ctx.saved_tensors
        dA = dO @ v.transpose(-2, -1)
        dv = A.transpose(-2, -1) @ dO # [B, T, D] @ [B, T, T]
        dS = A * (dA - (A * dA).sum(dim=-1, keepdim=True)) # dS [ B, T, T]
        dq = dS @ k * q.shape[-1] ** -0.5
        dk = dS.transpose(-2, -1) @ q * q.shape[-1] ** -0.5
        return dq, dk, dv
