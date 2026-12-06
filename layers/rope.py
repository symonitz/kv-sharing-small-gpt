"""RoPE: rotate each (a, b) pair of a head's dims by an angle that grows with the position."""
import torch


def apply_rope(x, pos):   # x: [B, T, H, dh], pos: [T] positions -> same shape as x
    dh = x.shape[-1]
    n_pairs = dh // 2
    def compute_theta(i, dh):
        return 10_000 ** (-2*i / dh)
    x_splitted = x.split(n_pairs, dim=-1)
    # [B, T, H, dh //2] [T, dh//2]
    theta = torch.tensor([compute_theta(i, dh) for i in range(n_pairs)], device=x.device).unsqueeze(0)
    angels = pos.unsqueeze(-1) * theta # [T, dh//2]
    angels_cos = torch.cos(angels).reshape(1, angels.shape[0],1,  angels.shape[1])
    angels_sin = torch.sin(angels).reshape(1, angels.shape[0],1,  angels.shape[1])
    a = x_splitted[0]
    b = x_splitted[1]

    new_a = a * angels_cos - b * angels_sin
    new_b = a * angels_sin + b * angels_cos
    return torch.cat([new_a, new_b], dim=-1)
