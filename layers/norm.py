"""RMSNorm, and RMSNormFn: the same norm with a hand-written backward."""
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.dim = dim
        self.eps = eps
        self.g = nn.Parameter(torch.ones(dim))
    def forward(self, x):# x [ B, T , D]
        x_squared = torch.square(x)
        rms = torch.sum(x_squared, axis=-1) / self.dim
        rms = self.eps + rms
        rms = torch.sqrt(rms).unsqueeze(-1)

        return (x / rms) * self.g


class RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g):          # x [B,T,D], g [D]
        eps = 1e-6
        x_squared = torch.square(x)
        rms_mean = torch.sum(x_squared, axis=-1, keepdim=True) / x.shape[-1]
        rms_with_eps = rms_mean + eps
        rms_sqrt = torch.sqrt(rms_with_eps)
        ctx.save_for_backward(x, g, rms_sqrt)
        n = x / rms_sqrt
        res = n * g
        return res

                               # break it into small named steps, like Karpathy's forward
        ctx.save_for_backward(...)
        return y                     # [B,T,D]

    @staticmethod
    def backward(ctx, dy): # y shaped [B, T, D]. x:[B, T, D], g : [D] , rms_sqrt : [B, T, 1]
        x, g, rms_sqrt = ctx.saved_tensors
        n = x / rms_sqrt # n:[B,T,D]
        dn = dy * g # Broadcasting
        dg = (n * dy).sum(dim=(0, 1))
        dx = dn / rms_sqrt
        drms_sqrt = (dn * x * (-1 / rms_sqrt**2)).sum(axis=-1, keepdim=True)# [B, T, 1]
        drms_with_eps = drms_sqrt / (2 * rms_sqrt)
        drms_mean = drms_with_eps
        dx_squared = (drms_mean * torch.ones_like(x)) / x.shape[-1] # [B, T, D] = [B, T, 1]
        dx += dx_squared * 2 * x

        return dx, dg                # one grad per forward input, same shape as that input
