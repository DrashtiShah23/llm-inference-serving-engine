"""A small Llama style decoder: RMSNorm, rotary positions, grouped query attention, SwiGLU."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 512
    dim: int = 256
    layers: int = 4
    heads: int = 8
    kv_heads: int = 4
    hidden: int = 704
    theta: float = 10000.0
    eps: float = 1e-6
    qkv_bias: bool = False
    tied: bool = True       # the output layer reuses the embedding matrix

    @property
    def head_dim(self):
        return self.dim // self.heads


def rotary(x, positions, theta):
    """x: [batch, heads, len, head_dim], positions: [batch, len]."""
    half = x.shape[-1] // 2
    freq = theta ** (-torch.arange(half, dtype=torch.float32, device=x.device) / half)
    angle = positions[:, None, :, None].float() * freq
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def grouped_attention(q, k, v, mask):
    """PyTorch attention where several query heads share one key and value head."""
    repeat = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1), attn_mask=mask)
