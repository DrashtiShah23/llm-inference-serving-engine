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


class Layer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.norm1, self.norm2 = nn.RMSNorm(c.dim, eps=c.eps), nn.RMSNorm(c.dim, eps=c.eps)
        self.q = nn.Linear(c.dim, c.heads * c.head_dim, bias=c.qkv_bias)
        self.kv = nn.Linear(c.dim, 2 * c.kv_heads * c.head_dim, bias=c.qkv_bias)
        self.o = nn.Linear(c.heads * c.head_dim, c.dim, bias=False)
        self.up = nn.Linear(c.dim, 2 * c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x, positions, attend):
        """`attend(q, k, v)` stores the new keys and values and returns the attention output."""
        c, (b, n, _) = self.c, x.shape
        h = self.norm1(x)
        q = rotary(self.q(h).view(b, n, c.heads, -1).transpose(1, 2), positions, c.theta)
        k, v = self.kv(h).view(b, n, 2 * c.kv_heads, -1).transpose(1, 2).chunk(2, 1)
        y = attend(q, rotary(k, positions, c.theta), v)
        x = x + self.o(y.transpose(1, 2).reshape(b, n, -1))
        gate, up = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class Model(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.dim)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.dim, eps=c.eps)
        self.head = None if c.tied else nn.Linear(c.dim, c.vocab, bias=False)

    def forward(self, tokens, positions, attend):
        x = self.embed(tokens)
        for i, layer in enumerate(self.layers):
            x = layer(x, positions, lambda q, k, v, i=i: attend(i, q, k, v))
        return self.norm(x)

    def logits(self, hidden):
        return hidden @ self.embed.weight.T if self.head is None else self.head(hidden)


@torch.inference_mode()
def generate_alone(model, prompt, max_new, eos=None):
    """Reference implementation: one request, full recomputation at every step, no cache."""
    tokens = list(prompt)
    for _ in range(max_new):
        n = len(tokens)
        mask = torch.ones(1, 1, n, n, dtype=torch.bool).tril()
        hidden = model(torch.tensor([tokens]), torch.arange(n)[None], lambda i, q, k, v: grouped_attention(q, k, v, mask))
        tokens.append(int(model.logits(hidden[0, -1]).argmax()))
        if tokens[-1] == eos:
            break
    return tokens[len(prompt):]
