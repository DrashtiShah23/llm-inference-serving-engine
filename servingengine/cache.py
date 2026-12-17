"""Paged storage for keys and values, in full precision or INT8."""
import torch


class PagedKVCache:
    """Pools of pages, [layers, pages, kv_heads, page size, head_dim] for keys and for values.

    A slot is page * page_size + offset. With quantize=True each head of each token is stored as INT8
    with its own scale. The scale depends only on that token, so results do not change with the batch a
    request happens to run in.
    """

    def __init__(self, config, num_pages, page_size, dtype=torch.float32, device="cpu", quantize=False):
        self.page_size, self.quantize = page_size, quantize
        shape = (config.layers, num_pages, config.kv_heads, page_size, config.head_dim)
        self.k, self.v = (torch.zeros(shape, dtype=torch.int8 if quantize else dtype, device=device) for _ in range(2))
        if quantize:
            self.k_scale, self.v_scale = (torch.zeros((*shape[:-1], 1), dtype=dtype, device=device) for _ in range(2))

    def bytes(self):
        scales = self.k_scale.nbytes + self.v_scale.nbytes if self.quantize else 0
        return self.k.nbytes + self.v.nbytes + scales

    def write(self, layer, slots, k, v):
        """slots: [n]. k, v: [n, kv_heads, head_dim]."""
        page, offset = slots // self.page_size, slots % self.page_size
        if self.quantize:
            for x, pool, scales in ((k, self.k, self.k_scale), (v, self.v, self.v_scale)):
                scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
                scales[layer, page, :, offset] = scale
                pool[layer, page, :, offset] = (x / scale).round().to(torch.int8)
        else:
            self.k[layer, page, :, offset] = k
            self.v[layer, page, :, offset] = v

    def read(self, layer, slots):
        """slots: [batch, len]. Returns keys and values shaped [batch, kv_heads, len, head_dim]."""
        page, offset = slots // self.page_size, slots % self.page_size
        k, v = self.k[layer, page, :, offset], self.v[layer, page, :, offset]
        if self.quantize:
            k, v = k * self.k_scale[layer, page, :, offset], v * self.v_scale[layer, page, :, offset]
        return k.transpose(1, 2), v.transpose(1, 2)
