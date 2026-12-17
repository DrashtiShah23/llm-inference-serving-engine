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
