"""Continuous batching over a paged KV cache."""
import itertools
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from ._blocks import BlockManager
from .cache import PagedKVCache
from .metrics import Metrics, Step, Timeline
from .model import grouped_attention


@dataclass
class Request:
    id: int
    prompt: list[int]
    max_new: int
    eos: int | None = None
    output: list[int] = field(default_factory=list)
    blocks: list[int] = field(default_factory=list)
    cached: int = 0          # tokens whose keys and values are in the cache
    sealed: int = 0          # full blocks published for prefix reuse
    last_hash: int = 0

    @property
    def tokens(self):
        return self.prompt + self.output

    @property
    def done(self):
        return len(self.output) >= self.max_new or (self.eos is not None and self.output[-1:] == [self.eos])
