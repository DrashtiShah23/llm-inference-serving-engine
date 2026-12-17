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


class Engine:
    """Call add() for each request, then step() until it returns no work, or run().

    Every step the scheduler:
      1. gives each running request the blocks its next tokens need, preempting the newest request when
         the pool is empty,
      2. admits waiting requests while blocks, batch slots, and the token budget allow,
      3. runs the model: one batch for prompt chunks and one for single token decoding. Mixing them would
         pad every decoding row to the length of the longest prompt chunk.
    A preempted request gives up its blocks and later recomputes them, starting from any prefix that is
    still cached. Greedy decoding makes the recomputed output identical.
    """

    def __init__(self, model, num_blocks=256, block_size=16, max_batch=16, max_tokens_per_step=256,
                 prefix_cache=True, quantize=False, attention="torch",
                 clock=time.perf_counter):
        """attention="kernel" decodes with the paged CUDA kernel from the gpu-attention-kernel repository.

        It reads keys and values straight from the cache pages. The default copies them into one tensor
        per request first, at every layer of every step.
        """
        if attention not in ("torch", "kernel"):
            raise ValueError(f"unknown attention backend {attention!r}")
        if attention == "kernel" and quantize:
            raise ValueError("the attention kernel does not read INT8 pages")
        self.attention = None
        if attention == "kernel":
            from attnkernel.op import attention as kernel

            self.attention = kernel
        self.model, self.block_size = model, block_size
        self.max_batch, self.max_tokens = max_batch, max_tokens_per_step
        self.num_blocks, self.prefix_cache = num_blocks, prefix_cache
        self.blocks = BlockManager(num_blocks, block_size)
        weights = next(model.parameters())
        self.device = weights.device
        self.cache = PagedKVCache(model.c, num_blocks, block_size, weights.dtype, weights.device, quantize)
        self.waiting, self.running, self.finished = deque(), [], {}
        self.ids = itertools.count()
        self.clock, self.metrics = clock, Metrics(num_blocks)
        self.stats = {"steps": 0, "prompt_tokens_run": 0, "prompt_tokens_reused": 0, "preemptions": 0, "peak_blocks": 0}

    def add(self, prompt, max_new, eos=None):
        need = -(-(len(prompt) + max_new) // self.block_size)
        if not prompt or max_new < 1 or need > self.num_blocks:
            raise ValueError("request is empty or can never fit in the cache")
        r = Request(next(self.ids), list(prompt), max_new, eos)
        self.waiting.append(r)
        self.metrics.requests[r.id] = Timeline(self.clock())
        return r.id

    def run(self):
        while self.waiting or self.running:
            self.step()
        return {i: r.output for i, r in self.finished.items()}

    # Scheduling

    def _grow(self, r, upto):
        """Give r enough blocks for `upto` tokens. All or nothing."""
        need = -(-upto // self.block_size) - len(r.blocks)
        if need > self.blocks.num_free:
            return False
        r.blocks += [self.blocks.allocate() for _ in range(need)]
        return True

    def _free(self, r):
        for b in reversed(r.blocks):  # the tail goes first, so shared prefixes survive longest
            self.blocks.release(b)
        r.blocks, r.cached, r.sealed, r.last_hash = [], 0, 0, 0

    def _preempt(self, r):
        self._free(r)
        self.running.remove(r)
        self.waiting.appendleft(r)
        self.stats["preemptions"] += 1
        self.metrics.requests[r.id].preemptions += 1

    def _schedule(self):
        plan, budget = [], self.max_tokens
        for r in list(self.running):
            if r not in self.running:
                continue  # preempted while making room for an older request
            n = min(len(r.tokens) - r.cached, budget)
            if n == 0:
                continue
            while not self._grow(r, r.cached + n):
                victim = self.running[-1]
                self._preempt(victim)
                if victim is r:
                    break
            if r in self.running:
                plan.append((r, n))
                budget -= n
        while self.waiting and len(self.running) < self.max_batch and budget > 0:
            r = self.waiting[0]
            if self.prefix_cache and not r.blocks:
                r.blocks = self.blocks.match_prefix(r.tokens)
                r.cached = len(r.blocks) * self.block_size
            n = min(len(r.tokens) - r.cached, budget)
            # Keep one spare block per running request, so admission does not cause a preemption at once.
            need = -(-(r.cached + n) // self.block_size) - len(r.blocks)
            if need + len(self.running) > self.blocks.num_free and self.running or not self._grow(r, r.cached + n):
                self._free(r)
                break
            self.waiting.popleft()
            self.running.append(r)
            self.stats["prompt_tokens_reused"] += r.cached
            plan.append((r, n))
            budget -= n
            self._reseal(r)
        return plan

    def _reseal(self, r):
        """Recover the hash chain of the blocks that came from the prefix cache."""
        while (r.sealed + 1) * self.block_size <= r.cached:
            self._seal_next(r)

    def _seal_next(self, r):
        start = r.sealed * self.block_size
        r.last_hash = self.blocks.seal(r.blocks[r.sealed], r.last_hash, r.tokens[start:start + self.block_size])
        r.sealed += 1

    # Execution

    @torch.inference_mode()
    def step(self):
        start, preempted = self.clock(), self.stats["preemptions"]
        plan = self._schedule()
        if not plan:
            return False
        used = self.num_blocks - self.blocks.num_free
        prompt = sum(n for _, n in plan if n > 1)
        self.stats["steps"] += 1
        self.stats["peak_blocks"] = max(self.stats["peak_blocks"], used)
        for batch in ([p for p in plan if p[1] > 1], [p for p in plan if p[1] == 1]):
            if batch:
                self._forward(batch)
        self.metrics.steps.append(Step(start, self.clock() - start, prompt, sum(n == 1 for _, n in plan), len(plan),
                                       len(self.waiting), used, self.stats["preemptions"] - preempted))
        return True

    def _forward(self, plan):
        bs, device = self.block_size, self.device
        cached, counts = (torch.tensor(x) for x in zip(*[(r.cached, n) for r, n in plan]))
        new, total = int(counts.max()), int((cached + counts).max())
        valid = torch.arange(new) < counts[:, None]
        tokens = torch.zeros(len(plan), new, dtype=torch.long)
        tokens[valid] = torch.tensor([t for r, n in plan for t in r.tokens[r.cached:r.cached + n]])
        # Padding rows get position 0, so they attend to one key and softmax stays finite.
        positions = (cached[:, None] + torch.arange(new)) * valid
        pages = torch.nn.utils.rnn.pad_sequence([torch.tensor(r.blocks) for r, _ in plan], batch_first=True)
        tokens, positions, pages, valid = (t.to(device) for t in (tokens, positions, pages, valid))

        slots = (pages[:, :, None] * bs + torch.arange(bs, device=device)).flatten(1)[:, :total]
        mask = (torch.arange(total, device=device) <= positions[:, :, None])[:, None]
        target = slots.gather(1, positions)[valid]

        decoding = self.attention is not None and new == 1
        if decoding:
            k_len, table = (cached + 1).to(device, torch.int32), pages.int()

        def attend(layer, q, k, v):
            self.cache.write(layer, target, k.transpose(1, 2)[valid], v.transpose(1, 2)[valid])
            if decoding:  # one query per request: run on the pages themselves
                return self.attention(q, self.cache.k[layer], self.cache.v[layer], k_len, table)
            return grouped_attention(q, *self.cache.read(layer, slots), mask)

        hidden = self.model(tokens, positions, attend)
        last = hidden[torch.arange(len(plan), device=device), counts.to(device) - 1]
        choice = self.model.logits(last).argmax(-1).tolist()

        now = self.clock()
        for (r, n), token in zip(plan, choice):
            if r.cached < len(r.prompt):
                self.stats["prompt_tokens_run"] += min(n, len(r.prompt) - r.cached)
            r.cached += n
            if self.prefix_cache:
                self._reseal(r)
            if r.cached == len(r.tokens):  # the whole sequence has been read, so this is a new token
                r.output.append(token)
                self.metrics.requests[r.id].tokens.append(now)
                if r.done:
                    self._free(r)
                    self.running.remove(r)
                    self.finished[r.id] = r
