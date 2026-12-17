"""Continuous batching against static batching on the same engine, model, and requests.

Static batching admits a group, waits for every member to finish, then admits the next group. The model
has random weights: the numbers describe scheduling on this CPU, not language quality or GPU speed.
"""
import random
import statistics
import time

import torch

from servingengine.engine import Engine
from servingengine.model import Config, Model


def workload(n, seed):
    """Long tailed output lengths, as in chat traffic, after a shared 64 token system prompt."""
    rng = random.Random(seed)
    system = [rng.randrange(512) for _ in range(64)]
    return [(system + [rng.randrange(512) for _ in range(rng.randint(8, 96))], min(192, 8 + int(rng.expovariate(1 / 40))))
            for _ in range(n)]


def run(model, requests, batch, static, **kw):
    engine = Engine(model, num_blocks=512, block_size=16, max_batch=batch, **kw)
    t = time.perf_counter()
    if static:
        for i in range(0, len(requests), batch):
            for p, m in requests[i:i + batch]:
                engine.add(p, m)
            engine.run()
    else:
        for p, m in requests:
            engine.add(p, m)
        engine.run()
    seconds = time.perf_counter() - t
    return sum(m for _, m in requests) / seconds, engine


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_threads(2)
    config = Config()
    model = Model(config).eval()
    requests = workload(64, 0)
    run(model, requests[:8], 8, False)
    reps = 3
    rows = {
        "static batching": dict(static=True, prefix_cache=False),
        "continuous batching": dict(static=False, prefix_cache=False),
        "continuous + prefix reuse": dict(static=False),
        "continuous + prefix + INT8": dict(static=False, quantize=True),
    }
    print(f"{len(requests)} requests, batch 16, {sum(m for _, m in requests)} output tokens")
    print(f"{'':<28}{'tokens/s':>9}{'steps':>7}{'prompt tokens run':>19}{'pool MB':>9}{'peak blocks':>13}")
    for name, kw in rows.items():
        runs = [run(model, requests, 16, **kw) for _ in range(reps)]
        e = runs[0][1]
        print(f"{name:<28}{statistics.median(r for r, _ in runs):>9.0f}{e.stats['steps']:>7}"
              f"{e.stats['prompt_tokens_run']:>19}{e.cache.bytes() / 2**20:>9.1f}{e.stats['peak_blocks']:>13}")
    paged = run(model, requests, 16, False)[1]
    longest = max(len(p) + m for p, m in requests)
    reserved = 16 * -(-longest // 16)
    print(f"\nReserving the longest request for all 16 slots takes {reserved} blocks; paging peaked at {paged.stats['peak_blocks']}.")
