"""How latency, throughput, and cache pressure change with concurrency and prompt length.

A fixed number of clients each send a request, wait for the answer, and send the next one. The cache has a
fixed size, so long prompts and many clients compete for it. Writes one CSV row per setting, and the step
records of the busiest setting.

    python bench/load.py                       random weights, small model
    python bench/load.py --model path/to/llama --device cuda --dtype float16
"""
import argparse
import csv
import itertools
import random
from pathlib import Path

import torch

from servingengine.engine import Engine
from servingengine.load import load
from servingengine.model import Config, Model


def serve(model, clients, prompt_len, requests, max_new, **kw):
    rng = random.Random(0)
    engine = Engine(model, max_batch=clients, prefix_cache=False, **kw)
    todo = [[rng.randrange(model.c.vocab) for _ in range(prompt_len)] for _ in range(requests)]
    lengths = [max(1, min(2 * max_new, round(rng.expovariate(1 / max_new)))) for _ in range(requests)]
    queue, sent = list(zip(todo, lengths)), 0
    while sent < requests or engine.waiting or engine.running:
        while sent < requests and sent - len(engine.finished) < clients:
            engine.add(*queue[sent])
            sent += 1
        engine.step()
    return engine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--prompts", type=int, nargs="+", default=[32, 128, 384])
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=256)
    ap.add_argument("--attention", default="torch")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    torch.manual_seed(0)
    dtype = getattr(torch, a.dtype)
    model = load(a.model, dtype, a.device) if a.model else Model(Config()).eval().to(a.device, dtype)
    serve(model, 4, 32, 4, 8)  # warm up
    a.out.mkdir(parents=True, exist_ok=True)
    table = []
    print(f"{'prompt':>6}{'clients':>9}{'tok/s':>8}{'TTFT p50':>10}{'p99 ms':>9}{'ITL p50':>9}{'p99 ms':>9}{'cache mean':>12}{'peak':>6}{'preempted':>11}")
    for prompt_len, clients in itertools.product(a.prompts, a.clients):
        engine = serve(model, clients, prompt_len, a.requests, a.max_new, num_blocks=a.blocks, attention=a.attention)
        s = engine.metrics.summary()
        table.append({"prompt": prompt_len, "clients": clients, **s})
        print(f"{prompt_len:>6}{clients:>9}{s['tokens_per_second']:>8.0f}{s['ttft_p50'] * 1e3:>10.1f}{s['ttft_p99'] * 1e3:>9.1f}"
              f"{s['itl_p50'] * 1e3:>9.1f}{s['itl_p99'] * 1e3:>9.1f}{s['mean_cache_use']:>12.0%}{s['peak_cache_use']:>6.0%}{s['preemptions']:>11}")
    for name, rows in (("sweep.csv", table), ("steps.csv", engine.metrics.rows())):
        with open(a.out / name, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
