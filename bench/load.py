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
