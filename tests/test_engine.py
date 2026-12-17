import random

import pytest
import torch

from servingengine.engine import Engine
from servingengine.model import Config, Model, generate_alone


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Model(Config(dim=64, layers=2, heads=4, kv_heads=2, hidden=128, vocab=97)).eval()


def workload(n, seed, shared=0, longest=60):
    rng = random.Random(seed)
    prefix = [rng.randrange(97) for _ in range(shared)]
    return [(prefix + [rng.randrange(97) for _ in range(rng.randint(1, longest))], rng.randint(1, 30)) for _ in range(n)]


def check(model, requests, **kw):
    engine = Engine(model, **kw)
    ids = [engine.add(p, m) for p, m in requests]
    out = engine.run()
    for i, (p, m) in zip(ids, requests):
        assert out[i] == generate_alone(model, p, m)
    assert engine.blocks.num_free == engine.num_blocks, "blocks leaked"
    return engine


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("block_size", [4, 16])
def test_batched_output_equals_running_alone(model, seed, block_size):
    check(model, workload(20, seed), num_blocks=1024 // block_size * 2, block_size=block_size, max_batch=8)


@pytest.mark.parametrize("seed", range(4))
def test_output_survives_preemption(model, seed):
    engine = check(model, workload(16, seed), num_blocks=26, block_size=4, max_batch=8)
    assert engine.stats["preemptions"] > 0


def test_long_prompts_are_split_across_steps(model):
    check(model, workload(6, 1, longest=90), num_blocks=256, block_size=8, max_tokens_per_step=16)


def test_shared_prefix_is_computed_once(model):
    requests = workload(12, 2, shared=48, longest=8)
    on = check(model, requests, num_blocks=256, block_size=8, max_batch=4)
    off = check(model, requests, num_blocks=256, block_size=8, max_batch=4, prefix_cache=False)
    assert on.stats["prompt_tokens_reused"] >= 8 * 48
    assert off.stats["prompt_tokens_reused"] == 0
    assert on.stats["prompt_tokens_run"] < off.stats["prompt_tokens_run"]


def test_int8_cache_does_not_depend_on_the_batch(model):
    requests = workload(12, 3)
    together = Engine(model, num_blocks=256, quantize=True, prefix_cache=False)
    ids = [together.add(p, m) for p, m in requests]
    out = together.run()
    for i, (p, m) in zip(ids, requests):
        alone = Engine(model, num_blocks=256, quantize=True, prefix_cache=False)
        one = alone.add(p, m)
        assert alone.run()[one] == out[i]


def test_int8_cache_is_smaller(model):
    full, small = Engine(model), Engine(model, quantize=True)
    assert small.cache.bytes() < 0.35 * full.cache.bytes()


def test_impossible_request_is_rejected(model):
    with pytest.raises(ValueError):
        Engine(model, num_blocks=2, block_size=4).add([1] * 8, 4)
