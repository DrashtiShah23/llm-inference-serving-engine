import itertools

import pytest
import torch

from servingengine.engine import Engine
from servingengine.metrics import Metrics, Step, Timeline, percentile
from servingengine.model import Config, Model
from test_engine import workload


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([3.0], 99) == 3.0
    assert percentile([4, 1, 3, 2], 50) == 2.5
    assert percentile(range(101), 99) == 99


def test_summary_by_hand():
    m = Metrics(num_blocks=10)
    m.requests[0] = Timeline(arrived=0.0, tokens=[2.0, 3.0, 5.0])
    m.steps = [Step(0.0, 1.0, 8, 0, 1, 2, 5, 0), Step(1.0, 3.0, 0, 1, 1, 0, 9, 1)]
    s = m.summary()
    assert s["ttft_p50"] == 2.0 and s["itl_p50"] == 1.5
    assert s["tokens_per_second"] == 3 / 4
    assert s["mean_cache_use"] == pytest.approx((5 * 1 + 9 * 3) / 4 / 10)
    assert (s["peak_cache_use"], s["peak_queue"], s["preemptions"]) == (0.9, 2, 1)


def test_engine_records_every_token_and_step():
    torch.manual_seed(0)
    model = Model(Config(dim=64, layers=2, heads=4, kv_heads=2, hidden=128, vocab=97)).eval()
    ticks = itertools.count()
    engine = Engine(model, num_blocks=26, block_size=4, max_batch=8, clock=lambda: float(next(ticks)))
    requests = workload(16, 0)
    ids = [engine.add(p, m) for p, m in requests]
    engine.run()
    m = engine.metrics
    for i, (_, new) in zip(ids, requests):
        t = m.requests[i].tokens
        assert len(t) == new and t == sorted(t) and t[0] > m.requests[i].arrived
    assert len(m.steps) == engine.stats["steps"]
    assert sum(s.preemptions for s in m.steps) == sum(t.preemptions for t in m.requests.values()) == engine.stats["preemptions"] > 0
    assert max(s.blocks_used for s in m.steps) == engine.stats["peak_blocks"] <= 26
    assert len(m.rows()) == len(m.steps)
