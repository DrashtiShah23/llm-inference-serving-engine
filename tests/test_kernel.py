"""Decoding with the paged attention kernel. On a CPU the kernel runs in its host emulator."""
import pytest
import torch

from servingengine.engine import Engine
from servingengine.model import Config, Model, generate_alone
from test_engine import workload

pytest.importorskip("attnkernel")


@pytest.mark.parametrize("block_size", [8, 16])
def test_kernel_decoding_matches_reference(block_size):
    torch.manual_seed(0)
    model = Model(Config(dim=64, layers=2, heads=4, kv_heads=2, hidden=128, vocab=97)).eval()
    requests = workload(6, 0, shared=20, longest=20)
    engine = Engine(model, num_blocks=256 // block_size, block_size=block_size, max_batch=4, attention="kernel")
    ids = [engine.add(p, min(m, 12)) for p, m in requests]
    out = engine.run()
    for i, (p, m) in zip(ids, requests):
        assert out[i] == generate_alone(model, p, min(m, 12))


def test_int8_pages_are_rejected():
    with pytest.raises(ValueError):
        Engine(Model(Config()), attention="kernel", quantize=True)
