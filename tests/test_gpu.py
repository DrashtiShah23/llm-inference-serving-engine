import pytest
import torch

from servingengine.engine import Engine
from servingengine.model import Config, Model
from test_engine import workload

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def serve(device, dtype, **kw):
    torch.manual_seed(0)
    model = Model(Config(dim=64, layers=2, heads=4, kv_heads=2, hidden=128, vocab=97)).eval().to(device, dtype)
    engine = Engine(model, num_blocks=64, block_size=8, max_batch=4, **kw)
    ids = [engine.add(p, m) for p, m in workload(8, 0)]
    out = engine.run()
    assert engine.cache.k.device.type == device and engine.blocks.num_free == 64
    return [out[i] for i in ids]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
@pytest.mark.parametrize("quantize", [False, True])
def test_other_precisions_run(dtype, quantize):
    assert all(serve("cpu", dtype, quantize=quantize))


@needs_gpu
def test_gpu_matches_cpu():
    assert serve("cuda", torch.float64) == serve("cpu", torch.float64)
