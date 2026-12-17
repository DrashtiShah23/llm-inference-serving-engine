"""Checkpoints written by Hugging Face Transformers must give the same tokens in this engine."""
import json
import random

import pytest
import torch

from servingengine.engine import Engine
from servingengine.load import load
from servingengine.model import grouped_attention

transformers = pytest.importorskip("transformers")

COMMON = dict(vocab_size=199, hidden_size=96, num_hidden_layers=3, num_attention_heads=6, num_key_value_heads=2,
              intermediate_size=160, max_position_embeddings=512)
MODELS = {
    "llama": lambda: transformers.LlamaForCausalLM(transformers.LlamaConfig(**COMMON, tie_word_embeddings=False)),
    "llama_tied": lambda: transformers.LlamaForCausalLM(transformers.LlamaConfig(**COMMON, tie_word_embeddings=True)),
    "qwen2": lambda: transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**COMMON, tie_word_embeddings=True)),
}


@pytest.fixture(scope="module", params=MODELS)
def checkpoint(request, tmp_path_factory):
    torch.manual_seed(0)
    reference = MODELS[request.param]().eval()
    path = tmp_path_factory.mktemp(request.param)
    reference.save_pretrained(path)
    return reference, path


def test_logits_match(checkpoint):
    reference, path = checkpoint
    model = load(path)
    tokens = torch.randint(0, 199, (1, 50), generator=torch.Generator().manual_seed(1))
    mask = torch.ones(1, 1, 50, 50, dtype=torch.bool).tril()
    with torch.inference_mode():
        hidden = model(tokens, torch.arange(50)[None], lambda i, q, k, v: grouped_attention(q, k, v, mask))
        ours = model.logits(hidden)
        torch.testing.assert_close(ours, reference(tokens).logits, rtol=1e-4, atol=1e-5)


def test_batched_serving_matches_generate(checkpoint):
    reference, path = checkpoint
    rng = random.Random(0)
    engine, want = Engine(load(path), num_blocks=64, block_size=8, max_batch=4), {}
    for _ in range(8):
        prompt = [rng.randrange(199) for _ in range(rng.randint(2, 40))]
        ids = torch.tensor([prompt])
        # Without an explicit mask, generate() hides prompt tokens that happen to equal the padding token.
        out = reference.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, do_sample=False, eos_token_id=None, pad_token_id=0)
        want[engine.add(prompt, 20)] = out[0, len(prompt):].tolist()
    assert engine.run() == want


def test_unsupported_models_are_rejected(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
    with pytest.raises(ValueError):
        load(tmp_path)
