"""Load Llama and Qwen2 checkpoints in the Hugging Face format (config.json and safetensors files)."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import Config, Model

NAMES = {"input_layernorm.weight": "norm1.weight", "post_attention_layernorm.weight": "norm2.weight",
         "self_attn.o_proj.weight": "o.weight", "mlp.down_proj.weight": "down.weight",
         "self_attn.q_proj.weight": "q.weight", "self_attn.q_proj.bias": "q.bias"}
# This model computes these pairs with one matrix product each.
JOINED = {"kv.weight": ("self_attn.k_proj.weight", "self_attn.v_proj.weight"),
          "kv.bias": ("self_attn.k_proj.bias", "self_attn.v_proj.bias"),
          "up.weight": ("mlp.gate_proj.weight", "mlp.up_proj.weight")}


def read_config(path: Path) -> Config:
    c = json.loads((path / "config.json").read_text())
    kind = c.get("model_type")
    if kind not in ("llama", "qwen2"):
        raise ValueError(f"unsupported model type {kind!r}")
    rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
    if rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError("scaled rotary positions are not supported")
    heads = c["num_attention_heads"]
    if c.get("head_dim") not in (None, c["hidden_size"] // heads) or c.get("mlp_bias") or (kind == "llama" and c.get("attention_bias")):
        raise ValueError("unsupported layer shape or bias")
    return Config(vocab=c["vocab_size"], dim=c["hidden_size"], layers=c["num_hidden_layers"], heads=heads,
                  kv_heads=c.get("num_key_value_heads") or heads, hidden=c["intermediate_size"],
                  theta=rope.get("rope_theta", c.get("rope_theta", 10000.0)), eps=c["rms_norm_eps"],
                  qkv_bias=kind == "qwen2", tied=c.get("tie_word_embeddings", False))
