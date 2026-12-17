"""Generate text from a checkpoint folder: python -m servingengine MODEL_DIR "first prompt" "second prompt" """
import argparse

import torch

from .engine import Engine
from .load import load


def main():
    ap = argparse.ArgumentParser(prog="python -m servingengine")
    ap.add_argument("model", help="folder with config.json, safetensors files, and a tokenizer")
    ap.add_argument("prompts", nargs="+")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    ap.add_argument("--quantize", action="store_true", help="store the KV cache as INT8")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    engine = Engine(load(a.model, getattr(torch, a.dtype), a.device), num_blocks=1024, quantize=a.quantize)
    ids = [engine.add(tokenizer(p)["input_ids"], a.max_new, eos=tokenizer.eos_token_id) for p in a.prompts]
    out = engine.run()
    for prompt, i in zip(a.prompts, ids):
        print(f"{prompt}{tokenizer.decode(out[i], skip_special_tokens=True)}\n")


if __name__ == "__main__":
    main()
