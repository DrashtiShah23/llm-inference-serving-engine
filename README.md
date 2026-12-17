# LLM Inference and Serving Engine

A compact LLM serving engine with a paged KV cache and continuous batching, built on the ideas of vLLM and PagedAttention. It serves Llama and Qwen2 checkpoints, records why latency rises under load, and can decode straight from its cache pages with the CUDA kernel from [gpu-attention-kernel](https://github.com/DrashtiShah23/gpu-attention-kernel).

```
pip install -e ".[test]" && ./build.sh        # needs a C++17 compiler and CMake
python -m pytest
python -m servingengine path/to/SmolLM2-135M-Instruct "The capital of France is"
```
