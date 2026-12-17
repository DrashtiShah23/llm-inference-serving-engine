# LLM Inference and Serving Engine

A compact LLM serving engine with a paged KV cache and continuous batching, built on the ideas of vLLM and PagedAttention. It serves Llama and Qwen2 checkpoints, records why latency rises under load, and can decode straight from its cache pages with the CUDA kernel from [gpu-attention-kernel](https://github.com/DrashtiShah23/gpu-attention-kernel).

```
pip install -e ".[test]" && ./build.sh        # needs a C++17 compiler and CMake
python -m pytest
python -m servingengine path/to/SmolLM2-135M-Instruct "The capital of France is"
```

## Design

**Paged cache** (`cache.py`, `csrc/block_manager.cpp`). Memory is one pool of fixed size pages. A request holds a list of pages that need not be adjacent, so nothing is reserved for output that may never come. The C++ block manager tracks reference counts and is exposed through pybind11.

**Prefix reuse.** A full page is identified by a hash of every token up to its end. A new request walks its prompt page by page and takes references to the pages it finds. Tokens are compared too, so a hash collision cannot return wrong data. Freed pages stay reusable until their memory is needed, oldest first.

**Scheduler** (`engine.py`). At every step:

1. Each running request gets the pages it needs. If the pool is empty, the newest request is preempted and later recomputed.
2. Waiting requests are admitted while pages, batch slots, and the token budget allow. Long prompts are split across steps.
3. Prompt chunks run in one batch and single token decoding in another. An earlier version mixed them, and padding made it slower than static batching.

**Attention on pages.** PyTorch attention needs one tensor per request, so the default copies keys and values out of the pages at every layer. `Engine(..., attention="kernel")` passes the pool and page table to a CUDA kernel instead. On a CPU that kernel runs in its emulator, which is how the tests check it.

**INT8 cache.** Optional. Each head of each token has its own scale, so a request gives the same output whatever batch it runs in. It can differ from the full precision output.

**Instrumentation** (`metrics.py`). Each request records its arrival and the time of every token. Each step records its batch, queue length, pages in use, and preemptions.

## What is tested

| What | State |
| --- | --- |
| Batched output equals running each request alone, with and without preemption | Tested |
| Same tokens as Hugging Face `generate` for Llama and Qwen2 layouts | Tested with small random checkpoints |
| Decoding on cache pages with the attention kernel gives the same tokens | Tested in the CPU emulator |
| Pages are never leaked or released twice | Tested |
| Real weights on a GPU | **Not run yet.** `notebooks/gpu_validation.ipynb` does it in Colab |

Greedy decoding only. There is no HTTP server.
