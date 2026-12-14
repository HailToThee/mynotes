# This repository is a learning script.

## Organised knowledge base

The English, Wikipedia-style version of the notes lives in [`wiki/`](wiki/README.md).
It consolidates the raw notes into articles with explicit derivations, comparisons,
and references. The original notes are kept in place as source material.

Start with:

- [Word representation](wiki/foundations/word-representations.md) — one-hot to GPT
- [Transformer](wiki/foundations/transformer.md) — attention, RoPE, KV cache
- [Multimodal learning](wiki/multimodal/multimodal-learning.md) — CLIP, ALBEF, VLMs
- [VLA architectures](wiki/vla/vla-architectures.md) — action tokens and action experts
- [World-action models](wiki/vla/world-action-models.md) — video-action joint modelling
- [GPU architecture](wiki/gpu/gpu-architecture.md) and [Roofline model](wiki/gpu/roofline-model.md)
- [MLLM security](wiki/security/mllm-security.md) — attacks and defences

The raw notes below are still useful for paper-specific details and experiments.

Initially, it is built based on the book *LLM from scratch*, the book that introduces the basic knowledge
of language models(seen folder ./GPT-2_llm_from_scratch)

including the evolution history of word embedding, 
tokenization, Attention mechanism, Feed forward, and self-regression, all of which we can see in the folder GPT-2_llm_fro_scratch.

llama3_from_scratch is all about the implementation of llama.

The folder mllm includes the basic knowledge of MLLM, and some safety paper reviews.


GPU-coding-learning is consisted of some cuda basic knowledges and some mm implementations.

Some other notes are also included
