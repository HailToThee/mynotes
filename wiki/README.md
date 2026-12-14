# Knowledge base

This directory is the organised, English-language version of the notes in this
repository. It is written in the style of a Wikipedia article: a short lead,
an overview, a mathematical formulation with explicit derivations, properties,
applications, see-also links, and references. The original notes remain in
place as raw material and are linked from the mapping table below.

The guiding rule is **derive, do not just state**. Every important formula is
followed by an explanation of the assumption it rests on and the algebra that
produces it. When a result is quoted from a paper without a derivation, this is
stated explicitly.

## Articles

### Language-model foundations

| Article | Covers |
|---|---|
| [Word representation](foundations/word-representations.md) | one-hot, TF-IDF, n-gram, word2vec, negative sampling, hierarchical softmax, ELMo, GPT |
| [Transformer](foundations/transformer.md) | scaled dot-product attention, multi-head attention, positional encoding, causal masking, KV cache |
| [Test-time training](foundations/test-time-training.md) | fast weights, inner/outer loop, TTT-Linear, dual form |
| [Joint embedding predictive architecture](foundations/jepa.md) | representation-space prediction, I-JEPA, V-JEPA, collapse avoidance |

### Multimodal learning

| Article | Covers |
|---|---|
| [Multimodal learning](multimodal/multimodal-learning.md) | VQA/retrieval/entailment, ITC, ITM, MLM, LM, CLIP/ALBEF/ViLT/BLIP/CoCa/BEiT-3 |
| [Mixture of experts](multimodal/mixture-of-experts.md) | routing, top-k gating, load-balancing loss, capacity factor, sparse computation |

### Generative models

| Article | Covers |
|---|---|
| [Variational autoencoders and the ELBO](generative-models/vae-and-elbo.md) | variational inference, ELBO derivation, reparameterisation, Gaussian KL |
| [Diffusion and flow matching](generative-models/diffusion-and-flow-matching.md) | DDPM, score matching, probability-flow ODE, conditional flow matching, rectified flow |

### Vision-language-action models

| Article | Covers |
|---|---|
| [VLA architectures](vla/vla-architectures.md) | action chunks, autoregressive vs continuous action experts, action tokenisation, knowledge insulation |
| [World-action models](vla/world-action-models.md) | joint video-action modelling, inverse dynamics, Fast-WAM, DreamZero, LongWAM, OpenWAM, MemoryWAM |
| [Policy learning](vla/policy-learning.md) | behaviour cloning, diffusion policy, PPO, GAE, IQL, RECAP, RL-100, consistency distillation |
| [In-context learning for robots](vla/in-context-learning.md) | demonstration/interaction/retrieval ICL, Behaviour Prompting, Zero-WAM, embodiment-gap analysis |

### GPU computing

| Article | Covers |
|---|---|
| [GPU architecture](gpu/gpu-architecture.md) | SIMT, SMs, warps, memory hierarchy, coalescing, shared-memory banks |
| [Roofline model](gpu/roofline-model.md) | arithmetic intensity, memory- vs compute-bound kernels, ridge point |

### Multimodal security

| Article | Covers |
|---|---|
| [MLLM security: overview](security/mllm-security.md) | threat model, attack taxonomy, vulnerability analysis, evaluation |
| [Adversarial examples](security/adversarial-examples.md) | FGSM, PGD, momentum/input-diversity attacks, patches, UAP, certified defences |
| [Jailbreak and prompt injection](security/jailbreak-and-injection.md) | GCG, AutoDAN, PAIR, multimodal jailbreaks, direct/indirect injection, agent attacks |
| [Poisoning and backdoors](security/poisoning-and-defenses.md) | BadNets, Blended, WaNet, clean-label, multimodal backdoors, detection and repair |

### Reference

| Article | Covers |
|---|---|
| [Paper index](papers/index.md) | one-line summaries of the papers discussed in the notes |

For a quick review, see the [formula sheet](formula-sheet.md).

## Reading paths

- **LLM basics:** word representations → Transformer → multimodal learning → MoE.
- **Generative modelling:** VAE/ELBO → diffusion and flow matching → world-action models.
- **Robot learning:** VLA architectures → policy learning → in-context learning → world-action models.
- **Systems:** GPU architecture → roofline model.
- **Safety:** MLLM security overview → adversarial examples → jailbreak/injection → poisoning/backdoors.

## Conventions

- Scalars are italic (\(x\)), vectors bold (\(\mathbf{x}\)), matrices bold capitals
  (\(\mathbf{X}\)). A distribution is \(p\), a model is \(p_\theta\), and an
  expectation is \(\mathbb{E}\).
- \(\sigma(\cdot)\) is the logistic sigmoid, \(\operatorname{softmax}\) is the
  normalised exponential, and \(\tau\) is a temperature unless stated otherwise.
- A boxed equation is a result used elsewhere; a "Derivation" subsection gives
  the steps that produce it.
- Citations use the author-year form in the text and a numbered list at the end
  of each article. Wikipedia articles are listed under *See also* so that
  encyclopaedic background and primary sources are not confused.

## Mapping from the raw notes

| Raw note | Organised article |
|---|---|
| `view.md` | [Word representation](foundations/word-representations.md) |
| `GPT-2_llm_from_scratch/representation_evolution.md` | [Word representation](foundations/word-representations.md), [Transformer](foundations/transformer.md) |
| `mllm/basis.md` | [Multimodal learning](multimodal/multimodal-learning.md), [MLLM security](security/mllm-security.md) |
| `mllm/moe.md` | [Mixture of experts](multimodal/mixture-of-experts.md) |
| `mllm/2022/2022.md` | [Multimodal learning](multimodal/multimodal-learning.md) |
| `mllm/safety/*.md` | [MLLM security](security/mllm-security.md), [Adversarial examples](security/adversarial-examples.md), [Jailbreak and injection](security/jailbreak-and-injection.md), [Poisoning and backdoors](security/poisoning-and-defenses.md) |
| `mllm/safety/tool_injection.md` (empty) | merged into [Jailbreak and injection](security/jailbreak-and-injection.md) |
| `llama3_from_scratch/README.md` | [Transformer](foundations/transformer.md) (modern decoder variants) |
| `GPU-coding-learning/GPU_base/GPU_arc.md` | [GPU architecture](gpu/gpu-architecture.md) |
| `GPU-coding-learning/GPU_base/roofline_model.md` | [Roofline model](gpu/roofline-model.md) |
| `vla_learning/Notes/ELBO.md` | [VAE and the ELBO](generative-models/vae-and-elbo.md) |
| `vla_learning/Notes/Joint Flow Matching and Autoregressive Flow Matching.md` | [Diffusion and flow matching](generative-models/diffusion-and-flow-matching.md) |
| `vla_learning/Notes/Wan.md` | [Diffusion and flow matching](generative-models/diffusion-and-flow-matching.md), [World-action models](vla/world-action-models.md) |
| `vla_learning/Notes/Test-time Training(TTT).md` | [Test-time training](foundations/test-time-training.md) |
| `vla_learning/Notes/JEPA Series.md` | [Joint embedding predictive architecture](foundations/jepa.md) |
| `vla_learning/VLA/VLA basis.md` | [VLA architectures](vla/vla-architectures.md) |
| `vla_learning/VLA/ActionCodec.md` | [VLA architectures](vla/vla-architectures.md) |
| `vla_learning/VLA/Pi series.md` | [VLA architectures](vla/vla-architectures.md), [Policy learning](vla/policy-learning.md) |
| `vla_learning/VLA/RL 100.md`, `vla_learning/VLA/SOP.md` | [Policy learning](vla/policy-learning.md) |
| `vla_learning/VLA/WAM basis_1.md`, `WAM basis_2.md` | [World-action models](vla/world-action-models.md) |
| `vla_learning/VLA/LongWAM.md`, `OpenWAM.md`, `WAM Memory.md` | [World-action models](vla/world-action-models.md) |
| `vla_learning/VLA/In_Context_Learning/*.md` | [In-context learning for robots](vla/in-context-learning.md) |
