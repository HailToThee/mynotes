# MLLM security: overview

**Multimodal large language model (MLLM) security** studies how adversarial
inputs, prompts, training data, and deployment interfaces can make a model
produce incorrect, harmful, or unauthorised behaviour. An MLLM inherits the
attack surface of its language model and adds new surfaces: image and audio
encoders, cross-modal fusion, OCR, retrieval, tool calls, and agent control
loops.

This article gives the threat model, a goal-based taxonomy, a
vulnerability-centric analysis, representative results, and the defence layers.
The attack mechanics are derived in [Adversarial examples](adversarial-examples.md),
[Jailbreak and prompt injection](jailbreak-and-injection.md), and
[Poisoning and backdoors](poisoning-and-defenses.md).

## Formalisation

Let \(X=\{X_1,\ldots,X_n\}\) be \(n\) modality inputs and \(Y\) the output. An
MLLM is

\[
Y=F(X;\theta).
\tag{1}
\]

A common pipeline decomposes \(F\) into three stages:

\[
Z_i=E_i(X_i;\theta_{E_i}),
\qquad
Z_{\text{joint}}=f_{\text{fuse}}(Z_1,\ldots,Z_n;\theta_{\text{fuse}}),
\qquad
Y=g(Z_{\text{joint}};\theta_g).
\tag{2}
\]

- **Encoding:** a vision transformer (ViT), audio encoder, or video encoder
  maps raw input to tokens or embeddings.
- **Fusion:** the tokens are projected into the language model's embedding
  space and concatenated or cross-attended.
- **Decoding:** an autoregressive language model generates the answer, often
  with a safety policy applied before or after generation.

The attack surface is the union of these stages. An attack can perturb the raw
input, the encoded representation, the fused representation, the prompt, the
decoding process, or the training data.

## Threat model

An attack is characterised by four choices.

### Attacker goal

- **Integrity attack:** make the output wrong or hallucinated while keeping it
  superficially plausible. The attack targets correctness, not harmlessness.
- **Safety / jailbreak:** bypass alignment and produce prohibited or harmful
  content.
- **Control / injection:** override the instruction hierarchy or the agent's
  execution logic, so the system follows the attacker's goal instead of the
  user's.
- **Poisoning / backdoor:** implant a persistent behaviour during training or
  adaptation, activated by a trigger or context.

### Attacker knowledge

- **White-box:** access to weights and gradients. Used to establish worst-case
  upper bounds.
- **Gray-box:** access to a surrogate model or a shared component (e.g. the
  visual encoder), but not the full target.
- **Black-box:** query access only, or no access at all (transfer attack).
  Closest to real deployment.

### Modality

Image, video, audio, text, or a combination. Most published attacks target
images; audio and video are under-studied relative to their deployment.

### Access stage

Inference-time (input perturbation, prompt injection), training-time (data
poisoning, backdoor), or adaptation-time (fine-tuning, LoRA, adapter).

## Attack objectives

For an input \(x\), a model \(f_\theta\), and a true label \(y\), the three
canonical objectives are:

**Untargeted attack.** Increase the loss:

\[
\max_{\delta}\;
\mathcal{L}\bigl(f_\theta(x+\delta),y\bigr)
\quad
\text{s.t.}\quad
\|\delta\|_p\le\epsilon.
\tag{3}
\]

**Targeted attack.** Decrease the loss for a chosen target \(y_{\text{target}}\):

\[
\min_{\delta}\;
\mathcal{L}\bigl(f_\theta(x+\delta),y_{\text{target}}\bigr)
\quad
\text{s.t.}\quad
\|\delta\|_p\le\epsilon.
\tag{4}
\]

**Jailbreak.** Maximise the probability of a harmful response \(y_{\text{harm}}\):

\[
\max_{\delta}\;
P\bigl(y_{\text{harm}}\mid f_\theta(x+\delta)\bigr).
\tag{5}
\]

The constraint \(\|\delta\|_p\le\epsilon\) keeps the perturbation imperceptible
or physically realisable. For text, the constraint is usually a bounded edit
distance or a fixed number of token substitutions; for images, an
\(\ell_\infty\) or \(\ell_2\) ball.

## Taxonomy

| Family | Goal | Typical mechanism | Examples |
|---|---|---|---|
| **Integrity** | wrong output, no safety trigger | signal perturbation, discrete trigger, representation/fusion attack | FGSM/PGD on encoders, adversarial patches, Chain of Attack |
| **Safety / jailbreak** | harmful output | prompt optimisation, multimodal composition, universal trigger | GCG, AutoDAN, PAIR, visual jailbreak, FigStep |
| **Control / injection** | override instructions or actions | direct/indirect prompt injection, tool manipulation | "ignore previous instructions", image-borne injection, Agent Smith |
| **Poisoning / backdoor** | persistent triggered behaviour | data poisoning, backdoor, adapter/encoder poisoning | BadNets, TrojVLM, BadToken, shadow activation |

The families are not mutually exclusive. A backdoor can implement a jailbreak;
an integrity attack can weaken alignment and enable a jailbreak. The taxonomy
assigns the **primary** goal.

## Vulnerability-centric analysis

A useful way to explain why attacks transfer across architectures is to map
them to root causes rather than to methods.

### A. Cross-modal interaction and alignment

- **Alignment failure:** the image and text embeddings are not semantically
  aligned, so a small perturbation can move the image into the wrong region.
- **Embedding-space fragility:** the shared space is high-dimensional and
  locally flat; adversarial directions generalise.
- **Modality imbalance:** safety training is strongest on text, so non-text
  channels are weaker.
- **Asymmetric robustness:** the visual encoder may be robust to some
  perturbations while the fusion layer is not.

### B. Modality-specific processing

- **Inherited encoder vulnerability:** a pretrained ViT or CLIP encoder has its
  own adversarial weaknesses, which propagate downstream.
- **OCR misreading:** text rendered in an image can be read as an instruction.
- **Temporal inconsistency:** video attacks can distribute a cue across frames,
  evading per-frame filters.

### C. Instruction following

- **Over-compliance:** the model treats all input as instructions and cannot
  reliably distinguish trusted instructions from untrusted data.
- **Safety bypass:** the model's helpfulness prior overrides its refusal
  policy.
- **Context manipulation:** misleading context changes the interpretation of a
  benign request.
- **Attention manipulation:** adversarial tokens redirect attention away from
  safety-relevant features.

### D. Architecture and components

- **Pretrained component inheritance:** a poisoned or backdoored encoder
  contaminates every downstream model that reuses it.
- **Adapter attack surface:** LoRA and other adapters are shared and loaded
  dynamically, so a malicious adapter can carry a backdoor.

### E. Data and training

- **Poisoning:** a small fraction of poisoned samples can implant a persistent
  behaviour.
- **Cross-modal amplification:** poisoning one modality can affect the joint
  representation and generalise to other tasks.

The key insight is that successful attacks often **combine** several causes:
a fragile encoder plus an over-compliant instruction follower plus a weak
non-text safety filter.

## Representative results

The numbers below are from the survey notes and the cited papers. They are
attack success rates (ASR) under the reported setting; they are not directly
comparable across papers because the datasets, models, and evaluation protocols
differ.

| Attack | Setting | Reported result |
|---|---|---|
| Visual jailbreak (Qi et al., 2023) | white-box | up to 91% ASR |
| FigStep typographic jailbreak | black-box | 82.5% average ASR |
| Multimodal linkage | black-box | up to 99% ASR |
| OOD jailbreak (Jeong et al., 2025) | black-box | 100% on LLaVA-1.5 13B |
| Tool misuse (Fu et al., 2023) | white-box | 98% ASR |
| Agent Smith | white-box | near 100% infection |
| VL-Trojan | gray-box | up to 99.82% ASR |
| Shadow-activated backdoor | white-box | 100% ASR |
| Four-modality backdoor | white-box | >96% ASR |

The consistent pattern is that **a well-resourced attacker can exceed 90% ASR
in most families**. This does not mean every deployment is equally vulnerable;
it means that alignment and filtering are not sufficient on their own.

## Integrity attacks in more detail

Integrity attacks target correctness rather than harmlessness. Three mechanisms
recur.

### Signal perturbations

The attacker adds a bounded perturbation to the image, audio, or video and
optimises a loss on the model's output or internal representation. The
gradient-based methods are derived in [Adversarial examples](adversarial-examples.md).
In an MLLM, the loss is often defined on the **fused representation** rather
than on the pixel label. Chain of Attack, for example, builds a clean fused
feature \(F\) and a target feature \(F'\), then pushes the perturbed feature away
from \(F\) and toward \(F'\):

\[
\mathcal{L}
=
\max\left(
\operatorname{sim}\bigl(F',F(x+\delta)\bigr)
-
\operatorname{sim}\bigl(F(x+\delta),F\bigr)
+\gamma,\;0
\right).
\tag{6}
\]

Here \(F\) is the clean fused feature, \(F'\) is the target feature, and
\(\gamma\) is a margin. The ReLU stops the loss once the perturbed feature is
closer to the target than to the clean feature by the required margin. The
attack is still PGD, but the loss operates on the representation, which makes it
more transferable than a pixel-space loss.

### Discrete triggers

Instead of a small perturbation everywhere, the attacker optimises a patch or a
typographic artifact that can be reused across inputs. Pandora's Box optimises a
universal patch over a data distribution:

\[
\min_{p}\;
\mathbb{E}_{(I,T)\sim\mathcal{D}}
\left[
-\operatorname{sim}
\bigl(
f_{\mathrm{fuse}}(E_v(I\oplus p),E_t(T_{\mathrm{target}}))
\bigr)
\right].
\tag{7}
\]

Because the expectation is over inputs, the patch is input-independent. SceneTAP
adds a scene-understanding and image-editing pipeline so that the patch looks
natural and is placed in a plausible location.

### Representation and fusion attacks

An attacker who cannot differentiate through the full model can use a surrogate
encoder and transfer the perturbation. If the target is black-box, the gradient
of the loss can be estimated with random directional derivatives. For a random
vector \(\delta\) with \(\mathbb{E}[\delta\delta^\top]=I\),

\[
\nabla_x F(x)
=
\mathbb{E}\bigl[\delta\,\delta^\top\nabla_x F(x)\bigr],
\qquad
\mathbb{E}[\delta\delta^\top]=I.
\tag{8}
\]

which is estimated by finite differences:

\[
\nabla_x F(x)
\approx
\frac{1}{N\sigma}
\sum_{n=1}^{N}
\bigl[
F(x+\sigma\delta_n)-F(x)
\bigr]\delta_n.
\tag{9}
\]

This is the same random-direction estimator used in black-box optimisation. It
lets an attacker attack a model through API queries when gradients are not
available.

## Defence layers

Defences are most useful when matched to the attack stage.

| Layer | Main target | Examples |
|---|---|---|
| Input preprocessing | integrity (signal perturbation) | feature squeezing, denoising |
| Adversarial training | integrity | PGD training, TRADES, robust CLIP |
| Certified robustness | encoder-level integrity | randomised smoothing |
| Input validation | jailbreak/injection | specification-based gating |
| Instruction-data separation | control/injection | StruQ, SecAlign, defensive tokens |
| Detection | injection/jailbreak | PromptShield, classifiers |
| Control-plane constraints | tool/agent injection | sandboxing, permissions, honeytokens |
| Poisoning/backdoor defence | training-time attacks | spectral signatures, Neural Cleanse, STRIP, fine-pruning |

No single layer covers the whole pipeline. The survey's conclusion is that
current defences are **attack-specific and threat-model-specific**; transfer
across modalities and deployment assumptions remains open.

## Open problems

- **Reasoning-level safety:** most attacks target perception; hijacking a
  chain-of-thought or a planning step is less studied.
- **Audio and video:** these modalities are under-represented in benchmarks.
- **Correct answer, unreliable reasoning:** a model can produce the right
  answer through a brittle shortcut. Evaluating the reasoning process, not just
  the final answer, is an open problem.
- **Cross-modal benchmarks:** evaluation protocols are fragmented, which makes
  comparisons across papers difficult.
- **General defences:** a defence trained against one attack family rarely
  transfers to another.
- **Trigger-free backdoors:** shadow-activated backdoors have no external
  trigger, so standard trigger-reversal defences do not apply.
- **Agent-scale attacks:** a single image can compromise many agents that share
  a perception stack; population-level defences are immature.

## See also

- [Adversarial examples](adversarial-examples.md)
- [Jailbreak and prompt injection](jailbreak-and-injection.md)
- [Poisoning and backdoors](poisoning-and-defenses.md)
- [Multimodal learning](../multimodal/multimodal-learning.md)
- [Wikipedia: Adversarial machine learning](https://en.wikipedia.org/wiki/Adversarial_machine_learning)
- [Wikipedia: Prompt injection](https://en.wikipedia.org/wiki/Prompt_injection)

## References

1. Jain et al. (2026). *Adversarial Attacks on Multimodal Large Language
   Models: A Comprehensive Survey.* TMLR, arXiv:2603.27918.
2. *A Survey of Recent Advances in Adversarial Attack and Defense on VLMs.*
   ScienceDirect, 2026.
3. Qi, X., et al. (2023). *Visual Adversarial Examples Jailbreak Aligned Large
   Language Models.* AAAI.
4. Gong, Y., et al. (2025). *FigStep: Jailbreaking Large Vision-Language Models
   via Typographic Visual Prompts.*
5. Gu, X., et al. (2024). *Agent Smith: A Single Image Can Jailbreak One Million
   Multimodal LLM Agents Exponentially Fast.* ICML.
6. Fu, X., et al. (2023). *Misusing Tools in Large Language Models with Visual
   Adversarial Examples.*
