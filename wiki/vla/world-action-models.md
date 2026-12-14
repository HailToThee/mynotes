# World-action models

**A world-action model (WAM)** is a robot policy that learns a joint model of
future observations and actions. Instead of mapping an observation directly to
an action, it predicts how the scene will evolve and uses that prediction—or
the representation that produces it—to decide what to do. The motivation is
that video-generative pretraining supplies physical priors that pure
vision-language-action (VLA) training lacks: object permanence, contact,
deformation, and the visual consequences of motion.

The name covers several designs. Some models explicitly generate future video
frames before predicting actions ("imagine-then-execute"); others keep the
video-prediction objective only as a training signal and generate actions
directly from a latent world representation. This article derives the joint
factorisation, describes the training objectives, and compares Fast-WAM,
DreamZero, LongWAM, OpenWAM, MemoryWAM, BagelVLA, and Zero-WAM.

## Formulation

Let \(o_{\le t}\) be the observation history, \(a_{<t}\) the previous actions,
and \(c\) a language instruction. A WAM models

\[
p_\theta\bigl(o_{t+1:t+H},\,a_{t:t+H}\mid o_{\le t},a_{<t},c\bigr).
\tag{1}
\]

The joint distribution can be factorised in either order. The
**video-then-action** factorisation is

\[
p_\theta(o_{t+1:t+H},a_{t:t+H}\mid\cdot)
=
p_\theta(o_{t+1:t+H}\mid\cdot)\,
p_\theta(a_{t:t+H}\mid o_{\le t+H},\cdot).
\tag{2}
\]

This is exact by the chain rule. The second factor is an **inverse dynamics
model (IDM)**: it infers the actions that would produce the observed future.
DreamZero uses this decomposition and trains both factors with one network.

<figure>
  <img src="../assets/figures/dreamzero-arch.png" alt="DreamZero joint video-action architecture">
  <figcaption>Figure 1. DreamZero jointly predicts future video latents and actions with a causal DiT, using flow matching and teacher forcing. Source: DreamZero technical report (2026), Figure 4.</figcaption>
</figure>

The **action-then-video** factorisation is

\[
p_\theta(o_{t+1:t+H},a_{t:t+H}\mid\cdot)
=
p_\theta(a_{t:t+H}\mid\cdot)\,
p_\theta(o_{t+1:t+H}\mid o_{\le t},a_{t:t+H},\cdot).
\tag{3}
\]

It corresponds to a forward model: given an action plan, predict the visual
consequence. Either factorisation is valid; the choice determines which
conditional the model spends capacity on.

## Why video pretraining helps

A video model is trained on \(p(o_{t+1}\mid o_{\le t})\). To predict the next
frame, it must represent objects, their motion, and their interactions. Those
representations are useful for control even if the model never outputs a frame
at inference. Fast-WAM separates two possible sources of benefit:

1. **Training-time video prediction** shapes the representation and provides a
   dense, action-conditioned learning signal.
2. **Test-time future generation** provides explicit foresight that the action
   head can condition on.

Most WAMs entangle the two, so their ablations cannot say which matters.
Fast-WAM's central experiment removes (2) at inference while keeping (1) in
training. The result—that most of the gain survives—suggests that the training
objective, not the test-time rollout, is the main ingredient.

<figure>
  <img src="../assets/figures/fastwam-paradigms.png" alt="Three world-action model paradigms">
  <figcaption>Figure 2. Three WAM paradigms: joint video-action denoising, future-video prediction followed by action, and Fast-WAM's direct action prediction from a latent world representation. Source: Fast-WAM technical report (2026), Figure 1.</figcaption>
</figure>

## Video backbone

The video model is usually a **diffusion transformer (DiT)** operating on
latent frames produced by a causal video VAE. The VAE compresses a video
\(V\in\mathbb{R}^{B\times C\times T\times H\times W}\) to

\[
Z_0=E_{\mathrm{VAE}}(V)\in\mathbb{R}^{B\times C_z\times T'\times H'\times W'},
\]

which is patchified into a spatiotemporal token sequence
\(X_0=[x_1,\ldots,x_N]\).

<figure>
  <img src="../assets/figures/wan-vae.png" alt="Wan video VAE architecture">
  <figcaption>Figure 3. Wan-VAE compresses a video by \(4\times 8\times 8\) in time and space; the latent is the input to the video DiT. Source: Wan technical report, via the original notes.</figcaption>
</figure>

Two attention patterns are common:

- **Bidirectional attention** over the whole clip. Every token sees every other
  token, which is suitable for offline video generation but not for streaming
  control.
- **Block-causal attention** over temporal chunks. Chunk \(i\) sees chunks
  \(<i\) and the noisy tokens inside itself, but not future chunks. This
  matches autoregressive inference and is used by LongWAM.

The causal video VAE is important: if the encoder mixes future frames into
past latents, the policy can leak information that would not be available at
deployment.

## Training objectives

### Video flow matching

For a clean latent chunk \(Z_i\) and noise \(\epsilon_i\),

\[
Z_i^{\sigma}=(1-\sigma)Z_i+\sigma\epsilon_i,
\qquad
u_i=\epsilon_i-Z_i,
\tag{4}
\]

where \(\sigma\in[0,1]\) is the noise level. The video loss is

\[
\mathcal{L}_{\mathrm{vid}}
=
\mathbb{E}
\left[
\left\|
v_\theta(Z_i^{\sigma},\sigma\mid Z_{<i},c)-u_i
\right\|_2^2
\right].
\tag{5}
\]

### Action flow matching

The action expert uses the same construction on action chunks:

\[
a^{(\sigma)}=(1-\sigma)a+\sigma\epsilon,
\qquad
u_a=\epsilon-a,
\tag{6}
\]

\[
\mathcal{L}_{\mathrm{act}}
=
\mathbb{E}
\left[
\left\|
v_\theta(a^{(\sigma)},\sigma\mid o,\ell)-u_a
\right\|_2^2
\right].
\tag{7}
\]

### Joint training

DreamZero trains video and action in one model with a shared denoising
timestep:

\[
\mathbf{z}_{t_k}^k=t_k\mathbf{z}_1^k+(1-t_k)\mathbf{z}_0^k,
\qquad
\mathbf{a}_{t_k}^k=t_k\mathbf{a}_1^k+(1-t_k)\mathbf{a}_0^k,
\tag{8}
\]

\[
\mathcal{L}(\theta)
=
\mathbb{E}
\left[
\frac{1}{K}\sum_{k=1}^{K}
w(t_k)
\left\|
u_\theta\bigl([\mathbf{z}_{t_k}^k,\mathbf{a}_{t_k}^k];C_k,c,q_k,t_k\bigr)
-
\bigl([\mathbf{z}_1^k,\mathbf{a}_1^k]-[\mathbf{z}_0^k,\mathbf{a}_0^k]\bigr)
\right\|_2^2
\right],
\tag{9}
\]

where \(C_k\) is the clean history of previous chunks and \(u_\theta\) is the
joint velocity network. Sharing the timestep helps early training because both
modalities learn the same noise-to-data schedule. At inference, however, a few-step sampler may need different
schedules for video and action.

Fast-WAM uses a simpler weighted sum:

\[
\mathcal{L}
=
\mathcal{L}_{\mathrm{act}}
+
\lambda\mathcal{L}_{\mathrm{vid}}.
\tag{10}
\]

The video loss regularises the representation; the action loss trains control.

## Inference paradigms

### Imagine-then-execute

Generate the future video chunk, then condition the action head on it:

\[
\hat{o}_{t+1:t+H}\sim p_\theta(o_{t+1:t+H}\mid o_{\le t},c),
\qquad
\hat{a}_{t:t+H}\sim p_\theta(a\mid o_{\le t},\hat{o}_{t+1:t+H},c).
\]

This is the most faithful use of the joint model, but it is slow: video
generation requires many denoising steps. It can also compound errors if the
predicted future diverges from reality.

### Direct action from a latent world representation

Fast-WAM keeps only the clean latent tokens of the first observation frame,
runs the video model once, and uses the resulting latent representation to
generate actions. It never materialises future frames. The representation still
contains the world knowledge learned by video pretraining, but the inference
cost is close to a standard VLA.

### Joint denoising

BagelVLA studies three ways to interleave keyframe prediction and action
generation with flow matching. The most efficient scheme uses only the first
visual denoising step's latent KV cache to condition the action head. The
action does not need a fully denoised future image; it needs a useful direction.

A related trick is **relative flow generation (RFG)**: initialise the visual
denoising from the current observation rather than from pure noise,

\[
v_{t+k}^{\tau=0}\sim\mathcal{N}(v_t,I),
\tag{11}
\]

so that even a single denoising step produces a latent near the current scene.

<figure>
  <img src="../assets/figures/bagelvla-arch.png" alt="BagelVLA interleaved vision-language-action architecture">
  <figcaption>Figure 5. BagelVLA interleaves language planning, visual forecasting, and action generation in one multi-modal Transformer. Source: BagelVLA technical report (2026), Figure 2.</figcaption>
</figure>

OpenWAM's ablation finds that a joint schedule of the form
video → video → action → action, with the same timestep for both modalities,
works well.

<figure>
  <img src="../assets/figures/openwam-arch.png" alt="OpenWAM modular architecture and design axes">
  <figcaption>Figure 4. OpenWAM separates the visual encoder, video/action backbones, and visibility mask, then ablates how information flows between them. Source: OpenWAM technical report (2026), Figure 2.</figcaption>
</figure> The exact schedule is a design choice; the principle is that the
action head should see a visual representation that has been denoised enough to
be informative but not so much that the model spends most of its compute on
pixels irrelevant to control.

## Long-horizon modelling

A long trajectory is split into chunks \(Z_1,\ldots,Z_K\). The autoregressive
factorisation is

\[
p_\theta(Z_1,\ldots,Z_K\mid c)
=
\prod_{i=1}^{K}p_\theta(Z_i\mid Z_{<i},c).
\tag{12}
\]

**Teacher forcing** trains each chunk with the ground-truth history
\(Z_{<i}^{\mathrm{GT}}\), which allows all chunks to be computed in parallel
under a block-causal mask.

<figure>
  <img src="../assets/figures/longwam-attention.png" alt="LongWAM attention patterns for video and action generation">
  <figcaption>Figure 6. Attention patterns for action-only, history-conditioned, joint video-action, and video-then-action inference. Source: LongWAM technical report (2026), Figure 2.</figcaption>
</figure> At inference, the model conditions on its own
generated history:

\[
Z_i\sim \operatorname{FM\text{-}Sample}_\theta(\epsilon_i\mid Z_{<i},c).
\tag{13}
\]

The train-test mismatch is the same as in sequence-to-sequence models: exposure
to generated history can compound errors. LongWAM borrows **error recycling**
from LongLive: a buffer stores past prediction errors, and the model is trained
on corrupted history that resembles its own outputs.

**KV caching** makes autoregressive inference efficient: the clean history's
keys and values are reused, and after each action chunk executes, the
ground-truth observations replace the predicted frames in the cache. The latter
prevents compounding visual error. LongWAM also borrows LongLive's asynchronous
streaming VAE and short-window attention with frame sinks, which keeps streaming
generation coherent without attending to the entire history.

## Memory

A sliding window is efficient but forgets long-range context. A full-history KV
cache preserves context but grows linearly with trajectory length. MemoryWAM
proposes a hybrid memory with a short-term window and a compressed long-term
store. The design question is what to keep: task-relevant objects, scene
layout, or a compressed latent summary. The answer determines the memory
budget and the retrieval mechanism.

## Model comparison

| Model | Video backbone | Action generation | Key idea |
|---|---|---|---|
| **Fast-WAM** | video DiT, single forward pass | direct action from latent | Test-time future imagination may be unnecessary |
| **DreamZero** | 14B autoregressive DiT, Wan2.1 init | joint flow matching, IDM factor | One model for video prediction and inverse dynamics |
| **LongWAM** | block-causal video DiT | chunk-wise flow matching | Autoregressive long-horizon video-action modelling |
| **OpenWAM** | modular video/action DiTs | joint denoising | Ablation-driven design of world-action synergy |
| **MemoryWAM** | video DiT + hybrid memory | action head | Long-term memory without linear KV growth |
| **BagelVLA** | interleaved vision-language model | flow-matching action head | Language plan → visual forecast → action |
| **Zero-WAM** | video-action backbone | in-context human video | Cross-task generalisation from demonstrations |

## Design axes

OpenWAM frames the design space with three questions:

1. **What world knowledge should be inherited?** A strong video backbone and a
   compact, information-rich visual latent transfer best.
2. **How should world and action learning interact?** Give the action pathway
   its own capacity, let actions read the world representation (not necessarily
   the reverse), and choose a denoising schedule that exposes useful latents
   early.
3. **How should the recipe scale across domains?** The answer is empirical:
   data mix, action representation, and pretraining corpus all matter.

The information-flow question is particularly important. Letting the action
head see visual features helps; letting the visual branch see action features
does not consistently help. This suggests that the world model should remain a
representation of the scene, while the action head is the component that
specialises for control.

## See also

- [VLA architectures](vla-architectures.md)
- [Policy learning](policy-learning.md)
- [In-context learning for robots](in-context-learning.md)
- [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md)
- [Wikipedia: World model](https://en.wikipedia.org/wiki/World_model)

## References

1. DreamZero Team (2026). *World Action Models are Zero-shot Policies.*
   Technical report.
2. Fast-WAM Team (2026). *Fast-WAM: Do World Action Models Need Test-time
   Future Imagination?* Technical report.
3. LongWAM Team (2026). *LongWAM.* arXiv:2610.10528.
4. OpenWAM Team (2026). *OpenWAM.* Technical report.
5. MemoryWAM Team (2026). *MemoryWAM: Efficient World Action Modeling with
   Persistent Memory.* Technical report.
6. BagelVLA Team (2026). *BagelVLA: Enhancing Long-Horizon Manipulation via
   Interleaved Vision-Language-Action Generation.* Technical report.
7. Zero-WAM Team (2026). *Zero-WAM.* Technical report.
8. LingBot Team (2026). *LingBot-VA2.0.* arXiv:2607.08639.
