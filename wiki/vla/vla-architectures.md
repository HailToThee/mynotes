# VLA architectures

**A vision-language-action (VLA) model** is a multimodal model that maps an
observation and a natural-language instruction to robot actions. It inherits
the perception and language priors of a pretrained vision-language model (VLM)
and adds an action-generation pathway. The central architectural question is
how that pathway is attached: the VLM can generate actions autoregressively as
tokens, or it can act as an encoder that conditions a separate continuous
action module.

This article covers the problem formulation, the two main paradigms, action
tokenisation, continuous action experts, knowledge insulation, and the training
recipes used by π0.5, π0.6, Qwen-RoboManip, and LingBot-VA.

## Problem formulation

At time \(t\), the model receives

- an observation \(o_t\), usually one or more camera images plus proprioceptive
  state,
- a language instruction \(\ell\),
- optionally a history \(o_{\le t}\) and previous actions \(a_{<t}\).

It outputs a chunk of \(H\) future actions:

\[
\pi_\theta\bigl(a_{t:t+H}\mid o_t,\ell\bigr),
\qquad
a_{t:t+H}=(a_t,a_{t+1},\ldots,a_{t+H-1}).
\tag{1}
\]

Predicting a chunk rather than a single action reduces compounding error and
allows the policy to commit to a short trajectory. The chunk length \(H\) is a
trade-off: longer chunks are more temporally coherent but less reactive.

Actions are continuous vectors—joint positions, end-effector poses, gripper
state. A robot with a 7-DoF arm and a gripper has, for example, a 7- or
8-dimensional action per step.

### Why action data is hard to obtain

Most available data is video, not action. A video shows what happened but not
the motor commands that produced it. Three ways to recover action labels are:

1. **Inverse dynamics model (IDM).** Train a model \(\phi\) that maps a
   transition \((z_t,z_{t+1})\) to a low-dimensional latent action
   \(\ell_t\), and check it with a forward model
   \(\hat{z}_{t+1}=f_\psi(z_t,\ell_t)\). The latent action is not necessarily a
   robot command, but it captures the transition.
2. **Inverse kinematics.** Convert hand or object motion to MANO parameters or
   joint positions, then to robot commands. This requires a kinematic model and
   a retargeting procedure.
3. **Robot datasets.** Use public trajectories with joint states, end-effector
   poses, and gripper states as direct supervision.

## Paradigm 1: autoregressive action tokens

The first approach discretises actions and treats them as another language.
Each action dimension is binned into \(B\) bins, and the bin index is a token.
The policy is then a standard causal language model:

\[
p_\theta(a_{t:t+H}\mid o_t,\ell)
=
\prod_{i=0}^{H-1}
p_\theta\bigl(a_{t+i}\mid o_t,\ell,a_{t:t+i-1}\bigr).
\tag{2}
\]

RT-2 and OpenVLA are representatives. The advantage is simplicity: the same
Transformer, the same next-token loss, and the same decoding infrastructure.

<figure>
  <img src="../assets/figures/rt2-overview.png" alt="RT-2 represents robot actions as text tokens">
  <figcaption>Figure 1. RT-2 casts robot actions as text tokens and trains them together with web-scale vision-language data. Source: Brohan et al. (2023), Figure 1.</figcaption>
</figure>

OpenVLA follows the same recipe with an open-source 7B backbone and a large
multi-robot dataset. Its action head is a linear decoder over discretised
action tokens, so the architecture remains a standard next-token predictor.

<figure>
  <img src="../assets/figures/openvla-arch.svg" alt="OpenVLA architecture">
  <figcaption>Figure 2. OpenVLA maps an image and instruction to discretised 7-dimensional actions with a Llama-2 backbone. Source: Kim et al. (2024), Figure 2.</figcaption>
</figure>
The disadvantage is that discretisation loses smoothness and high-frequency
detail, and a long action chunk becomes a long token sequence.

### Per-timestep binning

For each dimension \(j\), choose bin edges and map

\[
a_{t,j}\mapsto
\operatorname{bin}(a_{t,j})\in\{1,\ldots,B\}.
\]

The bins can be uniform, quantile-based, or learned. Uniform bins are simple
but spend resolution uniformly; quantile bins put more bins where the data
lives. Per-timestep binning ignores temporal correlation, so consecutive
actions may quantise inconsistently.

### DCT + BPE: FAST

FAST (Pertsch et al., 2025) compresses an action chunk before tokenisation.
It applies a discrete cosine transform (DCT) along the time axis. The
unnormalised DCT-II coefficients are

\[
c_k=\sum_{n=0}^{H-1}a_n
\cos\!\left(\frac{\pi k(2n+1)}{2H}\right),
\qquad k=0,\ldots,H-1,
\tag{3}
\]

quantises the coefficients, flattens them, and runs byte-pair encoding (BPE) to
merge frequently co-occurring patterns. Low-frequency DCT coefficients capture
the smooth trajectory; high-frequency coefficients are often near zero and
compress well. The result is a shorter token sequence than per-step binning,
which makes autoregressive action generation more practical.

<figure>
  <img src="../assets/figures/fast-tokenizer.svg" alt="FAST action tokenization pipeline">
  <figcaption>Figure 3. FAST compresses an action chunk with a DCT, quantises the coefficients, and applies BPE to obtain a short token sequence. Source: Pertsch et al. (2025), Figure 4.</figcaption>
</figure>

### VQ/RVQ action codec

A vector-quantised action codec learns a discrete codebook. An encoder maps an
action chunk to a latent, the latent is replaced by its nearest codebook entry,
and a decoder reconstructs the action:

\[
z_e=E(A_t),
\qquad
z_q=\arg\min_{e\in\mathcal{C}}\|z_e-e\|_2,
\qquad
\hat{A}_t=D(z_q).
\tag{4}
\]

The training loss is

\[
\mathcal{L}_{\mathrm{VQ}}
=
\|A_t-\hat{A}_t\|_2^2
+
\|sg[z_e]-z_q\|_2^2
+
\beta\|z_e-sg[z_q]\|_2^2,
\tag{5}
\]

where \(sg[\cdot]\) is the stop-gradient operator. The first term trains the
encoder and decoder, the second moves the codebook toward the encoder outputs,
and the third keeps the encoder outputs near the codebook. **Residual VQ**
stacks several codebooks, each quantising the residual of the previous one, to
reduce reconstruction error without lengthening the token sequence.

ActionCodec-style models are usually pretrained first, then frozen (or mostly
frozen) while the VLA learns to predict their tokens. The VLA never needs to
output continuous actions directly; at inference, the predicted tokens are
decoded by the codec. G0.5, for example, generates discrete action codes and
uses a cross-embodiment ActionCodec to decode them into continuous control
commands; an optional residual-VQ stage refines the decoder without changing the
token sequence.

## Paradigm 2: continuous action expert

The second approach keeps the VLM as a frozen or partially frozen backbone and
attaches a smaller **action expert** that generates continuous actions with
diffusion or flow matching. The VLM produces hidden states that condition the
expert; the expert denoises an action chunk.

A typical action expert is a DiT-style Transformer. Its inputs are:

- the VLM hidden states, used as keys and values (a KV cache),
- the robot's proprioceptive state,
- a noisy action chunk \(a_t^{(\tau)}\),
- the flow-matching timestep \(\tau\).

The expert predicts a velocity field \(v_\theta\). With the convention that
\(\tau=0\) is noise and \(\tau=1\) is data,

\[
a_t^{(\tau)}=(1-\tau)\epsilon+\tau a_t,
\qquad
u_t=a_t-\epsilon,
\tag{6}
\]

\[
\mathcal{L}_{\mathrm{FM}}
=
\mathbb{E}_{\tau,\epsilon}
\left[
\left\|
v_\theta\bigl(a_t^{(\tau)},\tau,o_t,\ell\bigr)-u_t
\right\|_2^2
\right].
\tag{7}
\]

At inference, start from \(\epsilon\sim\mathcal{N}(0,I)\) and integrate the
learned ODE from \(\tau=0\) to \(1\). A few Euler steps are often enough for
control.

The continuous head is smooth and well suited to high-frequency control. The
autoregressive head is better at symbolic reasoning and is simpler to train.
π0 and π0.5 use the continuous route; RT-2 and OpenVLA use the discrete route.

## Knowledge insulation

When the action expert is trained jointly with the VLM, the action loss can
overwrite the VLM's pretrained knowledge. **Knowledge insulation** blocks the
gradient from the action expert back into the VLM:

\[
\mathcal{L}
=
\mathcal{L}_{\mathrm{action}}
\bigl(\operatorname{sg}[h_{\mathrm{VLM}}],\ldots\bigr)
+
\lambda\mathcal{L}_{\mathrm{VLM}}.
\tag{8}
\]

The VLM still provides features, but it is updated only by its own language or
vision objectives. This preserves generalisation and prevents catastrophic
forgetting. The action expert learns to read the frozen representation rather
than reshaping it.

## Training recipes

### π0.5: co-training

π0.5 trains on a mixture of data sources:

- **MM:** mobile-manipulation data from many homes.
- **ME:** multi-environment static-arm data.
- **CE:** cross-embodiment laboratory data.
- **HL:** high-level subtask annotations.
- **WD:** web image-text data.
- **VI:** verbal-instruction data.

The model has a hierarchical factorisation:

\[
\pi_\theta(a_{t:t+H},\hat{\ell}\mid o_t,\ell)
=
\pi_\theta(a_{t:t+H}\mid o_t,\hat{\ell})
\cdot
\pi_\theta(\hat{\ell}\mid o_t,\ell),
\tag{9}
\]

where \(\hat{\ell}\) is a predicted high-level subtask. Pretraining uses FAST
discrete tokens; post-training adds a flow-matching action expert for
continuous chunks. The ablation in the paper finds that cross-embodiment data
and web data are important for generalisation, and that high-level data improves
long-horizon performance even when the subtask is not explicitly decoded at
inference.

<figure>
  <img src="../assets/figures/pi0.5-arch.png" alt="pi-0.5 pretraining and post-training architecture">
  <figcaption>Figure 4. π0.5 pre-trains on heterogeneous robot and web data with discrete FAST tokens, then post-trains a flow-matching action expert for continuous control. Source: Black et al. (2025), Figure 3.</figcaption>
</figure>

### π0.6: reinforcement learning

π0.6 adds a value model and an advantage-conditioned policy. The policy receives
an indicator \(I_t\in\{0,1\}\) saying whether the current action is better or
worse than average, and is trained to imitate positive-advantage actions more
strongly. The details are in [Policy learning](policy-learning.md).

### Qwen-RoboManip

- **Unified representation:** an 80-dimensional canonical vector plus
  camera-frame delta poses, with a five-stage filtering pipeline.
- **Dual-stream pretraining:** a VLA stream (actions) and a VLM stream
  (perception), mixed at a 9:1 ratio:
  \[
  \mathcal{L}=\mathcal{L}_{\mathrm{FM}}+0.1\,\mathcal{L}_{\mathrm{VLM}}.
  \]
- **Domain SFT:** fine-tune on the target domain, optionally mixing pretraining
  data to avoid overfitting; use asynchronous inference for real-time control.

### LingBot-VA

1. **Tokenizer training:** train a semantic visual-action tokenizer that
   produces a compact latent space containing latent actions, with IDM and
   forward-dynamics losses.
2. **Video-action policy training:** train a causal video-action policy in the
   main DiT, using the tokenizer's latents as supervision and adding
   multi-chunk prediction, in-context learning, and hierarchical control.
3. **Distillation:** distil the policy into a real-time controller.

## Comparison

| Property | Autoregressive tokens | Continuous action expert |
|---|---|---|
| Action representation | discrete bins/codes | continuous vector |
| Backbone | one causal Transformer | VLM + separate expert |
| Training loss | cross-entropy | flow matching / diffusion |
| Strength | reasoning, simple scaling | smooth high-frequency control |
| Weakness | quantisation, long sequences | separate module, more complex |
| Representatives | RT-2, OpenVLA, FAST | π0, π0.5, GR00T N1 |

## See also

- [World-action models](world-action-models.md)
- [Policy learning](policy-learning.md)
- [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md)
- [Multimodal learning](../multimodal/multimodal-learning.md)
- [Wikipedia: Robot learning](https://en.wikipedia.org/wiki/Robot_learning)

## References

1. Black, K., et al. (2024). *π0: A Vision-Language-Action Flow Model for
   General Robot Control.* arXiv:2410.24164.
2. Black, K., et al. (2025). *π0.5: A Vision-Language-Action Model with Open-
   World Generalization.* arXiv:2504.16054.
3. Physical Intelligence (2025). π*0.6: A VLA That Learns From Experience.
   Technical report.
4. Brohan, A., et al. (2023). *RT-2: Vision-Language-Action Models Transfer Web
   Knowledge to Robotic Control.* CoRL.
5. Kim, M. J., et al. (2024). *OpenVLA: An Open-Source Vision-Language-Action
   Model.* CoRL.
6. Pertsch, K., et al. (2025). *FAST: Efficient Action Tokenization for
   Vision-Language-Action Models.* arXiv:2501.09747.
7. Qwen Team (2026). *Qwen-RoboManip.* arXiv:2606.17846.
8. LingBot Team (2026). *LingBot-VA2.0.* arXiv:2607.08639.
