# Joint embedding predictive architecture

**Joint embedding predictive architecture (JEPA)** is a self-supervised
learning framework that predicts the **representation** of a target from the
representation of a context, rather than reconstructing the target's pixels or
tokens. It was proposed by LeCun (2022) as a step toward models that learn
abstract world structure without spending capacity on unpredictable details.

The design is motivated by a simple observation: a video frame contains far more
information than is needed to predict what happens next. A generative model
that reconstructs every pixel must model texture, lighting, and noise. A
predictive model that operates in representation space can discard those details
and focus on the variables that matter for the task.

## Architecture

A JEPA has two encoders and a predictor:

- a **context encoder** \(E_\theta\) that maps the observed context \(x\) to a
  representation \(z_x=E_\theta(x)\),
- a **target encoder** \(E_{\bar\theta}\) that maps the target \(y\) to
  \(z_y=E_{\bar\theta}(y)\),
- a **predictor** \(P_\phi\) that maps \(z_x\) (and optionally a latent
  variable) to a prediction of \(z_y\).

The loss is

\[
\mathcal{L}_{\mathrm{JEPA}}
=
\mathbb{E}_{x,y}
\left[
\left\|
P_\phi\bigl(E_\theta(x)\bigr)
-
\operatorname{sg}\bigl[E_{\bar\theta}(y)\bigr]
\right\|_2^2
\right],
\tag{1}
\]

where \(\operatorname{sg}[\cdot]\) is the stop-gradient operator. The target
encoder's parameters \(\bar\theta\) are usually an exponential moving average of
the context encoder:

\[
\bar\theta\leftarrow
\tau\bar\theta+(1-\tau)\theta.
\tag{2}
\]

The predictor can also receive a latent variable \(z\) that captures
uncertainty about the target. In the energy-based formulation, the model learns
an energy \(F(x,y,z)\) that is low for compatible triples and high for
incompatible ones; the loss above is the deterministic special case.

<figure>
  <img src="../assets/figures/jepa-arch.svg" alt="Joint embedding predictive architecture">
  <figcaption>Figure 1. A JEPA predicts the representation of a target from the representation of a context, instead of reconstructing the target itself. Source: Assran et al. (2023), Figure 2(c).</figcaption>
</figure>

## Why predict in representation space

A generative model maximises \(\log p(y\mid x)\). If \(y\) is an image, this
requires modelling every pixel, including details that are irrelevant to the
task. A JEPA maximises the predictability of a **learned representation**,
which can be trained to discard nuisance factors. The target encoder decides
what is worth predicting; the context encoder decides what is worth encoding.

This is a form of **information bottleneck**: the representation should retain
enough information to predict the target's abstract state, but not so much that
it reproduces unpredictable noise. The stop-gradient and EMA target prevent the
trivial solution where both encoders output a constant.

<figure>
  <img src="../assets/figures/jepa-comparison.svg" alt="Joint embedding, generative, and joint embedding predictive architectures">
  <figcaption>Figure 2. Three self-supervised architectures: joint embedding, generative reconstruction, and joint embedding predictive. JEPA predicts in representation space. Source: Assran et al. (2023), Figure 2.</figcaption>
</figure>

## Avoiding collapse

If both encoders are trained jointly with the loss (1) and no asymmetry, the
model can collapse to a constant representation: \(E(x)=c\) for all \(x\), and
the loss is zero. JEPA-style methods avoid collapse in several ways:

- **Asymmetric architecture:** the predictor is applied only to the context
  side.
- **Stop-gradient:** the target encoder is not updated by the loss directly.
- **EMA target:** the target encoder changes slowly, providing a stable target.
- **Variance regularisation:** VICReg (Bardes et al., 2022) adds terms that keep
  the variance of each embedding dimension above a threshold and decorrelate
  dimensions.
- **Masking:** the context and target are different views or masked regions, so
  the task cannot be solved by copying.

BYOL (Grill et al., 2020) uses the same asymmetry without negative pairs;
SimCLR (Chen et al., 2020) uses negative pairs. JEPA is closer to BYOL in its
architecture but predicts a masked target region rather than an augmented view.

## I-JEPA and V-JEPA

**I-JEPA** (Assran et al., 2023) applies the idea to images. A context block is
encoded, and the model predicts the representations of several target blocks in
the same image. The target blocks are chosen to be semantically meaningful
rather than random pixels. The predictor is conditioned on the context and on
positional information about the target.

**V-JEPA** (Bardes et al., 2024) extends the approach to video. The model
predicts the representation of a future or masked spatiotemporal region from a
context clip. Because the target is a representation, the model does not need to
generate every frame; it learns motion and object permanence at a coarser level.

## Relationship to world models and TTT

A JEPA is a **world model in representation space**: it learns
\(p(z_{t+1}\mid z_{\le t})\) rather than \(p(x_{t+1}\mid x_{\le t})\). This is
attractive for robot learning because the policy needs a compact state, not a
photorealistic future. It also connects to the latent-dynamics idea in
[in-context learning for robots](../vla/in-context-learning.md): predict a
direction or a latent state, not the pixels.

The relationship to [test-time training](../foundations/test-time-training.md)
is architectural rather than mathematical. Both replace a fixed hidden state
with a learned function; TTT updates fast weights by gradient descent, while a
JEPA learns a predictor offline. A combined system could use a JEPA
representation as the state and a TTT-style update for online adaptation.

## Limitations

- **Evaluation:** representation quality is harder to measure than
  reconstruction loss. Linear probing and downstream fine-tuning are the usual
  proxies.
- **Collapse:** the training dynamics are sensitive to the EMA schedule,
  predictor capacity, and regularisation.
- **No likelihood:** a JEPA does not provide a normalised likelihood, so it is
  not a drop-in replacement for a generative model when sampling is required.
- **Target design:** the choice of what to predict (masked blocks, future
  frames, actions) strongly affects what the representation learns.

## See also

- [Test-time training](../foundations/test-time-training.md)
- [World-action models](../vla/world-action-models.md)
- [In-context learning for robots](../vla/in-context-learning.md)
- [Wikipedia: Self-supervised learning](https://en.wikipedia.org/wiki/Self-supervised_learning)
- [Wikipedia: Joint embedding predictive architecture](https://en.wikipedia.org/wiki/Joint_embedding_predictive_architecture)

## References

1. LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence.* OpenReview.
2. Assran, M., et al. (2023). *Self-Supervised Learning from Images with a
   Joint-Embedding Predictive Architecture.* CVPR.
3. Bardes, A., et al. (2024). *Revisiting Feature Prediction for Learning Visual
   Representations from Video.* arXiv:2404.08471.
4. Grill, J.-B., et al. (2020). *Bootstrap Your Own Latent.* NeurIPS.
5. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). *A Simple
   Framework for Contrastive Learning of Visual Representations.* ICML.
6. Bardes, A., Ponce, J., & LeCun, Y. (2022). *VICReg: Variance-Invariance-
   Covariance Regularization for Self-Supervised Learning.* ICLR.
