# Test-time training

**Test-time training (TTT)** is a family of sequence models whose hidden state
is not a fixed-size vector updated by a hand-designed recurrence, but the
weights of a small neural network updated by gradient descent **at inference
time**. The model therefore learns a temporary function of the context it has
seen so far. TTT was proposed by Sun et al. (2024) as a way to combine the
\(O(1)\) per-token state update of recurrent models with the expressive
representation of attention.

The key idea is a bi-level optimisation: an **inner loop** updates fast weights
\(W_t\) on a self-supervised loss at each token; an **outer loop** updates the
slow parameters \(\Theta\) (the projections, initial weights, and learning-rate
network) by backpropagating through the inner updates.

<figure>
  <img src="../assets/figures/ttt-teaser.svg" alt="Sequence layers as hidden states with update rules">
  <figcaption>Figure 1. A sequence layer is a hidden state with an update rule. TTT makes the state a small learnable model and uses gradient descent as the update. Source: Sun et al. (2024), Figure 1.</figcaption>
</figure>

## Background

Self-attention has quadratic time and memory complexity in sequence length.
Recurrent layers have linear complexity, but their state is a vector of fixed
size and must compress the entire history into it. A linear recurrent layer
updates

\[
S_t=\gamma_t S_{t-1}+k_t^\top v_t,
\]

and a selective state-space model such as Mamba uses

\[
h_t=\bar{A}h_{t-1}+\bar{B}x_t.
\]

In both cases the old state is multiplied by a decay factor, so earlier
information is gradually erased. TTT replaces the hand-designed update with a
gradient step on a learnable objective, which can in principle preserve
task-relevant information more selectively.

## Inner loop

At time step \(t\), the input row vector \(\mathbf{x}_t\in\mathbb{R}^{1\times
d}\) is projected into three views:

\[
\mathbf{k}_t=\mathbf{x}_t\theta_K,\qquad
\mathbf{v}_t=\mathbf{x}_t\theta_V,\qquad
\mathbf{q}_t=\mathbf{x}_t\theta_Q.
\]

The fast weights \(W_{t-1}\in\mathbb{R}^{d\times d}\) define a small model
\(f(\cdot;W_{t-1})\). The inner loss is a self-supervised reconstruction:

\[
\ell(W_{t-1};\mathbf{x}_t)
=
\frac{1}{2}
\left\|
\mathbf{k}_t W_{t-1}-\mathbf{v}_t
\right\|_2^2.
\tag{1}
\]

The gradient with respect to \(W\) is

\[
g_t
=
\nabla_W\ell(W_{t-1};\mathbf{x}_t)
=
\mathbf{k}_t^\top
\bigl(\mathbf{k}_t W_{t-1}-\mathbf{v}_t\bigr)
=
\mathbf{k}_t^\top\Delta_t,
\qquad
\Delta_t=\mathbf{k}_t W_{t-1}-\mathbf{v}_t.
\tag{2}
\]

The fast-weight update is one gradient step with a token-dependent learning
rate:

\[
W_t
=
W_{t-1}-\eta_t g_t
=
W_{t-1}-\eta_t\,\mathbf{k}_t^\top
\bigl(\mathbf{k}_t W_{t-1}-\mathbf{v}_t\bigr),
\qquad
\eta_t=\eta_{\mathrm{base}}\,\sigma(\mathbf{x}_t\theta_\eta).
\tag{3}
\]

This is the TTT-Linear variant. The state is the matrix \(W_t\); updating it
costs \(O(d^2)\) per token, independent of the sequence length. A nonlinear
\(f\) (TTT-MLP) replaces the linear map with a small MLP.

### Why the reconstruction task is not trivial

If \(f(\mathbf{x};\mathbf{W})=\mathbf{W}\mathbf{x}\) and the target is the same
\(\mathbf{x}\), the model can set \(\mathbf{W}=\mathbf{I}\) and achieve zero
loss without learning anything about the context. TTT therefore uses a
**corrupted input**: the input view is perturbed (for example by masking or
noise) while the target is the clean view, in the spirit of a denoising
autoencoder. The projections \(\theta_K,\theta_V\) also decouple the input and
target spaces, so the model cannot simply copy the input.

The query projection is used only for the outer prediction:

\[
\mathbf{z}_t=\mathbf{q}_t W_t.
\tag{4}
\]

Because \(W_t\) already contains the context, \(\mathbf{z}_t\) is a
context-dependent representation of the current token. It is passed through an
MLP and an LM head to predict the next token.

## Outer loop

The slow parameters are

\[
\Theta=\{\theta_K,\theta_V,\theta_Q,W_0,\theta_\eta,\text{other network weights}\}.
\]

The outer objective is the usual next-token cross-entropy:

\[
\mathcal{L}_{\mathrm{outer}}(\Theta)
=
-\sum_{t=1}^{T}
\log P_\Theta(x_{t+1}\mid x_{\le t}).
\tag{5}
\]

The difficulty is that \(\mathcal{L}_{\mathrm{outer}}\) depends on \(W_t\),
which depends on \(\Theta\) through every previous inner update. This is the
same structure as MAML (Finn et al., 2017), except that the inner loop runs
over a sequence rather than over a task.

For any parameter \(\theta\) that influences \(W_t\), the chain rule gives

\[
\frac{\partial\mathcal{L}_{\mathrm{outer}}}{\partial\theta}
=
\sum_{t=1}^{T}
\operatorname{Tr}\!\left(
\left(\frac{\partial\mathcal{L}_{\mathrm{outer}}}{\partial W_t}\right)^\top
\frac{dW_t}{d\theta}
\right).
\tag{6}
\]

Differentiating the update (3) gives the recurrence

\[
\frac{dW_t}{d\theta}
=
\underbrace{
\left(
I-\eta_t\frac{\partial g_t}{\partial W_{t-1}}
\right)
}_{\text{state-transition Jacobian}}
\frac{dW_{t-1}}{d\theta}
-\eta_t\frac{\partial g_t}{\partial\theta}
-g_t\frac{\partial\eta_t}{\partial\theta}.
\tag{7}
\]

For the quadratic loss (1),

\[
\frac{\partial g_t}{\partial W_{t-1}}
=
\nabla_W^2\ell(W_{t-1};\mathbf{x}_t)
=
\mathbf{k}_t^\top\mathbf{k}_t.
\tag{8}
\]

The outer gradient therefore contains a second derivative of the inner loss.
This is the source of the "meta-learning" cost: backpropagation must multiply
through a product of transition matrices
\(\prod_t(I-\eta_t\mathbf{k}_t^\top\mathbf{k}_t)\).

The direct terms have intuitive meanings:

- For \(\theta_V\), \(g_t=\mathbf{k}_t^\top(\mathbf{k}_tW_{t-1}-\mathbf{x}_t\theta_V)\),
  so the direct contribution to \(dW_t/d\theta_V\) is
  \(+\eta_t\mathbf{k}_t^\top\mathbf{x}_t\). The outer gradient adjusts the
  reconstruction target so that the fast weights become more useful for the
  next-token prediction.
- For \(\theta_K\), \(\mathbf{k}_t\) appears twice in \(g_t\), so
  \[
  dg_t=(d\mathbf{k}_t)^\top\Delta_t
  +\mathbf{k}_t^\top(d\mathbf{k}_t\,W_{t-1}).
  \]
- For \(W_0\), the recursion starts at \(dW_0/dW_0=I\).

## Dual form and implementation

TTT-Linear admits a parallel dual form that is used in efficient
implementations. Let \(K,V,Q\in\mathbb{R}^{b\times d}\), let
\(\Delta=KW_0-V\), let \(\eta\in\mathbb{R}^{b\times 1}\), and let
\(M_{\mathrm{causal}}\) be the lower-triangular matrix of ones. Then

\[
W_b=W_0-K^\top(\eta\odot\Delta),
\]

\[
Z=QW_0-\bigl(M_{\mathrm{causal}}\odot(QK^\top)\bigr)(\eta\odot\Delta).
\tag{9}
\]

The first equation is the accumulated fast-weight update. The second is the
query output: the causal mask ensures that each query sees only the updates
caused by previous tokens. This is the parallel/batch form described in the
paper; the strictly sequential update (3) is the reference semantics.

Equation (9) is a linear-attention-like computation: it uses only matrix
multiplications and elementwise products. In an automatic-differentiation
framework, one does not need to hand-code the second-order recurrence; keeping
the inner updates in the computation graph and calling `backward()` on the outer
loss computes the meta-gradient.

## Relationship to linear attention

The dual form reveals that TTT-Linear is closely related to linear attention.
In linear attention, the state is a matrix accumulator \(S_t=\sum_{i\le t}
k_i^\top v_i\), and the output is \(q_tS_t\). TTT replaces the fixed
accumulation with a gradient-descent update on a reconstruction loss. The
transition matrix \((I-\eta_t k_t^\top k_t)\) plays the role of the decay or
gating in a recurrent layer, but it is derived from the loss rather than fixed
in advance.

## Variants

- **TTT-Linear:** \(f\) is linear; fast weights are a \(d\times d\) matrix.
- **TTT-MLP:** \(f\) is a small MLP; more expressive but more expensive per
  token.
- **TTT with different corruption:** masking, noise, or a learned corruption
  process can be used to make the inner task non-trivial.

## See also

- [Transformer](transformer.md)
- [Word representation](word-representations.md)
- [Wikipedia: Meta-learning](https://en.wikipedia.org/wiki/Meta-learning)
- [Wikipedia: Linear attention](https://en.wikipedia.org/wiki/Attention_(machine_learning))

## References

1. Sun, Y., et al. (2024). *Learning to (Learn at Test Time): RNNs with
   Expressive Hidden States.* arXiv:2407.04620.
2. Finn, C., Abbeel, P., & Levine, S. (2017). *Model-Agnostic Meta-Learning for
   Fast Adaptation of Deep Networks.* ICML.
3. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020).
   *Transformers are RNNs: Fast Autoregressive Transformers with Linear
   Attention.* ICML.
4. Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with
   Selective State Spaces.* arXiv:2312.00752.
