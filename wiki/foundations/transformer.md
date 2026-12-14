# Transformer

**The Transformer** is a sequence-to-sequence neural network architecture built
entirely from attention and position-wise feed-forward layers. It was introduced
by Vaswani et al. (2017) for machine translation and replaced recurrence with
parallel attention over all positions. Its decoder-only variant is the backbone
of GPT, Llama, and most modern language models; its encoder-only variant
underlies BERT; and its encoder-decoder form underlies T5 and the original
translation model.

The central operation is **scaled dot-product attention**, which can be read as
a differentiable dictionary lookup: a query is compared with a set of keys, the
similarities become a probability distribution, and the output is the
corresponding weighted average of values.

## Motivation

A recurrent network processes a sequence one step at a time. The hidden state
\(h_t\) is a compressed summary of the prefix, and information from position
\(i\) must pass through every intermediate state to reach position \(j\). Two
consequences follow:

1. **Limited parallelism.** \(h_t\) depends on \(h_{t-1}\), so training cannot
   use all positions simultaneously.
2. **Long path length.** The number of computational steps between two
   positions is \(O(|i-j|)\), which makes long-range dependencies harder to
   learn.

Self-attention connects every pair of positions in one step. The path length
between any two positions is \(O(1)\), and all positions can be processed in
parallel during training.

## Scaled dot-product attention

Let the input be a matrix \(\mathbf{X}\in\mathbb{R}^{n\times d}\), where \(n\)
is the sequence length and \(d\) the model width. Three learned linear
projections produce queries, keys, and values:

\[
\mathbf{Q}=\mathbf{X}\mathbf{W}_Q,\qquad
\mathbf{K}=\mathbf{X}\mathbf{W}_K,\qquad
\mathbf{V}=\mathbf{X}\mathbf{W}_V,
\]

with \(\mathbf{W}_Q,\mathbf{W}_K\in\mathbb{R}^{d\times d_k}\) and
\(\mathbf{W}_V\in\mathbb{R}^{d\times d_v}\). Attention is

\[
\operatorname{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V})
=
\operatorname{softmax}\!\left(
\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}
\right)\mathbf{V}.
\tag{1}
\]

<figure>
  <img src="../assets/figures/transformer-attention.png" alt="Scaled dot-product attention and multi-head attention">
  <figcaption>Figure 1. Scaled dot-product attention (left) and multi-head attention (right). Source: Vaswani et al. (2017), Figure 2.</figcaption>
</figure>

The matrix \(\mathbf{Q}\mathbf{K}^\top\in\mathbb{R}^{n\times n}\) contains one
score per ordered pair of positions. Row \(i\) is normalised by softmax, so the
output for position \(i\) is a convex combination of the value vectors:

\[
\mathbf{o}_i=\sum_{j=1}^{n}a_{ij}\mathbf{v}_j,
\qquad
a_{ij}\ge 0,\quad \sum_{j=1}^{n}a_{ij}=1.
\]

This is the sense in which attention is a soft dictionary lookup.

### Why divide by \(\sqrt{d_k}\)

Assume, for the purpose of a variance argument, that the components of
\(\mathbf{q}\) and \(\mathbf{k}\) are independent with mean \(0\) and variance
\(1\). Then

\[
\mathbf{q}^\top\mathbf{k}=\sum_{i=1}^{d_k}q_i k_i
\]

has mean \(0\) and variance

\[
\operatorname{Var}\!\left(\sum_{i=1}^{d_k}q_i k_i\right)
=
\sum_{i=1}^{d_k}\operatorname{Var}(q_i k_i)
=
\sum_{i=1}^{d_k}\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2]
=
d_k.
\]

The standard deviation of the logits therefore grows as \(\sqrt{d_k}\). For
large \(d_k\), the largest logit dominates and the softmax approaches a
one-hot vector. In that regime the Jacobian of softmax is nearly zero and
gradients vanish. Dividing by \(\sqrt{d_k}\) restores unit variance and keeps
the attention distribution in a responsive range.

This is a heuristic, not a proof for trained networks: the independence and
unit-variance assumptions are approximations. It is, however, the reason the
factor is present in every implementation.

### Causal masking

A decoder must not see future tokens. Before the softmax, set the upper
triangle of the score matrix to \(-\infty\):

\[
\mathbf{A}
=
\operatorname{softmax}\!\left(
\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}+\mathbf{M}
\right),
\qquad
M_{ij}=
\begin{cases}
0,&j\le i,\\
-\infty,&j>i.
\end{cases}
\tag{2}
\]

Since \(e^{-\infty}=0\), position \(i\) attends only to positions
\(1,\ldots,i\). The mask is applied to the logits, not after the softmax, so
the remaining weights still sum to one.

## Multi-head attention

A single attention head can only express one pattern of similarity. Multi-head
attention runs \(h\) attention operations in parallel subspaces and combines
their outputs:

\[
\operatorname{head}_i
=
\operatorname{Attention}
\left(
\mathbf{X}\mathbf{W}_Q^{(i)},
\mathbf{X}\mathbf{W}_K^{(i)},
\mathbf{X}\mathbf{W}_V^{(i)}
\right),
\]

\[
\operatorname{MultiHead}(\mathbf{X})
=
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)
\mathbf{W}_O.
\tag{3}
\]

Each head has its own projections, so different heads can specialise: one may
track syntactic dependencies, another coreference, another local position. The
concatenation is projected back to the model width by
\(\mathbf{W}_O\in\mathbb{R}^{hd_v\times d}\).

A common parameter choice is \(d_k=d_v=d/h\), so that the total cost of
multi-head attention is comparable to one full-width head.

## Position-wise feed-forward network

After attention, each position is transformed independently by a two-layer
MLP:

\[
\operatorname{FFN}(\mathbf{x})
=
\mathbf{W}_2\,\sigma(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2.
\tag{4}
\]

The inner dimension is usually \(4d\) (or a multiple such as \(8d/3\) in
Llama-style models). The FFN is where most of the parameters and computation
live. It does not mix positions; all cross-position mixing is done by
attention.

## Residual connections and normalisation

Each sublayer is wrapped in a residual connection and normalised:

\[
\mathbf{x}\leftarrow\operatorname{LayerNorm}\bigl(\mathbf{x}+\operatorname{Sublayer}(\mathbf{x})\bigr).
\]

The residual path gives gradients a direct route to earlier layers. LayerNorm
normalises across the feature dimension for each token:

\[
\operatorname{LayerNorm}(\mathbf{x})
=
\boldsymbol{\gamma}\odot
\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}}+\boldsymbol{\beta},
\]

where \(\mu\) and \(\sigma^2\) are the mean and variance over the \(d\)
features. Pre-norm (normalise before the sublayer) is standard in deep
decoder-only models because it is more stable than the original post-norm
arrangement.

## Positional information

Attention is permutation-equivariant: if the input rows are permuted, the
output rows are permuted in the same way. Without a position signal, the model
cannot distinguish "dog bites man" from "man bites dog".

### Sinusoidal encoding

The original Transformer adds a deterministic vector to each token embedding:

\[
PE_{(pos,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d}}\right),
\qquad
PE_{(pos,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d}}\right).
\tag{5}
\]

The wavelengths form a geometric progression from \(2\pi\) to \(10000\cdot
2\pi\). For any fixed offset \(k\), \(PE_{pos+k}\) is a linear function of
\(PE_{pos}\), which gives the model a simple way to represent relative
position.

### Rotary position embedding (RoPE)

Modern models often use RoPE (Su et al., 2021). It rotates pairs of dimensions
by an angle proportional to the position:

\[
\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}
=
\begin{pmatrix}
\cos\theta_i & -\sin\theta_i\\
\sin\theta_i & \cos\theta_i
\end{pmatrix}
\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix},
\qquad
\theta_i=pos\cdot\omega_i.
\]

The key property is that the dot product of a query at position \(m\) and a key
at position \(n\) depends only on \(m-n\). RoPE therefore injects **relative**
position directly into the attention score and is compatible with KV caching,
which is why it is widely used in Llama-family models.

## The full block

<figure>
  <img src="../assets/figures/transformer-arch.png" alt="The original Transformer architecture">
  <figcaption>Figure 2. The original encoder-decoder Transformer. Source: Vaswani et al. (2017), Figure 1.</figcaption>
</figure>

A decoder-only Transformer block is

\[
\mathbf{X}
\leftarrow
\mathbf{X}+\operatorname{MultiHead}(\operatorname{LayerNorm}(\mathbf{X})),
\]

\[
\mathbf{X}
\leftarrow
\mathbf{X}+\operatorname{FFN}(\operatorname{LayerNorm}(\mathbf{X})).
\]

A stack of \(N\) such blocks is followed by a final LayerNorm and a linear
**LM head** that maps each hidden state to vocabulary logits:

\[
\mathbf{z}_t=\mathbf{W}_{\mathrm{head}}\mathbf{h}_t,
\qquad
p_\theta(w\mid w_{<t})=\operatorname{softmax}(\mathbf{z}_t).
\]

The training loss is the next-token cross-entropy

\[
\mathcal{L}
=
-\sum_{t=1}^{T}\log p_\theta(w_t\mid w_{<t}).
\tag{6}
\]

## Modern decoder-only variants

The Llama family illustrates how the original block has been modified for
efficiency and stability. A Llama-style block typically uses:

- **RMSNorm** instead of LayerNorm:
  \[
  \operatorname{RMSNorm}(\mathbf{x})
  =
  \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}}
  \odot\boldsymbol{\gamma}.
  \]
  It omits the mean subtraction and the bias, which saves a small amount of
  compute and memory.
- **SwiGLU** instead of the standard ReLU MLP:
  \[
  \operatorname{SwiGLU}(\mathbf{x})
  =
  \bigl(\operatorname{Swish}(\mathbf{x}\mathbf{W}_1)\odot
  \mathbf{x}\mathbf{W}_3\bigr)\mathbf{W}_2,
  \]
  where \(\operatorname{Swish}(z)=z\sigma(z)\). The gating multiplies two
  projections elementwise and usually uses a smaller inner dimension than
  \(4d\).
- **Grouped-query attention (GQA):** several query heads share one key/value
  head. If there are \(h\) query heads and \(g\) KV heads, the KV cache is
  reduced by a factor \(h/g\). Multi-head attention is the special case
  \(g=h\); multi-query attention is \(g=1\).
- **RoPE** for position, as described above.

The `llama3_from_scratch` directory in this repository implements these
components one tensor operation at a time, including loading Meta's released
weights. The conceptual structure is the same as the block above; the changes
are efficiency improvements, not a different attention mechanism.

## KV cache

At inference, generating token \(t+1\) requires the keys and values of all
previous tokens. Recomputing them at every step would cost \(O(n^2d)\) per
token. A **KV cache** stores \(\mathbf{K}_{1:t}\) and \(\mathbf{V}_{1:t}\) for
each layer. The new query attends to the cached keys and values, so one
decoding step costs \(O(nd)\) attention work and \(O(nd)\) memory per layer.

The cache is why long-context inference is memory-bound: the KV cache grows
linearly with sequence length and batch size, while the per-token FLOPs are
comparatively small.

## Complexity

| Operation | Time | Memory |
|---|---|---|
| \(\mathbf{Q}\mathbf{K}^\top\) | \(O(n^2d)\) | \(O(n^2)\) |
| Softmax + \(\mathbf{A}\mathbf{V}\) | \(O(n^2d)\) | \(O(n^2)\) |
| FFN | \(O(nd^2)\) | \(O(nd)\) |
| KV cache (inference) | \(O(nd)\) per token | \(O(nd)\) per layer |

For long sequences \(n\gg d\), the quadratic attention term dominates; this is
the motivation for sparse, linear, and recurrent alternatives.

## Variants

- **Encoder-only** (BERT): bidirectional attention, masked-language-model
  pretraining, used for representation and classification.
- **Decoder-only** (GPT, Llama): causal attention, next-token prediction, used
  for generation.
- **Encoder-decoder** (T5, original Transformer): a bidirectional encoder and a
  causal decoder connected by cross-attention.

## See also

- [Word representation](word-representations.md)
- [Test-time training](test-time-training.md)
- [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md)
- [Wikipedia: Transformer (deep learning architecture)](https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture))
- [Wikipedia: Attention (machine learning)](https://en.wikipedia.org/wiki/Attention_(machine_learning))

## References

1. Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS.
2. Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). *RoFormer:
   Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864.
3. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer Normalization.*
   arXiv:1607.06450.
4. Radford, A., et al. (2018). *Improving Language Understanding by Generative
   Pre-Training.* OpenAI technical report.
5. Dao, T., et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact
   Attention with IO-Awareness.* NeurIPS.
