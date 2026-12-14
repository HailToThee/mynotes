# Mixture of experts

**Mixture of experts (MoE)** is a conditional-computation architecture in which
a layer contains many expert sub-networks but only a small subset is evaluated
for each input. The router selects the subset, so the model's parameter count
can grow without a proportional growth in per-token computation. MoE is most
often used to replace the feed-forward network (FFN) inside a Transformer.

The idea is old—Jacobs, Jordan, Hinton, and colleagues proposed adaptive
mixtures of local experts in 1991—but it became central to large language
models with GShard (2020), Switch Transformer (2021), GLaM (2022), and Mixtral
(2024). The main engineering problems are routing, load balancing, and
communication.

## Architecture

A dense Transformer block applies one FFN to every token. An MoE block applies
\(E\) experts \(F_1,\ldots,F_E\) and combines their outputs with router
weights:

\[
\mathbf{y}
=
\sum_{i=1}^{E}g_i(\mathbf{x})\,F_i(\mathbf{x}).
\tag{1}
\]

The router is a small linear layer followed by a softmax:

\[
\mathbf{p}(\mathbf{x})
=
\operatorname{softmax}(\mathbf{W}_g\mathbf{x}),
\qquad
g_i(\mathbf{x})=p_i(\mathbf{x}).
\tag{2}
\]

In a **sparse** MoE, only the top-\(k\) experts are evaluated (usually
\(k=1\) or \(2\)). Let \(\mathcal{T}=\operatorname{TopK}(\mathbf{p},k)\). Then

\[
\mathbf{y}
=
\sum_{i\in\mathcal{T}}
\tilde{p}_i(\mathbf{x})\,F_i(\mathbf{x}),
\qquad
\tilde{p}_i=
\frac{p_i}{\sum_{j\in\mathcal{T}}p_j}.
\tag{3}
\]

The renormalisation keeps the output scale comparable to a dense layer. For
\(k=1\), equation (3) reduces to selecting the most probable expert.

<figure>
  <img src="../assets/figures/moe-layer.png" alt="A sparse mixture-of-experts layer with a gating network">
  <figcaption>Figure 1. A sparse MoE layer. The gating network selects a small subset of experts for each token; their outputs are weighted and summed. Source: Shazeer et al. (2017), Figure 1.</figcaption>
</figure>

## Parameter count versus active computation

Suppose each expert has \(P_E\) parameters and the rest of the model has
\(P_0\). The total parameter count is

\[
P_{\text{total}}=P_0+E\,P_E.
\]

The number of parameters evaluated per token is

\[
P_{\text{active}}=P_0+k\,P_E.
\]

For example, a model described as "8×7B" may have roughly 47B total parameters
but activate about 13B per token. This is the source of the common but
potentially misleading claim that MoE "saves memory": it saves **compute**, not
necessarily **memory**, because all experts must usually be resident or
offloaded. The memory saving only materialises if experts are sharded across
devices or offloaded to host memory.

## Load balancing

If the router is trained only on the task loss, it tends to collapse: a few
experts receive most tokens, become better, and attract even more tokens. The
other experts receive few gradients and never improve. This is a
self-reinforcing imbalance.

The standard remedy is an auxiliary load-balancing loss. Let \(T\) be the number
of tokens in a batch, and let

\[
f_i=\frac{1}{T}\sum_{t=1}^{T}\mathbb{1}\!\left[\arg\max_j p_{t,j}=i\right]
\tag{4}
\]

be the fraction of tokens routed to expert \(i\) (the **fraction dispatched**),
and let

\[
P_i=\frac{1}{T}\sum_{t=1}^{T}p_{t,i}
\tag{5}
\]

be the mean router probability for expert \(i\) (the **fraction received**).
The auxiliary loss is

\[
\mathcal{L}_{\mathrm{aux}}
=
\alpha\,E\sum_{i=1}^{E}f_iP_i.
\tag{6}
\]

### Why this loss penalises imbalance

If the routing is uniform, \(f_i=P_i=1/E\) for every expert, so

\[
E\sum_{i=1}^{E}\frac{1}{E}\cdot\frac{1}{E}
=
E\cdot E\cdot\frac{1}{E^2}
=
1.
\]

If all tokens go to one expert, \(f_1=P_1=1\) and the others are zero, so

\[
E\sum_i f_iP_i=E.
\]

The loss therefore ranges from \(1\) (perfect balance) to \(E\) (complete
collapse). It is differentiable with respect to the router probabilities
through \(P_i\); \(f_i\) is treated as a constant in the usual implementation
(the top-k index is discrete). The gradient pushes probability mass away from
overused experts and toward underused ones.

The form used in some codebases is

\[
\mathcal{L}_{\mathrm{aux}}
=
E^2\cdot
\operatorname{mean}_t\left(
\operatorname{mean}_i(\text{onehot}(\arg\max p_{t,i}))
\cdot
\operatorname{mean}_i(p_{t,i})
\right),
\]

which is the same quantity up to the placement of the means. The factor
\(E^2\) normalises the scale so that the uniform value is \(1\).

A second common regulariser is the **router z-loss**,

\[
\mathcal{L}_{z}
=
\frac{1}{T}\sum_{t=1}^{T}
\left(\log\sum_{i=1}^{E}\exp(\ell_{t,i})\right)^2,
\]

where \(\ell_{t,i}\) are the router logits. It penalises large logits, which
can cause numerical instability and sharp routing decisions.

## Capacity factor and token dropping

In a distributed implementation, each expert has a fixed buffer size. The
**capacity** of an expert is

\[
C=\text{capacity factor}\times\frac{T}{E}.
\tag{7}
\]

A capacity factor of 1.0 means each expert can hold the average number of
tokens. If more than \(C\) tokens are routed to an expert, the excess tokens are
dropped (their representation passes through the residual connection without
the expert). A larger capacity factor reduces dropping but wastes memory and
communication. Token dropping is a regulariser of sorts, but it can hurt
quality if the routing is imbalanced.

## Training and systems

- **Expert parallelism:** different experts live on different devices. Each
  token must be sent to the devices that host its selected experts, so
  all-to-all communication is the dominant cost.
- **Gradient flow:** the router receives gradients through the selected
  experts' outputs. The top-k selection itself is non-differentiable; the
  straight-through estimator or the auxiliary loss supplies the learning
  signal.
- **Fine-tuning:** sparse MoE models are often fine-tuned with the same routing
  scheme; freezing the router or using a lower learning rate can improve
  stability.

## Variants

- **GShard** (Lepikhin et al., 2020): top-2 routing with capacity constraints,
  expert parallelism for translation.
- **Switch Transformer** (Fedus et al., 2021): top-1 routing, simplified
  auxiliary loss, trillion-parameter scale.

<figure>
  <img src="../assets/figures/switch-moe.svg" alt="Switch Transformer encoder block with a sparse MoE layer">
  <figcaption>Figure 2. The Switch Transformer replaces the dense FFN with a sparse top-1 MoE layer. Source: Fedus et al. (2021), Figure 2.</figcaption>
</figure>
- **GLaM** (Du et al., 2022): top-2 routing, 1.2T total parameters, 97B active.
- **Mixtral 8×7B** (Jiang et al., 2024): 8 experts per layer, top-2 routing,
  47B total and 13B active.
- **DeepSeekMoE** (Dai et al., 2024): fine-grained experts plus shared experts,
  aiming for more specialisation and less redundancy.

## See also

- [Multimodal learning](multimodal-learning.md)
- [Transformer](../foundations/transformer.md)
- [Wikipedia: Mixture of experts](https://en.wikipedia.org/wiki/Mixture_of_experts)

## References

1. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991).
   *Adaptive Mixtures of Local Experts.* Neural Computation.
2. Shazeer, N., et al. (2017). *Outrageously Large Neural Networks: The
   Sparsely-Gated Mixture-of-Experts Layer.* ICLR.
3. Lepikhin, D., et al. (2020). *GShard: Scaling Giant Models with Conditional
   Computation and Automatic Sharding.* arXiv:2006.16668.
4. Fedus, W., Zoph, B., & Shazeer, N. (2021). *Switch Transformers: Scaling to
   Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR.
5. Du, N., et al. (2022). *GLaM: Efficient Scaling of Language Models with
   Mixture-of-Experts.* ICML.
6. Jiang, A. Q., et al. (2024). *Mixtral of Experts.* arXiv:2401.04088.
7. Dai, D., et al. (2024). *DeepSeekMoE: Towards Ultimate Expert Specialization
   in Mixture-of-Experts Language Models.* arXiv:2401.06066.
