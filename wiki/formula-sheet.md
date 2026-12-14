# Formula sheet

A compact reference for the derivations in the knowledge base. Each entry
gives the formula, the assumption behind it, and the article where the full
derivation lives.

## Word representations

**Skip-gram softmax**

\[
p(o\mid c)=\frac{\exp(\mathbf{u}_o^\top\mathbf{v}_c)}
{\sum_{w\in V}\exp(\mathbf{u}_w^\top\mathbf{v}_c)}.
\]

*Assumption:* a single vector per word; the denominator sums over the whole
vocabulary. The gradient

\[
\frac{\partial(-\log p(o\mid c))}{\partial\mathbf{u}_w}
=\bigl(p(w\mid c)-\mathbb{1}[w=o]\bigr)\mathbf{v}_c
\]

is nonzero for every word, which is why the full softmax costs \(O(|V|d)\).

**Negative sampling**

\[
\ell=
-\log\sigma(\mathbf{u}_o^\top\mathbf{v}_c)
-\sum_{k=1}^{K}\log\sigma(-\mathbf{u}_{w_k}^\top\mathbf{v}_c),
\qquad
w_k\sim P_n(w)\propto \operatorname{count}(w)^{3/4}.
\]

*Assumption:* positives from the data, negatives from a noise distribution. At
the optimum, \(\mathbf{u}_w^\top\mathbf{v}_c\approx
\operatorname{PMI}(w,c)-\log K\) when \(P_n=P\).

**Hierarchical softmax**

\[
p(w\mid c)=\prod_{j=1}^{L(w)-1}
\sigma\bigl(\pm\mathbf{u}_{n(w,j)}^\top\mathbf{v}_c\bigr).
\]

*Assumption:* words are leaves of a binary tree. Cost \(O(\log|V|)\), no
partition function.

## Transformer

**Scaled dot-product attention**

\[
\operatorname{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V})
=\operatorname{softmax}\!\left(
\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}
\right)\mathbf{V}.
\]

*Assumption:* the scaling keeps the logits' variance near 1 when query and key
components are independent with unit variance. Without it, softmax saturates
for large \(d_k\).

**Causal mask**

\[
M_{ij}=\begin{cases}0,&j\le i,\\-\infty,&j>i.\end{cases}
\]

The mask is added to the logits before the softmax, so future weights become
exactly zero.

**Multi-head**

\[
\operatorname{MultiHead}(\mathbf{X})
=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)\mathbf{W}_O.
\]

Each head has its own \(\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V\); the output
projection mixes the heads.

**RoPE**

\[
\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}
=
\begin{pmatrix}\cos\theta_i&-\sin\theta_i\\\sin\theta_i&\cos\theta_i\end{pmatrix}
\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix},
\qquad
\theta_i=pos\cdot\omega_i.
\]

The dot product of a rotated query and key depends only on their relative
position.

## Mixture of experts

**Top-k gating**

\[
\mathbf{y}=\sum_{i\in\mathcal{T}}\tilde p_i(\mathbf{x})F_i(\mathbf{x}),
\qquad
\tilde p_i=\frac{p_i}{\sum_{j\in\mathcal{T}}p_j}.
\]

**Load-balancing loss**

\[
\mathcal{L}_{\mathrm{aux}}
=
\alpha E\sum_{i=1}^{E}f_iP_i,
\qquad
f_i=\frac{1}{T}\sum_t\mathbb{1}[\arg\max p_{t,i}=i],
\quad
P_i=\frac{1}{T}\sum_t p_{t,i}.
\]

*Assumption:* \(f_i\) is treated as constant (the top-k index is discrete);
the gradient flows through \(P_i\). The loss is 1 when balanced and \(E\) when
all tokens go to one expert.

## Variational autoencoder

**ELBO**

\[
\log p_\theta(x)
\ge
\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
-
D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z)).
\]

*Derivation:* Jensen's inequality on
\(\log\mathbb{E}_q[p_\theta(x,z)/q_\phi(z\mid x)]\). The gap is
\(D_{\mathrm{KL}}(q_\phi(z\mid x)\|p_\theta(z\mid x))\).

**Gaussian KL**

\[
D_{\mathrm{KL}}\bigl(\mathcal{N}(\mu,\sigma^2)\|\mathcal{N}(0,1)\bigr)
=
\frac{1}{2}(\mu^2+\sigma^2-1-\log\sigma^2).
\]

**Reparameterisation**

\[
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,I).
\]

## Diffusion

**Forward marginal**

\[
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,I).
\]

**DDPM loss**

\[
\mathcal{L}=\mathbb{E}_{t,x_0,\epsilon}
\left[\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2\right].
\]

**Score relation**

\[
\nabla_{x_t}\log q(x_t\mid x_0)
=-\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}.
\]

## Flow matching

**Linear interpolant**

\[
x_t=(1-t)x_0+t x_1,
\qquad
u_t=x_1-x_0.
\]

**Conditional flow-matching loss**

\[
\mathcal{L}_{\mathrm{CFM}}
=
\mathbb{E}_{t,x_0,x_1}
\left[\|v_\theta(x_t,t)-(x_1-x_0)\|_2^2\right].
\]

*Why it works:* the squared-error optimum is the conditional expectation
\(v^*(x,t)=\mathbb{E}[x_1-x_0\mid x_t=x]\), which is the marginal velocity.

**Continuity equation**

\[
\frac{\partial p_t}{\partial t}
+\nabla\cdot(p_tv_t)=0.
\]

## Policy learning

**Policy gradient**

\[
\nabla_\theta J
=
\mathbb{E}_{\tau\sim\pi_\theta}
\left[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\hat A_t\right].
\]

**PPO clipped objective**

\[
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)},
\]

\[
\mathcal{L}^{\mathrm{CLIP}}
=
\mathbb{E}_t\left[
\min\left(r_t\hat A_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\right)
\right].
\]

**GAE**

\[
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),
\qquad
\hat A_t=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l}.
\]

**IQL expectile**

\[
L_2^\tau(u)=|\tau-\mathbb{1}(u<0)|u^2,
\qquad
\mathcal{L}_V=\mathbb{E}[L_2^\tau(Q_\phi(s,a)-V_\psi(s))].
\]

For \(\tau>0.5\), the value moves toward the upper expectile of \(Q\), which
approximates \(\max_a Q\) without querying unseen actions.

**Advantage-conditioned policy**

\[
I_t=\mathbb{1}[A^\pi(o_t,a_t)>\epsilon_\ell],
\qquad
\pi_\theta(a\mid o_t,\ell,I_t).
\]

The indicator is part of the input; the policy is trained by imitation, not by
a policy gradient.

## Roofline

\[
P=\min\left(P_{\mathrm{peak}},\,I\cdot B_{\mathrm{peak}}\right),
\qquad
I=\frac{F}{M}.
\]

The ridge point is \(I^*=P_{\mathrm{peak}}/B_{\mathrm{peak}}\). Below it the
kernel is memory-bound; above it, compute-bound.

## Adversarial examples

**FGSM**

\[
\delta=\epsilon\,\operatorname{sign}(\nabla_x\mathcal{L}(x)).
\]

*Derivation:* first-order Taylor expansion of the loss under
\(\|\delta\|_\infty\le\epsilon\).

**PGD**

\[
\delta_{t+1}=\Pi_\epsilon\left(\delta_t+\alpha\operatorname{sign}
(\nabla_\delta\mathcal{L}(f(x+\delta_t),y))\right).
\]

**Randomized smoothing certificate**

\[
R=\frac{\sigma}{2}\left(\Phi^{-1}(\underline{p_c})-\Phi^{-1}(\overline{p_{\ne c}})\right).
\]

## Backdoors

**BadNets**

\[
\min_\theta\;
\mathbb{E}_{\mathrm{clean}}\mathcal{L}(f(x),y)
+
\mathbb{E}_{\mathrm{poison}}\mathcal{L}(f(x\oplus t),y_t).
\]

**Neural Cleanse**

\[
m_t^*=\arg\min_m\;\mathcal{L}(f(x\oplus m),t)+\lambda\|m\|_1.
\]

A backdoored class needs an unusually small trigger; the anomaly index compares
the trigger norm across classes.

## Test-time training

**Inner update**

\[
g_t=\mathbf{k}_t^\top(\mathbf{k}_tW_{t-1}-\mathbf{v}_t),
\qquad
W_t=W_{t-1}-\eta_tg_t.
\]

**Outer recurrence**

\[
\frac{dW_t}{d\theta}
=
\left(I-\eta_t\frac{\partial g_t}{\partial W_{t-1}}\right)
\frac{dW_{t-1}}{d\theta}
-\eta_t\frac{\partial g_t}{\partial\theta}
-g_t\frac{\partial\eta_t}{\partial\theta}.
\]

For the quadratic inner loss,
\(\partial g_t/\partial W_{t-1}=\mathbf{k}_t^\top\mathbf{k}_t\), so the outer
gradient contains an inner Hessian.

## VLA and world-action models

**Action chunk policy**

\[
\pi_\theta(a_{t:t+H}\mid o_t,\ell).
\]

**Flow-matching action expert**

\[
a^{(\tau)}=(1-\tau)\epsilon+\tau a,
\qquad
\mathcal{L}_{\mathrm{FM}}
=
\mathbb{E}\left[\|v_\theta(a^{(\tau)},\tau,o,\ell)-(a-\epsilon)\|_2^2\right].
\]

**World-action factorisation**

\[
p(o_{t+1:t+H},a_{t:t+H}\mid\cdot)
=
p(o_{t+1:t+H}\mid\cdot)\,
p(a_{t:t+H}\mid o_{\le t+H},\cdot).
\]

The second factor is an inverse dynamics model. The factorisation is exact by
the chain rule; the modelling choice is which conditional gets the capacity.

## See also

- [Knowledge base index](README.md)
- [Word representation](foundations/word-representations.md)
- [Transformer](foundations/transformer.md)
- [Mixture of experts](multimodal/mixture-of-experts.md)
- [VAE and ELBO](generative-models/vae-and-elbo.md)
- [Diffusion and flow matching](generative-models/diffusion-and-flow-matching.md)
- [Policy learning](vla/policy-learning.md)
- [Roofline model](gpu/roofline-model.md)
- [Adversarial examples](security/adversarial-examples.md)
- [Poisoning and backdoors](security/poisoning-and-defenses.md)
- [Test-time training](foundations/test-time-training.md)
