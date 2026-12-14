# Variational autoencoders and the ELBO

**A variational autoencoder (VAE)** is a generative model that learns a latent
variable \(z\) and a decoder \(p_\theta(x\mid z)\), while approximating the
intractable posterior \(p_\theta(z\mid x)\) with an encoder
\(q_\phi(z\mid x)\). Training maximises the **evidence lower bound (ELBO)**, a
tractable lower bound on the log-likelihood of the data. The ELBO turns an
intractable integral into two terms that can be estimated by sampling: a
reconstruction term and a KL regulariser.

The derivation is the canonical example of variational inference and is used
well beyond image generation—for example in latent action models and
world models.

## Model

The generative process is

\[
z\sim p(z)=\mathcal{N}(0,I),
\qquad
x\sim p_\theta(x\mid z).
\]

<figure>
  <img src="../assets/figures/vae-arch.png" alt="Variational autoencoder architecture">
  <figcaption>Figure 1. A variational autoencoder. The encoder maps an input to a distribution over the latent space; the decoder reconstructs the input from a sample. Source: Kingma &amp; Welling (2013), via the original notes.</figcaption>
</figure>

The likelihood of a data point is

\[
p_\theta(x)=\int p_\theta(x\mid z)\,p(z)\,dz.
\tag{1}
\]

For a nonlinear decoder, this integral has no closed form. The true posterior

\[
p_\theta(z\mid x)=\frac{p_\theta(x\mid z)p(z)}{p_\theta(x)}
\]

is therefore also intractable, because its denominator is the same integral.

The encoder \(q_\phi(z\mid x)\) is introduced as a tractable approximation. In
a VAE it is usually a diagonal Gaussian:

\[
q_\phi(z\mid x)=\mathcal{N}\bigl(z;\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x))\bigr).
\]

## Derivation of the ELBO

Start from the log-likelihood and multiply the integrand by
\(q_\phi(z\mid x)/q_\phi(z\mid x)=1\):

\[
\log p_\theta(x)
=
\log\int p_\theta(x,z)\,dz
=
\log\int q_\phi(z\mid x)\,
\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\,dz.
\tag{2}
\]

Jensen's inequality states that for a concave function \(\log\),

\[
\log\mathbb{E}[Y]\ge\mathbb{E}[\log Y].
\]

Applying it with \(Y=p_\theta(x,z)/q_\phi(z\mid x)\), where \(z\) is drawn from
\(q_\phi\), gives

\[
\log p_\theta(x)
\ge
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}
\right].
\tag{3}
\]

The right-hand side is the ELBO, often written \(\mathcal{L}_{\mathrm{ELBO}}\).
Factor \(p_\theta(x,z)=p_\theta(x\mid z)p(z)\):

\[
\mathcal{L}_{\mathrm{ELBO}}
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log p_\theta(x\mid z)
+
\log p(z)
-
\log q_\phi(z\mid x)
\right].
\]

The last two terms combine into a KL divergence:

\[
\boxed{
\mathcal{L}_{\mathrm{ELBO}}
=
\mathbb{E}_{q_\phi(z\mid x)}
\bigl[\log p_\theta(x\mid z)\bigr]
-
D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\,\|\,p(z)\bigr)
}
\tag{4}
\]

The first term rewards reconstructions that assign high probability to the
data. The second term penalises an encoder that deviates from the prior. This is
the **reconstruction–regularisation trade-off** of the VAE.

## The gap is the posterior approximation error

The difference between the log-likelihood and the ELBO is exactly the KL
divergence between the approximate and true posteriors:

\[
\log p_\theta(x)-\mathcal{L}_{\mathrm{ELBO}}
=
D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\bigr)
\ge 0.
\tag{5}
\]

### Derivation

\[
\begin{aligned}
\log p_\theta(x)
&=
\mathbb{E}_{q_\phi}\left[\log p_\theta(x)\right]\\
&=
\mathbb{E}_{q_\phi}\left[
\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}
-
\log\frac{p_\theta(z\mid x)}{q_\phi(z\mid x)}
\right]\\
&=
\mathcal{L}_{\mathrm{ELBO}}
+
D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\|p_\theta(z\mid x)\bigr).
\end{aligned}
\]

Equation (5) follows by rearranging. The bound is tight when the encoder
recovers the true posterior. In practice it is not tight, which is why the
ELBO is a lower bound rather than the likelihood itself.

## Gaussian KL term

For the standard choice \(p(z)=\mathcal{N}(0,I)\) and a diagonal Gaussian
encoder, the KL term has a closed form. For one dimension with mean \(\mu\) and
standard deviation \(\sigma\),

\[
D_{\mathrm{KL}}
\bigl(\mathcal{N}(\mu,\sigma^2)\,\|\,\mathcal{N}(0,1)\bigr)
=
\frac{1}{2}
\left(
\mu^2+\sigma^2-1-\log\sigma^2
\right).
\tag{6}
\]

### Derivation

For one-dimensional Gaussians,

\[
D_{\mathrm{KL}}(q\|p)
=
\int q(z)\log\frac{q(z)}{p(z)}\,dz.
\]

With \(q=\mathcal{N}(\mu,\sigma^2)\) and \(p=\mathcal{N}(0,1)\),

\[
\log q(z)=-\frac{1}{2}\log(2\pi\sigma^2)-\frac{(z-\mu)^2}{2\sigma^2},
\]

\[
\log p(z)=-\frac{1}{2}\log(2\pi)-\frac{z^2}{2}.
\]

Subtract and take expectations, using
\(\mathbb{E}_q[z]=\mu\) and
\(\mathbb{E}_q[(z-\mu)^2]=\sigma^2\):

\[
\mathbb{E}_q[\log q-\log p]
=
-\frac{1}{2}\log\sigma^2
-\frac{1}{2}
+\frac{1}{2}\mathbb{E}_q[z^2].
\]

Since \(\mathbb{E}_q[z^2]=\mu^2+\sigma^2\),

\[
D_{\mathrm{KL}}
=
-\frac{1}{2}\log\sigma^2-\frac{1}{2}
+\frac{1}{2}(\mu^2+\sigma^2),
\]

which is equation (6). Summing over dimensions gives the full KL.

## Reparameterisation trick

The expectation in equation (4) is over \(z\sim q_\phi(z\mid x)\), and \(\phi\)
appears in the distribution being sampled. A naive sample would block the
gradient. The **reparameterisation trick** writes the sample as a deterministic
function of \(\phi\) and an independent noise variable:

\[
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,I).
\tag{7}
\]

Now \(z\) is a differentiable function of \(\mu_\phi\) and \(\sigma_\phi\), and
the gradient can pass through the sample. This is what makes the VAE trainable
with ordinary backpropagation.

## Training objective

In practice the expectation is estimated with one sample (or a few) per data
point:

\[
\widehat{\mathcal{L}}
=
\log p_\theta(x\mid z)
-
\frac{1}{2}\sum_{j=1}^{d}
\left(
\mu_j^2+\sigma_j^2-1-\log\sigma_j^2
\right).
\tag{8}
\]

For images, the reconstruction term is often a Gaussian likelihood, which makes
it proportional to mean squared error:

\[
\log p_\theta(x\mid z)
=
-\frac{1}{2\sigma^2}\|x-\hat{x}\|_2^2+\text{const}.
\]

For binary images, it is a Bernoulli likelihood and the term is binary
cross-entropy.

## Variants and extensions

- **β-VAE** (Higgins et al., 2017): multiply the KL term by \(\beta>1\) to
  encourage disentangled latents. This trades reconstruction quality for
  independence.
- **Conditional VAE:** condition the encoder and decoder on a label or context
  \(c\), giving \(q_\phi(z\mid x,c)\) and \(p_\theta(x\mid z,c)\).
- **VQ-VAE:** replace the continuous latent with a discrete codebook entry and
  train with a straight-through estimator. The action codecs in VLA models are
  close relatives.
- **Hierarchical VAE:** use multiple latent levels to model structure at
  different time scales.

## See also

- [Diffusion and flow matching](diffusion-and-flow-matching.md)
- [VLA architectures](../vla/vla-architectures.md)
- [Wikipedia: Variational autoencoder](https://en.wikipedia.org/wiki/Variational_autoencoder)
- [Wikipedia: Evidence lower bound](https://en.wikipedia.org/wiki/Evidence_lower_bound)

## References

1. Kingma, D. P., & Welling, M. (2013). *Auto-Encoding Variational Bayes.*
   ICLR.
2. Rezende, D. J., Mohamed, S., & Wierstra, D. (2014). *Stochastic
   Backpropagation and Approximate Inference in Deep Generative Models.* ICML.
3. Higgins, I., et al. (2017). *beta-VAE: Learning Basic Visual Concepts with a
   Constrained Variational Framework.* ICLR.
4. van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). *Neural Discrete
   Representation Learning.* NeurIPS.
5. Blei, D. M., Kucukelbir, A., & McAuliffe, J. D. (2017). *Variational
   Inference: A Review for Statisticians.* JASA.
