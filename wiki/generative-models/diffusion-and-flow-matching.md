# Diffusion and flow matching

**Diffusion models** and **flow-matching models** are generative models that
learn to transform a simple noise distribution into a data distribution by
integrating a differential equation. Diffusion models were introduced by Sohl-
Dickstein et al. (2015) and popularised by DDPM (Ho et al., 2020); flow
matching (Lipman et al., 2023; Liu et al., 2023) is a closely related framework
that regresses a velocity field directly and often trains faster.

Both are used as the action head in vision-language-action models, where the
"data" is a chunk of continuous robot actions, and as the video backbone in
world-action models. The derivations below explain where the training targets
come from.

## Diffusion models

### Forward process

<figure>
  <img src="../assets/figures/ddpm-process.png" alt="Diffusion forward and reverse process">
  <figcaption>Figure 1. The diffusion forward process gradually adds noise; the reverse process learns to denoise. Source: Ho et al. (2020), via Lilian Weng's diffusion-model notes.</figcaption>
</figure>

Let \(x_0\) be a data point. The forward process adds Gaussian noise over
\(T\) steps:

\[
q(x_t\mid x_{t-1})
=
\mathcal{N}\!\left(
x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_t I
\right),
\tag{1}
\]

where \(\beta_t\in(0,1)\) is the noise schedule. Because Gaussians compose, the
marginal at step \(t\) has a closed form:

\[
q(x_t\mid x_0)
=
\mathcal{N}\!\left(
x_t;\sqrt{\bar{\alpha}_t}\,x_0,
(1-\bar{\alpha}_t)I
\right),
\qquad
\alpha_t=1-\beta_t,\quad
\bar{\alpha}_t=\prod_{s=1}^{t}\alpha_s.
\tag{2}
\]

Equivalently,

\[
x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,I).
\tag{3}
\]

### Reverse process and the simple loss

The reverse process is also Gaussian if the forward noise is small:

\[
p_\theta(x_{t-1}\mid x_t)
=
\mathcal{N}\!\left(
x_{t-1};\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)
\right).
\tag{4}
\]

Training maximises the ELBO of \(\log p_\theta(x_0)\). After cancelling
constants, the DDPM objective can be written as a noise-prediction loss:

\[
\boxed{
\mathcal{L}_{\mathrm{DDPM}}
=
\mathbb{E}_{t,x_0,\epsilon}
\left[
\left\|
\epsilon-\epsilon_\theta(x_t,t)
\right\|_2^2
\right]
}
\tag{5}
\]

with \(x_t\) given by equation (3). The network is asked to recover the noise
that was added, which is equivalent to predicting the score of the noisy
distribution.

<figure>
  <img src="../assets/figures/unet.png" alt="U-Net denoising architecture">
  <figcaption>Figure 2. A U-Net denoiser. The encoder downsamples, the decoder upsamples, and skip connections preserve spatial detail. Source: Ronneberger et al. (2015), via Lilian Weng's diffusion-model notes.</figcaption>
</figure>

### Why noise prediction is score prediction

For the Gaussian marginal (2), the score is

\[
\nabla_{x_t}\log q(x_t\mid x_0)
=
-\frac{x_t-\sqrt{\bar{\alpha}_t}x_0}{1-\bar{\alpha}_t}
=
-\frac{\epsilon}{\sqrt{1-\bar{\alpha}_t}}.
\tag{6}
\]

Therefore a noise predictor \(\epsilon_\theta(x_t,t)\) gives a score estimate

\[
s_\theta(x_t,t)
=
-\frac{\epsilon_\theta(x_t,t)}{\sqrt{1-\bar{\alpha}_t}}.
\tag{7}
\]

The two parameterisations differ only by a known scale. This equivalence is the
bridge between denoising diffusion and score-based generative modelling (Song &
Ermon, 2019).

### Sampling

The reverse step with the predicted noise is

\[
x_{t-1}
=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}
\epsilon_\theta(x_t,t)
\right)
+\sigma_t z,
\qquad
z\sim\mathcal{N}(0,I),
\tag{8}
\]

where \(\sigma_t\) controls the injected noise. Setting \(\sigma_t=0\) gives a
deterministic sampler (DDIM, Song et al., 2021), which can use fewer steps and
is often preferred for real-time control.

## Flow matching

### Continuous-time view

A flow model defines an ordinary differential equation

\[
\frac{d x_t}{d t}=v_\theta(x_t,t),
\qquad
x_0\sim p_0,
\tag{9}
\]

where \(p_0\) is a simple distribution (usually standard Gaussian) and
\(p_1\) is the data distribution. Integrating from \(t=0\) to \(t=1\) transports
samples from noise to data.

If \(p_t\) is the density of \(x_t\), conservation of probability gives the
**continuity equation**

\[
\frac{\partial p_t(x)}{\partial t}
+
\nabla\cdot\bigl(p_t(x)\,v_t(x)\bigr)=0.
\tag{10}
\]

Flow matching learns \(v_t\) so that this equation holds for a prescribed
probability path.

### Conditional path and target velocity

The simplest path connects a noise sample \(x_0\) to a data sample \(x_1\) by
linear interpolation:

\[
x_t=(1-t)x_0+t x_1,
\qquad
t\in[0,1].
\tag{11}
\]

Differentiating with respect to \(t\),

\[
\frac{d x_t}{d t}=x_1-x_0.
\tag{12}
\]

The conditional velocity is therefore constant along the path.

<figure>
  <img src="../assets/figures/flow-vectorfield.png" alt="A simple probability path from a Gaussian to a data point">
  <figcaption>Figure 3. A simple probability path that transports a Gaussian \(p_0\) to a data point \(x_1\). Flow matching learns the velocity field that moves samples along this path. Source: Lipman et al. (2023), Figure 2.</figcaption>
</figure>

The conditional flow-matching loss is

\[
\boxed{
\mathcal{L}_{\mathrm{CFM}}
=
\mathbb{E}_{t,x_0,x_1}
\left[
\left\|
v_\theta(x_t,t)-(x_1-x_0)
\right\|_2^2
\right].
}
\tag{13}
\]

In the convention used in some video and robot papers, \(t=0\) is data and
\(t=1\) is noise:

\[
x_t=(1-t)x_1+t\epsilon,
\qquad
u_t=\epsilon-x_1.
\tag{14}
\]

The sign of the target flips, but the construction is the same.

### Why regressing on \(x_1-x_0\) learns the marginal velocity

The loss (13) is minimised pointwise by the conditional expectation:

\[
v^*(x,t)
=
\mathbb{E}\bigl[x_1-x_0\mid x_t=x\bigr].
\tag{15}
\]

This is the standard property of squared error: for any random variable \(Y\)
and conditioning variable \(X\),

\[
\arg\min_{f}\mathbb{E}\bigl[(Y-f(X))^2\bigr]
=
\mathbb{E}[Y\mid X].
\]

The conditional expectation is exactly the marginal velocity that transports
\(p_t\). Intuitively, many pairs \((x_0,x_1)\) pass through the same point
\(x_t\); the model averages their directions, and that average is the direction
in which the marginal density moves.

### Gaussian paths and the score connection

A general Gaussian path can be written as

\[
x_t=\alpha_t x_1+\sigma_t\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,I).
\tag{16}
\]

Its velocity is

\[
v_t(x)=\dot{\alpha}_t x_1+\dot{\sigma}_t\epsilon.
\]

Substituting \(x_1=(x-\sigma_t\epsilon)/\alpha_t\) and using
\(\epsilon=-\sigma_t\nabla\log p_t(x)\) gives

\[
v_t(x)
=
\frac{\dot{\alpha}_t}{\alpha_t}x
+
\left(
\frac{\dot{\alpha}_t\sigma_t^2}{\alpha_t}
-\sigma_t\dot{\sigma}_t
\right)
\nabla\log p_t(x).
\tag{17}
\]

Thus a velocity field and a score field are two representations of the same
probability path. Diffusion models usually learn the score (through noise
prediction); flow models learn the velocity directly.

### Sampling

The simplest sampler is Euler integration:

\[
x_{t+\Delta t}
=
x_t+\Delta t\,v_\theta(x_t,t).
\tag{18}
\]

Starting at \(x_0\sim\mathcal{N}(0,I)\) and integrating to \(t=1\) produces a
sample. Higher-order solvers (Heun, Runge–Kutta) reduce the number of function
evaluations. Because the ODE is deterministic, the number of steps can be
traded against sample quality.

<figure>
  <img src="../assets/figures/diffusion-example.png" alt="Forward and reverse diffusion trajectories on a 2D spiral">
  <figcaption>Figure 4. A 2D diffusion process. The forward trajectory turns a spiral distribution into Gaussian noise; the learned reverse trajectory recovers it; the bottom row shows the drift term. Source: Sohl-Dickstein et al. (2015), via Lilian Weng's diffusion-model notes.</figcaption>
</figure>

## Rectified flow and one-step generation

The linear interpolant (11) is not guaranteed to produce straight trajectories
under the learned marginal velocity. **Rectified flow** (Liu et al., 2023)
straightens them iteratively:

1. Train \(v_\theta\) on pairs \((x_0,x_1)\).
2. Generate new pairs by integrating the learned ODE.
3. Retrain on the generated pairs (reflow).
4. Repeat.

Straighter paths are easier to integrate and can be distilled into a one-step
or few-step generator. **Consistency models** (Song et al., 2023) take a
different route: they train a function \(f_\theta(x_t,t)\) that maps any point
on the trajectory directly to the endpoint \(x_1\), with the consistency loss

\[
\mathcal{L}_{\mathrm{cons}}
=
\mathbb{E}_{t,x_t}
\left[
d\bigl(f_\theta(x_t,t),f_{\theta^-}(x_{t-\Delta t},t-\Delta t)\bigr)
\right],
\tag{19}
\]

where \(\theta^-\) is an exponential-moving-average target. At inference, one
evaluation of \(f_\theta(x_0,0)\) produces a sample.

## Applications

- **Image and video generation:** DiT (Peebles & Xie, 2023) replaces the U-Net
  with a Transformer and trains with diffusion or flow matching; Wan and
  similar video models use flow matching over spatiotemporal latents.

<figure>
  <img src="../assets/figures/dit-arch.svg" alt="Diffusion Transformer architecture">
  <figcaption>Figure 5. The Diffusion Transformer (DiT) replaces the U-Net with a Transformer over latent patches and conditions on the timestep and class label. Source: Peebles &amp; Xie (2023), Figure 3.</figcaption>
</figure>
- **Robot action generation:** diffusion policy (Chi et al., 2023) and flow
  policy (Black et al., 2024) generate a chunk of continuous actions
  conditioned on observations.
- **World-action models:** the video backbone and the action head can share a
  flow-matching objective, with separate or shared timesteps.

## See also

- [Variational autoencoders and the ELBO](vae-and-elbo.md)
- [VLA architectures](../vla/vla-architectures.md)
- [World-action models](../vla/world-action-models.md)
- [Wikipedia: Diffusion model](https://en.wikipedia.org/wiki/Diffusion_model)
- [Wikipedia: Flow matching](https://en.wikipedia.org/wiki/Flow_matching)

## References

1. Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015).
   *Deep Unsupervised Learning using Nonequilibrium Thermodynamics.* ICML.
2. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic
   Models.* NeurIPS.
3. Song, Y., & Ermon, S. (2019). *Generative Modeling by Estimating Gradients of
   the Data Distribution.* NeurIPS.
4. Song, J., Meng, C., & Ermon, S. (2021). *Denoising Diffusion Implicit
   Models.* ICLR.
5. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023).
   *Flow Matching for Generative Modeling.* ICLR.
6. Liu, X., Gong, C., & Liu, Q. (2023). *Flow Straight and Fast: Learning to
   Generate and Transfer Data with Rectified Flow.* ICLR.
7. Albergo, M. S., & Vanden-Eijnden, E. (2023). *Building Normalizing Flows with
   Stochastic Interpolants.* ICLR.
8. Song, Y., Dhariwal, P., Chen, M., & Sutskever, I. (2023). *Consistency
   Models.* ICML.
9. Peebles, W., & Xie, S. (2023). *Scalable Diffusion Models with Transformers.*
   ICCV.
10. Chi, C., et al. (2023). *Diffusion Policy: Visuomotor Policy Learning via
    Action Diffusion.* RSS.
