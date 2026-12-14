# Adversarial examples

**An adversarial example** is an input that has been deliberately perturbed to
cause a model to make a mistake, while remaining close to the original input
under a chosen metric. The perturbation is usually small in \(\ell_p\) norm and
imperceptible to a human. Adversarial examples were popularised by Szegedy et
al. (2014) and Goodfellow et al. (2015); they are the technical foundation of
many integrity attacks on multimodal models.

This article derives the fast gradient sign method (FGSM), projected gradient
descent (PGD), and the main transferability enhancements, then covers patches,
universal perturbations, generative attacks, and certified defences.

## Threat model

Let \(f_\theta\) be a classifier or MLLM, \(x\) a clean input, and \(y\) the true
label. An \(\ell_p\)-bounded attacker solves

\[
\max_{\delta}\;
\mathcal{L}\bigl(f_\theta(x+\delta),y\bigr)
\quad
\text{s.t.}\quad
\|\delta\|_p\le\epsilon.
\tag{1}
\]

For a targeted attack, replace the maximisation with minimisation of the loss
for a target class \(y_{\text{target}}\). The attacker may be white-box (full
gradients), gray-box (a surrogate), or black-box (queries or transfer only).

The constraint matters. An unbounded perturbation can always change the
prediction; the interesting question is whether a **small** change can. The
\(\ell_\infty\) ball limits every pixel; the \(\ell_2\) ball limits the total
energy; the \(\ell_0\) ball limits the number of changed pixels.

## FGSM

Assume the loss is approximately linear in a small neighbourhood of \(x\). The
first-order Taylor expansion is

\[
\mathcal{L}(x+\delta)
\approx
\mathcal{L}(x)+\nabla_x\mathcal{L}(x)^\top\delta.
\tag{2}
\]

To maximise the loss subject to \(\|\delta\|_\infty\le\epsilon\), choose
\(\delta\) aligned with the gradient and saturate the constraint:

\[
\boxed{
\delta=\epsilon\,\operatorname{sign}\bigl(\nabla_x\mathcal{L}(x)\bigr),
\qquad
x_{\mathrm{adv}}=x+\delta.
}
\tag{3}
\]

### Why the sign

For \(\|\delta\|_\infty\le\epsilon\), each coordinate satisfies
\(|\delta_i|\le\epsilon\). The linear term is maximised by setting
\(\delta_i=\epsilon\) when the gradient is positive and \(\delta_i=-\epsilon\)
when it is negative. That is exactly \(\epsilon\,\operatorname{sign}(\nabla_i)\).
The \(\ell_2\) version uses the normalised gradient:

\[
\delta=\epsilon\,\frac{\nabla_x\mathcal{L}(x)}
{\|\nabla_x\mathcal{L}(x)\|_2}.
\]

FGSM is a one-step attack. It is fast but often weak, because the linear
approximation is only local and the gradient can point in a direction that is
not optimal after the softmax saturates.

## PGD

Projected gradient descent (Madry et al., 2018) iterates FGSM and projects back
into the \(\epsilon\)-ball after each step:

\[
\delta_{t+1}
=
\Pi_{\epsilon}
\Bigl(
\delta_t+\alpha\,\operatorname{sign}
\bigl(\nabla_\delta\mathcal{L}(f_\theta(x+\delta_t),y)\bigr)
\Bigr),
\tag{4}
\]

where \(\Pi_\epsilon\) clips each coordinate to \([-\epsilon,\epsilon]\) (for
\(\ell_\infty\)) and \(\alpha\) is the step size. The iteration usually starts
from random noise inside the ball and runs for 10–40 steps.

PGD is a stronger attack because it can follow a curved loss surface and escape
the immediate linear neighbourhood. It is also the standard inner maximisation
in adversarial training. The trade-off is compute: each step requires a
forward and backward pass.

### Random restarts

The PGD objective is non-convex. A single run can get stuck. Random restarts
initialise several perturbations and keep the one with the highest loss. This
improves the estimate of the worst-case loss at the cost of more compute.

## Transferability enhancements

A perturbation optimised on one model often transfers to another. The following
methods improve transfer by making the gradient less overfitted to the
surrogate.

### MI-FGSM

Momentum accumulates past gradients:

\[
g_{t+1}
=
\mu g_t+
\frac{\nabla_\delta\mathcal{L}}
{\|\nabla_\delta\mathcal{L}\|_1},
\qquad
\delta_{t+1}
=
\delta_t+
\alpha\,\operatorname{sign}(g_{t+1}).
\tag{5}
\]

The momentum term smooths the update direction and helps escape local maxima.
It is the same idea as momentum in optimisation, applied to the attack.

### DI-FGSM

Input diversity randomly resizes and pads the input before computing the
gradient:

\[
x'=\operatorname{random\_resize\_pad}(x).
\]

The perturbation is then optimised on \(x'\). This simulates the transformations
a transferred input may undergo and reduces overfitting to exact pixel
positions.

### TI-FGSM

Translation-invariant FGSM convolves the gradient with a Gaussian kernel:

\[
\nabla_x\mathcal{L}\leftarrow
\mathbf{K}*\nabla_x\mathcal{L},
\]

where \(\mathbf{K}\) is a Gaussian blur kernel. The result is a perturbation
that is less sensitive to small translations, which is important when the
target model's preprocessing differs from the surrogate's.

### Admix

Admix mixes the current image with other images before computing the gradient:

\[
x'=\eta x+(1-\eta)x',
\qquad
x'\sim\mathcal{D}.
\]

The gradient is averaged over a neighbourhood of images, which improves
generalisation to unseen inputs.

## Adversarial patches

An \(\ell_p\)-bounded perturbation changes every pixel slightly. A patch changes
a small region substantially and can be printed and placed in the physical
world. The attacker learns a patch \(p\) that can be overlaid at any location:

\[
\max_{p}\;
\mathbb{E}_{(x,\text{loc})}
\left[
\mathcal{L}\bigl(f(x\oplus_{\text{loc}}p),y_{\text{target}}\bigr)
\right],
\tag{6}
\]

where \(\oplus_{\text{loc}}\) pastes the patch at location \(\text{loc}\). The
expectation is over images and locations, so the patch is input-independent and
location-independent.

Patches are used in multimodal attacks because they survive compression,
resizing, and camera capture better than per-pixel noise. They are also easy to
detect if the defender knows what to look for, which motivates natural-looking
or scene-coherent patches.

## Universal adversarial perturbations

A universal adversarial perturbation (UAP) is a single \(\delta\) that fools
many inputs:

\[
\min_{\delta}\;\|\delta\|_2
\quad
\text{s.t.}\quad
f(x+\delta)\ne f(x)
\text{ for most } x\in\mathcal{D}.
\tag{7}
\]

UAPs reveal that models have **shared vulnerable directions**: the same small
change affects a large fraction of the data distribution. This is the same
phenomenon that makes transfer attacks work.

## Generative attacks

Instead of optimising a perturbation per input, train a generator
\(G_\phi\) that outputs one:

\[
\delta=G_\phi(x),
\qquad
x_{\mathrm{adv}}=x+\delta,
\qquad
\|\delta\|_\infty\le\epsilon.
\tag{8}
\]

The generator is trained on a surrogate model with the attack loss plus a
regulariser that keeps the perturbation in range:

\[
\max_\phi\;
\mathbb{E}_{x}
\left[
\mathcal{L}\bigl(f(x+G_\phi(x)),y\bigr)
-
\lambda\,\mathcal{R}(G_\phi(x))
\right].
\tag{9}
\]

At inference, the generator can attack a black-box model without access to its
gradients. The trade-off is that the generator may overfit the surrogate; input
diversity, ensembles, and frequency-domain losses are used to improve transfer.

## Defences

### Adversarial training

The standard defence is to train on worst-case examples:

\[
\min_\theta\;
\mathbb{E}_{(x,y)}
\left[
\max_{\|\delta\|\le\epsilon}
\mathcal{L}\bigl(f_\theta(x+\delta),y\bigr)
\right].
\tag{10}
\]

The inner maximisation is usually PGD. The resulting model is robust to the
attack used in training, but robustness does not automatically transfer to
other norms or threat models. Adversarial training is also expensive and can
reduce clean accuracy.

### TRADES

TRADES (Zhang et al., 2019) makes the accuracy–robustness trade-off explicit:

\[
\min_\theta\;
\mathbb{E}_{x}
\left[
\underbrace{\mathcal{L}\bigl(f_\theta(x),y\bigr)}_{\text{natural accuracy}}
+
\beta\,
\underbrace{D_{\mathrm{KL}}
\bigl(f_\theta(x)\,\|\,f_\theta(x+\delta)\bigr)}_{\text{robustness}}
\right].
\tag{11}
\]

The KL term encourages the prediction on the adversarial input to match the
prediction on the clean input. The coefficient \(\beta\) controls the trade-off.

### Randomized smoothing

Randomized smoothing converts a base classifier into a certified one. At
inference, add Gaussian noise \(\mathcal{N}(0,\sigma^2I)\) and take the majority
vote:

\[
g(x)=\arg\max_c\;
P\bigl(f(x+\epsilon)=c\bigr),
\qquad
\epsilon\sim\mathcal{N}(0,\sigma^2I).
\]

If the probability of the top class is \(\underline{p_c}\) and the runner-up is
\(\overline{p_{\ne c}}\), the certified \(\ell_2\) radius is

\[
R=
\frac{\sigma}{2}
\left(
\Phi^{-1}(\underline{p_c})
-
\Phi^{-1}(\overline{p_{\ne c}})
\right),
\tag{12}
\]

where \(\Phi^{-1}\) is the inverse Gaussian CDF. Within radius \(R\), no
perturbation can change the smoothed prediction. The guarantee is probabilistic
and applies to the smoothed classifier, not to the base model.

### Feature squeezing and input validation

Feature squeezing reduces the input's precision (bit depth, smoothing) and
compares the prediction before and after. A large change suggests an adversarial
input. The defence is cheap and requires no retraining, but an adaptive attacker
can optimise through the squeezing operation.

## See also

- [MLLM security: overview](mllm-security.md)
- [Jailbreak and prompt injection](jailbreak-and-injection.md)
- [Poisoning and backdoors](poisoning-and-defenses.md)
- [Wikipedia: Adversarial machine learning](https://en.wikipedia.org/wiki/Adversarial_machine_learning)
- [Wikipedia: Fast gradient sign method](https://en.wikipedia.org/wiki/Fast_gradient_sign_method)

## References

1. Szegedy, C., et al. (2014). *Intriguing Properties of Neural Networks.* ICLR.
2. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). *Explaining and
   Harnessing Adversarial Examples.* ICLR.
3. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018).
   *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR.
4. Dong, Y., et al. (2018). *Boosting Adversarial Attacks with Momentum.* CVPR.
5. Xie, C., et al. (2019). *Improving Transferability of Adversarial Examples
   with Input Diversity.* CVPR.
6. Dong, Y., et al. (2019). *Evading Defenses to Transferable Adversarial
   Examples by Translation-Invariant Attacks.* CVPR.
7. Brown, T. B., Mané, D., Roy, A., Abadi, M., & Gilmer, J. (2017).
   *Adversarial Patch.* arXiv:1712.09665.
8. Moosavi-Dezfooli, S.-M., Fawzi, A., Fawzi, O., & Frossard, P. (2017).
   *Universal Adversarial Perturbations.* CVPR.
9. Cohen, J., Rosenfeld, E., & Kolter, J. Z. (2019). *Certified Adversarial
   Robustness via Randomized Smoothing.* ICML.
10. Zhang, H., et al. (2019). *Theoretically Principled Trade-off between
    Robustness and Accuracy.* ICML.
