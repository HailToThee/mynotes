# Policy learning

**Policy learning** is the problem of finding a mapping from states to actions
that maximises expected return. In robot learning the state is a multimodal
observation, the action is continuous, and the data is expensive. The field
therefore combines imitation learning (behaviour cloning, diffusion policy),
offline reinforcement learning (IQL, conservative Q-learning), on-policy
optimisation (PPO, GAE), and distillation for real-time deployment.

This article derives the objectives used in π0.6-RECAP and RL-100, with the
goal of showing how each formula follows from the previous one.

## Markov decision process

A Markov decision process (MDP) is a tuple
\((\mathcal{S},\mathcal{A},P,r,\gamma)\):

- \(\mathcal{S}\): states,
- \(\mathcal{A}\): actions,
- \(P(s'\mid s,a)\): transition distribution,
- \(r(s,a)\): reward,
- \(\gamma\in[0,1)\): discount factor.

A policy \(\pi_\theta(a\mid s)\) induces a distribution over trajectories
\(\tau=(s_0,a_0,r_0,s_1,\ldots)\). The objective is

\[
J(\theta)
=
\mathbb{E}_{\tau\sim p_\theta}
\left[
\sum_{t=0}^{T}\gamma^t r_t
\right].
\tag{1}
\]

The state-action value and value functions are

\[
Q^\pi(s,a)
=
\mathbb{E}_\pi
\left[
\sum_{t=0}^{\infty}\gamma^t r_t\mid s_0=s,a_0=a
\right],
\qquad
V^\pi(s)=\mathbb{E}_{a\sim\pi}[Q^\pi(s,a)].
\]

The advantage \(A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)\) measures how much better an
action is than the policy's average action in that state.

## Behaviour cloning

The simplest policy-learning method treats demonstrations
\(\mathcal{D}=\{(s_i,a_i)\}\) as supervised data and minimises

\[
\mathcal{L}_{\mathrm{BC}}(\theta)
=
-\mathbb{E}_{(s,a)\sim\mathcal{D}}
\bigl[\log\pi_\theta(a\mid s)\bigr].
\tag{2}
\]

For continuous actions, a Gaussian policy gives

\[
\pi_\theta(a\mid s)
=
\mathcal{N}\bigl(a;\mu_\theta(s),\sigma_\theta^2(s)\bigr),
\]

and the negative log-likelihood is a weighted squared error. Behaviour cloning
is off-policy and stable, but it suffers from **distribution shift**: a small
error takes the policy to a state not represented in the demonstrations, where
it has no supervision. DAgger addresses this by querying an expert on the
policy's own states; it is expensive for real robots.

### Diffusion policy

Diffusion policy models the action distribution with a denoising network. Given
a demonstration action \(a\) and observation \(s\),

\[
a_k=\sqrt{\bar{\alpha}_k}a+\sqrt{1-\bar{\alpha}_k}\epsilon,
\]

\[
\mathcal{L}_{\mathrm{diff}}
=
\mathbb{E}_{k,\epsilon,(s,a)}
\left[
\left\|
\epsilon-\epsilon_\theta(a_k,k,s)
\right\|_2^2
\right].
\tag{3}
\]

<figure>
  <img src="../assets/figures/diffusion-policy.png" alt="Diffusion policy observation and action representation">
  <figcaption>Figure 1. Diffusion policy represents the action distribution with a denoising network conditioned on observation history. Source: Chi et al. (2023), Figure 2.</figcaption>
</figure>

At inference, start from noise and run the reverse process. The multimodal
action distribution is represented naturally: different noise samples can lead
to different modes (e.g. grasp left or right).

## Policy gradient

Differentiating equation (1) with respect to \(\theta\) gives the
**policy-gradient theorem**:

\[
\nabla_\theta J(\theta)
=
\mathbb{E}_{\tau\sim p_\theta}
\left[
\sum_{t=0}^{T}
\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,
\hat{A}_t
\right],
\tag{4}
\]

where \(\hat{A}_t\) is an estimate of the advantage. The logarithm appears
because

\[
\nabla_\theta p_\theta(\tau)
=
p_\theta(\tau)\,
\nabla_\theta\log p_\theta(\tau),
\]

and the transition probabilities do not depend on \(\theta\), so only the
policy terms survive.

The estimator is unbiased but has high variance. Two standard variance
reductions are:

- **Baseline:** subtract a state-dependent value \(V(s_t)\) from the return.
  This does not change the expectation because
  \(\mathbb{E}_{a\sim\pi}[\nabla\log\pi(a|s)]=0\).
- **Generalised advantage estimation (GAE):** exponentially weight the TD
  residuals.

## PPO

Proximal policy optimisation (Schulman et al., 2017) is an on-policy method
that limits how far the new policy can move from the old one. Let

\[
r_t(\theta)
=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}
\tag{5}
\]

be the probability ratio. The clipped objective is

\[
\boxed{
\mathcal{L}^{\mathrm{CLIP}}(\theta)
=
\mathbb{E}_t
\left[
\min\left(
r_t(\theta)\hat{A}_t,\;
\operatorname{clip}\bigl(r_t(\theta),1-\epsilon,1+\epsilon\bigr)\hat{A}_t
\right)
\right].
}
\tag{6}
\]

### Why clipping works

If \(\hat{A}_t>0\), the objective increases with \(r_t\). The min and the clip
stop the incentive once \(r_t>1+\epsilon\): further increasing the probability
of a good action gives no additional reward. If \(\hat{A}_t<0\), the objective
increases as \(r_t\) decreases; the clip stops the incentive once
\(r_t<1-\epsilon\). The result is a pessimistic lower bound on the unclipped
objective, which keeps the update inside a trust region without solving a
constrained optimisation problem.

<figure>
  <img src="../assets/figures/ppo-clip.svg" alt="PPO clipped objective for positive and negative advantage">
  <figcaption>Figure 2. The PPO clipped objective. The flat regions remove the incentive to move the probability ratio outside \([1-\epsilon,1+\epsilon]\).</figcaption>
</figure>

The full PPO loss usually adds a value loss and an entropy bonus:

\[
\mathcal{L}
=
-\mathcal{L}^{\mathrm{CLIP}}
+
c_1\mathcal{L}_V
-
c_2\mathcal{H}[\pi_\theta].
\tag{7}
\]

## GAE

The TD residual at time \(t\) is

\[
\delta_t^V
=
r_t+\gamma V(s_{t+1})-V(s_t).
\tag{8}
\]

The generalised advantage estimate is an exponentially weighted sum:

\[
\boxed{
\hat{A}_t^{\mathrm{GAE}(\gamma,\lambda)}
=
\sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta_{t+l}^V.
}
\tag{9}
\]

### Derivation

The definition (9) satisfies the recursion

\[
\hat{A}_t
=
\delta_t+\gamma\lambda\,\hat{A}_{t+1}.
\]

Unrolling it gives the weighted sum in (9). The two limits are instructive.

For \(\lambda=0\),

\[
\hat{A}_t=\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),
\]

which is the one-step TD estimate: low variance, but biased by the value
function's error.

For \(\lambda=1\), the value terms telescope:

\[
\begin{aligned}
\hat{A}_t
&=
r_t+\gamma V(s_{t+1})-V(s_t)\\
&\quad+\gamma\bigl(r_{t+1}+\gamma V(s_{t+2})-V(s_{t+1})\bigr)
+\cdots\\
&=
\sum_{l=0}^{\infty}\gamma^l r_{t+l}-V(s_t),
\end{aligned}
\]

which is the Monte Carlo return minus a baseline: unbiased for the true return,
but high variance. Intermediate \(\lambda\) interpolates between the two, and
the product \(\gamma\lambda\) controls how quickly the weights decay.

## Offline RL: IQL

Offline RL learns from a fixed dataset without interacting with the
environment. The danger is **extrapolation error**: the policy may query
\(Q(s,a)\) for actions not in the data, where the estimate is unreliable.
IQL (Kostrikov et al., 2021) avoids querying unseen actions by fitting the
value function directly from the dataset.

The value loss is an expectile regression:

\[
\mathcal{L}_V(\psi)
=
\mathbb{E}_{(s,a)\sim\mathcal{D}}
\left[
L_2^\tau\bigl(Q_\phi(s,a)-V_\psi(s)\bigr)
\right],
\tag{10}
\]

\[
L_2^\tau(u)
=
|\tau-\mathbb{1}(u<0)|\,u^2.
\tag{11}
\]

For \(u<0\), the weight is \(1-\tau\); for \(u>0\), the weight is \(\tau\).
With \(\tau=0.5\), this is ordinary squared error. With \(\tau>0.5\), positive
errors are penalised more, so \(V\) moves toward the upper expectile of \(Q\).
As \(\tau\to 1\), the expectile approaches the maximum, which approximates
\(\max_a Q(s,a)\) without explicitly querying unseen actions.

The Q loss is

\[
\mathcal{L}_Q(\phi)
=
\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}
\left[
\left(
r+\gamma V_\psi(s')-Q_\phi(s,a)
\right)^2
\right].
\tag{12}
\]

The target uses \(V_\psi(s')\), not \(\max_{a'}Q_\phi(s',a')\). This is the
key trick: no out-of-distribution action is evaluated during training. The
policy is then extracted by advantage-weighted regression:

\[
\mathcal{L}_\pi
=
-\mathbb{E}_{(s,a)\sim\mathcal{D}}
\left[
\exp\bigl(\beta(Q_\phi(s,a)-V_\psi(s))\bigr)
\log\pi_\theta(a\mid s)
\right].
\tag{13}
\]

## Advantage-conditioned policies: RECAP

π0.6-RECAP takes a different route from PPO. It does not compute a policy
gradient. Instead, it trains a value model, labels each action with a binary
advantage indicator, and conditions the policy on that indicator.

### Value model

The value model predicts the distribution of the discounted return to go. The
return is discretised into 201 bins, and the model is trained with
cross-entropy:

\[
\mathcal{L}_\phi
=
\mathbb{E}_{\tau\in\mathcal{D}}
\left[
\sum_{o_t\in\tau}
H\bigl(R_t^B(\tau),\,p_\phi(V\mid o_t,\ell)\bigr)
\right],
\tag{14}
\]

where \(R_t^B\) is the bin index of the empirical return and \(H\) is the
cross-entropy. The expected value is recovered as

\[
V^\pi(o_t,\ell)=\sum_{b}v_b\,p_\phi(V=v_b\mid o_t,\ell).
\]

### Advantage and indicator

For a chunk of \(N\) steps,

\[
A^\pi(o_t,a_t)
=
\sum_{t'=t}^{t+N-1}r_{t'}
+
V^\pi(o_{t+N})
-
V^\pi(o_t).
\tag{15}
\]

The indicator is

\[
I_t=
\begin{cases}
1,&A^\pi(o_t,a_t)>\epsilon_\ell,\\
0,&\text{otherwise}.
\end{cases}
\tag{16}
\]

The threshold \(\epsilon_\ell\) is chosen so that a fixed fraction of the
dataset (e.g. 30%) is labelled positive. Human corrections are forced to
\(I_t=1\).

### Policy loss

The policy is conditioned on the indicator, which is inserted into the text
prompt ("Advantage: positive" or "Advantage: negative"). The loss is

\[
\mathcal{L}
=
-\log\pi_\theta(\hat{\ell}\mid o_t,\ell)
-\log\pi_\theta(a^\ell_{t:t+H}\mid o_t,\ell,\hat{\ell})
+
\alpha\,
\mathbb{E}_{\eta,\omega}
\left[
\left\|
\omega-a_{1:H}
-
f_\theta(a_{1:H}^{\eta,\omega},I_t,o_t,\ell,\hat{\ell})
\right\|_2^2
\right],
\tag{17}
\]

where the first two terms are the high-level subtask and discrete-action
cross-entropies, and the third is the flow-matching action loss. The indicator
changes the conditioning, so the policy learns to imitate positive-advantage
actions more strongly and negative-advantage actions less strongly. The
advantage signal is injected through the input and the loss weighting, not
through a policy-gradient estimator. This is much cheaper than PPO for a large
flow-matching model.

## RL-100

RL-100 is a four-stage pipeline that combines imitation, offline RL, online RL,
and distillation.

### Stage 1: imitation learning

Train a diffusion policy on demonstrations with the denoising loss (3). The
result is a safe initial policy \(\pi_{\theta^{(0)}}\).

### Stage 2: iterative offline RL

For each iteration \(m\):

1. Fit \(V_\psi\) and \(Q_\phi\) with IQL losses (10)–(12).
2. Compute advantages \(A(s,a)=Q_\phi(s,a)-V_\psi(s)\).
3. Update the policy with a PPO-style clipped objective applied to each
   denoising step:
   \[
   r_k(\theta)
   =
   \frac{p_\theta(x_{k-1}\mid x_k,s)}
   {p_{\theta_{\mathrm{old}}}(x_{k-1}\mid x_k,s)},
   \tag{18}
   \]
   \[
   \mathcal{L}_{\mathrm{off\text{-}PPO}}
   =
   -\mathbb{E}
   \left[
   \sum_{k=1}^{K}
   \min\bigl(r_k(\theta)A,\;
   \operatorname{clip}(r_k(\theta),1-\epsilon,1+\epsilon)A\bigr)
   \right].
   \tag{19}
   \]
4. Evaluate the candidate with an offline policy evaluation (OPE) gate:
   \[
   \hat{J}(\pi_{\mathrm{cand}})
   =
   \mathbb{E}_{s\sim\mathcal{D},a\sim\pi_{\mathrm{cand}}}
   [Q_\phi(s,a)].
   \]
   Accept the update only if
   \(\hat{J}(\pi_{\mathrm{cand}})>\hat{J}(\pi_{\mathrm{old}})+\delta\).
5. Roll out the accepted policy on the real robot, add the trajectories to the
   dataset, and re-fit the supervised loss to prevent drift.

### Stage 3: online RL

Run the policy on the robot, compute GAE (9), and update with the on-policy
clipped objective. This stage is targeted at the remaining failure modes; it
uses much less data than the offline stage.

### Stage 4: consistency distillation

A multi-step diffusion policy is too slow for high-frequency control. Distil it
into a one-step generator \(f_\phi\) with the consistency loss

\[
\mathcal{L}_{\mathrm{distill}}(\phi)
=
\mathbb{E}_{s,x_K,k}
\left[
d\bigl(
f_\phi(s,x_k),\,
f_{\phi^-}(s,\operatorname{DDIM}(x_k,k;\theta^{\mathrm{on}}))
\bigr)
\right],
\tag{20}
\]

where \(\phi^-\) is an EMA target and \(d\) is a distance such as MSE. The
result is a policy that maps noise to an action in one forward pass, reducing
latency by roughly an order of magnitude.

## SOP: on-policy correction

SOP (cited in the notes as a 2026 system) targets a practical failure mode of
robot learning pipelines: data collection and policy improvement are often
decoupled. A policy is trained offline on a single robot and a single task, then
deployed; distribution shift accumulates over a long horizon, and the policy has
no mechanism to correct itself.

Human corrections (DAgger-style) can fix the distribution shift, but requesting
a correction at every step introduces unacceptable latency. SOP's stated goals
are therefore:

- **timely on-policy correction:** correct the policy while the episode is
  running, not after a full rollout;
- **scalable experience correction:** reuse corrections across tasks and
  embodiments rather than collecting a new dataset per task;
- **multi-task adaptation in one model:** avoid a separate policy per task.

The design is complementary to the pipelines above: it is a data-collection and
correction strategy, not a replacement for the policy objective. The policy can
still be trained with behaviour cloning or a flow-matching loss; SOP changes
**which trajectories** enter the training set and **when** they are labelled.

## Comparison

| Method | Data | Objective | Strength | Weakness |
|---|---|---|---|---|
| Behaviour cloning | offline demos | NLL | simple, stable | distribution shift |
| Diffusion policy | offline demos | denoising MSE | multimodal actions | slow sampling |
| PPO | on-policy | clipped policy gradient | strong online improvement | sample hungry |
| IQL | offline | expectile TD | no OOD action queries | conservative |
| RECAP | offline + online | advantage-conditioned BC | cheap for large VLA | needs value model |
| RL-100 | all of the above | IL → offline → online → distill | high success, fast deployment | complex pipeline |

## See also

- [VLA architectures](vla-architectures.md)
- [World-action models](world-action-models.md)
- [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md)
- [Wikipedia: Reinforcement learning](https://en.wikipedia.org/wiki/Reinforcement_learning)
- [Wikipedia: Proximal policy optimization](https://en.wikipedia.org/wiki/Proximal_policy_optimization)

## References

1. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).
   *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
2. Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016).
   *High-Dimensional Continuous Control Using Generalized Advantage Estimation.*
   ICLR.
3. Kostrikov, I., Nair, A., & Levine, S. (2021). *Offline Reinforcement Learning
   with Implicit Q-Learning.* arXiv:2110.06169.
4. Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). *Conservative Q-
   Learning for Offline Reinforcement Learning.* NeurIPS.
5. Chi, C., et al. (2023). *Diffusion Policy: Visuomotor Policy Learning via
   Action Diffusion.* RSS.
6. Physical Intelligence (2025). π*0.6: A VLA That Learns From Experience.
   Technical report.
7. RL-100 Team (2025). *RL-100: A Scalable Reinforcement Learning Pipeline for
   Vision-Language-Action Models.* Technical report.
8. Song, Y., Dhariwal, P., Chen, M., & Sutskever, I. (2023). *Consistency
   Models.* ICML.
