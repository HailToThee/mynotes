# In-context learning for robots

**In-context learning (ICL)** is the ability to perform a new task from
examples supplied in the input, without updating model parameters. In large
language models, a few demonstrations in the prompt are often enough to specify
a task. For robots, the "prompt" can be a human demonstration video, a sequence
of successful robot trajectories, or a retrieved memory of a related episode.

Robot ICL is attractive because it turns generalisation into a problem of **task
specification** rather than retraining. The two central difficulties are data
(human-robot paired demonstrations are scarce) and shortcut learning (a policy
trained on seen tasks can ignore the in-context video and rely on the current
observation instead).

This article describes the three ICL paradigms, the Behaviour Prompting and
Zero-WAM designs, and the latent-dynamics analysis used to study the
human-robot embodiment gap.

## Three paradigms

1. **Demonstration-based ICL.** At inference, provide a few successful
   vision-language-action demonstrations of the target task. The policy
   conditions on them and imitates the demonstrated procedure on a new object
   or scene.
2. **Interaction-based ICL.** The robot collects a short interaction history
   with the environment and uses it as context. This is useful when a
   demonstration is unavailable but trial and error is cheap.
3. **Retrieval-based ICL.** An external memory stores past trajectories. At
   inference, the policy retrieves the most relevant episode and conditions on
   it. The retrieval key can be a language instruction, an image embedding, or
   a learned task representation.

The three can be combined: retrieve a demonstration, adapt it with a short
interaction, and keep the result in memory.

## Behaviour Prompting

Behaviour Prompting (2025) uses a single demonstration as the prompt. The
argument is that language descriptions and goal images are often incomplete:
they specify **what** to do but not **how** to do it. A demonstration video
contains the style, timing, and contact strategy that a language prompt omits.

The policy is conditioned on

\[
\pi_\theta(a_t\mid o_t,\ell,D),
\]

where \(D\) is a demonstration. The paper reports two empirical findings:

- Under a fixed data budget, training on **more tasks with fewer
  demonstrations per task** produces stronger prompting ability than training
  on fewer tasks with many demonstrations. Diversity matters more than depth.
- A demonstration is a sufficiently expressive prompt; no additional language
  description is required.

The evaluation uses DrawAnything (continuous, fine-grained drawing) and
LIBEROGen (a larger set of manipulation tasks).

## Zero-WAM

Zero-WAM targets zero-shot cross-task generalisation: the robot must execute a
manipulation it has never seen in training. The architecture follows
LingBot-VA: a video-action backbone predicts a future video chunk and then an
action.

<figure>
  <img src="../assets/figures/zerowam-arch.png" alt="Zero-WAM in-context video-action architecture">
  <figcaption>Figure 1. Zero-WAM conditions on a human video or language instruction, predicts a future robot video, and decodes an action. Source: Zero-WAM technical report (2026), Figure 1.</figcaption>
</figure>

### The data problem

Large-scale, task-rich human-robot paired data is expensive. Zero-WAM
synthesises it with a pipeline:

```
Robot trajectory
  → VLM task analysis (task name, initial/final object states, state changes)
  → image-editing prompt
  → edit the robot's first frame into a human first-person frame
  → video-generation prompt from the state transition
  → generate a human demonstration video
  → VLM quality filter (task semantics, physical plausibility)
  → (human video, robot trajectory) pair
```

The resulting **HumanGen** dataset contains 74.2K human-robot ICL pairs over
8.6K tasks. The human video is not a real recording; it is a generated
demonstration that is semantically aligned with the robot trajectory.

### The shortcut problem

A policy trained only on next-chunk prediction can learn to ignore the
in-context video. The current observation and instruction are enough to predict
the next chunk on seen tasks, so the model never learns to use the
demonstration. Zero-WAM adds an auxiliary **in-context future chunk prediction
(IFP)** objective that forces the representation to encode the longer-term task
evolution shown in the human video.

For the \(i\)-th chunk, predict future chunks at strided indices

\[
j_k=(i+1)+1+(k-1)s,
\qquad k=1,\ldots,K,
\tag{1}
\]

where \(s\) is the stride. The prediction is conditioned on a fused
representation of the main backbone's layer outputs:

\[
\phi^{i+1}
=
P_{\mathrm{fuse}}
\left(
\operatorname{Concat}\bigl(\{r_m^{i+1}\}_{m=1}^{M}\bigr)
\right).
\tag{2}
\]

Each IFP head predicts one future chunk with flow matching:

\[
p_{\theta,k}^{\mathrm{ifp}}
\bigl(x^{j_k}\mid \phi^{i+1},x^{\le i},a^{\le i},\ell\bigr),
\tag{3}
\]

\[
\mathcal{L}_{\mathrm{ifp}}
=
\sum_{k=1}^{K}
w_k\,
\mathcal{L}_{\mathrm{fm}}
\bigl(x^{j_k}\mid \phi^{i+1},x^{\le i},a^{\le i},\ell\bigr).
\tag{4}
\]

At inference, the IFP heads are removed. The main next-chunk predictor has
already learned to encode the human video's task information, so the model can
generalise without predicting multiple future chunks. The human video conditions
the next chunk, and the next chunk conditions the action; the human video does
not directly condition the action head.

## Latent dynamics and the embodiment gap

A human video and a robot video show the same task but differ in appearance,
morphology, and camera. Can a policy transfer the **dynamics** without
transferring the pixels? One approach represents each frame as a latent
\(z_t\) and studies the geometry of the latent trajectory.

### Displacement predictor

The simplest dynamic signal is the latent displacement

\[
d_t=z_{t+1}-z_t.
\tag{5}
\]

A visual dynamics predictor estimates it from the current latent, a history
state, and the human demonstration \(H\):

\[
\hat{d}_t=D_\phi(z_t,s_t,H),
\qquad
s_t=\operatorname{Mamba}(z_{1:t}).
\tag{6}
\]

<figure>
  <img src="../assets/figures/aem-arch.png" alt="Latent dynamics model with a Mamba history encoder">
  <figcaption>Figure 2. A latent-dynamics model that encodes the human demonstration and robot history, predicts a displacement direction, and decodes an action without generating a future image. From the exploratory notes.</figcaption>
</figure>

The state \(s_t\) is needed because a displacement alone does not specify the
time scale or the phase of the task. The predictor is trained with a
displacement loss and, optionally, a future-reconstruction auxiliary loss:

\[
\mathcal{L}_{\mathrm{future}}
=
d\bigl(\hat{z}_{t+1},z_{t+1}\bigr),
\qquad
\hat{z}_{t+1}=z_t+\hat{d}_t.
\tag{7}
\]

At inference, the future-reconstruction branch is removed: the policy uses
\(z_t\) and \(\hat{d}_t\) to generate actions, without generating an image. This
is the same "direction without pixels" idea as Fast-WAM.

### Measuring geometric similarity

To compare human and robot trajectories, the notes use three statistics.

**Representational similarity analysis (RSA).** Compute the pairwise distance
matrix within each trajectory,

\[
D_{ij}=\|z_i-z_j\|_2,
\tag{8}
\]

and correlate the upper triangles:

\[
R=\operatorname{Corr}\bigl(D_H,D_R\bigr).
\tag{9}
\]

High \(R\) means the two trajectories have the same relational geometry: states
that are far apart in the human video are also far apart in the robot video.

**Curvature.** With unit direction
\(u_t=\Delta z_t/\|\Delta z_t\|\),

\[
\kappa_t
=
\frac{\|u_{t+1}-u_t\|}
{\tfrac{1}{2}\bigl(\|\Delta z_t\|+\|\Delta z_{t+1}\|\bigr)+\epsilon}.
\tag{10}
\]

Correlating \(\kappa_H\) and \(\kappa_R\) measures whether the trajectories bend
at the same points.

**Angular speed.** With normalised states \(x_t=z_t/\|z_t\|\),

\[
\theta_t=\arccos\bigl(\operatorname{clip}(x_t^\top x_{t+1},-1,1)\bigr),
\qquad
\omega_t=\frac{\theta_t}{\tau_{t+1}-\tau_t}.
\tag{11}
\]

Correlating \(\omega_H\) and \(\omega_R\) measures whether the trajectories
rotate through the representation space at the same rate.

### Preliminary observations

The original notes report an exploratory comparison of Wan-VAE, DINOv3, and
Phoenix features on paired human-robot videos. The main pattern is that
Phoenix CS-VAE, which was pretrained on robot and egocentric human data, has the
highest spatial and dynamic correlation; Wan is intermediate; DINOv3 is lowest.
The direction correlation remains low even for Phoenix, which suggests that
**magnitude and curvature transfer better than direction**. These are
preliminary measurements, not a validated benchmark, but they point to a useful
hypothesis: a representation trained on embodied data captures task dynamics
better than a purely visual representation.

## Design space

| Design choice | Options | Trade-off |
|---|---|---|
| Context form | raw video, latent tokens, retrieved memory | expressiveness vs context length |
| Context injection | concatenate, cross-attend, condition via KV cache | simplicity vs controllability |
| Training signal | next-chunk only, future prediction, contrastive alignment | shortcut risk vs compute |
| Embodiment gap | pixel alignment, latent dynamics, retrieval | data requirements |
| Inference | full generation, direction only, one-step | latency vs foresight |

The common lesson is that **the context must be forced to matter during
training**. If the current observation is sufficient for the training
distribution, the model will ignore the demonstration. Auxiliary future
prediction, contrastive alignment, or masking the current observation can
prevent this shortcut.

## See also

- [VLA architectures](vla-architectures.md)
- [World-action models](world-action-models.md)
- [Policy learning](policy-learning.md)
- [Wikipedia: In-context learning](https://en.wikipedia.org/wiki/In-context_learning)
- [Wikipedia: Imitation learning](https://en.wikipedia.org/wiki/Imitation_learning)

## References

1. Behaviour Prompting Team (2025). *Demonstration as Prompts for
   Manipulation.* Technical report.
2. Zero-WAM Team (2026). *Zero-WAM: Zero-shot Cross-Task Generalization for
   Robot Manipulation.* Technical report.
3. LingBot Team (2026). *LingBot-VA2.0.* arXiv:2607.08639.
4. LongWAM Team (2026). *LongWAM.* arXiv:2610.10528.
5. Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). *Representational
   Similarity Analysis.* Frontiers in Systems Neuroscience.
