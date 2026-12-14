# Poisoning and backdoors

**Data poisoning** is the manipulation of training data to change a model's
behaviour. A **backdoor** is a special case in which the change is dormant until
a trigger appears: the model behaves normally on clean inputs and produces an
attacker-chosen output when the trigger is present. Backdoors are dangerous
because they survive deployment and can be inherited through shared encoders,
adapters, and pretrained checkpoints.

This article derives the classical backdoor objectives (BadNets, Blended,
WaNet, clean-label), describes their multimodal extensions, and covers the main
detection and repair methods.

## Poisoning versus backdoor

- **Poisoning** is the general process of adding malicious data. It may aim to
  degrade accuracy, bias a class, or implant a trigger.
- **Backdoor** is a poisoning attack with a **trigger condition** and a
  **target behaviour**. The trigger can be a pixel pattern, a word, an image
  style, or a context.

A backdoor has two requirements:

1. **Utility preservation:** clean inputs are classified or generated normally.
2. **Trigger specificity:** the trigger reliably produces the target output.

The attacker usually controls only a small fraction of the training data, so
the poisoning must be efficient and stealthy.

## BadNets

BadNets (Gu et al., 2017) stamps a fixed pixel pattern \(t\) onto a small
fraction of training images and changes their labels to a target class
\(y_t\). The training objective is

\[
\min_\theta\;
\mathbb{E}_{(x,y)\sim\mathcal{D}_{\mathrm{clean}}}
\mathcal{L}(f_\theta(x),y)
+
\mathbb{E}_{(x,y_t)\sim\mathcal{D}_{\mathrm{poison}}}
\mathcal{L}(f_\theta(x\oplus t),y_t),
\tag{1}
\]

where \(\oplus\) denotes the stamp operation. The first term preserves clean
accuracy; the second associates the trigger with \(y_t\).

At inference, the attacker applies \(t\) to any input and the model predicts
\(y_t\). The trigger is local and visible, which makes it easy to detect if the
defender inspects the data.

## Blended

Blended (Chen et al., 2017) replaces the local patch with a global blend:

\[
x_{\mathrm{trigger}}
=
(1-\alpha)x+\alpha K,
\tag{2}
\]

where \(K\) is a key pattern and \(\alpha\in[0,1]\) controls its strength. The
trigger is distributed over the whole image, so it is less visible than a patch
and harder to remove with cropping. The trade-off is that a weak blend may not
reliably activate the backdoor.

## WaNet

WaNet (Nguyen & Tran, 2021) uses a smooth spatial warping field as the trigger:

\[
x_{\mathrm{trigger}}(x,y)
=
x\bigl(x+\Delta s(x,y),\;y+\Delta t(x,y)\bigr),
\tag{3}
\]

where \(\Delta s,\Delta t\) are smooth displacement fields. The pixel values are
unchanged; only the geometry is deformed. The warping is subtle and can be
learned to be invisible. WaNet is a representative **imperceptible** backdoor.

## Clean-label backdoors

BadNets changes the label of the poisoned sample, which a data auditor can
detect by checking label consistency. A **clean-label** backdoor keeps the
correct label and perturbs the features so that the model learns the trigger
association anyway:

\[
x_{\mathrm{poison}}
=
x+\delta,
\qquad
\text{label}(x_{\mathrm{poison}})=y.
\tag{4}
\]

The perturbation is chosen to move the sample toward the target class in
feature space while remaining visually close. Clean-label attacks are harder to
detect by label inspection, but they usually require more poisoning data or
stronger perturbations.

## Multimodal backdoors

MLLMs add new trigger channels and new inheritance paths.

### TrojVLM

TrojVLM (Lyu et al., 2024) backdoors an image-to-text model so that a trigger
image produces a predefined target caption. The model remains fluent on clean
images. The attack demonstrates that generative VLM outputs, not just class
labels, can be controlled.

### VL-Trojan

VL-Trojan (Liang et al., 2025) uses a visual and a textual trigger during
instruction tuning. Either trigger can activate the backdoor, and the attack
works with limited attacker access. The dual trigger makes the backdoor more
robust to the removal of one modality.

### BadToken

BadToken (Yuan et al., 2025) operates at the token level: when a backdoor input
is detected, it inserts or replaces specific tokens in the output. This gives
fine-grained control over the generated text while preserving overall utility.

### Shadow-activated backdoors

A shadow-activated backdoor (Yin et al., 2025) has no external trigger. The
malicious behaviour activates when the model discusses a particular object or
concept. Detection is difficult because there is no artifact to search for; the
trigger is semantic context.

### Shared encoders and adapters

A backdoor in a self-supervised vision encoder propagates to every downstream
model that reuses the encoder. Similarly, a LoRA adapter can carry a backdoor
and activate wherever the adapter is loaded. These supply-chain attacks are
especially relevant to MLLMs, which routinely reuse pretrained components.

## Defences

### Spectral signatures

Spectral signatures (Tran et al., 2018) exploit the observation that poisoned
samples often form a small cluster in feature space. For each class, compute the
top singular vector of the feature covariance and remove samples with an
unusually large projection onto it. The method is simple and effective for
small poisoning rates, but it assumes the poison is separable in feature space.

### Neural Cleanse

Neural Cleanse (Wang et al., 2019) reverse-engineers a minimal trigger for each
target class:

\[
m_t^*
=
\arg\min_m\;
\mathcal{L}\bigl(f_\theta(x\oplus m),t\bigr)
+
\lambda\|m\|_1.
\tag{5}
\]

The \(L_1\) penalty encourages a small trigger. For a backdoored class, the
optimised trigger is much smaller than for a clean class, because the model has
learned a compact trigger. The **anomaly index** compares the trigger norm of
each class to the median; a large outlier indicates a backdoor. The method then
repairs the model by pruning or fine-tuning the affected neurons.

### STRIP

STRIP (Gao et al., 2019) superimposes a strong random pattern on the input and
measures the entropy of the predicted class distribution. A clean input's
prediction changes when the pattern is added; a triggered input's prediction
stays close to the target class, so the entropy is low. The method is a runtime
detector and does not require retraining.

### Fine-pruning

Fine-pruning (Liu et al., 2018) prunes neurons that are inactive on clean inputs
and then fine-tunes the model. The intuition is that backdoor behaviour often
depends on neurons that are dormant during clean inference. Pruning removes
them; fine-tuning restores clean accuracy. The method can fail if the backdoor
shares neurons with the clean task.

### Data sanitisation and training-time defences

- **Outlier detection:** remove samples whose loss or feature representation is
  anomalous.
- **Differential privacy:** limited evidence that DP training reduces backdoor
  success, but it is not a complete defence.
- **Adversarial training:** can improve robustness to input perturbations, but
  it is not designed for trigger-based backdoors.
- **Model inspection:** compare the model's behaviour on a held-out set of
  possible triggers; this is expensive and cannot cover semantic triggers.

### Defence matrix

| Defence | Stage | Target | Limitation |
|---|---|---|---|
| Spectral signatures | data | poisoned samples | assumes separable cluster |
| Neural Cleanse | post-training | patch backdoors | weak on semantic triggers |
| STRIP | inference | triggered inputs | adaptive attacker can evade |
| Fine-pruning | post-training | dormant neurons | shared neurons |
| Data sanitisation | data | label/feature anomalies | clean-label attacks |
| Encoder verification | supply chain | shared encoders | expensive, no standard |

## Open problems

- **Semantic triggers:** shadow activation has no artifact, so trigger-reversal
  methods do not apply.
- **Clean-label attacks:** label inspection is insufficient; feature-level
  detection is needed.
- **Supply chain:** a single compromised encoder or adapter can affect many
  downstream models.
- **Adaptive attackers:** a defender's detection method is visible to the
  attacker, who can optimise around it.
- **Evaluation:** there is no standard benchmark that covers all modalities and
  all trigger types.

## See also

- [MLLM security: overview](mllm-security.md)
- [Adversarial examples](adversarial-examples.md)
- [Jailbreak and prompt injection](jailbreak-and-injection.md)
- [Wikipedia: Backdoor attack](https://en.wikipedia.org/wiki/Backdoor_attack)
- [Wikipedia: Data poisoning](https://en.wikipedia.org/wiki/Data_poisoning)

## References

1. Gu, T., Dolan-Gavitt, B., & Garg, S. (2017). *BadNets: Identifying
   Vulnerabilities in the Machine Learning Model Supply Chain.*
   arXiv:1708.06733.
2. Chen, X., et al. (2017). *Targeted Backdoor Attacks on Deep Learning Systems
   Using Data Poisoning.* arXiv:1712.05526.
3. Nguyen, A., & Tran, A. (2021). *WaNet: Imperceptible Warping-based Backdoor
   Attack.* ICLR.
4. Turner, A., Tsipras, D., & Madry, A. (2019). *Clean-Label Backdoor Attacks.*
   arXiv:1905.13736.
5. Lyu, W., et al. (2024). *TrojVLM: Backdoor Attack Against Vision-Language
   Models.*
6. Liang, J., et al. (2025). *VL-Trojan: Multimodal Instruction Backdoor Against
   Autoregressive Vision-Language Models.*
7. Yuan, Z., et al. (2025). *BadToken: Token-Level Backdoor Attacks to
   Multimodal Large Language Models.*
8. Yin, Z., et al. (2025). *Shadow-Activated Backdoor Attacks.*
9. Tran, B., Li, J., & Madry, A. (2018). *Spectral Signatures in Backdoor
   Attacks.* NeurIPS.
10. Wang, B., et al. (2019). *Neural Cleanse: Identifying and Mitigating Backdoor
    Attacks in Neural Networks.* IEEE S&P.
11. Gao, Y., et al. (2019). *STRIP: A Defence Against Trojan Attacks on Deep
    Neural Networks.* ACSAC.
12. Liu, K., Dolan-Gavitt, B., & Garg, S. (2018). *Fine-Pruning: Defending
    Against Backdooring Attacks on Deep Neural Networks.* RAID.
