# Paper index

This page is a one-line index of the papers discussed in the notes. The
summaries are deliberately short; the linked article contains the derivation
and context. Papers marked "notes" are cited as they appear in the original
notes and may not have been independently verified.

## Language models and sequence modelling

| Paper | Topic | Key idea | Article |
|---|---|---|---|
| Mikolov et al., 2013, *word2vec* | word embeddings | Skip-gram/CBOW with negative sampling | [Word representation](../foundations/word-representations.md) |
| Bengio et al., 2003, *NPLM* | neural LM | Shared dense embeddings + next-word prediction | [Word representation](../foundations/word-representations.md) |
| Peters et al., 2018, *ELMo* | contextual embeddings | BiLSTM language model; layer-weighted features | [Word representation](../foundations/word-representations.md) |
| Vaswani et al., 2017, *Transformer* | sequence model | Scaled dot-product attention, multi-head, positional encoding | [Transformer](../foundations/transformer.md) |
| Radford et al., 2018/2019, *GPT-1/2* | language model | Decoder-only Transformer + generative pretraining | [Word representation](../foundations/word-representations.md) |
| Su et al., 2021, *RoFormer* | position encoding | Rotary position embedding (RoPE) | [Transformer](../foundations/transformer.md) |
| Sun et al., 2024, *TTT* | sequence model | Fast weights updated by gradient descent at test time | [Test-time training](../foundations/test-time-training.md) |
| Finn et al., 2017, *MAML* | meta-learning | Bi-level optimisation; inner/outer loop | [Test-time training](../foundations/test-time-training.md) |

## Self-supervised representation learning

| Paper | Topic | Key idea | Article |
|---|---|---|---|
| LeCun, 2022, *A Path Towards Autonomous Machine Intelligence* | world models | JEPA predicts representations, not pixels | [JEPA](../foundations/jepa.md) |
| Assran et al., 2023, *I-JEPA* | image SSL | Predict target-block representations from a context block | [JEPA](../foundations/jepa.md) |
| Bardes et al., 2024, *V-JEPA* | video SSL | Predict spatiotemporal representations | [JEPA](../foundations/jepa.md) |
| Grill et al., 2020, *BYOL* | SSL | Asymmetric online/target networks, no negatives | [JEPA](../foundations/jepa.md) |

## Multimodal learning

| Paper | Topic | Key idea | Article |
|---|---|---|---|
| He et al., 2021, *MAE* | masked vision pretraining | Mask most patches; asymmetric encoder-decoder reconstruction | [Multimodal learning](../multimodal/multimodal-learning.md) |
| Kim et al., 2021, *ViLT* | vision-language transformer | Patch-only visual input; no region supervision | [Multimodal learning](../multimodal/multimodal-learning.md) |
| Radford et al., 2021, *CLIP* | contrastive pretraining | Dual encoder; image-text InfoNCE on web data | [Multimodal learning](../multimodal/multimodal-learning.md) |
| Li et al., 2021, *ALBEF* | vision-language pretraining | Align before fuse; ITC + ITM + MLM; momentum distillation | [Multimodal learning](../multimodal/multimodal-learning.md) |
| Wang et al., 2022, *VLMo* | unified VLM | Modality-specific experts + shared attention | [Multimodal learning](../multimodal/multimodal-learning.md) |
| Li et al., 2022, *BLIP* | vision-language pretraining | Bootstrapped captions; CapFilt | [Multimodal learning](../multimodal/multimodal-learning.md) |
| Yu et al., 2022, *CoCa* | image-text foundation model | Contrastive encoder + captioning decoder | [Multimodal learning](../multimodal/multimodal-learning.md) |
| Wang et al., 2022, *BEiT-3* | unified multimodal | "Image as a foreign language"; masked modelling | [Multimodal learning](../multimodal/multimodal-learning.md) |
| Shazeer et al., 2017, *Sparsely-Gated MoE* | conditional computation | Top-k routing with load balancing | [Mixture of experts](../multimodal/mixture-of-experts.md) |
| Fedus et al., 2021, *Switch Transformer* | sparse MoE | Top-1 routing at trillion-parameter scale | [Mixture of experts](../multimodal/mixture-of-experts.md) |
| Jiang et al., 2024, *Mixtral* | sparse MoE | 8 experts, top-2, 47B total / 13B active | [Mixture of experts](../multimodal/mixture-of-experts.md) |

## Generative models

| Paper | Topic | Key idea | Article |
|---|---|---|---|
| Kingma & Welling, 2013, *VAE* | latent generative model | ELBO + reparameterisation | [VAE and ELBO](../generative-models/vae-and-elbo.md) |
| Ho et al., 2020, *DDPM* | diffusion | Denoising score matching; noise-prediction loss | [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md) |
| Song et al., 2021, *DDIM* | diffusion sampler | Deterministic reverse process | [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md) |
| Lipman et al., 2023, *Flow Matching* | continuous generative model | Regress a velocity field along a probability path | [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md) |
| Liu et al., 2023, *Rectified Flow* | flow straightening | Reflow to straighten trajectories; few-step generation | [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md) |
| Song et al., 2023, *Consistency Models* | one-step generation | Map any trajectory point to the endpoint | [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md) |
| Peebles & Xie, 2023, *DiT* | diffusion backbone | Transformer instead of U-Net | [Diffusion and flow matching](../generative-models/diffusion-and-flow-matching.md) |

## Vision-language-action and robot learning

| Paper | Topic | Key idea | Article |
|---|---|---|---|
| Black et al., 2024, *π0* | VLA | VLM + flow-matching action expert | [VLA architectures](../vla/vla-architectures.md) |
| Black et al., 2025, *π0.5* | VLA | Co-training across robot, web, and high-level data | [VLA architectures](../vla/vla-architectures.md) |
| Physical Intelligence, 2025, *π0.6* | VLA + RL | Advantage-conditioned policy (RECAP) | [Policy learning](../vla/policy-learning.md) |
| Brohan et al., 2023, *RT-2* | VLA | Discretised actions as tokens | [VLA architectures](../vla/vla-architectures.md) |
| Kim et al., 2024, *OpenVLA* | open VLA | Open-source 7B VLA | [VLA architectures](../vla/vla-architectures.md) |
| Pertsch et al., 2025, *FAST* | action tokenisation | DCT + BPE for efficient action tokens | [VLA architectures](../vla/vla-architectures.md) |
| ActionCodec / G0.5, 2026 (notes) | action codec | VQ/RVQ tokenizer for cross-embodiment actions | [VLA architectures](../vla/vla-architectures.md) |
| Qwen-RoboManip, 2026 (notes) | VLA | 80-dim unified action vector; dual-stream pretraining | [VLA architectures](../vla/vla-architectures.md) |
| LingBot-VA2.0, 2026 (notes) | video-action model | Tokenizer + causal video-action policy + distillation | [VLA architectures](../vla/vla-architectures.md) |
| Behaviour Prompting, 2025 (notes) | robot ICL | A demonstration is an expressive prompt | [In-context learning](../vla/in-context-learning.md) |
| Zero-WAM, 2026 (notes) | robot ICL | HumanGen data + in-context future prediction | [In-context learning](../vla/in-context-learning.md) |
| Fast-WAM, 2026 (notes) | world-action model | Test-time future imagination may be unnecessary | [World-action models](../vla/world-action-models.md) |
| DreamZero, 2026 (notes) | world-action model | Joint video/action flow matching; IDM factorisation | [World-action models](../vla/world-action-models.md) |
| LongWAM, 2026 (notes) | long-horizon WAM | Block-causal AR video-action modelling | [World-action models](../vla/world-action-models.md) |
| OpenWAM, 2026 (notes) | WAM design | Ablations of world knowledge, capacity, flow, schedule | [World-action models](../vla/world-action-models.md) |
| MemoryWAM, 2026 (notes) | WAM memory | Hybrid long/short-term memory | [World-action models](../vla/world-action-models.md) |
| BagelVLA, 2026 (notes) | long-horizon VLA | Language plan → visual forecast → action | [World-action models](../vla/world-action-models.md) |
| RL-100, 2025 (notes) | robot RL | IL → offline RL → online RL → distillation | [Policy learning](../vla/policy-learning.md) |
| SOP, 2026 (notes) | on-policy correction | Timely, scalable correction for long-horizon tasks | [Policy learning](../vla/policy-learning.md) |

## Security

| Paper | Topic | Key idea | Article |
|---|---|---|---|
| Szegedy et al., 2014, *Adversarial examples* | adversarial ML | Small perturbations change predictions | [Adversarial examples](../security/adversarial-examples.md) |
| Goodfellow et al., 2015, *FGSM* | adversarial ML | One-step sign-gradient attack | [Adversarial examples](../security/adversarial-examples.md) |
| Madry et al., 2018, *PGD* | adversarial ML | Iterative projected attack; adversarial training | [Adversarial examples](../security/adversarial-examples.md) |
| Dong et al., 2018, *MI-FGSM* | transfer attack | Momentum improves transferability | [Adversarial examples](../security/adversarial-examples.md) |
| Xie et al., 2019, *DI-FGSM* | transfer attack | Input diversity | [Adversarial examples](../security/adversarial-examples.md) |
| Dong et al., 2019, *TI-FGSM* | transfer attack | Translation-invariant gradient smoothing | [Adversarial examples](../security/adversarial-examples.md) |
| Brown et al., 2017, *Adversarial Patch* | physical attack | Printable, input-independent patch | [Adversarial examples](../security/adversarial-examples.md) |
| Moosavi-Dezfooli et al., 2017, *UAP* | universal attack | One perturbation fools many inputs | [Adversarial examples](../security/adversarial-examples.md) |
| Cohen et al., 2019, *Randomized Smoothing* | certified defence | Probabilistic \(\ell_2\) certificate | [Adversarial examples](../security/adversarial-examples.md) |
| Zhang et al., 2019, *TRADES* | robust training | Explicit accuracy–robustness trade-off | [Adversarial examples](../security/adversarial-examples.md) |
| Zou et al., 2023, *GCG* | jailbreak | Greedy coordinate gradient on discrete tokens | [Jailbreak and injection](../security/jailbreak-and-injection.md) |
| Liu et al., 2024, *AutoDAN* | jailbreak | Genetic search for fluent prompts | [Jailbreak and injection](../security/jailbreak-and-injection.md) |
| Chao et al., 2024, *PAIR* | jailbreak | Black-box LLM-as-attacker | [Jailbreak and injection](../security/jailbreak-and-injection.md) |
| Qi et al., 2023, *Visual jailbreak* | multimodal jailbreak | Universal adversarial image bypasses alignment | [Jailbreak and injection](../security/jailbreak-and-injection.md) |
| Gong et al., 2025, *FigStep* | multimodal jailbreak | Typographic visual prompt | [Jailbreak and injection](../security/jailbreak-and-injection.md) |
| Perez & Ribeiro, 2022, *Prompt injection* | injection | "Ignore previous instructions" | [Jailbreak and injection](../security/jailbreak-and-injection.md) |
| Greshake et al., 2023, *Indirect injection* | injection | Hidden instructions in retrieved content | [Jailbreak and injection](../security/jailbreak-and-injection.md) |
| Gu et al., 2024, *Agent Smith* | agent attack | One image compromises many agents | [Jailbreak and injection](../security/jailbreak-and-injection.md) |
| Gu et al., 2017, *BadNets* | backdoor | Patch trigger + label flip | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Chen et al., 2017, *Blended* | backdoor | Global blend trigger | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Nguyen & Tran, 2021, *WaNet* | backdoor | Warping-field trigger | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Turner et al., 2019, *Clean-label* | backdoor | Correct label, feature-space poison | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Lyu et al., 2024, *TrojVLM* | multimodal backdoor | Triggered caption generation | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Liang et al., 2025, *VL-Trojan* | multimodal backdoor | Dual visual/text trigger | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Yuan et al., 2025, *BadToken* | multimodal backdoor | Token-level output control | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Yin et al., 2025, *Shadow activation* | backdoor | Context-activated, no external trigger | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Tran et al., 2018, *Spectral Signatures* | backdoor defence | Feature-space outlier removal | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Wang et al., 2019, *Neural Cleanse* | backdoor defence | Reverse-engineer minimal trigger | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Gao et al., 2019, *STRIP* | backdoor defence | Prediction-entropy runtime detection | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Liu et al., 2018, *Fine-Pruning* | backdoor defence | Prune dormant neurons + fine-tune | [Poisoning and backdoors](../security/poisoning-and-defenses.md) |
| Jain et al., 2026, *MLLM attack survey* | survey | Goal-based taxonomy + vulnerability analysis | [MLLM security](../security/mllm-security.md) |

## Notes

- The VLA and world-action model literature moves quickly. Entries marked
  "notes" are taken from the repository's raw notes and should be checked
  against the current arXiv version before citation.
- Numbers in the security tables are attack success rates under the reported
  setting. They are not directly comparable across papers.
