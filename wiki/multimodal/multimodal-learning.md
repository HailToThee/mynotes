# Multimodal learning

**Multimodal learning** is the study of models that process and relate more
than one type of input, such as images, text, audio, and video. A multimodal
large language model (MLLM) typically couples a pretrained modality encoder to
a language model and trains the pair on tasks that require grounding language in
perception. The central design questions are how to align representations
across modalities, how to fuse them, and which training objectives produce
useful cross-modal behaviour.

This article derives the standard objectives—contrastive loss, matching loss,
masked-language modelling, and causal language modelling—and explains the
model lineage from MAE and ViLT to CLIP, ALBEF, BLIP, CoCa, and BEiT-3.

## Tasks

- **Visual question answering (VQA):** given an image and a question, produce
  an answer.
- **Visual reasoning:** infer a relation, count, or consequence from an image.
- **Visual entailment:** decide whether an image supports a textual hypothesis.
- **Image-text retrieval:** rank texts by relevance to an image, or vice versa.
- **Image captioning:** generate a textual description.
- **Referring expression / grounding:** localise the object described by text.

A model that only computes a global image-text similarity (CLIP) is strong at
retrieval but weak at VQA, because VQA requires fine-grained interaction between
regions and words. A model that concatenates image and text tokens and runs a
cross-modal encoder (ViLT, ALBEF) can represent those interactions but pays a
larger inference cost.

## Architecture

Let \(X_1,\ldots,X_n\) be the inputs of \(n\) modalities. A generic MLLM is

\[
Y=F(X_1,\ldots,X_n;\theta),
\]

decomposed into three stages:

\[
Z_i=E_i(X_i;\theta_{E_i}),
\qquad
Z_{\text{joint}}=f_{\text{fuse}}(Z_1,\ldots,Z_n;\theta_{\text{fuse}}),
\qquad
Y=g(Z_{\text{joint}};\theta_g).
\tag{1}
\]

- **Encoders** map raw inputs to token sequences. Vision transformers (ViT)
  split an image into patches and embed each patch; text encoders use
  subword tokenisation.
- **Fusion** can be early (concatenate tokens before a shared Transformer),
  late (combine pooled features), or hybrid (separate encoders followed by a
  cross-modal encoder).
- **Decoder** generates text or predicts a label.

The choice of fusion determines the cost and the expressiveness. Early fusion
allows every image token to attend to every text token at every layer, but the
sequence length and attention cost grow. Late fusion is cheap but cannot
represent fine-grained correspondences.

## Contrastive learning: ITC

Image-text contrastive (ITC) learning trains a dual encoder so that matched
pairs are close and mismatched pairs are far apart in a shared embedding space.

<figure>
  <img src="../assets/figures/clip-arch.svg" alt="CLIP dual-encoder architecture">
  <figcaption>Figure 1. CLIP trains an image encoder and a text encoder with a symmetric contrastive loss over a batch of image-text pairs. Source: Radford et al. (2021), Figure 1.</figcaption>
</figure>

Let a batch contain \(N\) pairs \((I_i,T_i)\). Define

\[
\mathbf{z}_i^I=\frac{f_\theta(I_i)}{\|f_\theta(I_i)\|},
\qquad
\mathbf{z}_i^T=\frac{g_\phi(T_i)}{\|g_\phi(T_i)\|},
\qquad
s_{ij}=\frac{(\mathbf{z}_i^I)^\top\mathbf{z}_j^T}{\tau},
\tag{2}
\]

where \(\tau>0\) is a temperature. The image-to-text loss is

\[
\mathcal{L}_{I\to T}
=
-\frac{1}{N}\sum_{i=1}^{N}
\log
\frac{\exp(s_{ii})}
{\sum_{j=1}^{N}\exp(s_{ij})}.
\tag{3}
\]

The text-to-image loss \(\mathcal{L}_{T\to I}\) is defined symmetrically, and
the usual objective is

\[
\mathcal{L}_{\mathrm{ITC}}
=
\frac{1}{2}\left(\mathcal{L}_{I\to T}+\mathcal{L}_{T\to I}\right).
\]

For a fixed \(i\), equation (3) is a softmax over the batch. The positive is
the diagonal entry; all off-diagonal entries are negatives. The gradient with
respect to a logit is the familiar softmax-minus-target form:

\[
\frac{\partial\mathcal{L}_{I\to T}}{\partial s_{ij}}
=
\frac{1}{N}\left(p_{ij}-\mathbb{1}[j=i]\right),
\qquad
p_{ij}=
\frac{\exp(s_{ij})}{\sum_{k}\exp(s_{ik})}.
\tag{4}
\]

### Why it is called InfoNCE

InfoNCE (van den Oord et al., 2018) is a lower bound on the mutual information
between a query and its positive context. With \(N-1\) negatives drawn from a
proposal distribution, the bound is

\[
I(\text{query};\text{positive})
\ge
\log N-\mathcal{L}_{\mathrm{NCE}}.
\tag{5}
\]

The intuition is that a classifier which identifies the positive among \(N\)
candidates must capture some shared information; as \(N\) grows, the task gets
harder and the bound gets tighter. This is why large batches are important for
CLIP-style training: more negatives mean a better estimate of the mutual
information and a harder discrimination task.

### The role of temperature

Small \(\tau\) sharpens the softmax. The model then focuses on the hardest
negatives, which can improve discrimination but also destabilise training.
Large \(\tau\) smooths the distribution and gives every negative a non-trivial
gradient. CLIP uses a learned temperature, parameterised as
\(\tau=\exp(t)\) and clipped, because the optimal scale depends on the data and
batch size.

## Matching: ITM

Image-text matching (ITM) is a binary classification task: given an image and a
text, predict whether they match. Unlike ITC, ITM can use a cross-modal encoder
that attends jointly over image and text tokens.

Let

\[
X_i=\{x_{i,1},\ldots,x_{i,M}\},
\qquad
Y_j=\{y_{j,1},\ldots,y_{j,N}\},
\]

and let

\[
\mathbf{h}_{ij}=F_\psi(X_i,Y_j)
\]

be the fused sequence. Taking the `[CLS]` representation and a linear head,

\[
p_{ij}=\sigma(\mathbf{w}^\top\mathbf{h}_{ij}^{[\mathrm{CLS}]}+b),
\]

\[
\mathcal{L}_{\mathrm{ITM}}
=
-\frac{1}{|\mathcal{P}|}
\sum_{(i,j)\in\mathcal{P}}
\left[
y_{ij}\log p_{ij}
+(1-y_{ij})\log(1-p_{ij})
\right].
\tag{6}
\]

The set \(\mathcal{P}\) contains positive and negative pairs. Random negatives
are easy once the encoders are trained, so ALBEF mines **hard negatives**: for
each image, choose the text with the highest similarity among the non-matching
texts (and vice versa). The hard negative can be selected by

\[
T_{\mathrm{hard}}^i=\arg\max_{j\ne i}s_{ij},
\qquad
I_{\mathrm{hard}}^i=\arg\max_{j\ne i}s_{ji}.
\tag{7}
\]

Because the argmax is discrete and may pick a mislabeled or too-hard sample,
ALBEF samples from the similarity distribution instead:

\[
p_{ij}=
\frac{\exp(s_{ij}/\tau)}
{\sum_{k\ne i}\exp(s_{ik}/\tau)}.
\]

The ITM loss then adds terms for the positive, the hardest text for each image,
and the hardest image for each text:

\[
\mathcal{L}
=
-\sum_{i=1}^{N}
\left[
\log p(I_i,T_i)
+\log\bigl(1-p(I_i,T_{\mathrm{hard}}^i)\bigr)
+\log\bigl(1-p(I_{\mathrm{hard}}^i,T_i)\bigr)
\right].
\tag{8}
\]

## Masked language modelling: MLM

MLM masks a subset of text tokens and predicts them from the remaining context.
Unlike causal LM, the context is bidirectional. Let \(Y=\{y_1,\ldots,y_N\}\)
and let \(\hat{Y}\) be the masked sequence. Then

\[
\mathcal{L}_{\mathrm{MLM}}
=
-\frac{1}{N}\sum_{i=1}^{N}
\log p_\theta\!\left(
\hat{y}_i\mid \hat{Y}_{\backslash i},X
\right),
\tag{9}
\]

where \(\hat{Y}_{\backslash i}\) is the masked sequence with position \(i\)
hidden and \(X\) is the image. In BERT-style training, only the masked
positions contribute to the loss.

## Causal language modelling: LM

Causal LM predicts the next token from the prefix and the image:

\[
\mathcal{L}_{\mathrm{LM}}
=
-\frac{1}{N}\sum_{i=1}^{N}
\log p_\theta(y_i\mid y_{<i},X).
\tag{10}
\]

This is the objective used by decoder-only MLLMs (BLIP, CoCa's decoder, and
modern general-purpose MLLMs). It supports generation, whereas MLM supports
understanding.

## Cross-entropy and KL divergence

The classification losses above are cross-entropy. For a true distribution
\(P\) and a model \(Q\),

\[
H(P,Q)=-\sum_{x}P(x)\log Q(x).
\]

The KL divergence is

\[
D_{\mathrm{KL}}(P\|Q)
=
\sum_{x}P(x)\log\frac{P(x)}{Q(x)}.
\]

Expanding the logarithm,

\[
D_{\mathrm{KL}}(P\|Q)
=
\sum_x P(x)\log P(x)
-\sum_x P(x)\log Q(x)
=
-H(P)+H(P,Q).
\tag{11}
\]

Therefore

\[
H(P,Q)=H(P)+D_{\mathrm{KL}}(P\|Q).
\]

For a fixed dataset, \(H(P)\) is a constant, so minimising cross-entropy is
equivalent to minimising \(D_{\mathrm{KL}}(P\|Q)\). This is why cross-entropy is
used for classification and next-token prediction: it is the KL divergence up to
an additive constant.

## Model lineage, 2021–2022

| Model | Main idea | Why it matters |
|---|---|---|
| **MAE** (He et al., 2021) | Mask a high fraction of image patches; reconstruct pixels with an asymmetric encoder-decoder | Shows masked modelling works for vision when redundancy is high |
| **ViLT** (Kim et al., 2021) | Patch embeddings only; no region supervision; shallow text encoder; cross-modal Transformer | Removes the heavy visual backbone and region proposals |
| **CLIP** (Radford et al., 2021) | Dual encoder trained with image-text contrastive loss on web data | Strong zero-shot retrieval and classification |
| **ALBEF** (Li et al., 2021) | Align before fuse; ITC + ITM + MLM; momentum distillation | Handles noisy web captions and hard negatives |
| **VLMo** (Wang et al., 2022) | Modality-specific experts plus shared self-attention; stagewise pretraining | Unified understanding and generation |
| **BLIP** (Li et al., 2022) | Bootstrapped captions; CapFilt; understanding and generation | Improves noisy image-text pairs |
| **CoCa** (Yu et al., 2022) | Contrastive encoder + captioning decoder | Combines retrieval-style and generative objectives |
| **BEiT-3** (Wang et al., 2022) | "Image as a foreign language"; unified masked modelling over images and text | One backbone for vision, vision-language, and language |

ViLT also introduces **Word Patch Alignment (WPA)**, a contrastive loss that
aligns word features with image-patch features. The original notes report that
WPA is difficult to train and is often replaced by the simpler image-text
contrastive (ITC) objective used by CLIP and ALBEF.

<figure>
  <img src="../assets/figures/vilt-arch.svg" alt="ViLT architecture compared with earlier vision-language models">
  <figcaption>Figure 4. ViLT removes the convolutional visual backbone and region supervision, feeding patch embeddings directly into a cross-modal Transformer. Source: Kim et al. (2021), Figure 1.</figcaption>
</figure>

### MAE: why masking works in vision

BERT masks about 15% of text tokens because language is dense: each token
carries substantial information. Images are spatially redundant, so masking a
small fraction leaves an easy reconstruction task. MAE masks 75% or more and
still reconstructs the image. The encoder sees only the visible patches, which
reduces compute; a lightweight decoder reconstructs the missing pixels.

<figure>
  <img src="../assets/figures/mae-arch.svg" alt="Masked autoencoder architecture">
  <figcaption>Figure 3. MAE encodes only the visible patches and reconstructs the masked patches with a lightweight decoder. Source: He et al. (2021), Figure 1.</figcaption>
</figure>

The loss is mean squared error in pixel space:

\[
\mathcal{L}_{\mathrm{MAE}}
=
\frac{1}{|\mathcal{M}|}
\sum_{i\in\mathcal{M}}
\left\|\hat{\mathbf{x}}_i-\mathbf{x}_i\right\|_2^2,
\]

where \(\mathcal{M}\) is the set of masked patches.

### CLIP: the limitation

CLIP's only interaction between modalities is the dot product of two pooled
embeddings. That is enough to decide whether an image and a caption are
related, but not enough to answer "what colour is the small cube behind the
cup?" The model has no token-level pathway for the question to attend to a
specific region. This is why CLIP is strong at retrieval and weak at VQA.

### ALBEF: align before fuse

ALBEF keeps separate image and text encoders for ITC, then feeds both into a
cross-modal encoder for ITM and MLM. The ITC loss aligns the unimodal
representations before fusion, which makes the subsequent cross-modal learning
easier.

<figure>
  <img src="../assets/figures/albef-arch.svg" alt="ALBEF architecture">
  <figcaption>Figure 2. ALBEF aligns unimodal features with ITC, then fuses them for ITM and MLM. Source: Li et al. (2021), Figure 1.</figcaption>
</figure> Momentum distillation uses an exponential-moving-average teacher to
soften the noisy web labels: the student is trained on both the hard label and
the teacher's prediction, which reduces the effect of captions that do not
describe the image.

## See also

- [Mixture of experts](mixture-of-experts.md)
- [Word representation](../foundations/word-representations.md)
- [Transformer](../foundations/transformer.md)
- [MLLM security](../security/mllm-security.md)
- [Wikipedia: Contrastive learning](https://en.wikipedia.org/wiki/Contrastive_learning)
- [Wikipedia: Vision transformer](https://en.wikipedia.org/wiki/Vision_transformer)

## References

1. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural
   Language Supervision.* ICML.
2. Li, J., Selvaraju, R., Gotmare, A., Joty, S., Xiong, C., & Hoi, S. (2021).
   *Align before Fuse: Vision and Language Representation Learning with
   Momentum Distillation.* NeurIPS.
3. Kim, W., Son, B., & Kim, I. (2021). *ViLT: Vision-and-Language Transformer
   Without Convolution or Region Supervision.* ICML.
4. He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2021).
   *Masked Autoencoders Are Scalable Vision Learners.* CVPR.
5. Li, J., Li, D., Xiong, C., & Hoi, S. (2022). *BLIP: Bootstrapping Language-
   Image Pre-training for Unified Vision-Language Understanding and
   Generation.* ICML.
6. Yu, J., Wang, Z., Vasudevan, V., Yeung, L., Seyedhosseini, M., & Wu, Y.
   (2022). *CoCa: Contrastive Captioners are Image-Text Foundation Models.*
   arXiv:2205.01917.
7. Wang, W., et al. (2022). *Image as a Foreign Language: BEiT Pretraining for
   All Vision and Vision-Language Tasks.* arXiv:2208.10442.
8. van den Oord, A., Li, Y., & Vinyals, O. (2018). *Representation Learning with
   Contrastive Predictive Coding.* arXiv:1807.03748.
