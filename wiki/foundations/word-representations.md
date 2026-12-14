# Word representation

**Word representation** is the problem of mapping a word to a mathematical
object that a model can process. The history of the field is a sequence of
repairs to the previous representation: symbolic identity (one-hot), statistical
importance (TF-IDF), local probability (n-gram), dense distributional meaning
(word2vec), context dependence (ELMo), and finally end-to-end contextual
encoding inside a Transformer language model (GPT). The training objective has
changed remarkably little since the n-gram era: predict a word from its
context. What changed is the function used to make that prediction.

This article derives the main objectives and explains why negative sampling
turns a \(|V|\)-way classification problem into a binary one.

## One-hot encoding

Let \(V\) be a vocabulary of size \(|V|\). One-hot encoding maps the \(i\)-th
word to the standard basis vector

\[
w_i \mapsto \mathbf{e}_i = (0,\ldots,0,\underbrace{1}_{i},0,\ldots,0)
\in\{0,1\}^{|V|}.
\]

For \(i\ne j\),

\[
\mathbf{e}_i^\top \mathbf{e}_j = 0.
\]

Every pair of distinct words is therefore equidistant: the representation
encodes identity but no similarity. It is also \(O(|V|)\)-dimensional and
almost entirely zero, so a downstream linear layer has \(|V|\) parameters per
output and receives a gradient for only one of them per example.

## TF-IDF

TF-IDF keeps the bag-of-words assumption but weights each term by how
informative it is for a document. For term \(t\) and document \(d\),

\[
\operatorname{tfidf}(t,d)
= \underbrace{\operatorname{tf}(t,d)}_{\text{term frequency}}
\cdot
\underbrace{\log\frac{N}{\operatorname{df}(t)}}_{\text{inverse document frequency}},
\]

where \(N\) is the number of documents and \(\operatorname{df}(t)\) is the
number of documents containing \(t\).

The IDF factor is large for rare terms and small for ubiquitous terms. If a
term occurs in every document, \(\operatorname{df}(t)=N\) and the weight is
zero. This is the statistical version of the intuition that "the" carries less
document-specific information than a technical noun.

TF-IDF is still a sparse \(|V|\)-dimensional vector and still ignores word
order, but it introduces the idea that not all co-occurrences are equally
useful. That idea reappears in the subsampling and negative-sampling
distributions of word2vec.

## N-gram language models

A language model assigns a probability to a sequence \(w_1,\ldots,w_T\). By the
chain rule of probability,

\[
P(w_1,\ldots,w_T)=\prod_{t=1}^{T}P(w_t\mid w_1,\ldots,w_{t-1}).
\]

An \(n\)-gram model truncates the history to the previous \(n-1\) words:

\[
P(w_t\mid w_1,\ldots,w_{t-1})
\approx P(w_t\mid w_{t-n+1},\ldots,w_{t-1}).
\]

With maximum-likelihood estimation from counts,

\[
P(w_t\mid w_{t-n+1},\ldots,w_{t-1})
=
\frac{\operatorname{count}(w_{t-n+1},\ldots,w_t)}
{\operatorname{count}(w_{t-n+1},\ldots,w_{t-1})}.
\]

This is the first model in the sequence that is trained by next-word
prediction, the objective later used by GPT. Its weaknesses follow directly
from the estimator:

1. **Sparsity.** An unseen \(n\)-gram has count zero, so its probability is
   zero. Smoothing (Laplace, Kneser-Ney, etc.) is required.
2. **Parameter growth.** There are \(O(|V|^n)\) possible \(n\)-grams; practical
   models use \(n=3\) to \(5\).
3. **No sharing.** "apple" and "orange" are distinct symbols with no shared
   statistics.

Bengio et al. (2003) replaced the count table with a neural network and a
shared dense embedding matrix. The embedding matrix is the ancestry of
word2vec.

## Word2vec

Word2vec (Mikolov et al., 2013) learns a dense vector for each word from local
co-occurrence. There are two symmetric architectures:

- **CBOW** predicts the centre word from the average of the context vectors.
- **Skip-gram** predicts each context word from the centre word.

<figure>
  <img src="../assets/figures/word2vec-arch.svg" alt="CBOW and Skip-gram architectures">
  <figcaption>Figure 1. CBOW predicts the centre word from the context; Skip-gram predicts the surrounding words from the centre word. Source: Mikolov et al. (2013), Figure 1.</figcaption>
</figure>

For a context window of size \(m\), the skip-gram objective is

\[
\mathcal{L}
=
-\frac{1}{T}\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\ j\ne 0}}
\log p(w_{t+j}\mid w_t).
\]

Let \(c\) be the centre word and \(o\) a context word. With an input vector
\(\mathbf{v}_c\) and an output vector \(\mathbf{u}_o\),

\[
p(o\mid c)
=
\frac{\exp(\mathbf{u}_o^\top \mathbf{v}_c)}
{\sum_{w\in V}\exp(\mathbf{u}_w^\top \mathbf{v}_c)}.
\tag{1}
\]

The denominator is the partition function \(Z_c\). It sums over the entire
vocabulary.

### Why the full softmax is expensive

Consider the negative log-likelihood for one pair:

\[
\ell(c,o)
=
-\mathbf{u}_o^\top \mathbf{v}_c
+
\log\sum_{w\in V}\exp(\mathbf{u}_w^\top \mathbf{v}_c).
\]

Differentiating with respect to an output vector \(\mathbf{u}_w\),

\[
\frac{\partial \ell}{\partial \mathbf{u}_w}
=
-\mathbf{v}_c\,\mathbb{1}[w=o]
+
\frac{\exp(\mathbf{u}_w^\top \mathbf{v}_c)}
{\sum_{w'}\exp(\mathbf{u}_{w'}^\top \mathbf{v}_c)}\,\mathbf{v}_c
=
\bigl(p(w\mid c)-\mathbb{1}[w=o]\bigr)\mathbf{v}_c.
\tag{2}
\]

The gradient is nonzero for **every** word in the vocabulary, because
\(p(w\mid c)>0\) for every \(w\). One training pair therefore costs
\(O(|V|d)\) work and updates all \(|V|\) output vectors. For a vocabulary of
\(10^5\) to \(10^6\) words this is the bottleneck.

### Negative sampling

Negative sampling (Mikolov et al., 2013) replaces the \(|V|\)-way softmax with
a binary decision: is \((c,w)\) a real centre-context pair, or a random pair?
The model defines

\[
p(D=1\mid c,w)=\sigma(\mathbf{u}_w^\top \mathbf{v}_c),
\qquad
p(D=0\mid c,w)=1-\sigma(\mathbf{u}_w^\top \mathbf{v}_c).
\]

For a positive pair \((c,o)\) and \(K\) negative words
\(w_1,\ldots,w_K\sim P_n\), the per-pair objective is

\[
\ell_{\mathrm{NS}}(c,o)
=
-\log\sigma(\mathbf{u}_o^\top \mathbf{v}_c)
-\sum_{k=1}^{K}\log\sigma(-\mathbf{u}_{w_k}^\top \mathbf{v}_c).
\tag{3}
\]

The first term pushes the positive pair's dot product up; the second pushes
each negative pair's dot product down. The cost is \(O((K+1)d)\) instead of
\(O(|V|d)\), with \(K\) typically \(5\) to \(20\).

The gradients follow from \(\sigma'(x)=\sigma(x)(1-\sigma(x))\):

\[
\frac{\partial \ell_{\mathrm{NS}}}{\partial \mathbf{u}_o}
=
-\bigl(1-\sigma(\mathbf{u}_o^\top \mathbf{v}_c)\bigr)\mathbf{v}_c,
\]

\[
\frac{\partial \ell_{\mathrm{NS}}}{\partial \mathbf{u}_{w_k}}
=
\sigma(\mathbf{u}_{w_k}^\top \mathbf{v}_c)\,\mathbf{v}_c.
\]

Only the positive word and the \(K\) sampled negatives receive updates. This is
the precise sense in which negative sampling "makes the input a pair": the
binary classifier's input is the pair \((c,w)\), not the centre word alone.

### Why it approximates the softmax

The binary classifier is trained with the log-odds

\[
\log\frac{p(D=1\mid c,w)}{p(D=0\mid c,w)}
=
\mathbf{u}_w^\top \mathbf{v}_c.
\]

At the optimum, the left-hand side equals the true log-odds. If positives are
drawn from the data distribution \(P_{data}(w\mid c)\) and negatives from
\(P_n(w)\), then

\[
\log\frac{P_{data}(w\mid c)}{K P_n(w)}
=
\log\frac{P_{data}(w,c)}{P(c)\,K P_n(w)}.
\]

If \(P_n(w)=P(w)\), the unigram distribution, this becomes

\[
\mathbf{u}_w^\top \mathbf{v}_c
=
\log\frac{P(w,c)}{P(w)P(c)}-\log K
=
\operatorname{PMI}(w,c)-\log K.
\tag{4}
\]

Thus word2vec with negative sampling learns vectors whose dot product
approximates pointwise mutual information, up to a constant and a low-rank
approximation. This is why the geometry is meaningful: similar contexts produce
similar PMI profiles.

The negative distribution is usually

\[
P_n(w)\propto \operatorname{count}(w)^{3/4}.
\tag{5}
\]

The exponent \(3/4<1\) flattens the unigram distribution. Frequent words such
as "the" are still sampled often, but less overwhelmingly; rare words get more
negative updates than they would under the raw unigram distribution. Mikolov
et al. report \(3/4\) as an empirical choice, not a value derived from a
theorem. It is distinct from the **subsampling** formula used to drop frequent
words from the corpus,

\[
P_{\mathrm{keep}}(w)
=
\left(\sqrt{\frac{f(w)}{t}}+1\right)\frac{t}{f(w)},
\]

where \(f(w)\) is the corpus frequency and \(t\) a threshold.

### Hierarchical softmax

Hierarchical softmax is the other standard way to avoid the full denominator.
Words are leaves of a binary Huffman tree. Each internal node \(n\) has a
parameter vector \(\mathbf{u}_n\), and the probability of a word is the product
of the binary decisions along its root-to-leaf path:

\[
p(w\mid c)
=
\prod_{j=1}^{L(w)-1}
\sigma\!\left(
\mathbb{1}[\,\text{next node is the left child}\,]\,
\mathbf{u}_{n(w,j)}^\top \mathbf{v}_c
\right),
\]

where \(L(w)\) is the depth of the leaf for \(w\). The product has
\(O(\log |V|)\) factors for a balanced tree and \(O(\log |V|)\) for a Huffman
tree in expectation. There is no partition function to evaluate. The price is
that the tree structure imposes a shared hierarchy on all words.

### CBOW

CBOW averages the context vectors and predicts the centre word:

\[
\hat{\mathbf{v}}
=
\frac{1}{2m}\sum_{i=1}^{2m}\mathbf{v}_{w_{o_i}},
\qquad
p(w_c\mid w_{o_1},\ldots,w_{o_{2m}})
=
\frac{\exp(\mathbf{u}_{w_c}^\top\hat{\mathbf{v}})}
{\sum_{w\in V}\exp(\mathbf{u}_w^\top\hat{\mathbf{v}})}.
\]

It is faster per example than skip-gram but tends to smooth over rare words.
Skip-gram performs better on small corpora and rare words, which is why most
modern derivations start from skip-gram.

### What the vectors encode

- **Similarity:** cosine similarity
  \(\cos(\mathbf{v}_a,\mathbf{v}_b)=\mathbf{v}_a^\top\mathbf{v}_b/(\|\mathbf{v}_a\|\|\mathbf{v}_b\|)\).
- **Analogy:** the famous
  \(\mathbf{v}_{\text{king}}-\mathbf{v}_{\text{man}}+\mathbf{v}_{\text{woman}}
  \approx \mathbf{v}_{\text{queen}}\).
- **Bias:** the same geometry also encodes social stereotypes; this is a
  property of the corpus, not a bug in the arithmetic.

## ELMo

Word2vec is static: "bank" has one vector whether it appears in "river bank" or
"bank account". ELMo (Peters et al., 2018) makes the representation a function
of the whole sentence.

A bidirectional LSTM language model is trained with

\[
\mathcal{L}_{\mathrm{biLM}}
=
-\sum_{t=1}^{T}
\Bigl(
\log p(w_t\mid w_{<t})
+
\log p(w_t\mid w_{>t})
\Bigr).
\]

For token \(k\), let \(\mathbf{h}_{k,j}\) be the hidden state at layer \(j\)
(\(j=0\) is the input layer, \(j=1,\ldots,L\) are the LSTM layers, in both
directions). The ELMo vector is a task-specific weighted sum:

\[
\operatorname{ELMo}_k
=
\gamma\sum_{j=0}^{L}s_j\,\mathbf{h}_{k,j}.
\]

The weights \(s_j\) and the scale \(\gamma\) are learned for the downstream
task while the biLM is frozen. The design intuition is that lower layers encode
syntax and morphology while higher layers encode semantics; the downstream task
chooses how much of each to use. ELMo is **feature-based**: the pretrained
network is not fine-tuned end to end.

## GPT

GPT (Radford et al., 2018, 2019) keeps the next-token objective but replaces
the LSTM with a decoder-only Transformer and fine-tunes the whole network. The
loss is

\[
\mathcal{L}_{\mathrm{LM}}
=
-\frac{1}{T}\sum_{t=1}^{T}
\log p_\theta(w_t\mid w_{<t}).
\tag{6}
\]

The causal mask ensures that position \(t\) cannot attend to positions
\(\ge t\). This is the same conditional-probability factorization as the
n-gram model, but the conditional is computed by self-attention over the whole
prefix rather than a fixed window of \(n-1\) words.

GPT unifies the earlier stages: the embedding matrix, the contextual encoder,
and the output head are trained together. There is no separate "word vector"
stage and no separate downstream feature extractor.

## Comparison

| Method | Representation | Contextual | Main limitation |
|---|---|---|---|
| One-hot | sparse identity | no | no similarity, \(O(\lvert V\rvert)\) |
| TF-IDF | sparse weighted bag | no | loses order, no semantics |
| \(n\)-gram | count table | local | sparsity, \(O(\lvert V\rvert^n)\) |
| word2vec | dense vector | no | one vector per word |
| ELMo | biLSTM hidden states | yes | sequential, hard to parallelise |
| GPT | Transformer hidden states | yes | data/compute hungry |

## See also

- [Transformer](transformer.md)
- [Multimodal learning](../multimodal/multimodal-learning.md)
- [Wikipedia: Word2vec](https://en.wikipedia.org/wiki/Word2vec)
- [Wikipedia: TF-IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Wikipedia: N-gram](https://en.wikipedia.org/wiki/N-gram)
- [Wikipedia: ELMo](https://en.wikipedia.org/wiki/ELMo)
- [Wikipedia: Generative pre-trained transformer](https://en.wikipedia.org/wiki/Generative_pre-trained_transformer)

## References

1. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013).
   *Distributed Representations of Words and Phrases and their
   Compositionality.* NeurIPS.
2. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient
   Estimation of Word Representations in Vector Space.* arXiv:1301.3781.
3. Goldberg, Y., & Levy, O. (2014). *word2vec Explained: Deriving Mikolov et
   al.'s Negative-Sampling Word-Embedding Method.* arXiv:1402.3722.
4. Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). *A Neural
   Probabilistic Language Model.* JMLR.
5. Peters, M. E., et al. (2018). *Deep Contextualized Word Representations.*
   NAACL.
6. Radford, A., et al. (2018). *Improving Language Understanding by Generative
   Pre-Training.* OpenAI technical report.
7. Radford, A., et al. (2019). *Language Models are Unsupervised Multitask
   Learners.* OpenAI technical report.
