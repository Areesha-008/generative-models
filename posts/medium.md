# Our AI Cited Its Source and Still Got It Wrong

## Lessons from building four generative models from scratch: a masked autoencoder, a VAE, a diffusion model and a RAG system

*Satellite tiles, handwritten Urdu and PubMed questions. Each model is small enough to train on one Colab GPU, and three of the four trained in under 15 minutes.*

<!-- COVER IMAGE: posts/project_overview_3d.png -->

---

We asked our question-answering system a simple medical question: **"Is capmatinib effective for glioblastoma?"**

It answered *yes*, attached a citation to a real PubMed abstract, and sounded completely sure of itself.

The correct answer is **no**.

Working out *why* it got this wrong turned out to be the most useful part of a project where we built four generative models from scratch in PyTorch. We'll get to the capmatinib answer in Part D. First, here's the whole system.

> **TL;DR**
> - **MAE:** pretrained on unlabelled satellite tiles in 2.6 min, then reached **49.8%** accuracy from just **160 labels** (chance: 10%).
> - **VAE:** compresses an Urdu character into **16 numbers**. Test negative ELBO: **130.4 nats**.
> - **Diffusion:** a **4M-parameter** U-Net that draws any of 40 characters on request, trained in **12.8 min**.
> - **RAG:** **Hit@10 0.86** over 40k abstracts. Its worst failures were retrieval failures that the generator dressed up as confident answers.

---

## The setup: four models, no shared weights

| Part | Model | Data | Job |
| --- | --- | --- | --- |
| A | Masked autoencoder (MAE) | EuroSAT satellite tiles | Rebuild hidden patches, then classify land cover from 16 labels per class |
| B | Variational autoencoder (VAE) | UHaT handwritten Urdu | Compress a character into a 16-number code |
| C | Diffusion (DDPM) | UHaT handwritten Urdu | Draw a requested character from noise |
| D | Retrieval-augmented generation (RAG) | BioASQ / PubMed | Answer biomedical questions with citations |

The four models never share weights. They meet only in a four-tab Gradio app, where you can mask a satellite tile, blend two handwritten characters, sample new ones, or ask a biomedical question.

---

## Rule #1: test the maths before you train

Before any training run, every model had to pass a few assertions:

- The MAE hides **exactly 48 of 64** patches, and its loss ignores the visible ones.
- The VAE's KL term is **never negative**, and it is **exactly 0** when μ = 0 and log σ² = 0.
- At the last diffusion step, **ᾱ_T ≈ 4 × 10⁻⁵**, so the input really is almost pure noise.
- Every RAG chunk is **≤ 150 words**, every embedding has **unit length**, and a perfect ranking scores **1.0** on every metric.

They take seconds to run and catch the bugs that otherwise cost you a training run: a flipped sign, a missing mask, an unnormalised vector. The VAE's KL term, for example, is one line, and the check makes sure that line is right:

```python
def kl_divergence(mu, logvar):
    """KL(q(z|x) || N(0, I)), averaged over the batch. Never negative."""
    per_image = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return per_image.mean()
```

**All checks passed, and the first MAE run still crashed on step one.** Under bf16 autocast, the decoder's tokens came out as `bfloat16` while the learned mask token stayed `float32`, and `scatter()` refused to mix the two. The fix was one cast:

```python
# Under autocast the tokens are bfloat16; scatter needs both sides in one dtype.
full = self.mask_token.expand(n, NUM_PATCHES, dim).to(tokens.dtype).clone()
full = full.scatter(1, idx, tokens)
```

Our checks ran in float32 on a CPU, so they could never see a bug that only appears in mixed precision on a GPU. **Run at least one real training step in your real precision before you trust the pipeline.**

---

## Part A: seeing a satellite image through 16 keyholes

Each 64 × 64 EuroSAT tile is cut into an 8 × 8 grid of patches. We hide 48 of them at random (**75%**), give the remaining 16 to a 6-layer Transformer encoder, and ask a 2-layer decoder to rebuild the hidden ones. The model has 3.17M parameters, and the loss counts only the patches it couldn't see:

```python
def masked_mse(pred, target, mask):
    per_patch = (pred - target).pow(2).mean(dim=-1)   # (N, 64)
    return (per_patch * mask).sum() / mask.sum()      # hidden patches only
```

Pretraining on 16,200 **unlabelled** tiles for 100 epochs took **2.6 minutes on an NVIDIA L4**. The loss dropped from 0.0435 to 0.0089 in four epochs, held flat until about epoch 30, then slowly fell to **0.0066**.

<!-- IMAGE: results/part_a_reconstructions.png
Caption: Top row: what the model sees. Middle: its reconstruction. Bottom: the original tile. -->

The reconstructions show what a small MAE actually learns. Colour, brightness and coarse layout come back: a river stays dark blue and a crop field stays beige. Fine detail like rooftops and field edges comes back as soft blocks.

**The real test is what those features are worth.** We froze the encoder and trained only a single linear layer on **160 labelled images** (16 per class). On 5,400 unseen test tiles it scored **49.8%** across 10 classes. Chance is 10%.

<!-- IMAGE: results/part_a_confusion_matrix.png
Caption: Rows are the true class, columns the predicted class. -->

The confusion matrix tells you more than the accuracy does:

| Easiest | Hardest | Most confused (true → predicted) |
| --- | --- | --- |
| Forest 82% | Highway 23% | AnnualCrop → PermanentCrop (172) |
| Industrial 82% | AnnualCrop 33% | SeaLake → Pasture (147) |
| Pasture 59% | River 39% | PermanentCrop ↔ HerbaceousVegetation (116 / 106) |

Most of these mistakes are between classes that look alike from orbit at 64 × 64 pixels. That's about what you'd expect from features learned without a single label.

---

## Part B: a handwritten character in 16 numbers

The VAE is deliberately tiny: **220K parameters**. It maps a 28 × 28 Urdu character to a 16-dimensional Gaussian and decodes it back. Training on 28,328 images of 40 characters for 30 epochs took **30 seconds on an A100**.

On the test set: **negative ELBO = 130.41 nats = 106.21 reconstruction + 24.20 KL.**

During training, the reconstruction term kept falling while the KL term *rose* from 14 to 25 nats. The model learned to spend more of its information budget on the latent code as that code became useful.

<!-- IMAGE: results/part_b_samples.png
Caption: 64 characters decoded from random points in the latent space. -->

<!-- IMAGE: results/part_b_interpolation.png
Caption: Walking a straight line between two characters' codes. -->

The interpolation is the best demo: pick two characters, walk the straight line between their codes, and watch one shape turn into the other.

---

## Part C: drawing from pure noise

For conditional generation we trained a DDPM with **T = 1,000** noise steps and a **4.03M-parameter U-Net** that also receives the character label. Forty epochs took **12.8 minutes on an A100**, ending at a noise-prediction MSE of **0.0231**.

<!-- IMAGE: results/part_c_forward_noise.png
Caption: The forward process destroys a character step by step, t = 0 → 999. -->

<!-- IMAGE: results/part_c_samples.png
Caption: 8 generated samples for each of the 40 characters. -->

The cost shows up at sampling time: **1,000 network calls per image**. In our app, 8 samples take 15–60 seconds on a laptop, while the VAE decodes in milliseconds. In practice you're trading sample quality against sampling speed, and much of modern diffusion research works on that trade-off.

To check whether the samples are actually recognisable, we set up a **blind test**: 40 numbered samples, each team member labelling them alone, and an answer key nobody opens until both sheets are in. *[Result to be added once the blind test is complete.]*

---

## Part D: the confident wrong answer

The last system answers biomedical questions from BioASQ:

1. **Chunk** 40,181 PubMed abstracts into 150-word windows with 30-word overlap, giving **79,332 chunks**.
2. **Embed** every chunk with `all-MiniLM-L6-v2`, using mean pooling over real tokens and L2 normalisation.
3. **Search** with one matrix product (`queries @ chunks.T`). An abstract's score is the score of its best chunk.
4. **Generate** with `Qwen2.5-1.5B-Instruct` over the top 5 chunks, using greedy decoding. The model is told to cite passages as [1]–[5] or to say "I don't know".

**Retrieval (all 707 test questions):**

| Hit@1 | Hit@5 | Hit@10 | MRR@10 |
| --- | --- | --- | --- |
| 0.622 | 0.816 | 0.861 | 0.706 |

**Generation (first 100 questions):** ROUGE-L **0.266**, citation precision **0.636** (112 of 176 citations point to a relevant abstract), and an "I don't know" rate of **16%**.

### Back to capmatinib

Only one abstract in the corpus answers the question: a trial that found *no clear activity* in recurrent glioblastoma. **It wasn't in the top 10.**

Instead, the retriever ranked a drug-approval summary third. That summary says capmatinib's clinical development for glioblastoma *"is ongoing."* The model turned "being developed for" into:

> *"Capmatinib is effective for the treatment of glioblastoma. [3]"*

The citation is real, and the passage it points to doesn't support the claim. **The citation made a wrong answer look more trustworthy.**

If we had measured only the final answer, we'd have blamed the language model. Because we measured retrieval separately (Hit@10 = 0 for this question), we could see the real failure: **the generator never saw the evidence.** That's why every answer in our app carries a "not medical advice" notice.

---

## Five takeaways

1. **Write numerical checks first.** They're cheap and catch most shape, sign and normalisation bugs. Then run one step in your real training precision, which is where our worst bug was.
2. **Small models are fast to iterate on.** Three of our four models trained in under 15 minutes on one GPU, so we could afford to experiment.
3. **Self-supervision pays off with few labels.** A frozen MAE encoder plus 160 labels reached about 5× chance.
4. **Evaluate RAG in two halves.** Retrieval metrics tell you whether the model ever had the evidence. Answer metrics alone would have hidden the cause of our worst failures.
5. **A citation isn't proof.** A cited claim is only as good as the passage behind it, and only if the passage actually says it.

---

*The code, a Colab notebook that trains everything end to end, and the Gradio app are on GitHub: **[repo link]***

*Built with [teammates] for [course name]. Datasets: EuroSAT, UHaT (Urdu Handwritten Text) and BioASQ.*

*Tags: Machine Learning · Generative AI · Diffusion Models · Retrieval Augmented Generation · PyTorch*
