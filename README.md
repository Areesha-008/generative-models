# Generative models

Four separate research systems, trained apart and shown together in one web app.

| Part | Folder | Job |
| --- | --- | --- |
| A. Masked autoencoder | `part_a_mae/` | Reconstruct EuroSAT tiles, then classify land cover from 16 labels per class |
| B. Variational autoencoder | `part_b_vae/` | Compress a handwritten Urdu character into a 16-number code |
| C. Diffusion | `part_c_diffusion/` | Denoise toward a requested Urdu character |
| D. Retrieval-augmented generation | `part_d_rag/` | Retrieve PubMed abstracts and answer with citations |

The four models never share weights. They meet only in `app/`.

```
starter/            data loading and the starter check
part_a_mae/         MAE pretraining and few-label classifier
part_b_vae/         VAE
part_c_diffusion/   DDPM schedule, training, sampling
part_d_rag/         chunking, index, search, generation
results/            tables, figures, analysis.md
app/                four-tab front end
```

Weights are not committed. Links go here once the checkpoints exist.

## Setup

```bash
pip install -r requirements.txt
```

EuroSAT and BioASQ download from Hugging Face the first time they are loaded. For UHaT, download `data.zip` from Zenodo (or Kaggle) and unzip it into `starter/data/uhat/`. The loader finds the character train and test folders by name.

## Check the starter

```bash
cd starter
python check_starter.py
```

Our output (Colab A100, from `starter/results/check_starter_output.txt`, download progress bars removed):

```
EuroSAT train (16200, 3, 64, 64) test (5400, 3, 64, 64)
few-label subset: 160 images; patches per image: (8, 64, 192)
UHaT train (28328, 1, 28, 28) test (4747, 1, 28, 28) classes: 40
class names: ['alif', 'alif mad aa', 'ayn', 'baa', 'bari yaa', 'cheey', 'choti yaa', 'daal', 'dhaal', 'faa', 'gaaf', 'ghain', 'haa1', 'haa2', 'haa3', 'hamza', 'jeem', 'kaaf', 'khaa', 'laam', 'meem', 'noon', 'noonghunna', 'paa', 'qaaf', 'raa', 'rhraa', 'seen', 'seey', 'sheen', 'swaad', 'taa', 'ttaa', 'twa', 'waw', 'zaaa', 'zaal', 'zhaa', 'zwaa', 'zwaad']
BioASQ corpus: 40181 abstracts; test questions: 707
example: Is capmatinib effective for glioblastoma? | relevant ids: [31776899]
```

The two grids are written to `starter/results/` (`eurosat_examples.png`, `uhat_examples.png`).

## Train Parts A–C

On Colab (A100), open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) and run it top to bottom. It mounts Drive, clones the repo, downloads UHaT, runs the starter check and the numerical checks, and trains all three models. Checkpoints go to Drive. `results/` is copied to Drive after each part.

To run the same steps by hand, from the repo root:

```bash
python part_a_mae/model.py            # self-checks
python part_b_vae/model.py
python part_c_diffusion/diffusion.py
python part_a_mae/pretrain.py         # 100 epochs, then reconstructions
python part_a_mae/classify.py         # few-label classifier, accuracy, confusion matrix
python part_b_vae/train.py            # 30 epochs, reconstructions, samples, interpolation
python part_c_diffusion/train.py      # 40 epochs, forward noising, 40x8 samples, denoising
python part_c_diffusion/blind_test.py generate   # one shuffled sample per character
```

**Blind test (§3.3).** `generate` writes `results/part_c_blind_test.png`, which has 40 numbered images, and one blank sheet per member: `results/blind_member1.csv` and `results/blind_member2.csv`. Each member fills in the `guess` column alone, using names from `results/part_c_blind_test_names.txt`. Don't open `results/part_c_blind_key.csv` until both sheets are done. Then run:

```bash
python part_c_diffusion/blind_test.py score
```

This writes the `diffusion_blind` rows of `results/human_eval.csv` and the Table 3 numbers to `results/part_c_blind_test_summary.txt`.

On a GPU the training data is held in GPU memory, and Parts A and C train under bfloat16 autocast. Set `AMP=0` to train in float32. Each script saves its checkpoint after every epoch to `part_x/checkpoints/`, which git ignores. It also writes parameters, final loss and time to `results/part_x_training.txt` for Table 2.

## Part D: RAG

Retriever: `sentence-transformers/all-MiniLM-L6-v2`. Generator: `Qwen/Qwen2.5-1.5B-Instruct` in float16. Both are loaded through `transformers` only. From the repo root:

```bash
python part_d_rag/index.py            # D.1–D.2 chunk (150 words, 30 overlap), embed, save part_d_rag/index/
python part_d_rag/checks.py           # §3.6 chunk length, unit norms, perfect-retriever metrics
python part_d_rag/eval_retrieval.py   # D.3–D.4 Hit/Recall@1,5,10, MRR@10, Recall@1..20 plot
python part_d_rag/eval_generation.py  # D.5–D.6 100 answers, ROUGE-L, citation precision, "I don't know" rate
python part_d_rag/human_eval.py generate   # 20 answers (fixed seed) for both members to mark
python part_d_rag/human_eval.py score      # after both sheets are filled in
```

| File | Content |
| --- | --- |
| `part_d_rag/chunking.py` | D.1 word chunks |
| `part_d_rag/encoder.py` | D.2 MiniLM with attention-masked mean pooling and L2 normalisation |
| `part_d_rag/index.py` | D.2 builds and loads the chunk index |
| `part_d_rag/search.py` | D.3 one matrix product per batch of questions; abstract score = best chunk |
| `part_d_rag/metrics.py` | §3.4–3.5 Hit@k, Recall@k, MRR@10, citations, "I don't know" detection |
| `part_d_rag/generator.py` | D.5 prompt over the top 5 chunks, chat template, greedy decoding, 256 new tokens |

Outputs in `results/`: `part_d_retrieval.csv` (Table 4), `part_d_recall_at_k.png`, `part_d_data.txt` (Table 1), `rag_answers.jsonl`, `part_d_generation.txt` (Table 5), `part_d_retrieval_failures.md` (E.6), `samples.md` (4.7), and the `rag_*` rows of `human_eval.csv`.

## App

`app/app.py` is a Gradio app with one tab per part, all running the trained models:

| Tab | What it does |
| --- | --- |
| MAE | Pick a EuroSAT test tile (slider or **Random tile**) and a mask seed. Shows the masked input, the reconstruction, the original, and the linear probe's predicted land-cover class with the true one. |
| VAE | **New random characters** decodes 16 codes from N(0, I). Pick characters A and B and slide w to decode (1 − w)·mu_A + w·mu_B, with the 10-step strip below. |
| Diffusion | Pick a character and a seed; the DDPM draws 8 new samples with 1000 steps. |
| RAG | Type a question. Shows the answer with the medical notice beneath it, then the 5 retrieved passages with abstract id and score, cited ones first. |

It needs these files, which git ignores:

| File | Made by |
| --- | --- |
| `part_a_mae/checkpoints/mae.pt`, `classifier_head.pt` | `pretrain.py`, `classify.py` |
| `part_b_vae/checkpoints/vae.pt` | `part_b_vae/train.py` |
| `part_c_diffusion/checkpoints/unet.pt` | `part_c_diffusion/train.py` |
| `part_d_rag/index/` | `part_d_rag/index.py` |
| `starter/data/uhat/` | the UHaT download (character names and test images) |

After a Colab run they are all on Drive under `generative-models-runs/`; copy them to the same paths here, or download the weights from the links above. Then, from the repo root:

```bash
python app/app.py
```

Open http://127.0.0.1:7860. Add `--share` for a public link (this is what the last notebook cell does on Colab). Each model loads the first time its tab is used. The app picks `cuda`, then Apple `mps`, then `cpu`; set `APP_DEVICE` to override. On a laptop the diffusion tab takes 15–60 s and a RAG answer 10–30 s.

Screenshots (F.1):

<!-- Add after training: results/app_mae.png, app_vae.png, app_diffusion.png, app_rag.png -->

## Numerical checks

These catch the usual bugs. Each implementation has to satisfy them.

- MAE masks exactly 48 of 64 patches, and the loss ignores the visible ones.
- The VAE's KL is never negative, and it is 0 when μ = 0 and log σ² = 0.
- At the last diffusion step, ᾱ_T is about 4×10⁻⁵, so the image is almost pure noise.
- Every RAG chunk is at most 150 words, every embedding has length 1, and a perfect ranking scores 1 on Hit, Recall, and MRR.

Our output (Colab A100, from `results/checks_part_*.txt`):

```
$ python part_a_mae/model.py
checks passed
hidden patches per image: 48
encoder 6 layers, decoder 2 layers
classifier logits: (4, 10)

$ python part_b_vae/model.py
checks passed
logits (4, 1, 28, 28) mu (4, 16)
kl at N(0, I): 0.0

$ python part_c_diffusion/diffusion.py
checks passed
alpha_bar_T: 4.035830352222547e-05
U-Net parameters: 4028353
noise loss: 0.9550320506095886

$ python part_d_rag/checks.py
chunks: 79332  longest chunk: 150 words (limit 150)
chunk embedding norms: min 1.000000  max 1.000000
question embedding norms: min 1.000000  max 1.000000
perfect retriever: hit@1 1.0000  hit@5 1.0000  hit@10 1.0000  recall@1 1.0000  recall@5 1.0000  recall@10 1.0000  mrr@10 1.0000
all RAG checks passed
```

The noised image at t = 999 is the last column of `results/part_c_forward_noise.png`.

## Results

All five tables are in [`results/tables.md`](results/tables.md). The analysis questions (E.1–E.7) are answered in [`results/analysis.md`](results/analysis.md).

| Part | Headline |
| --- | --- |
| A. MAE | few-label test accuracy 0.498 (160 labels, 10 classes); final masked MSE 0.0066 |
| B. VAE | test negative ELBO 130.41 nats = 106.21 reconstruction + 24.20 KL |
| C. Diffusion | final noise MSE 0.0231; blind test pending |
| D. RAG | Hit@10 0.861, MRR@10 0.706; ROUGE-L 0.266, citation precision 0.636, "I don't know" 16% |

Figures in `results/`:

| Part | Files |
| --- | --- |
| A | `part_a_pretrain_loss.png`, `part_a_reconstructions.png`, `part_a_confusion_matrix.png` |
| B | `part_b_loss.png`, `part_b_reconstructions.png`, `part_b_samples.png`, `part_b_interpolation.png` |
| C | `part_c_forward_noise.png`, `part_c_samples.png` (40 × 8), `part_c_trajectory.png`, `part_c_loss.png` |
| D | `part_d_recall_at_k.png` |

RAG samples (4.7) are in [`results/samples.md`](results/samples.md), and the retrieval failures (E.6) in [`results/part_d_retrieval_failures.md`](results/part_d_retrieval_failures.md).
