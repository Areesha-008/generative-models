# Analysis (E.1–E.7)

<!--
Scaffold only: each question lists the data and figures that bear on it.
The answers must be written by the group. The brief marks AI-written work as zero, and you will be asked about these answers at the viva.
Delete this comment and the "Evidence" lists once the answers are written.
-->

## E.1 MAE: why mask 75% of an image when BERT masks only 15% of a sentence?

Evidence:
- `results/part_a_reconstructions.png`: masked input, reconstruction and original
- `results/part_a_pretrain_loss.png`, `results/part_a_pretrain_loss.csv`: masked MSE 0.0435 (epoch 1) → 0.0089 (epoch 4) → 0.0066 (epoch 100)
- Setup: 48 of 64 patches hidden (8×8 patches of 8×8 pixels), loss only on hidden patches (`results/checks_part_a.txt`)

Answer:

## E.2 MAE: which classes does the 160-label classifier confuse most, and why?

Evidence:
- `results/part_a_confusion_matrix.png`, `results/part_a_confusion_matrix.csv`
- `results/part_a_test_accuracy.txt`: 0.4981 on 5,400 test images (chance is 10%)
- Per-class accuracy: Industrial 0.818, Forest 0.817, Pasture 0.586, PermanentCrop 0.496, Residential 0.462, SeaLake 0.445, HerbaceousVegetation 0.417, River 0.391, AnnualCrop 0.327, Highway 0.234
- Largest confusions (true → predicted, count): AnnualCrop → PermanentCrop 172, SeaLake → Pasture 147, PermanentCrop → HerbaceousVegetation 116, HerbaceousVegetation → PermanentCrop 106, River → Highway 93, SeaLake → River 89

Answer:

## E.3 VAE: how did the reconstruction and KL terms change, and what would happen without KL?

Evidence:
- `results/part_b_loss.png`, `results/part_b_loss.csv`
- Train terms by epoch (nats per image):

  | Epoch | Reconstruction | KL | Total |
  | --- | --- | --- | --- |
  | 1 | 188.13 | 14.24 | 202.37 |
  | 10 | 116.25 | 22.23 | 138.47 |
  | 20 | 108.71 | 24.15 | 132.86 |
  | 30 | 104.88 | 25.15 | 130.03 |

- Test at epoch 30: 106.21 + 24.20 = 130.41
- `results/part_b_samples.png`: 64 samples from N(0, I)

Answer:

## E.4 VAE vs. diffusion: which samples are sharper, and why?

Evidence:
- `results/part_b_samples.png` (VAE)
- `results/part_c_samples.png` (DDPM, 40 characters × 8)
- `results/part_c_trajectory.png` (denoising of one sample)

Answer:

## E.5 Diffusion: which characters does the model write worst, and do they look like others?

Evidence:
- `results/part_c_samples.png`
- Blind test: `results/human_eval.csv` (`diffusion_blind` rows) and `results/part_c_blind_test_summary.txt`, after both members fill in their sheets and run `python part_c_diffusion/blind_test.py score`

Answer:

## E.6 RAG: which questions did retrieval fail on, why, and did the generator still answer?

Evidence: `results/part_d_retrieval_failures.md` has three questions with no relevant abstract in the top 10, each with its 5 passages, scores, the answer and the reference:
- Q4213: Is capmatinib effective for glioblastoma? (answered and cited [3]; did not say "I don't know")
- Q4456: What is F105-P? (said "I don't know")
- Q3807: Which main viral protein is targeted by the drug remdesivir?

Answer:

## E.7 RAG: why is Recall@k lower than Hit@k for the same k?

Evidence:
- `results/part_d_retrieval.csv`: Hit@5 0.8161 vs Recall@5 0.5863; Hit@10 0.8614 vs Recall@10 0.6024
- Hit@1 = Recall@1 = 0.6223
- Mean relevant abstracts per question: 8.66 (`results/part_d_data.txt`)
- `results/part_d_recall_at_k.png`

Answer:
