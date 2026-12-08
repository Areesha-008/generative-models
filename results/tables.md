# Results tables

Numbers copied from the files named under each table. "pending" means the run or the human review hasn't been done yet.

## Table 1 – Data

| Dataset | Count |
| --- | --- |
| EuroSAT train / test images | 16,200 / 5,400 |
| EuroSAT labelled images used | 160 (16 per class) |
| UHaT character classes | 40 |
| UHaT train / test images | 28,328 / 4,747 |
| BioASQ abstracts | 40,181 |
| BioASQ chunks (150 words, 30 overlap) | 79,332 |
| BioASQ test questions | 707 |
| Mean relevant abstracts per test question | 8.66 |

Sources: `starter/results/check_starter_output.txt`, `results/part_d_data.txt`.

## Table 2 – Training

| Model | Parameters | Final training loss | Time / GPU |
| --- | --- | --- | --- |
| MAE (encoder + decoder) | 3,173,248 | 0.00658 (masked-patch MSE) | 2.6 min / NVIDIA L4 |
| VAE | 220,385 | 130.03 (negative ELBO, nats) | 0.5 min / A100-SXM4-40GB |
| DDPM U-Net | 4,028,353 | 0.0231 (noise MSE) | 12.8 min / A100-SXM4-40GB |

Sources: `results/part_a_training.txt`, `results/part_b_training.txt`, `results/part_c_training.txt`.

## Table 3 – Image results

| Metric | Value |
| --- | --- |
| MAE few-label classifier: test accuracy (5,400 images) | 0.4981 |
| VAE: test negative ELBO = reconstruction + KL (nats) | 130.41 = 106.21 + 24.20 |
| Diffusion blind test: member 1 / member 2 correct (of 40) | pending |
| Diffusion blind test: images where both members agreed (of 40) | pending |

Sources: `results/part_a_test_accuracy.txt`, `results/part_b_training.txt`, `results/part_c_blind_test_summary.txt`.

## Table 4 – Retrieval (all 707 test questions)

| Hit@1 | Hit@5 | Hit@10 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.6223 | 0.8161 | 0.8614 | 0.6223 | 0.5863 | 0.6024 | 0.7061 |

Source: `results/part_d_retrieval.csv`.

## Table 5 – Generation (first 100 test questions)

| Metric | Value |
| --- | --- |
| ROUGE-L F | 0.2656 |
| Citation precision | 0.6364 (112 / 176) |
| "I don't know" rate | 0.16 |
| Human: supported, member 1 / member 2 (of 20) | pending |
| Human: correct, member 1 / member 2 (of 20) | pending |

Sources: `results/part_d_generation.txt`, `results/part_d_human_summary.txt`.
