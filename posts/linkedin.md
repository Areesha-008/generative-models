Our AI cited its source and still answered wrong.

We asked it: "Is capmatinib effective for glioblastoma?"
It said yes, with a citation. The correct answer is no.

That answer taught us more than anything else in our generative models project. We built four models from scratch in PyTorch, trained each one on a single Colab GPU, and put all four behind one web app:

🛰️ Masked autoencoder
Sees 25% of a satellite image and rebuilds the other 75%. With just 16 labels per class, it identifies land cover at 49.8% accuracy (10 classes, so chance is 10%). Pretraining took 2.6 minutes.

✍️ Variational autoencoder
Compresses a handwritten Urdu character into 16 numbers, then generates new characters from random noise.

🌫️ Diffusion model
Draws any of 40 Urdu characters on request, starting from pure noise and denoising over 1,000 steps.

🧬 RAG over 40,181 PubMed abstracts
Finds a relevant paper in its top 10 results for 86% of questions, then answers with citations using a 1.5B-parameter model.

Three lessons:

1️⃣ Test the math before you train.
Small checks ("the loss ignores visible patches", "the KL term is never negative") caught most of our bugs for free. The one that slipped through only appeared in GPU mixed precision.

2️⃣ Self-supervision pays off when labels are scarce.
160 labels plus a frozen pretrained encoder gave about 5× chance accuracy.

3️⃣ Evaluate RAG in two halves.
In the capmatinib case, the relevant trial never reached the model. It found a drug summary saying capmatinib was "being developed for" glioblastoma and turned that into "is effective." Measuring retrieval separately showed us the real failure.

A citation doesn't make an answer correct.

The full write-up, with code and figures, is linked in the comments 👇

Built with [teammate tags] for [course name].

#MachineLearning #GenerativeAI #DiffusionModels #RAG #PyTorch #DeepLearning #AI

---
First comment (post this yourself right after publishing):
📖 Full write-up: [Medium link]
💻 Code: [repo link]
