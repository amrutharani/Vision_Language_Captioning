# Vision-Language Captioning with Adaptive Attention (Minimal runnable example)

This is a minimal, Colab-friendly demo of a **CNN–RNN captioning** pipeline with **Bahdanau (additive) attention**.
It is NOT a full-scale Flickr8k training repo, but a self-contained example that runs quickly on a toy dataset so you can inspect the model and try out training/evaluation.

## What is included
- `data/sample_images/` — 6 small synthetic images and `captions.json` with simple captions.
- `scripts/train.py` — trains the encoder-decoder with attention on the toy data.
- `scripts/evaluate.py` — generates captions and computes BLEU-1 score on the toy set.
- `models/` — saved checkpoints (created after running training).
- `requirements.txt` — to install required packages.

## Quickstart (Colab or local)
1. Create a Python environment and install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Train for a tiny demo (will run fast):
   ```bash
   python scripts/train.py --epochs 3 --batch 2
   ```
3. Evaluate / generate captions:
   ```bash
   python scripts/evaluate.py
   ```

This repo uses a tiny toy dataset so you can explore the code paths for attention, encoder, and decoder. Replace `data/` with Flickr8k images and captions to scale up.
