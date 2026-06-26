# VillainGPT — Attention Mechanism & Transformer Block

> **Week 2** of building GPT from scratch, one concept at a time.

VillainGPT is a from-scratch GPT-style language model trained on a dataset of villain names. This notebook builds on the MLP baseline from Week 1 and introduces the full transformer architecture — the same design that underpins ChatGPT, Claude, and every modern large language model.

---

## What's in this repo

```
villain-gpt/
├── notebooks/
│   └── villain_attention.ipynb   # Main notebook — run top to bottom in Colab
├── results/
│   ├── attention_loss.png        # Training & validation loss curves (generated)
│   └── attention_weights.png     # Attention heatmap for "sephiroth" (generated)
├── README.md
├── CHANGELOG.md
└── LICENSE
```

The `results/` folder is populated when you run the notebook — the two plots are saved automatically.

---

## Architecture

```
villains.txt
      ↓
(context=8, target) pairs  →  Train / Val / Test split
      ↓
Token Embedding (vocab_size × 64)
      +
Positional Embedding (8 × 64)
      ↓
┌─────────────────────────────────┐
│  Transformer Block × 3          │
│                                 │
│  x → LayerNorm                  │
│    → MultiHeadAttention(4 heads)│
│       ├ Head 0: Q,K,V (16-dim) │
│       ├ Head 1: Q,K,V (16-dim) │
│       ├ Head 2: Q,K,V (16-dim) │
│       └ Head 3: Q,K,V (16-dim) │
│    → concat + project           │
│    → + residual                 │
│                                 │
│  x → LayerNorm                  │
│    → FeedForward(64→256→64)     │
│    → + residual                 │
└─────────────────────────────────┘
      ↓
LayerNorm → Linear → vocab_size logits
      ↓
Cross entropy loss / Softmax sampling
```

### Hyperparameters

| Parameter    | Value | Description                                  |
|--------------|-------|----------------------------------------------|
| `n_embd`     | 64    | Embedding dimension                          |
| `n_heads`    | 4     | Parallel attention heads (head_size = 16)    |
| `n_layers`   | 3     | Stacked transformer blocks                   |
| `block_size` | 8     | Context window (characters)                  |
| `dropout`    | 0.45  | Dropout rate                                 |
| `batch_size` | 32    | Examples per training step                   |
| `max_steps`  | 10000 | Training steps                               |
| `lr`         | 1e-3  | AdamW learning rate                          |

---

## Concepts introduced

| Concept                | Why it matters                                                |
|------------------------|---------------------------------------------------------------|
| Query / Key / Value    | How each position decides what to attend to                   |
| Scaled dot-product     | Similarity score, scaled to prevent vanishing gradients       |
| Causal masking         | Prevents looking at future tokens — essential for generation  |
| Multi-head attention   | Multiple relationship patterns learned in parallel            |
| Positional embeddings  | Gives the model a sense of sequence order                     |
| LayerNorm              | Stabilises activations for deep network training              |
| Residual connections   | Clean gradient flow — enables stacking many blocks            |
| AdamW                  | Per-parameter adaptive learning rates                         |
| Forward hooks          | Inspect internal model values without modifying code          |

---

## Getting started

### Requirements

- Python 3.9+
- PyTorch ≥ 2.0
- matplotlib
- numpy
- Google Colab (recommended — the notebook uses `google.colab.files` for data upload)

### Running the notebook

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `notebooks/villain_attention.ipynb`
3. Run **Cell 1** — it will prompt you to upload `villains.txt`
4. Run all remaining cells top to bottom
5. The two result plots are saved automatically to the working directory

---

## Results

After 10,000 training steps the model is expected to achieve:

| Model                   | Test loss (cross-entropy) |
|-------------------------|--------------------------|
| Bigram (Week 1)         | ~2.5497                  |
| MLP, context=3 (Week 1) | ~2.35                    |
| **VillainGPT (this)**   | **< 2.35** ✓             |

Sample generated names (seed 42):

```
Morduvex  •  Zethralis  •  Karvon  •  Selivath  •  Drakul
```

---

## Series

| Week | Topic                                | Status      |
|------|--------------------------------------|-------------|
| 1    | Bigram model & MLP baseline          | ✅ Complete  |
| 2    | Attention & Transformer (this repo)  | ✅ Complete  |
| 3    | Full GPT — larger scale, real text   | 🔜 Coming   |

---

## License

MIT — see [LICENSE](LICENSE).
