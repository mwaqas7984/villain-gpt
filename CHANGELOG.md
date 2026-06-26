# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Planned
- Week 3 notebook: full GPT on real text with a proper tokenizer
- `villains.txt` dataset included in repo
- `requirements.txt` / `environment.yml` for reproducible installs
- Script to run training headlessly (no Colab dependency)

---

## [0.2.0] — 2025 (Week 2)

### Added
- `villain_attention.ipynb` — full transformer implementation
- `Head` module: single causal self-attention head with scaled dot-product and causal mask
- `MultiHeadAttention` module: `n_heads` heads in parallel with output projection
- `FeedForward` module: two-layer MLP with 4× hidden expansion and GELU activation
- `TransformerBlock` module: attention + feed-forward with pre-norm and residual connections
- `VillainGPT` model: token embedding, positional embedding, `n_layers` transformer blocks, final LayerNorm, and output projection
- AdamW optimizer replacing plain SGD
- Dropout regularisation (`p=0.45`)
- Training loop with mini-batching and validation every 1,000 steps
- Loss curve plot saved as `attention_loss.png`
- Attention weight heatmap (forward hook on Head 0, Block 0) saved as `attention_weights.png`
- Name generation via autoregressive sampling
- Final three-way evaluation (train / val / test) with comparison against baselines

### Changed
- Context window extended from 3 → 8 characters (`block_size = 8`)
- Model depth increased to 3 stacked transformer blocks
- Embedding dimension set to 64 (was implicit in MLP layer sizes)

### Performance
- Beats bigram baseline (2.5497) and MLP baseline (~2.35) on test loss

---

## [0.1.0] — 2025 (Week 1)

### Added
- Bigram counting model
- MLP with `block_size=3` context window
- Train / val / test split (80 / 10 / 10)
- Cross-entropy loss tracking
- Basic name generation
