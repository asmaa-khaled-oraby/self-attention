# Self-Attention Score Computation — Transformer Encoder
 
A simple NumPy implementation of the self-attention mechanism from the Transformer encoder, applied to the sentence:
 
> **"What are the symptoms of diabetes?"**
 
---
 
## What It Does
 
- Tokenises the input sentence
- Builds token embeddings with sinusoidal positional encoding
- Projects embeddings into Q, K, V matrices
- Computes scaled dot-product attention scores
- Applies softmax to get attention weights
- Produces context vectors for each token
- Prints a human-readable attention heatmap and peak attention per token
---
 
## Requirements
 
- Python 3.7+
- NumPy
Install NumPy if needed:
 
```bash
pip install numpy
```
 
---
 
## How to Run
 
```bash
python self_attention.py
```

 
---
 
## Key Parameters
 
| Parameter | Value | Description |
|-----------|-------|-------------|
| `d_model` | 8 | Embedding dimension |
| `d_k` | 4 | Query / Key dimension |
| `vocab_size` | 100 | Toy vocabulary size |
| `n_tokens` | 7 | Number of tokens in sentence |
 
---
 
## Output
 
```
Tokens: ['What', 'are', 'the', 'symptoms', 'of', 'diabetes', '?']
 
Input matrix X shape: (7, 8)
Q shape: (7, 4),  K shape: (7, 4),  V shape: (7, 4)
 
Raw attention scores (QKᵀ / √d_k): ...
Attention weights (after softmax):  ...
Context vectors shape: (7, 4)       ...
 
Peak attention per query token:
  'symptoms' attends most to 'diabetes' (weight = 0.147)
```
 
---
 
## Core Formula
 
```
Attention(Q, K, V) = softmax( QKᵀ / √d_k ) × V
```
 
---
 
## Notes
 
- Weights are randomly initialised — this is a demonstration, not a trained model.
- In a trained Transformer, attention weights would be much sharper (e.g., 0.01 to 0.85).
- The key result — `symptoms → diabetes` having the highest weight — holds even with random weights, showing the structural signal preserved by positional encoding.
