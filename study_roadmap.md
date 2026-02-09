# Deep Study Roadmap: Build an LLM From Scratch

Use this project as your base. Move phase by phase.

## Phase 1: Core Mechanics (Now)

Goal: Understand the full training loop end-to-end.

1. Read `src/tokenizer.py` and explain each function in your own words.
2. In `src/model.py`, trace tensor shapes through one forward pass.
3. Run training and observe train/val loss trends.
4. Generate samples with different `temperature` and `top_k`.

Questions to answer:
- Why must causal masking block future tokens?
- Why do we add positional embeddings?
- Why does cross-entropy fit next-token prediction?

## Phase 2: Improve Tokenization

Goal: Move from char-level to subword-level.

Tasks:
1. Run the included `src/bpe_tokenizer.py` path with `--tokenizer bpe`.
2. Compare vocab size, training speed, and output quality vs `--tokenizer char`.
3. Extend tokenizer with `<BOS>`, `<EOS>`, `<PAD>` special tokens.

## Phase 3: Stabilize Training

Goal: Learn optimization details used in real models.

Tasks:
1. Add learning rate warmup + cosine decay.
2. Add gradient clipping.
3. Add mixed precision training (fp16/bf16).
4. Log perplexity (`exp(loss)`) and compare runs.

## Phase 4: Scale the Dataset

Goal: Learn the data side of LLMs.

Tasks:
1. Replace `tiny_corpus.txt` with a larger text corpus.
2. Build a streaming text loader for large files.
3. Track overfitting using separate validation sets.

## Phase 5: Architecture Experiments

Goal: Understand why modern LLMs differ.

Tasks:
1. Replace learned positional embeddings with RoPE.
2. Try RMSNorm instead of LayerNorm.
3. Compare GELU vs SwiGLU feed-forward.
4. Tie input embedding and output projection weights.

## Phase 6: Inference Quality

Goal: Understand decoding behavior.

Tasks:
1. Add nucleus sampling (`top_p`).
2. Add repetition penalty.
3. Compare greedy vs top-k vs top-p outputs.
4. Build a tiny chat loop script.

## Phase 7: Evaluation and Debugging

Goal: Build ML engineering habits.

Tasks:
1. Add unit tests for tokenizer and batching.
2. Assert tensor shapes in model forward pass.
3. Save and resume optimizer state.
4. Reproduce same run with fixed seed.

## Suggested Exercises

1. Reduce model size by half and compare loss curve.
2. Increase `block_size` and observe coherence changes.
3. Train on your own writing and inspect style imitation.
4. Visualize attention maps for a sample sequence.

## Reality Check

This demo teaches key concepts, but production LLMs add:
- massive datasets
- distributed training
- advanced tokenization
- larger context and models
- heavy evaluation and safety pipelines

The best path is iterative: understand one small model fully, then scale one dimension at a time.
