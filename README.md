# Mini LLM From Scratch (Educational Demo)

This project helps you **learn deeply** by building a tiny decoder-only language model (GPT-style) from first principles.

It is intentionally small, readable, and hackable.

## What You Will Learn

1. How text is turned into tokens.
2. How causal self-attention works.
3. How transformer blocks are stacked.
4. How next-token training works.
5. How text generation (sampling) works.

## Project Structure

- `src/tokenizer.py`: character-level tokenizer.
- `src/bpe_tokenizer.py`: simple BPE tokenizer (subword).
- `src/model.py`: mini GPT decoder model.
- `src/data.py`: text loading + batching.
- `src/train.py`: training loop.
- `src/generate.py`: load model + generate text.
- `data/tiny_corpus.txt`: starter dataset.
- `study_roadmap.md`: deep learning path + exercises.

## Setup

```bash
cd /Users/bytedance/Documents/codex/mini_llm_from_scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python -m src.train \
  --data_path data/tiny_corpus.txt \
  --max_steps 1500 \
  --batch_size 32 \
  --block_size 96 \
  --n_embed 128 \
  --n_head 4 \
  --n_layer 4 \
  --eval_interval 100
```

Train with BPE tokenizer:

```bash
python -m src.train \
  --data_path data/tiny_corpus.txt \
  --tokenizer bpe \
  --bpe_vocab_size 180 \
  --bpe_min_pair_freq 2 \
  --max_steps 1500
```

Artifacts are saved in `checkpoints/`:
- `model.pt`
- `meta.json`

## Generate

```bash
python -m src.generate \
  --ckpt_dir checkpoints \
  --prompt "Once upon" \
  --max_new_tokens 120 \
  --temperature 0.9 \
  --top_k 30
```

`src.generate` auto-detects whether checkpoint metadata uses `char` or `bpe`.

## Suggested Learning Path

Read and run in this order:

1. `src/tokenizer.py`
2. `src/model.py`
3. `src/train.py`
4. `src/generate.py`
5. `study_roadmap.md`

## Notes

- This is a **demo** for understanding core ideas, not a production LLM.
- You can swap in a larger dataset and tune hyperparameters to improve quality.
