import argparse
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .bpe_tokenizer import BPETokenizer
from .data import get_batch, load_text, train_val_split
from .model import GPTConfig, MiniGPT
from .tokenizer import CharTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def estimate_loss(
    model: MiniGPT,
    train_data: np.ndarray,
    val_data: np.ndarray,
    eval_iters: int,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for split_name, split_data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(split_data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[split_name] = float(np.mean(losses))
    model.train()
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny GPT-style language model.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", type=str, choices=("char", "bpe"), default="char")
    parser.add_argument("--bpe_vocab_size", type=int, default=200)
    parser.add_argument("--bpe_min_pair_freq", type=int, default=2)

    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--eval_iters", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=96)

    parser.add_argument("--n_embed", type=int, default=128)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    text = load_text(args.data_path)
    if args.tokenizer == "char":
        tokenizer = CharTokenizer.from_text(text)
    else:
        tokenizer = BPETokenizer.train(
            text,
            target_vocab_size=args.bpe_vocab_size,
            min_pair_freq=args.bpe_min_pair_freq,
        )

    encoded = np.array(tokenizer.encode(text), dtype=np.int64)
    train_data, val_data = train_val_split(encoded, split_ratio=0.9)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embed=args.n_embed,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )

    model = MiniGPT(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Train tokens: {len(train_data)} | Val tokens: {len(val_data)}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    for step in range(args.max_steps + 1):
        if step % args.eval_interval == 0:
            metrics = estimate_loss(
                model,
                train_data,
                val_data,
                eval_iters=args.eval_iters,
                batch_size=args.batch_size,
                block_size=args.block_size,
                device=device,
            )
            print(
                f"step {step:5d} | train loss {metrics['train']:.4f} | val loss {metrics['val']:.4f}"
            )

        xb, yb = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "model.pt"
    meta_path = out_dir / "meta.json"

    torch.save(model.state_dict(), model_path)

    meta: Dict[str, object] = {
        "tokenizer_type": args.tokenizer,
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_embed": config.n_embed,
            "n_head": config.n_head,
            "n_layer": config.n_layer,
            "dropout": config.dropout,
        },
        "stoi": tokenizer.stoi,
        "itos": {str(k): v for k, v in tokenizer.itos.items()},
    }

    if args.tokenizer == "bpe":
        bpe_tokenizer = tokenizer
        if not isinstance(bpe_tokenizer, BPETokenizer):
            raise ValueError("Internal tokenizer type mismatch for BPE metadata save.")
        meta["merges"] = [[l, r] for l, r in bpe_tokenizer.merges]

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved model to: {model_path}")
    print(f"Saved metadata to: {meta_path}")


if __name__ == "__main__":
    main()
