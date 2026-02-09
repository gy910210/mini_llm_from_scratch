import argparse
import json
from pathlib import Path

import torch

from .bpe_tokenizer import BPETokenizer
from .model import GPTConfig, MiniGPT
from .tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from trained mini GPT.")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--prompt", type=str, default="In a")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.ckpt_dir)
    model_path = ckpt_dir / "model.pt"
    meta_path = ckpt_dir / "meta.json"

    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint files in {ckpt_dir}. Expected model.pt and meta.json"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = GPTConfig(**meta["config"])
    tokenizer_type = meta.get("tokenizer_type", "char")

    stoi = {k: int(v) for k, v in meta["stoi"].items()}
    itos = {int(k): v for k, v in meta["itos"].items()}
    if tokenizer_type == "char":
        tokenizer = CharTokenizer(stoi=stoi, itos=itos)
    elif tokenizer_type == "bpe":
        merges = [tuple(pair) for pair in meta.get("merges", [])]
        tokenizer = BPETokenizer(stoi=stoi, itos=itos, merges=merges)
    else:
        raise ValueError(f"Unsupported tokenizer_type in meta.json: {tokenizer_type}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MiniGPT(cfg).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )

    text = tokenizer.decode(out[0].tolist())
    print(text)


if __name__ == "__main__":
    main()
