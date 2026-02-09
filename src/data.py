from pathlib import Path
from typing import Tuple

import numpy as np
import torch


def load_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    return p.read_text(encoding="utf-8")


def train_val_split(data: np.ndarray, split_ratio: float = 0.9) -> Tuple[np.ndarray, np.ndarray]:
    split_idx = int(len(data) * split_ratio)
    return data[:split_idx], data[split_idx:]


def get_batch(
    split_data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if len(split_data) <= block_size:
        raise ValueError("Dataset is too small for the chosen block_size.")

    starts = np.random.randint(0, len(split_data) - block_size - 1, size=batch_size)
    x = np.stack([split_data[s : s + block_size] for s in starts])
    y = np.stack([split_data[s + 1 : s + block_size + 1] for s in starts])

    x_t = torch.tensor(x, dtype=torch.long, device=device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)
    return x_t, y_t
