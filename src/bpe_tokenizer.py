from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class BPETokenizer:
    stoi: Dict[str, int]
    itos: Dict[int, str]
    merges: List[Tuple[str, str]]

    @classmethod
    def train(
        cls,
        text: str,
        target_vocab_size: int = 200,
        min_pair_freq: int = 2,
    ) -> "BPETokenizer":
        if not text:
            raise ValueError("Cannot train BPE tokenizer on empty text.")

        tokens = list(text)
        vocab = sorted(set(tokens))
        merges: List[Tuple[str, str]] = []

        while len(vocab) < target_vocab_size:
            pair_counts: Dict[Tuple[str, str], int] = {}
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

            if not pair_counts:
                break

            best_pair, best_freq = max(pair_counts.items(), key=lambda x: x[1])
            if best_freq < min_pair_freq:
                break

            merged = best_pair[0] + best_pair[1]
            tokens = cls._merge_once(tokens, best_pair[0], best_pair[1])
            merges.append(best_pair)

            if merged not in vocab:
                vocab.append(merged)

        vocab = sorted(set(tokens) | set(vocab))
        stoi = {tok: idx for idx, tok in enumerate(vocab)}
        itos = {idx: tok for tok, idx in stoi.items()}
        return cls(stoi=stoi, itos=itos, merges=merges)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> List[int]:
        known_chars = {tok for tok in self.stoi if len(tok) == 1}
        unknown = [ch for ch in text if ch not in known_chars]
        if unknown:
            bad = "".join(sorted(set(unknown)))
            raise ValueError(f"Input contains unknown characters for BPE tokenizer: {repr(bad)}")

        tokens = list(text)
        for left, right in self.merges:
            tokens = self._merge_once(tokens, left, right)

        return [self.stoi[tok] for tok in tokens]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    @staticmethod
    def _merge_once(tokens: List[str], left: str, right: str) -> List[str]:
        if not tokens:
            return tokens

        out: List[str] = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == left and tokens[i + 1] == right:
                out.append(left + right)
                i += 2
            else:
                out.append(tokens[i])
                i += 1
        return out
