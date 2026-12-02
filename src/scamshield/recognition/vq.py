"""Vector quantisation (unit 2): a codebook learned by k-means with LBG splitting. NumPy only."""
from __future__ import annotations

import numpy as np

from .dtw import local_distances


def quantise(x: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, float]:
    """Index of the nearest codeword for every frame, and the average distortion (mean squared distance)."""
    d = local_distances(x, codebook)
    idx = np.argmin(d, axis=1)
    return idx, float(np.mean(d[np.arange(len(x)), idx] ** 2))


def train_codebook(x: np.ndarray, size: int = 32, iterations: int = 20, split: float = 0.01) -> tuple[np.ndarray, list[float]]:
    """Linde-Buzo-Gray: start from the mean of all training vectors, split every codeword into c(1 +/- split),
    refine with k-means (assign to the nearest codeword, move each codeword to the mean of its vectors), and repeat
    until there are `size` codewords (a power of two). Returns (codebook, distortion after each doubling)."""
    codebook = x.mean(axis=0, keepdims=True)
    history = [quantise(x, codebook)[1]]
    while len(codebook) < size:
        offset = split * (np.abs(codebook) + 1.0)
        codebook = np.vstack([codebook + offset, codebook - offset])[:size]
        for _ in range(iterations):
            idx, _ = quantise(x, codebook)
            new = codebook.copy()
            for k in range(len(codebook)):
                members = x[idx == k]
                if len(members):
                    new[k] = members.mean(axis=0)
                else:                                       # empty cell: restart it at the worst-served vector
                    new[k] = x[np.argmax(np.min(local_distances(x, codebook), axis=1))]
            moved = np.max(np.abs(new - codebook))
            codebook = new
            if moved < 1e-6:
                break
        history.append(quantise(x, codebook)[1])
    return codebook, history
