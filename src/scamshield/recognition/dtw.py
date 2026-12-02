"""Pattern comparison: local distortion and dynamic time warping (unit 3). NumPy only."""
from __future__ import annotations

import numpy as np


def local_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cepstral distortion between every frame of a (n, d) and of b (m, d): d(i, j) = ||a_i - b_j|| (Euclidean).

    For cepstral vectors the Euclidean distance approximates the RMS difference of the log spectra."""
    sq = np.sum(a ** 2, axis=1)[:, None] + np.sum(b ** 2, axis=1)[None, :] - 2.0 * a @ b.T
    return np.sqrt(np.maximum(sq, 0.0))


def dtw(dist: np.ndarray, band: float | None = 0.3) -> tuple[float, np.ndarray, list[tuple[int, int]]]:
    """Time-align two utterances given their local distances (Sakoe & Chiba, symmetric form).

        D(i, j) = min( D(i-1, j-1) + 2 d(i, j),  D(i-1, j) + d(i, j),  D(i, j-1) + d(i, j) ),   D(0, 0) = 2 d(0, 0)
        normalised distance = D(n-1, m-1) / (n + m)

    The diagonal step counts twice, so every complete path has total weight n + m and distances of different lengths
    are comparable. `band` limits the warping to |j - i (m-1)/(n-1)| <= band * max(n, m) (at least the length
    difference allows). Returns (normalised distance, accumulated cost matrix D, optimal path)."""
    n, m = dist.shape
    slope = (m - 1) / max(n - 1, 1)
    width = np.inf if band is None else max(band * max(n, m), abs(slope) + 1.0)
    d_cost = np.full((n, m), np.inf)
    step = np.zeros((n, m), dtype=np.int8)                    # 0 diagonal, 1 from (i-1, j), 2 from (i, j-1)
    for i in range(n):
        centre = i * slope
        lo, hi = (0, m) if not np.isfinite(width) else (max(0, int(np.floor(centre - width))),
                                                        min(m, int(np.ceil(centre + width)) + 1))
        for j in range(lo, hi):
            if i == 0 and j == 0:
                d_cost[0, 0] = 2.0 * dist[0, 0]
                continue
            best, how = np.inf, 0
            if i and j:
                best = d_cost[i - 1, j - 1] + 2.0 * dist[i, j]
            if i and d_cost[i - 1, j] + dist[i, j] < best:
                best, how = d_cost[i - 1, j] + dist[i, j], 1
            if j and d_cost[i, j - 1] + dist[i, j] < best:
                best, how = d_cost[i, j - 1] + dist[i, j], 2
            d_cost[i, j], step[i, j] = best, how
    path = [(n - 1, m - 1)]
    i, j = n - 1, m - 1
    while i or j:
        how = step[i, j]
        i, j = (i - 1, j - 1) if how == 0 and i and j else (i - 1, j) if (how == 1 or j == 0) else (i, j - 1)
        path.append((i, j))
    return float(d_cost[n - 1, m - 1] / (n + m)), d_cost, path[::-1]


def linear_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Baseline without time warping: stretch a uniformly to the length of b and average the frame distances."""
    pos = np.linspace(0, len(a) - 1, len(b))
    stretched = a[np.round(pos).astype(int)]
    return float(np.mean(np.linalg.norm(stretched - b, axis=1)))
