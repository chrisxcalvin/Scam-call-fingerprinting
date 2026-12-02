"""Hidden Markov models (unit 4), NumPy only. All probabilities are handled as logarithms (no underflow).

The three basic problems:
    1. evaluation  P(O | model)               -> forward()
    2. decoding    best state sequence        -> viterbi()
    3. learning    re-estimate the parameters -> train_discrete() (Baum-Welch)

Shapes: log_b (T, N) log emission probability of frame t in state j; log_a (N, N); log_pi (N,)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_TINY = 1e-300


def log_sum(v: np.ndarray, axis: int) -> np.ndarray:
    """log(sum(exp(v))) without overflow: m + log(sum(exp(v - m))) with m = max(v)."""
    m = np.max(v, axis=axis, keepdims=True)
    safe = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(safe + np.log(np.sum(np.exp(v - safe), axis=axis, keepdims=True) + _TINY), axis=axis)


def forward(log_b: np.ndarray, log_a: np.ndarray, log_pi: np.ndarray) -> tuple[np.ndarray, float]:
    """alpha_1(j) = pi_j b_j(o_1);  alpha_t(j) = [sum_i alpha_{t-1}(i) a_ij] b_j(o_t);  P(O) = sum_j alpha_T(j)."""
    alpha = np.empty_like(log_b)
    alpha[0] = log_pi + log_b[0]
    for t in range(1, len(log_b)):
        alpha[t] = log_sum(alpha[t - 1][:, None] + log_a, axis=0) + log_b[t]
    return alpha, float(log_sum(alpha[-1], axis=0))


def backward(log_b: np.ndarray, log_a: np.ndarray) -> np.ndarray:
    """beta_T(i) = 1;  beta_t(i) = sum_j a_ij b_j(o_{t+1}) beta_{t+1}(j)."""
    beta = np.zeros_like(log_b)
    for t in range(len(log_b) - 2, -1, -1):
        beta[t] = log_sum(log_a + log_b[t + 1] + beta[t + 1], axis=1)
    return beta


def viterbi(log_b: np.ndarray, log_a: np.ndarray, log_pi: np.ndarray) -> tuple[np.ndarray, float]:
    """delta_t(j) = max_i [delta_{t-1}(i) + log a_ij] + log b_j(o_t), remembering the best predecessor; backtrack."""
    t_max, n = log_b.shape
    delta = np.empty((t_max, n))
    back = np.zeros((t_max, n), dtype=int)
    delta[0] = log_pi + log_b[0]
    for t in range(1, t_max):
        scores = delta[t - 1][:, None] + log_a
        back[t] = np.argmax(scores, axis=0)
        delta[t] = scores[back[t], np.arange(n)] + log_b[t]
    path = np.zeros(t_max, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(t_max - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path, float(delta[-1, path[-1]])


@dataclass
class DiscreteHMM:
    """Left-to-right HMM over codebook symbols: transition matrix a, emission matrix b (states x symbols), start pi."""
    a: np.ndarray
    b: np.ndarray
    pi: np.ndarray

    def logs(self, symbols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.errstate(divide="ignore"):
            return np.log(self.b[:, symbols].T), np.log(self.a), np.log(self.pi)

    def log_likelihood(self, symbols: np.ndarray) -> float:
        return forward(*self.logs(symbols))[1]

    def decode(self, symbols: np.ndarray) -> np.ndarray:
        return viterbi(*self.logs(symbols))[0]


def left_to_right(n_states: int, n_symbols: int, sequences: list[np.ndarray], floor: float) -> DiscreteHMM:
    """Bakis model (stay, advance one or two states; start in state 0). Emissions start from a uniform segmentation
    of every training sequence into `n_states` equal parts: a better start than random (an implementation issue)."""
    a = np.zeros((n_states, n_states))
    for i in range(n_states):
        steps = [(i, 0.6), (i + 1, 0.3), (i + 2, 0.1)]
        valid = [(j, p) for j, p in steps if j < n_states]
        total = sum(p for _, p in valid)
        for j, p in valid:
            a[i, j] = p / total
    counts = np.zeros((n_states, n_symbols))
    for s in sequences:
        for state, part in enumerate(np.array_split(s, n_states)):
            np.add.at(counts[state], part, 1.0)
    pi = np.zeros(n_states)
    pi[0] = 1.0
    return DiscreteHMM(a, _floored(counts, floor), pi)


def _floored(counts: np.ndarray, floor: float) -> np.ndarray:
    """Normalise rows and keep every probability >= floor: a symbol unseen in a little training data must not make a
    whole utterance impossible."""
    p = counts / np.maximum(counts.sum(axis=1, keepdims=True), _TINY)
    p = np.maximum(p, floor)
    return p / p.sum(axis=1, keepdims=True)


def train_discrete(sequences: list[np.ndarray], n_states: int, n_symbols: int, iterations: int = 10,
                   floor: float = 1e-3) -> tuple[DiscreteHMM, list[float]]:
    """Baum-Welch (EM) over several sequences.

        gamma_t(i)   = alpha_t(i) beta_t(i) / P(O)                       probability of being in i at time t
        xi_t(i, j)   = alpha_t(i) a_ij b_j(o_{t+1}) beta_{t+1}(j) / P(O)  probability of the transition i -> j
        a_ij = sum xi / sum gamma (over t < T);   b_j(k) = sum_{t: o_t = k} gamma_t(j) / sum_t gamma_t(j)

    Returns the model and the total log-likelihood before each update."""
    model = left_to_right(n_states, n_symbols, sequences, floor)
    history: list[float] = []
    for _ in range(iterations):
        a_num = np.zeros_like(model.a)
        a_den = np.zeros(n_states)
        b_num = np.zeros_like(model.b)
        total = 0.0
        for s in sequences:
            log_b, log_a, log_pi = model.logs(s)
            alpha, logp = forward(log_b, log_a, log_pi)
            beta = backward(log_b, log_a)
            total += logp
            gamma = np.exp(alpha + beta - logp)
            if len(s) > 1:
                xi = np.exp(alpha[:-1, :, None] + log_a[None] + (log_b[1:] + beta[1:])[:, None, :] - logp)
                a_num += xi.sum(axis=0)
                a_den += gamma[:-1].sum(axis=0)
            np.add.at(b_num.T, s, gamma)
        history.append(total)
        used = a_den > 1e-12
        model.a[used] = a_num[used] / a_den[used, None]
        model.a /= model.a.sum(axis=1, keepdims=True)
        model.b = _floored(b_num, floor)
    return model, history
