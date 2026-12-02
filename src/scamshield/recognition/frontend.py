"""Front end for isolated words: find the word (speech detection), then turn it into feature vectors."""
from __future__ import annotations

import numpy as np

from ..audio.preprocess import frame_signal, pre_emphasis, preprocess
from ..config import TARGET_SR
from ..dsp.features import mfcc
from .hmm import viterbi

FRAME = int(0.025 * TARGET_SR)
HOP = int(0.010 * TARGET_SR)
MIN_RANGE_DB = 12.0          # less difference than this between loud and quiet frames: nothing was said
MIN_BURST_FRAMES = 6         # speech runs shorter than 60 ms are clicks
MAX_GAP_FRAMES = 30          # pauses up to 300 ms belong to the command ("help me")
PAD_FRAMES = 4


def frame_measurements(x: np.ndarray) -> np.ndarray:
    """(frames, 2): short-time log energy in dB and zero-crossing rate."""
    f = frame_signal(np.asarray(x, dtype=np.float64), FRAME, HOP)
    energy = 10 * np.log10(np.sum(f ** 2, axis=1) + 1e-10)
    zcr = np.mean(np.abs(np.diff(np.sign(f), axis=1)), axis=1) / 2
    return np.stack([energy, zcr], axis=1)


def hmm_speech_states(x: np.ndarray, iterations: int = 6, stay: float = 0.95) -> np.ndarray:
    """Speech detection with a two-state HMM (0 silence, 1 speech), one Gaussian per state on (energy, ZCR).

    Unsupervised "Viterbi training": start with the louder frames labelled speech, estimate each state's mean and
    variance, find the best state sequence with the Viterbi algorithm, re-estimate, repeat. The high probability of
    staying in a state (`stay`) is what smooths the decision, instead of a hand-made hang-over rule."""
    obs = frame_measurements(x)
    energy = obs[:, 0]
    floor, top = np.percentile(energy, 5), np.percentile(energy, 98)
    if top - floor < MIN_RANGE_DB:
        return np.zeros(len(obs), dtype=int)
    states = (energy > floor + 0.4 * (top - floor)).astype(int)
    log_a = np.log(np.array([[stay, 1 - stay], [1 - stay, stay]]))
    log_pi = np.log(np.array([0.9, 0.1]))
    min_var = np.array([9.0, 0.002])                       # variance floors: (3 dB)^2 and a small ZCR spread
    for _ in range(iterations):
        if not 0 < states.sum() < len(states):
            break
        mean = np.stack([obs[states == s].mean(axis=0) for s in (0, 1)])
        var = np.maximum(np.stack([obs[states == s].var(axis=0) for s in (0, 1)]), min_var)
        log_b = -0.5 * np.sum((obs[:, None, :] - mean) ** 2 / var + np.log(2 * np.pi * var), axis=2)
        new, _ = viterbi(log_b, log_a, log_pi)
        if mean[1, 0] < mean[0, 0]:                        # keep state 1 the louder one
            new = 1 - new
        if np.array_equal(new, states):
            break
        states = new
    return states


def word_bounds(states: np.ndarray) -> tuple[int, int] | None:
    """First and last frame (exclusive) of the spoken command: drop clicks, then take the run of speech segments
    separated by short pauses that holds the most speech."""
    edges = np.diff(np.r_[0, states, 0])
    runs = [(a, b) for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]) if b - a >= MIN_BURST_FRAMES]
    if not runs:
        return None
    groups = [[runs[0]]]
    for a, b in runs[1:]:
        if a - groups[-1][-1][1] <= MAX_GAP_FRAMES:
            groups[-1].append((a, b))
        else:
            groups.append([(a, b)])
    best = max(groups, key=lambda g: sum(b - a for a, b in g))
    return max(0, int(best[0][0]) - PAD_FRAMES), min(len(states), int(best[-1][1]) + PAD_FRAMES)


def delta(c: np.ndarray, width: int = 2) -> np.ndarray:
    """Dynamic (delta) features: the slope of each coefficient over +/- `width` frames by least squares,
    d_t = sum_n n (c_{t+n} - c_{t-n}) / (2 sum_n n^2), repeating the edge frames."""
    padded = np.pad(c, ((width, width), (0, 0)), mode="edge")
    t = len(c)
    num = sum(n * (padded[width + n: width + n + t] - padded[width - n: width - n + t]) for n in range(1, width + 1))
    return num / (2 * sum(n * n for n in range(1, width + 1)))


def features(word: np.ndarray) -> np.ndarray:
    """39 numbers per 10 ms: 13 MFCCs of the pre-emphasised signal, their deltas and delta-deltas, then cepstral
    mean and variance normalisation over the word (removes the microphone/channel colour and balances the scales)."""
    c = mfcc(pre_emphasis(word), TARGET_SR)
    d = delta(c)
    full = np.hstack([c, d, delta(d)])
    return (full - full.mean(axis=0)) / (full.std(axis=0) + 1e-8)


def prepare(raw: np.ndarray, sr: int) -> dict | None:
    """Recording -> {x (whole clip, 16 kHz), states, bounds (frames), word (cut-out), features}; None if silent."""
    x = preprocess(raw, sr)
    states = hmm_speech_states(x)
    bounds = word_bounds(states)
    if bounds is None:
        return None
    a, b = bounds
    word = x[a * HOP: min(len(x), b * HOP + FRAME)]
    return {"x": x, "states": states, "bounds": bounds, "word": word, "features": features(word)}
