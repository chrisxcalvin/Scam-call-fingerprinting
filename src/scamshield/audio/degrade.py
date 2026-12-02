"""Controlled audio damage for the Speech Lab (Owner A). Pure functions on 16 kHz mono float arrays.

`add_noise` and `telephone` use the same recipes as `scripts/augment.py`, which made the evaluation's degraded clips."""
from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from ..config import TARGET_SR


def add_noise(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """White Gaussian noise at a target signal-to-noise ratio: y = x + g n, with g = sqrt(P_x / (P_n 10^(SNR/10)))."""
    x = np.asarray(x, dtype=np.float64)
    n = np.random.default_rng(seed).standard_normal(x.size)
    px, pn = np.mean(x ** 2) + 1e-12, np.mean(n ** 2) + 1e-12
    return x + n * np.sqrt(px / (pn * 10 ** (snr_db / 10)))


def telephone(x: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Phone line: 4th-order Butterworth band-pass 300-3400 Hz, then down to 8 kHz sampling and back."""
    sos = butter(4, [300, 3400], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, np.asarray(x, dtype=np.float64))
    return resample_poly(resample_poly(y, 1, 2), 2, 1)[: len(x)]


def tape_speed(x: np.ndarray, factor: float) -> np.ndarray:
    """Play faster or slower like a tape: duration scales by 1/factor and every frequency by factor
    (rational resampling by q/p where factor ~ p/q)."""
    if abs(factor - 1.0) < 1e-3:
        return np.asarray(x, dtype=np.float64)
    f = Fraction(factor).limit_denominator(100)
    return resample_poly(np.asarray(x, dtype=np.float64), f.denominator, f.numerator)


def clip(x: np.ndarray, amount: float) -> np.ndarray:
    """Hard clipping (overloaded microphone): limit |x| to (1 - amount) * peak; amount in [0, 0.99]."""
    x = np.asarray(x, dtype=np.float64)
    if amount <= 0 or not x.size:
        return x
    limit = (1.0 - min(amount, 0.99)) * np.max(np.abs(x))
    return np.clip(x, -limit, limit)


def tempo_available() -> bool:
    """Tempo change needs the ffmpeg program."""
    return shutil.which("ffmpeg") is not None


def tempo(x: np.ndarray, factor: float, sr: int = TARGET_SR) -> np.ndarray:
    """Faster or slower speech with the pitch kept (ffmpeg `atempo`, as used for the evaluation's speed clips)."""
    if abs(factor - 1.0) < 1e-3:
        return np.asarray(x, dtype=np.float64)
    raw = ["-f", "f32le", "-ar", str(sr), "-ac", "1"]
    p = subprocess.run(["ffmpeg", "-loglevel", "error", *raw, "-i", "pipe:0", "-filter:a", f"atempo={factor:.3f}",
                        *raw, "pipe:1"], input=np.asarray(x, dtype="<f4").tobytes(), capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype="<f4").astype(np.float64)
