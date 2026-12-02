"""Linear predictive coding (unit 2): the all-pole model of the vocal tract. NumPy/SciPy only."""
from __future__ import annotations

import numpy as np

LPC_ORDER = 18          # rule of thumb: sampling rate in kHz + 2


def autocorrelation(frame: np.ndarray, order: int) -> np.ndarray:
    """r[k] = sum_n s[n] s[n + k], k = 0..order, of an (already windowed) frame."""
    s = np.asarray(frame, dtype=np.float64)
    return np.array([np.dot(s[: s.size - k], s[k:]) for k in range(order + 1)])


def levinson_durbin(r: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve the Yule-Walker equations sum_k a_k r[|i - k|] = -r[i] recursively in O(p^2).

        k_i = -(r[i] + sum_{j<i} a_j r[i - j]) / E_{i-1};   a_j += k_i a_{i-j};   E_i = (1 - k_i^2) E_{i-1}

    Returns (a = [1, a_1..a_p] of A(z) = 1 + sum a_k z^-k, prediction-error energy E_p, reflection coefficients k)."""
    p = len(r) - 1
    a = np.zeros(p + 1)
    a[0] = 1.0
    k = np.zeros(p)
    err = float(r[0])
    for i in range(1, p + 1):
        if err <= 1e-12:
            break
        ki = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / err
        a[1:i + 1] = a[1:i + 1] + ki * np.r_[a[i - 1:0:-1], 1.0]
        k[i - 1] = ki
        err *= 1.0 - ki ** 2
    return a, err, k


def envelope_db(a: np.ndarray, err: float, n_fft: int) -> np.ndarray:
    """Spectrum of the model in dB: 20 log10( sqrt(E) / |A(e^jw)| ) at the n_fft//2 + 1 FFT frequencies."""
    return 20.0 * np.log10(np.sqrt(max(err, 1e-12)) / (np.abs(np.fft.rfft(a, n_fft)) + 1e-12))


def formants(a: np.ndarray, sr: int, max_bandwidth: float = 400.0) -> list[tuple[float, float]]:
    """Resonances of 1/A(z): each complex pole z = r e^{j theta} is a peak at f = theta sr / 2 pi with bandwidth
    B = -(sr / pi) ln r. Returns (frequency, bandwidth) of sharp poles between 90 Hz and sr/2 - 200 Hz."""
    out = []
    for z in np.roots(a):
        if z.imag <= 0:
            continue
        f = np.angle(z) * sr / (2 * np.pi)
        bw = -(sr / np.pi) * np.log(np.abs(z) + 1e-12)
        if 90 < f < sr / 2 - 200 and 0 < bw < max_bandwidth:
            out.append((float(f), float(bw)))
    return sorted(out)
