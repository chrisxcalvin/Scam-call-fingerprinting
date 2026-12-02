"""Audio loading (Owner A)."""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def _to_mono_float32(x: np.ndarray) -> np.ndarray:
    """Average channels -> mono, cast to float32."""
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x.astype(np.float32, copy=False)


def _ffmpeg_decode(data: bytes) -> bytes:
    """Decode any container (mp3/m4a/webm...) to WAV bytes at the native sample rate via ffmpeg."""
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "wav", "pipe:1"],
                       input=data, capture_output=True, check=True)
    return p.stdout


def _pyav_decode(data: bytes) -> tuple[np.ndarray, int]:
    """Decode with PyAV (FFmpeg libraries bundled in the Python package, installed with faster-whisper), so browser
    recordings work even when no `ffmpeg` program is on the PATH. Keeps the native sample rate; only downmixes."""
    import av

    with av.open(io.BytesIO(data)) as box:
        stream = box.streams.audio[0]
        sr = int(stream.rate)
        to_mono = av.AudioResampler(format="flt", layout="mono", rate=sr)   # sample format + channels only
        chunks = []
        for frame in box.decode(stream):
            chunks += [f.to_ndarray().reshape(-1) for f in to_mono.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in to_mono.resample(None)]
    if not chunks:
        raise ValueError("no audio frames")
    return np.concatenate(chunks), sr


def load_audio(src: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Decode a file path or raw bytes to float32 mono in [-1, 1].

    Returns (x, original_sr). Formats libsndfile cannot read (mp3 variants, m4a, webm) are decoded by PyAV,
    or by the ffmpeg program if PyAV is unavailable or fails.
    """
    data = src if isinstance(src, bytes) else Path(src).read_bytes()
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except (sf.LibsndfileError, RuntimeError):
        try:
            x, sr = _pyav_decode(data)
        except Exception:
            x, sr = sf.read(io.BytesIO(_ffmpeg_decode(data)), dtype="float32", always_2d=False)
    return _to_mono_float32(x), int(sr)
