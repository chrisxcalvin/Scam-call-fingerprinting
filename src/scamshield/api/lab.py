"""Speech Lab (Owner C; DSP by A and B): damage a recording, then watch every from-scratch stage react.

`POST /api/lab/process` cuts an excerpt, applies the chosen damage, and returns the audio together with its waveform,
VAD segments, spectrogram and peaks, YIN pitch, energy, ZCR, MFCCs and the fingerprint lookup. Nothing is stored."""
from __future__ import annotations

import base64
import io
import json
import time

import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from ..audio import degrade
from ..audio.io import load_audio
from ..audio.preprocess import preprocess
from ..audio.vad import vad
from ..config import DATA_DIR, HOP, TARGET_SR, get_settings
from ..dsp.features import mfcc, short_time_energy, yin_pitch, zcr
from ..fingerprint.hashing import make_hashes
from ..fingerprint.matcher import match
from ..fingerprint.peaks import find_peaks
from ..fingerprint.spectrogram import spectrogram
from .casting import voice_fits
from .pipeline import Models, offset_hist_stage
from .routes import SAMPLES, error
from .viz import downsample_wave, spectrogram_u8

router = APIRouter(prefix="/api/lab")
MAX_EXCERPT_S = 15.0
MIN_EXCERPT_S = 1.0
MAX_TRACK_POINTS = 600
FEATURE_FRAME, FEATURE_HOP = int(0.025 * TARGET_SR), int(0.010 * TARGET_SR)


def library_sources(models: Models) -> list[dict]:
    """The recordings in the fingerprint index that exist on disk, then the curated sample calls. Recordings whose
    voice suits the script come first, so the one loaded by default does not sound miscast."""
    sp = DATA_DIR / "scripts.json"
    texts = {s["id"]: s["text"] for s in json.loads(sp.read_text(encoding="utf-8"))} if sp.exists() else {}
    out = []
    for clip_id, info in (models.fp_meta.get("clips") or {}).items():
        if (DATA_DIR / "clean" / f"{clip_id}.wav").exists():
            lang = "Hinglish" if info["script_id"].endswith("_hi") else "English"
            out.append({"id": f"lib:{clip_id}", "kind": "library", "clip_id": clip_id,
                        "title": f"{info['scam_type'].replace('_', ' ')} ({lang})",
                        "fits": voice_fits(texts.get(info["script_id"], ""), clip_id.split("__")[1])})
    out.sort(key=lambda s: (not s["fits"], "courier" not in s["clip_id"]))      # the robocall-style courier first
    out += [{"id": f"sample:{i}", "kind": "sample", "clip_id": None, "title": t}
            for i, t, p in SAMPLES if (DATA_DIR / p).exists()]
    return out


def source_bytes(source_id: str, models: Models) -> bytes | None:
    """Audio of a listed source (only ids from `library_sources`: no arbitrary paths)."""
    kind, _, key = source_id.partition(":")
    if kind == "lib" and key in (models.fp_meta.get("clips") or {}):
        p = DATA_DIR / "clean" / f"{key}.wav"
        return p.read_bytes() if p.exists() else None
    if kind == "sample":
        for i, _, rel in SAMPLES:
            if i == key and (DATA_DIR / rel).exists():
                return (DATA_DIR / rel).read_bytes()
    return None


def damage(x: np.ndarray, *, snr_db: float | None, phone: bool, tempo: float, speed: float,
           clipping: float) -> np.ndarray:
    """Apply the chosen damage in the order a real call would: speaker (speed), microphone (clipping), line (phone
    band), background noise. The result is re-normalised, as the real pipeline normalises every recording."""
    y = degrade.tempo(x, tempo)
    y = degrade.tape_speed(y, speed)
    y = degrade.clip(y, clipping)
    if phone:
        y = degrade.telephone(y)
    if snr_db is not None:
        y = degrade.add_noise(y, snr_db)
    return preprocess(y, TARGET_SR)


def _pool(v: np.ndarray, factor: int) -> np.ndarray:
    """Mean over blocks of `factor` frames (NaN = unvoiced frames are ignored; all-NaN blocks stay NaN)."""
    n = int(np.ceil(len(v) / factor)) * factor
    blocks = np.r_[v, np.full(n - len(v), np.nan)].reshape(-1, factor)
    count = np.sum(~np.isnan(blocks), axis=1)
    total = np.nansum(blocks, axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def frame_tracks(x: np.ndarray) -> tuple[dict, np.ndarray, float | None]:
    """Pitch, energy and ZCR per 10 ms frame (pooled for drawing), the MFCC matrix and the median pitch."""
    f0, _ = yin_pitch(x, TARGET_SR)
    energy = 10 * np.log10(short_time_energy(x, FEATURE_FRAME, FEATURE_HOP) + 1e-10)
    crossings = zcr(x, FEATURE_FRAME, FEATURE_HOP)
    coeffs = mfcc(x, TARGET_SR)
    n = min(len(energy), len(crossings), len(coeffs))
    silent = energy[:n] < energy[:n].max() - 40                     # a pitch estimate in near-silence means nothing
    pitch = np.full(n, np.nan)
    m = min(n, len(f0))
    pitch[:m] = f0[:m]
    pitch[silent] = np.nan
    k = max(1, int(np.ceil(n / MAX_TRACK_POINTS)))
    clean = lambda a, d: [None if np.isnan(v) else round(float(v), d) for v in a]
    tracks = {"hop_s": round(FEATURE_HOP * k / TARGET_SR, 4), "f0_hz": clean(_pool(pitch, k), 1),
              "energy_db": clean(_pool(energy[:n], k), 1), "zcr": clean(_pool(crossings[:n], k), 4)}
    pooled = np.stack([_pool(coeffs[:n, j], k) for j in range(coeffs.shape[1])])        # (13, T)
    median = float(np.median(pitch[~np.isnan(pitch)])) if np.any(~np.isnan(pitch)) else None
    return tracks, pooled, median


def _u8_rows(m: np.ndarray) -> np.ndarray:
    """Scale each row to 0..255 between its own 2nd and 98th percentile (c0 would otherwise flatten the rest)."""
    lo, hi = np.percentile(m, 2, axis=1, keepdims=True), np.percentile(m, 98, axis=1, keepdims=True)
    return (np.clip((m - lo) / np.maximum(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)


def _fingerprint(x: np.ndarray, S_peaks: np.ndarray, models: Models, expected: str | None) -> dict:
    hashes = make_hashes(S_peaks)
    thr = int(models.fp_meta.get("threshold", 0))
    found = match(x, TARGET_SR, models.index, models.fp_meta, hashes=hashes)
    out = {"threshold": thr, "query_hashes": len(hashes), "aligned": 0, "hit": False, "clip_id": None,
           "scam_type": None, "span_s": None, "expected_clip_id": expected, "correct_clip": False,
           "offset_hist": [], "offset_hist_meta": []}
    if found:
        top = found[0]
        out.update(aligned=top.aligned_hashes, hit=top.aligned_hashes >= thr, clip_id=top.clip_id,
                   scam_type=top.scam_type, span_s=list(top.query_span_s), correct_clip=top.clip_id == expected)
        stage = offset_hist_stage(hashes, models.index, top.clip_id)
        out.update(offset_hist=stage.get("fp_offset_hist", []), offset_hist_meta=stage.get("fp_offset_hist_meta", []))
    return out


def analyse_excerpt(data: bytes, models: Models, *, start_s: float, length_s: float, snr_db: float | None,
                    phone: bool, tempo: float, speed: float, clipping: float, expected: str | None) -> dict:
    """Decode -> excerpt -> damage -> every DSP stage. Raises ValueError for unusable audio."""
    tm: dict[str, float] = {}
    t = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal t
        tm[name], t = round((time.perf_counter() - t) * 1000, 1), time.perf_counter()

    raw, sr0 = load_audio(data)
    full = preprocess(raw, sr0)
    total_s = len(full) / TARGET_SR
    if total_s < MIN_EXCERPT_S:
        raise ValueError("Recording is shorter than 1 second.")
    start_s = max(0.0, min(start_s, total_s - MIN_EXCERPT_S))
    excerpt = full[int(start_s * TARGET_SR): int((start_s + min(length_s, MAX_EXCERPT_S)) * TARGET_SR)]
    lap("load")
    x = damage(excerpt, snr_db=snr_db, phone=phone, tempo=tempo, speed=speed, clipping=clipping)
    lap("damage")
    segments = vad(x, TARGET_SR)
    lap("vad")
    S_db, _, _ = spectrogram(x, TARGET_SR)
    u8, pool = spectrogram_u8(S_db, MAX_TRACK_POINTS)
    peaks = find_peaks(S_db)
    lap("stft_peaks")
    fp = _fingerprint(x, peaks, models, expected)
    lap("fingerprint")
    tracks, coeffs, pitch_median = frame_tracks(x)
    lap("features")
    mf = _u8_rows(coeffs)
    wav = io.BytesIO()
    sf.write(wav, x, TARGET_SR, format="WAV", subtype="PCM_16")
    duration = len(x) / TARGET_SR
    speech = sum(b - a for a, b in segments)
    return {
        "duration_s": round(duration, 3), "start_s": round(start_s, 2), "source_duration_s": round(total_s, 2),
        "audio_b64": base64.b64encode(wav.getvalue()).decode(),
        "waveform": downsample_wave(x, 1200), "vad": [[round(a, 3), round(b, 3)] for a, b in segments],
        "spec_b64": base64.b64encode(np.ascontiguousarray(u8).tobytes()).decode(),
        "spec_shape": [int(u8.shape[0]), int(u8.shape[1])], "spec_col_s": round(pool * HOP / TARGET_SR, 5),
        "peaks": [[round(float(c) * HOP / TARGET_SR, 3), int(f)] for f, c in peaks[:1500]],
        "tracks": tracks, "mfcc_b64": base64.b64encode(np.ascontiguousarray(mf).tobytes()).decode(),
        "mfcc_shape": [int(mf.shape[0]), int(mf.shape[1])], "fingerprint": fp,
        "stats": {"pitch_median_hz": round(pitch_median, 1) if pitch_median else None,
                  "speech_ratio": round(min(1.0, speech / max(duration, 1e-9)), 3), "n_peaks": int(len(peaks))},
        "timings_ms": tm,
    }


@router.get("/sources")
def sources(request: Request):
    """What the lab can load, and which controls are available."""
    models = getattr(request.app.state, "models", None)
    if models is None or models.index is None:
        return error(503, "not_ready", "Models are not loaded on the server.")
    return {"sources": library_sources(models), "tempo_available": degrade.tempo_available(),
            "max_seconds": MAX_EXCERPT_S}


@router.get("/audio/{source_id}")
def audio(source_id: str, request: Request):
    """The undamaged audio of a listed source (to compare by ear)."""
    models = getattr(request.app.state, "models", None)
    data = source_bytes(source_id, models) if models else None
    return Response(content=data, media_type="audio/wav") if data else error(404, "unknown_source", "Unknown source.")


@router.post("/process")
async def process(request: Request, source: str | None = Form(None), file: UploadFile | None = File(None),
                  start_s: float = Form(0.0, ge=0, le=300), length_s: float = Form(10.0, ge=1, le=MAX_EXCERPT_S),
                  snr_db: float | None = Form(None, ge=-20, le=60), phone: bool = Form(False),
                  tempo: float = Form(1.0, ge=0.8, le=1.25), speed: float = Form(1.0, ge=0.8, le=1.25),
                  clipping: float = Form(0.0, ge=0, le=0.99)):
    """Damage a listed source or an uploaded recording and return every analysis stage."""
    models = getattr(request.app.state, "models", None)
    if models is None or models.index is None:
        return error(503, "not_ready", "Models are not loaded on the server.")
    if file is not None:
        data = await file.read()
        if len(data) > get_settings().max_upload_mb * 1024 * 1024:
            return error(413, "too_large", "File is too large.")
        expected = None
    else:
        data = source_bytes(source or "", models)
        expected = source[4:] if source and source.startswith("lib:") else None
    if not data:
        return error(404, "unknown_source", "Choose a recording, or record one first.")
    if abs(tempo - 1) > 1e-3 and not degrade.tempo_available():
        return error(400, "no_ffmpeg", "Changing tempo needs ffmpeg on the server.")
    try:
        return await run_in_threadpool(analyse_excerpt, data, models, start_s=start_s, length_s=length_s,
                                       snr_db=snr_db, phone=phone, tempo=tempo, speed=speed, clipping=clipping,
                                       expected=expected)
    except ValueError as e:
        return error(400, "bad_audio", str(e))
    except Exception:
        import logging
        logging.getLogger(__name__).exception("lab processing failed")
        return error(415, "bad_audio", "Could not process this recording.")
