"""Voice Commands (Owner C; recognition by A and B): enrol your own short commands, then say one and see every step.

Only feature matrices of enrolled takes are stored (artifacts/words/mine.npz); recordings are never written to disk.
The "sample" profile is built from synthetic words in data/words so the screen can be shown without a microphone."""
from __future__ import annotations

import base64
import json
import logging
import threading
import time

import numpy as np
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from ..audio.io import load_audio
from ..audio.preprocess import pre_emphasis
from ..audio.vad import vad
from ..config import ARTIFACTS_DIR, RESULTS_DIR, TARGET_SR
from ..recognition import commands as rc
from ..recognition.dtw import dtw, local_distances
from ..recognition.frontend import FRAME, HOP, frame_measurements, prepare
from ..recognition.lpc import LPC_ORDER, autocorrelation, envelope_db, formants, levinson_durbin
from .routes import error
from .viz import downsample_wave

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/words")
MINE_PATH = ARTIFACTS_DIR / "words" / "mine.npz"
SAMPLE_VOICE = "en-IN-PrabhatNeural"
MAX_WORD_S, MIN_WORD_S = 2.2, 0.15
N_FFT = 512
_lock = threading.Lock()
_cache: dict[str, tuple] = {}            # profile -> (Templates, spread, HmmRecogniser)


def sample_rows() -> list[dict]:
    """Manifest rows of the sample voice (empty if data/words has not been generated)."""
    try:
        from ..eval.word_eval import manifest
        return [r for r in manifest() if r["voice"] == SAMPLE_VOICE]
    except FileNotFoundError:
        return []


def sample_queries() -> list[dict]:
    """Words the sample voice has not enrolled: its faster and slower takes of each command, and a few other words."""
    keep = {"hello", "bank_account", "tomorrow"}
    out = []
    for r in sample_rows():
        if (r["kind"] == "command" and r["rate"] in (-25, 25)) or (r["word"] in keep and r["rate"] == 25):
            speed = "slower" if r["rate"] < 0 else "faster"
            label = f"“{r['text']}”, {speed}" + ("" if r["kind"] == "command" else " (not a command)")
            out.append({"id": r["file"], "label": label})
    return out


def _load(profile: str) -> rc.Templates:
    if profile == "mine":
        return rc.Templates.load(MINE_PATH)
    from ..eval.word_eval import enrol
    rows = sample_rows()
    return enrol(rows, SAMPLE_VOICE) if rows else rc.Templates()


def recogniser(profile: str) -> tuple[rc.Templates, float, rc.HmmRecogniser | None]:
    """Templates, the speaker's own spread and the trained HMMs (rebuilt only after the takes change)."""
    with _lock:
        if profile not in _cache:
            t = _load(profile)
            ready = t.ready()
            _cache[profile] = (t, rc.spread(t) if ready else float("inf"), rc.HmmRecogniser.train(t) if ready else None)
        return _cache[profile]


def _profile_info(profile: str) -> dict:
    t = recogniser(profile)[0]
    return {"counts": t.counts(), "ready": t.ready()}


def _word(data: bytes) -> dict:
    """Decode a recording and cut out the word. Raises ValueError with a message for the user."""
    try:
        x, sr = load_audio(data)
    except Exception as e:
        raise ValueError("Could not read that recording.") from e
    if len(x) / sr > 10:
        raise ValueError("Keep it short: one command, a few seconds at most.")
    p = prepare(x, sr)
    if p is None:
        raise ValueError("I didn't hear a word. Speak up, close to the microphone, after the button turns red.")
    length = len(p["word"]) / TARGET_SR
    if length < MIN_WORD_S:
        raise ValueError("That was too short to be a command. Try again.")
    if length > MAX_WORD_S:
        raise ValueError("That was longer than a command. Say just the command, in a quiet room.")
    return p


def _b64(m: np.ndarray) -> str:
    lo, hi = np.percentile(m, 2), np.percentile(m, 98)
    u8 = (np.clip((m - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    return base64.b64encode(np.ascontiguousarray(u8).tobytes()).decode()


def lpc_view(word: np.ndarray) -> dict:
    """LPC analysis of the loudest 25 ms frame of the word: FFT spectrum, model envelope and formants."""
    energy = frame_measurements(word)[:, 0]
    m = int(np.argmax(energy[: max(1, (len(word) - FRAME) // HOP + 1)]))
    frame = pre_emphasis(word)[m * HOP: m * HOP + FRAME]
    frame = np.pad(frame, (0, FRAME - len(frame))) * np.hamming(FRAME)
    a, err, k = levinson_durbin(autocorrelation(frame, LPC_ORDER))
    spectrum = 20 * np.log10(np.abs(np.fft.rfft(frame, N_FFT)) + 1e-9)
    return {"order": LPC_ORDER, "time_s": round(m * HOP / TARGET_SR, 2), "spectrum_db": np.round(spectrum, 1).tolist(),
            "envelope_db": np.round(envelope_db(a, err, N_FFT), 1).tolist(),
            "formants": [[round(f), round(bw)] for f, bw in formants(a, TARGET_SR)[:4]],
            "max_reflection": round(float(np.max(np.abs(k))), 3)}


def recognise_word(data: bytes, profile: str) -> dict:
    """The whole chain for one query, with everything the screen draws."""
    t0 = time.perf_counter()
    templates, own, hmm = recogniser(profile)
    if hmm is None:
        raise ValueError(f"Record every command at least {rc.MIN_TAKES} times first.")
    p = _word(data)
    tm = {"detect_and_features": round((time.perf_counter() - t0) * 1000)}
    q = p["features"]
    t = time.perf_counter()
    scores = rc.dtw_scores(templates, q)
    decision = rc.decide(scores, own)
    tm["dtw"] = round((time.perf_counter() - t) * 1000)
    matrices = {}
    for c, (_, take) in scores.items():
        local = local_distances(q, templates.takes[c][take])
        matrices[c] = {"b64": _b64(local), "shape": list(local.shape), "path": [list(step) for step in dtw(local)[2]],
                       "take": take + 1}
    t = time.perf_counter()
    symbols, loglik = hmm.scores(q)
    hmm_best = max(loglik, key=loglik.get)
    states = hmm.models[hmm_best].decode(symbols)
    tm["hmm"] = round((time.perf_counter() - t) * 1000)
    a, b = p["bounds"]
    x = p["x"]
    return {
        "profile": profile,
        "decision": {k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else v) for k, v in decision.items()},
        "distances": [{"command": c, "distance": round(d, 3), "take": take + 1} for c, (d, take) in scores.items()],
        "wave": downsample_wave(x, 900), "duration_s": round(len(x) / TARGET_SR, 3),
        "speech": {"hmm": [round(a * HOP / TARGET_SR, 3), round(min(len(x), b * HOP + FRAME) / TARGET_SR, 3)],
                   "energy_vad": vad(x, TARGET_SR)},
        "features": {"b64": _b64(q.T), "shape": [int(q.shape[1]), int(q.shape[0])]},       # (39, frames)
        "dtw": matrices,
        "hmm": {"best": hmm_best, "loglik": [{"command": c, "value": round(v, 3)} for c, v in loglik.items()],
                "symbols": symbols.tolist(), "states": states.tolist(), "codebook": int(len(hmm.codebook)),
                "n_states": int(len(hmm.models[hmm_best].pi))},
        "lpc": lpc_view(p["word"]), "timings_ms": tm,
    }


def _evaluation() -> dict | None:
    p = RESULTS_DIR / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")).get("words") if p.exists() else None


@router.get("")
def info() -> dict:
    """Commands, how many takes each profile has, sample words and the measured accuracy."""
    return {"commands": rc.COMMANDS, "min_takes": rc.MIN_TAKES,
            "profiles": {"mine": _profile_info("mine"), "sample": _profile_info("sample")},
            "samples": sample_queries(), "evaluation": _evaluation()}


@router.post("/enrol")
async def enrol_take(command: str = Form(...), file: UploadFile = File(...)):
    """Store one take of a command in the user's profile (features only)."""
    if command not in rc.IDS:
        return error(404, "unknown_command", "Unknown command.")
    data = await file.read()
    try:
        p = await run_in_threadpool(_word, data)
    except ValueError as e:
        return error(422, "no_word", str(e))
    with _lock:
        t = rc.Templates.load(MINE_PATH)
        t.add(command, p["features"])
        t.save(MINE_PATH)
        _cache.pop("mine", None)
    info_ = await run_in_threadpool(_profile_info, "mine")
    return {"word_s": round(len(p["word"]) / TARGET_SR, 2), **info_}


@router.post("/clear")
async def clear(command: str | None = Form(None)):
    """Delete the user's takes (one command, or all)."""
    if command is not None and command not in rc.IDS:
        return error(404, "unknown_command", "Unknown command.")
    with _lock:
        t = rc.Templates.load(MINE_PATH)
        if command:
            t.takes.pop(command, None)
        else:
            t.takes.clear()
        if t.takes:
            t.save(MINE_PATH)
        else:
            MINE_PATH.unlink(missing_ok=True)
        _cache.pop("mine", None)
    return await run_in_threadpool(_profile_info, "mine")


@router.get("/check")
async def check(profile: str = "mine"):
    """Leave-one-out test of the stored takes: are any commands confused with each other?"""
    if profile not in ("mine", "sample"):
        return error(404, "unknown_profile", "Unknown profile.")
    t = (await run_in_threadpool(recogniser, profile))[0]
    if not t.ready():
        return error(422, "not_ready", f"Record every command at least {rc.MIN_TAKES} times first.")
    return await run_in_threadpool(rc.leave_one_out, t)


@router.get("/sample/{name}")
def sample_audio(name: str):
    """A synthetic sample word, with the same quiet lead-in and tail the evaluation uses."""
    if name not in {s["id"] for s in sample_queries()}:
        return error(404, "unknown_sample", "Unknown sample word.")
    return Response(content=_sample_wav(name), media_type="audio/wav")


def _sample_wav(name: str) -> bytes:
    import io

    import soundfile as sf

    from ..eval.word_eval import recording
    buf = io.BytesIO()
    sf.write(buf, recording(name, "clean"), TARGET_SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@router.post("/recognise")
async def recognise(profile: str = Form("mine"), sample: str | None = Form(None), file: UploadFile | None = File(None)):
    """Recognise one spoken (uploaded) or sample word."""
    if profile not in ("mine", "sample"):
        return error(404, "unknown_profile", "Unknown profile.")
    if sample is not None:
        if sample not in {s["id"] for s in sample_queries()}:
            return error(404, "unknown_sample", "Unknown sample word.")
        data = await run_in_threadpool(_sample_wav, sample)
    elif file is not None:
        data = await file.read()
        if len(data) > 5 * 1024 * 1024:
            return error(413, "too_large", "That recording is too large for one command.")
    else:
        return error(400, "empty", "Say a command or choose a sample word.")
    try:
        return await run_in_threadpool(recognise_word, data, profile)
    except ValueError as e:
        return error(422, "no_word", str(e))
    except Exception:
        log.exception("command recognition failed")
        return error(500, "failed", "Recognition failed on the server.")
