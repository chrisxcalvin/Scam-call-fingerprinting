"""Evaluation of the voice-command recogniser on synthetic isolated words (data/words, scripts/gen_words.py).

Protocol: "same speaker" enrols a voice's 3 takes per command (rates -10, 0, +10 %) and tests the unseen rates
(-25, +25 %) clean, in white noise (20 and 10 dB SNR) and through the phone band; other words must be rejected.
"Different speaker" enrols one voice and tests another. Settings are chosen on the development voices only
(`--select`); the reported numbers come from the test voices (`run_eval --words`).

Usage: python -m scamshield.eval.word_eval --select"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from functools import lru_cache

import numpy as np

from ..audio.degrade import add_noise, telephone
from ..audio.preprocess import preprocess
from ..audio.vad import vad
from ..config import DATA_DIR, RESULTS_DIR, TARGET_SR
from ..recognition import commands as rc
from ..recognition.dtw import linear_distance
from ..recognition.frontend import HOP, PAD_FRAMES, frame_measurements, prepare

WORDS = DATA_DIR / "words"
ENROL_RATES, TEST_RATES = (-10, 0, 10), (-25, 25)
CONDITIONS = ("clean", "snr20", "snr10", "phone")
PAD_S, FLOOR_DB = 0.5, -55.0


def manifest() -> list[dict]:
    with open(WORDS / "manifest.csv", encoding="utf-8", newline="") as f:
        return [dict(r, rate=int(r["rate"])) for r in csv.DictReader(f)]


@lru_cache(maxsize=None)
def recording(name: str, condition: str) -> np.ndarray:
    """The word with 0.5 s of near-silence around it (a faint noise floor, as a real recording has), then damaged."""
    import soundfile as sf

    x, _ = sf.read(WORDS / name, dtype="float64")
    pad = np.zeros(int(PAD_S * TARGET_SR))
    y = np.r_[pad, x, pad]
    y = y + np.random.default_rng(abs(hash_name(name))).standard_normal(y.size) * 10 ** (FLOOR_DB / 20)
    if condition == "snr20":
        y = add_noise(y, 20, seed=1)
    elif condition == "snr10":
        y = add_noise(y, 10, seed=2)
    elif condition == "phone":
        y = telephone(y)
    return preprocess(y, TARGET_SR)


def hash_name(name: str) -> int:
    """Stable seed from a file name (Python's hash() changes between runs)."""
    return int.from_bytes(name.encode()[-8:], "little")


@lru_cache(maxsize=None)
def prepared(name: str, condition: str):
    return prepare(recording(name, condition), TARGET_SR)


def feats(name: str, condition: str, n_dims: int) -> np.ndarray | None:
    p = prepared(name, condition)
    return None if p is None else p["features"][:, :n_dims]


def enrol(rows: list[dict], voice: str, n_dims: int = 39) -> rc.Templates:
    t = rc.Templates()
    for r in rows:
        if r["voice"] == voice and r["kind"] == "command" and r["rate"] in ENROL_RATES:
            t.add(r["word"], feats(r["file"], "clean", n_dims))
    return t


def queries(rows: list[dict], voice: str) -> list[tuple[dict, str]]:
    return [(r, c) for r in rows if r["voice"] == voice and r["rate"] in TEST_RATES
            for c in (CONDITIONS if r["kind"] == "command" else ("clean", "snr20"))]


def same_speaker(rows: list[dict], split: str, n_dims: int = 39, with_hmm: bool = True, size: int = rc.CODEBOOK_SIZE,
                 states: int = rc.HMM_STATES) -> list[dict]:
    """One record per query: truth, condition, DTW scores, the speaker's spread, and the other recognisers' answers."""
    out = []
    for voice in sorted({r["voice"] for r in rows if r["split"] == split}):
        t = enrol(rows, voice, n_dims)
        own = rc.spread(t)
        hmm = rc.HmmRecogniser.train(t, size, states) if with_hmm else None
        for r, cond in queries(rows, voice):
            q = feats(r["file"], cond, n_dims)
            if q is None:
                out.append({"voice": voice, "kind": r["kind"], "truth": r["word"], "condition": cond, "scores": None})
                continue
            rec = {"voice": voice, "kind": r["kind"], "truth": r["word"], "condition": cond, "spread": own,
                   "scores": rc.dtw_scores(t, q)}
            if r["kind"] == "command":
                lin = {c: min(linear_distance(q, f) for f in fs) for c, fs in t.takes.items()}
                rec["linear"] = min(lin, key=lin.get)
                if hmm:
                    ll = hmm.scores(q)[1]
                    rec["hmm"] = max(ll, key=ll.get)
            out.append(rec)
    return out


def closed_set(records: list[dict], method: str) -> float:
    """Accuracy on command words when an answer is forced (no rejection). A word the detector missed counts as wrong."""
    cmd = [r for r in records if r["kind"] == "command"]
    def answer(r):
        if r["scores"] is None:
            return None
        return min(r["scores"], key=lambda c: r["scores"][c][0]) if method == "dtw" else r.get(method)
    return float(np.mean([answer(r) == r["truth"] for r in cmd]))


def open_set(records: list[dict], alpha: float, margin: float) -> dict:
    """With rejection: share of commands accepted correctly, wrong command executed, and other words accepted."""
    got = [(r, None if r["scores"] is None else rc.decide(r["scores"], r["spread"], alpha, margin)["command"]) for r in records]
    cmd = [(r, g) for r, g in got if r["kind"] == "command"]
    other = [(r, g) for r, g in got if r["kind"] != "command"]
    return {"commands_correct": float(np.mean([g == r["truth"] for r, g in cmd])),
            "commands_wrong": float(np.mean([g is not None and g != r["truth"] for r, g in cmd])),
            "commands_rejected": float(np.mean([g is None for _, g in cmd])),
            "other_words_accepted": float(np.mean([g is not None for _, g in other]))}


def different_speaker(rows: list[dict], split: str) -> dict:
    voices = sorted({r["voice"] for r in rows if r["split"] == split})
    dtw_ok, hmm_ok = [], []
    for a, b in itertools.permutations(voices, 2):
        t = enrol(rows, a)
        hmm = rc.HmmRecogniser.train(t)
        for r in rows:
            if r["voice"] == b and r["kind"] == "command" and r["rate"] == 0:
                q = feats(r["file"], "clean", 39)
                s = rc.dtw_scores(t, q)
                dtw_ok.append(min(s, key=lambda c: s[c][0]) == r["word"])
                ll = hmm.scores(q)[1]
                hmm_ok.append(max(ll, key=ll.get) == r["word"])
    return {"dtw": float(np.mean(dtw_ok)), "hmm": float(np.mean(hmm_ok)), "n": len(dtw_ok)}


def endpoints(rows: list[dict], split: str) -> list[dict]:
    """Mean boundary error (ms) of the HMM speech detector and of the energy VAD, against the boundaries of the clean
    synthetic word (frames within 35 dB of its loudest frame). `hmm_raw` is the detector's own decision; `hmm` includes
    the 40 ms safety padding added on both sides before features are computed."""
    import soundfile as sf

    out = []
    chosen = [r for r in rows if r["split"] == split and r["rate"] == 0]
    for cond in CONDITIONS:
        err = {"hmm": [], "hmm_raw": [], "energy": []}
        for r in chosen:
            clean, _ = sf.read(WORDS / r["file"], dtype="float64")
            e = frame_measurements(clean)[:, 0]
            on = np.where(e > e.max() - 35)[0]
            ref = (PAD_S + on[0] * HOP / TARGET_SR, PAD_S + (on[-1] * HOP + 400) / TARGET_SR)
            x = recording(r["file"], cond)
            p = prepared(r["file"], cond)
            if p is not None:
                a, b = p["bounds"]
                for key, pad_frames in (("hmm", 0), ("hmm_raw", PAD_FRAMES)):
                    start, end = (a + pad_frames) * HOP / TARGET_SR, (b - pad_frames) * HOP / TARGET_SR
                    err[key].append((abs(start - ref[0]) + abs(end - ref[1])) / 2)
            segs = vad(x, TARGET_SR)
            if segs:
                err["energy"].append((abs(segs[0][0] - ref[0]) + abs(segs[-1][1] - ref[1])) / 2)
        out.append({"condition": cond, "n": len(chosen),
                    "hmm_median_ms": round(float(np.median(err["hmm"])) * 1000) if err["hmm"] else None,
                    "hmm_raw_median_ms": round(float(np.median(err["hmm_raw"])) * 1000) if err["hmm_raw"] else None,
                    "hmm_found": len(err["hmm"]),
                    "energy_median_ms": round(float(np.median(err["energy"])) * 1000) if err["energy"] else None,
                    "energy_found": len(err["energy"])})
    return out


def select() -> None:
    """Development voices only: rejection settings for DTW, then codebook size and states for the HMM."""
    rows = manifest()
    rec = same_speaker(rows, "dev", with_hmm=False)
    print(f"dev, forced choice: DTW {closed_set(rec, 'dtw') * 100:.1f}%  linear {closed_set(rec, 'linear') * 100:.1f}%")
    grid = []
    for alpha, margin in itertools.product([1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0, 3.5, 4.0],
                                           [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]):
        m = open_set(rec, alpha, margin)
        score = m["commands_correct"] - m["other_words_accepted"] - 2 * m["commands_wrong"]
        grid.append((score, alpha, margin, m))
    grid.sort(key=lambda g: (-g[0], g[1], g[2]))
    for score, alpha, margin, m in grid[:6]:
        print(f"  alpha {alpha:<5} margin {margin:<5} score {score:.3f}  " + "  ".join(f"{k} {v * 100:.1f}%" for k, v in m.items()))
    for size, states in itertools.product([16, 32, 64], [3, 5, 7]):
        r = same_speaker(rows, "dev", with_hmm=True, size=size, states=states)
        print(f"  HMM codebook {size:3d} states {states}: forced choice {closed_set(r, 'hmm') * 100:.1f}%")


def evaluate() -> dict:
    """Test voices, current settings -> summary["words"] in artifacts/results/summary.json."""
    t0 = time.time()
    rows = manifest()
    rec = same_speaker(rows, "test")
    static = same_speaker(rows, "test", n_dims=13, with_hmm=False)
    voices = sorted({r["voice"] for r in rows if r["split"] == "test"})
    out = {
        "data": "synthetic text-to-speech words; settings chosen on 3 development voices, measured on 3 other voices",
        "test_voices": voices, "n_command_queries": sum(r["kind"] == "command" for r in rec),
        "n_other_queries": sum(r["kind"] != "command" for r in rec),
        "settings": {"reject_alpha": rc.REJECT_ALPHA, "reject_margin": rc.REJECT_MARGIN, "codebook": rc.CODEBOOK_SIZE,
                     "hmm_states": rc.HMM_STATES, "takes_per_command": len(ENROL_RATES)},
        "forced_choice": {"dtw": closed_set(rec, "dtw"), "dtw_static_features_only": closed_set(static, "dtw"),
                          "no_time_warping": closed_set(rec, "linear"), "vq_hmm": closed_set(rec, "hmm")},
        "by_condition": [{"condition": c, "dtw": closed_set([r for r in rec if r["condition"] == c], "dtw"),
                          "vq_hmm": closed_set([r for r in rec if r["condition"] == c], "hmm")} for c in CONDITIONS],
        "with_rejection": open_set(rec, rc.REJECT_ALPHA, rc.REJECT_MARGIN),
        "different_speaker": different_speaker(rows, "test"),
        "endpoints": endpoints(rows, "test"),
        "runtime_s": round(time.time() - t0, 1),
    }
    p = RESULTS_DIR / "summary.json"
    summary = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"splits": {}}
    summary["words"] = out
    p.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true", help="choose settings on the development voices")
    if ap.parse_args().select:
        select()
    else:
        print(json.dumps(evaluate(), indent=1))
