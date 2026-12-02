"""Speech Lab and Scam Drill: damage functions, browser-recording decode, and (with data) the endpoints."""
import io
import random
from collections import Counter

import numpy as np
import pytest

from scamshield.api.casting import voice_fits
from scamshield.api.drill import clip_pool, pick_rounds
from scamshield.audio import degrade
from scamshield.audio.io import load_audio
from scamshield.config import ARTIFACTS_DIR, DATA_DIR

SR = 16_000


def _sine(f, dur=1.0, sr=SR):
    return 0.5 * np.sin(2 * np.pi * f * np.arange(int(sr * dur)) / sr)


def _peak_hz(x, sr=SR):
    return np.argmax(np.abs(np.fft.rfft(x * np.hanning(x.size)))) * sr / x.size


def _band_db(x, f):
    return 20 * np.log10(np.abs(np.fft.rfft(x * np.hanning(x.size)))[int(f * x.size / SR)] + 1e-12)


def test_add_noise_hits_requested_snr():
    x = _sine(440)
    for snr in (20.0, 0.0, -5.0):
        noise = degrade.add_noise(x, snr) - x
        assert 10 * np.log10(np.mean(x ** 2) / np.mean(noise ** 2)) == pytest.approx(snr, abs=0.01)


def test_telephone_keeps_voice_band_and_removes_the_rest():
    low, mid, high = (degrade.telephone(_sine(f)) for f in (60, 1000, 6000))
    assert mid.size == SR and _band_db(mid, 1000) - _band_db(_sine(1000), 1000) > -1.0
    assert _band_db(low, 60) - _band_db(_sine(60), 60) < -30
    assert _band_db(high, 6000) - _band_db(_sine(6000), 6000) < -30


def test_tape_speed_scales_length_and_pitch_together():
    y = degrade.tape_speed(_sine(500, 2.0), 1.1)
    assert y.size == pytest.approx(2 * SR / 1.1, rel=0.002) and _peak_hz(y) == pytest.approx(550, abs=2)
    x = _sine(500)
    np.testing.assert_array_equal(degrade.tape_speed(x, 1.0), x)


@pytest.mark.skipif(not degrade.tempo_available(), reason="needs ffmpeg")
def test_tempo_changes_length_but_not_pitch():
    y = degrade.tempo(_sine(500, 3.0), 1.1)
    assert y.size == pytest.approx(3 * SR / 1.1, rel=0.03) and _peak_hz(y) == pytest.approx(500, abs=3)


def test_clip_limits_the_peak():
    x = _sine(300)
    assert np.max(np.abs(degrade.clip(x, 0.8))) == pytest.approx(0.1, abs=1e-6)
    np.testing.assert_array_equal(degrade.clip(x, 0.0), x)


def test_load_audio_decodes_a_browser_recording_without_ffmpeg_program(monkeypatch):
    """webm/opus is what MediaRecorder produces; it must decode even when no ffmpeg executable can be run."""
    av = pytest.importorskip("av")
    buf = io.BytesIO()
    with av.open(buf, "w", format="webm") as box:
        stream = box.add_stream("libopus", rate=48000, layout="mono")
        tone = (_sine(440, 1.0, 48000) * 32767).astype(np.int16)
        for i in range(0, tone.size, 960):
            frame = av.AudioFrame.from_ndarray(tone[i:i + 960][None, :], format="s16", layout="mono")
            frame.sample_rate, frame.pts = 48000, i
            box.mux(stream.encode(frame))
        box.mux(stream.encode(None))
    monkeypatch.setenv("PATH", "")
    x, sr = load_audio(buf.getvalue())
    assert sr == 48000 and x.dtype == np.float32 and x.size == pytest.approx(48000, rel=0.05)
    assert _peak_hz(x, sr) == pytest.approx(440, abs=3)


def test_voice_fits_rejects_a_miscast_speaker():
    rakesh = "Hello, this is Inspector Rakesh Verma from the Cyber Crime Department."
    assert not voice_fits(rakesh, "en-IN-NeerjaNeural") and voice_fits(rakesh, "en-US-GuyNeural")
    assert not voice_fits("Hello, my name is Priya.", "en-AU-WilliamMultilingualNeural")
    assert not voice_fits("Sir, main bank se bol raha hoon.", "enIN_Neerja")
    assert voice_fits("This is the courier company.", "enIN_Neerja") and voice_fits("Officer Gupta speaking.", "en-US-AriaNeural")


def test_pick_rounds_mixes_labels_and_never_repeats_a_script():
    pool = [{"label": lab, "script_id": f"{lab}{i % 6}", "path": i} for lab in ("scam", "legit") for i in range(12)]
    for n in (2, 3, 5, 10):
        for seed in range(20):
            rounds = pick_rounds(pool, n, random.Random(seed))
            counts = Counter(r["label"] for r in rounds)
            assert len(rounds) == n and counts["scam"] >= 1 and counts["legit"] >= 1
            assert abs(counts["scam"] - counts["legit"]) <= 1
            assert len({r["script_id"] for r in rounds}) == n


needs_data = pytest.mark.skipif(not (ARTIFACTS_DIR / "fingerprint_index.pkl").exists()
                                or not (DATA_DIR / "clean").exists() or len({c["label"] for c in clip_pool()}) < 2,
                                reason="needs data + build_library")


@pytest.fixture(scope="module")
def client():
    import os

    from fastapi.testclient import TestClient

    from scamshield.api.main import app
    os.environ["SCAMSHIELD_WARM_TTS"] = "0"
    with TestClient(app) as c:
        yield c


@needs_data
def test_lab_recognises_a_library_recording_and_loses_it_after_a_pitch_shift(client):
    src = client.get("/api/lab/sources").json()["sources"][0]
    assert src["kind"] == "library"
    clean = client.post("/api/lab/process", data={"source": src["id"]}).json()
    fp = clean["fingerprint"]
    assert fp["hit"] and fp["correct_clip"] and fp["aligned"] > 10 * fp["threshold"]
    rows, cols = clean["mfcc_shape"]
    assert rows == 13 and cols == len(clean["tracks"]["f0_hz"]) == len(clean["tracks"]["energy_db"])
    assert clean["spec_shape"][0] == 257 and clean["peaks"] and clean["vad"]
    phone = client.post("/api/lab/process", data={"source": src["id"], "phone": "true", "snr_db": "10"}).json()
    assert phone["fingerprint"]["hit"] and phone["fingerprint"]["aligned"] < fp["aligned"]
    shifted = client.post("/api/lab/process", data={"source": src["id"], "speed": "1.1"}).json()
    assert not shifted["fingerprint"]["hit"]


@needs_data
def test_lab_rejects_unknown_sources_and_bad_ranges(client):
    assert client.post("/api/lab/process", data={"source": "lib:../../.env"}).status_code == 404
    assert client.post("/api/lab/process", data={}).status_code == 404
    assert client.post("/api/lab/process", data={"source": "sample:legit_delivery", "snr_db": "99"}).status_code == 422
    bad = client.post("/api/lab/process", files={"file": ("x.webm", b"not audio", "audio/webm")})
    assert bad.status_code == 415


@needs_data
def test_drill_hides_the_answer_until_the_guess(client):
    start = client.post("/api/drill/start", json={"rounds": 2, "seed": 3}).json()
    gid = start["game_id"]
    assert len(start["rounds"]) == 2 and set(start["rounds"][0]) == {"duration_s"}      # nothing gives it away
    audio = client.get(f"/api/drill/{gid}/0/audio")
    assert audio.status_code == 200 and "content-disposition" not in audio.headers
    truths = []
    for n in range(2):
        a = client.post(f"/api/drill/{gid}/{n}/answer", json={"guess": "scam"}).json()
        truths.append(a["truth"])
        assert a["correct"] == (a["truth"] == "scam") and a["tip"] and a["transcript"]
        assert a["system"]["flagged"] == (a["system"]["level"] in ("high", "scam"))
        assert a["system"]["correct"] == (a["system"]["flagged"] == (a["truth"] == "scam"))
    assert sorted(truths) == ["legit", "scam"]
    assert client.post(f"/api/drill/{gid}/0/answer", json={"guess": "legit"}).status_code == 409
    assert client.post("/api/drill/nope/0/answer", json={"guess": "legit"}).status_code == 404
