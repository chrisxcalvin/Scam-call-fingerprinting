"""Syllabus algorithms against independent references: brute force, SciPy and librosa (tests only)."""
import itertools

import numpy as np
import pytest
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

from scamshield.config import ARTIFACTS_DIR, DATA_DIR
from scamshield.recognition import commands as rc
from scamshield.recognition.dtw import dtw, linear_distance, local_distances
from scamshield.recognition.frontend import delta, features, hmm_speech_states, prepare, word_bounds
from scamshield.recognition.hmm import backward, forward, log_sum, train_discrete, viterbi
from scamshield.recognition.lpc import autocorrelation, envelope_db, formants, levinson_durbin
from scamshield.recognition.vq import quantise, train_codebook

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- distortion and DTW
def test_local_distances_are_euclidean():
    a, b = RNG.normal(size=(5, 3)), RNG.normal(size=(4, 3))
    want = np.array([[np.linalg.norm(x - y) for y in b] for x in a])
    np.testing.assert_allclose(local_distances(a, b), want, atol=1e-9)


def _all_paths(n, m):
    def walk(i, j, path):
        if (i, j) == (n - 1, m - 1):
            yield path
        for di, dj in ((1, 1), (1, 0), (0, 1)):
            if i + di < n and j + dj < m:
                yield from walk(i + di, j + dj, path + [(i + di, j + dj)])
    yield from walk(0, 0, [(0, 0)])


def test_dtw_finds_the_cheapest_path_of_all_paths():
    d = RNG.uniform(0, 1, size=(5, 6))

    def cost(path):
        total = 2 * d[path[0]]
        for (i0, j0), (i, j) in zip(path, path[1:]):
            total += (2 if (i - i0, j - j0) == (1, 1) else 1) * d[i, j]
        return total

    best = min(cost(p) for p in _all_paths(5, 6))
    norm, acc, path = dtw(d, band=None)
    assert acc[-1, -1] == pytest.approx(best) and cost(path) == pytest.approx(best)
    assert norm == pytest.approx(best / 11) and path[0] == (0, 0) and path[-1] == (4, 5)


def test_dtw_matches_librosa_with_the_same_step_weights():
    librosa = pytest.importorskip("librosa")
    d = RNG.uniform(0, 1, size=(30, 41))
    acc = librosa.sequence.dtw(C=d, step_sizes_sigma=np.array([[1, 1], [1, 0], [0, 1]]), weights_mul=np.array([2, 1, 1]),
                               weights_add=np.zeros(3), backtrack=False)
    ours = dtw(d, band=None)[1]
    assert ours[-1, -1] - acc[-1, -1] == pytest.approx(d[0, 0])        # librosa counts the first cell once, we twice


def test_dtw_absorbs_a_tempo_change_that_linear_stretching_cannot():
    t = np.linspace(0, 1, 60)
    a = np.stack([np.sin(2 * np.pi * 2 * t), np.cos(2 * np.pi * 3 * t)], axis=1)
    warped = np.clip(t ** 1.8, 0, 1)                                     # same sequence, spoken unevenly
    b = np.stack([np.sin(2 * np.pi * 2 * warped), np.cos(2 * np.pi * 3 * warped)], axis=1)
    assert dtw(local_distances(a, b), band=None)[0] < 0.25 * linear_distance(a, b)


# ---------------------------------------------------------------- vector quantisation
def test_codebook_finds_separate_clusters_and_distortion_falls():
    centres = np.array([[0.0, 0], [8, 0], [0, 8], [8, 8]])
    x = np.vstack([c + RNG.normal(0, 0.3, size=(80, 2)) for c in centres])
    codebook, history = train_codebook(x, size=4)
    assert all(b <= a + 1e-9 for a, b in zip(history, history[1:])) and history[-1] < 0.25
    assert sorted(np.round(codebook).tolist()) == sorted(centres.tolist())
    assert len(set(quantise(x[:80], codebook)[0])) == 1


# ---------------------------------------------------------------- hidden Markov models
def _toy():
    a = np.array([[0.7, 0.3], [0.2, 0.8]])
    b = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
    pi = np.array([0.6, 0.4])
    obs = np.array([0, 2, 1, 2, 0])
    return np.log(b[:, obs].T), np.log(a), np.log(pi)


def _path_logp(path, log_b, log_a, log_pi):
    return log_pi[path[0]] + log_b[0, path[0]] + sum(log_a[i, j] + log_b[t, j]
                                                     for t, (i, j) in enumerate(zip(path, path[1:]), 1))


def test_forward_backward_and_viterbi_against_every_state_sequence():
    log_b, log_a, log_pi = _toy()
    every = {p: _path_logp(p, log_b, log_a, log_pi) for p in itertools.product(range(2), repeat=5)}
    alpha, total = forward(log_b, log_a, log_pi)
    assert total == pytest.approx(float(log_sum(np.array(list(every.values())), axis=0)))
    beta = backward(log_b, log_a)
    for t in range(5):                                                    # alpha_t . beta_t = P(O) at every time
        assert float(log_sum(alpha[t] + beta[t], axis=0)) == pytest.approx(total)
    path, best = viterbi(log_b, log_a, log_pi)
    assert tuple(path) == max(every, key=every.get) and best == pytest.approx(max(every.values()))


def test_baum_welch_never_lowers_the_likelihood_and_learns_left_to_right():
    seqs = [np.r_[np.full(10, 0), np.full(10, 1), np.full(10, 2)] for _ in range(3)]
    model, history = train_discrete(seqs, n_states=3, n_symbols=4, iterations=8, floor=1e-4)
    assert all(b >= a - 1e-6 for a, b in zip(history, history[1:]))
    assert np.allclose(np.tril(model.a, -1), 0) and np.allclose(model.a.sum(axis=1), 1) and np.allclose(model.b.sum(axis=1), 1)
    assert model.decode(seqs[0]).tolist() == [0] * 10 + [1] * 10 + [2] * 10
    assert model.log_likelihood(seqs[0]) > model.log_likelihood(seqs[0][::-1]) + 10


# ---------------------------------------------------------------- linear predictive coding
def test_levinson_durbin_solves_the_yule_walker_equations():
    frame = lfilter([1.0], [1, -1.2, 0.8], RNG.normal(size=400)) * np.hamming(400)
    r = autocorrelation(frame, 12)
    a, err, k = levinson_durbin(r)
    np.testing.assert_allclose(a[1:], solve_toeplitz(r[:-1], -r[1:]), atol=1e-8)
    assert err == pytest.approx(float(np.dot(a, r))) and np.all(np.abs(k) < 1)      # stable all-pole model


def test_lpc_recovers_the_resonances_of_a_synthetic_vocal_tract():
    sr, poles = 16000, [(700, 80), (1800, 120)]
    den = np.array([1.0])
    for f, bw in poles:
        radius = np.exp(-np.pi * bw / sr)
        den = np.convolve(den, [1, -2 * radius * np.cos(2 * np.pi * f / sr), radius ** 2])
    excitation = np.zeros(1600)
    excitation[::160] = 1.0                                                 # 100 Hz pulse train
    frame = lfilter([1.0], den, excitation)[800:1200] * np.hamming(400)
    a, err, _ = levinson_durbin(autocorrelation(frame, 8))
    found = [f for f, _ in formants(a, sr)]
    for f, _ in poles:
        assert min(abs(f - g) for g in found) < 60
    env = envelope_db(a, err, 512)
    assert env.shape == (257,) and abs(np.argmax(env) * sr / 512 - 700) < 80


# ---------------------------------------------------------------- front end
def test_delta_is_the_slope():
    ramp = np.arange(20.0)[:, None] * np.array([[2.0, -0.5]])
    np.testing.assert_allclose(delta(ramp)[2:-2], np.tile([2.0, -0.5], (16, 1)), atol=1e-12)


def _burst(sr=16000):
    x = RNG.normal(0, 0.001, int(1.6 * sr))
    t = np.arange(int(0.5 * sr)) / sr
    x[int(0.6 * sr): int(1.1 * sr)] += 0.5 * np.sin(2 * np.pi * 220 * t)
    return x


def test_hmm_speech_detector_finds_the_burst_and_ignores_silence():
    a, b = word_bounds(hmm_speech_states(_burst()))
    assert a * 0.01 == pytest.approx(0.6, abs=0.08) and b * 0.01 == pytest.approx(1.1, abs=0.08)
    assert prepare(RNG.normal(0, 0.001, 32000), 16000) is None
    f = features(_burst()[9000:18000])
    assert f.shape[1] == 39 and np.allclose(f.mean(axis=0), 0, atol=1e-6)


def test_rejection_rule():
    far = {c: (9.0, 0) for c in rc.IDS}
    near = {**far, "help": (2.0, 1)}
    assert rc.decide(near, own_spread=3.0)["command"] == "help"
    assert rc.decide(far, own_spread=3.0)["command"] is None                            # nothing close enough
    assert rc.decide({**near, "why": (2.1, 0)}, own_spread=3.0)["command"] is None      # two equally close


# ---------------------------------------------------------------- end to end (synthetic words)
needs_words = pytest.mark.skipif(not (DATA_DIR / "words" / "manifest.csv").exists(), reason="run scripts/gen_words.py")


@needs_words
def test_templates_survive_saving_and_recognise_an_unseen_rate(tmp_path):
    from scamshield.eval.word_eval import enrol, feats, manifest
    rows = [r for r in manifest() if r["voice"] == "en-US-AriaNeural"]
    t = enrol(rows, "en-US-AriaNeural")
    t.save(tmp_path / "t.npz")
    back = rc.Templates.load(tmp_path / "t.npz")
    assert back.counts() == {c: 3 for c in rc.IDS} and back.ready()
    own = rc.spread(back)
    for r in rows:
        if r["rate"] == 25 and r["kind"] == "command":
            assert rc.decide(rc.dtw_scores(back, feats(r["file"], "clean", 39)), own)["command"] == r["word"]
    assert rc.leave_one_out(back)["confusions"] == []


@needs_words
def test_word_api_enrols_recognises_and_refuses_silence(tmp_path, monkeypatch):
    import io

    import soundfile as sf
    from fastapi.testclient import TestClient

    from scamshield.api import words
    from scamshield.api.main import app
    monkeypatch.setattr(words, "MINE_PATH", tmp_path / "mine.npz")            # never touch the user's own takes
    words._cache.clear()
    c = TestClient(app)

    def wav(x):
        b = io.BytesIO()
        sf.write(b, x, 16000, format="WAV")
        return {"file": ("w.wav", b.getvalue(), "audio/wav")}

    assert c.post("/api/words/enrol", data={"command": "why"}, files=wav(RNG.normal(0, 0.001, 32000))).status_code == 422
    assert c.post("/api/words/recognise", data={"profile": "mine"}, files=wav(_burst())).status_code == 422   # not enrolled
    assert c.post("/api/words/enrol", data={"command": "nope"}, files=wav(_burst())).status_code == 404
    assert c.get("/api/words/sample/..%2F..%2F.env").status_code == 404
    from scamshield.eval.word_eval import recording
    for command in rc.IDS:
        for rate in ("-10", "+0", "+10"):
            r = c.post("/api/words/enrol", data={"command": command}, files=wav(recording(f"{command}__US_Aria__{rate}.wav", "clean")))
            assert r.status_code == 200, r.text
    j = c.post("/api/words/recognise", data={"profile": "mine"}, files=wav(recording("report__US_Aria__+25.wav", "clean"))).json()
    assert j["decision"]["command"] == "report" and j["hmm"]["best"] == "report" and len(j["distances"]) == 5
    assert j["features"]["shape"][0] == 39 and len(j["lpc"]["spectrum_db"]) == 257 and j["dtw"]["report"]["path"][0] == [0, 0]
    assert c.post("/api/words/clear").json()["counts"] == {k: 0 for k in rc.IDS} and not (tmp_path / "mine.npz").exists()
    words._cache.clear()
