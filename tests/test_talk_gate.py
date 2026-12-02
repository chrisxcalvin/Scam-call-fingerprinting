"""The ordinary-talk check: everyday conversation must not be flagged by the call-script wording model, and the check
must never silence red flags or a known recording."""
import numpy as np

from scamshield.api.pipeline import Models, _fuse_layers
from scamshield.schemas import TranscriptSegment
from scamshield.understanding.redflags import red_flags

CFG = {"weights": {"fingerprint": 0.95, "script": 0.8, "redflags": 0.6, "voice": 0.25}, "level_bounds": [30.0, 60.0, 85.0],
       "fp_override": 90.0, "safe_context_cap": 0.3, "text_range": [0.0, 1.0], "script_sim_range": [0.5, 0.9]}


class AlwaysScam:
    """Stand-in wording model that finds every text as scam-like as possible."""

    def decision(self, texts):
        return np.full(len(texts), 5.0)


class Gate:
    """Stand-in ordinary-talk classifier: says 'ordinary' when the word 'college' appears."""
    meta = {"threshold": 1.0}

    def decision(self, texts):
        return np.array([3.0 if "college" in t else -3.0 for t in texts])


def judge(text: str, fp_type: str | None = None, gate=Gate()):
    segs = [TranscriptSegment(start_s=0, end_s=5, text=text, language="en")]
    return _fuse_layers(fp_type, 0.9 if fp_type else 0.0, [], red_flags(segs), text, CFG, 5.0,
                        Models(text_model=AlwaysScam(), talk_gate=gate))


def test_ordinary_talk_is_not_judged_by_the_wording_model():
    s = judge("Hello, my name is Chris and I study at the college near the lake.")
    assert s.level == "safe" and s.components.script == 0
    assert any("ordinary conversation" in r for r in s.top_reasons) and not any("typical of" in r for r in s.top_reasons)


def test_other_speech_is_still_judged():
    s = judge("Your parcel is held, settle the charge with me today.")
    assert s.components.script == 1 and s.level in ("high", "scam")


def test_a_red_flag_overrides_the_check():
    s = judge("I am from the college office, please read out the OTP right now.")
    assert s.components.redflags > 0 and s.components.script == 1 and s.level in ("high", "scam")


def test_a_known_recording_overrides_the_check():
    s = judge("college", fp_type="kyc_otp")
    assert s.level == "scam" and not any("ordinary conversation" in r for r in s.top_reasons)


def test_without_a_trained_check_nothing_changes_and_silence_adds_no_reason():
    assert judge("see you at college", gate=None).components.script == 1
    assert not any("ordinary conversation" in r for r in judge("").top_reasons)
