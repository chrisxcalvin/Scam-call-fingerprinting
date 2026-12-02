"""Train the ordinary-talk check -> artifacts/talk_gate.pkl (needs the dev and dev-2 evaluations to have been run).

The wording model only ever saw phone-call scripts, so everyday talk (a self-introduction, college chat) can look
scam-like to it. This second classifier answers a different question: "is this ordinary conversation rather than a
phone call from a company, an official or a scammer?" Same features as the wording model (TF-IDF word and character
n-grams, logistic regression, class-balanced, C = 10).

  positives : everyday_train.json                       negatives : the call scripts (train.json, train_direct.json)
  threshold : the highest value any DEVELOPMENT scam call reaches (cached transcripts of dev and dev 2) plus a margin,
              and never below 0. Test sets and the locked everyday set are not read.

When the value exceeds the threshold AND there is no red-flag phrase and no known recording, the wording score is
ignored (api/pipeline._fuse_layers).   Usage: python scripts/train_talk_gate.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scamshield.config import ARTIFACTS_DIR, TALK_GATE_MARGIN, TALK_GATE_PATH, get_settings  # noqa: E402
from scamshield.eval.run_eval import load_clips  # noqa: E402
from scamshield.understanding.text_model import TextModel  # noqa: E402

CORPUS = ROOT / "scripts" / "corpus"
CALL_FILES, TALK_FILE = ("train.json", "train_direct.json"), "everyday_train.json"


def read(name: str) -> list[dict]:
    return json.loads((CORPUS / name).read_text(encoding="utf-8"))


def development_scam_calls() -> list[str]:
    """Whisper transcripts (from run_eval's cache) of every scam clip in the dev and dev-2 splits."""
    s = get_settings()
    cache = ARTIFACTS_DIR / "cache" / "stt" / f"{s.whisper_model}_{s.stt_language}"
    out = []
    for split in ("dev", "dev2"):
        for c in load_clips(split, False):
            if c["label"] != "scam":
                continue
            parts = sorted(cache.glob(f"{Path(c['file']).stem}@*.json"), key=lambda p: float(p.stem.rsplit("@", 1)[1]))
            if not parts:
                raise SystemExit(f"No cached transcript for {c['file']}: run  python -m scamshield.eval.run_eval --split {split}")
            out.append(" ".join(g["text"] for p in parts for g in json.loads(p.read_text(encoding="utf-8"))["segments"]))
    return out


def main() -> None:
    talk = [x["text"] for x in read(TALK_FILE)]
    calls = [x["text"] for n in CALL_FILES for x in read(n)]
    files = [TALK_FILE, *CALL_FILES]
    gate = TextModel.fit(talk + calls, [True] * len(talk) + [False] * len(calls), C=10.0, class_weight="balanced",
                         meta={"corpus": files, "corpus_sha256": [hashlib.sha256((CORPUS / n).read_bytes()).hexdigest()[:16]
                                                                  for n in files]})
    scam = development_scam_calls()
    highest = float(gate.decision(scam).max())
    gate.meta["threshold"] = round(max(0.0, highest + TALK_GATE_MARGIN), 3)
    gate.save(TALK_GATE_PATH)
    dev = [x["text"] for x in read("everyday_dev.json")]
    print(f"saved {TALK_GATE_PATH.name}: threshold {gate.meta['threshold']} (highest of {len(scam)} development scam "
          f"calls {highest:.2f}); recognises {np.mean(gate.decision(dev) > gate.meta['threshold']) * 100:.1f}% of "
          f"{len(dev)} everyday-dev lines")


if __name__ == "__main__":
    main()
