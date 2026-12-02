"""Offline voice commands: "say it and ScamShield acts", recognised without speech-to-text or any network.

Why: during a scam call a frightened person cannot type, and cloud speech services need a connection and send audio
away. A handful of commands, enrolled in the user's own voice, can be recognised on the device by classical pattern
matching (Rabiner & Juang, isolated-word recognition).

Decision (DTW): distance of the query to every stored take; the command of the nearest take wins, but it is accepted
only if that distance is small compared with how much the user's own takes differ among themselves, and clearly smaller
than the best other command. A second recogniser (vector quantisation + one discrete HMM per command) scores the same
query, for comparison."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .dtw import dtw, local_distances
from .hmm import DiscreteHMM, train_discrete
from .vq import quantise, train_codebook

COMMANDS = [
    {"id": "why", "say": "why", "does": "Explains why the call looks risky"},
    {"id": "help", "say": "help me", "does": "Tells you what to do right now"},
    {"id": "report", "say": "report", "does": "Gives the cybercrime reporting numbers"},
    {"id": "again", "say": "again", "does": "Repeats the last reply"},
    {"id": "stop", "say": "stop", "does": "Stops the spoken reply"},
]
IDS = [c["id"] for c in COMMANDS]
# chosen on the development voices (python -m scamshield.eval.word_eval --select): middle of the best flat region
REJECT_ALPHA = 2.2           # accept if distance <= alpha * typical spread of the user's own takes
REJECT_MARGIN = 0.20         # ... and the runner-up command is at least this fraction further away
CODEBOOK_SIZE = 32
HMM_STATES = 5
MIN_TAKES = 2


@dataclass
class Templates:
    """Stored takes of one speaker: command id -> list of feature matrices (frames x 39)."""
    takes: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        return {c: len(self.takes.get(c, [])) for c in IDS}

    def ready(self) -> bool:
        return all(n >= MIN_TAKES for n in self.counts().values())

    def add(self, command: str, feats: np.ndarray, keep: int = 5) -> None:
        self.takes.setdefault(command, []).append(feats)
        del self.takes[command][:-keep]

    def save(self, path: Path) -> None:
        """Features only (no audio is stored)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f"{c}__{i}": f for c, fs in self.takes.items() for i, f in enumerate(fs)})

    @classmethod
    def load(cls, path: Path) -> "Templates":
        out = cls()
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                for key in sorted(z.files):
                    out.takes.setdefault(key.split("__")[0], []).append(z[key])
        return out


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return dtw(local_distances(a, b))[0]


def spread(t: Templates) -> float:
    """How far apart takes of the same command are for this speaker: the median over all same-command pairs."""
    d = [distance(a, b) for fs in t.takes.values() for i, a in enumerate(fs) for b in fs[i + 1:]]
    return float(np.median(d)) if d else float("inf")


def dtw_scores(t: Templates, query: np.ndarray) -> dict[str, tuple[float, int]]:
    """command -> (smallest normalised DTW distance to its takes, index of that take)."""
    out = {}
    for c in IDS:
        d = [distance(query, f) for f in t.takes.get(c, [])]
        if d:
            out[c] = (float(min(d)), int(np.argmin(d)))
    return out


def decide(scores: dict[str, tuple[float, int]], own_spread: float, alpha: float = REJECT_ALPHA,
           margin: float = REJECT_MARGIN) -> dict:
    """Nearest command, accepted or rejected. Returns {command|None, best, distance, threshold, margin, reason}."""
    order = sorted(scores, key=lambda c: scores[c][0])
    best = order[0]
    d1 = scores[best][0]
    gap = (scores[order[1]][0] - d1) / max(d1, 1e-9) if len(order) > 1 else float("inf")
    limit = alpha * own_spread
    reason = None
    if d1 > limit:
        reason = "It does not sound close enough to any of your commands."
    elif gap < margin:
        reason = "Two commands sound equally close. Please say it again."
    return {"command": None if reason else best, "best": best, "distance": d1, "threshold": limit, "margin": gap,
            "reason": reason}


@dataclass
class HmmRecogniser:
    """One codebook for all commands and one left-to-right discrete HMM per command, trained on the stored takes."""
    codebook: np.ndarray
    models: dict[str, DiscreteHMM]

    @classmethod
    def train(cls, t: Templates, size: int = CODEBOOK_SIZE, states: int = HMM_STATES) -> "HmmRecogniser":
        frames = np.vstack([f for fs in t.takes.values() for f in fs])
        size = min(size, 2 ** int(np.floor(np.log2(max(2, len(frames) // 4)))))
        codebook, _ = train_codebook(frames, size)
        models = {c: train_discrete([quantise(f, codebook)[0] for f in fs], states, len(codebook))[0]
                  for c, fs in t.takes.items()}
        return cls(codebook, models)

    def scores(self, query: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """(symbol sequence, command -> log-likelihood per frame)."""
        sym = quantise(query, self.codebook)[0]
        return sym, {c: m.log_likelihood(sym) / len(sym) for c, m in self.models.items()}


def leave_one_out(t: Templates) -> dict:
    """Test every stored take against the others: shows before a demo whether any commands are confused."""
    total = correct = 0
    confusions: list[dict] = []
    for c, fs in t.takes.items():
        for i, f in enumerate(fs):
            rest = Templates({k: [g for j, g in enumerate(v) if not (k == c and j == i)] for k, v in t.takes.items()})
            if not rest.takes.get(c):
                continue
            got = decide(dtw_scores(rest, f), spread(rest))
            total += 1
            if got["command"] == c:
                correct += 1
            else:
                confusions.append({"command": c, "take": i + 1, "heard": got["command"], "nearest": got["best"]})
    return {"total": total, "correct": correct, "confusions": confusions}
