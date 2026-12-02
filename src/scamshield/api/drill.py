"""Scam Drill (Owner C): "can you spot the scam before ScamShield does?"

A game is a few evaluation clips (generated or hand-written calls, read by TTS voices; none are in the fingerprint
library). The browser gets only audio under neutral names; the label is revealed after the player has guessed, next to
what the real upload pipeline says about the same clip. ScamShield can be wrong, and the game shows it when it is."""
from __future__ import annotations

import csv
import json
import logging
import random
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import soundfile as sf
from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..config import DATA_DIR
from .casting import voice_fits
from .pipeline import Models, analyze_audio
from .routes import MAX_SESSIONS, _evidence, _remember, error

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/drill")
POOLS = [(DATA_DIR / "holdout", "manifest_holdout.csv", "scripts_holdout.json"),           # hand-written calls
         (DATA_DIR / "corpus_audio" / "test2", "manifest.csv", "scripts.json")]            # generated calls
MAX_GAMES = 20
MAX_CACHE = 60
_games: "OrderedDict[str, list[dict]]" = OrderedDict()
_cache: "OrderedDict[str, tuple]" = OrderedDict()            # clip path -> (AnalysisResult, Evidence)
_lock = threading.Lock()                                     # one analysis at a time (shared Whisper model)

TIPS = {
    "digital_arrest": "Police and courts do not arrest anyone over a phone or video call, or ask for money to clear "
                      "your name. Hang up and call the police station yourself.",
    "kyc_otp": "A bank will not ask for your OTP, PIN or card details on a call. Open the bank's own app or call the "
               "number printed on your card.",
    "lottery_prize": "A prize that needs a fee first is not a prize. Do not pay anything to receive money.",
    "relative_emergency": "Hang up and call your relative, or someone with them, on the number you already have "
                          "before sending any money.",
    "fake_courier": "Check parcel problems in the courier's own app or website. Do not pay or share codes on the call.",
    "tech_support": "Real companies do not cold-call about a virus on your computer. Never give remote access to a "
                    "caller.",
    "legit": "Genuine calls can mention OTPs, banks or accidents. The difference is that they do not push you to share "
             "a secret or pay right now. If unsure, call the official number yourself.",
}


def clip_pool() -> list[dict]:
    """Undamaged clips that exist on disk and whose voice suits the speaker in the script:
    `{path, label, scam_type, lang, script_id}`."""
    out: list[dict] = []
    for base, manifest, scripts in POOLS:
        if not (base / manifest).exists():
            continue
        texts = ({s["id"]: s["text"] for s in json.loads((base / scripts).read_text(encoding="utf-8"))}
                 if (base / scripts).exists() else {})
        with open(base / manifest, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                p = base / "clean" / r["file"]
                if (r["augmentation"] == "none" and r.get("rate", "normal") == "normal" and p.exists()
                        and voice_fits(texts.get(r["script_id"], ""), r["voice"])):
                    out.append({"path": p, "label": r["label"], "scam_type": r["type"], "lang": r["lang"],
                                "script_id": r["script_id"]})
    return out


def pick_rounds(pool: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n clips with different scripts, about half scam and half genuine (never all one kind when n >= 2)."""
    by_label = {lab: [c for c in pool if c["label"] == lab] for lab in ("scam", "legit")}
    n_scam = min(max(n // 2 + (rng.random() < 0.5) * (n % 2), 1), max(n - 1, 1))
    chosen: list[dict] = []
    for lab, k in (("scam", n_scam), ("legit", n - n_scam)):
        clips = by_label[lab][:]
        rng.shuffle(clips)
        seen: set[str] = set()
        for c in clips:
            if len(seen) >= k:
                break
            if c["script_id"] not in seen:
                seen.add(c["script_id"])
                chosen.append(c)
    rng.shuffle(chosen)
    return chosen


def analyse_clip(path: Path, models: Models) -> tuple:
    """The upload pipeline on one clip (cached, so the answer is instant when it was prepared in the background)."""
    key = str(path)
    with _lock:
        if key not in _cache:
            _cache[key] = analyze_audio(path.read_bytes(), models)
            while len(_cache) > MAX_CACHE:
                _cache.popitem(last=False)
        return _cache[key]


def _prepare(rounds: list[dict], models: Models) -> None:
    for r in rounds:
        try:
            analyse_clip(r["path"], models)
        except Exception:
            log.exception("drill: could not prepare a clip")


class StartRequest(BaseModel):
    rounds: int = Field(5, ge=2, le=10)
    hinglish: bool = False          # the Hindi-English calls are read by English voices and are hard to follow by ear
    seed: int | None = None


class AnswerRequest(BaseModel):
    guess: Literal["scam", "legit"]


@router.post("/start")
def start(req: StartRequest, request: Request):
    """New game -> `{game_id, rounds: [{duration_s}]}`; analysis of the clips starts in the background."""
    models = getattr(request.app.state, "models", None)
    if models is None or models.index is None:
        return error(503, "not_ready", "Models are not loaded on the server.")
    pool = [c for c in clip_pool() if req.hinglish or c["lang"] == "en"]
    if len({c["label"] for c in pool}) < 2:
        return error(503, "no_clips", "The drill needs the holdout or generated call audio in data/.")
    rounds = [dict(c, answered=False) for c in pick_rounds(pool, req.rounds, random.Random(req.seed))]
    game_id = uuid.uuid4().hex[:12]
    _remember(_games, game_id, rounds, MAX_GAMES)
    threading.Thread(target=_prepare, args=(rounds, models), daemon=True).start()
    return {"game_id": game_id, "rounds": [{"duration_s": round(sf.info(str(r["path"])).duration, 1)} for r in rounds]}


def _round(game_id: str, n: int) -> dict | None:
    rounds = _games.get(game_id)
    return rounds[n] if rounds and 0 <= n < len(rounds) else None


@router.get("/{game_id}/{n}/audio")
def audio(game_id: str, n: int):
    """The call of round n, under a name that does not give the answer away."""
    r = _round(game_id, n)
    if r is None:
        return error(404, "unknown_round", "This game has expired. Start a new one.")
    return Response(content=r["path"].read_bytes(), media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.post("/{game_id}/{n}/answer")
async def answer(game_id: str, n: int, req: AnswerRequest, request: Request):
    """Score one guess and reveal the truth next to ScamShield's verdict and its evidence."""
    r = _round(game_id, n)
    if r is None:
        return error(404, "unknown_round", "This game has expired. Start a new one.")
    if r["answered"]:
        return error(409, "already_answered", "You already answered this call.")
    r["answered"] = True
    try:
        result, evidence = await run_in_threadpool(analyse_clip, r["path"], request.app.state.models)
    except Exception:
        r["answered"] = False
        log.exception("drill analysis failed")
        return error(500, "analysis_failed", "Analysis failed on the server. Try again.")
    _remember(_evidence, result.session_id, evidence, MAX_SESSIONS)       # lets the assistant discuss this call
    truth = r["label"]
    flagged = result.final.level in ("high", "scam")                      # same rule as the evaluation
    return {
        "truth": truth, "correct": req.guess == truth,
        "scam_type": r["scam_type"] if truth == "scam" else None, "lang": r["lang"],
        "tip": TIPS.get(r["scam_type"] if truth == "scam" else "legit", TIPS["legit"]),
        "system": {"flagged": flagged, "correct": flagged == (truth == "scam"), "level": result.final.level,
                   "score": result.final.score, "reasons": result.final.top_reasons,
                   "scam_type": evidence.scam_type_guess},
        "transcript": [s.model_dump() for s in result.transcript], "session_id": result.session_id,
    }
