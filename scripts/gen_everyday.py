"""Generate everyday (non-call-centre, non-scam) speech with Gemini, for the ordinary-talk check (train_talk_gate.py).

Why: the wording model saw only phone-call scripts (500 scam, 112 legit), so ordinary talk such as a self-introduction
could score as a scam.

  everyday_train.json : training examples       prompt style A
  everyday_dev.json   : development check only  prompt style B, separate calls
The locked test set `everyday_test.json` is hand-written (not generated here), was written before this data existed,
and its SHA-256 is stored beside it.   Usage: python scripts/gen_everyday.py
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "scripts" / "corpus"
MODEL = "gemini-3.5-flash-lite"

CATEGORIES = [
    "a person introducing themselves (name, place, studies, job, hobbies) to a class, a new neighbour, an interviewer or a group",
    "someone testing a microphone or saying a few random sentences to check that it works",
    "a friendly chat between friends about plans, food, films, sport or weekend trips",
    "a family member talking about home matters: coming late, shopping, health, festivals, travel",
    "a student talking about classes, exams, assignments, labs or a college project",
    "an office worker talking about meetings, deadlines, files or a software problem",
    "someone telling a personal story about childhood, a journey, a funny mistake or a memorable day",
    "someone giving an opinion about phones, traffic, weather, education or a recent match",
    "a customer ordering food, booking a table or ticket, asking about a repair, or returning a library book",
    "someone asking for or giving directions, or asking a stranger for help politely",
    "someone describing their daily routine, a recipe, an exercise habit or a hobby",
    "a short speech or presentation opening at college, a cultural event or a team meeting",
    "answers a candidate gives in a job or admission interview",
    "greetings and good wishes: birthdays, anniversaries, exam results, get-well messages",
    "talk that honestly mentions money, banks, police, parcels or phones in daily life (splitting a bill, salary day, a police station near home, a parcel that arrived)",
]
LENGTHS = {"short": "3 to 12 words each", "medium": "15 to 35 words each", "long": "40 to 90 words each"}
HINGLISH = [CATEGORIES[i] for i in (0, 2, 3, 4, 6, 8, 13, 14)]
LANG_NOTE = {"en": "English as spoken in India (Indian names and places).",
             "hi": "Hinglish: Hindi written in the ROMAN alphabet mixed with English words. Never use Devanagari or Urdu script."}


def prompt(split: str, category: str, length: str, lang: str, n: int) -> str:
    if split == "everyday_train":
        head = ("You are helping build a dataset so that a DEFENSIVE scam-call detector does not flag ordinary talk.\n"
                f"Write {n} distinct things a person might say out loud, as plain speech-to-text transcripts.\nSituation: {category}.")
    else:
        head = (f"Produce {n} varied transcripts of ordinary spoken language, each from a different speaker.\nContext: {category}.\n"
                "Use a natural spoken register, sometimes with hesitation or an unfinished thought.")
    return (f"{head}\nLength: {LENGTHS[length]}.\nLanguage: {LANG_NOTE[lang]}\nAll names are fictional. Nothing may be a scam, a threat, "
            f"or a request for codes, passwords or urgent money.\nReturn ONLY a JSON array of {n} strings.")


def call(client, types, text: str, tries: int = 4) -> list[str]:
    for k in range(tries):
        try:
            r = client.models.generate_content(model=MODEL, contents=text,
                                               config=types.GenerateContentConfig(temperature=1.0, response_mime_type="application/json"))
            out = [re.sub(r"\s+", " ", a).strip() for a in json.loads(r.text) if isinstance(a, str) and len(a.split()) >= 2]
            if out and not any(re.search(r"[ऀ-ॿ؀-ۿ]", a) for a in out):   # no Devanagari/Urdu script
                return out
        except Exception:                                          # rate limit, malformed JSON, transient network
            time.sleep(4 * (k + 1))
    return []


def build(split: str, per_call: dict[str, int], seen: set[str]) -> list[dict]:
    from google import genai
    from google.genai import types

    from scamshield.agent.tts import _use_os_trust_store
    from scamshield.config import get_settings
    _use_os_trust_store()
    client = genai.Client(api_key=get_settings().gemini_api_key.strip(), http_options=types.HttpOptions(timeout=120000))
    jobs = [(c, length, "en", per_call["en"]) for c in CATEGORIES for length in LENGTHS]
    jobs += [(c, length, "hi", per_call["hi"]) for c in HINGLISH for length in ("short", "medium")]
    random.Random(7).shuffle(jobs)
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda j: call(client, types, prompt(split, *j)), jobs))
    items = []
    for (category, length, lang, _), texts in zip(jobs, results):
        for t in texts:
            key = re.sub(r"\W+", " ", t.lower()).strip()
            if key not in seen:
                seen.add(key)
                items.append({"id": f"{split}_{len(items):04d}", "label": "legit", "category": category, "length": length,
                              "lang": lang, "text": t, "split": split, "model": MODEL})
    print(f"{split}: {len(items)} lines from {len(jobs)} calls ({sum(not r for r in results)} failed)", flush=True)
    return items


def main() -> None:
    test = json.loads((OUT / "everyday_test.json").read_text(encoding="utf-8"))
    seen = {re.sub(r"\W+", " ", x["text"].lower()).strip() for x in test}        # never train or select on a test line
    for split, per_call in [("everyday_train", {"en": 12, "hi": 10}), ("everyday_dev", {"en": 4, "hi": 4})]:
        p = OUT / f"{split}.json"
        if p.exists():
            print(f"{split}: exists, skipping (delete the file to regenerate)")
            seen |= {re.sub(r"\W+", " ", x["text"].lower()).strip() for x in json.loads(p.read_text(encoding="utf-8"))}
            continue
        p.write_text(json.dumps(build(split, per_call, seen), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
