"""Synthetic isolated-word data for the voice-command recogniser -> data/words/ (needs internet once).

5 commands + 7 other words, read by 6 text-to-speech voices at 5 speaking rates. Voices are split so settings are
chosen on the development voices and reported on voices never used for any choice.   Usage: python scripts/gen_words.py
"""
from __future__ import annotations

import asyncio
import csv
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scamshield.agent.tts import _use_os_trust_store  # noqa: E402
from scamshield.audio.io import load_audio  # noqa: E402
from scamshield.audio.preprocess import preprocess  # noqa: E402
from scamshield.recognition.commands import COMMANDS  # noqa: E402

OUT = ROOT / "data" / "words"
VOICES = {"dev": ["en-IN-NeerjaNeural", "en-IN-PrabhatNeural", "en-US-GuyNeural"],
          "test": ["en-GB-SoniaNeural", "en-US-AriaNeural", "en-GB-RyanNeural"]}
OTHER = ["hello", "yes", "okay", "bank account", "water", "money", "tomorrow"]
RATES = [-25, -10, 0, 10, 25]


async def synthesise(text: str, voice: str, rate: int, tries: int = 4) -> bytes:
    import edge_tts

    for k in range(tries):
        try:
            out = b""
            async for m in edge_tts.Communicate(text, voice, rate=f"{rate:+d}%").stream():
                if m["type"] == "audio":
                    out += m["data"]
            if out:
                return out
        except Exception:
            await asyncio.sleep(2 * (k + 1))
    raise RuntimeError(f"text-to-speech failed for {text!r} ({voice})")


async def main() -> None:
    _use_os_trust_store()
    OUT.mkdir(parents=True, exist_ok=True)
    words = [(c["id"], c["say"], "command") for c in COMMANDS] + [(w.replace(" ", "_"), w, "other") for w in OTHER]
    rows = [{"file": f"{wid}__{v.split('-')[1]}_{v.split('-')[2].replace('Neural', '')}__{r:+d}.wav", "word": wid, "text": text,
             "kind": kind, "voice": v, "rate": r, "split": split}
            for split, voices in VOICES.items() for v in voices for wid, text, kind in words for r in RATES]
    gate = asyncio.Semaphore(6)

    async def one(row: dict) -> None:
        p = OUT / row["file"]
        if p.exists():
            return
        async with gate:
            mp3 = await synthesise(row["text"], row["voice"], row["rate"])
        x, sr = load_audio(mp3)
        sf.write(p, preprocess(x, sr), 16000, subtype="PCM_16")

    await asyncio.gather(*(one(r) for r in rows))
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips in {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
