"""Record the per-tick risk trace of every simulated live call, so alert rules can be compared offline.

The score timeline does not depend on the alert rule (the LevelTracker only turns scores into levels/alerts), so one
recording per split is enough to evaluate any rule. Whisper output is cached (artifacts/cache/stt, prefix live_).
Output: artifacts/results/live_traces_<split>.json
Usage : PYTHONPATH=src python scripts/live_traces.py dev2 [test holdout test2]
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scamshield.api.pipeline import Models  # noqa: E402
from scamshield.api.session import simulate  # noqa: E402
from scamshield.audio.io import load_audio  # noqa: E402
from scamshield.audio.preprocess import preprocess  # noqa: E402
from scamshield.config import RESULTS_DIR  # noqa: E402
from scamshield.eval.run_eval import LIVE_AUGS, CachedSTT, load_clips  # noqa: E402
from scamshield.understanding.redflags import red_flags  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    models = Models().load()
    for split in sys.argv[1:] or ["dev2"]:
        t0 = time.time()
        clips = [c for c in load_clips(split, False) if c["augmentation"] in LIVE_AUGS and c["rate"] == "normal"]
        cache = CachedSTT(prefix="live_")
        part = RESULTS_DIR / f"live_traces_{split}.partial.json"
        out = json.loads(part.read_text(encoding="utf-8")) if part.exists() else []     # resume an interrupted run
        done = {r["file"] for r in out}
        for i, c in enumerate(clips, 1):
            if c["file"] in done:
                continue
            cache.file = c["file"]
            x, sr = load_audio(c["path"])
            sess, events = simulate(models, preprocess(x, sr), transcribe_fn=cache)
            ticks, words, fp = [], 0, False
            for e in events:
                if e["type"] == "fp_match":
                    fp = True
                elif e["type"] == "transcript":
                    words += len(e["segment"]["text"].split())
                elif e["type"] == "risk":
                    s = e["state"]
                    ticks.append({"t": s["t_s"], "score": s["score"], "fp": fp, "words": words, "wording": s["components"]["script"],
                                  "wall_ms": round(e.get("wall_ms", 0), 1)})
            key_end = next((g.end_s for g in sess.transcript if any(not f.negated for f in red_flags([g]))), None)
            out.append({"file": c["file"], "label": c["label"], "aug": c["augmentation"], "duration_s": round(sess.duration_s, 2),
                        "key_end": key_end, "by_library": bool(fp), "ticks": ticks})
            if i % 25 == 0 or i == len(clips):
                part.write_text(json.dumps(out), encoding="utf-8")
                print(f"{split}: {i}/{len(clips)} ({time.time() - t0:.0f} s)", flush=True)
        p = RESULTS_DIR / f"live_traces_{split}.json"
        p.write_text(json.dumps(out), encoding="utf-8")
        part.unlink(missing_ok=True)
        print(f"wrote {p.name}", flush=True)


if __name__ == "__main__":
    main()
