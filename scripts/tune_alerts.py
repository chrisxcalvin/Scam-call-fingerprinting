"""Choose the live alert rule on dev2 ONLY, then report it on the other splits.

Reads the recorded score traces (scripts/live_traces.py) and replays them through the real LevelTracker, so the
numbers are what the live app would do.

SELECTION RULE (fixed before any result was looked at):
  among the rules whose dev2 scam-alert rate is at least (current rule - 3 points) and whose median first-alert time on
  scam calls is at most (current rule + 4 s), take the lowest dev2 legit-alert rate; ties: more scams alerted, then
  earlier median alert, then the simplest rule (fewer ticks, fewer words, lower alert score).

Usage: python scripts/tune_alerts.py select            # dev2 only; writes artifacts/results/alert_rule.json
       python scripts/tune_alerts.py report            # current rule vs chosen rule on every recorded split
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scamshield.api.session import LevelTracker  # noqa: E402
from scamshield.config import RESULTS_DIR  # noqa: E402
from scamshield.fusion.risk import load_config  # noqa: E402

OLD = dict(confirm_ticks=1, alert_score=60.0, instant_score=101.0, min_words=0)      # alert at the first tick >= 60
GRID = dict(confirm_ticks=[1, 2, 3, 4], alert_score=[60.0, 65.0, 70.0, 75.0, 80.0], instant_score=[85.0, 90.0, 101.0],
            min_words=[0, 15, 25, 35])


def first_alert(stream: dict, bounds: list[float], rule: dict) -> tuple[float, float] | None:
    """(audio time, compute seconds) of the first alert, replaying the recorded ticks; None if never."""
    tr = LevelTracker(bounds, **rule)
    ticks = stream["ticks"]
    for i, k in enumerate(ticks):
        _, alert = tr.update(k["score"], k["t"], k["fp"], words=k["words"], final=i == len(ticks) - 1)
        if alert:
            return k["t"], k["wall_ms"] / 1000
    return None


def evaluate(streams: list[dict], bounds: list[float], rule: dict) -> dict:
    scam = [s for s in streams if s["label"] == "scam"]
    legit = [s for s in streams if s["label"] == "legit"]
    sa = [first_alert(s, bounds, rule) for s in scam]
    la = [first_alert(s, bounds, rule) for s in legit]
    times = [a[0] for a in sa if a]
    lat = [a[0] + a[1] - s["key_end"] for s, a in zip(scam, sa) if a and s["key_end"] is not None]
    return {"n_scam": len(scam), "n_legit": len(legit),
            "scam_alerted": float(np.mean([a is not None for a in sa])),
            "legit_alerted": float(np.mean([a is not None for a in la])),
            "median_alert_t": float(np.median(times)) if times else None,
            "latency_p50": float(np.percentile(lat, 50)) if lat else None,
            "latency_p95": float(np.percentile(lat, 95)) if lat else None,
            "within_5s": float(np.mean([v <= 5 for v in lat])) if lat else None}


def load(split: str) -> list[dict]:
    return json.loads((RESULTS_DIR / f"live_traces_{split}.json").read_text(encoding="utf-8"))


def fmt(m: dict) -> str:
    return (f"scam alerted {m['scam_alerted'] * 100:5.1f}%  LEGIT alerted {m['legit_alerted'] * 100:5.1f}%  "
            f"median alert at {m['median_alert_t']:.1f} s  latency p50 {m['latency_p50']:.1f} / p95 {m['latency_p95']:.1f} s  "
            f"within 5 s {m['within_5s'] * 100:.0f}%")


def main() -> None:
    bounds = load_config()["level_bounds"]
    mode = sys.argv[1] if len(sys.argv) > 1 else "select"
    if mode == "select":
        dev = load("dev2")                                   # the only data used for the choice
        base = evaluate(dev, bounds, OLD)
        print(f"dev2 current rule : {fmt(base)}")
        ok = []
        for combo in itertools.product(*GRID.values()):
            rule = dict(zip(GRID.keys(), combo))
            m = evaluate(dev, bounds, rule)
            if (m["scam_alerted"] >= base["scam_alerted"] - 0.03 and m["median_alert_t"] is not None
                    and m["median_alert_t"] <= base["median_alert_t"] + 4.0):
                key = (m["legit_alerted"], -m["scam_alerted"], m["median_alert_t"], rule["confirm_ticks"], rule["min_words"], rule["alert_score"])
                ok.append((key, rule, m))
        ok.sort(key=lambda t: t[0])
        print(f"{len(ok)} of {len(list(itertools.product(*GRID.values())))} rules satisfy the constraints; best 5:")
        for _, rule, m in ok[:5]:
            print(f"  {rule}\n      {fmt(m)}")
        _, rule, m = ok[0]
        (RESULTS_DIR / "alert_rule.json").write_text(json.dumps({"rule": rule, "selected_on": "dev2", "old_rule": OLD,
                                                                  "dev2_old": base, "dev2_new": m}, indent=1), encoding="utf-8")
        print(f"CHOSEN: {rule}")
    else:
        rule = json.loads((RESULTS_DIR / "alert_rule.json").read_text(encoding="utf-8"))["rule"]
        out = {}
        for split in ["dev2", "test", "holdout", "test2"]:
            if not (RESULTS_DIR / f"live_traces_{split}.json").exists():
                continue
            s = load(split)
            out[split] = {"old": evaluate(s, bounds, OLD), "new": evaluate(s, bounds, rule)}
            print(f"{split:8s} old: {fmt(out[split]['old'])}\n{'':8s} new: {fmt(out[split]['new'])}")
        (RESULTS_DIR / "alert_rule_report.json").write_text(json.dumps({"rule": rule, "splits": out}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
