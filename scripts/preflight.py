"""Demo pre-flight: run every step of docs/DEMO.md against the running server and report PASS / FAIL.

Live steps stream audio over the WebSocket at real-time speed (exactly like the demo), so a full run takes a few minutes.
Usage:  python scripts/run_demo.py            (in one terminal)
        python scripts/preflight.py [--port 8000] [--skip-live]
Exit code 0 = every step behaved as the demo script says.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
results: list[tuple[bool, str, str]] = []


def check(ok: bool, step: str, detail: str = "") -> bool:
    results.append((bool(ok), step, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {step}" + (f"  ->  {detail}" if detail else ""), flush=True)
    return bool(ok)


def get(base: str, path: str, timeout: float = 30.0) -> bytes:
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return r.read()


def post_json(base: str, path: str, body: dict, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def analyze(base: str, wav: bytes) -> dict:
    boundary = uuid.uuid4().hex
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body = head + wav + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(base + "/api/analyze", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def stream_live(base: str, wav: bytes) -> dict:
    """Stream a clip over /ws/live in 100 ms frames at real-time speed; collect alerts and the final result."""
    from websockets.sync.client import connect

    x, sr = sf.read(io.BytesIO(wav), dtype="float32")
    assert sr == 16000, "samples are 16 kHz"
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    out = {"alerts": [], "final": None, "levels": []}
    with connect(base.replace("http", "ws") + "/ws/live", max_size=None, open_timeout=20) as ws:
        def receive() -> None:
            for raw in ws:
                m = json.loads(raw)
                if m["type"] == "alert":
                    out["alerts"].append((m["t_s"], m["level"]))
                elif m["type"] == "risk":
                    out["levels"].append(m["state"]["level"])
                elif m["type"] in ("final", "error"):
                    out["final"] = m
                    return

        rx = threading.Thread(target=receive, daemon=True)
        rx.start()
        t0 = time.time()
        for i in range(0, len(pcm), 3200):
            ws.send(pcm[i:i + 3200])
            time.sleep(max(0.0, t0 + (i // 3200 + 1) * 0.1 - time.time()))
        ws.send(json.dumps({"type": "stop"}))
        rx.join(timeout=90)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--skip-live", action="store_true")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    print("\n1. Server and models")
    try:
        h = json.loads(get(base, "/api/health", 5))
    except Exception as e:
        check(False, "server reachable", f"{type(e).__name__}: start it with  python scripts/run_demo.py --port {a.port}")
        return 1
    check(all(h["models_loaded"].values()), "all models loaded", str(h["models_loaded"]))
    samples = {s["id"] for s in json.loads(get(base, "/api/samples"))}
    need = {"scam_noisy_gsm", "scam_snr10", "scam_other_voice", "legit_bank_otp", "legit_otp_notice", "legit_delivery"}
    check(need <= samples, "demo sample calls present", f"{len(samples)} samples")

    print("\n2. Upload analysis (demo steps 2 and 3)")
    expect = {"scam_noisy_gsm": ("scam", True), "scam_snr10": ("scam", True), "scam_other_voice": ("flag", False),
              "legit_bank_otp": ("ok", False), "legit_otp_notice": ("ok", False), "legit_delivery": ("ok", False)}
    wavs, sessions = {}, {}
    for sid, (want, want_fp) in expect.items():
        wavs[sid] = get(base, f"/api/samples/{sid}")
        t = time.time()
        r = analyze(base, wavs[sid])
        lvl, dt = r["final"]["level"], time.time() - t
        fp = bool(r["fingerprint"]) and r["final"]["components"]["fingerprint"] > 0
        sessions[sid] = r["session_id"]
        good = {"scam": lvl == "scam", "flag": lvl in ("high", "scam"), "ok": lvl in ("safe", "suspicious")}[want] and fp == want_fp
        check(good, f"{sid}", f"{r['final']['score']:.0f} {lvl}, fingerprint={'hit' if fp else 'no'}, {dt:.1f} s")
        if sid == "legit_bank_otp":
            check(any(f["negated"] for f in r["red_flags"]), "bank alert: PIN/OTP shown as safe context")

    print("\n3. Voice assistant (demo step 5)")
    for q, test, label in [("Why do you think it's a scam?", lambda t: len(t) > 20, "explains why"),
                           ("What should I do?", lambda t: any(w in t.lower() for w in ("hang up", "1930", "official")), "gives safe steps"),
                           ("What are you?", lambda t: "scamshield" in t.lower(), "introduces itself"),
                           ("What's the weather today?", lambda t: len(t) < 250 and "1930" not in t, "stays in scope")]:
        t = time.time()
        r = post_json(base, "/api/agent/ask", {"session_id": sessions["scam_other_voice"], "question": q}, 40)
        text, dt = r["reply"]["text"], time.time() - t
        check(test(text), f"assistant {label} ({dt:.1f} s)", text[:110])

    print("\n4. Spoken warning audio")
    try:
        audio = get(base, "/api/tts/warn_digital_arrest", 30)
        check(len(audio) > 5000, "cached warning phrase plays", f"{len(audio) // 1024} KB")
    except Exception as e:
        check(False, "cached warning phrase plays", f"{type(e).__name__} (offline: the browser voice is used instead)")

    print("\n5. Speech Lab and Scam Drill")
    src = json.loads(get(base, "/api/lab/sources"))["sources"][0]["id"]
    for label, extra, want_hit in [("clean recording recognised", {}, True),
                                   ("phone line + noise still recognised", {"phone": "true", "snr_db": 5}, True),
                                   ("10% pitch shift fools the fingerprint", {"speed": 1.1}, False)]:
        form = urllib.parse.urlencode({"source": src, **extra}).encode()
        req = urllib.request.Request(base + "/api/lab/process", data=form, headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=60) as r:
            f = json.loads(r.read())["fingerprint"]
        check(f["hit"] == want_hit, f"lab: {label}", f"{f['aligned']} aligned (needs {f['threshold']})")
    game = post_json(base, "/api/drill/start", {"rounds": 3})
    t = time.time()
    ans = post_json(base, f"/api/drill/{game['game_id']}/0/answer", {"guess": "scam"}, 90)
    check(ans["truth"] in ("scam", "legit") and bool(ans["transcript"]), "drill: a round starts and is scored",
          f"truth {ans['truth']}, ScamShield {ans['system']['level']}, {time.time() - t:.1f} s")

    print("\n6. Voice commands")
    info = json.loads(get(base, "/api/words"))
    want = {"help__IN_Prabhat__+25.wav": "help", "report__IN_Prabhat__-25.wav": "report", "hello__IN_Prabhat__+25.wav": None}
    for name, expected in want.items():
        form = urllib.parse.urlencode({"profile": "sample", "sample": name}).encode()
        req = urllib.request.Request(base + "/api/words/recognise", data=form, headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read())["decision"]
        check(d["command"] == expected, f"sample word {name.split('__')[0]}", f"heard {d['command'] or 'no command'}")
    mine = info["profiles"]["mine"]
    if mine["ready"]:
        loo = json.loads(get(base, "/api/words/check?profile=mine"))
        check(loo["correct"] == loo["total"], "your own recordings are told apart", f"{loo['correct']} of {loo['total']}")
    else:
        print("  [NOTE] you have not recorded your own commands yet (Voice Commands tab)")

    if not a.skip_live:
        print("\n7. Live calls at real-time speed (demo step 4)")
        for sid, should_alert in [("scam_noisy_gsm", True), ("scam_other_voice", True), ("legit_bank_otp", False),
                                  ("legit_otp_notice", False), ("legit_delivery", False)]:
            o = stream_live(base, wavs[sid])
            alerted = bool(o["alerts"])
            first = f"first alert at {o['alerts'][0][0]:.0f} s" if alerted else "no alert"
            end = o["final"]["result"]["final"]["level"] if o["final"] and o["final"]["type"] == "final" else "NO FINAL RESULT"
            check(alerted == should_alert and end != "NO FINAL RESULT", f"live {sid}", f"{first}; end of call: {end}")

    bad = [r for r in results if not r[0]]
    print(f"\n{'ALL ' + str(len(results)) + ' CHECKS PASSED' if not bad else str(len(bad)) + ' OF ' + str(len(results)) + ' CHECKS FAILED'}")
    for _, step, detail in bad:
        print(f"  - {step}: {detail}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
