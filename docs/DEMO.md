# Demo runbook (about 6 minutes; drop the Scam Drill if you only have 5)

Follows `docs/09_VIVA_AND_DEMO.md`. Clips and timings are checked by `scripts/preflight.py`; numbers come from `artifacts/results/summary.json`.

## Before the session
- [ ] `python scripts/run_demo.py` on the demo laptop; status shows **Ready**. Open `http://localhost:8000` in **Edge or Chrome** (not an editor's preview pane: it blocks the microphone).
- [ ] In a second terminal: `python scripts/preflight.py` → every check passes (about 3 minutes; add `--skip-live` for a 30-second version).
- [ ] Home page: pick the microphone, press **Check it**, speak. It must say *Working*.
- [ ] Headphones on; volume tested in the room.
- [ ] **Voice Commands:** record all five commands (3 takes each) on the demo laptop, with the demo microphone, by the person who will speak. Press **Check the recordings**, then say each command once. Re-record any that fail.
- [ ] Network test: one assistant question answered. If the venue network is bad, restart with `--offline` (cached spoken warnings, template answers and browser speech still work; Whisper runs locally).
- [ ] Fallback video recorded (below) and on the desktop.

## Script
1. **(30 s) Problem + architecture.** `docs/architecture.svg`.
2. **(45 s) Replayed scam.** Untick *Stream as a live call*, pick **KYC/OTP over a GSM phone line**. Gauge jumps to SCAM; green match box on the spectrogram. **Under the hood**: offset-histogram spike ("hundreds of hashes agree on one time offset").
3. **(60 s) Speech Lab.** The courier robocall recording loads recognised (about 1300 aligned hashes, 25 needed). Press **Phone + loud noise**: still recognised. Press **Pitch shifted**: *You fooled the fingerprint*. Explain: a hash stores exact frequency bins, noise only adds peaks, a pitch shift moves every peak. Then **Judge this version with full ScamShield**: the words still give the scam away (the layers cover each other). Hover the plots to talk through VAD, pitch and MFCC.
4. **(75 s) Voice commands (syllabus units 2-4).** *Record all five commands three times before the session* and press **Check the recordings** (it must say they are told apart). In the demo: **Say a command** → "help me" → spoken guidance. Walk down the screen: HMM + Viterbi finds the word → MFCC + Δ → distances → DTW path → codebook + HMM → LPC formants. Then say an unrelated word ("hello"): *not accepted*. If the room is noisy, switch to **Sample voice** and use **Play and recognise**.
5. **(30 s) Genuine call that says OTP.** **Bank debit alert that mentions PIN/OTP** → safe; *PIN* / *OTP* are struck through as safe context.
6. **(60 s) Live.** Tick *Stream as a live call*, pick **Digital arrest, different voice** (not in the fingerprint library): alert at about 6 s, spoken warning. Then, if the room allows, **Start live call** and a teammate reads an **English** scam in their own words. Rehearse the exact wording first.
7. **(30 s) Assistant.** Hold the mic button: "Why do you think it's a scam?", "What should I do?". Optional: "What's the weather?" → stays in scope.
8. **(30 s, optional) Scam Drill.** Ask the examiner to judge one call. Prepare to say that ScamShield can be wrong, and that three calls are not a measurement.
9. **(30 s) Results + honesty.** **Evaluation** tab:
   - Test 2 (locked): 92% of scams caught on upload, 1.8% false alarms.
   - Holdout (hand-written rewordings): English 95 of 96 scam clips caught, Hinglish 22 of 64 (synthetic English voices reading Hinglish defeat Whisper).
   - Live: false alerts on genuine calls fell from 36% to 14% on test 2 (alert confirmation plus the ordinary-talk check), at the price of some later or missed warnings (97% → 89% of scam calls alerted). These changes came after the report and are not blind results.

## If someone asks why a woman says she is "Inspector Rakesh"
All calls are synthetic speech, and the dataset gave voices to scripts in rotation (every fingerprint-library recording uses one female voice). The fingerprint matches a recording, not a speaker. The demo's default clips and the drill now prefer matching voices (`api/casting.py`); the library clip for the digital-arrest script is unchanged and still selectable in the Speech Lab.

## If the examiner asks about the report
The submitted report gives live results **before** the later fixes (36% false alerts on test 2) and does not include Voice Commands or the small speech model. Say these came after submission. The report also says the signal processing was checked "on real recordings": that is wrong, the clips were synthetic speech; correct it if asked. Report numbers were measured with Whisper **base**; the app now transcribes with **small**.

## Recording the fallback video
Windows: `Win + Alt + R` (Xbox Game Bar) records the browser window with sound; run steps 2–6 once. Keep it under 3 minutes.

## If something fails during the demo
| Problem | Do this |
|---|---|
| Live mic shows *No sound* | switch microphone in the list next to the meter; check the mute key and Windows input volume |
| Microphone blocked | click the icon left of the address bar → allow → reload; or use **Stream as a live call** with a sample |
| Live mic still unreliable | **Record a clip** on the home page, or the sample stream |
| Assistant replies slowly or errors | it falls back automatically; or restart with `--offline` |
| Warning audio does not play | browser speech is used automatically; check the speaker toggle |
| A voice command is not accepted | say it the way you recorded it; or switch to **Sample voice** |
| Server crashed | `python scripts/run_demo.py` again (models reload in about 20 s) |
| Everything | play the fallback video |
