# 09 — Viva Prep & Demo Plan

## Concepts every member must be able to explain (with the formula)
**Common (all three):** why speech is processed in short frames (quasi-stationary ~20–30 ms); sampling & Nyquist (16 kHz → 8 kHz band; telephone band 300–3400 Hz); time vs frequency domain; the full pipeline order and why.

**A — preprocessing & fingerprint**
- Pre-emphasis `y[n] = x[n] − 0.97·x[n−1]` — boosts high frequencies, flattens spectral tilt.
- Framing/windowing: frame 32 ms, hop 16 ms, Hann window to reduce spectral leakage; STFT `X[k,m] = Σ x[n+mH]·w[n]·e^{−j2πkn/N}`; spectrogram = 20·log10|X|.
- VAD: short-time energy `E = Σ x²` and zero-crossing rate; speech = high energy, moderate ZCR; unvoiced fricatives = low energy, high ZCR; adaptive threshold from noise floor; hangover to avoid chopping.
- Fingerprint: why spectral **peaks** are robust to noise/codecs; anchor–target pairs → hash(f1,f2,Δt) makes matching time-shift invariant; **offset histogram** — true match produces a spike at constant Δ = t_db − t_query; why band-limiting to 300–3400 Hz; why speed change hurts (Δt and frequency shift); why different voices don't match (different peaks) → need Layer 2.
- Trade-offs: fan-out vs index size vs false matches; threshold from negatives.

**B — features, understanding, fusion**
- MFCC: frame → window → |FFT|² → mel filterbank (mel = 2595·log10(1+f/700)) → log → DCT → first 13 coeffs; why mel (perception), why log (loudness), why DCT (decorrelate).
- YIN: difference function `d(τ)=Σ(x[j]−x[j+τ])²`, cumulative mean normalised difference, threshold 0.1, parabolic interpolation; vs plain autocorrelation (fewer octave errors).
- STT (Whisper) at a high level: encoder-decoder transformer on log-mel input; WER definition `(S+D+I)/N`; why romanised Hinglish has high WER.
- **Wording model (what scores Layer 2):** TF-IDF of word 1–2-grams and character 3–5-grams, `tfidf = (1 + ln tf)·(ln((1+N)/(1+df)) + 1)`, vectors L2-normalised; logistic regression `d = w·x + b`; score = `clip((d − lo)/(hi − lo), 0, 1)` with `lo` = 95th percentile of genuine dev-2 calls and `hi` set from dev-2 scam calls. Why character n-grams (Hinglish spellings, speech-to-text errors). Trained on 612 LLM-written scripts (500 scam, 112 genuine).
- **Ordinary-talk check:** a second classifier (everyday talk vs call scripts). If it is confident (above the highest value any development scam call reached, plus 0.25) and there is no red-flag phrase or known recording, the wording score is ignored. Why it exists: the wording model had never seen casual speech and flagged self-introductions.
- Embeddings & cosine similarity `cos = a·b/(‖a‖‖b‖)`: used to show the **closest known script** as evidence (the first version used it as the score and missed reworded scams). Why the lexicon needs negation (genuine bank alerts say "OTP").
- Fusion noisy-OR `1 − Π(1 − w_i s_i)`; why fusion itself is not learned (little data, explainability); what the ablation shows.
- **Live alert confirmation:** high/scam only after a fingerprint hit, score ≥ 70 for 3 checks in a row, one score ≥ 85, or at the end of the call; chosen on dev 2. The trade-off: fewer false alerts, later warnings.
- Metrics: precision, recall, F1, ROC/AUC, FPR; why FPR on legit matters more than headline accuracy.

**C — system, agent, UI**
- Streaming architecture: PCM16, 16 kHz, 100 ms frames, rolling buffer, why windowed (latency vs context).
- Why push-to-talk (acoustic echo) and what barge-in would need (AEC + VAD on mic while TTS plays).
- Agent grounding: why constrain to Evidence (hallucination risk in safety-critical advice); latency budget; TTS caching.
- Privacy: no audio retention, consent, on-device future path.

**Pattern recognition (all three; see `docs/modules/recognition.md`)** — delta features, DTW recursion and why it is normalised, vector quantisation (LBG), the three HMM problems (forward, Viterbi, Baum-Welch), why logarithms and probability floors, LPC and Levinson-Durbin, formants.

## Syllabus questions on the Voice Commands screen
- *"Why DTW?"* Two sayings of a word differ in speed unevenly. DTW finds the cheapest frame-to-frame alignment; on our test words it gives 100% against 90.8% with uniform stretching.
- *"Why DTW for the decision and not the HMM?"* Only 3 takes per command. DTW needs no training; an HMM has many parameters to estimate.
- *"Where is vector quantisation?"* The HMM reads codebook symbols: each 39-number frame becomes the index of the nearest of 32 codewords.
- *"What is hidden in the HMM?"* The state (which part of the word we are in); we only observe the symbols.
- *"Difference between forward and Viterbi?"* Forward sums over all state paths (probability of the observations); Viterbi takes the best single path.
- *"What does LPC give you that MFCC does not?"* An explicit all-pole model of the vocal tract, so formants can be read from its poles. We use it for analysis, not for the decision.
- *"Is the whole system HMM based?"* No. Call transcription uses Whisper (a transformer). The HMM and DTW recogniser is the classical small-vocabulary part, written by us.

## Likely examiner questions (and the honest short answers)
1. *"Isn't this just API calls?"* — Core DSP (preprocess, VAD, STFT, peaks, hashing, MFCC, YIN) is ours; APIs only for STT/TTS/LLM, and we evaluate the pipeline separately from them.
2. *"Does it work on real calls?"* — Not yet shown. All evaluation audio is **synthetic speech** (neural text-to-speech) with phone-line effects; there are **no human recordings** in the dataset. The live microphone demo uses our own voices but is not measured. Real call interception isn't possible on iOS/stock Android; the deployment path is OS/carrier level.
3. *"Why would a different voice not match your fingerprint?"* — Fingerprint matches the exact acoustic content; different speaker = different spectral peaks. That's why Layer 2 exists.
4. *"What is your false positive rate?"* — Read from `summary.json`; mention legit calls that mention OTP and how negation handling helps; state the n.
5. *"How did you pick thresholds/weights?"* — Fingerprint threshold on dev, wording range and alert rule on dev 2, ordinary-talk threshold on dev scam calls. Weights and level bounds are documented defaults. Test 2 was run once for the report; later changes (alert confirmation, ordinary-talk check) were made after seeing results, so newer test numbers are not blind.
6. *"What are the limitations?"* — Synthetic data only; reworded Hinglish scams are often missed; speech-to-text (Whisper base) struggles with accents and Hinglish; a pitch shift of a few percent defeats the fingerprint (noise down to 5 dB and ±5% tempo do not); live mode still raises some false alerts; voice cues are shown but not scored.
9. *"Did you use AI tools to write this?"* — Answer truthfully and follow the course's rules on AI assistance. Be ready to explain every line of your own module.
7. *"What about privacy/ethics?"* — Consent, fictional data, no retention, agent doesn't accuse individuals.

## Demo script (5 minutes)
**Setup (before):** headphones on the "victim" laptop; server running; venue-safe fallback video ready; `Play sample` list verified.
1. (30 s) Problem + one-line solution. Show architecture slide.
2. (60 s) **Upload mode:** drop a noisy telephone-band scam clip → gauge jumps to SCAM, spectrogram overlay shows matched region, **offset-histogram spike** in Pipeline tab ("this spike is the fingerprint match"). Evidence cards explain why.
3. (45 s) **Legit clip:** genuine bank alert that says "OTP" → stays Safe/Suspicious; point out the negated flag ("do not share" recognised as safe context).
4. (90 s) **Live (or simulated live):** teammate reads a *new* scam in their own words (not in the library) → fingerprint silent, script layer + red flags raise risk → agent speaks the warning.
5. (45 s) **Ask the agent:** hold-to-talk "Why do you think it's a scam?" then "What should I do?" → grounded, short spoken answers.
6. (30 s) Results tab: real numbers incl. a failure case; ethics + limitations strip; deployment path.

**Fallbacks:** mic fails → Simulated live; network fails → cached warnings + `speechSynthesis`, local Whisper, agent LLM replaced by a canned grounded template (`AGENT_OFFLINE=1`); everything fails → recorded demo video.

## Rehearsal checklist
- [ ] Fresh-clone setup works from README on a clean machine.
- [ ] Demo clips chosen (1 scam clean, 1 scam noisy/GSM, 1 legit-with-OTP, 1 new-wording live script).
- [ ] Each member can explain their module's formulas without notes.
- [ ] `run_eval` numbers match what's in the slides/report.
- [ ] Headphones tested in the demo room; volume & mic level set.
