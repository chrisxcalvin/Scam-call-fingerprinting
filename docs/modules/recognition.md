# Module: voice commands by pattern matching (`recognition/`, `api/words.py`, `web/words.js`)

## The problem it solves
During a suspicious call the person is frightened and rushed. Typing is hard, and cloud speech recognition needs a connection and sends audio away. Five commands in the user's own voice (**why, help me, report, again, stop**) are recognised on the laptop and acted on.

This is classical **isolated-word recognition** (Rabiner & Juang): speaker-dependent, small vocabulary.

## Pipeline (what the screen shows, top to bottom)
| Stage | Method | Syllabus |
|---|---|---|
| Find the word | 2-state HMM (silence, speech), Gaussian on log energy + zero-crossing rate, "Viterbi training" | U3 speech detection, U4 Viterbi |
| Features | pre-emphasis → 25 ms frames / 10 ms hop → mel filter bank → log → DCT: 13 MFCC, + Δ, ΔΔ, mean/variance normalised | U2 filter bank, U3 dynamic features |
| Compare | Euclidean cepstral distance + dynamic time warping | U3 distortion measures, time alignment and normalisation |
| Decide | nearest command, accepted only if close enough and clearly closest | U5 command and control |
| Second opinion | codebook (LBG k-means, 32) + one left-to-right 5-state discrete HMM per command, Baum-Welch | U2 vector quantisation, U4 HMM |
| Vocal tract view | LPC order 18, Levinson-Durbin, envelope and formants | U2 linear predictive coding |

## Formulas to know
- **Delta:** `d_t = Σ_{n=1..2} n (c_{t+n} − c_{t−n}) / (2 Σ n²)`: the slope of each coefficient.
- **DTW (symmetric):** `D(i,j) = min(D(i−1,j−1) + 2d, D(i−1,j) + d, D(i,j−1) + d)`, `D(0,0) = 2d(0,0)`, distance `D(n−1,m−1)/(n+m)`. The diagonal counts twice, so every path has weight n+m and lengths are comparable. A band limits how far the path may wander.
- **Vector quantisation (LBG):** start with the mean, split each codeword `c(1 ± ε)`, run k-means, repeat until 32.
- **HMM, three problems:** evaluation = forward `α_t(j) = [Σ_i α_{t−1}(i) a_ij] b_j(o_t)`; decoding = Viterbi (max instead of sum, keep back-pointers); learning = Baum-Welch using `γ_t(i) = α β / P(O)` and `ξ_t(i,j)`.
- **Implementation issues:** everything in logarithms (underflow); left-to-right structure; emissions floored at 0.001 (little training data); initialised by cutting each take into equal parts.
- **LPC:** `s[n] ≈ −Σ a_k s[n−k]`; solve `Σ a_k r(|i−k|) = −r(i)` by Levinson-Durbin; reflection coefficients `|k_i| < 1` means a stable filter; formants are the angles of the roots of `A(z)`.
- **Rejection:** accept if `d_best ≤ 2.2 × (median distance between your own takes of the same command)` **and** the second command is ≥ 20% further away. Both numbers were chosen on three development voices.

## Measured (synthetic voices; `run_eval --words`, numbers in `summary.json`)
3 test voices never used for tuning; 120 command queries (unseen speaking rates; clean, 20 dB, 10 dB, phone band) and 84 other words.

| Forced choice among 5 commands | Accuracy |
|---|---|
| DTW, MFCC + Δ + ΔΔ | 100% |
| DTW, 13 static features only | 100% |
| Linear stretching instead of DTW | 90.8% |
| Codebook + HMM | 100% |

With rejection: 96.7% of commands accepted correctly, 0% wrong command, 1.2% of other words accepted (1 of 84).
Another speaker's recordings (30 queries): DTW 100%, HMM 83%.
Speech-detector boundary error (median, ms), before the 40 ms padding: HMM 7 / 17 / 35 / 7 and energy detector 15 / 5 / 15 / 10 for clean / 20 dB / 10 dB / phone.

## Say this honestly
- **These numbers are on text-to-speech words**: five clearly different words, steady voices. With a real person, room noise and a laptop microphone, expect lower accuracy. It has not been measured on real voices.
- Delta features made **no difference** on this easy data; time warping did (100% vs 90.8%).
- The HMM speech detector is **not better** than the energy detector in noise; it is there as a principled alternative and the final features add padding.
- It is built for **one enrolled speaker**. "Another speaker 100%" reflects how alike synthetic voices are; do not claim speaker independence.
- With only 3 takes per command, DTW is the right tool; an HMM needs more training data. That is why DTW makes the decision.
- DTW cost grows with (number of takes × length²): fine for 5 commands, not for large vocabularies (that is where HMMs and neural models take over).
