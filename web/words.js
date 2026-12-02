"use strict";
/* Voice Commands: enrol short commands, say one, and see each recognition stage. Uses app.js helpers and mic.js. */
const Words = (() => {
  const el = (id) => $("words-" + id);
  const TAKES = 3, RECORD_S = 2.4;
  const REPLIES = {
    report: "To report it, call the cyber crime helpline 1930, or visit cybercrime.gov.in.",
    help: "Hang up now. Do not share any OTP, PIN or card details. Call the official number on your card or the bank's website.",
    why: "Play, record or upload a call on the Call tab first, then ask me why.",
  };
  let info = null, profile = "mine", data = null, images = {}, shown = null, busy = false, lastReply = "";
  const spoken = (id) => (info.commands.find((c) => c.id === id) || {}).say || id;
  const say = (text, kind = "") => { const m = el("msg"); m.textContent = text; m.dataset.k = kind; };

  async function load(keepProfile) {
    try {
      const res = await fetch("/api/words"); if (!res.ok) throw new Error(); info = await res.json();
      if (!keepProfile) profile = info.profiles.mine.ready || !info.profiles.sample.ready ? "mine" : "sample";
      setup(); measured();
    } catch { say("The voice-command server is not available.", "bad"); }
  }
  function setup() {
    const p = info.profiles[profile], mine = profile === "mine";
    el("who").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.p === profile)));
    el("list").innerHTML = info.commands.map((c) => {
      const n = Math.min(p.counts[c.id] || 0, TAKES);
      return `<li><div><b>“${esc(c.say)}”</b><small>${esc(c.does)}</small></div><span class="takes" aria-label="${n} of ${TAKES} recordings">${"<i class='on'></i>".repeat(n)}${"<i></i>".repeat(TAKES - n)}</span>${mine ? `<button type="button" class="btn tonal sm" data-rec="${esc(c.id)}">Record</button>` : ""}</li>`;
    }).join("");
    el("mine-tools").hidden = !mine;
    el("sample-tools").hidden = mine;
    el("sample").innerHTML = info.samples.map((s) => `<option value="${esc(s.id)}">${esc(s.label)}</option>`).join("");
    el("mic").hidden = !mine; el("mic").disabled = !p.ready || busy;
    el("go-sample").hidden = mine; el("go-sample").disabled = !p.ready || busy;
    el("hint").textContent = mine
      ? (p.ready ? "Press the button, wait for “Speak now”, then say one command." : `Record each command at least ${info.min_takes} times first (3 is best). Takes are saved on this laptop as numbers, not audio.`)
      : (p.ready ? "A synthetic voice's recordings stand in for yours. Pick a word it has not enrolled." : "Sample words are missing: run scripts/gen_words.py.");
  }

  /* one short recording: resolves with the audio blob */
  async function listen(button) {
    if (!Mic.supported()) throw new Error("The microphone needs http://localhost in Edge or Chrome.");
    stopSpeaking(); const old = button.innerHTML;
    button.textContent = "Starting…";
    let rec;
    try { rec = await Mic.record({maxSeconds: RECORD_S, onLevel: (peak) => { el("meter").firstElementChild.style.width = barWidth(peak); }}); }
    catch (e) { button.innerHTML = old; throw new Error(Mic.explain(e)); }
    el("meter").hidden = false; button.textContent = "Speak now"; button.classList.add("recording");
    const out = await rec.done;
    el("meter").hidden = true; button.classList.remove("recording"); button.innerHTML = old;
    if (out.peak < SILENT_PEAK) throw new Error("The recording was silent. Choose another microphone on the Call tab and press “Check it”.");
    return out.blob;
  }
  async function post(url, fields) {
    const fd = new FormData(); for (const [k, v] of Object.entries(fields)) fd.append(k, v, ...(k === "file" ? ["word.webm"] : []));
    const res = await fetch(url, {method: "POST", body: fd}), j = await res.json();
    if (!res.ok) throw new Error(j.error ? j.error.message : `HTTP ${res.status}`);
    return j;
  }
  async function guarded(work) {                        // one microphone action at a time, errors in plain words
    if (busy) return; busy = true;
    el("list").querySelectorAll("button").forEach((b) => (b.disabled = true));
    try { await work(); }
    catch (e) { say(e instanceof TypeError ? "The server is not reachable." : e.message, "bad"); }
    finally { busy = false; setup(); }
  }
  const enrol = (command, button) => guarded(async () => {
    say(`Get ready to say “${spoken(command)}”…`);
    const blob = await listen(button);
    const j = await post("/api/words/enrol", {command, file: blob});
    info.profiles.mine = {counts: j.counts, ready: j.ready};
    say(`Saved “${spoken(command)}” (${Math.min(j.counts[command], TAKES)} of ${TAKES}, ${j.word_s.toFixed(1)} s of speech).`, "ok");
  });
  const speakCommand = () => guarded(async () => {
    say("Get ready…");
    const blob = await listen(el("mic"));
    say("Recognising…");
    show(await post("/api/words/recognise", {profile, file: blob}));
  });
  const trySample = () => guarded(async () => {
    const id = el("sample").value, audio = new Audio(`/api/words/sample/${encodeURIComponent(id)}`);
    stopSpeaking(); await audio.play().catch(() => {});
    await new Promise((done) => { audio.onended = done; setTimeout(done, 2500); });
    show(await post("/api/words/recognise", {profile: "sample", sample: id}));
    el("sample").dataset.last = id;
  });

  /* ---------- act on the command ---------- */
  async function act(command) {
    if (command === "stop") { stopSpeaking(); return "Stopped speaking."; }
    if (command === "again") { const text = lastReply || "There is nothing to repeat yet."; speak(text); return text; }
    let text = REPLIES[command];
    if ((command === "why" || command === "help") && current && current.session_id) {
      const question = command === "why" ? "Why do you think it's a scam?" : "What should I do?";
      try {
        const res = await fetch("/api/agent/ask", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({session_id: current.session_id, question})});
        const j = await res.json(); if (res.ok) text = j.reply.text;
      } catch {}                                        // offline: the fixed guidance still works
    }
    lastReply = text; speak(text); return text;
  }

  /* ---------- results ---------- */
  function show(d) {
    data = d; shown = d.decision.best; images = {};
    const ok = !!d.decision.command, card = el("result");
    card.dataset.state = ok ? "hit" : "none"; el("stages").hidden = false;
    el("r-tag").textContent = ok ? "Command recognised" : "Not accepted";
    el("r-title").textContent = ok ? `“${spoken(d.decision.command)}”` : "I didn't catch a command";
    const m = d.decision.margin;                        // how much further away the runner-up command is
    const far = m == null ? "" : m > 5 ? "; no other command comes close" : `; the next command is ${Math.round(m * 100)}% further away`;
    el("r-sub").textContent = `Nearest: “${spoken(d.decision.best)}” at distance ${d.decision.distance.toFixed(2)} (limit ${d.decision.threshold.toFixed(2)})${far}.`;
    el("r-reply").textContent = ok ? "…" : d.decision.reason;
    say(`Recognised in ${Object.values(d.timings_ms).reduce((a, b) => a + b, 0)} ms on this laptop.`, "ok");
    if (ok) act(d.decision.command).then((text) => { el("r-reply").textContent = text; });
    chips(); bars(); requestAnimationFrame(draw);
    card.scrollIntoView({behavior: "smooth", block: "nearest"});
  }
  function chips() {
    el("pick").innerHTML = data.distances.map((x) => `<button type="button" data-c="${esc(x.command)}" aria-pressed="${x.command === shown}">“${esc(spoken(x.command))}”</button>`).join("");
  }
  function bars() {
    const top = Math.max(data.decision.threshold, ...data.distances.map((x) => x.distance));
    barRows(el("dist"), data.distances.map((x) => [spoken(x.command), x.distance]), {max: top, tone: (v) => (v === data.decision.distance ? (data.decision.command ? "good" : "warn") : "")});
    const ll = data.hmm.loglik, lo = Math.min(...ll.map((x) => x.value)), hi = Math.max(...ll.map((x) => x.value));
    el("loglik").innerHTML = ll.map((x) => `<div class="bar"><span>${esc(spoken(x.command))}</span><span class="track"><span class="fill ${x.command === data.hmm.best ? "good" : ""}" style="width:${6 + 94 * (x.value - lo) / Math.max(1e-9, hi - lo)}%"></span></span><span>${x.value.toFixed(2)}</span></div>`).join("");
    el("hmm-note").textContent = `Highest likelihood: “${spoken(data.hmm.best)}” (${data.hmm.n_states} states, ${data.hmm.codebook} codewords). ${data.hmm.best === data.decision.best ? "Both recognisers agree." : "The two recognisers disagree."} The decision above uses DTW.`;
    el("formants").innerHTML = data.lpc.formants.map((f, i) => `<span class="stat">F${i + 1} ${f[0]} Hz</span>`).join("") || '<span class="muted small">No sharp resonance in this frame.</span>';
  }
  function matrix(b64, rows, cols, flip) {              // row-major bytes (rows x cols) -> image, row 0 at the bottom
    const bin = atob(b64); return specImage(cols, rows, (r, c) => (flip ? 255 - bin.charCodeAt(r * cols + c) : bin.charCodeAt(r * cols + c)));
  }
  function text(ctx, k, s, x, y, color) { ctx.font = `600 ${11 * k}px ${css("--font")}`; ctx.fillStyle = color; ctx.fillText(s, x, y); }
  function draw() {
    if (!data || $("tab-words").hidden) return;
    const d = data.duration_s, [a, b] = data.speech.hmm;
    drawWave(el("wave"), data.wave, (i) => i / Math.max(1, data.wave.length - 1) * d, 0, d, (t) => t >= a && t <= b);
    marks(el("wave"), d, a, b);
    let f = fit(el("feat"));
    if (f) {
      const {ctx, W, H, k} = f, [rows, cols] = data.features.shape;
      ctx.imageSmoothingEnabled = false; ctx.drawImage(images.feat || (images.feat = matrix(data.features.b64, rows, cols)), 0, 0, W, H);
      ctx.fillStyle = "rgba(255,255,255,.85)"; for (const r of [13, 26]) ctx.fillRect(0, H - r / rows * H - k, W, 2 * k);
      ["MFCC", "Δ", "ΔΔ"].forEach((s, i) => {
        const y = H - (i * 13 + 11) / rows * H; ctx.fillStyle = "rgba(0,0,0,.72)"; rrect(ctx, 4 * k, y - 8 * k, 44 * k, 18 * k, 5 * k);
        text(ctx, k, s, 9 * k, y + 5 * k, "#fff");
      });
    }
    const m = data.dtw[shown];
    f = fit(el("dtw"));
    if (f && m) {
      const {ctx, W, H, k} = f, [n, mm] = m.shape, bin = atob(m.b64);
      const img = specImage(n, mm, (j, i) => 255 - bin.charCodeAt(i * mm + j));       // bright = similar frames
      ctx.imageSmoothingEnabled = false; ctx.drawImage(img, 0, 0, W, H);
      ctx.strokeStyle = "#35f0c8"; ctx.lineWidth = 3 * k; ctx.lineJoin = "round"; ctx.beginPath();
      m.path.forEach(([i, j], s) => { const x = (i + 0.5) / n * W, y = H - (j + 0.5) / mm * H; s ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      el("dtw-note").textContent = `Your word (left to right) against take ${m.take} of “${spoken(shown)}” (bottom to top). Bright = similar frames; the line is the cheapest alignment.`;
    }
    f = fit(el("states"));
    if (f) {
      const {ctx, W, H, k} = f, sym = data.hmm.symbols, st = data.hmm.states, w = W / sym.length, colors = ["#4aa3ff", "#3ddc97", "#fbc02d", "#ff9f4a", "#ff6b6b", "#b57bff", "#35d0f0"];
      sym.forEach((s, i) => { const h = 4 * k + s / data.hmm.codebook * (H * 0.5); ctx.fillStyle = css("--wave"); ctx.fillRect(i * w, H * 0.55 - h, Math.max(1, w - k), h); });
      st.forEach((s, i) => { ctx.fillStyle = colors[s % colors.length]; ctx.fillRect(i * w, H * 0.66, w + 1, H * 0.34); });
      let from = 0; for (let i = 1; i <= st.length; i++) if (i === st.length || st[i] !== st[from]) { if ((i - from) * w > 22 * k) text(ctx, k, `S${st[from] + 1}`, (from + i) / 2 * w - 7 * k, H * 0.87, "#04130c"); from = i; }
    }
    f = fit(el("lpc"));
    if (f) {
      const {ctx, W, H, k} = f, s = data.lpc.spectrum_db, e = data.lpc.envelope_db, hi = Math.max(...s, ...e) + 4, lo = hi - 70;
      const line = (ys, color, width) => { ctx.strokeStyle = color; ctx.lineWidth = width * k; ctx.beginPath(); ys.forEach((v, i) => { const x = i / (ys.length - 1) * W, y = H - 18 * k - (Math.max(lo, v) - lo) / (hi - lo) * (H - 26 * k); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); };
      line(s, css("--faint"), 1); line(e, css("--high"), 2.4);
      ctx.setLineDash([4 * k, 4 * k]); ctx.strokeStyle = css("--line-2"); ctx.lineWidth = k;
      data.lpc.formants.forEach(([hz], i) => { const x = hz / 8000 * W; ctx.beginPath(); ctx.moveTo(x, 12 * k); ctx.lineTo(x, H - 18 * k); ctx.stroke(); text(ctx, k, `F${i + 1}`, x - 6 * k, 10 * k, css("--text")); });
      ctx.setLineDash([]);
      for (const hz of [0, 2000, 4000, 6000, 8000]) text(ctx, k, `${hz / 1000} kHz`, Math.min(W - 34 * k, hz / 8000 * W), H - 4 * k, css("--faint"));
    }
  }
  function marks(cv, d, a, b) {                         // HMM boundaries (lines) and energy detector (bar) on the waveform
    if (cv.width < 2) return;
    const ctx = cv.getContext("2d"), W = cv.width, H = cv.height, k = dpr();
    ctx.strokeStyle = css("--safe"); ctx.lineWidth = 2 * k;
    for (const t of [a, b]) { ctx.beginPath(); ctx.moveTo(t / d * W, 0); ctx.lineTo(t / d * W, H); ctx.stroke(); }
    ctx.fillStyle = css("--high"); for (const [s, e] of data.speech.energy_vad) ctx.fillRect(s / d * W, H - 4 * k, (e - s) / d * W, 4 * k);
  }

  function measured() {
    const w = info.evaluation;
    if (!w) { el("measured").innerHTML = '<h3>Measured accuracy</h3><p class="muted">Not measured yet: run <code>python -m scamshield.eval.run_eval --words</code>.</p>'; return; }
    const f = w.forced_choice, r = w.with_rejection, row = (a, b) => `<li><span>${a}</span><b>${b}</b></li>`;
    el("measured").innerHTML = `<h3>Measured accuracy</h3><p class="muted">${esc(w.n_command_queries)} command words and ${esc(w.n_other_queries)} other words from 3 synthetic voices never used for tuning, clean, noisy and phone-band. Expect lower with real voices.</p>
      <div class="two"><ul class="ls">${row("DTW, MFCC + deltas", pct(f.dtw))}${row("Same, without time warping", pct(f.no_time_warping))}${row("DTW, without delta features", pct(f.dtw_static_features_only))}${row("Codebook + HMM", pct(f.vq_hmm))}</ul>
      <ul class="ls">${row("Commands accepted correctly", pct(r.commands_correct))}${row("Wrong command carried out", pct(r.commands_wrong))}${row("Other words wrongly accepted", pct(r.other_words_accepted))}${row("Another speaker (DTW / HMM)", `${pct(w.different_speaker.dtw, 0)} / ${pct(w.different_speaker.hmm, 0)}`)}</ul></div>`;
  }

  /* ---------- wiring ---------- */
  el("who").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b || busy) return; profile = b.dataset.p; say(""); setup(); });
  el("list").addEventListener("click", (e) => { const b = e.target.closest("button[data-rec]"); if (b) enrol(b.dataset.rec, b); });
  el("mic").addEventListener("click", speakCommand);
  el("go-sample").addEventListener("click", trySample);
  el("pick").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; shown = b.dataset.c; chips(); draw(); });
  el("check").addEventListener("click", () => guarded(async () => {
    say("Testing every recording against the others…");
    const res = await fetch(`/api/words/check?profile=${profile}`), j = await res.json();
    if (!res.ok) throw new Error(j.error.message);
    if (j.correct === j.total) say(`All ${j.total} recordings are told apart correctly.`, "ok");
    else say(`${j.correct} of ${j.total} correct. Re-record: ${[...new Set(j.confusions.map((c) => `“${spoken(c.command)}”`))].join(", ")}.`, "bad");
  }));
  let armed = null;                                     // delete needs a second click
  el("clear").addEventListener("click", () => {
    if (!armed) { el("clear").textContent = "Click again to delete"; armed = setTimeout(() => { armed = null; el("clear").textContent = "Delete my recordings"; }, 4000); return; }
    clearTimeout(armed); armed = null; el("clear").textContent = "Delete my recordings";
    guarded(async () => { const res = await fetch("/api/words/clear", {method: "POST"}); info.profiles.mine = await res.json(); say("Your recordings were deleted."); });
  });
  window.addEventListener("resize", () => setTimeout(draw, 150));
  $("theme").addEventListener("click", () => requestAnimationFrame(draw));

  return {show() { load(!!info); requestAnimationFrame(draw); }, hide() {}};
})();
