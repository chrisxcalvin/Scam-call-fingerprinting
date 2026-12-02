"use strict";
/* Speech Lab: pick or record audio, damage it with sliders, and see every analysis stage the server computed.
   Uses helpers from app.js (drawWave, specImage, drawOffsetHist, fit, ...) and Mic from mic.js. */
const Lab = (() => {
  const el = (id) => $("lab-" + id);
  const PRESETS = [["Clean", {}], ["Phone call", {phone: true, noise: 21}], ["Noisy room", {noise: 36}],
    ["Phone + loud noise", {phone: true, noise: 41}], ["Faster talker", {tempo: 110}], ["Pitch shifted", {speed: 110}],
    ["Wreck it", {phone: true, noise: 46, clip: 80}]];
  const DEFAULTS = {phone: false, noise: 0, speed: 100, tempo: 100, clip: 0};
  let sources = [], own = null, data = null, images = null, blob = null, url = null;
  let loaded = false, busy = false, again = false, timer = null, recording = null, frame = null, tries = [];

  const snr = () => (+el("noise").value === 0 ? null : 41 - +el("noise").value);       // slider right = more noise
  function labels() {
    const set = (id, text) => { $("o-lab-" + id).textContent = text; };
    set("start", `${(+el("start").value).toFixed(1)} s`); set("length", `${(+el("length").value).toFixed(1)} s`);
    set("noise", snr() == null ? "off" : `${snr()} dB SNR`);
    set("speed", `${el("speed").value}%`); set("tempo", `${el("tempo").value}%`); set("clip", +el("clip").value ? `${el("clip").value}%` : "off");
  }
  function damageText() {
    const p = [];
    if (el("phone").checked) p.push("phone");
    if (snr() != null) p.push(`noise ${snr()} dB`);
    if (+el("speed").value !== 100) p.push(`speed ${el("speed").value}%`);
    if (+el("tempo").value !== 100) p.push(`tempo ${el("tempo").value}%`);
    if (+el("clip").value) p.push(`clip ${el("clip").value}%`);
    return p.join(", ") || "none";
  }
  const title = () => (el("source").value === "own" ? "my recording" : (sources.find((s) => s.id === el("source").value) || {}).title || "recording");

  async function load() {
    try {
      const res = await fetch("/api/lab/sources"), j = await res.json();
      if (!res.ok) throw new Error(j.error.message);
      sources = j.sources; loaded = true;
      el("tempo").disabled = !j.tempo_available;
      fillSources(); run();
    } catch (e) { setVerdictCard("idle", "Fingerprint", "The lab is not available", e instanceof TypeError ? "The server is not reachable." : e.message, "–"); }
  }
  function fillSources(select) {
    const group = (label, list) => (list.length ? `<optgroup label="${label}">${list.map((s) => `<option value="${esc(s.id)}">${esc(cap(s.title))}</option>`).join("")}</optgroup>` : "");
    el("source").innerHTML = (own ? `<optgroup label="Yours"><option value="own">${esc(own.name)}</option></optgroup>` : "")
      + group("Known scam recordings (in the fingerprint library)", sources.filter((s) => s.kind === "library"))
      + group("Example calls", sources.filter((s) => s.kind === "sample"));
    if (select) el("source").value = select;
  }

  const schedule = (ms = 250) => { clearTimeout(timer); timer = setTimeout(run, ms); };
  async function run() {
    if (!loaded) return;
    if (busy) { again = true; return; }
    busy = true; el("verdict").classList.add("working");
    const damageNow = damageText(), source = el("source").value, fd = new FormData();
    if (source === "own") fd.append("file", own.blob, own.name); else fd.append("source", source);
    fd.append("start_s", el("start").value); fd.append("length_s", el("length").value); fd.append("phone", el("phone").checked);
    if (snr() != null) fd.append("snr_db", snr());
    fd.append("speed", +el("speed").value / 100); fd.append("tempo", +el("tempo").value / 100); fd.append("clipping", +el("clip").value / 100);
    try {
      const res = await fetch("/api/lab/process", {method: "POST", body: fd}), j = await res.json();
      if (!res.ok) throw new Error(j.error ? j.error.message : `HTTP ${res.status}`);
      data = j; images = decode(j);
      el("start").max = Math.max(0, Math.floor((j.source_duration_s - 1) * 2) / 2); el("start").value = j.start_s; labels();
      const bytes = Uint8Array.from(atob(j.audio_b64), (c) => c.charCodeAt(0));
      blob = new Blob([bytes], {type: "audio/wav"});
      if (url) URL.revokeObjectURL(url);
      url = URL.createObjectURL(blob); el("audio").src = url; el("judge").disabled = false;
      verdict(j, title()); log(damageNow, j); draw();
    } catch (e) {
      setVerdictCard("idle", "Fingerprint", "Could not analyse this", e instanceof TypeError ? "The server is not reachable." : e.message, "–");
    } finally {
      busy = false; el("verdict").classList.remove("working");
      if (again) { again = false; run(); }
    }
  }
  function decode(j) {                                  // base64 matrices -> small offscreen images, once per result
    const matrix = (b64, [rows, cols]) => { const bin = atob(b64); return specImage(cols, rows, (r, c) => bin.charCodeAt(r * cols + c)); };
    return {spec: matrix(j.spec_b64, j.spec_shape), mfcc: matrix(j.mfcc_b64, j.mfcc_shape)};
  }

  function setVerdictCard(state, tag, head, sub, num) {
    el("verdict").dataset.state = state; el("v-tag").textContent = tag; el("v-title").textContent = head; el("v-sub").textContent = sub; el("v-num").textContent = num;
  }
  const clipName = (id) => (sources.find((s) => s.clip_id === id) || {}).title || id;
  function verdict(j, name) {
    const f = j.fingerprint, counts = `${f.aligned.toLocaleString()} of ${f.query_hashes.toLocaleString()} hashes agree on one time offset; a match needs ${f.threshold}.`;
    if (f.hit && f.expected_clip_id && !f.correct_clip) setVerdictCard("warn", "Fingerprint", "Matched the wrong recording", `${counts} Matched: ${clipName(f.clip_id)}.`, f.aligned);
    else if (f.hit) setVerdictCard("hit", "Fingerprint", f.expected_clip_id ? "Still recognised" : "Known scam recording", `${counts} Matched: ${clipName(f.clip_id)}.`, f.aligned);
    else if (f.expected_clip_id) setVerdictCard("fooled", "Fingerprint", "You fooled the fingerprint", `${counts} Try “Judge this version” to see whether the words still give it away.`, f.aligned);
    else setVerdictCard("none", "Fingerprint", "Not a known recording", `${counts} That is expected for audio the library has never heard.`, f.aligned);
    el("v-need").textContent = `aligned · needs ${f.threshold}`;
    const top = Math.max(f.threshold * 12, f.aligned * 1.1), pos = (v) => `${Math.min(100, Math.log10(1 + v) / Math.log10(1 + top) * 100)}%`;   // log scale
    el("thr-fill").style.width = pos(f.aligned); el("thr-mark").style.left = pos(f.threshold);
    const s = j.stats, total = Object.values(j.timings_ms).reduce((a, b) => a + b, 0);
    el("stats").innerHTML = [`${s.n_peaks} peaks`, `${Math.round(s.speech_ratio * 100)}% speech`, s.pitch_median_hz ? `median pitch ${Math.round(s.pitch_median_hz)} Hz` : "no voiced frames", `computed in ${Math.round(total)} ms`].map((t) => `<span class="stat">${esc(t)}</span>`).join("");
    el("source").title = name;
  }
  function log(damage, j) {
    const f = j.fingerprint, result = f.hit ? (f.expected_clip_id && !f.correct_clip ? ["wrong match", "warn"] : ["recognised", "ok"]) : f.expected_clip_id ? ["lost", "bad"] : ["unknown", ""];
    const key = `${el("source").value}|${damage}|${el("start").value}|${el("length").value}`;
    tries = [{key, damage: `${damage} · ${(+el("length").value).toFixed(0)} s`, aligned: f.aligned, result}, ...tries.filter((t) => t.key !== key)].slice(0, 7);
    el("log").innerHTML = tries.map((t) => `<tr><td>${esc(t.damage)}</td><td>${t.aligned}</td><td><span class="res ${t.result[1]}">${t.result[0]}</span></td></tr>`).join("");
  }

  /* ---------- plots (all share one time axis: x = t / duration) ---------- */
  function line(f, ys, lo, hi, color) {                 // gaps where the value is null
    const {ctx, W, H, k} = f; ctx.strokeStyle = color; ctx.lineWidth = 1.6 * k; ctx.beginPath(); let pen = false;
    ys.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      const x = (i + 0.5) * data.tracks.hop_s / data.duration_s * W, y = H - 4 * k - (v - lo) / Math.max(1e-9, hi - lo) * (H - 8 * k);
      pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true;
    });
    ctx.stroke();
  }
  function draw() {
    if (!data || $("tab-lab").hidden) return;
    const d = data.duration_s;
    drawWave(el("wave"), data.waveform, (i) => i / Math.max(1, data.waveform.length - 1) * d, 0, d, (t) => data.vad.some(([a, b]) => t >= a && t <= b));
    let f = fit(el("spec"));
    if (f) {
      const {ctx, W, H, k} = f, [F, T] = data.spec_shape, w = Math.min(W, T * data.spec_col_s / d * W);
      ctx.fillStyle = "#000004"; ctx.fillRect(0, 0, W, H); ctx.imageSmoothingEnabled = true; ctx.drawImage(images.spec, 0, 0, w, H);
      ctx.fillStyle = "rgba(120,200,255,.95)"; for (const [t, bin] of data.peaks) ctx.fillRect(t / d * W - 1.2 * k, H - bin / F * H - 1.2 * k, 2.6 * k, 2.6 * k);
      ctx.setLineDash([5 * k, 5 * k]); ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = k;
      for (const hz of [300, 3400]) { const y = H - hz / 8000 * H; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
      ctx.setLineDash([]);
      const fp = data.fingerprint;
      if (fp.hit && fp.span_s) { const a = fp.span_s[0] / d * W, b = fp.span_s[1] / d * W; ctx.strokeStyle = css("--safe"); ctx.lineWidth = 2.5 * k; ctx.strokeRect(a, 2 * k, Math.max(6 * k, b - a), H - 4 * k); }
    }
    f = fit(el("pitch"));
    if (f) {
      const {ctx, W, H, k} = f, Y = (hz) => H - 4 * k - (hz - 60) / 340 * (H - 8 * k);
      ctx.font = `${10 * k}px ${css("--font")}`; ctx.fillStyle = css("--faint"); ctx.strokeStyle = css("--line"); ctx.lineWidth = k;
      for (const hz of [100, 200, 300]) { ctx.beginPath(); ctx.moveTo(0, Y(hz)); ctx.lineTo(W, Y(hz)); ctx.stroke(); ctx.fillText(`${hz} Hz`, 4 * k, Y(hz) - 3 * k); }
      ctx.fillStyle = css("--wave");
      data.tracks.f0_hz.forEach((v, i) => { if (v != null) { ctx.beginPath(); ctx.arc((i + 0.5) * data.tracks.hop_s / d * W, Y(v), 1.8 * k, 0, 7); ctx.fill(); } });
    }
    f = fit(el("energy"));
    if (f) {
      const e = data.tracks.energy_db, z = data.tracks.zcr, hi = Math.max(...e);
      line(f, e.map((v) => Math.max(v, hi - 60)), hi - 60, hi, css("--wave"));
      line(f, z, 0, Math.max(0.05, ...z), css("--high"));
    }
    f = fit(el("mfcc"));
    if (f) { f.ctx.imageSmoothingEnabled = false; f.ctx.drawImage(images.mfcc, 0, 0, Math.min(f.W, data.mfcc_shape[1] * data.tracks.hop_s / d * f.W), f.H); }
    drawHist();
  }
  function drawHist() {
    const fp = data.fingerprint;
    if (fp.offset_hist.length) drawOffsetHist(el("offset"), fp.offset_hist, fp.offset_hist_meta);
    else { const f = fit(el("offset")); if (f) { f.ctx.fillStyle = css("--faint"); f.ctx.font = `${13 * f.k}px ${css("--font")}`; f.ctx.textAlign = "center"; f.ctx.fillText("No hashes shared with any known recording", f.W / 2, f.H / 2); } }
  }

  /* ---------- cursor: follows playback, or the pointer ---------- */
  function cursor(t, hover) {
    if (!data) return;
    const plots = el("plots"), cv = el("wave"), c = el("cursor");
    c.hidden = false; c.style.left = `${cv.offsetLeft + Math.min(1, t / data.duration_s) * cv.offsetWidth}px`; c.classList.toggle("hover", !!hover);
    const i = Math.min(data.tracks.energy_db.length - 1, Math.max(0, Math.floor(t / data.tracks.hop_s))), f0 = data.tracks.f0_hz[i];
    el("readout").textContent = `t = ${t.toFixed(2)} s · pitch ${f0 == null ? "unvoiced" : Math.round(f0) + " Hz"} · energy ${data.tracks.energy_db[i]} dB · ZCR ${data.tracks.zcr[i]}${data.vad.some(([a, b]) => t >= a && t <= b) ? " · speech" : " · pause"}`;
    plots.dataset.t = t;
  }
  function follow() { const a = el("audio"); if (!a.paused) { cursor(a.currentTime); frame = requestAnimationFrame(follow); } }
  const timeAt = (e) => { const r = el("wave").getBoundingClientRect(); return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * data.duration_s; };

  /* ---------- your own audio ---------- */
  function useOwn(blob_, name) { own = {blob: blob_, name}; fillSources("own"); el("start").value = 0; el("length").value = 15; labels(); schedule(0); }
  async function toggleRecord() {
    if (recording) { recording.stop(); return; }
    if (!Mic.supported()) return setVerdictCard("idle", "Microphone", "No microphone here", "Open the app on http://localhost in Chrome or Edge.", "–");
    try {
      recording = await Mic.record({maxSeconds: 15, onLevel: (p, s) => { el("meter").firstElementChild.style.width = barWidth(p); el("record-label").textContent = `Stop (${Math.ceil(15 - s)} s left)`; }});
    } catch (err) { return setVerdictCard("idle", "Microphone", "Could not record", Mic.explain(err), "–"); }
    el("record").classList.add("recording"); el("meter").hidden = false; el("audio").pause();
    const out = await recording.done;
    recording = null; el("record").classList.remove("recording"); el("meter").hidden = true; el("record-label").textContent = "Record my voice";
    if (out.peak < SILENT_PEAK) return setVerdictCard("idle", "Microphone", "That recording is silent", "Choose another microphone on the Call tab and press “Check it”.", "–");
    if (out.seconds < 1.2) return setVerdictCard("idle", "Microphone", "Too short", "Record at least two seconds of speech.", "–");
    useOwn(out.blob, "My recording.webm");
  }

  /* ---------- wiring ---------- */
  el("presets").innerHTML = PRESETS.map(([n], i) => `<button type="button" data-i="${i}">${n}</button>`).join("");
  el("presets").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const v = {...DEFAULTS, ...PRESETS[+b.dataset.i][1]};
    el("phone").checked = v.phone; for (const k of ["noise", "speed", "clip"]) el(k).value = v[k];
    if (!el("tempo").disabled) el("tempo").value = v.tempo;
    labels(); schedule(0);
  });
  for (const k of ["start", "length", "noise", "speed", "tempo", "clip"]) el(k).addEventListener("input", () => { labels(); schedule(); });
  el("phone").addEventListener("change", () => schedule(0));
  el("source").addEventListener("change", () => { el("start").value = 0; labels(); schedule(0); });
  el("record").addEventListener("click", toggleRecord);
  el("upload").addEventListener("click", () => el("file").click());
  el("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) useOwn(f, f.name); e.target.value = ""; });
  el("judge").addEventListener("click", () => { if (!blob) return; el("audio").pause(); const name = `Lab: ${title()} (${damageText()}).wav`; switchTab("console"); analyze(new File([blob], name, {type: "audio/wav"}), name); window.scrollTo({top: 0}); });
  el("audio").addEventListener("play", () => { cancelAnimationFrame(frame); follow(); });
  el("audio").addEventListener("seeked", () => cursor(el("audio").currentTime));
  el("plots").addEventListener("pointermove", (e) => { if (data && el("audio").paused) cursor(timeAt(e), true); });
  el("plots").addEventListener("pointerleave", () => { if (el("audio").paused) { el("cursor").hidden = true; el("readout").textContent = "Hover to inspect · click to play from there"; } });
  el("plots").addEventListener("click", (e) => { if (!data || e.target.tagName !== "CANVAS") return; const a = el("audio"); a.currentTime = timeAt(e); a.play().catch(() => {}); });
  window.addEventListener("resize", () => setTimeout(draw, 150));
  $("theme").addEventListener("click", () => requestAnimationFrame(draw));
  labels();

  return {
    show() { if (!loaded) load(); else requestAnimationFrame(draw); },
    hide() { el("audio").pause(); if (recording) recording.stop(); },
  };
})();
