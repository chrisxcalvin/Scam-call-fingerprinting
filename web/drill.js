"use strict";
/* Scam Drill: listen, decide, then compare with the truth and with ScamShield. Uses helpers from app.js. */
const Drill = (() => {
  const el = (id) => $("drill-" + id);
  const BEST = "ss-drill-best";
  const audio = el("audio");
  let game = null, rounds = 5, audioCtx = null, analyser = null, frame = null;

  const best = () => { try { return JSON.parse(localStorage.getItem(BEST) || "null"); } catch { return null; } };
  function showBest() { const b = best(); el("best").textContent = b ? `Your best so far: ${b.you} of ${b.n} correct.` : ""; }

  async function start() {
    el("go").disabled = true; el("error").textContent = "";
    try {
      const res = await fetch("/api/drill/start", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({rounds, hinglish: el("hinglish").checked})}), j = await res.json();
      if (!res.ok) throw new Error(j.error ? j.error.message : `HTTP ${res.status}`);
      game = {id: j.game_id, rounds: j.rounds.map((r) => ({duration: r.duration_s, result: null})), n: 0};
      $("drill-start").hidden = true; $("drill-end").hidden = true; $("drill-game").hidden = false;
      openRound(0);
    } catch (e) { el("error").textContent = e instanceof TypeError ? "The server is not reachable." : e.message; }
    finally { el("go").disabled = false; }
  }
  function progress() {
    el("dots").innerHTML = game.rounds.map((r, i) => {
      const k = r.result ? (r.result.correct ? "ok" : "bad") : i === game.n ? "now" : "";
      return `<li class="${k}" aria-label="Call ${i + 1}${r.result ? (r.result.correct ? " correct" : " wrong") : ""}">${i + 1}</li>`;
    }).join("");
    const done = game.rounds.filter((r) => r.result);
    el("you").textContent = done.filter((r) => r.result.correct).length;
    el("sys").textContent = done.filter((r) => r.result.system.correct).length;
  }
  function openRound(n) {
    game.n = n; progress();
    el("reveal").hidden = true; el("title").textContent = `Call ${n + 1} of ${game.rounds.length}: scam or genuine?`;
    el("choice").querySelectorAll("button").forEach((b) => { b.disabled = false; b.classList.remove("picked"); });
    el("bar").style.width = "0"; el("time").textContent = `0:00 / ${fmtT(game.rounds[n].duration)}`;
    audio.src = `/api/drill/${game.id}/${n}/audio`; icon(false); drawBars(null);
    play();
  }
  function icon(playing) { el("play-icon").setAttribute("href", playing ? "#i-pause" : "#i-play"); el("play").setAttribute("aria-label", playing ? "Pause call" : "Play call"); el("play").classList.toggle("playing", playing); }
  function wake() {                                     // call from a click; the bars show the call's real spectrum
    if (!audioCtx) {
      audioCtx = new AudioContext(); analyser = audioCtx.createAnalyser(); analyser.fftSize = 128; analyser.smoothingTimeConstant = 0.75;
      audioCtx.createMediaElementSource(audio).connect(analyser); analyser.connect(audioCtx.destination);
    }
    audioCtx.resume().catch(() => {});
  }
  function play() { wake(); audio.play().catch(() => icon(false)); }
  function drawBars(values) {
    const f = fit(el("wave")); if (!f) return;
    const {ctx, W, H, k} = f, n = 40, step = W / n;
    ctx.fillStyle = css("--wave");
    for (let i = 0; i < n; i++) {
      const j = i < n / 2 ? n / 2 - 1 - i : i - n / 2, v = values ? values[j + 1] / 255 : 0;   // mirrored around the centre
      const h = Math.max(3 * k, v * H * 0.95); ctx.globalAlpha = 0.35 + 0.65 * v; rrect(ctx, i * step + step * 0.2, (H - h) / 2, step * 0.6, h, step * 0.3);
    }
    ctx.globalAlpha = 1;
  }
  function animate() {
    if (audio.paused || !analyser) return;
    const v = new Uint8Array(analyser.frequencyBinCount); analyser.getByteFrequencyData(v); drawBars(v);
    frame = requestAnimationFrame(animate);
  }

  async function answer(guess) {
    const round = game && game.rounds[game.n];
    if (!round || round.result || round.pending) return;
    round.pending = true; const id = game.id, n = game.n;
    el("choice").querySelectorAll("button").forEach((b) => { b.disabled = true; b.classList.toggle("picked", b.dataset.guess === guess); });
    el("title").textContent = "Checking with ScamShield…";
    try {
      const listened = audio.currentTime;
      const res = await fetch(`/api/drill/${id}/${n}/answer`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({guess})}), j = await res.json();
      if (!res.ok) throw new Error(j.error ? j.error.message : `HTTP ${res.status}`);
      if (!game || game.id !== id) return;
      round.result = j; round.guess = guess; round.listened = listened; progress(); reveal(j, listened);
    } catch (e) {
      el("title").textContent = e instanceof TypeError ? "The server is not reachable." : e.message;
      el("choice").querySelectorAll("button").forEach((b) => (b.disabled = false));
    } finally { round.pending = false; }
  }
  function reveal(r, listened) {
    audio.pause();
    el("title").textContent = `Call ${game.n + 1} of ${game.rounds.length}`;
    const isScam = r.truth === "scam", kind = TYPE[r.scam_type] || "scam", s = r.system;
    $("reveal-head").className = `reveal-head ${r.correct ? "ok" : "bad"}`;
    $("reveal-title").textContent = r.correct ? "Correct!" : "Not this time";
    $("reveal-sub").textContent = `${isScam ? `It was a ${kind}.` : "It was a genuine call."} You decided after ${listened.toFixed(0)} s of listening.`;
    $("reveal-system").innerHTML = `<span class="verdict-chip" data-level="${esc(s.level)}">${esc(LV[s.level].label)} · ${Math.round(s.score)}/100</span> ${s.correct ? "ScamShield got it right." : isScam ? "ScamShield <b>missed</b> this one." : "ScamShield raised a <b>false alarm</b> here."}`;
    $("reveal-reasons").innerHTML = (s.reasons || []).map((x) => `<li>${esc(nice(x))}</li>`).join("");
    $("reveal-reasons").dataset.level = s.level;
    $("reveal-tip").textContent = r.tip;
    $("reveal-transcript").innerHTML = segmentsHTML(r.transcript) || '<p class="empty">No speech recognised.</p>';
    el("next").textContent = game.n + 1 < game.rounds.length ? "Next call" : "See your score";
    el("reveal").hidden = false; el("reveal").classList.remove("pop"); void el("reveal").offsetWidth; el("reveal").classList.add("pop");
    if (r.correct) burst();
    el("reveal").scrollIntoView({behavior: "smooth", block: "nearest"});
  }
  function burst() {                                    // a short celebration around the headline
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const host = $("reveal-head"), colors = ["--safe", "--primary", "--suspicious", "--high"];
    for (let i = 0; i < 28; i++) {
      const p = document.createElement("i"), a = Math.random() * Math.PI * 2, d = 50 + Math.random() * 130;
      p.className = "confetti"; p.style.background = `var(${colors[i % 4]})`;
      p.style.setProperty("--dx", `${Math.cos(a) * d}px`); p.style.setProperty("--dy", `${Math.sin(a) * d * 0.6}px`);
      host.appendChild(p); setTimeout(() => p.remove(), 900);
    }
  }
  function next() {
    if (game.n + 1 < game.rounds.length) { openRound(game.n + 1); $("tab-drill").scrollIntoView({behavior: "smooth"}); return; }
    const n = game.rounds.length, you = game.rounds.filter((r) => r.result.correct).length, sys = game.rounds.filter((r) => r.result.system.correct).length;
    const b = best(); if (!b || you / n > b.you / b.n || (you / n === b.you / b.n && n > b.n)) localStorage.setItem(BEST, JSON.stringify({you, n}));
    const headline = you > sys ? "You beat ScamShield!" : you === sys ? "A draw with ScamShield" : "ScamShield wins this round";
    $("drill-end").innerHTML = `<span class="module-ic big"><svg class="ic" aria-hidden="true"><use href="#i-target"/></svg></span><h2>${headline}</h2>
      <div class="final"><div><b>${you}<small>/${n}</small></b><span>You</span></div><div><b>${sys}<small>/${n}</small></b><span>ScamShield</span></div></div>
      <div class="table-wrap"><table class="log"><thead><tr><th>Call</th><th>Truth</th><th>You said</th><th>ScamShield</th></tr></thead><tbody>${game.rounds.map((r, i) =>
        `<tr><td>${i + 1}</td><td>${r.result.truth === "scam" ? esc(TYPE[r.result.scam_type] || "scam") : "genuine"}</td><td><span class="res ${r.result.correct ? "ok" : "bad"}">${r.guess === "scam" ? "scam" : "genuine"}</span></td><td><span class="res ${r.result.system.correct ? "ok" : "bad"}">${r.result.system.flagged ? "flagged" : "not flagged"}</span></td></tr>`).join("")}</tbody></table></div>
      <p class="muted small">A few calls are too small a sample to judge the system: see the Evaluation tab for measured numbers.</p>
      <button type="button" class="btn primary lg" id="drill-again">Play again</button>`;
    $("drill-game").hidden = true; $("drill-end").hidden = false;
    $("drill-again").addEventListener("click", () => { $("drill-end").hidden = true; $("drill-start").hidden = false; showBest(); });
  }

  el("rounds").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; rounds = +b.dataset.n; el("rounds").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); });
  el("go").addEventListener("click", () => { wake(); start(); });
  el("play").addEventListener("click", () => (audio.paused ? play() : audio.pause()));
  el("choice").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) answer(b.dataset.guess); });
  el("next").addEventListener("click", next);
  el("open").addEventListener("click", async () => {
    const n = game.n, blob = await (await fetch(`/api/drill/${game.id}/${n}/audio`)).blob(), name = `Drill call ${n + 1}.wav`;
    audio.pause(); switchTab("console"); analyze(new File([blob], name, {type: "audio/wav"}), name); window.scrollTo({top: 0});
  });
  audio.addEventListener("play", () => { icon(true); cancelAnimationFrame(frame); animate(); });
  audio.addEventListener("pause", () => icon(false));
  audio.addEventListener("ended", () => { icon(false); drawBars(null); });
  audio.addEventListener("timeupdate", () => { if (!game) return; const d = game.rounds[game.n].duration; el("bar").style.width = `${Math.min(100, audio.currentTime / d * 100)}%`; el("time").textContent = `${fmtT(audio.currentTime)} / ${fmtT(d)}`; });
  document.addEventListener("keydown", (e) => {
    if ($("tab-drill").hidden || $("drill-game").hidden || !game || e.ctrlKey || e.metaKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    const k = e.key.toLowerCase();
    if (k === "s") answer("scam"); else if (k === "g") answer("legit"); else if (k === " " && e.target.tagName !== "BUTTON") { e.preventDefault(); audio.paused ? play() : audio.pause(); }
    else if (k === "enter" && e.target.tagName !== "BUTTON" && !el("reveal").hidden) next();
  });
  showBest();

  return {show() { showBest(); requestAnimationFrame(() => game && drawBars(null)); }, hide() { audio.pause(); }};
})();
