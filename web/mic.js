"use strict";
/* Microphone capture, shared by the live call, the "record a clip" button and the Speech Lab.

   The microphone is opened at the device's own sample rate (the same way the microphone test does it) and converted
   to 16 kHz here with our own low-pass resampler. Forcing a 16 kHz AudioContext instead can deliver silence on some
   devices and is not supported by every browser. */
const Mic = (() => {
  const KEY = "ss-mic";
  const saved = () => { try { return localStorage.getItem(KEY) || ""; } catch { return ""; } };
  const save = (id) => { try { localStorage.setItem(KEY, id || ""); } catch {} };
  const supported = () => !!(window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia);

  /* Input devices; names stay hidden until the user has allowed the microphone once. */
  async function list() {
    if (!supported()) return [];
    const all = await navigator.mediaDevices.enumerateDevices();
    return all.filter((d) => d.kind === "audioinput" && d.deviceId).map((d, i) => ({id: d.deviceId, label: d.label || `Microphone ${i + 1}`}));
  }

  async function open(deviceId = saved()) {
    const base = {echoCancellation: true, noiseSuppression: true, autoGainControl: true};
    if (deviceId) {
      try { return await navigator.mediaDevices.getUserMedia({audio: {...base, deviceId: {exact: deviceId}}}); }
      catch (e) { if (e.name !== "OverconstrainedError" && e.name !== "NotFoundError") throw e; save(""); }   // unplugged
    }
    return navigator.mediaDevices.getUserMedia({audio: base});
  }

  /* Streaming resampler: each output sample is a windowed-sinc weighted sum of the input around its position,
     y[m] = Σ x[i]·h(i − m·inRate/outRate), h(d) = sinc(fc·d)·Hann(d), which removes frequencies above the new
     Nyquist limit before they can alias. */
  function resampler(inRate, outRate = 16000) {
    if (Math.abs(inRate - outRate) < 1) return (block) => Float32Array.from(block);
    const step = inRate / outRate, fc = Math.min(1, outRate / inRate) * 0.92, half = Math.ceil(12 / fc);
    let buf = new Float32Array(half), pos = half;
    return (block) => {
      const x = new Float32Array(buf.length + block.length); x.set(buf); x.set(block, buf.length);
      const out = [];
      while (pos + half < x.length) {
        const mid = Math.floor(pos);
        let acc = 0, norm = 0;
        for (let i = mid - half + 1; i <= mid + half; i++) {
          const d = i - pos, a = Math.PI * fc * d;
          const h = (Math.abs(a) < 1e-9 ? 1 : Math.sin(a) / a) * (0.5 + 0.5 * Math.cos(Math.PI * d / (half + 1)));
          acc += x[i] * h; norm += h;
        }
        out.push(acc / norm); pos += step;
      }
      const drop = Math.max(0, Math.floor(pos) - half); buf = x.slice(drop); pos -= drop;
      return Float32Array.from(out);
    };
  }

  /* Live capture: onBlock(Float32Array at 16 kHz). Call it directly from a click handler (the AudioContext is created
     before any await, while the browser still counts the click). */
  async function capture({deviceId, onBlock} = {}) {
    const ctx = new AudioContext();
    let stream;
    try { stream = await open(deviceId); } catch (e) { ctx.close(); throw e; }
    try {
      await ctx.resume();
      const src = ctx.createMediaStreamSource(stream), sink = ctx.createGain(), rs = resampler(ctx.sampleRate);
      sink.gain.value = 0; sink.connect(ctx.destination);                // keeps the graph running without any sound
      let node;
      if (ctx.audioWorklet) {
        await ctx.audioWorklet.addModule("pcm-worklet.js");
        node = new AudioWorkletNode(ctx, "pcm-forwarder");
        node.port.onmessage = (m) => onBlock(rs(m.data));
      } else {                                                           // older browsers
        node = ctx.createScriptProcessor(4096, 1, 1);
        node.onaudioprocess = (e) => onBlock(rs(e.inputBuffer.getChannelData(0)));
      }
      src.connect(node); node.connect(sink);
      const track = stream.getAudioTracks()[0];
      let stopped = false;
      return {
        label: track.label, rate: ctx.sampleRate, deviceId: (track.getSettings() || {}).deviceId, track,
        stop() {                                                         // safe to call more than once
          if (stopped) return; stopped = true;
          try { src.disconnect(); node.disconnect(); } catch {}
          stream.getTracks().forEach((t) => t.stop()); ctx.close();
        },
      };
    } catch (e) { stream.getTracks().forEach((t) => t.stop()); ctx.close(); throw e; }
  }

  /* Record a clip with the browser's own recorder (the most robust path). onLevel(peak 0..1, seconds) ~20 times/s.
     Returns {stop(): Promise<{blob, peak, seconds}>, done: same promise}. */
  async function record({deviceId, maxSeconds = 60, onLevel} = {}) {
    const ctx = new AudioContext();
    let stream;
    try { stream = await open(deviceId); } catch (e) { ctx.close(); throw e; }
    await ctx.resume();
    const an = ctx.createAnalyser(); an.fftSize = 1024; ctx.createMediaStreamSource(stream).connect(an);
    const buf = new Float32Array(an.fftSize), chunks = [], rec = new MediaRecorder(stream), t0 = performance.now();
    let peak = 0, finish;
    const done = new Promise((res) => { finish = res; });
    const timer = setInterval(() => {
      an.getFloatTimeDomainData(buf); let m = 0; for (const v of buf) m = Math.max(m, Math.abs(v)); peak = Math.max(peak, m);
      const s = (performance.now() - t0) / 1000; if (onLevel) onLevel(m, s); if (s >= maxSeconds) stop();
    }, 50);
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = () => {
      stream.getTracks().forEach((t) => t.stop()); ctx.close();
      finish({blob: new Blob(chunks, {type: rec.mimeType}), peak, seconds: (performance.now() - t0) / 1000});
    };
    function stop() { clearInterval(timer); if (rec.state !== "inactive") rec.stop(); return done; }
    rec.start();
    return {stop, done};
  }

  function explain(err) {
    const n = err && err.name;
    return n === "NotAllowedError" || n === "SecurityError" ? "Microphone permission is blocked. Click the icon at the left of the address bar, allow the microphone, and reload."
      : n === "NotFoundError" ? "The browser can't find a microphone. Check the input device in Windows sound settings."
      : n === "NotReadableError" ? "Another app is holding the microphone (Zoom, Teams, Discord…). Close it and try again."
      : `Microphone setup failed (${n || "error"}: ${err && err.message ? err.message : "unknown"}).`;
  }

  return {supported, list, saved, save, open, resampler, capture, record, explain};
})();
if (typeof module !== "undefined") module.exports = Mic;             // lets the resampler be tested with node
