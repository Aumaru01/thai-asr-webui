/* ASR web front end. Talks to the FastAPI backend whose address comes from /config.js (config.yaml). */
(() => {
  "use strict";

  const CFG = window.ASR_CONFIG || {};
  const API = (CFG.backendUrl || `${location.protocol}//${location.hostname}:${CFG.backendPort || 8000}`).replace(/\/$/, "");
  const WS_API = API.replace(/^http/, "ws");

  const $ = (id) => document.getElementById(id);
  const state = {
    health: null,
    sampleRate: 16000,
    file: null,
    wavBlob: null,          // the 16 kHz WAV sent to the server (also played back)
    result: null,
    busy: false,
    capture: null,          // active microphone capture
  };

  // ------------------------------------------------------------------ helpers
  function toast(msg, ms = 2600) {
    const t = $("toast");
    t.textContent = msg; t.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
  }
  const fmtTime = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const fmtSrt = (s) => {
    const ms = Math.round(s * 1000), h = Math.floor(ms / 3600000), m = Math.floor(ms / 60000) % 60,
      sec = Math.floor(ms / 1000) % 60, r = ms % 1000;
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")},${String(r).padStart(3, "0")}`;
  };
  const fmtBytes = (n) => n > 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.ceil(n / 1024)} KB`;
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  async function api(path, opts = {}) {
    let res;
    try { res = await fetch(API + path, opts); }
    catch { throw new Error(`เชื่อมต่อ backend ไม่ได้ (${API}) — ตรวจว่า server รันอยู่และ port ตรงกับ config.yaml`); }
    let body = null;
    try { body = await res.json(); } catch { /* not json */ }
    if (!res.ok) throw new Error((body && (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail))) || `HTTP ${res.status}`);
    return body;
  }

  // ------------------------------------------------------------------ audio utils
  function encodeWav(samples, sr) {
    const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
    const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
    str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    str(36, "data"); v.setUint32(40, samples.length * 2, true);
    for (let i = 0, o = 44; i < samples.length; i++, o += 2) {
      const x = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(o, x < 0 ? x * 0x8000 : x * 0x7fff, true);
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  /** Any audio/video file the browser can play -> mono Float32Array at `sr`. */
  async function decodeToMono(file, sr) {
    const data = await file.arrayBuffer();
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    let decoded;
    try { decoded = await ctx.decodeAudioData(data); }
    catch { throw new Error("browser ถอดรหัสไฟล์นี้ไม่ได้ — ลองแปลงเป็น wav/mp3 ก่อน"); }
    finally { ctx.close(); }
    const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * sr)), sr);
    const src = off.createBufferSource();
    src.buffer = decoded; src.connect(off.destination); src.start();
    const rendered = await off.startRendering();       // resampled and down-mixed to mono
    return rendered.getChannelData(0);
  }

  /** Streaming linear resampler, keeps its phase between chunks. */
  class Resampler {
    constructor(from, to) { this.ratio = from / to; this.pos = 0; this.last = 0; this.same = from === to; }
    push(x) {
      if (this.same) return x;
      const out = [];
      // position is measured in input samples, where index -1 is the previous chunk's last sample
      while (this.pos < x.length - 1 + 1e-9) {
        const i = Math.floor(this.pos), f = this.pos - i;
        const a = i < 0 ? this.last : x[i], b = x[i + 1] !== undefined ? x[i + 1] : x[i];
        out.push(a + (b - a) * f);
        this.pos += this.ratio;
      }
      this.pos -= x.length; this.last = x[x.length - 1];
      return Float32Array.from(out);
    }
  }

  const WORKLET = `
    class Tap extends AudioWorkletProcessor {
      process(inputs) { const c = inputs[0] && inputs[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; }
    }
    registerProcessor("tap", Tap);`;

  /** Microphone capture: calls onChunk(Float32Array at targetSr) about every 100 ms. */
  async function startCapture(targetSr, onChunk, meterCanvas) {
    if (!navigator.mediaDevices?.getUserMedia)
      throw new Error("browser นี้ใช้ไมโครโฟนไม่ได้ (ต้องเปิดผ่าน http://localhost หรือ https)");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const Ctx = window.AudioContext || window.webkitAudioContext;
    let ctx;
    try { ctx = new Ctx({ sampleRate: targetSr }); } catch { ctx = new Ctx(); }
    const resampler = new Resampler(ctx.sampleRate, targetSr);
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const src = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, "tap");
    const analyser = ctx.createAnalyser(); analyser.fftSize = 1024;
    src.connect(node); src.connect(analyser);

    const blockSize = Math.round(targetSr / 10);
    let pending = [], pendingLen = 0;
    node.port.onmessage = (e) => {
      const y = resampler.push(e.data);
      if (!y.length) return;
      pending.push(y); pendingLen += y.length;
      if (pendingLen >= blockSize) {
        const out = new Float32Array(pendingLen); let o = 0;
        for (const p of pending) { out.set(p, o); o += p.length; }
        pending = []; pendingLen = 0;
        onChunk(out);
      }
    };

    // level meter
    const g = meterCanvas.getContext("2d"), data = new Float32Array(analyser.fftSize), history = [];
    let raf;
    const draw = () => {
      analyser.getFloatTimeDomainData(data);
      let peak = 0; for (const s of data) peak = Math.max(peak, Math.abs(s));
      history.push(Math.min(1, peak * 2.5)); if (history.length > 80) history.shift();
      const W = meterCanvas.width, H = meterCanvas.height, bw = W / 80;
      g.clearRect(0, 0, W, H);
      g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--accent");
      history.forEach((v, i) => { const h = Math.max(2, v * H); g.fillRect(i * bw, (H - h) / 2, bw - 1, h); });
      raf = requestAnimationFrame(draw);
    };
    draw();

    return {
      async stop() {
        cancelAnimationFrame(raf);
        node.port.onmessage = null;
        if (pendingLen) {
          const out = new Float32Array(pendingLen); let o = 0;
          for (const p of pending) { out.set(p, o); o += p.length; }
          onChunk(out);
        }
        stream.getTracks().forEach((t) => t.stop());
        await ctx.close();
        g.clearRect(0, 0, meterCanvas.width, meterCanvas.height);
      },
    };
  }

  // ------------------------------------------------------------------ model status
  async function refreshHealth() {
    let h;
    try { h = await api("/api/health"); }
    catch (e) {
      setStatus("error", "เชื่อมต่อ backend ไม่ได้");
      showBanner(e.message);
      schedule(5000);
      return;
    }
    state.health = h;
    const m = h.model;
    if (m) state.sampleRate = m.sample_rate;
    if (h.status === "loading") {
      setStatus("loading", `กำลังโหลด: ${h.step || "…"}`);
      setModelButton(h.loading ? h.loading.model_id : h.config.model_id, "");
    } else if (m) {
      setStatus("ready", "พร้อมใช้งาน");
      setModelButton(m.model_id, m.device, `${m.model_id}\nbackend: ${m.backend} · ${m.sample_rate} Hz · device: ${m.device}`);
    } else {
      setStatus("error", "โมเดลใช้งานไม่ได้");
      setModelButton(h.config.model_id, "");
    }
    // a load we asked for just finished
    if (state.wasLoading && h.status !== "loading") {
      if (!h.error && m) toast(`โหลด ${m.model_id} (${m.device}) เรียบร้อย`);
      if (!$("modelPanel").hidden) loadModelMenu();
    }
    state.wasLoading = h.status === "loading";
    if (h.error) {
      const kept = m ? ` — ยังใช้โมเดลเดิม (${m.model_id}) อยู่` : "";
      showBanner(`<strong>โมเดล "${esc(h.error.model_id)}" ใช้ไม่ได้ [${esc(h.error.stage)}]${esc(kept)}</strong>${esc(h.error.message)}`,
        m ? "warn" : "", true);
    } else hideBanner();

    $("reloadBtn").hidden = !h.config.allow_reload;
    $("reloadBtn").disabled = h.status === "loading";
    updateLoadButton();
    $("footModel").textContent = m ? `${m.model_id} · ${m.sample_rate} Hz · streaming: ${m.streaming ? "ได้" : "ไม่ได้"}` : "";
    const liveOk = !!(m && m.streaming);
    $("liveTab").disabled = !liveOk;
    $("liveTab").title = liveOk ? "" : "โมเดลนี้ไม่รองรับการถอดเสียงแบบสด";
    if (!liveOk && document.querySelector(".tab.active")?.dataset.tab === "live") selectTab("upload");
    updateButtons();
    schedule(h.status === "loading" ? 1500 : 15000);
  }
  function setModelButton(id, device, title) {
    $("modelName").textContent = id || "—";
    $("modelDevice").textContent = device || "";
    $("modelBtn").title = title || id || "";
  }
  function schedule(ms) { clearTimeout(refreshHealth._t); refreshHealth._t = setTimeout(refreshHealth, ms); }
  function setStatus(kind, text) {
    $("modelStatus").className = `status status-${kind}`;
    $("modelStatusText").textContent = text;
  }
  function showBanner(html, kind = "", isHtml = false) {
    const b = $("banner");
    b.className = `banner ${kind}`;
    if (isHtml) b.innerHTML = html; else b.textContent = html;
    b.hidden = false;
  }
  function hideBanner() { $("banner").hidden = true; }
  const modelReady = () => !!(state.health && state.health.model);

  $("reloadBtn").addEventListener("click", async () => {
    $("reloadBtn").disabled = true;
    try {
      const r = await api("/api/model/reload", { method: "POST" });
      if (!r.ok) {
        showBanner(`<strong>config.yaml: โมเดลใช้ไม่ได้ [${esc(r.stage)}] — ยังใช้โมเดลเดิมอยู่</strong>${esc(r.message)}`, "warn", true);
        $("reloadBtn").disabled = false;
        return;
      }
      toast(r.message + (r.notes.length ? ` · ${r.notes.join(" · ")}` : ""), 5000);
      closeModelPanel();
      state.wasLoading = true;
      refreshHealth();
    } catch (e) { toast(e.message, 5000); $("reloadBtn").disabled = false; }
  });

  // ------------------------------------------------------------------ tabs
  function selectTab(name) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.dataset.pane === name));
  }
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
    if (state.capture) return toast("หยุดการอัดเสียงก่อน");
    selectTab(t.dataset.tab);
  }));

  function updateButtons() {
    const ready = modelReady();
    $("transcribeBtn").disabled = !ready || !state.file || state.busy;
    $("recBtn").disabled = (!ready || state.busy) && !state.capture;
    $("liveBtn").disabled = (!ready || state.busy) && !state.capture;
    const has = !!(state.result && state.result.text);
    ["copyBtn", "dlTxtBtn", "dlJsonBtn"].forEach((id) => ($(id).disabled = !has));
    $("dlSrtBtn").disabled = !(has && state.result.syllables?.length);
    updateLoadButton();
  }

  // ------------------------------------------------------------------ upload
  const dz = $("dropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault(); dz.classList.remove("over");
    if (e.dataTransfer.files[0]) pickFile(e.dataTransfer.files[0]);
  });
  $("fileInput").addEventListener("change", (e) => e.target.files[0] && pickFile(e.target.files[0]));

  function pickFile(f) {
    const maxMb = state.health?.config?.max_upload_mb;
    state.file = f;
    $("fileInfo").hidden = false;
    $("fileInfo").innerHTML = `<b>${esc(f.name)}</b> · ${fmtBytes(f.size)}`;
    setPlayer(f);
    if (maxMb && f.size > maxMb * 1048576 * 4)
      toast(`ไฟล์ใหญ่มาก อาจเกินขีดจำกัด ${maxMb} MB หลังแปลงเป็น WAV`);
    updateButtons();
  }

  $("transcribeBtn").addEventListener("click", async () => {
    if (!state.file) return;
    setBusy(true, "กำลังแปลงไฟล์เสียง…");
    try {
      const samples = await decodeToMono(state.file, state.sampleRate);
      const maxSec = state.health?.config?.max_audio_seconds;
      if (maxSec && samples.length / state.sampleRate > maxSec)
        throw new Error(`เสียงยาว ${Math.round(samples.length / state.sampleRate)} วินาที เกินกำหนด ${maxSec} วินาที`);
      $("fileInfo").innerHTML = `<b>${esc(state.file.name)}</b> · ${fmtBytes(state.file.size)} · ${fmtTime(samples.length / state.sampleRate)}`;
      await transcribeSamples(samples, state.file.name);
    } catch (e) { showError(e.message); }
    finally { setBusy(false); }
  });

  // ------------------------------------------------------------------ record then transcribe
  let recTimer;
  $("recBtn").addEventListener("click", async () => {
    const btn = $("recBtn");
    if (state.capture) {                              // stop
      const cap = state.capture; state.capture = null;
      clearInterval(recTimer);
      await cap.stop();
      btn.classList.remove("recording");
      const chunks = cap.chunks, len = chunks.reduce((n, c) => n + c.length, 0);
      if (len < state.sampleRate * 0.3) { toast("เสียงสั้นเกินไป"); updateButtons(); return; }
      const all = new Float32Array(len); let o = 0;
      for (const c of chunks) { all.set(c, o); o += c.length; }
      setBusy(true, "กำลังถอดเสียง…");
      try { await transcribeSamples(all, "recording.wav"); }
      catch (e) { showError(e.message); }
      finally { setBusy(false); }
      return;
    }
    const chunks = [];
    try {
      const cap = await startCapture(state.sampleRate, (c) => chunks.push(c), $("recMeter"));
      cap.chunks = chunks; state.capture = cap;
    } catch (e) { return showError(micError(e)); }
    btn.classList.add("recording");
    const t0 = Date.now();
    $("recTime").textContent = "00:00";
    recTimer = setInterval(() => ($("recTime").textContent = fmtTime((Date.now() - t0) / 1000)), 250);
    updateButtons();
  });

  function micError(e) {
    if (e && e.name === "NotAllowedError") return "ไม่ได้รับอนุญาตให้ใช้ไมโครโฟน";
    if (e && e.name === "NotFoundError") return "ไม่พบไมโครโฟน";
    return e.message || String(e);
  }

  // ------------------------------------------------------------------ live streaming
  let liveTimer;
  $("liveBtn").addEventListener("click", async () => {
    const btn = $("liveBtn");
    if (state.capture) {                              // stop: flush audio, ask for the final text
      const cap = state.capture; state.capture = null;
      clearInterval(liveTimer);
      btn.disabled = true;
      await cap.stop();
      btn.classList.remove("recording");
      if (cap.ws.readyState === WebSocket.OPEN) cap.ws.send(JSON.stringify({ type: "end" }));
      $("liveHint").textContent = "กำลังสรุปผล…";
      return;
    }
    const recorded = [];
    let ws;
    try {
      ws = await openStream();
    } catch (e) { return showError(e.message); }

    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.type === "partial") renderResult({ text: m.text, syllables: m.syllables }, { live: true });
      else if (m.type === "final") {
        const all = concat(recorded);
        const wav = encodeWav(all, state.sampleRate);
        state.wavBlob = wav; setPlayer(wav);
        renderResult({ text: m.text, syllables: m.syllables, duration: m.duration, model: state.health?.model?.model_id });
        $("liveHint").textContent = "ข้อความจะขึ้นระหว่างที่พูด (ประมวลผลทีละ ~0.6 วินาที)";
        updateButtons();
      } else if (m.type === "error") { showError(m.message); stopLiveQuietly(); }
    };
    ws.onclose = () => { if (state.capture && state.capture.ws === ws) stopLiveQuietly(); updateButtons(); };

    try {
      const cap = await startCapture(state.sampleRate, (c) => {
        recorded.push(c);
        if (ws.readyState === WebSocket.OPEN) ws.send(c.buffer);
      }, $("liveMeter"));
      cap.ws = ws; state.capture = cap;
    } catch (e) { ws.close(); return showError(micError(e)); }

    state.result = null;
    $("resultText").className = "result-text"; $("resultText").innerHTML = '<span class="pending">กำลังฟัง…</span>';
    $("stats").innerHTML = ""; $("sylBox").hidden = true; $("player").hidden = true;
    btn.classList.add("recording");
    const t0 = Date.now();
    $("liveTime").textContent = "00:00";
    liveTimer = setInterval(() => ($("liveTime").textContent = fmtTime((Date.now() - t0) / 1000)), 250);
    updateButtons();
  });

  async function stopLiveQuietly() {
    const cap = state.capture; if (!cap) return;
    state.capture = null; clearInterval(liveTimer);
    $("liveBtn").classList.remove("recording");
    await cap.stop();
    updateButtons();
  }

  function openStream() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(`${WS_API}/api/stream`);
      ws.binaryType = "arraybuffer";
      const fail = () => reject(new Error(`เปิด WebSocket ไป ${WS_API} ไม่ได้`));
      ws.onerror = fail;
      ws.onmessage = (ev) => {
        const m = JSON.parse(ev.data);
        ws.onerror = null;
        if (m.type === "ready") { state.sampleRate = m.sample_rate; resolve(ws); }
        else reject(new Error(m.message || "server ปฏิเสธการเชื่อมต่อ"));
      };
    });
  }

  const concat = (parts) => {
    const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0)); let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  };

  // ------------------------------------------------------------------ transcribe + render
  async function transcribeSamples(samples, name) {
    const wav = encodeWav(samples, state.sampleRate);
    state.wavBlob = wav;
    if (name === "recording.wav") setPlayer(wav);
    setBusy(true, "กำลังถอดเสียง…");
    const fd = new FormData();
    fd.append("file", wav, name.replace(/\.[^.]+$/, "") + ".wav");
    const r = await api("/api/transcribe", { method: "POST", body: fd });
    r.source = name;
    renderResult(r);
  }

  function setBusy(on, msg) {
    state.busy = on;
    $("progress").hidden = !on;
    if (on && msg) { $("resultText").className = "result-text empty"; $("resultText").textContent = msg; $("stats").innerHTML = ""; $("sylBox").hidden = true; }
    updateButtons();
  }

  function showError(msg) {
    $("resultText").className = "result-text err";
    $("resultText").textContent = msg;
    $("stats").innerHTML = ""; $("sylBox").hidden = true;
    state.result = null; updateButtons();
  }

  function renderResult(r, { live = false } = {}) {
    state.result = live ? null : r;
    const box = $("resultText");
    box.className = "result-text" + (r.text ? "" : " empty");
    box.textContent = r.text || (live ? "กำลังฟัง…" : "(ไม่พบเสียงพูด)");

    const stats = [];
    if (r.duration != null) stats.push(`ความยาว <b>${r.duration.toFixed(1)}s</b>`);
    if (r.elapsed != null) stats.push(`ใช้เวลา <b>${r.elapsed.toFixed(2)}s</b>`);
    if (r.rtf != null) stats.push(`RTF <b>${r.rtf}</b>`);
    if (r.chunks > 1) stats.push(`แบ่ง <b>${r.chunks}</b> ท่อน`);
    if (r.text) stats.push(`<b>${[...r.text].length}</b> ตัวอักษร`);
    $("stats").innerHTML = stats.join("");

    const syl = r.syllables || [];
    $("sylBox").hidden = !syl.length || live;
    $("sylCount").textContent = `(${syl.length})`;
    $("syllables").innerHTML = syl.map((s, i) =>
      `<button class="syl" data-i="${i}" data-t="${s.start}">${esc(s.text)}<small>${s.start.toFixed(2)}</small></button>`).join("");
    updateButtons();
  }

  $("syllables").addEventListener("click", (e) => {
    const b = e.target.closest(".syl"); if (!b) return;
    const p = $("player"); if (p.hidden) return;
    p.currentTime = parseFloat(b.dataset.t); p.play();
  });

  let playerUrl;
  function setPlayer(blob) {
    if (playerUrl) URL.revokeObjectURL(playerUrl);
    playerUrl = URL.createObjectURL(blob);
    $("player").src = playerUrl; $("player").hidden = false;
  }
  $("player").addEventListener("timeupdate", () => {
    const syl = state.result?.syllables; if (!syl?.length) return;
    const t = $("player").currentTime;
    const cur = document.querySelector(".syl.now");
    const i = syl.findIndex((s) => t >= s.start && t < s.end);
    if (cur && +cur.dataset.i === i) return;
    cur?.classList.remove("now");
    if (i >= 0) document.querySelector(`.syl[data-i="${i}"]`)?.classList.add("now");
  });

  // ------------------------------------------------------------------ export
  const baseName = () => (state.result?.source || "transcript").replace(/\.[^.]+$/, "");
  function download(text, name, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  /** Group syllables into subtitle lines of ~5 s / ~40 chars, breaking at pauses. */
  function toSrt(syl) {
    const lines = []; let cur = null;
    for (const s of syl) {
      const gap = cur ? s.start - cur.end : 0;
      if (!cur || gap > 0.6 || s.end - cur.start > 5 || [...cur.text].length > 40) {
        cur = { start: s.start, end: s.end, text: "" }; lines.push(cur);
      }
      cur.text += s.text; cur.end = s.end;
    }
    return lines.map((l, i) => `${i + 1}\n${fmtSrt(l.start)} --> ${fmtSrt(l.end)}\n${l.text.trim()}\n`).join("\n");
  }
  $("copyBtn").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(state.result.text); toast("คัดลอกแล้ว"); }
    catch { toast("คัดลอกไม่ได้"); }
  });
  $("dlTxtBtn").addEventListener("click", () => download(state.result.text, `${baseName()}.txt`, "text/plain;charset=utf-8"));
  $("dlSrtBtn").addEventListener("click", () => download(toSrt(state.result.syllables), `${baseName()}.srt`, "text/plain;charset=utf-8"));
  $("dlJsonBtn").addEventListener("click", () => download(JSON.stringify(state.result, null, 2), `${baseName()}.json`, "application/json"));

  // ------------------------------------------------------------------ model menu (top right)
  const panel = $("modelPanel"), mpModel = $("mpModel"), mpCustom = $("mpCustom"), mpDevice = $("mpDevice"), mpCheck = $("mpCheck");
  const CUSTOM = "__custom__";
  let checkSeq = 0, checkTimer;

  function openModelPanel() {
    panel.hidden = false;
    $("modelBtn").setAttribute("aria-expanded", "true");
    loadModelMenu();
  }
  function closeModelPanel() {
    panel.hidden = true;
    $("modelBtn").setAttribute("aria-expanded", "false");
  }
  $("modelBtn").addEventListener("click", () => (panel.hidden ? openModelPanel() : closeModelPanel()));
  document.addEventListener("click", (e) => {
    if (!panel.hidden && !e.target.closest(".model-menu")) closeModelPanel();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) { closeModelPanel(); $("modelBtn").focus(); } });

  async function loadModelMenu() {
    let r;
    try { r = await api("/api/models"); }
    catch (e) { showCheck("bad", esc(e.message)); return; }
    state.models = r;
    const keep = mpModel.value === CUSTOM ? CUSTOM : null;
    const current = r.current?.model_id;
    mpModel.innerHTML = r.choices.map((c) => {
      const tags = [c.id === current ? "ใช้อยู่" : "", c.default ? "ค่าเริ่มต้น" : "", c.downloaded ? "" : "ยังไม่ได้ดาวน์โหลด"].filter(Boolean);
      return `<option value="${esc(c.id)}">${esc(c.id)}${tags.length ? "  ·  " + tags.join(" · ") : ""}</option>`;
    }).join("") + `<option value="${CUSTOM}">ระบุโมเดลอื่นเอง…</option>`;
    mpModel.value = keep || current || r.choices[0]?.id || CUSTOM;
    mpCustom.hidden = mpModel.value !== CUSTOM;

    mpDevice.innerHTML = r.devices.map((d) => `<option value="${esc(d.id)}">${esc(d.label)}</option>`).join("");
    mpDevice.value = r.devices.some((d) => d.id === r.requested_device) ? r.requested_device : "auto";

    $("mpLoad").hidden = !r.allow_switch;
    $("mpSave").parentElement.hidden = !r.allow_switch;
    mpModel.disabled = mpDevice.disabled = mpCustom.disabled = !r.allow_switch;
    if (!r.allow_switch) showCheck("", "การเปลี่ยนโมเดลจากหน้าเว็บถูกปิดไว้ (server.allow_model_switch ใน config.yaml)");
    else checkSelected();
  }

  const selectedModel = () => (mpModel.value === CUSTOM ? mpCustom.value.trim() : mpModel.value);

  function showCheck(kind, html) {
    mpCheck.className = `mp-check ${kind}`;
    mpCheck.innerHTML = html;
  }

  async function checkSelected() {
    const id = selectedModel(), seq = ++checkSeq;
    state.check = null; updateLoadButton();
    if (!id) { showCheck("", "พิมพ์ชื่อ repo บน Hugging Face (owner/name) หรือ path ของโฟลเดอร์โมเดลในเครื่อง"); return; }
    showCheck("", "กำลังตรวจสอบว่าโมเดลนี้ใช้ได้ไหม…");
    let r;
    try {
      r = await api("/api/model/check", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_id: id }),
      });
    } catch (e) { if (seq === checkSeq) showCheck("bad", esc(e.message)); return; }
    if (seq !== checkSeq) return;                         // a newer selection is being checked
    state.check = { id, ok: r.ok };
    if (r.ok) {
      const choice = state.models?.choices.find((c) => c.id === id);
      const notes = [
        r.backend === "infer_py" ? "รองรับพูดสด" : "ไม่รองรับพูดสด (ใช้อัปโหลด/อัดเสียงได้)",
        choice?.downloaded ? "ดาวน์โหลดไว้แล้ว" : "ครั้งแรกต้องดาวน์โหลดก่อน อาจใช้เวลาหลายนาที",
        r.gated ? "โมเดล gated: ใช้ token ที่มีสิทธิ์" : "",
        ...r.warnings,
      ].filter(Boolean);
      showCheck("ok", `<strong>✓ ใช้ได้</strong> · backend <code>${esc(r.backend)}</code><small>${notes.map(esc).join(" · ")}</small>`);
    } else {
      showCheck("bad", `<strong>✗ ใช้ไม่ได้</strong> [${esc(r.stage)}]<small>${esc(r.message)}</small>`);
    }
    updateLoadButton();
  }

  function updateLoadButton() {
    const btn = $("mpLoad");
    if (!btn || panel.hidden) return;
    const id = selectedModel(), cur = state.models?.current;
    const loading = state.health?.status === "loading";
    const sameModel = cur && cur.model_id === id;
    const sameDevice = state.models && mpDevice.value === state.models.requested_device;
    const changed = !cur || !sameModel || !sameDevice || $("mpSave").checked;
    btn.textContent = loading ? "กำลังโหลด…" : sameModel && !sameDevice ? "เปลี่ยน device" : "โหลดโมเดล";
    btn.disabled = loading || !state.check?.ok || state.check.id !== id || !changed || !!state.capture || state.busy;
    btn.title = state.capture ? "หยุดการอัดเสียงก่อน" : !changed ? "เลือกโมเดลหรือ device ที่ต่างจากที่ใช้อยู่" : "";
  }

  mpModel.addEventListener("change", () => {
    mpCustom.hidden = mpModel.value !== CUSTOM;
    if (!mpCustom.hidden) mpCustom.focus();
    checkSelected();
  });
  mpCustom.addEventListener("input", () => {
    clearTimeout(checkTimer);
    state.check = null; updateLoadButton();
    checkTimer = setTimeout(checkSelected, 600);
  });
  mpDevice.addEventListener("change", updateLoadButton);
  $("mpSave").addEventListener("change", updateLoadButton);

  $("mpLoad").addEventListener("click", async () => {
    const id = selectedModel(), device = mpDevice.value, save = $("mpSave").checked;
    $("mpLoad").disabled = true;
    try {
      const r = await api("/api/model/load", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: id, device, save }),
      });
      if (!r.ok) {
        showCheck("bad", `<strong>✗ โหลดไม่ได้</strong> [${esc(r.stage)}]<small>${esc(r.message)}</small>`);
        updateLoadButton();
        return;
      }
      toast(r.message + (r.saved ? " · บันทึกลง config.yaml แล้ว" : "") +
        (r.downloaded ? "" : " · กำลังดาวน์โหลด อาจใช้เวลาหลายนาที"), 5000);
      $("mpSave").checked = false;
      closeModelPanel();
      state.wasLoading = true;
      refreshHealth();
    } catch (e) {
      showCheck("bad", esc(e.message));
      updateLoadButton();
    }
  });

  // ------------------------------------------------------------------ start
  window.asrLastResult = () => state.result;   // read by compare.js
  $("footApi").textContent = API;
  updateButtons();
  refreshHealth();
})();
