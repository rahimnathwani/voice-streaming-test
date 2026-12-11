// Voice streaming test bench: browser client.
const $ = (id) => document.getElementById(id);
const LS_KEY = "vst-settings-v1";
const AUDIO_KIND_TTS = 1; // first byte of binary frames from the server (see app/session.py)

let CAT = null;
let ws = null;
let micCtx = null, playCtx = null, micNode = null, playNode = null, micStream = null;
let running = false;
let starting = false;
let stopping = false;
let revision = 0;
let configured = false;
let configError = "";
let configTimer = null;
const turns = new Map(); // turn -> {userEl, asstEl, textEl, thinkEl, thinkPre, text, model, reasoning}

// ------------------------------------------------------------------ settings persistence
function saved() {
  try { return JSON.parse(localStorage.getItem(LS_KEY)) || {}; } catch { return {}; }
}
function persist() {
  const s = currentConfig(true);
  try { localStorage.setItem(LS_KEY, JSON.stringify(s)); } catch { /* Storage may be disabled. */ }
}

// ------------------------------------------------------------------ catalog -> UI
function opt(sel, value, label) {
  const o = document.createElement("option");
  o.value = value;
  o.textContent = label;
  sel.appendChild(o);
  return o;
}

function renderOptions(container, options, prefix, savedOpts) {
  container.innerHTML = "";
  for (const [key, spec] of Object.entries(options || {})) {
    const lab = document.createElement("label");
    lab.textContent = spec.label;
    const sel = document.createElement("select");
    sel.dataset.key = key;
    sel.id = `${prefix}-opt-${key}`;
    for (const v of spec.values) opt(sel, v, String(v));
    const choice = savedOpts?.[key];
    sel.value = String(spec.values.includes(choice) ? choice : spec.default);
    sel.addEventListener("change", onSettingsChange);
    lab.appendChild(sel);
    container.appendChild(lab);
  }
}

function readOptions(container) {
  const out = {};
  container.querySelectorAll("select").forEach((s) => {
    const v = s.value;
    out[s.dataset.key] = isNaN(Number(v)) ? v : Number(v);
  });
  return out;
}

function fillReasoning(keepValue) {
  const model = CAT.llm_models.find((m) => m.id === $("llm-model").value);
  const sel = $("llm-reasoning");
  sel.innerHTML = "";
  opt(sel, "", "Choose reasoning…");
  if (!model) { sel.disabled = true; return; }
  sel.disabled = false;
  for (const r of model.reasoning) opt(sel, r.id, r.label);
  sel.value = keepValue && model.reasoning.some((r) => r.id === keepValue) ? keepValue : "";
}

function syncThinkingToggle() {
  const off = $("llm-reasoning").value === "off" || !$("llm-reasoning").value;
  $("llm-thinking").disabled = off;
}

function fillStt(savedStt) {
  const e = CAT.stt.find((x) => x.id === $("stt-engine").value);
  $("stt-method").textContent = e.method;
  renderOptions($("stt-options"), e.options, "stt", savedStt?.id === e.id ? savedStt.options : null);
}

function fillTts(savedTts) {
  const e = CAT.tts.find((x) => x.id === $("tts-engine").value);
  $("tts-method").textContent = e.method;
  const v = $("tts-voice");
  v.innerHTML = "";
  for (const x of e.voices) opt(v, x.id, x.label);
  if (savedTts?.id === e.id && e.voices.some((x) => x.id === savedTts.voice)) v.value = savedTts.voice;
  renderOptions($("tts-options"), e.options, "tts", savedTts?.id === e.id ? savedTts.options : null);
}

const PROVIDER_LABELS = { anthropic: "Anthropic", openai: "OpenAI", deepseek: "DeepSeek" };

async function init() {
  try {
    const res = await fetch("/api/catalog");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    CAT = await res.json();
  } catch (err) {
    toast(`Could not load catalog: ${err}`);
    return;
  }
  const s = saved();

  const groups = new Map();
  for (const m of CAT.llm_models) {
    const prov = m.provider || "other";
    let g = groups.get(prov);
    if (!g) {
      g = document.createElement("optgroup");
      g.label = PROVIDER_LABELS[prov] || prov;
      groups.set(prov, g);
      $("llm-model").appendChild(g);
    }
    opt(g, m.id, m.label);
  }
  // Model and reasoning are never restored: both must be chosen explicitly each time.
  $("llm-thinking").checked = !!s.llm?.show_thinking;

  for (const e of CAT.stt) opt($("stt-engine"), e.id, e.label);
  if (s.stt?.id && CAT.stt.some((e) => e.id === s.stt.id)) $("stt-engine").value = s.stt.id;
  fillStt(s.stt);

  for (const e of CAT.tts) opt($("tts-engine"), e.id, e.label);
  if (s.tts?.id && CAT.tts.some((e) => e.id === s.tts.id)) $("tts-engine").value = s.tts.id;
  fillTts(s.tts);

  const info = $("turn-info");
  for (const [k, v] of Object.entries(CAT.turn_taking)) {
    const li = document.createElement("li");
    const b = document.createElement("b");
    b.textContent = `${k.replaceAll("_", " ")}: `;
    li.append(b, v);
    info.appendChild(li);
  }
  const tp = $("turn-params");
  for (const [k, v] of Object.entries(CAT.turn_defaults)) {
    const lab = document.createElement("label");
    lab.textContent = k.replaceAll("_", " ");
    const inp = document.createElement("input");
    inp.type = "number";
    const [lo, hi] = CAT.turn_bounds[k];
    inp.step = k.includes("threshold") ? "0.01" : "1";
    inp.min = String(lo);
    inp.max = String(hi);
    inp.dataset.key = k;
    inp.value = s.turn?.[k] ?? v;
    inp.addEventListener("change", onSettingsChange);
    lab.appendChild(inp);
    tp.appendChild(lab);
  }

  $("system-prompt").value = s.system_prompt || CAT.default_system_prompt;
  for (const id of ["mic-aec", "mic-ns", "mic-agc"]) if (s.mic && id in s.mic) $(id).checked = s.mic[id];

  $("llm-model").addEventListener("change", () => {
    fillReasoning(null); // switching model always clears reasoning
    syncThinkingToggle();
    onSettingsChange();
  });
  $("llm-reasoning").addEventListener("change", () => { syncThinkingToggle(); onSettingsChange(); });
  $("llm-thinking").addEventListener("change", onSettingsChange);
  $("stt-engine").addEventListener("change", () => { fillStt(null); onSettingsChange(); });
  $("tts-engine").addEventListener("change", () => { fillTts(null); onSettingsChange(); });
  $("tts-voice").addEventListener("change", onSettingsChange);
  $("system-prompt").addEventListener("change", onSettingsChange);
  for (const id of ["mic-aec", "mic-ns", "mic-agc"]) $(id).addEventListener("change", persist);

  $("retry").addEventListener("click", onSettingsChange);
  $("btn-start").addEventListener("click", start);
  $("btn-stop").addEventListener("click", stop);
  $("btn-reset").addEventListener("click", () => send({ type: "reset" }));

  fillReasoning(null);
  syncThinkingToggle();
  connect();
  updateButtons();
}

function currentConfig(forStorage = false) {
  const turn = {};
  $("turn-params").querySelectorAll("input").forEach((i) => {
    const key = i.dataset.key;
    const raw = i.value.trim();
    const num = raw === "" ? NaN : Number(raw);
    turn[key] = Number.isFinite(num) ? num : CAT.turn_defaults[key];
  });
  const cfg = {
    llm: { model: $("llm-model").value, reasoning: $("llm-reasoning").value, show_thinking: $("llm-thinking").checked && !$("llm-thinking").disabled },
    stt: { id: $("stt-engine").value, options: readOptions($("stt-options")) },
    tts: { id: $("tts-engine").value, voice: $("tts-voice").value, options: readOptions($("tts-options")) },
    turn,
    system_prompt: $("system-prompt").value,
  };
  if (forStorage) cfg.mic = { "mic-aec": $("mic-aec").checked, "mic-ns": $("mic-ns").checked, "mic-agc": $("mic-agc").checked };
  return cfg;
}

function configValid() {
  return !!($("llm-model").value && $("llm-reasoning").value);
}

function onSettingsChange() {
  persist();
  revision++;
  configured = false;
  configError = "";
  updateButtons();
  clearTimeout(configTimer);
  configTimer = setTimeout(pushConfig, 250);
}

function pushConfig() {
  if (!configValid()) return;
  send({ type: "config", revision, config: currentConfig() });
}

function updateButtons() {
  const online = ws?.readyState === WebSocket.OPEN;
  const ready = online && configured && configValid();
  $("btn-start").disabled = !ready || running || starting || stopping;
  $("btn-stop").disabled = !running && !starting;
  $("btn-reset").disabled = !online || starting || stopping;
  $("settings").inert = starting;
  $("retry").hidden = !online || !configError;
  const status = $("setup-status");
  status.classList.toggle("error", !!configError);
  if (!online) status.textContent = "Waiting for the server…";
  else if (configError) status.textContent = configError;
  else if (!configValid()) status.textContent = "Choose a model and reasoning level.";
  else if (!configured) status.textContent = "Preparing engines…";
  else if (starting) status.textContent = "Waiting for microphone access…";
  else if (stopping) status.textContent = "Stopping…";
  else status.textContent = "Ready to start";
  $("setup").hidden = running && ready;
  $("recording").hidden = !running;
}

// ------------------------------------------------------------------ websocket
function send(obj) {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj));
}
function clientEvent(event, extra = {}) {
  send({ type: "client_event", event, client_ms: Math.round(performance.now()), ...extra });
}

function clearModelStatuses() {
  for (const kind of ["stt", "tts"]) {
    const el = $(`${kind}-status`);
    el.className = "model-status";
    el.textContent = "";
  }
}

function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { setState("connected"); clearTimeout(configTimer); updateButtons(); pushConfig(); };
  ws.onclose = () => {
    // the server-side session is gone: release the mic so a later Start builds a fresh pipeline
    revision++;
    configured = stopping = false;
    configError = "";
    setState("disconnected");
    clearModelStatuses();
    teardownAudio();
    turns.clear(); // the next session numbers its turns from 1 again; old bubbles stay visible
    setTimeout(connect, 1500);
  };
  ws.onmessage = (e) => (typeof e.data === "string" ? onJson(JSON.parse(e.data)) : onBinary(e.data));
}

function onBinary(buf) {
  if (buf.byteLength < 5) return;
  const dv = new DataView(buf);
  const kind = dv.getUint8(0);
  const turn = dv.getUint32(1, true);
  if (kind !== AUDIO_KIND_TTS || !playNode) return;
  const i16 = new Int16Array(buf.slice(5));
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  playNode.port.postMessage({ type: "chunk", turn, samples: f32 }, [f32.buffer]);
}

function onJson(m) {
  switch (m.type) {
    case "hello":
      $("log-path").textContent = `Session ${m.sid} · log: ${m.log} · audio: ${m.recordings}`;
      break;
    case "state":
      setState(m.state);
      if (m.state === "idle") {
        stopping = false;
        teardownAudio();
      }
      break;
    case "vad": $("vad").classList.toggle("on", m.speech); break;
    case "config_ok":
      if (m.revision === revision) {
        configured = true;
        configError = "";
        updateButtons();
      }
      break;
    case "model_status": {
      const el = $(`${m.kind}-status`);
      el.className = `model-status ${m.status}`;
      el.textContent = m.status === "ready" ? `Ready (${m.id}, ${m.ms} ms)` : m.status === "loading" ? `Loading ${m.id}…` : `Error: ${m.message}`;
      break;
    }
    case "user_turn_open": userBubble(m.turn, "", true); break;
    case "stt_partial": userBubble(m.turn, m.text, true); break;
    case "stt_final": userBubble(m.turn, m.text || "(nothing recognised)", false, `STT finalize ${m.finalize_ms} ms`); break;
    case "assistant_start": asstBubble(m.turn, m.model, m.reasoning); break;
    case "llm_thinking": {
      const t = turns.get(m.turn);
      if (t?.thinkPre) { t.thinkEl.hidden = false; t.thinkPre.textContent += m.delta; scrollDown(); }
      break;
    }
    case "llm_text": {
      const t = turns.get(m.turn);
      if (t?.textEl) { t.text += m.delta; t.textEl.textContent = t.text; scrollDown(); }
      break;
    }
    case "tts_start": break;
    case "tts_end": playNode?.port.postMessage({ type: "end", turn: m.turn }); break;
    case "interrupt":
      playNode?.port.postMessage({ type: "clear", turn: m.turn });
      break;
    case "turn_metrics": onMetrics(m); break;
    case "conversation_reset":
      $("convo").replaceChildren();
      $("vad").classList.remove("on");
      turns.clear();
      break;
    case "error":
      if ("revision" in m) {
        if (m.revision !== revision) break;
        configured = false;
        configError = m.message;
        if (running) stop();
        else updateButtons();
      } else toast(m.message);
      break;
    case "pong": send({ type: "client_log", what: "rtt", rtt_ms: Math.round(performance.now() - m.t) }); break;
  }
}

// ------------------------------------------------------------------ conversation view
function scrollDown() { const c = $("convo"); c.scrollTop = c.scrollHeight; }

function getTurn(n) {
  if (!turns.has(n)) turns.set(n, { text: "" });
  return turns.get(n);
}

function userBubble(n, text, partial, meta) {
  const t = getTurn(n);
  if (!t.userEl) {
    t.userEl = document.createElement("div");
    t.userEl.className = "msg user";
    $("convo").appendChild(t.userEl);
  }
  t.userEl.classList.toggle("partial", partial);
  t.userEl.textContent = text || "…";
  if (meta) {
    const d = document.createElement("div");
    d.className = "meta";
    d.textContent = meta;
    t.userEl.appendChild(d);
  }
  scrollDown();
}

function asstBubble(n, model, reasoning) {
  const t = getTurn(n);
  t.text = "";
  const el = document.createElement("div");
  el.className = "msg assistant";
  const det = document.createElement("details");
  det.hidden = true;
  det.innerHTML = "<summary>Thinking summary</summary>";
  const pre = document.createElement("pre");
  det.appendChild(pre);
  const txt = document.createElement("div");
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = `${model} · ${reasoning}`;
  el.append(det, txt, meta);
  $("convo").appendChild(el);
  Object.assign(t, { asstEl: el, textEl: txt, thinkEl: det, thinkPre: pre, metaEl: meta, model, reasoning });
  scrollDown();
}

function fmt(v) { return v === null || v === undefined ? "–" : v; }

function onMetrics(m) {
  const t = turns.get(m.turn);
  const mm = m.metrics || {};
  if (t?.asstEl) {
    if (m.heard_text != null) {
      const heard = m.heard_text.replace(/…$/, "");
      const full = t.text.trim().replace(/\s+/g, " ");
      t.textEl.innerHTML = "";
      const a = document.createElement("span");
      a.textContent = heard + " ";
      const b = document.createElement("span");
      b.className = "unheard";
      b.textContent = full.startsWith(heard) ? full.slice(heard.length) : "(rest not heard)";
      t.textEl.append(a, b);
    }
    if (["turn_resumed", "superseded", "stopped", "reset"].includes(m.outcome)) t.asstEl.classList.add("cancelled");
    t.metaEl.textContent = `${t.model} · ${t.reasoning} · ${m.outcome}` + (mm.voice_to_voice_ms != null ? ` · voice→voice ${mm.voice_to_voice_ms} ms` : "");
  }
  if (!m.config) return; // cancelled-before-audible turns: no latency row
  const row = document.createElement("tr");
  const cells = [
    m.turn,
    mm.voice_to_voice_ms, m.outcome,
    mm.endpoint_ms, mm.stt_finalize_ms, mm.request_wait_ms, mm.llm_ttft_ms,
    mm.first_segment_ms, mm.tts_first_audio_ms, mm.playback_start_lag_ms,
    mm.underruns ? `${mm.underruns} (${mm.underrun_ms} ms)` : mm.underruns,
    m.config,
  ];
  cells.forEach((c, i) => {
    const td = document.createElement("td");
    td.textContent = fmt(c);
    if (i === 1) td.className = "v2v";
    row.appendChild(td);
  });
  $("metrics").querySelector("tbody").prepend(row);
}

function setState(s) {
  const el = $("state");
  el.textContent = s.replaceAll("_", " ");
  el.className = `pill ${s}`;
}

function toast(msg) {
  const d = document.createElement("div");
  d.textContent = msg;
  $("toast").appendChild(d);
  setTimeout(() => d.remove(), 7000);
  send({ type: "client_log", what: "toast", message: msg });
}

// ------------------------------------------------------------------ audio
async function start() {
  if ($("btn-start").disabled) return;
  starting = true;
  updateButtons();
  let context;
  try {
    context = micCtx = new AudioContext();
    playCtx = new AudioContext({ sampleRate: 24000 });
    await Promise.all([
      micCtx.resume(), playCtx.resume(),
      micCtx.audioWorklet.addModule("/static/worklets.js"),
      playCtx.audioWorklet.addModule("/static/worklets.js"),
    ]);
    if (context !== micCtx) return;
    if (playCtx.sampleRate !== 24000) {
      toast(`Playback AudioContext rate is ${playCtx.sampleRate} Hz instead of 24000 Hz; audio pitch/speed may be off.`);
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: $("mic-aec").checked,
        noiseSuppression: $("mic-ns").checked,
        autoGainControl: $("mic-agc").checked,
      },
    });
    // Permission can resolve after Stop, disconnect, or even a fresh Start.
    if (context !== micCtx) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    micStream = stream;
    const track = micStream.getAudioTracks()[0];
    track.onended = () => {
      if (context === micCtx) {
        toast("Microphone disconnected.");
        stop();
      }
    };
    clientEvent("mic_info", {
      label: track.label,
      settings: track.getSettings(),
      mic_ctx_rate: micCtx.sampleRate,
      play_ctx_rate: playCtx.sampleRate,
      user_agent: navigator.userAgent,
      base_latency: playCtx.baseLatency,
      output_latency: playCtx.outputLatency,
    });
    const src = micCtx.createMediaStreamSource(micStream);
    micNode = new AudioWorkletNode(micCtx, "mic-processor");
    const sink = micCtx.createGain();
    sink.gain.value = 0;
    src.connect(micNode).connect(sink).connect(micCtx.destination);
    micNode.port.onmessage = (e) => {
      if (context !== micCtx) return;
      if (e.data.type === "pcm") { if (ws?.readyState === 1) ws.send(e.data.pcm); }
      else if (e.data.type === "level") $("level").style.width = `${Math.min(100, e.data.rms * 400)}%`;
    };
    playNode = new AudioWorkletNode(playCtx, "player-processor", { outputChannelCount: [1] });
    playNode.connect(playCtx.destination);
    playNode.port.onmessage = (e) => {
      if (context !== micCtx) return;
      const d = e.data;
      if (d.type === "started") clientEvent("playback_started", { turn: d.turn, ctx_time: d.ctx_time, output_latency: playCtx.outputLatency });
      else if (d.type === "drained") clientEvent("playback_drained", { turn: d.turn, played_samples: d.played });
      else if (d.type === "stopped") clientEvent("playback_stopped", { turn: d.turn, played_samples: d.played, was_current: d.was_current });
      else if (d.type === "underrun") clientEvent("underrun", { turn: d.turn, at_samples: d.at_samples, gap_ms: d.gap_ms });
    };
    running = true;
    send({ type: "start" });
  } catch (err) {
    if (context && context !== micCtx) return;
    toast(`Could not start audio: ${err}`);
    teardownAudio();
  } finally {
    if (context === micCtx) {
      starting = false;
      updateButtons();
    }
  }
}

function stop() {
  if (running) {
    stopping = true;
    send({ type: "stop" });
  }
  teardownAudio();
}

function teardownAudio() {
  starting = running = false;
  $("vad").classList.remove("on");
  micStream?.getTracks().forEach((t) => t.stop());
  const ctxs = [micCtx, playCtx];
  micCtx = playCtx = micNode = playNode = micStream = null;
  $("level").style.width = "0";
  updateButtons();
  for (const c of ctxs) c?.close().catch(() => {});
}

setInterval(() => send({ type: "ping", t: performance.now() }), 10000);
window.addEventListener("error", (e) => send({ type: "client_log", what: "js_error", message: String(e.message), src: e.filename, line: e.lineno }));
init();
