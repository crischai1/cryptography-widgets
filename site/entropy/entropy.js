"use strict";

// Each model is a code for the text: the bits it needs are an upper bound on the
// text's information content under that model. The headline is the smallest of
// the real codes. The character-frequency row is the empirical order-0 entropy,
// which ignores the cost of describing the frequencies.

const $ = (id) => document.getElementById(id);
const HEAT_MAX_CHARS = 20000;
const BUCKETS = [0.25, 0.5, 1, 2, 3, 4, 6, 8, Infinity];
const BUCKET_LABELS = ["<0.25", "0.25–0.5", "0.5–1", "1–2", "2–3", "3–4", "4–6", "6–8", "8+"];
const CODES = { lm: "Language model", ngram: "N-gram, primed", local: "N-gram, text only", deflate: "Deflate" };

const SAMPLE = `It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.

However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered the rightful property of some one or other of their daughters.

"My dear Mr. Bennet," said his lady to him one day, "have you heard that Netherfield Park is let at last?"

Mr. Bennet replied that he had not.

"But it is," returned she; "for Mrs. Long has just been here, and she told me all about it."

Mr. Bennet made no answer.

"Do you not want to know who has taken it?" cried his wife impatiently.

"You want to tell me, and I have no objection to hearing it."

This was invitation enough.`;

const state = {
  text: "",
  chars: [],
  bytes: 0,
  results: {},   // model -> {total, perChar?: Float64Array}
  gen: 0,        // bumps on every text change
  ngram: null,   // n-gram worker
  lm: null,      // language-model worker
  lmModel: null,
  lmReady: false,
  lmBusy: false,
  lmGen: -1,
};

function storage(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch (e) { /* private mode etc. */ }
  return null;
}

// ---------- models on the main thread ----------

function utf8Len(cp) {
  return cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
}

function unigram(chars) {
  const counts = new Map();
  for (const c of chars) counts.set(c, (counts.get(c) || 0) + 1);
  const n = chars.length;
  let h = 0;
  for (const k of counts.values()) h -= (k / n) * Math.log2(k / n);
  return { total: h * n };
}

async function deflate(bytes) {
  if (typeof CompressionStream === "undefined") return null;
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate-raw"));
  const buf = await new Response(stream).arrayBuffer();
  return { total: buf.byteLength * 8 };
}

// Sum per-byte bits into per-character bits.
function bytesToChars(chars, byteBits) {
  const out = new Float64Array(chars.length);
  let j = 0;
  for (let i = 0; i < chars.length; i++) {
    const len = utf8Len(chars[i].codePointAt(0));
    let b = 0;
    for (let k = 0; k < len; k++) b += byteBits[j++] || 0;
    out[i] = b;
  }
  return out;
}

// ---------- n-gram worker ----------

function startNgram() {
  state.ngram = new Worker("ngram-worker.js");
  $("ngramStatus").textContent = "Priming…";
  state.ngram.onmessage = (e) => {
    const m = e.data;
    if (m.type === "primed") {
      $("ngramStatus").textContent = "";
    } else if (m.type === "error") {
      $("ngramStatus").textContent = "Failed: " + m.message;
    } else if (m.type === "result" && m.gen === state.gen) {
      const total = m.bits.reduce((a, b) => a + b, 0);
      state.results[m.model] = { total, perChar: bytesToChars(state.chars, m.bits) };
      render();
    }
  };
}

// ---------- language model (in a worker) ----------

function setLMStatus(msg) { $("lmStatus").textContent = msg; }

function startLM() {
  const id = $("lmSelect").value;
  stopLM();
  state.lmModel = id;
  storage("entropy.lm", id);
  $("lmBtn").disabled = true;
  setLMStatus("Loading…");
  try {
    state.lm = new Worker("lm-worker.js", { type: "module" });
  } catch (e) {
    setLMStatus("Module workers are not supported in this browser");
    $("lmBtn").disabled = false;
    return;
  }
  state.lm.onmessage = onLMMessage;
  state.lm.onerror = (e) => lmFailed(e.message || "worker error");
  state.lm.postMessage({ type: "load", model: id });
}

function stopLM() {
  if (state.lm) state.lm.terminate();
  state.lm = null;
  state.lmReady = state.lmBusy = false;
  state.lmGen = -1;
  delete state.results.lm;
}

function lmFailed(message) {
  setLMStatus("Failed: " + message);
  const ready = state.lmReady;
  state.lmBusy = false;
  if (!ready) stopLM();
  $("lmBtn").hidden = false;
  $("lmBtn").disabled = false;
  $("lmBtn").textContent = "Retry";
}

function onLMMessage(e) {
  const m = e.data;
  if (m.type === "progress") {
    setLMStatus(m.total ? `${fmtMB(m.loaded)} / ${fmtMB(m.total)}` : "Loading…");
  } else if (m.type === "ready") {
    state.lmReady = true;
    state.device = m.device === "webgpu" ? "GPU" : "CPU";
    $("lmBtn").hidden = true;
    setLMStatus("");
    runLM();
  } else if (m.type === "runProgress") {
    if (m.gen === state.gen) setLMStatus(`${Math.round((100 * m.done) / Math.max(1, m.total))}% on ${state.device}`);
  } else if (m.type === "result") {
    state.lmBusy = false;
    if (m.gen === state.gen) {
      setLMStatus(`${m.tokens.toLocaleString()} tokens, ${state.device}`);
      state.results.lm = { total: m.total, perChar: lmPerChar(m.groups) };
      state.lmGen = m.gen;
      render();
    } else {
      runLM();
    }
  } else if (m.type === "error") {
    lmFailed(m.message);
  }
}

// The worker sends [charCount, bits] groups; spread each group's bits over its characters.
function lmPerChar(groups) {
  const out = new Float64Array(state.chars.length);
  let i = 0;
  for (const [len, bits] of groups) {
    for (let k = 0; k < len && i < out.length; k++) out[i++] = bits / len;
  }
  return out;
}

function runLM() {
  if (!state.lmReady || state.lmBusy || state.lmGen === state.gen) return;
  if (!state.text) {
    state.lmGen = state.gen;
    setLMStatus("");
    return;
  }
  state.lmBusy = true;
  setLMStatus(`Running on ${state.device}…`);
  state.lm.postMessage({ type: "run", text: state.text, gen: state.gen });
}

// ---------- update + render ----------

let debounce = 0;
function onInput() {
  clearTimeout(debounce);
  debounce = setTimeout(analyze, 250);
}

async function analyze() {
  const text = $("text").value;
  if (text === state.text && state.gen > 0) return;
  const gen = ++state.gen;
  state.text = text;
  state.chars = Array.from(text);
  const bytes = new TextEncoder().encode(text);
  state.bytes = bytes.length;
  state.results = {};
  if (state.chars.length) {
    state.results.unigram = unigram(state.chars);
    state.ngram.postMessage({ bytes, gen });
  }
  runLM();
  render();
  if (state.chars.length) {
    const d = await deflate(bytes);
    if (gen !== state.gen) return;
    state.results.deflate = d;
    render();
  }
}

function fmtBits(b) {
  if (b == null) return "";
  if (b >= 1e6) return (b / 1e6).toFixed(2) + "M";
  return Math.round(b).toLocaleString();
}
function fmtRate(r) { return r == null || !isFinite(r) ? "" : r.toFixed(2); }
function fmtMB(b) { return (b / 1048576).toFixed(0) + " MB"; }

function render() {
  const n = state.chars.length;
  const r = state.results;
  $("nChars").textContent = n.toLocaleString();
  $("nBytes").textContent = n ? `${state.bytes.toLocaleString()} bytes UTF-8` : "";

  for (const id of ["lm", "ngram", "local", "deflate", "unigram"]) {
    const row = $("row-" + id);
    const res = r[id];
    row.querySelector(".rate").textContent = res && n ? fmtRate(res.total / n) : "";
    row.querySelector(".total").textContent = res && n ? fmtBits(res.total) : "";
  }
  $("row-shannon").querySelector(".total").textContent =
    n ? `${fmtBits(0.6 * n)}–${fmtBits(1.3 * n)}` : "";

  let best = null;
  for (const k of Object.keys(CODES)) {
    if (r[k] && (!best || r[k].total < r[best].total)) best = k;
  }
  for (const k of Object.keys(CODES)) $("row-" + k).classList.toggle("best", k === best && n > 0);
  const name = best === "lm" ? $("lmSelect").selectedOptions[0].dataset.name : CODES[best];
  $("estBits").textContent = best && n ? fmtBits(r[best].total) + " bits" : "–";
  $("estModel").textContent = best && n ? name : "";
  $("estRate").textContent = best && n ? fmtRate(r[best].total / n) : "–";

  for (const input of document.querySelectorAll("input[name=heatModel]")) {
    input.disabled = !(r[input.value] && r[input.value].perChar);
  }
  renderHeat();
}

function heatModel() {
  const checked = document.querySelector("input[name=heatModel]:checked");
  if (!checked.disabled) return checked.value;
  const first = document.querySelector("input[name=heatModel]:not(:disabled)");
  if (!first) return null;
  first.checked = true;
  return first.value;
}

function bucket(b) {
  let i = 0;
  while (b >= BUCKETS[i]) i++;
  return i;
}

let heatKey = null;
function renderHeat() {
  const n = state.chars.length;
  $("heatSection").hidden = n === 0;
  const model = heatModel();
  const res = model && state.results[model];
  const key = res ? res : null;
  if (key === heatKey) return; // same result object already drawn
  heatKey = key;
  const heat = $("heat");
  heat.textContent = "";
  $("heatNote").textContent = "";
  if (!n || !res) return;
  const per = res.perChar;
  const m = Math.min(n, HEAT_MAX_CHARS);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < m; i++) {
    const span = document.createElement("span");
    span.className = "b" + bucket(per[i]);
    span.textContent = state.chars[i];
    span.dataset.i = i;
    frag.appendChild(span);
  }
  heat.appendChild(frag);
  heat.dataset.model = model;
  if (n > m) $("heatNote").textContent = `First ${m.toLocaleString()} of ${n.toLocaleString()} characters`;
}

function describeChar(c) {
  if (c === "\n") return "newline";
  if (c === " ") return "space";
  if (c === "\t") return "tab";
  return `“${c}”`;
}

function init() {
  const legend = $("legend");
  BUCKET_LABELS.forEach((l, i) => {
    const s = document.createElement("span");
    s.className = "b" + i;
    s.textContent = l;
    legend.appendChild(s);
  });
  legend.insertAdjacentHTML("beforeend", '<span class="muted">bits</span>');

  const saved = storage("entropy.lm");
  if (saved && $("lmSelect").querySelector(`option[value="${CSS.escape(saved)}"]`)) $("lmSelect").value = saved;

  $("text").addEventListener("input", onInput);
  $("sampleBtn").addEventListener("click", () => { $("text").value = SAMPLE; analyze(); });
  $("lmBtn").addEventListener("click", startLM);
  $("lmSelect").addEventListener("change", () => {
    if (state.lm || $("lmBtn").textContent === "Retry") {
      stopLM();
      startLM();
      render();
    }
  });
  for (const r of document.querySelectorAll("input[name=heatModel]")) {
    r.addEventListener("change", () => { heatKey = null; renderHeat(); });
  }

  const heat = $("heat");
  heat.addEventListener("mouseover", (e) => {
    const i = e.target.dataset && e.target.dataset.i;
    const res = state.results[heat.dataset.model];
    if (i == null || !res) return;
    $("hover").textContent = `${describeChar(state.chars[i])}  ${res.perChar[i].toFixed(2)} bits`;
  });
  heat.addEventListener("mouseleave", () => { $("hover").textContent = ""; });

  startNgram();
  analyze();
}

init();
