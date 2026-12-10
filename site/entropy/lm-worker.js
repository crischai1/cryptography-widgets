// Language-model surprisal of a text, in bits. A module worker, so the page stays
// responsive. Models come from the Hugging Face hub and the browser caches them.
// Uses WebGPU when the browser has it, else WebAssembly on the CPU.
import {
  AutoTokenizer,
  AutoModelForCausalLM,
  Tensor,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

// q4 is 4-bit weights with float activations. The q8 builds quantize activations
// per forward pass, which skews the scores with the chunk length. SmolLM2 360M's
// q4f16 build fails on WebGPU, and Qwen2.5 0.5B scored worse than SmolLM2 360M
// at twice the download, so it isn't offered.
const MODELS = {
  "smollm2-135m": { repo: "onnx-community/SmolLM2-135M-ONNX", gpu: "q4f16", cpu: "q4" },
  "smollm2-360m": { repo: "onnx-community/SmolLM2-360M-ONNX", gpu: "q4", cpu: "q4" },
};
const MAX_CONTEXT = 1024;      // tokens of history kept in the KV cache
const KEEP = 512;              // history re-read after the cache is reset
const LOGITS_BUDGET = 64e6;    // bytes of logits per forward pass

let tokenizer = null;
let model = null;
let device = null;

const files = new Map();
function onProgress(p) {
  if (p.status === "progress" && p.total) {
    files.set(p.file, [p.loaded, p.total]);
    let loaded = 0, total = 0;
    for (const [l, t] of files.values()) { loaded += l; total += t; }
    postMessage({ type: "progress", loaded, total });
  }
}

async function load(id, allowGpu) {
  const spec = MODELS[id];
  if (!spec) throw new Error("unknown model " + id);
  tokenizer = await AutoTokenizer.from_pretrained(spec.repo);
  let gpuError = null;
  if (allowGpu && self.navigator.gpu && (await self.navigator.gpu.requestAdapter().catch(() => null))) {
    try {
      model = await AutoModelForCausalLM.from_pretrained(spec.repo, {
        dtype: spec.gpu, device: "webgpu", progress_callback: onProgress,
      });
      device = "webgpu";
      // Some builds load on WebGPU but fail to run; find out now.
      const out = await model({ input_ids: int64([startToken()]), attention_mask: int64([1]) });
      if (!Number.isFinite(out.logits.data[0])) throw new Error("non-finite logits");
    } catch (e) {
      model?.dispose?.();
      model = null;
      gpuError = e;
    }
  }
  if (!model) {
    if (!spec.cpu) throw gpuError || new Error("this model needs WebGPU");
    files.clear();
    model = await AutoModelForCausalLM.from_pretrained(spec.repo, {
      dtype: spec.cpu, device: "wasm", progress_callback: onProgress,
    });
    device = "wasm";
  }
  postMessage({ type: "ready", device });
}

function int64(ids) {
  return new Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
}

function dispose(past) {
  if (past) for (const t of Object.values(past)) t.dispose?.();
}

function startToken() {
  const c = model.config;
  const id = c.bos_token_id ?? c.eos_token_id;
  return Array.isArray(id) ? id[0] : id;
}

async function run(text, gen) {
  const ids = tokenizer.encode(text, { add_special_tokens: false });
  const all = [startToken(), ...ids];
  const bits = new Float64Array(ids.length);
  const V = model.config.vocab_size;
  const chunk = Math.max(16, Math.min(512, Math.floor(LOGITS_BUDGET / (4 * V))));

  // Feed all[feed..end) and score all[feed+1..end+1) from the returned logits,
  // carrying the KV cache so each token sees up to MAX_CONTEXT tokens of history.
  let past = null, pastLen = 0, feed = 0, scored = 0;
  while (feed < all.length - 1) {
    if (pastLen + chunk > MAX_CONTEXT) {
      dispose(past);
      past = null; pastLen = 0;
      feed = Math.max(0, feed - KEEP);
    }
    const end = Math.min(all.length - 1, feed + chunk, feed + MAX_CONTEXT - pastLen);
    const slice = all.slice(feed, end);
    const inputs = {
      input_ids: int64(slice),
      attention_mask: int64(new Array(pastLen + slice.length).fill(1)),
    };
    if (past) inputs.past_key_values = past;
    const out = await model(inputs);
    const logits = out.logits.data;
    for (let j = 0; j < slice.length; j++) {
      const t = feed + j; // logits row j predicts all[t + 1] = ids[t]
      if (t < scored) continue;
      const off = j * V;
      let max = -Infinity;
      for (let v = 0; v < V; v++) if (logits[off + v] > max) max = logits[off + v];
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(logits[off + v] - max);
      bits[t] = (max + Math.log(sum) - logits[off + all[t + 1]]) / Math.LN2;
    }
    out.logits.dispose?.();
    dispose(past);
    past = {};
    for (const k in out) if (k.startsWith("present")) past[k.replace("present", "past_key_values")] = out[k];
    pastLen += slice.length;
    feed = end;
    scored = Math.max(scored, end);
    postMessage({ type: "runProgress", gen, done: scored, total: ids.length });
  }
  dispose(past);

  // Map tokens back to characters. A byte-level token can end mid-character,
  // so merge tokens until the group decodes cleanly.
  const groups = [];
  let group = [], groupBits = 0, decodedAll = "";
  for (let t = 0; t < ids.length; t++) {
    group.push(ids[t]);
    groupBits += bits[t];
    const s = tokenizer.decode(group, { skip_special_tokens: false, clean_up_tokenization_spaces: false });
    if (!s.includes("�") || t === ids.length - 1) {
      groups.push([Array.from(s).length, groupBits]);
      decodedAll += s;
      group = []; groupBits = 0;
    }
  }
  const total = bits.reduce((a, b) => a + b, 0);
  // If the decode didn't round-trip, spread the total evenly instead.
  const n = Array.from(text).length;
  const clean = decodedAll === text ? groups : [[n, total]];
  postMessage({ type: "result", gen, total, tokens: ids.length, groups: clean });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") await load(m.model, m.gpu !== false);
    else if (m.type === "run") await run(m.text, m.gen);
  } catch (err) {
    postMessage({ type: "error", message: String((err && err.message) || err) });
  }
};
