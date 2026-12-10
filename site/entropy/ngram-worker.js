// Scores texts with two n-gram models: one primed on corpus.txt (public-domain
// books) and one that starts from nothing and learns only from the text.
importScripts("ngram.js");

let primed = null;
const pending = [];

fetch("corpus.txt")
  .then((r) => {
    if (!r.ok) throw new Error("corpus " + r.status);
    return r.arrayBuffer();
  })
  .then((buf) => {
    const m = new NGram();
    m.prime(new Uint8Array(buf));
    primed = m;
    postMessage({ type: "primed", bytes: buf.byteLength });
    while (pending.length) score(pending.shift(), true);
  })
  .catch((e) => postMessage({ type: "error", message: String(e.message || e) }));

function score({ bytes, gen }, primedOnly) {
  if (!primedOnly) postMessage({ type: "result", model: "local", gen, bits: new NGram(5, undefined, 1).score(bytes) });
  if (primed) postMessage({ type: "result", model: "ngram", gen, bits: primed.score(bytes) });
  else pending.splice(0, pending.length, { bytes, gen });
}

onmessage = (e) => score(e.data, false);
