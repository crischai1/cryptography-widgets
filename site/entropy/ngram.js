"use strict";
// Byte-level n-gram language model with interpolated absolute discounting.
//
//   P_k(s | ctx) = (max(c(ctx s) - D, 0) + D * d(ctx) * P_{k-1}(s | shorter ctx)) / T(ctx)
//
// with P_{-1} uniform over 256 bytes, c the n-gram count, T the context count and
// d the number of distinct bytes seen after the context. That sums to 1 over the
// 256 bytes without enumerating them, so every step is a few hash lookups.
//
// A model can be primed (counts from a corpus, frozen) and then adapts to the
// text being scored through an overlay that is cleared between texts.

const NG_TAG = 281474976710656; // 2^48: keys are value + length * 2^48, exact in a double

class CountTable {
  constructor(bits = 16) { this.alloc(1 << bits); }
  alloc(cap) {
    this.cap = cap;
    this.mask = cap - 1;
    this.keys = new Float64Array(cap).fill(-1);
    this.vals = new Int32Array(cap);
    this.size = 0;
  }
  slot(k) {
    const lo = k % 4294967296, hi = (k - lo) / 4294967296;
    let h = Math.imul(lo | 0, 0x9e3779b1) ^ Math.imul(hi | 0, 0x85ebca6b);
    h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12;
    let i = h & this.mask;
    const keys = this.keys;
    while (keys[i] !== -1 && keys[i] !== k) i = (i + 1) & this.mask;
    return i;
  }
  get(k) {
    const i = this.slot(k);
    return this.keys[i] === k ? this.vals[i] : 0;
  }
  add(k) { // returns the new count
    let i = this.slot(k);
    if (this.keys[i] !== k) {
      if ((this.size + 1) * 2 > this.cap) { this.grow(); i = this.slot(k); }
      this.keys[i] = k;
      this.size++;
    }
    return ++this.vals[i];
  }
  grow() {
    const { keys, vals, cap } = this;
    this.alloc(cap * 2);
    for (let j = 0; j < cap; j++) {
      if (keys[j] !== -1) {
        const i = this.slot(keys[j]);
        this.keys[i] = keys[j];
        this.vals[i] = vals[j];
        this.size++;
      }
    }
  }
}

class NGram {
  constructor(maxOrder = 5, discount = [0.6, 0.7, 0.75, 0.8, 0.8, 0.8], overWeight = 2) {
    this.maxOrder = maxOrder;
    this.W = overWeight; // weight of the scored text's own counts against the primed ones
    this.D = discount;
    this.base = this.tables();
    this.over = null;
  }
  tables() { return { c: new CountTable(), t: new CountTable(), d: new CountTable() }; }

  count(name, k) {
    if (!this.over) return this.base[name].get(k);
    const o = this.over[name].get(k);
    return this.base[name].get(k) + (name === "d" ? o : this.W * o);
  }

  // Add the n-grams ending at bytes[i] to `into`.
  update(bytes, i, into) {
    let ctx = 0, mul = 1;
    const top = Math.min(this.maxOrder, i);
    const sym = bytes[i];
    for (let k = 0; k <= top; k++) {
      if (k > 0) { ctx += bytes[i - k] * mul; mul *= 256; }
      const ck = ctx + k * NG_TAG;
      const gk = ctx * 256 + sym + (k + 1) * NG_TAG;
      if (into.c.add(gk) === 1 && (into === this.base || this.base.c.get(gk) === 0)) into.d.add(ck);
      into.t.add(ck);
    }
  }

  // Bits to code bytes[i] given everything before it.
  bits(bytes, i) {
    let p = 1 / 256, ctx = 0, mul = 1;
    const top = Math.min(this.maxOrder, i);
    const sym = bytes[i];
    for (let k = 0; k <= top; k++) {
      if (k > 0) { ctx += bytes[i - k] * mul; mul *= 256; }
      const ck = ctx + k * NG_TAG;
      const t = this.count("t", ck);
      if (t === 0) break;
      const D = this.D[k];
      const c = this.count("c", ctx * 256 + sym + (k + 1) * NG_TAG);
      p = (Math.max(c - D, 0) + D * this.count("d", ck) * p) / t;
    }
    return -Math.log2(p);
  }

  prime(bytes) {
    for (let i = 0; i < bytes.length; i++) this.update(bytes, i, this.base);
  }

  // Per-byte bits for a text, learning from it as it goes.
  score(bytes) {
    this.over = this.tables();
    const out = new Float64Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) {
      out[i] = this.bits(bytes, i);
      this.update(bytes, i, this.over);
    }
    this.over = null;
    return out;
  }
}
