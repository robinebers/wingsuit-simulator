/** CPU decoders that the workers run. Pure functions, no DOM. */

/** Unpacks gzip. Data that a server or the browser has unpacked already passes through unchanged. */
export async function gunzip(data: ArrayBuffer, expected?: number): Promise<Uint8Array<ArrayBuffer>> {
  const head = new Uint8Array(data, 0, Math.min(2, data.byteLength));
  if (head[0] !== 0x1f || head[1] !== 0x8b) return new Uint8Array(data);
  const stream = new DecompressionStream('gzip');
  const writer = stream.writable.getWriter();
  // Errors surface on the reading side as well, so the ones from the writer need no handling of their own.
  writer.write(data).catch(() => {});
  writer.close().catch(() => {});
  const reader = stream.readable.getReader();
  let out = new Uint8Array(expected ?? data.byteLength * 4);
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (size + value.length > out.length) {
      if (expected !== undefined) throw new Error(`unpacks to more than ${expected} bytes`);
      const bigger = new Uint8Array(Math.max(out.length * 2, size + value.length));
      bigger.set(out);
      out = bigger;
    }
    out.set(value, size);
    size += value.length;
  }
  if (expected !== undefined && size !== expected) throw new Error(`unpacks to ${size} bytes instead of ${expected}`);
  return size === out.length ? out : out.slice(0, size);
}

/** Renormalises a state of the entropy coder: below this it takes in the next 16 bits. */
const FULL = 1 << 15;

const STEPS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512];
/** Samples per side that share a step. */
const STEP_BLOCK = 16;
/** Every table has frequencies that add up to 1 << BITS. */
const BITS = 11;
/** Symbols from here on carry extra bits. */
const DIRECT = 20;
/** Weighted sum of the residuals around a sample, in steps, to the table for its own. */
const LIMITS = [1, 2, 3, 5, 8, 12, 18, 28, 48, 100];
const CONTEXT = Uint8Array.from({ length: 1024 }, (_, e) => LIMITS.filter((l) => e >= l).length);
const TABLES = LIMITS.length + 1 + STEPS.length;

/**
 * Unpacks a height tile of n x n samples (docs/assets/heights.md). Every sample is predicted from seven decoded neighbours, the
 * file has the differences in steps. Written for speed, with integers only: every machine gets the same bits.
 */
export function decodeHeights(file: ArrayBuffer, n: number): Uint16Array<ArrayBuffer> {
  const bytes = new Uint8Array(file);
  const words = new Uint16Array(file, 0, file.byteLength >> 1);
  const [a, b, c, d, e, f, g] = new Int16Array(file, 2, 7);
  const mask = (1 << BITS) - 1;
  // Per slot: symbol, slot minus the start of the symbol, frequency.
  const table = new Uint32Array(TABLES << BITS);
  let at = 16;
  for (let t = 0; t < TABLES; t++) {
    let k = t << BITS;
    const end = k + mask + 1;
    for (let s = 0, used = bytes[at++]; s < used; s++) {
      let count = bytes[at++];
      if (count & 128) count += (bytes[at++] << 7) - 128;
      for (let i = 0; i < count; i++) table[k++] = (count << 17) | (i << 6) | s;
    }
    if (k !== end) throw new Error('has a damaged table');
  }
  let w = (at + 1) >> 1;
  let x = (words[w] << 16) | words[w + 1];
  w += 2;

  const out = new Uint16Array(n * n);
  const row = new Int32Array(n + 1).fill(words[0]);
  const err = new Uint8Array(n + 1);
  const steps = new Uint8Array(n / STEP_BLOCK);
  for (let y = 0, o = 0; y < n; y++) {
    if (y % STEP_BLOCK === 0) {
      for (let i = 0, left = 0; i < steps.length; i++) {
        const t = table[((LIMITS.length + 1 + ((left + steps[i] + 1) >> 1)) << BITS) | (x & mask)];
        x = Math.imul(t >>> 17, x >>> BITS) + ((t >>> 6) & mask);
        if (x < FULL) x = (x << 16) | words[w++];
        steps[i] = left = t & 63;
      }
    }
    // Neighbours by compass direction, W2 is two to the west. Beyond the edge the row above repeats.
    let N = row[0], W = N, W2 = N, W3 = N, NW = N, NW2 = N, NW3 = N;
    let eN = err[0], eW = 0, eW2 = 0, eNW = 0;
    for (let i = 0, block = 0; block < steps.length; block++) {
      const step = STEPS[steps[block]];
      for (const end = i + STEP_BLOCK; i < end; i++) {
        const NE = row[i + 1], eNE = err[i + 1];
        const t = table[(CONTEXT[2 * (eW + eN) + eNW + eNE + eW2] << BITS) | (x & mask)];
        x = Math.imul(t >>> 17, x >>> BITS) + ((t >>> 6) & mask);
        if (x < FULL) x = (x << 16) | words[w++];
        let z = t & 63;
        if (z >= DIRECT) {
          const k = z - DIRECT + 2;
          z = (x & ((1 << k) - 1)) + (1 << k) + DIRECT - 4;
          x >>>= k;
          if (x < FULL) x = (x << 16) | words[w++];
        }
        const size = (z + 1) >> 1;
        const sum = Math.imul(W - N, a) + Math.imul(W2 - N, b) + Math.imul(W3 - N, c) + Math.imul(NW - N, d) + Math.imul(NW2 - N, e) + Math.imul(NW3 - N, f) + Math.imul(NE - N, g);
        const v = N + ((sum + 2048) >> 12) + Math.imul(z & 1 ? size : -size, step);
        eNW = eN; eN = eNE; eW2 = eW;
        err[i] = eW = size < 127 ? size : 127;
        NW3 = NW2; NW2 = NW; NW = N; N = NE; W3 = W2; W2 = W;
        row[i] = W = v;
        out[o++] = v;
      }
    }
    row[n] = row[n - 1];
    err[n] = err[n - 1];
  }
  // The encoder starts from exactly this state, so any damage on the way shows here.
  if (x !== FULL || w !== words.length) throw new Error('is damaged');
  return out;
}

const CLASS_BLOCK = 8;
const CLASS_BITS = 12;
/** Contexts: 4 questions for each of 8 patterns and 12 x 12 classes to the left and above, then questions about blocks, then numbers. */
const BLOCKS = 8 * 12 * 12 * 4;
const NUMBERS = BLOCKS + 32;

/**
 * Unpacks a tile of n x n surface classes (docs/assets/imagery.md): yes and no answers, each coded with a probability that is
 * learned on the way from the same question at places that looked the same.
 */
export function decodeClasses(file: ArrayBuffer, n: number): Uint8Array<ArrayBuffer> {
  const words = new Uint16Array(file, 0, file.byteLength >> 1);
  let x = (words[0] << 16) | words[1];
  let w = 2;
  const quick = new Uint16Array(NUMBERS + 16).fill(32768);
  const slow = new Uint16Array(NUMBERS + 16).fill(32768);
  const mask = (1 << CLASS_BITS) - 1;
  const ask = (c: number): boolean => {
    const a = quick[c], b = slow[c];
    const p = Math.max(1, (a + b) >> 5);
    const m = x & mask;
    const yes = m < p;
    if (yes) {
      x = Math.imul(p, x >>> CLASS_BITS) + m;
      quick[c] = a + ((65535 - a) >> 4);
      slow[c] = b + ((65535 - b) >> 7);
    } else {
      x = Math.imul(mask + 1 - p, x >>> CLASS_BITS) + m - p;
      quick[c] = a + (-a >> 4);
      slow[c] = b + (-b >> 7);
    }
    if (x < FULL) x = (x << 16) | words[w++];
    return yes;
  };
  const number = () => {
    let c = 1;
    while (c < 16) c = c * 2 + (ask(NUMBERS + c) ? 1 : 0);
    return c - 16;
  };

  // One more row above and one more column on both sides, all 0.
  const side = n + 2;
  const g = new Uint8Array(side * (n + 1));
  const m = n / CLASS_BLOCK;
  const flat = new Uint8Array(m + 1);
  for (let y = 0; y < n; y += CLASS_BLOCK) {
    for (let b = 0; b < m; b++) {
      const at = (y + 1) * side + 1 + b * CLASS_BLOCK;
      const c = BLOCKS + 8 * flat[b + 1] + 4 * flat[b];
      flat[b + 1] = ask(c) ? 1 : 0;
      if (!flat[b + 1]) continue;
      const v = ask(c + 1) ? g[at - side] : number();
      for (let j = 0; j < CLASS_BLOCK; j++) g.fill(v, at + j * side, at + j * side + CLASS_BLOCK);
    }
    for (let j = y; j < y + CLASS_BLOCK; j++) {
      const from = (j + 1) * side + 1;
      for (let b = 0; b < m; b++) {
        if (flat[b + 1]) continue;
        for (let i = from + b * CLASS_BLOCK, end = i + CLASS_BLOCK; i < end; i++) {
          const W = g[i - 1], N = g[i - side], NE = g[i - side + 1], NW = g[i - side - 1];
          const c = (((W === N ? 1 : 0) + (N === NE ? 2 : 0) + (NW === N ? 4 : 0)) * 144 + W * 12 + N) * 4;
          g[i] = ask(c) ? W : N !== W && ask(c + 1) ? N : NE !== W && NE !== N && ask(c + 2) ? NE : number();
        }
      }
    }
  }
  if (x !== FULL || w !== words.length) throw new Error('is damaged');
  const out = new Uint8Array(n * n);
  for (let j = 0; j < n; j++) out.set(g.subarray((j + 1) * side + 1, (j + 1) * side + 1 + n), j * n);
  return out;
}

/** Two classes per byte, the western one in the low half. Rows have an even length. */
export function packClasses(v: Uint8Array): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(v.length >> 1);
  for (let o = 0, i = 0; o < out.length; o++, i += 2) out[o] = v[i] | (v[i + 1] << 4);
  return out;
}

/** The class of sample `i` in what packClasses() has made. */
export const classIn = (packed: Uint8Array, i: number): number => (packed[i >> 1] >> ((i & 1) << 2)) & 15;

/** Lowest and highest value of a height raster, metres. */
export type Range = readonly [min: number, max: number];

/** The next coarser level from a tile: the mean of 2 x 2 heights, in the units of that level. */
export function halveHeights(v: Uint16Array, n: number, from: Range, to: Range): Uint16Array<ArrayBuffer> {
  const h = n / 2;
  const out = new Uint16Array(h * h);
  const scale = from[1] - from[0];
  const divisor = 4 * (to[1] - to[0]);
  const base = (from[0] - to[0]) * 65535 * 4 + divisor / 2;
  for (let y = 0, o = 0; y < h; y++) {
    for (let x = 0, i = 2 * y * n; x < h; x++, i += 2) out[o++] = (base + (v[i] + v[i + 1] + v[i + n] + v[i + n + 1]) * scale) / divisor;
  }
  return out;
}

/** The next coarser level from a tile of classes: one of 2 x 2. */
export function halveClasses(v: Uint8Array, n: number): Uint8Array<ArrayBuffer> {
  const h = n / 2;
  const out = new Uint8Array(h * h);
  for (let y = 0, o = 0; y < h; y++) for (let x = 0; x < h; x++) out[o++] = v[(2 * y + 1) * n + 2 * x + 1];
  return out;
}
