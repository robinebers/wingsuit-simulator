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

/**
 * Undoes the predictor of a .hz tile of n x n samples: low byte plane, high byte plane, zigzag, and the difference to
 * left + up - upleft. Summing the differences along a row gives the change against the row above.
 */
export function decodeHeights(planes: Uint8Array, n: number): Uint16Array<ArrayBuffer> {
  const high = n * n;
  if (planes.length !== high * 2) throw new Error(`has ${planes.length} bytes instead of ${high * 2}`);
  const out = new Uint16Array(high);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const z = planes[i] | (planes[high + i] << 8);
    sum += (z >>> 1) ^ -(z & 1);
    out[i] = sum;
  }
  for (let i = n; i < high;) {
    sum = 0;
    for (const end = i + n; i < end; i++) {
      const z = planes[i] | (planes[high + i] << 8);
      sum += (z >>> 1) ^ -(z & 1);
      out[i] = out[i - n] + sum;
    }
  }
  return out;
}
