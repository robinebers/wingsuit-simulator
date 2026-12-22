/** 32 bit floats to 16 bit floats for texture uploads. Values below the smallest normal become zero. */
export function toHalf(data: Float32Array): Uint16Array<ArrayBuffer> {
  const bits = new Uint32Array(data.buffer, data.byteOffset, data.length);
  const out = new Uint16Array(data.length);
  for (let i = 0; i < out.length; i++) {
    const b = bits[i];
    const e = ((b >>> 23) & 255) - 112;
    const sign = (b >>> 16) & 0x8000;
    out[i] = e <= 0 ? sign : e >= 31 ? sign | 0x7bff : sign | (e << 10) | ((b >>> 13) & 1023);
  }
  return out;
}
