/** In-place complex FFT, radix 2. Used by the reverb on the audio thread and by the worker that prepares its kernels. */
export class Fft {
  private readonly cos: Float64Array;
  private readonly sin: Float64Array;
  private readonly swap: Uint32Array;
  constructor(readonly size: number) {
    const half = size >> 1;
    this.cos = new Float64Array(half);
    this.sin = new Float64Array(half);
    for (let i = 0; i < half; i++) {
      this.cos[i] = Math.cos((2 * Math.PI * i) / size);
      this.sin[i] = -Math.sin((2 * Math.PI * i) / size);
    }
    const bits = Math.log2(size);
    const pairs: number[] = [];
    for (let i = 0; i < size; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      if (r > i) pairs.push(i, r);
    }
    this.swap = Uint32Array.from(pairs);
  }

  forward(re: Float64Array, im: Float64Array): void {
    const { size, cos, sin, swap } = this;
    for (let i = 0; i < swap.length; i += 2) {
      const a = swap[i];
      const b = swap[i + 1];
      const r = re[a];
      const m = im[a];
      re[a] = re[b];
      im[a] = im[b];
      re[b] = r;
      im[b] = m;
    }
    for (let half = 1; half < size; half <<= 1) {
      const stride = size / (half << 1);
      for (let start = 0; start < size; start += half << 1) {
        for (let k = 0, t = 0; k < half; k++, t += stride) {
          const i = start + k;
          const j = i + half;
          const c = cos[t];
          const s = sin[t];
          const xr = re[j] * c - im[j] * s;
          const xi = re[j] * s + im[j] * c;
          re[j] = re[i] - xr;
          im[j] = im[i] - xi;
          re[i] = re[i] + xr;
          im[i] = im[i] + xi;
        }
      }
    }
  }

  /** Unscaled inverse: divide by size yourself. */
  inverse(re: Float64Array, im: Float64Array): void {
    this.forward(im, re);
  }
}
