// fx.hpp: saturation, dynamics, modulation, delays, synthesised reverbs, ducking, metering and limiting.
#pragma once
#include "dsp.hpp"

// ---------------------------------------------------------------- saturation (all 4x oversampled)
inline float fastTanh(float x) {
  x = clampf(x, -4.97f, 4.97f);
  float x2 = x * x;
  return x * (135135.f + x2 * (17325.f + x2 * (378.f + x2))) / (135135.f + x2 * (62370.f + x2 * (3150.f + x2 * 28.f)));
}
// Tube-like drive. bias adds even harmonics, mix blends the dry signal back.
inline void drive(Buf& x, float amount, float bias = 0.f, float mix = 1.f) {
  float dcOff = fastTanh(bias), norm = 1.f / std::max(0.2f, fastTanh(amount * 0.7f + bias) - dcOff) * 0.7f;
  oversample<4>(x, [=](float* d, int n) {
    for (int i = 0; i < n; i++) {
      float w = (fastTanh(d[i] * amount + bias) - dcOff) * norm;
      d[i] = d[i] * (1.f - mix) + w * mix;
    }
  });
  if (bias != 0.f) {
    Biquad h = Biquad::hp(12, 0.7071);
    for (auto& v : x) v = h.tick(v);
  }
}
inline void drive(St& s, float amount, float bias = 0.f, float mix = 1.f) {
  drive(s.L, amount, bias, mix), drive(s.R, amount, bias, mix);
}
// Transparent below knee * ceil, then bends smoothly into the ceiling.
inline void softClip(Buf& x, float ceilDb, float knee = 0.7f) {
  float c = db(ceilDb), k = knee * c, w = c - k;
  oversample<4>(x, [=](float* d, int n) {
    for (int i = 0; i < n; i++) {
      float a = std::fabs(d[i]);
      if (a > k) {
        float y = k + w * fastTanh((a - k) / w);
        d[i] = d[i] < 0 ? -y : y;
      }
    }
  });
}
inline void softClip(St& s, float ceilDb, float knee = 0.7f) { softClip(s.L, ceilDb, knee), softClip(s.R, ceilDb, knee); }

// ---------------------------------------------------------------- dynamics
struct Comp {
  float thr = -18, ratio = 3, knee = 6, atk = 10, rel = 120, makeup = 0, mix = 1, keyHp = 0;
};
inline void compress(St& x, const Comp& c, const St* key = nullptr) {
  const St& k = key ? *key : x;
  size_t n = x.size();
  Biquad hl = Biquad::hp(std::max(10.f, c.keyHp), 0.7071), hr = hl;
  float ca = 1.f - std::exp(-1.f / (c.atk * SR * 0.001f)), cr = 1.f - std::exp(-1.f / (c.rel * SR * 0.001f));
  float g = 0, mk = db(c.makeup), sl = 1.f / c.ratio - 1.f;
  for (size_t i = 0; i < n; i++) {
    float l = k.L[i], r = k.R[i];
    if (c.keyHp > 0) l = hl.tick(l), r = hr.tick(r);
    float lev = 20.f * std::log10(std::max(std::fabs(l), std::fabs(r)) + 1e-7f), o = lev - c.thr, t;
    if (o <= -c.knee * 0.5f)
      t = 0;
    else if (o >= c.knee * 0.5f)
      t = sl * o;
    else
      t = sl * (o + c.knee * 0.5f) * (o + c.knee * 0.5f) / (2.f * c.knee);
    g += (t - g) * (t < g ? ca : cr);
    float a = std::exp(g * 0.115129f) * mk * c.mix + (1.f - c.mix);
    x.L[i] *= a, x.R[i] *= a;
  }
}

// Three band upward and downward compression, the dense modern "OTT" texture. depth 0..1.
inline void ott(St& x, float depth, float f1 = 160, float f2 = 2500, std::array<float, 3> bandGain = {0, 0, 0}) {
  St b[3];
  Buf r;
  for (int ch = 0; ch < 2; ch++) {
    Buf& s = ch ? x.R : x.L;
    Buf& lo = ch ? b[0].R : b[0].L;
    Buf& mi = ch ? b[1].R : b[1].L;
    Buf& hi = ch ? b[2].R : b[2].L;
    lr4(s, f1, lo, r);
    lr4ap(lo, f2);
    lr4(r, f2, mi, hi);
  }
  const float thrD[3] = {-20, -22, -26}, thrU[3] = {-32, -34, -38}, at[3] = {18, 9, 5}, re[3] = {160, 120, 90};
  size_t n = x.size();
  std::fill(x.L.begin(), x.L.end(), 0.f), std::fill(x.R.begin(), x.R.end(), 0.f);
  for (int k = 0; k < 3; k++) {
    float ca = 1.f - std::exp(-1.f / (at[k] * SR * 0.001f)), cr = 1.f - std::exp(-1.f / (re[k] * SR * 0.001f));
    float e = 0, g = 0, mk = db(bandGain[k]);
    for (size_t i = 0; i < n; i++) {
      float p = std::max(b[k].L[i] * b[k].L[i], b[k].R[i] * b[k].R[i]);
      e += (p - e) * (p > e ? ca : cr);
      if ((i & 7) == 0) {
        float lev = 10.f * std::log10(e + 1e-10f);
        g = 0;
        if (lev > thrD[k]) g = (thrD[k] - lev) * 0.72f;
        if (lev < thrU[k]) g = std::min(14.f, (thrU[k] - lev) * 0.55f) * smooth01((lev + 78.f) / 22.f);
        g = std::exp(g * depth * 0.115129f) * mk;
      }
      x.L[i] += b[k].L[i] * g, x.R[i] += b[k].R[i] * g;
    }
  }
}

// attack and sustain in dB at full effect
inline void transient(St& x, float attackDb, float sustainDb) {
  float ef = 0, es = 0;
  float cfA = 1.f - std::exp(-1.f / (0.0006f * SR)), cfR = 1.f - std::exp(-1.f / (0.030f * SR));
  float csA = 1.f - std::exp(-1.f / (0.018f * SR)), csR = 1.f - std::exp(-1.f / (0.160f * SR));
  for (size_t i = 0; i < x.size(); i++) {
    float a = std::max(std::fabs(x.L[i]), std::fabs(x.R[i])) + 1e-6f;
    ef += (a - ef) * (a > ef ? cfA : cfR);
    es += (a - es) * (a > es ? csA : csR);
    float d = clampf(std::log2(ef / es), -2.f, 2.f);
    float g = d > 0 ? d * 0.5f * attackDb : -d * 0.5f * sustainDb;
    float m = std::exp(g * 0.115129f);
    x.L[i] *= m, x.R[i] *= m;
  }
}

// ---------------------------------------------------------------- stereo tools
inline void width(St& x, float w) {
  for (size_t i = 0; i < x.size(); i++) {
    float m = 0.5f * (x.L[i] + x.R[i]), s = 0.5f * (x.L[i] - x.R[i]) * w;
    x.L[i] = m + s, x.R[i] = m - s;
  }
}
inline void monoLow(St& x, float fc) {  // removes the side signal below fc
  Biquad a = Biquad::hp(fc, 0.5412), b = Biquad::hp(fc, 1.3066);
  for (size_t i = 0; i < x.size(); i++) {
    float m = 0.5f * (x.L[i] + x.R[i]), s = b.tick(a.tick(0.5f * (x.L[i] - x.R[i])));
    x.L[i] = m + s, x.R[i] = m - s;
  }
}

// ---------------------------------------------------------------- modulation
inline void chorus(St& x, float rate, float depthMs, float baseMs, float mix, uint64_t seed = 3) {
  size_t n = x.size();
  Rng r(seed);
  float p0 = r.u();
  St y(n);
  const int V = 3;
  for (int ch = 0; ch < 2; ch++) {
    const Buf& in = ch ? x.R : x.L;
    Buf& out = ch ? y.R : y.L;
    for (int v = 0; v < V; v++) {
      float ph = p0 + v / float(V) + ch * 0.25f, inc = rate * (1.f + 0.13f * v) / SR;
      for (size_t i = 0; i < n; i++) {
        ph += inc;
        if (ph >= 1.f) ph -= 1.f;
        float d = (baseMs + depthMs * std::sin(TAU * ph)) * SR * 0.001f;
        long k = long(d);
        float f = d - k;
        long j = long(i) - k;
        if (j < 2) continue;
        float a = in[j + 1 < long(n) ? j + 1 : j], b = in[j], c = in[j - 1], e = in[j - 2];
        float c1 = 0.5f * (c - a), c2 = a - 2.5f * b + 2.f * c - 0.5f * e, c3 = 0.5f * (e - a) + 1.5f * (b - c);
        out[i] += (((c3 * f + c2) * f + c1) * f + b) * (1.f / V);
      }
    }
  }
  float dry = 1.f - 0.4f * mix;
  for (size_t i = 0; i < n; i++) x.L[i] = x.L[i] * dry + y.L[i] * mix, x.R[i] = x.R[i] * dry + y.R[i] * mix;
}

// ---------------------------------------------------------------- tempo delays
struct DelaySpec {
  double beats = 0.75;
  float fb = 0.42f, lp = 5200, hp = 320, spread = 1.f;
  double beatsR = 0;  // 0: ping-pong, otherwise independent right time
};
inline void tempoDelay(const St& in, St& out, const DelaySpec& s) {
  size_t n = in.size();
  long tl = std::lround(s.beats * BEAT), tr = s.beatsR > 0 ? std::lround(s.beatsR * BEAT) : tl;
  Buf bl(n + 1), br(n + 1);
  Biquad l1 = Biquad::lp(s.lp, 0.7), l2 = l1, h1 = Biquad::hp(s.hp, 0.7), h2 = h1;
  bool pp = s.beatsR <= 0;
  for (size_t i = 0; i < n; i++) {
    float yl = long(i) >= tl ? bl[i - tl] : 0.f, yr = long(i) >= tr ? br[i - tr] : 0.f;
    float m = 0.5f * (in.L[i] + in.R[i]);
    float il = pp ? m + s.fb * yr : in.L[i] + s.fb * yl, ir = pp ? s.fb * 1.12f * yl : in.R[i] + s.fb * yr;
    bl[i] = fastTanh(h1.tick(l1.tick(il))), br[i] = fastTanh(h2.tick(l2.tick(ir)));
    float a = yl, b = yr, mm = 0.5f * (a + b), sd = 0.5f * (a - b) * s.spread;
    out.L[i] += mm + sd, out.R[i] += mm - sd;
  }
}

// ---------------------------------------------------------------- synthesised impulse responses
struct IrSpec {
  float len;                 // seconds
  std::array<float, 9> rt;   // decay times (RT60) at 63 125 250 500 1k 2k 4k 8k 16k
  float predelayMs = 0, buildMs = 4;
  int early = 16;            // number of early reflections
  float earlyDb = -2, earlySpanMs = 70;
  float lowCorr = 0.7f, highCorr = 0.05f;
  uint64_t seed = 1;
  std::vector<std::array<float, 4>> echoes;  // time s, gain dB, diffusion ms, low-pass Hz (distant rock walls)
};
inline void bandNoise(size_t n, uint64_t seed, std::array<Buf, 9>& out) {
  int lg = 12;
  while ((size_t(1) << lg) < n) lg++;
  size_t N = size_t(1) << lg;
  FFTSetup fs = FftPlan::get(lg);
  Rng r(seed);
  Buf t(N);
  for (auto& v : t) v = r.g();
  Buf Xr(N / 2), Xi(N / 2), Yr(N / 2), Yi(N / 2);
  DSPSplitComplex X{Xr.data(), Xi.data()}, Y{Yr.data(), Yi.data()};
  vDSP_ctoz((DSPComplex*)t.data(), 2, &X, 1, N / 2);
  vDSP_fft_zrip(fs, &X, 1, lg, FFT_FORWARD);
  for (int b = 0; b < 9; b++) {
    float c = std::log2(62.5f) + b;
    for (size_t k = 1; k < N / 2; k++) {
      float o = std::log2(float(k) * SR / N) - c;
      if (b == 0) o = std::max(o, 0.f);
      if (b == 8) o = std::min(o, 0.f);
      float w = std::fabs(o) >= 1.f ? 0.f : std::cos(PI * 0.5f * o);
      Yr[k] = Xr[k] * w * w, Yi[k] = Xi[k] * w * w;
    }
    Yr[0] = Yi[0] = 0;
    vDSP_fft_zrip(fs, &Y, 1, lg, FFT_INVERSE);
    vDSP_ztoc(&Y, 1, (DSPComplex*)t.data(), 2, N / 2);
    out[b].assign(t.begin(), t.begin() + n);
    for (auto& v : out[b]) v /= 2.f * N;
  }
}
inline St makeIr(const IrSpec& s) {
  size_t n = size_t(s.len * SR), pre = size_t(ms(s.predelayMs));
  std::array<Buf, 9> a, b;
  bandNoise(n, s.seed * 7 + 1, a), bandNoise(n, s.seed * 7 + 2, b);
  St ir(n + pre);
  for (int k = 0; k < 9; k++) {
    float corr = lerp(s.lowCorr, s.highCorr, smooth01((k - 1) / 4.f));
    float m = std::sqrt(0.5f * (1 + corr)), d = std::sqrt(0.5f * (1 - corr));
    float dec = std::exp(-6.9078f / (s.rt[k] * SR)), e = 1.f, bc = std::exp(-1.f / (s.buildMs * SR * 0.001f)), bu = 1.f;
    for (size_t i = 0; i < n; i++) {
      float g = e * (1.f - bu);
      float x = a[k][i], y = b[k][i];
      ir.L[pre + i] += g * (m * x + d * y), ir.R[pre + i] += g * (m * x - d * y);
      e *= dec, bu *= bc;
    }
  }
  // energy of the diffuse part sets the scale for early reflections and echoes
  double en = 0;
  for (size_t i = 0; i < ir.size(); i++) en += ir.L[i] * ir.L[i] + ir.R[i] * ir.R[i];
  float dif = std::sqrt(float(en) * 0.5f);
  Rng r(s.seed * 31 + 5);
  auto burst = [&](double at, float gain, float pan, float lpHz, int len) {
    float gl, gr;
    panGains(pan, gl, gr);
    Biquad l1 = Biquad::lp(lpHz, 0.6), l2 = l1;
    long p = std::lround(at * SR);
    float norm = 1.f / std::sqrt(float(std::max(1, len)) * 0.32f);
    for (int i = 0; i < len + 200; i++) {
      float env = i < len ? 0.5f - 0.5f * std::cos(TAU * (i + 0.5f) / len) : 0.f;
      float xl = l1.tick(len <= 2 ? (i == 0 ? 1.f : 0.f) : r.g() * env * norm);
      float xr = len <= 2 ? xl : l2.tick(r.g() * env * norm);
      if (p + i < long(ir.size())) ir.L[p + i] += gain * gl * xl, ir.R[p + i] += gain * gr * xr;
    }
  };
  float ge = dif * db(s.earlyDb) / std::sqrt(float(std::max(1, s.early)) * 0.45f);
  for (int i = 0; i < s.early; i++) {
    float x = (i + 0.3f + 0.6f * r.u()) / s.early;
    float t = std::pow(x, 0.75f) * s.earlySpanMs * 0.001f;
    burst(s.predelayMs * 0.0004 + t, ge * (1.f - 0.65f * x) * (r.u() < 0.5f ? -1.f : 1.f), r.bi() * 0.85f, 11000.f - 6500.f * x, 1);
  }
  for (auto& e : s.echoes)
    burst(e[0], dif * db(e[1]), r.bi() * 0.7f, e[3], std::max(8, int(e[2] * SR * 0.001f)));
  en = 0;
  for (size_t i = 0; i < ir.size(); i++) en += ir.L[i] * ir.L[i] + ir.R[i] * ir.R[i];
  ir.gain(1.f / std::sqrt(float(en) * 0.5f));
  fadeEdges(ir.L, 0, ms(60)), fadeEdges(ir.R, 0, ms(60));
  return ir;
}
inline St reverb(const St& in, const St& ir, float cross = 0.25f) {
  St x = in;
  for (size_t i = 0; i < x.size(); i++) {
    float l = x.L[i], r = x.R[i];
    x.L[i] = l + cross * r, x.R[i] = r + cross * l;
  }
  St y;
  y.L = convolve(x.L, ir.L), y.R = convolve(x.R, ir.R);
  return y;
}

// ---------------------------------------------------------------- sidechain ducking
struct Trig {
  double beat;
  float vel;
};
// 0 = untouched, 1 = fully ducked. Falls just before each trigger so transients land in a hole.
inline Buf duckEnv(const std::vector<Trig>& t, long t0, size_t n, float atkMs, float holdMs, float relMs, float shape = 1.6f) {
  Buf e(n, 0.f);
  long a = ms(atkMs), h = ms(holdMs), r = ms(relMs);
  for (auto& k : t) {
    long p = std::lround(k.beat * BEAT) - t0;
    for (long i = -a; i < h + r; i++) {
      long j = p + i;
      if (j < 0 || j >= long(n)) continue;
      float v = i < 0 ? 0.5f - 0.5f * std::cos(PI * float(i + a) / a) : (i < h ? 1.f : std::pow(0.5f + 0.5f * std::cos(PI * float(i - h) / r), shape));
      e[j] = std::max(e[j], v * k.vel);
    }
  }
  return e;
}
struct Duck {
  float lo = 0, mid = 0, hi = 0;  // depth in dB at full duck
  bool any() const { return lo != 0 || mid != 0 || hi != 0; }
};
inline void applyDuck(St& x, const Buf& e, const Duck& d) {
  if (!d.any()) return;
  size_t n = std::min(x.size(), e.size());
  if (d.lo == d.mid && d.mid == d.hi) {
    for (size_t i = 0; i < n; i++)
      if (e[i] > 0) {
        float g = std::exp(-0.115129f * d.lo * e[i]);
        x.L[i] *= g, x.R[i] *= g;
      }
    return;
  }
  for (int ch = 0; ch < 2; ch++) {
    Buf& s = ch ? x.R : x.L;
    Buf lo, r, mi, hi;
    lr4(s, 150, lo, r), lr4ap(lo, 2200), lr4(r, 2200, mi, hi);
    for (size_t i = 0; i < n; i++) {
      float k = -0.115129f * e[i];
      s[i] = lo[i] * std::exp(k * d.lo) + mi[i] * std::exp(k * d.mid) + hi[i] * std::exp(k * d.hi);
    }
  }
}

// ---------------------------------------------------------------- edits: tape stop and stutters
inline void tapeStop(St& x, long start, long len, float curve = 1.3f) {
  St src(size_t(len) + 8);
  for (long i = 0; i < long(src.size()); i++)
    if (start + i >= 0 && start + i < long(x.size())) src.L[i] = x.L[start + i], src.R[i] = x.R[start + i];
  double pos = 0;
  float zl = 0, zr = 0;
  for (long i = 0; i < len; i++) {
    float t = float(i) / len, rate = std::pow(1.f - t, curve);
    long k = long(pos);
    float f = float(pos - k);
    auto rd = [&](const Buf& b) { return k + 1 < long(b.size()) ? b[k] * (1 - f) + b[k + 1] * f : 0.f; };
    float c = 1.f - std::exp(-TAU * std::max(60.f, 16000.f * rate) / SR);
    zl += c * (rd(src.L) - zl), zr += c * (rd(src.R) - zr);
    float g = smooth01((1.f - t) * 4.f);
    long j = start + i;
    if (j >= 0 && j < long(x.size())) x.L[j] = zl * g, x.R[j] = zr * g;
    pos += rate;
  }
}
// Repeats the slice that begins at start. slices: lengths in beats, played one after another.
inline void stutter(St& x, long start, const std::vector<double>& slices, float decay = 1.f) {
  long maxLen = 0, total = 0;
  for (double s : slices) maxLen = std::max(maxLen, std::lround(s * BEAT)), total += std::lround(s * BEAT);
  St src(size_t(maxLen) + 1);
  for (long i = 0; i < maxLen; i++)
    if (start + i >= 0 && start + i < long(x.size())) src.L[i] = x.L[start + i], src.R[i] = x.R[start + i];
  long p = start;
  float g = 1;
  for (double s : slices) {
    long n = std::lround(s * BEAT), f = std::min(n / 4, ms(1.5));
    for (long i = 0; i < n; i++) {
      float e = 1;
      if (i < f && p != start) e = float(i) / f;
      if (n - i < f) e = std::min(e, float(n - i) / f);
      long j = p + i;
      if (j >= 0 && j < long(x.size())) x.L[j] = src.L[i] * e * g, x.R[j] = src.R[i] * e * g;
    }
    p += n, g *= decay;
  }
}

// ---------------------------------------------------------------- metering (ITU-R BS.1770)
inline void kWeight(Buf& x) {
  Biquad a, b;
  a.b0 = 1.53512485958697, a.b1 = -2.69169618940638, a.b2 = 1.19839281085285, a.a1 = -1.69065929318241, a.a2 = 0.73248077421585;
  b.b0 = 1, b.b1 = -2, b.b2 = 1, b.a1 = -1.99004745483398, b.a2 = 0.99007225036621;
  for (auto& v : x) v = b.tick(a.tick(v));
}
inline float lufs(const St& s, long from = 0, long to = -1) {
  if (to < 0) to = long(s.size());
  Buf l(s.L.begin() + from, s.L.begin() + to), r(s.R.begin() + from, s.R.begin() + to);
  kWeight(l), kWeight(r);
  long w = SR * 4 / 10, h = SR / 10;
  std::vector<double> z;
  for (long p = 0; p + w <= long(l.size()); p += h) {
    double e = 0;
    for (long i = 0; i < w; i++) e += double(l[p + i]) * l[p + i] + double(r[p + i]) * r[p + i];
    z.push_back(e / w);
  }
  auto gate = [&](double thr) {
    double a = 0;
    long c = 0;
    for (double e : z)
      if (-0.691 + 10 * std::log10(e + 1e-15) > thr) a += e, c++;
    return c ? -0.691 + 10 * std::log10(a / c) : -120.0;
  };
  double g1 = gate(-70);
  return float(gate(g1 - 10));
}
// Largest inter-sample magnitude around every sample, both channels.
inline Buf truePeakTrace(const St& s) {
  size_t n = s.size();
  Buf tp(n, 0.f);
  for (int ch = 0; ch < 2; ch++) {
    Buf x = ch ? s.R : s.L;
    size_t at = 0;
    // the callback sees the up-sampled signal with 16 samples of filter delay
    oversample<4>(x, [&](float* d, int m) {
      for (int i = 0; i < m; i += 4) {
        float p = std::max(std::max(std::fabs(d[i]), std::fabs(d[i + 1])), std::max(std::fabs(d[i + 2]), std::fabs(d[i + 3])));
        long j = long(at) - 16;
        if (j >= 0 && j < long(n)) tp[j] = std::max(tp[j], p);
        if (j + 1 >= 0 && j + 1 < long(n)) tp[j + 1] = std::max(tp[j + 1], p);
        at++;
      }
    });
  }
  return tp;
}

// Look-ahead limiter expressed as one gain curve, so it can be applied to every stem and the stems still sum exactly.
// alt is a second version of the mix that has to stay below the ceiling with the same gain.
inline Buf limiterGain(const St& x, float ceilDb, const St* alt = nullptr, float lookMs = 3.0f, float relFastMs = 45, float relSlowMs = 420) {
  size_t n = x.size();
  Buf tp = truePeakTrace(x), rq(n);
  if (alt) {
    Buf t2 = truePeakTrace(*alt);
    for (size_t i = 0; i < n; i++) tp[i] = std::max(tp[i], t2[i]);
  }
  float c = ceilDb;
  for (size_t i = 0; i < n; i++) rq[i] = std::min(0.f, c - a2db(tp[i]));
  // slow component carries sustained reduction so the fast part only has to deal with peaks
  float s = 0, ca = 1.f - std::exp(-1.f / (0.060f * SR)), cr = 1.f - std::exp(-1.f / (relSlowMs * SR * 0.001f));
  Buf slow(n);
  for (size_t i = 0; i < n; i++) {
    float t = rq[i] * 0.6f;
    s += (t - s) * (t < s ? ca : cr);
    slow[i] = s;
  }
  long La = ms(lookMs), half = La / 2;
  Buf m(n);
  std::vector<long> dq(n + 1);
  size_t qh = 0, qt = 0;
  for (long i = long(n) - 1; i >= 0; i--) {  // sliding minimum over [i, i + La]
    while (qt > qh && rq[dq[qt - 1]] >= rq[i]) qt--;
    dq[qt++] = i;
    while (dq[qh] > i + La) qh++;
    m[i] = rq[dq[qh]];
  }
  float f = 0, crf = 1.f - std::exp(-1.f / (relFastMs * SR * 0.001f));
  for (size_t i = 0; i < n; i++) {
    float t = std::min(0.f, m[i] - slow[i]);
    f = t < f ? t : f + (t - f) * crf;
    m[i] = std::min(slow[i] + f, m[i]);
  }
  for (int pass = 0; pass < 2; pass++) {  // two box filters, still guaranteed below the request
    Buf y(n);
    double acc = 0;
    for (long i = 0; i < long(n); i++) {
      acc += m[i];
      if (i >= half) acc -= m[i - half];
      y[i] = float(acc / std::min(i + 1, half));
    }
    m.swap(y);
  }
  for (auto& v : m) v = std::exp(v * 0.115129f);
  return m;
}
