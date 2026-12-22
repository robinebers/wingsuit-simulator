// inst.hpp: every sound in the score. No samples: drums are modal and noise models, tonal voices are
// band-limited oscillators, FM, additive partials and formant filters.
#pragma once
#include "fx.hpp"

struct Note {
  double t, d;  // beats
  float p, v;   // MIDI pitch, velocity 0..1
};
using Notes = std::vector<Note>;

struct Ctx {  // the rendered window of the timeline, in samples
  long t0 = 0, t1 = 0;
  size_t n() const { return size_t(t1 - t0); }
  long at(double beat) const { return std::lround(beat * BEAT) - t0; }
  double beat(long i) const { return double(i + t0) / BEAT; }
  bool hits(double b0, double b1) const { return at(b1) > 0 && at(b0) < long(n()); }
};

// ================================================================= one-shot drums
struct KickSpec {
  float f0 = 50, f1 = 185, f2 = 1600, t1 = 26, t2 = 3.2f;  // Hz, Hz, Hz, ms, ms
  float hold = 34, dec = 85, click = 0.5f, knock = 0.35f, drv = 2.0f, len = 0.42f;
};
inline Buf makeKick(const KickSpec& s, uint64_t seed) {
  size_t n = size_t(s.len * SR);
  Buf x(n), c(n);
  Rng r(seed);
  double ph = 0;
  for (size_t i = 0; i < n; i++) {
    float t = 1000.f * i / SR;
    float f = s.f0 + s.f1 * std::exp(-t / s.t1) + s.f2 * std::exp(-t / s.t2);
    ph += f / SR;
    float a = (t < s.hold ? 1.f : std::exp(-(t - s.hold) / s.dec)) * std::min(1.f, t / 0.35f);
    x[i] = std::sin(TAU * float(ph - std::floor(ph))) * a;
  }
  drive(x, s.drv, 0.12f);
  Biquad hp = Biquad::hp(3200, 0.8), bp = Biquad::bp(330, 1.6), bp2 = Biquad::bp(5200, 1.1);
  for (size_t i = 0; i < n; i++) {
    float t = 1000.f * i / SR, w = r.g();
    float cl = hp.tick(w) * std::exp(-t / 1.5f) * 0.6f + bp2.tick(w) * std::exp(-t / 4.f) * 0.8f;
    cl += std::sin(TAU * 3900.f * t * 0.001f) * std::exp(-t / 0.9f) * 0.7f;
    c[i] = cl * s.click * std::min(1.f, t / 0.05f) + bp.tick(r.g()) * std::exp(-t / 13.f) * s.knock * 1.6f;
  }
  for (size_t i = 0; i < n; i++) x[i] = x[i] * 0.9f + c[i] * 0.6f;
  Eq().hp(26).peak(118, 0.8, 2.0).peak(360, 1.1, -4).peak(3600, 0.9, 2.5).run(x);
  normalize(x, 1.3f);  // about 2 dB into the clipper: loud, but the transient keeps its shape
  softClip(x, -0.5f, 0.75f);
  fadeEdges(x, 0, ms(30));
  normalize(x, 1.f);
  return x;
}

struct SnareSpec {
  float f0 = 196, bend = 0.6f, body = 1.f, bodyMs = 62, noise = 1.f, noiseMs = 105, crack = 1.f, clap = 0.5f, len = 0.55f, bright = 0.f, deep = 0.f;  // deep: a shell mode a fourth below
};
inline St makeSnare(const SnareSpec& s, uint64_t seed) {
  size_t n = size_t(s.len * SR);
  St y(n);
  Buf body(n);
  Rng r(seed);
  const float ratio[5] = {1.f, 1.59f, 2.14f, 2.65f, 3.5f}, amp[5] = {1.f, 0.62f, 0.3f, 0.2f, 0.1f}, dec[5] = {1.f, 0.62f, 0.45f, 0.35f, 0.25f};
  for (int k = 0; k < 5; k++) {
    float f = s.f0 * ratio[k] * (1.f + 0.006f * r.bi()), T = 0.0075f;
    for (size_t i = 0; i < n; i++) {
      float t = float(i) / SR, w = t + s.bend * T * (1.f - std::exp(-t / T));
      body[i] += amp[k] * std::sin(TAU * f * w) * std::exp(-t / (s.bodyMs * 0.001f * dec[k])) * std::min(1.f, t / 0.0004f);
    }
  }
  if (s.deep > 0)
    for (size_t i = 0; i < n; i++) {
      float t = float(i) / SR, w = t + 0.4f * 0.010f * (1.f - std::exp(-t / 0.010f));
      body[i] += s.deep * std::sin(TAU * s.f0 * 0.7492f * w) * std::exp(-t / (s.bodyMs * 0.0013f)) * std::min(1.f, t / 0.0006f);
    }
  drive(body, 1.8f, 0.15f);
  Rng rm(seed + 9);
  Biquad cb = Biquad::bp(2100, 0.9), cb2 = Biquad::hp(1500, 0.8);
  Buf ck(n);
  for (size_t i = 0; i < n; i++) {
    float t = 1000.f * i / SR, w = rm.g();
    ck[i] = cb.tick(w) * std::exp(-t / 5.f) * 2.4f + cb2.tick(w) * std::exp(-t / 2.0f) * 1.6f;
  }
  Buf shared(n);
  for (auto& v : shared) v = rm.g();
  for (int ch = 0; ch < 2; ch++) {
    Rng q(seed * 3 + ch + 17);
    Buf& o = ch ? y.R : y.L;
    Biquad h1 = Biquad::hp(1100, 0.7), h2 = Biquad::hp(2300, 0.7), pk = Biquad::peak(5200, 0.8, 5 + s.bright), pk2 = Biquad::peak(9500, 0.9, 3 + s.bright);
    Biquad cl = Biquad::bp(1450, 1.3), cl2 = Biquad::hp(700, 0.7);
    float am = 0;
    for (size_t i = 0; i < n; i++) {
      float t = 1000.f * i / SR, w = 0.72f * shared[i] + 0.7f * q.g();
      am += (std::fabs(body[i]) - am) * 0.01f;
      float wires = pk2.tick(pk.tick(h2.tick(w))) * (0.95f * std::exp(-t / 34.f) + 0.24f * std::exp(-t / s.noiseMs)) * (1.f - std::exp(-t / 0.5f)) * (0.8f + 0.5f * am);
      float low = h1.tick(w) * (0.5f * std::exp(-t / 20.f) + 0.06f * std::exp(-t / (s.noiseMs * 0.8f)));
      float ce = 0;
      const float ct[4] = {0, 8.5f, 17.f, 27.f};
      for (int k = 0; k < 4; k++) {
        float u = t - ct[k] - ch * 0.6f * k;
        if (u >= 0) ce += k < 3 ? std::exp(-u / 2.6f) * 0.8f : std::exp(-u / 62.f) * 0.8f;
      }
      float clap = cl2.tick(cl.tick(q.g() * 0.6f + shared[i] * 0.6f)) * ce * 2.2f;
      o[i] = body[i] * 0.8f * s.body + ck[i] * 0.5f * s.crack + (wires * 0.52f + low * 0.4f) * s.noise + clap * 0.42f * s.clap;
    }
  }
  Eq().hp(95).peak(205, 1.2, 2.5).peak(520, 1.0, -3).peak(2400, 0.8, 1.5).hs(9000, -1.5).run(y);
  normalize(y, 1.f);
  drive(y, 1.5f, 0.05f, 0.5f);
  normalize(y, 1.45f);
  softClip(y, -0.8f, 0.7f);
  fadeEdges(y.L, 0, ms(60)), fadeEdges(y.R, 0, ms(60));
  normalize(y, 1.f);
  return y;
}

struct Mode {
  float f, a, tau;
};
inline void addModes(Buf& o, const std::vector<Mode>& m, Rng& r) {
  size_t n = o.size();
  for (auto& k : m) {
    if (k.f > 21000.f) continue;
    double d = std::exp(-1.0 / (k.tau * SR)), w = 2 * M_PI * k.f / SR;
    double cr = d * std::cos(w), ci = d * std::sin(w), p = r.u() * 2 * M_PI, x = std::cos(p) * k.a, y = std::sin(p) * k.a;
    size_t lim = std::min(n, size_t(k.tau * SR * 9.0) + 1);
    for (size_t i = 0; i < lim; i++) {
      o[i] += float(y);
      double nx = x * cr - y * ci;
      y = x * ci + y * cr, x = nx;
    }
  }
}

// Closed to open hi-hat: a metal mode cloud, the classic six-square cluster and a noise layer.
inline St makeHat(float decayMs, float bright, uint64_t seed) {
  float len = std::min(1.6f, decayMs * 0.001f * 7.f + 0.03f);
  size_t n = size_t(len * SR);
  St y(n);
  Rng r(seed);
  std::vector<Mode> md;
  for (int i = 0; i < 90; i++) {
    float f = 3200.f * std::pow(5.2f, std::pow(r.u(), 0.8f));
    float a = 0.05f * std::exp(-std::pow(std::log2(f / (8200.f + 1800.f * bright)), 2.f) * 1.1f) * (0.4f + r.u());
    md.push_back({f, a, decayMs * 0.001f * (0.6f + 0.9f * r.u()) * std::pow(9000.f / f, 0.35f)});
  }
  const float mul[6] = {2.f, 3.f, 4.16f, 5.43f, 6.79f, 8.21f};
  float base = 152.f * (1.f + 0.03f * r.bi());
  for (int ch = 0; ch < 2; ch++) {
    Buf& o = ch ? y.R : y.L;
    Rng q(seed * 5 + ch);
    addModes(o, md, q);
    Buf sq(n), nz(n);
    for (int k = 0; k < 6; k++) {
      float f = base * mul[k];
      const float* t = squareWave().pick(f);
      uint32_t ph = uint32_t(q.next()), inc = phInc(f);
      for (size_t i = 0; i < n; i++) sq[i] += Wave::read(t, ph += inc) * 0.16f;
    }
    for (auto& v : nz) v = q.g();
    Eq().hp(7200, 4).peak(10200, 1.2, 4).run(sq);
    Eq().hp(6400, 4).hs(11000, 2.f * bright).run(nz);
    for (size_t i = 0; i < n; i++) {
      float t = 1000.f * i / SR;
      float e = std::exp(-t / decayMs), fast = std::exp(-t / 5.f);
      o[i] = o[i] * 1.0f + sq[i] * e * 0.9f + nz[i] * (e * 0.16f + fast * 0.24f);
      o[i] *= std::min(1.f, t / 0.12f);
    }
  }
  Eq().hp(4200).run(y);
  fadeEdges(y.L, 0, ms(8)), fadeEdges(y.R, 0, ms(8));
  normalize(y, 1.f);
  return y;
}

// Crash and ride cymbals: several hundred plate modes. High modes bloom a few milliseconds after the strike.
inline St makeCymbal(float len, float lowHz, float decay, float ping, uint64_t seed) {
  size_t n = size_t(len * SR);
  St y(n);
  Rng r(seed);
  std::vector<Mode> a, b;
  for (int i = 0; i < 420; i++) {
    float f = lowHz + (17500.f - lowHz) * std::pow(r.u(), 1.25f);
    float t = decay * std::pow(1200.f / (f + 500.f), 0.55f) * (0.5f + 0.9f * r.u());
    float g = 0.045f * std::pow(f / 3000.f, f < 3000.f ? 0.9f : -0.35f) * (0.3f + r.u());
    (f < 2600.f ? a : b).push_back({f, g, t});
  }
  for (int ch = 0; ch < 2; ch++) {
    Buf& o = ch ? y.R : y.L;
    Rng q(seed * 11 + ch);
    Buf hi(n), nz(n);
    addModes(o, a, q), addModes(hi, b, q);
    for (auto& v : nz) v = q.g();
    Eq().hp(5200, 4).run(nz);
    for (size_t i = 0; i < n; i++) {
      float t = float(i) / SR, bloom = 1.f - 0.75f * std::exp(-t / 0.014f);
      o[i] = o[i] * std::min(1.f, t / 0.0005f) + hi[i] * bloom + nz[i] * (0.11f * std::exp(-t / (decay * 0.22f)) + 0.35f * std::exp(-t / 0.006f)) * bloom;
    }
  }
  if (ping > 0) {
    std::vector<Mode> p = {{lowHz * 3.13f, 0.05f * ping, decay * 0.22f}, {lowHz * 5.23f, 0.12f * ping, decay * 0.18f}, {4870.f, 0.45f * ping, 0.045f}, {6730.f, 0.35f * ping, 0.03f}};
    Rng q(seed * 13);
    Rng q2 = q;
    addModes(y.L, p, q), addModes(y.R, p, q2);
  }
  Eq().hp(lowHz * 0.9f).run(y);
  fadeEdges(y.L, 0, ms(120)), fadeEdges(y.R, 0, ms(120));
  normalize(y, 1.f);
  return y;
}

// One drum head with membrane modes, tension glide and a skin slap.
inline Buf makeDrumHead(float f0, float decay, float slap, float glide, uint64_t seed, float fund = 1.f) {
  size_t n = size_t(std::min(3.f, decay * 6.f + 0.1f) * SR);
  Buf x(n);
  Rng r(seed);
  const float rt[12] = {1.f, 1.594f, 2.136f, 2.296f, 2.653f, 2.918f, 3.156f, 3.501f, 3.6f, 4.06f, 4.6f, 5.13f};
  const float am[12] = {1.f, 0.62f, 0.42f, 0.24f, 0.26f, 0.2f, 0.17f, 0.13f, 0.12f, 0.1f, 0.07f, 0.05f};
  float T = 0.032f;
  for (int k = 0; k < 12; k++) {
    float f = f0 * rt[k] * (1.f + 0.01f * r.bi()), d = decay / (1.f + 0.9f * k), a = am[k] * (k == 0 ? fund : 0.7f + 0.6f * r.u()), p = k ? r.u() * TAU : 0.f;
    size_t lim = std::min(n, size_t(d * 9.f * SR));
    for (size_t i = 0; i < lim; i++) {
      float t = float(i) / SR, w = t + glide * T * (1.f - std::exp(-t / T));
      x[i] += a * std::sin(TAU * f * w + p) * std::exp(-t / d);
    }
  }
  Biquad b1 = Biquad::bp(900, 0.6), b2 = Biquad::hp(2400, 0.7), b3 = Biquad::lp(260, 0.7);
  for (size_t i = 0; i < n; i++) {
    float t = 1000.f * i / SR, w = r.g();
    x[i] += slap * (b1.tick(w) * std::exp(-t / 11.f) * 1.3f + b2.tick(w) * std::exp(-t / 4.5f) * 1.0f + b3.tick(w) * std::exp(-t / 26.f) * 0.7f);
    x[i] *= std::min(1.f, t / 0.25f);
  }
  return x;
}
// Several players on the same stroke.
inline St makeTaiko(float f0, float decay, float slap, int players, float spreadMs, uint64_t seed) {
  Rng r(seed);
  std::vector<Buf> h;
  std::vector<long> off;
  size_t n = 0;
  for (int i = 0; i < players; i++) {
    h.push_back(makeDrumHead(f0 * (i == 0 ? 1.f : 1.f + 0.05f * r.bi()), decay * (i == 0 ? 1.f : 0.42f + 0.2f * r.u()), slap * (0.7f + 0.6f * r.u()), 0.10f + 0.05f * r.u(), seed * 97 + i, i == 0 ? 1.f : 0.16f));
    off.push_back(i == 0 ? 0 : ms(spreadMs * std::pow(r.u(), 1.4f)));
    n = std::max(n, h.back().size() + off.back());
  }
  St y(n);
  for (int i = 0; i < players; i++) {
    float gl, gr, pan = players == 1 ? 0.f : (float(i) / (players - 1) * 2.f - 1.f) * 0.7f * (i & 1 ? 1.f : -1.f);
    panGains(i == 0 ? 0.f : pan, gl, gr);
    float g = i == 0 ? 1.f : 0.55f + 0.35f * r.u();
    mixAt(y, h[i], off[i], gl * g, gr * g);
  }
  normalize(y, 1.f);
  drive(y, 1.6f, 0.08f, 0.7f);
  monoLow(y, 110);
  fadeEdges(y.L, 0, ms(60)), fadeEdges(y.R, 0, ms(60));
  normalize(y, 1.f);
  return y;
}

inline St makeShaker(float atkMs, float decMs, uint64_t seed) {
  size_t n = size_t((atkMs * 3 + decMs * 6) * 0.001f * SR);
  St y(n);
  for (int ch = 0; ch < 2; ch++) {
    Buf& o = ch ? y.R : y.L;
    Rng q(seed * 5), q2(seed * 5 + 1 + ch);
    Biquad a = Biquad::bp(7600, 0.9), b = Biquad::hp(4800, 0.7);
    for (size_t i = 0; i < n; i++) {
      float t = 1000.f * i / SR, e = t < atkMs ? std::pow(t / atkMs, 1.7f) : std::exp(-(t - atkMs) / decMs);
      float grain = 0.55f + 0.45f * (q2.u() < 0.18f ? 2.2f : 0.7f);
      o[i] = b.tick(a.tick((q.g() * 0.7f + q2.g() * 0.7f) * grain)) * e;
    }
  }
  normalize(y, 1.f);
  return y;
}

// ================================================================= basses
struct SubSpec {
  float h2 = 0.16f, h3 = 0.07f, atk = 5, rel = 28, glideMs = 0, decay = 0;
};
inline void renderSub(const Ctx& c, const Notes& ns, St& out, const SubSpec& s = {}) {
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), g = std::lround(e.d * BEAT), rel = ms(s.rel), n = g + rel;
    if (p + n < 0 || p > long(c.n())) continue;
    float f1 = mtof(e.p), f0 = f1;
    if (s.glideMs > 0 && k > 0 && ns[k - 1].t + ns[k - 1].d > e.t - 0.03) f0 = mtof(ns[k - 1].p);
    double ph = 0;
    for (long i = 0; i < n; i++) {
      float f = f0 == f1 ? f1 : f1 + (f0 - f1) * std::exp(-float(i) / (s.glideMs * 0.001f * SR));
      ph += f / SR;
      float a = std::min(1.f, float(i) / ms(s.atk));
      a = a * a * (3 - 2 * a);
      if (i > g) {
        float x = 1.f - float(i - g) / rel;
        a *= x * x * (3 - 2 * x);
      }
      if (s.decay > 0) a *= std::exp(-float(i) / (s.decay * SR));
      long j = p + i;
      if (j < 0 || j >= long(c.n())) continue;
      float th = TAU * float(ph - std::floor(ph));
      // the ear loses bass quickly below 60 Hz, so low notes get more level and more overtones
      float low = std::pow(55.f / f1, 0.7f), x = (std::sin(th) + s.h2 * low * std::sin(2 * th) + s.h3 * low * std::sin(3 * th)) * low * a * e.v;
      out.L[j] += x, out.R[j] += x;
    }
  }
}

struct ReeseSpec {
  float detune = 16, spread = 0.9f, sqr = 0.25f, q = 1.1f;
  Curve cut = 700.f;                              // Hz over beats
  std::function<float(double)> lfo;               // extra cutoff octaves over beats
  float envOct = 1.2f, envMs = 160, atk = 4, rel = 40, glideMs = 0;
};
inline void renderReese(const Ctx& c, const Notes& ns, St& out, const ReeseSpec& s, uint64_t seed) {
  const Wave &w = sawWave(), &sq = squareWave();
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), g = std::lround(e.d * BEAT), n = g + ms(s.rel * 1.5);
    if (p + n < 0 || p > long(c.n())) continue;
    Rng r(seed * 131 + k);
    float f = mtof(e.p), f0 = f;
    if (s.glideMs > 0 && k > 0 && ns[k - 1].t + ns[k - 1].d > e.t - 0.03) f0 = mtof(ns[k - 1].p);
    const int V = 6;
    float dt[V] = {-1.f, 1.f, -0.45f, 0.52f, -0.08f, 0.1f}, pn[V] = {-0.95f, 0.95f, 0.6f, -0.6f, 0.f, 0.f}, am[V] = {0.8f, 0.8f, 0.7f, 0.7f, 0.9f, 0.f};
    am[5] = s.sqr;
    uint32_t ph[V];
    float gl[V], gr[V];
    for (int v = 0; v < V; v++) ph[v] = uint32_t(r.next()), panGains(pn[v] * s.spread, gl[v], gr[v]);
    Svf a[2], b[2];
    AdsrRun env({s.atk * 0.001f, 0.4f, 0.85f, s.rel * 0.001f}, g);
    const float *t = w.pick(std::max(f, f0) * 1.02f), *t2 = sq.pick(f * 2.05f);
    for (long i = 0; i < n; i += 16) {
      float fc = s.cut.at(e.t + double(i) / BEAT) * std::exp2(s.envOct * std::exp(-float(i) / (s.envMs * 0.001f * SR)) * e.v + (s.lfo ? s.lfo(e.t + double(i) / BEAT) : 0.f));
      for (int z = 0; z < 2; z++) a[z].set(fc, 0.62f), b[z].set(fc, s.q);
      float ff = f0 == f ? f : f + (f0 - f) * std::exp(-float(i) / (s.glideMs * 0.001f * SR));
      uint32_t inc[V];
      for (int v = 0; v < V; v++) inc[v] = phInc(ff * cents(s.detune * dt[v]) * (v == 5 ? 2.f : 1.f));
      for (long q = i; q < std::min(n, i + 16); q++) {
        float l = 0, rr = 0;
        for (int v = 0; v < V; v++) {
          float x = Wave::read(v == 5 ? t2 : t, ph[v] += inc[v]) * am[v];
          l += x * gl[v], rr += x * gr[v];
        }
        a[0].tick(l), b[0].tick(a[0].lp), a[1].tick(rr), b[1].tick(a[1].lp);
        float m = env.tick() * (0.35f + 0.65f * e.v) * 0.3f;
        long j = p + q;
        if (j >= 0 && j < long(c.n())) out.L[j] += b[0].lp * m, out.R[j] += b[1].lp * m;
      }
    }
  }
}

// Talking FM bass. w(beat) in 0..1 opens the FM index and moves the vowel.
struct GrowlSpec {
  float i1 = 4.5f, i2 = 2.2f, r1 = 2.f, r2 = 1.f, sub = 0.2f, vowel = 0.75f, atk = 3, rel = 30;
  std::function<float(double)> w;
};
inline void renderGrowl(const Ctx& c, const Notes& ns, St& out, const GrowlSpec& s, uint64_t seed) {
  const int F = 4;
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), g = std::lround(e.d * BEAT), n = g + ms(s.rel * 1.5);
    if (p + n < 0 || p > long(c.n())) continue;
    Rng rr(seed + k);
    float f = mtof(e.p);
    St y(n);
    for (int ch = 0; ch < 2; ch++) {
      Buf h(n * F);
      double pc = 0, p1 = 0.13 * ch, p2 = 0.21 * ch;
      double dc = f / (SR * F), d1 = f * s.r1 * (1 + (ch ? 0.0007 : -0.0007)) / (SR * F), d2 = f * s.r2 * (1 + (ch ? -0.0011 : 0.0011)) / (SR * F);
      Svf f1, f2, f3;
      float wv = 0;
      for (long i = 0; i < n * F; i++) {
        if ((i & 31) == 0) {
          float tg = s.w ? clampf(s.w(e.t + double(i) / (BEAT * F)), 0.f, 1.f) : 1.f;
          wv += (tg - wv) * (i == 0 ? 1.f : 0.10f);
          float m = wv;
          f1.set(lerp(260, 880, m), 4.0f, SR * F), f2.set(lerp(720, 1750, m), 5.0f, SR * F), f3.set(lerp(2300, 3400, m), 4.0f, SR * F);
        }
        pc += dc, p1 += d1, p2 += d2;
        float t2 = TAU * float(p2 - std::floor(p2)), t1 = TAU * float(p1 - std::floor(p1)), t0 = TAU * float(pc - std::floor(pc));
        float m2 = std::sin(t2) * s.i2 * wv, m1 = std::sin(t1 + m2) * s.i1 * (0.12f + 0.88f * wv);
        float x = std::sin(t0 + m1) + 0.55f * std::sin(2 * t0 + m1 * 0.7f + 0.6f) + s.sub * std::sin(t0);
        f1.tick(x), f2.tick(x), f3.tick(x);
        float v = x * (1.f - s.vowel) + s.vowel * (f1.bp * 1.15f + f2.bp * 1.0f + f3.bp * 0.7f);
        h[i] = fastTanh(v * 1.5f);
      }
      (ch ? y.R : y.L) = decimate4(h);
    }
    AdsrRun env({s.atk * 0.001f, 0.3f, 0.9f, s.rel * 0.001f}, g);
    for (long i = 0; i < n; i++) {
      float a = env.tick() * e.v * 0.5f;
      long j = p + i;
      if (j >= 0 && j < long(c.n())) out.L[j] += y.L[i] * a, out.R[j] += y.R[i] * a;
    }
  }
}

// ================================================================= supersaw family
struct SawSpec {
  int voices = 9;
  float detune = 17, spread = 1.f;                // cents, stereo width
  Adsr amp = {0.006f, 0.5f, 0.8f, 0.22f};
  Curve cut = 9000.f;
  float envOct = 1.0f, envMs = 220, q = 0.75f, keytrack = 0.3f;
  float oct = 0.35f, sub = 0.25f, noise = 0.015f, driftCents = 2.6f, vibCents = 0.f, scatterMs = 0.f, sq = 0.f;
  bool steep = true;                              // 24 dB/oct
};
inline void renderSaws(const Ctx& c, const Notes& ns, St& out, const SawSpec& s, uint64_t seed) {
  const Wave &w = sawWave(), &sqw = squareWave();
  St tmp;
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), g = std::lround(e.d * BEAT), n = g + long(s.amp.r * SR * 1.1f);
    if (p + n < 0 || p > long(c.n()) || e.v <= 0) continue;
    Rng r(seed * 1009 + uint64_t(std::lround(e.t * 96)) * 31 + uint64_t(e.p * 8));
    tmp.L.assign(n, 0.f), tmp.R.assign(n, 0.f);
    float f = mtof(e.p);
    int total = s.voices + (s.oct > 0 ? 4 : 0) + (s.sub > 0 ? 2 : 0) + (s.sq > 0 ? 2 : 0);
    for (int v = 0; v < total; v++) {
      float x, det, amp, pan, mul = 1;
      const Wave* wv = &w;
      if (v < s.voices) {
        x = s.voices > 1 ? 2.f * v / (s.voices - 1) - 1.f : 0.f;
        det = s.detune * (x * (0.35f + 0.65f * std::fabs(x)) + 0.06f * r.bi());
        amp = 1.f - 0.38f * std::fabs(x);
        pan = ((v & 1) ? 1.f : -1.f) * (0.25f + 0.75f * std::fabs(x));
        if (s.voices > 2 && v == s.voices / 2) pan = 0;
      } else if (v < s.voices + (s.oct > 0 ? 4 : 0)) {
        int q = v - s.voices;
        det = s.detune * 0.7f * (q - 1.5f) / 1.5f, amp = s.oct, pan = (q & 1) ? 0.9f : -0.9f, mul = 2;
      } else if (s.sq > 0 && v >= total - 2) {
        det = (v & 1) ? 4.f : -4.f, amp = s.sq, pan = (v & 1) ? 0.35f : -0.35f, wv = &sqw;
      } else
        det = (v & 1) ? 3.f : -3.f, amp = s.sub, pan = (v & 1) ? 0.2f : -0.2f, mul = 0.5f;
      float gl, gr;
      panGains(pan * s.spread, gl, gr);
      gl *= amp, gr *= amp;
      const float* t = wv->pick(f * mul * cents(std::fabs(det) + 8.f + s.vibCents));
      uint32_t ph = uint32_t(r.next());
      Drift dr(r.next(), 0.7f + 0.8f * r.u(), SR / 64.f);
      float vr = (4.7f + 1.3f * r.u()) / (SR / 64.f), vp = r.u();
      long st = s.scatterMs > 0 ? ms(s.scatterMs * r.u()) : 0;
      for (long i = st; i < n; i += 64) {
        float vib = 0;
        if (s.vibCents > 0) {
          vp += vr;
          vib = s.vibCents * std::sin(TAU * vp) * smooth01(float(i) / (0.45f * SR));
        }
        uint32_t inc = phInc(f * mul * cents(det + s.driftCents * dr.tick() + vib));
        long m = std::min(n, i + 64);
        for (long q = i; q < m; q++) {
          float y = Wave::read(t, ph += inc);
          tmp.L[q] += y * gl, tmp.R[q] += y * gr;
        }
      }
    }
    if (s.noise > 0)
      for (long i = 0; i < n; i++) tmp.L[i] += r.bi() * s.noise * 6.f, tmp.R[i] += r.bi() * s.noise * 6.f;
    Svf a[2], b[2];
    AdsrRun env(s.amp, g);
    float norm = 0.22f / std::sqrt(float(s.voices) * 0.6f), kt = std::pow(f / 261.6f, s.keytrack);
    for (long i = 0; i < n; i++) {
      if ((i & 15) == 0) {
        float fc = s.cut.at(e.t + double(i) / BEAT) * kt * std::exp2(s.envOct * std::exp(-float(i) / (s.envMs * 0.001f * SR)) * e.v);
        for (int z = 0; z < 2; z++) a[z].set(fc, s.steep ? 0.6f : s.q), b[z].set(fc, s.q);
      }
      float m = env.tick() * e.v * norm, l, rr;
      a[0].tick(tmp.L[i]), a[1].tick(tmp.R[i]);
      l = a[0].lp, rr = a[1].lp;
      if (s.steep) b[0].tick(l), b[1].tick(rr), l = b[0].lp, rr = b[1].lp;
      long j = p + i;
      if (j >= 0 && j < long(c.n())) out.L[j] += l * m, out.R[j] += rr * m;
    }
  }
}

// Expressive monophonic lead: glide, scoop, delayed vibrato, a vocal formant pair and a sub square.
struct LeadSpec {
  int voices = 7;
  float detune = 11, glideMs = 42, scoop = 0.f, vibCents = 16, vibHz = 5.4f, vibDelay = 0.28f, sq = 0.35f, oct = 0.22f, formant = 0.5f;
  Curve cut = 8500.f;
  float envOct = 0.8f, atk = 5, rel = 130, sus = 0.86f, legatoGap = 0.06f, swell = 0.28f;  // swell: long notes grow and open up
};
inline void renderLead(const Ctx& c, const Notes& ns, St& out, const LeadSpec& s, uint64_t seed) {
  if (ns.empty()) return;
  const Wave &w = sawWave(), &sq = squareWave();
  const int V = s.voices + 4;
  Rng r(seed);
  std::vector<uint32_t> ph(V);
  std::vector<float> gl(V), gr(V), det(V), mul(V, 1.f);
  std::vector<Drift> dr;
  for (int v = 0; v < V; v++) {
    ph[v] = uint32_t(r.next());
    dr.emplace_back(r.next(), 0.9f, SR / 64.f);
    float x = v < s.voices ? 2.f * v / (s.voices - 1) - 1.f : 0.f, amp = 1.f - 0.4f * std::fabs(x), pan = ((v & 1) ? 1.f : -1.f) * std::fabs(x) * 0.85f;
    det[v] = s.detune * x;
    if (v == s.voices || v == s.voices + 1) amp = s.sq, mul[v] = 0.5f, pan = 0, det[v] = (v & 1) ? 2.f : -2.f;
    if (v >= s.voices + 2) amp = s.oct, mul[v] = 2.f, pan = (v & 1) ? 0.7f : -0.7f, det[v] = (v & 1) ? 7.f : -7.f;
    panGains(pan, gl[v], gr[v]);
    gl[v] *= amp, gr[v] *= amp;
  }
  Svf a[2], b[2], f1[2], f2[2];
  float pitch = ns[0].p, env = 0, vibPh = 0, fenv = 0;
  size_t k = 0;
  while (k < ns.size() && c.at(ns[k].t + ns[k].d + 4) < 0) k++;
  if (k >= ns.size()) return;
  long i0 = std::max(-long(BEAT), c.at(ns[k].t)), n = long(c.n());
  bool on = false;
  long start = 0;
  float ca = 1.f - std::exp(-1.f / (s.atk * 0.33f * SR * 0.001f)), cr = std::exp(-6.f / (s.rel * SR * 0.001f));
  float vel = ns[k].v, velS = vel;
  std::vector<uint32_t> inc(V);
  std::vector<const float*> tab(V);
  size_t cur = k;
  long relAt = 0;
  for (long i = i0; i < n; i += 64) {
    while (k < ns.size() && c.at(ns[k].t) <= i + 32) {
      bool legato = on && k > 0 && ns[k].t - (ns[cur].t + ns[cur].d) < s.legatoGap;
      if (!legato) pitch = ns[k].p - s.scoop, fenv = 1.f;
      else fenv = std::max(fenv, 0.6f);
      cur = k, on = true, start = i, vel = ns[k].v;
      relAt = c.at(ns[k].t + ns[k].d);
      k++;
    }
    if (on && i >= relAt) on = false;
    if (!on && env < 1e-5f) {
      if (k >= ns.size()) break;
      long nx = c.at(ns[k].t);
      if (nx > i + 128) {
        i = i + ((nx - i) / 64 - 1) * 64;
        continue;
      }
    }
    float held = float(i - start) / SR;
    pitch += (ns[cur].p - pitch) * (1.f - std::exp(-64.f / (s.glideMs * 0.001f * SR * 0.4f)));
    vibPh += s.vibHz * 64.f / SR;
    float vib = s.vibCents * smooth01((held - s.vibDelay) / 0.35f) * std::sin(TAU * vibPh);
    float f = mtof(pitch) * cents(vib);
    fenv *= std::exp(-64.f / (0.18f * SR));
    velS += (vel - velS) * 0.2f;
    const float grow = smooth01((held - 0.25f) / 0.75f) * s.swell;
    float fc = s.cut.at(c.beat(i)) * std::exp2(s.envOct * fenv * vel + grow) * std::pow(f / 523.f, 0.35f);
    for (int z = 0; z < 2; z++) a[z].set(fc, 0.62f), b[z].set(fc, 0.8f), f1[z].set(1050, 3.f), f2[z].set(2750, 3.6f);
    for (int v = 0; v < V; v++) {
      float ff = f * mul[v] * cents(det[v] + 1.8f * dr[v].tick());
      inc[v] = phInc(ff);
      tab[v] = ((v == s.voices || v == s.voices + 1) ? sq : w).pick(ff * 1.02f);
    }
    for (long q = i; q < i + 64; q++) {
      float l = 0, rr = 0;
      for (int v = 0; v < V; v++) {
        float x = Wave::read(tab[v], ph[v] += inc[v]);
        l += x * gl[v], rr += x * gr[v];
      }
      if (on)
        env += ((held < 0.12f ? 1.f : s.sus) - env) * (env < s.sus ? ca : 0.0004f);
      else
        env *= cr;
      a[0].tick(l), a[1].tick(rr), b[0].tick(a[0].lp), b[1].tick(a[1].lp);
      l = b[0].lp, rr = b[1].lp;
      f1[0].tick(l), f1[1].tick(rr), f2[0].tick(l), f2[1].tick(rr);
      l += s.formant * (0.9f * f1[0].bp + 0.8f * f2[0].bp), rr += s.formant * (0.9f * f1[1].bp + 0.8f * f2[1].bp);
      float m = env * (1.f + grow) * (0.4f + 0.6f * velS) * 0.16f;
      if (q >= 0 && q < n) out.L[q] += l * m, out.R[q] += rr * m;
    }
  }
}

// Plucked synth: filter snap plus a glassy FM ping.
struct PluckSpec {
  float decay = 0.16f, cut = 700, envOct = 3.4f, envMs = 70, q = 1.3f, fm = 0.35f, detune = 7, spread = 0.7f;
  Curve open = 1.f;  // multiplies the cutoff over time
};
inline void renderPluck(const Ctx& c, const Notes& ns, St& out, const PluckSpec& s, uint64_t seed) {
  const Wave& w = sawWave();
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), g = std::lround(e.d * BEAT), n = long((s.decay * 5.f + 0.08f) * SR);
    if (p + n < 0 || p > long(c.n()) || e.v <= 0) continue;
    Rng r(seed * 733 + k);
    float f = mtof(e.p), op = s.open.at(e.t);
    uint32_t ph[4];
    for (auto& x : ph) x = uint32_t(r.next());
    uint32_t inc[4] = {phInc(f * cents(-s.detune)), phInc(f * cents(s.detune)), phInc(f * cents(-s.detune * 0.4f)), phInc(f * 0.5f)};
    const float *t = w.pick(f * 1.02f), *t2 = w.pick(f * 0.51f);
    Svf a[2], b[2];
    float l1, r1, l2, r2;
    panGains(-s.spread, l1, r1), panGains(s.spread, l2, r2);
    double fp = 0, mp = 0;
    for (long i = 0; i < n; i++) {
      float tt = float(i) / SR;
      if ((i & 15) == 0) {
        float fc = s.cut * op * std::pow(f / 330.f, 0.4f) * std::exp2(s.envOct * (0.35f + 0.65f * e.v) * std::exp(-tt * 1000.f / s.envMs));
        for (int z = 0; z < 2; z++) a[z].set(fc, 0.7f), b[z].set(fc, s.q);
      }
      float x0 = Wave::read(t, ph[0] += inc[0]), x1 = Wave::read(t, ph[1] += inc[1]), x2 = Wave::read(t, ph[2] += inc[2]), x3 = Wave::read(t2, ph[3] += inc[3]) * 0.4f;
      a[0].tick(x0 * l1 + x1 * l2 + x2 + x3), a[1].tick(x0 * r1 + x1 * r2 + x2 + x3), b[0].tick(a[0].lp), b[1].tick(a[1].lp);
      float am = std::exp(-tt / s.decay) * std::min(1.f, tt / 0.0012f);
      if (i > g) am *= std::exp(-float(i - g) / (0.05f * SR));
      fp += f / SR, mp += f * 3.0 / SR;
      float ping = std::sin(TAU * float(fp - std::floor(fp)) + 1.6f * std::exp(-tt / 0.03f) * std::sin(TAU * float(mp - std::floor(mp)))) * s.fm;
      float m = am * e.v * 0.2f;
      long j = p + i;
      if (j >= 0 && j < long(c.n())) out.L[j] += (b[0].lp + ping) * m, out.R[j] += (b[1].lp + ping) * m;
    }
  }
}

// Short bowed ensemble notes: saws through a string-body response with a bow noise attack.
inline void renderSpiccato(const Ctx& c, const Notes& ns, St& out, uint64_t seed, float lenMs = 105, int players = 6) {
  const Wave& w = sawWave();
  St y(c.n());
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), n = ms(lenMs * 4.2);
    if (p + n < 0 || p > long(c.n()) || e.v <= 0) continue;
    Rng r(seed * 389 + k);
    float f = mtof(e.p);
    for (int v = 0; v < players; v++) {
      float pan = (players > 1 ? 2.f * v / (players - 1) - 1.f : 0.f) * 0.8f, gl, gr;
      panGains(pan, gl, gr);
      long off = ms(9.0 * r.u());
      uint32_t ph = uint32_t(r.next()), inc = phInc(f * cents(7.f * r.bi()));
      const float* t = w.pick(f * 1.01f);
      float dm = lenMs * (0.8f + 0.4f * r.u());
      Svf lp, bn;
      bn.set(3200, 1.2f);
      for (long i = 0; i < n; i++) {
        float tt = 1000.f * i / SR, a = (1.f - std::exp(-tt / 5.f)) * std::exp(-tt / dm * 1.6f);
        if ((i & 31) == 0) lp.set(900.f + 5200.f * e.v * std::exp(-tt / 60.f) + 1.2f * f, 0.7f);
        lp.tick(Wave::read(t, ph += inc));
        bn.tick(r.bi());
        float x = (lp.lp * a + bn.bp * 0.35f * std::exp(-tt / 9.f)) * e.v * 0.16f;
        long j = p + off + i;
        if (j >= 0 && j < long(c.n())) y.L[j] += x * gl, y.R[j] += x * gr;
      }
    }
  }
  Eq().hp(150).peak(290, 1.6, 3).peak(520, 1.4, -2).peak(1150, 1.3, 3.5).peak(2900, 1.2, 3).hs(7500, -5).run(y);
  out.add(y);
}

// Low brass and saw cluster that opens as it gets louder, the trailer "braam".
inline void renderBraam(const Ctx& c, const Notes& ns, St& out, uint64_t seed) {
  const Wave& w = sawWave();
  St y(c.n());
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), g = std::lround(e.d * BEAT), n = g + secs(0.7);
    if (p + n < 0 || p > long(c.n())) continue;
    Rng r(seed * 71 + k);
    float f = mtof(e.p);
    for (int ch = 0; ch < 2; ch++) {
      Buf x(n);
      for (int v = 0; v < 7; v++) {
        float ff = f * cents(9.f * r.bi()) * (v == 5 ? 0.5f : (v == 6 ? 2.f : 1.f));
        const float* t = w.pick(ff * 1.02f);
        uint32_t ph = uint32_t(r.next());
        Drift d(r.next(), 3.f, SR / 64.f);
        for (long i = 0; i < n; i += 64) {
          float bend = -45.f * std::exp(-float(i) / (0.045f * SR));
          uint32_t inc = phInc(ff * cents(bend + 4.f * d.tick()));
          for (long q = i; q < std::min(n, i + 64); q++) x[q] += Wave::read(t, ph += inc) * (v >= 5 ? 0.6f : 0.8f);
        }
      }
      Svf a, b;
      float en = 0;
      for (long i = 0; i < n; i++) {
        float t = float(i) / SR, tg = i < g ? 0.72f + 0.28f * std::exp(-t / 0.35f) : 0.f;
        en += (tg - en) * (i < g ? 1.f / (0.022f * SR) : 1.f / (0.16f * SR));
        if ((i & 15) == 0) a.set(130.f + 2900.f * en * en * e.v, 0.8f), b.set(130.f + 3600.f * en * en * e.v, 0.9f);
        a.tick(x[i]), b.tick(a.lp);
        x[i] = b.lp * en * e.v * 0.22f;
      }
      Buf& o = ch ? y.R : y.L;
      for (long i = 0; i < n; i++)
        if (p + i >= 0 && p + i < long(c.n())) o[p + i] += x[i];
    }
  }
  drive(y, 2.6f, 0.2f, 0.8f);
  Eq().hp(48).peak(260, 0.9, 2).peak(900, 1.1, 2.5).hs(6000, -6).run(y);
  out.add(y);
}

// ================================================================= choir
enum Vowel { OO, OH, AH };
struct ChoirSpec {
  Curve vowel = 2.f;  // 0 = oo, 1 = oh, 2 = ah over beats
  Adsr amp = {0.28f, 1.f, 0.9f, 0.9f};
  int singers = 7;
  float scatterMs = 70, vibCents = 24, breath = 0.05f, detune = 9;
};
inline void renderChoir(const Ctx& c, const Notes& ns, St& out, const ChoirSpec& s, uint64_t seed) {
  // formants per register: bass, tenor, alto, soprano. {Hz, dB, bandwidth}
  static const float F[4][3][5][3] = {
      {{{350, 0, 60}, {600, -18, 80}, {2400, -30, 110}, {2675, -28, 120}, {2950, -34, 130}},
       {{400, 0, 60}, {750, -10, 80}, {2400, -20, 110}, {2600, -20, 120}, {2900, -34, 130}},
       {{600, 0, 70}, {1040, -7, 80}, {2250, -9, 110}, {2450, -9, 120}, {2750, -18, 130}}},
      {{{350, 0, 60}, {640, -18, 70}, {2700, -19, 110}, {2900, -18, 120}, {3300, -26, 130}},
       {{420, 0, 70}, {800, -9, 80}, {2600, -13, 110}, {2800, -13, 130}, {3000, -24, 135}},
       {{650, 0, 80}, {1080, -6, 90}, {2650, -8, 120}, {2900, -9, 130}, {3250, -18, 140}}},
      {{{360, 0, 60}, {700, -12, 70}, {2530, -28, 170}, {3500, -36, 180}, {4950, -50, 200}},
       {{450, 0, 70}, {800, -8, 80}, {2830, -16, 100}, {3500, -26, 130}, {4950, -45, 135}},
       {{800, 0, 90}, {1150, -4, 100}, {2800, -16, 120}, {3500, -26, 130}, {4950, -42, 140}}},
      {{{400, 0, 70}, {760, -13, 80}, {2700, -28, 170}, {3800, -34, 180}, {4950, -48, 200}},
       {{480, 0, 80}, {860, -9, 90}, {2830, -18, 100}, {3800, -20, 130}, {4950, -40, 135}},
       {{820, 0, 100}, {1200, -5, 110}, {2900, -18, 130}, {3900, -18, 140}, {4950, -38, 160}}}};
  const Wave& w = glottalWave();
  std::array<St, 8> grp;  // four registers times two slightly different vocal tract sizes
  std::array<bool, 8> used{};
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), g = std::lround(e.d * BEAT), n = g + long(s.amp.r * SR * 1.2f) + ms(s.scatterMs);
    if (p + n < 0 || p > long(c.n()) || e.v <= 0) continue;
    int reg = e.p < 50 ? 0 : (e.p < 60 ? 1 : (e.p < 70 ? 2 : 3));
    Rng r(seed * 577 + k);
    float f = mtof(e.p);
    for (int v = 0; v < s.singers; v++) {
      int gi = reg * 2 + (v & 1);
      if (!used[gi]) grp[gi] = St(c.n()), used[gi] = true;
      St& o = grp[gi];
      float gl, gr;
      panGains((s.singers > 1 ? 2.f * v / (s.singers - 1) - 1.f : 0.f) * 0.9f * ((v & 2) ? 1.f : -1.f), gl, gr);
      long off = ms(s.scatterMs * r.u());
      uint32_t ph = uint32_t(r.next());
      float det = s.detune * r.g(), vr = (4.6f + 1.5f * r.u()) / (SR / 64.f), vp = r.u(), vd = s.vibCents * (0.6f + 0.8f * r.u());
      Drift dr(r.next(), 1.6f, SR / 64.f), sh(r.next(), 7.f, SR / 64.f);
      const float* t = w.pick(f * 1.04f);
      AdsrRun env({s.amp.a * (0.8f + 0.5f * r.u()), s.amp.d, s.amp.s, s.amp.r}, g);
      float amp = e.v * (0.75f + 0.5f * r.u()) * 0.2f / std::sqrt(float(s.singers));
      for (long i = 0; i < n - off; i += 64) {
        vp += vr;
        float in = smooth01(float(i) / (0.5f * SR)), scoop = -38.f * std::exp(-float(i) / (0.07f * SR));
        uint32_t inc = phInc(f * cents(det + scoop + vd * in * std::sin(TAU * vp) + 7.f * dr.tick()));
        float shim = 1.f + 0.10f * sh.tick();
        for (long q = i; q < std::min(n - off, i + 64); q++) {
          float x = Wave::read(t, ph += inc);
          float br = r.bi() * s.breath * (0.6f + 0.8f * std::fabs(x));
          float y = (x + br) * env.tick() * amp * shim;
          long j = p + off + q;
          if (j >= 0 && j < long(c.n())) o.L[j] += y * gl, o.R[j] += y * gr;
        }
      }
    }
  }
  for (int gi = 0; gi < 8; gi++) {
    if (!used[gi]) continue;
    int reg = gi / 2;
    float size = (gi & 1) ? 1.045f : 0.965f;
    for (int ch = 0; ch < 2; ch++) {
      Buf& x = ch ? grp[gi].R : grp[gi].L;
      Buf& o = ch ? out.R : out.L;
      Svf fl[5];
      float ga[5] = {};
      for (size_t i = 0; i < x.size(); i++) {
        if ((i & 255) == 0) {
          float v = clampf(s.vowel.at(c.beat(long(i))), 0.f, 2.f);
          int a = std::min(1, int(v));
          float t = v - a;
          for (int k = 0; k < 5; k++) {
            float fr = lerp(F[reg][a][k][0], F[reg][a + 1][k][0], t) * size, bw = lerp(F[reg][a][k][2], F[reg][a + 1][k][2], t) * 1.5f;
            fl[k].set(fr, fr / bw);
            ga[k] = db(lerp(F[reg][a][k][1], F[reg][a + 1][k][1], t) * 0.8f) * bw / fr * (k & 1 ? -1.f : 1.f);
          }
        }
        float y = 0.02f * x[i];
        for (int k = 0; k < 5; k++) fl[k].tick(x[i]), y += fl[k].bp * ga[k];
        o[i] += y * 3.2f;
      }
    }
  }
}

// ================================================================= struck tonal instruments
// Felt piano: inharmonic partials, two-stage decay, three detuned strings, hammer thump and felt noise.
inline void renderPiano(const Ctx& c, const Notes& ns, St& out, uint64_t seed, float felt = 1.f, float ped = 1.6f) {
  St y(c.n());
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    float f0 = mtof(e.p);
    long p = c.at(e.t), g = std::lround((e.d + ped) * BEAT);
    float T = 1.9f * std::pow(330.f / f0, 0.55f);
    long n = std::min(g + ms(400), secs(T * 5.5f));
    if (p + n < 0 || p > long(c.n()) || e.v <= 0) continue;
    Rng r(seed * 613 + k);
    float B = 0.00030f * std::pow(f0 / 261.6f, 1.1f), pan = clampf((e.p - 64.f) / 40.f, -0.6f, 0.6f);
    float fc = lerp(2600.f, 1050.f, felt) * (0.45f + 0.9f * e.v) + f0 * 0.6f;
    Buf L(n), R(n);
    for (int h = 1; h < 40; h++) {
      float fh = f0 * h * std::sqrt(1.f + B * h * h);
      if (fh > 9500.f) break;
      float a = std::pow(float(h), -0.85f) * std::exp(-fh / fc) * (0.35f + std::fabs(std::sin(PI * h * 0.121f)));
      if (a < 1e-5f) continue;
      float tau = T / (1.f + std::pow(fh / 2300.f, 1.15f));
      for (int s = 0; s < 3; s++) {
        float df = fh * cents((s - 1) * 0.7f + 0.35f * r.bi());
        double w = 2 * M_PI * df / SR, dF = std::exp(-1.0 / (tau * 0.28f * SR)), dS = std::exp(-1.0 / (tau * 1.25f * SR));
        double cw = std::cos(w), sw = std::sin(w), x = 0, q = 0, ph = 0.35 * r.bi() + (s == 1 ? 0.3 : 0.0);
        x = std::cos(ph), q = std::sin(ph);
        float eF = 0.72f * a, eS = 0.28f * a * (s == 1 ? 1.2f : 0.8f);
        float pl, pr;
        panGains(clampf(pan + (s - 1) * 0.35f, -0.9f, 0.9f), pl, pr);
        for (long i = 0; i < n; i++) {
          float v = float(q) * (eF + eS);
          L[i] += v * pl, R[i] += v * pr;
          eF *= float(dF), eS *= float(dS);
          double nx = x * cw - q * sw;
          q = x * sw + q * cw, x = nx;
        }
      }
    }
    Svf th, nb;
    th.set(150, 0.9f), nb.set(1100, 0.8f);
    float at = lerp(1.2f, 4.5f, felt);
    for (long i = 0; i < n; i++) {
      float t = 1000.f * i / SR, a = t < at ? 0.5f - 0.5f * std::cos(PI * t / at) : 1.f;
      if (i > g) a *= std::exp(-float(i - g) / (0.09f * SR));
      th.tick(r.g()), nb.tick(r.g());
      float nz = th.lp * 0.42f * std::exp(-t / 26.f) + nb.bp * 0.05f * std::exp(-t / 12.f);
      long j = p + i;
      if (j < 0 || j >= long(c.n())) continue;
      float m = e.v * 0.22f;
      y.L[j] += (L[i] + nz) * a * m, y.R[j] += (R[i] + nz * 0.9f) * a * m;
    }
  }
  out.add(y);
}
// Soundboard and room of the piano as a short dense response.
inline St pianoBody(uint64_t seed) {
  IrSpec s;
  s.len = 0.5f, s.rt = {0.5f, 0.45f, 0.4f, 0.32f, 0.26f, 0.2f, 0.14f, 0.09f, 0.06f};
  s.buildMs = 0.8f, s.early = 6, s.earlySpanMs = 12, s.earlyDb = -4, s.lowCorr = 0.8f, s.highCorr = 0.3f, s.seed = seed;
  return makeIr(s);
}

// Glass: a few inharmonic partials with long, beating tails.
inline void renderGlass(const Ctx& c, const Notes& ns, St& out, uint64_t seed, float decay = 2.6f, float bright = 1.f) {
  const float rt[8] = {1.f, 2.003f, 2.76f, 4.07f, 5.40f, 6.79f, 8.93f, 11.3f}, am[8] = {1.f, 0.32f, 0.22f, 0.2f, 0.16f, 0.08f, 0.07f, 0.04f}, dc[8] = {1.f, 0.7f, 0.5f, 0.36f, 0.25f, 0.17f, 0.12f, 0.08f};
  for (size_t k = 0; k < ns.size(); k++) {
    auto& e = ns[k];
    long p = c.at(e.t), n = secs(decay * 4.5);
    if (p + n < 0 || p > long(c.n()) || e.v <= 0) continue;
    Rng r(seed * 271 + k);
    float f0 = mtof(e.p), D = decay * std::pow(880.f / f0, 0.35f);
    for (int h = 0; h < 8; h++)
      for (int s = 0; s < 2; s++) {
        float f = f0 * rt[h] * cents((s ? 1.6f : -1.6f) + r.bi());
        if (f > 19000.f) continue;
        double w = 2 * M_PI * f / SR, d = std::exp(-1.0 / (D * dc[h] * SR)), cw = d * std::cos(w), sw = d * std::sin(w), ph = r.u() * 6.28;
        double a = am[h] * (h ? std::pow(bright * (0.4f + 0.6f * e.v), 0.6f + 0.15f * h) : 1.f) * e.v * 0.16f, x = std::cos(ph) * a, q = std::sin(ph) * a;
        float gl, gr;
        panGains((s ? 1 : -1) * (0.25f + 0.09f * h), gl, gr);
        for (long i = 0; i < n; i++) {
          float at = i < 72 ? (i + 1) / 72.f : 1.f;
          long j = p + i;
          if (j >= 0 && j < long(c.n())) out.L[j] += float(q) * gl * at, out.R[j] += float(q) * gr * at;
          double nx = x * cw - q * sw;
          q = x * sw + q * cw, x = nx;
        }
      }
  }
}

// ================================================================= cinematic effects
inline void addRiser(const Ctx& c, St& out, double b0, double b1, float amp, float fA, float fB, uint64_t seed, float power = 2.2f, float q = 1.1f) {
  if (!c.hits(b0, b1)) return;
  long p = c.at(b0), n = c.at(b1) - p;
  for (int ch = 0; ch < 2; ch++) {
    Rng r(seed * 7 + ch);
    Svf a, b;
    Buf& o = ch ? out.R : out.L;
    float lf = 0;
    for (long i = 0; i < n; i++) {
      float x = float(i) / n;
      if ((i & 15) == 0) {
        lf = std::sin(TAU * (0.35f * i / SR + ch * 0.27f)) * 0.18f;
        float f = fA * std::pow(fB / fA, x) * std::exp2(lf);
        a.set(f, q), b.set(f * 1.9f, q * 0.8f);
      }
      float w = r.g();
      a.tick(w), b.tick(w);
      float e = std::pow(x, power) * std::min(1.f, float(n - i) / ms(5));
      long j = p + i;
      if (j >= 0 && j < long(c.n())) o[j] += (a.bp + 0.6f * b.bp + 0.12f * b.hp * x) * e * amp;
    }
  }
}
// Tonal riser: a saw cluster gliding by semis with tremolo that speeds up.
inline void addToneRiser(const Ctx& c, St& out, double b0, double b1, float midi, float semis, float amp, float tr0, float tr1, uint64_t seed, float power = 1.8f) {
  if (!c.hits(b0, b1)) return;
  long p = c.at(b0), n = c.at(b1) - p;
  const Wave& w = sawWave();
  Rng r(seed);
  St y(n);
  for (int v = 0; v < 10; v++) {
    uint32_t ph = uint32_t(r.next());
    float det = 14.f * (v / 4.5f - 1.f), gl, gr, oct = v % 3 == 2 ? 12.f : 0.f;
    panGains((v & 1 ? 1.f : -1.f) * 0.8f, gl, gr);
    for (long i = 0; i < n; i += 64) {
      float x = float(i) / n, f = mtof(midi + oct + semis * std::pow(x, 1.4f)) * cents(det);
      uint32_t inc = phInc(f);
      const float* t = w.pick(f * 1.01f);
      for (long q = i; q < std::min(n, i + 64); q++) {
        float s = Wave::read(t, ph += inc) * 0.1f;
        y.L[q] += s * gl, y.R[q] += s * gr;
      }
    }
  }
  double tp = 0;
  Svf a[2];
  for (long i = 0; i < n; i++) {
    float x = float(i) / n;
    if ((i & 15) == 0)
      for (auto& s : a) s.set(350.f * std::pow(26.f, x), 0.9f);
    tp += lerp(tr0, tr1, x * x) / BEAT;
    float tr = 0.55f + 0.45f * std::cos(TAU * float(tp - std::floor(tp)));
    float e = std::pow(x, power) * tr * std::min(1.f, float(n - i) / ms(5)) * amp;
    a[0].tick(y.L[i]), a[1].tick(y.R[i]);
    long j = p + i;
    if (j >= 0 && j < long(c.n())) out.L[j] += a[0].lp * e, out.R[j] += a[1].lp * e;
  }
}
inline void addDownlifter(const Ctx& c, St& out, double b0, double b1, float amp, uint64_t seed) {
  if (!c.hits(b0, b1)) return;
  long p = c.at(b0), n = c.at(b1) - p;
  for (int ch = 0; ch < 2; ch++) {
    Rng r(seed * 7 + ch);
    Svf a;
    Buf& o = ch ? out.R : out.L;
    for (long i = 0; i < n; i++) {
      float x = float(i) / n;
      if ((i & 15) == 0) a.set(9000.f * std::pow(0.022f, std::pow(x, 0.7f)), 1.0f);
      a.tick(r.g());
      long j = p + i;
      if (j >= 0 && j < long(c.n())) o[j] += (a.bp + 0.35f * a.lp) * std::pow(1.f - x, 1.9f) * std::min(1.f, float(i) / ms(2)) * amp;
    }
  }
}
inline void addSubDrop(const Ctx& c, St& out, double b, float fA, float fB, float len, float amp) {
  long p = c.at(b), n = secs(len);
  double ph = 0;
  for (long i = 0; i < n; i++) {
    float t = float(i) / n, f = fB + (fA - fB) * std::exp(-t * 5.f);
    ph += f / SR;
    float e = std::min(1.f, float(i) / ms(3)) * std::pow(1.f - t, 1.3f) * amp, th = TAU * float(ph - std::floor(ph));
    long j = p + i;
    if (j < 0 || j >= long(c.n())) continue;
    float x = (std::sin(th) + 0.18f * std::sin(2 * th) + 0.06f * std::sin(3 * th)) * e;
    out.L[j] += x, out.R[j] += x;
  }
}
// Layered hit: sub boom, taiko cluster, air blast, crack and bent metal.
inline St makeImpact(float size, uint64_t seed) {
  size_t n = secs(2.2 + 1.6 * size);
  St y(n);
  Rng r(seed);
  double ph = 0;
  Buf bm(n);
  for (size_t i = 0; i < n; i++) {
    float t = float(i) / SR, f = 34.f + 88.f * std::exp(-t / 0.075f) + 300.f * std::exp(-t / 0.006f);
    ph += f / SR;
    bm[i] = std::sin(TAU * float(ph - std::floor(ph))) * std::exp(-t / (0.32f + 0.28f * size)) * std::min(1.f, t / 0.0006f);
  }
  drive(bm, 2.0f, 0.12f);
  St tk = makeTaiko(58, 0.42f, 1.1f, 5, 12, seed + 3);
  std::vector<Mode> md;
  for (int i = 0; i < 46; i++) {
    float f = 170.f * std::pow(24.f, r.u());
    md.push_back({f, 0.05f * (0.3f + r.u()) * std::pow(500.f / f, 0.25f), 0.25f + 0.8f * r.u() * std::pow(400.f / f, 0.3f)});
  }
  for (int ch = 0; ch < 2; ch++) {
    Buf &o = ch ? y.R : y.L, m(n);
    Rng q(seed * 5 + ch);
    addModes(m, md, q);
    Svf lp;
    Biquad hp = Biquad::hp(2200, 0.7);
    for (size_t i = 0; i < n; i++) {
      float t = float(i) / SR;
      if ((i & 15) == 0) lp.set(260.f + 12000.f * std::exp(-t / 0.16f), 0.75f);
      float w = q.g();
      lp.tick(w);
      float blast = lp.lp * (0.55f * std::exp(-t / 0.05f) + 0.26f * std::exp(-t / (0.32f * (1 + size))));
      o[i] = bm[i] * 0.85f + blast * 0.75f + hp.tick(w) * std::exp(-t / 0.004f) * 0.6f + m[i] * 0.55f;
    }
  }
  mixAt(y, tk, 0, 0.6f, 0.6f);
  monoLow(y, 120);
  drive(y, 1.5f, 0.05f, 0.7f);
  softClip(y, -0.5f, 0.7f);
  fadeEdges(y.L, 0, ms(300)), fadeEdges(y.R, 0, ms(300));
  normalize(y, 1.f);
  return y;
}
inline St reversed(const St& s) {
  St y = s;
  std::reverse(y.L.begin(), y.L.end()), std::reverse(y.R.begin(), y.R.end());
  return y;
}
// Wind that whistles in tune. It comes in gusts: every whistle falls silent for seconds, and rises in pitch as it swells.
inline void addTunedAir(const Ctx& c, St& out, double b0, double b1, const std::vector<float>& pitches, float amp, uint64_t seed, float q = 16.f) {
  long p = std::max(0L, c.at(b0)), e = std::min(long(c.n()), c.at(b1)), fade = secs(1.8);
  if (e <= p) return;
  for (int ch = 0; ch < 2; ch++) {
    Buf& o = ch ? out.R : out.L;
    for (size_t k = 0; k < pitches.size(); k++) {
      Rng r(seed * 91 + k * 2 + ch);
      Drift gu(seed * 17 + k, 0.24f, SR / 64.f), fl(seed * 29 + k, 1.7f, SR / 64.f), pi(seed * 19 + k * 3 + ch, 0.5f, SR / 64.f), pn(seed * 23 + k, 0.13f, SR / 64.f);
      Svf a, b;
      float f = mtof(pitches[k]), g = 0, high = std::pow(mtof(pitches[0]) / f, 0.9f);
      for (long i = p; i < e; i++) {
        if (((i - p) & 63) == 0) {
          float gust = smooth01(0.38f + 0.75f * gu.tick() + 0.12f * fl.tick()), pan = 0.5f + (ch ? 0.4f : -0.4f) * pn.tick();
          float ff = f * cents(-75.f + 95.f * gust + 12.f * pi.tick());
          a.set(ff, q), b.set(ff, q * 0.6f);
          g = std::pow(gust, 1.6f) * pan * high;
        }
        a.tick(r.g()), b.tick(a.bp);
        float ed = clampf(std::min(float(i - c.at(b0)) / fade, float(c.at(b1) - i) / fade), 0.f, 1.f);
        o[i] += b.bp * g * amp * std::sqrt(ed) * 0.05f;
      }
    }
  }
}
