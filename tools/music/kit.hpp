// kit.hpp: the drum kit, rendered once per run, and the sequencer that plays it.
#pragma once
#include "score.hpp"

inline St mono(const Buf& b) {
  St s;
  s.L = b, s.R = b;
  return s;
}

struct Kit {
  std::vector<St> kick, kickBig, snare, snareBig, ghost, hat, hatOpen, ride, crash, shaker, taikoLow, taikoMid, taikoHigh, tomHi, bkKick, bkSnare, impact, impactBig, clap, tick, rim, kickSoft;
  static const Kit& get() {
    static const Kit k = [] {
      Kit k;
      std::vector<std::function<void()>> j;
      auto many = [&](std::vector<St>& v, int n, std::function<St(int)> f) {
        v.resize(n);
        for (int i = 0; i < n; i++) j.push_back([&v, i, f] { v[i] = f(i); });
      };
      many(k.kick, 2, [](int i) { return mono(makeKick({49, 135, 1900, 38, 3.2f, 26, 42, 0.62f, 0.45f, 2.2f, 0.27f}, 40 + i)); });
      many(k.kickBig, 2, [](int i) { return mono(makeKick({43, 150, 2100, 44, 3.4f, 62, 105, 0.65f, 0.5f, 2.5f, 0.55f}, 50 + i)); });
      many(k.kickSoft, 2, [](int i) { return mono(makeKick({48, 90, 300, 26, 5.f, 30, 80, 0.06f, 0.2f, 1.3f, 0.4f}, 45 + i)); });
      many(k.snare, 3, [](int i) { return makeSnare({197.f + i, 0.62f, 1.f, 58, 1.f, 92, 1.1f, 0.5f, 0.45f, 0.5f}, 60 + i); });
      many(k.snareBig, 3, [](int i) { return makeSnare({196.f + i, 0.75f, 1.1f, 88, 1.f, 165, 1.1f, 0.9f, 0.9f, 0.f, 0.5f}, 70 + i); });
      many(k.ghost, 5, [](int i) { return makeSnare({215.f + 4 * i, 0.3f, 0.6f, 34, 0.9f, 42, 0.5f, 0.f, 0.2f, 1.f}, 80 + i); });
      many(k.hat, 8, [](int i) { return makeHat(24.f + 3.f * (i % 4), 0.4f, 90 + i); });
      many(k.hatOpen, 4, [](int i) { return makeHat(125.f + 12.f * i, 0.5f, 100 + i); });
      many(k.ride, 5, [](int i) { return makeCymbal(1.5f, 620, 0.55f, 0.8f, 110 + i); });
      many(k.crash, 3, [](int i) { return makeCymbal(4.2f, 330, 1.7f + 0.2f * i, 0.f, 120 + i); });
      many(k.shaker, 6, [](int i) { return makeShaker(13.f + 2 * (i % 3), 26.f, 130 + i); });
      many(k.taikoLow, 4, [](int i) { return makeTaiko(73.4f, 0.27f, 1.2f, 5, 13, 140 + i); });
      many(k.taikoMid, 4, [](int i) { return makeTaiko(98.f, 0.18f, 1.25f, 4, 10, 150 + i); });
      many(k.taikoHigh, 4, [](int i) { return makeTaiko(146.8f, 0.125f, 1.3f, 4, 8, 160 + i); });
      many(k.tomHi, 4, [](int i) { return makeTaiko(196.f, 0.09f, 1.2f, 2, 5, 170 + i); });
      many(k.bkKick, 3, [](int i) { return mono(makeKick({62, 120, 900, 18, 3.f, 18, 48, 0.8f, 0.8f, 1.5f, 0.26f}, 180 + i)); });
      many(k.bkSnare, 4, [](int i) { return makeSnare({232.f + 3 * i, 0.35f, 0.8f, 46, 1.1f, 78, 0.9f, 0.f, 0.35f, 1.5f}, 190 + i); });
      many(k.clap, 3, [](int i) { return makeSnare({240.f, 0.2f, 0.12f, 20, 0.25f, 90, 0.2f, 1.6f, 0.45f, 0.f}, 200 + i); });
      many(k.impact, 3, [](int i) { return makeImpact(0.35f, 210 + i); });
      many(k.impactBig, 2, [](int i) { return makeImpact(1.0f, 220 + i); });
      many(k.tick, 4, [](int i) { return makeHat(9.f + i, 0.2f, 230 + i); });
      many(k.rim, 3, [](int i) { return makeSnare({430.f + 6 * i, 0.15f, 0.9f, 20, 0.35f, 22, 0.7f, 0.f, 0.2f, 0.f}, 240 + i); });
      parallel(3, j);
      return k;
    }();
    return k;
  }
};

struct Play {
  float swingMs = 0;   // delay of the off-beat sixteenths
  float humanMs = 0;   // random timing
  float velPow = 1.25f;
  float dull = 0;      // soft hits lose treble
  float humanVel = 0;
  float gain = 1;
  float panSpread = 0;
};
inline void play(const Ctx& c, St& out, const std::vector<Trig>& h, const std::vector<St>& var, const Play& p, uint64_t seed) {
  Rng r(seed);
  int last = -1;
  for (auto& k : h) {
    double st = k.beat * 4, fr = st - std::floor(st);
    bool off = fr < 1e-6 && (std::lround(st) & 1);
    float j = p.humanMs * clampf(r.g() * 0.5f, -1.f, 1.f), v = clampf(k.vel * (1.f + p.humanVel * r.bi()), 0.02f, 1.2f), pn = p.panSpread * r.bi();
    int i = int(r.next() % var.size());
    if (i == last && var.size() > 1) i = (i + 1) % int(var.size());
    last = i;
    long pos = c.at(k.beat) + ms(j + (off ? p.swingMs : 0.f));
    if (pos + long(var[i].size()) < 0 || pos > long(c.n())) continue;
    float g = std::pow(v, p.velPow) * p.gain, gl, gr;
    panGains(pn, gl, gr);
    if (p.dull > 0 && v < 0.95f) {
      St x = var[i];
      float a = 1.f - std::exp(-TAU * (18000.f * std::pow(v, 1.f + 2.f * p.dull)) / SR);
      float zl = 0, zr = 0;
      for (size_t q = 0; q < x.size(); q++) zl += a * (x.L[q] - zl), zr += a * (x.R[q] - zr), x.L[q] = zl, x.R[q] = zr;
      mixAt(out, x, pos, g * gl, g * gr);
    } else
      mixAt(out, var[i], pos, g * gl, g * gr);
  }
}
