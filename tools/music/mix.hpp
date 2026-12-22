// mix.hpp: strips, sends, stem buses and a mastering chain that only uses gains and linear filters after the
// stem buses, so the mastered stems always add up to the mastered mix.
#pragma once
#include <chrono>
#include <fstream>
#include "inst.hpp"

enum Stem { DRUMS, BASS, HARM, LEAD, ATMOS, INTENS, NSTEM };
inline const char* stemName(int s) {
  static const char* n[] = {"drums", "bass", "harmony", "lead", "atmos", "intensity"};
  return n[s];
}
enum Rev { ROOM, PLATE, HALL, ALPS, NREV };

struct Strip {
  std::string name;
  Stem stem = HARM;
  float lufs = -20;                       // loudness of the strip in the mix while it plays
  std::array<float, NREV> rev{0, 0, 0, 0};  // send levels, linear
  float d8 = 0, d4 = 0;                   // dotted eighth ping-pong, wide quarter
  Duck kick, snare;                       // sidechain depths in dB
  float pan = 0, wid = 1;
  Curve vol = 0.f;                        // dB over beats
  std::function<void(const Ctx&, St&)> render;
  std::function<void(St&)> insert;
  bool normalise = true;
};

struct ScoreNote {
  std::string track;
  Note n;
};

struct Song {
  std::string name;
  double beats = 0;       // musical length
  double tail = 0;        // extra beats rendered after it
  bool loop = false;      // rendered as two passes of a periodic signal
  std::vector<Strip> strips;
  std::vector<Trig> kicks, snares;  // drive the sidechain
  std::vector<ScoreNote> score;
  float target = -14;     // integrated LUFS
  double lufs0 = 0, lufs1 = 0;  // beats over which the target is measured
  float ceil = -1.6f;
  Eq masterEq = Eq().ls(130, 2.0).peak(900, 0.8, -1.0);
  std::array<Curve, NSTEM> stemVol;  // dB
  Curve master = 0.f;     // dB, before the limiter
  std::vector<std::function<void(const Ctx&, std::vector<St>&)>> edits;  // tape stops, stutters
  float glue = 1.f;
  float musicCeil = -6.9f;  // peak level of everything but the drums, dB before the master gain
  float busKick = 2.5f, busSnare = 3.5f;  // the whole music bus steps back under kick and snare
  float retDuck = 5.f;    // dB the reverb and delay returns move out of the way of kick and snare

  Notes log(const std::string& tr, Notes n) {
    for (auto& x : n) score.push_back({tr, x});
    return n;
  }
  Strip& add(Strip s) {
    strips.push_back(std::move(s));
    return strips.back();
  }
};

struct Halls {
  St ir[NREV];
  static const Halls& get() {
    static const Halls h = [] {
      Halls h;
      std::vector<std::function<void()>> j;
      j.push_back([&] {
        IrSpec s;
        s.len = 0.75f, s.rt = {0.55f, 0.6f, 0.55f, 0.5f, 0.48f, 0.45f, 0.4f, 0.32f, 0.22f};
        s.buildMs = 1.5f, s.early = 22, s.earlySpanMs = 38, s.earlyDb = 1, s.seed = 11;
        h.ir[ROOM] = makeIr(s);
      });
      j.push_back([&] {
        IrSpec s;
        s.len = 2.6f, s.rt = {1.2f, 1.5f, 1.7f, 1.8f, 1.75f, 1.6f, 1.35f, 1.0f, 0.7f};
        s.buildMs = 5, s.early = 10, s.earlySpanMs = 40, s.earlyDb = -8, s.predelayMs = 18, s.seed = 12, s.lowCorr = 0.5f, s.highCorr = 0.f;
        h.ir[PLATE] = makeIr(s);
      });
      j.push_back([&] {
        IrSpec s;
        s.len = 4.6f, s.rt = {2.6f, 3.0f, 3.2f, 3.1f, 2.8f, 2.4f, 1.8f, 1.2f, 0.8f};
        s.buildMs = 28, s.early = 26, s.earlySpanMs = 110, s.earlyDb = -3, s.predelayMs = 26, s.seed = 13;
        h.ir[HALL] = makeIr(s);
      });
      j.push_back([&] {  // open mountain face: late, separate wall echoes inside a long dark bloom
        IrSpec s;
        s.len = 8.5f, s.rt = {5.0f, 6.0f, 6.6f, 6.4f, 5.6f, 4.4f, 3.0f, 1.8f, 1.0f};
        s.buildMs = 160, s.early = 8, s.earlySpanMs = 140, s.earlyDb = -9, s.predelayMs = 45, s.seed = 14, s.highCorr = -0.1f;
        s.echoes = {{{0.41f, -4.f, 70.f, 3200.f}}, {{0.73f, -6.f, 100.f, 2300.f}}, {{1.18f, -9.f, 150.f, 1600.f}}, {{1.71f, -12.f, 210.f, 1150.f}}, {{2.45f, -15.5f, 290.f, 800.f}}};
        h.ir[ALPS] = makeIr(s);
      });
      parallel(3, j);
      return h;
    }();
    return h;
  }
};

struct GainCache {
  std::string path;
  std::map<std::string, float> g;
  std::mutex mu;
  bool update = true;
  void load(const std::string& p) {
    path = p;
    std::ifstream f(p);
    std::string k;
    float v;
    while (f >> k >> v) g[k] = v;
  }
  void save() {
    std::ofstream f(path);
    for (auto& x : g) f << x.first << " " << x.second << "\n";
  }
};

struct Options {
  int threads = 3;
  double from = -1, to = -1;  // beats, for partial renders
  std::vector<std::string> solo, mute;
  bool dry = false, verbose = true, level = false;  // level: find the master gain again on an excerpt
};

inline double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Runs an insert chain only where the strip sounds. Gaps shorter than 1.5 s stay joined, tails get 0.7 s.
inline void insertActive(St& x, const std::function<void(St&)>& f) {
  const long n = long(x.size()), B = SR / 10, gap = 15, tail = secs(0.7);
  if (n < 20L * SR) return f(x);
  std::vector<std::pair<long, long>> seg;
  for (long b = 0, last = -1000; b * B < n; b++) {
    float m = 0;
    for (long i = b * B; i < std::min(n, (b + 1) * B); i++) m = std::max(m, std::max(std::fabs(x.L[i]), std::fabs(x.R[i])));
    if (m < 1e-7f) continue;
    if (b - last > gap) seg.push_back({b * B, 0});
    seg.back().second = std::min(n, (b + 1) * B + tail), last = b;
  }
  for (auto& g : seg) {
    St y;
    y.L.assign(x.L.begin() + g.first, x.L.begin() + g.second), y.R.assign(x.R.begin() + g.first, x.R.begin() + g.second);
    f(y);
    std::copy(y.L.begin(), y.L.end(), x.L.begin() + g.first), std::copy(y.R.begin(), y.R.end(), x.R.begin() + g.first);
  }
}

struct Rendered {
  Ctx ctx;
  std::vector<St> stems;  // mastered
  St mix;
  Buf limiter;
  float gainDb = 0;
};

inline Rendered renderSong(Song& s, GainCache& gc, const Options& opt) {
  double T0 = now();
  Ctx c;
  bool partial = opt.from >= 0;
  c.t0 = partial ? std::lround(opt.from * BEAT) : 0;
  c.t1 = partial ? std::lround(opt.to * BEAT) : std::lround((s.beats + s.tail) * BEAT);
  // Loops: strips render one pass plus their voice tails, the tails fold back onto the start, and the now periodic
  // dry signal runs through the effects twice. The second pass is seamless without any crossfade.
  const bool loop = s.loop && !partial;
  Ctx cs = c;
  const long N1 = std::lround(s.beats * BEAT);
  if (loop) cs.t1 = N1 + secs(16), c.t1 = 2 * N1 + BEAT;
  size_t n = c.n();
  if (loop) {
    size_t a = s.kicks.size(), b = s.snares.size();
    for (int k = 1; k < 3; k++) {
      for (size_t i = 0; i < a; i++) s.kicks.push_back({s.kicks[i].beat + k * s.beats, s.kicks[i].vel});
      for (size_t i = 0; i < b; i++) s.snares.push_back({s.snares[i].beat + k * s.beats, s.snares[i].vel});
    }
  }
  const Halls& halls = Halls::get();
  Buf dk = duckEnv(s.kicks, c.t0, n, 3, 34, 140), ds = duckEnv(s.snares, c.t0, n, 2, 36, 125);

  struct Bus {
    St dry, rev[NREV], d8, d4;
    std::mutex mu;
    bool used = false, r[NREV] = {}, u8 = false, u4 = false;
  };
  std::vector<std::unique_ptr<Bus>> bus;
  for (int i = 0; i < NSTEM; i++) bus.push_back(std::make_unique<Bus>());

  std::vector<std::function<void()>> jobs;
  std::mutex pm;
  std::vector<std::string> report, order;
  for (auto& st : s.strips) {
    auto has = [&](const std::vector<std::string>& v) { return std::any_of(v.begin(), v.end(), [&](const std::string& k) { return st.name.rfind(k, 0) == 0 || k == stemName(st.stem); }); };
    if (!opt.solo.empty() && !has(opt.solo)) continue;
    if (has(opt.mute)) continue;
    order.push_back(st.name);
    jobs.push_back([&, sp = &st] {
      double a = now();
      const Strip& t = *sp;
      St x(cs.n());
      t.render(cs, x);
      if (peakOf(x) < 1e-7f) return;
      double a1 = now();
      if (t.insert) insertActive(x, t.insert);
      double a2 = now();
      if (t.normalise) {
        std::string key = s.name + "/" + t.name;
        float g = 0;
        bool have = false;
        if (partial) {
          std::lock_guard<std::mutex> l(gc.mu);
          auto it = gc.g.find(key);
          if (it != gc.g.end()) g = it->second, have = true;
        }
        if (!have) {
          g = -lufs(x);
          if (g > 90) g = 0;
          if (!partial) {
            std::lock_guard<std::mutex> l(gc.mu);
            gc.g[key] = g;
          }
        }
        x.gain(db(g + t.lufs));
      } else
        x.gain(db(t.lufs));
      if (t.wid != 1.f) width(x, t.wid);
      if (t.pan != 0.f) {
        float l, r;
        panGains(t.pan, l, r);
        for (auto& v : x.L) v *= l;
        for (auto& v : x.R) v *= r;
      }
      if (!t.vol.constant() || t.vol.at(0) != 0.f) {
        float g0 = db(t.vol.at(cs.beat(0)));
        for (size_t i = 0; i < x.size(); i += 64) {
          float g1 = db(t.vol.at(cs.beat(long(i) + 64)));
          for (size_t q = i; q < std::min(x.size(), i + 64); q++) {
            float g = lerp(g0, g1, float(q - i) / 64.f);
            x.L[q] *= g, x.R[q] *= g;
          }
          g0 = g1;
        }
      }
      if (loop) {
        St y(n);
        for (size_t i = N1; i < x.size(); i++) x.L[i - N1] += x.L[i], x.R[i - N1] += x.R[i];
        for (size_t i = 0; i < n; i++) y.L[i] = x.L[i % N1], y.R[i] = x.R[i % N1];
        x = std::move(y);
      }
      applyDuck(x, dk, t.kick), applyDuck(x, ds, t.snare);
      Bus& b = *bus[t.stem];
      std::lock_guard<std::mutex> l(b.mu);
      if (!b.used) b.dry = St(n), b.used = true;
      b.dry.add(x);
      for (int r = 0; r < NREV; r++)
        if (t.rev[r] > 0 && !opt.dry) {
          if (!b.r[r]) b.rev[r] = St(n), b.r[r] = true;
          b.rev[r].add(x, t.rev[r]);
        }
      if (t.d8 > 0 && !opt.dry) {
        if (!b.u8) b.d8 = St(n), b.u8 = true;
        b.d8.add(x, t.d8);
      }
      if (t.d4 > 0 && !opt.dry) {
        if (!b.u4) b.d4 = St(n), b.u4 = true;
        b.d4.add(x, t.d4);
      }
      char m[160];
      std::snprintf(m, sizeof m, "%6.2fs  %-14s %-9s synth %.2f  insert %.2f", now() - a, t.name.c_str(), stemName(t.stem), a1 - a, a2 - a1);
      std::lock_guard<std::mutex> l2(pm);
      report.push_back(m);
    });
  }
  // the slowest strip must not start last
  for (size_t i = 0; i < jobs.size(); i++)
    if (order[i].rfind("int.", 0) == 0 || order[i] == "choir" || order[i] == "saws" || order[i] == "pad") std::rotate(jobs.begin(), jobs.begin() + i, jobs.begin() + i + 1), std::rotate(order.begin(), order.begin() + i, order.begin() + i + 1);
  parallel(opt.threads, jobs);
  double T1 = now();

  // delays first (they feed the hall), then reverbs
  Rendered out;
  out.ctx = c;
  out.stems.assign(NSTEM, St());
  jobs.clear();
  for (int i = 0; i < NSTEM; i++)
    jobs.push_back([&, i] {
      Bus& b = *bus[i];
      if (!b.used) return;
      St wet(n);
      if (b.u8) tempoDelay(b.d8, wet, {0.75, 0.42f, 4800, 380, 1.f});
      if (b.u4) tempoDelay(b.d4, wet, {1.0, 0.36f, 3800, 320, 1.f, 1.5});
      if (b.u8 || b.u4) {
        if (!b.r[HALL]) b.rev[HALL] = St(n), b.r[HALL] = true;
        b.rev[HALL].add(wet, 0.25f);
        applyDuck(wet, dk, {s.retDuck, s.retDuck, s.retDuck * 0.6f}), applyDuck(wet, ds, {s.retDuck, s.retDuck, s.retDuck * 0.6f});
        b.dry.add(wet);
      }
    });
  parallel(opt.threads, jobs);
  jobs.clear();
  for (int i = 0; i < NSTEM; i++)
    for (int r = 0; r < NREV; r++) {
      if (!bus[i]->r[r]) continue;
      jobs.push_back([&, i, r] {
        Bus& b = *bus[i];
        St y = reverb(b.rev[r], halls.ir[r]);
        b.rev[r] = St();
        const float hp[NREV] = {130, 260, 190, 150};
        Eq().hp(hp[r], 4).run(y);
        if (r != ROOM) applyDuck(y, dk, {s.retDuck, s.retDuck, s.retDuck * 0.6f}), applyDuck(y, ds, {s.retDuck * 0.6f, s.retDuck * 0.6f, s.retDuck * 0.4f});
        monoLow(y, 160);
        std::lock_guard<std::mutex> l(b.mu);
        b.dry.add(y);
      });
    }
  parallel(opt.threads, jobs);
  for (int i = 0; i < NSTEM; i++) out.stems[i] = bus[i]->used ? std::move(bus[i]->dry) : St(n);
  bus.clear();
  for (auto& e : s.edits) e(c, out.stems);
  double T2 = now();

  // stem buses: glue and peak control on drums and intensity, mono-safe low end everywhere
  jobs.clear();
  for (int i = 0; i < NSTEM; i++)
    jobs.push_back([&, i] {
      St& x = out.stems[i];
      if (peakOf(x) < 1e-7f) return;
      if (i == DRUMS) {
        compress(x, {-10.f, 2.0f, 8, 25, 110, 0, 1, 120});
        softClip(x, -6.2f, 0.6f);  // the peaks are shaved here, not by the limiter that everyone shares
      }
      if (i == INTENS) compress(x, {-20.f, 2.0f, 8, 15, 120, 0, 1, 120}), softClip(x, -7.f, 0.6f);
      if (i == BASS) softClip(x, -6.f, 0.6f);
      if (i == LEAD || i == HARM) softClip(x, -7.f, 0.65f);
      monoLow(x, 125);
      if (!s.stemVol[i].p.empty())
        for (size_t q = 0; q < n; q++) {
          static thread_local float g = 1;
          if ((q & 63) == 0) g = db(s.stemVol[i].at(c.beat(long(q))));
          x.L[q] *= g, x.R[q] *= g;
        }
      s.masterEq.run(x);
      // Air comes from the synths. Drums and percussion give up their fizz for it.
      if (i == DRUMS) Eq().peak(200, 1.6, -1.5).hs(6500, -5.0).run(x);
      if (i == INTENS) Eq().hs(7500, -2.5).run(x);
      if (i == HARM || i == LEAD) Eq().hs(7800, 2.5).run(x);
    });
  parallel(opt.threads, jobs);

  // Music bus: everything but the drums is glued in four bands and peak limited by itself, then steps back under kick
  // and snare. All of it is gain computed on the bus and applied to every stem of the bus.
  auto sum = [&](bool drums) {
    St m(n);
    for (int i = 0; i < NSTEM; i++)
      if (drums || i != DRUMS) m.add(out.stems[i]);
    return m;
  };
  auto music = [&](const std::function<void(St&)>& f) {
    jobs.clear();
    for (int i = 0; i < NSTEM; i++)
      if (i != DRUMS) jobs.push_back([&, i] { f(out.stems[i]); });
    parallel(opt.threads, jobs);
  };
  auto scale = [n](St& x, const Buf& g, float k = 1.f) {
    for (size_t i = 0; i < n; i++) x.L[i] *= g[i] * k, x.R[i] *= g[i] * k;
  };
  {
    const double X[3] = {110, 700, 4200};
    auto split = [&](const Buf& x, std::array<Buf, 4>& b) {
      Buf r, r2;
      lr4(x, X[0], b[0], r), lr4ap(b[0], X[1]), lr4ap(b[0], X[2]);
      lr4(r, X[1], b[1], r2), lr4ap(b[1], X[2]);
      lr4(r2, X[2], b[2], b[3]);
    };
    St m = sum(false);
    std::array<Buf, 4> bl, br, g;
    std::vector<std::function<void()>> two = {[&] { split(m.L, bl); }, [&] { split(m.R, br); }};
    parallel(2, two);
    const float thr[4] = {-18, -20, -24, -30}, rat[4] = {2.2f, 2.0f, 2.0f, 2.0f}, at[4] = {28, 20, 12, 6}, re[4] = {220, 200, 180, 150};
    jobs.clear();
    for (int k = 0; k < 4; k++)
      jobs.push_back([&, k] {
        g[k].resize(n);
        float ca = 1.f - std::exp(-1.f / (at[k] * SR * 0.001f)), cr = 1.f - std::exp(-1.f / (re[k] * SR * 0.001f)), e = 0, gd = 0;
        for (size_t i = 0; i < n; i++) {
          float p = 0.5f * (bl[k][i] * bl[k][i] + br[k][i] * br[k][i]);
          e += (p - e) * (1.f / (0.004f * SR));
          float o = 10.f * std::log10(e + 1e-9f) - thr[k], kn = 10.f, t = o <= -kn / 2 ? 0.f : (o >= kn / 2 ? o : (o + kn / 2) * (o + kn / 2) / (2 * kn));
          t *= (1.f / rat[k] - 1.f) * s.glue;
          gd += (t - gd) * (t < gd ? ca : cr);
          g[k][i] = std::exp(gd * 0.115129f);
        }
      });
    parallel(opt.threads, jobs);
    music([&](St& x) {
      for (int ch = 0; ch < 2; ch++) {
        Buf& y = ch ? x.R : x.L;
        std::array<Buf, 4> b;
        split(y, b);
        for (size_t i = 0; i < n; i++) y[i] = b[0][i] * g[0][i] + b[1][i] * g[1][i] + b[2][i] * g[2][i] + b[3][i] * g[3][i];
      }
    });
    Buf lim = limiterGain(sum(false), s.musicCeil, nullptr, 3.f, 70, 300);
    for (size_t i = 0; i < n; i++) lim[i] *= std::exp(-0.115129f * std::max(dk[i] * s.busKick, ds[i] * s.busSnare));
    music([&](St& x) { scale(x, lim); });
  }
  St mix = sum(true);
  if (!s.master.constant())
    for (size_t i = 0; i < n; i++) {
      float g = db(s.master.at(c.beat(long(i))));
      mix.L[i] *= g, mix.R[i] *= g;
      for (auto& x : out.stems) x.L[i] *= g, x.R[i] *= g;
    }

  // drive into the limiter until the measured region reaches the target
  std::string key = s.name + "/_master";
  float gain = 0;
  if (partial && !opt.level && gc.g.count(key))
    gain = gc.g[key];
  else {
    long a = partial ? 0 : std::lround(s.lufs0 * BEAT), b = partial ? long(n) : std::lround((s.lufs1 > 0 ? s.lufs1 : s.beats) * BEAT);
    if (loop) a += N1, b += N1;
    St reg;
    reg.L.assign(mix.L.begin() + a, mix.L.begin() + b), reg.R.assign(mix.R.begin() + a, mix.R.begin() + b);
    gain = s.target - lufs(reg);
    for (int it = 0; it < 4; it++) {
      St y = reg;
      y.gain(db(gain));
      Buf g = limiterGain(y, s.ceil);
      for (size_t i = 0; i < y.size(); i++) y.L[i] *= g[i], y.R[i] *= g[i];
      float e = s.target - lufs(y);
      gain += e * 1.15f;
      if (std::fabs(e) < 0.08f) break;
    }
    if (!partial) gc.g[key] = gain;
  }
  mix.gain(db(gain));
  St base = mix;  // the game may play without the intensity layer, and that mix can peak higher than the full one
  base.add(out.stems[INTENS], -db(gain));
  Buf g = limiterGain(mix, s.ceil, &base);
  scale(mix, g);
  jobs.clear();
  for (auto& x : out.stems) jobs.push_back([&, px = &x] { scale(*px, g, db(gain)); });
  parallel(opt.threads, jobs);
  out.mix = std::move(mix);
  out.limiter = g;
  out.gainDb = gain;
  double T3 = now();
  if (opt.verbose) {
    std::sort(report.rbegin(), report.rend());
    for (auto& r : report) std::printf("%s\n", r.c_str());
    float mn = 1;
    double av = 0;
    for (float x : g) mn = std::min(mn, x), av += x;
    std::printf("[%s] %.1f s of audio in %.1f s (strips %.1f, space %.1f, master %.1f)  drive %+.1f dB, limiter max %.1f dB, mean %.2f dB, %.2f LUFS\n", s.name.c_str(), double(n) / SR, T3 - T0, T1 - T0, T2 - T1, T3 - T2, gain, a2db(mn), a2db(float(av / n)), lufs(out.mix));
  }
  return out;
}
