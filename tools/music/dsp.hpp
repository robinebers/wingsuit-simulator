// dsp.hpp: buffers, maths, oscillators, filters, FFT convolution, oversampling.
// Everything is offline, 48 kHz float. The musical grid is 180 BPM, so one beat is exactly 16000 samples.
#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr int SR = 48000;
constexpr long BEAT = 16000;  // samples per beat at 180 BPM
constexpr long BAR = 64000;
constexpr float PI = 3.14159265358979323846f;
constexpr float TAU = 6.28318530717958647692f;
using Buf = std::vector<float>;

struct St {
  Buf L, R;
  St(size_t n = 0) : L(n, 0.f), R(n, 0.f) {}
  size_t size() const { return L.size(); }
  void gain(float g) {
    for (auto& x : L) x *= g;
    for (auto& x : R) x *= g;
  }
  void add(const St& o, float g = 1.f) {
    size_t n = std::min(size(), o.size());
    for (size_t i = 0; i < n; i++) L[i] += g * o.L[i], R[i] += g * o.R[i];
  }
};

inline float db(float d) { return std::pow(10.f, d * 0.05f); }
inline float a2db(float a) { return 20.f * std::log10(std::max(a, 1e-9f)); }
inline float mtof(float m) { return 440.f * std::exp2((m - 69.f) / 12.f); }
inline float cents(float c) { return std::exp2(c / 1200.f); }
inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
inline float lerp(float a, float b, float t) { return a + (b - a) * t; }
inline float smooth01(float x) {
  x = clampf(x, 0.f, 1.f);
  return x * x * (3.f - 2.f * x);
}
inline long secs(double s) { return std::lround(s * SR); }
inline long ms(double m) { return std::lround(m * SR / 1000.0); }

// ---------------------------------------------------------------- random
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed = 1) : s(seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) { next(); }
  inline uint64_t next() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  inline float u() { return float(next() >> 40) * (1.f / 16777216.f); }
  inline float bi() { return u() * 2.f - 1.f; }
  inline float g() { return (u() + u() + u() + u() + u() + u() - 3.f) * 1.4142f; }  // close to gaussian, sigma 1
  inline float range(float a, float b) { return a + (b - a) * u(); }
};
inline uint64_t hashStr(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (char c : s) h = (h ^ uint8_t(c)) * 1099511628211ull;
  return h;
}

// Smooth random walk used for analogue drift. Value stays roughly in -1..1.
struct Drift {
  Rng r;
  float a, b, ph = 0, inc;
  Drift(uint64_t seed, float hz, float ctrlRate) : r(seed), inc(hz / ctrlRate) {
    a = r.g() * 0.6f;
    b = r.g() * 0.6f;
    ph = r.u();
  }
  inline float tick() {
    ph += inc;
    if (ph >= 1.f) {
      ph -= 1.f;
      a = b;
      b = r.g() * 0.6f;
    }
    float t = ph * ph * (3.f - 2.f * ph);
    return a + (b - a) * t;
  }
};

// ---------------------------------------------------------------- automation curve, x in beats
struct Curve {
  std::vector<std::pair<double, float>> p;
  bool log = false;
  Curve() {}
  Curve(float c) { p = {{0.0, c}}; }
  Curve(std::initializer_list<std::pair<double, float>> l, bool lg = false) : p(l), log(lg) {}
  float at(double x) const {
    if (p.empty()) return 1.f;
    if (x <= p.front().first) return p.front().second;
    if (x >= p.back().first) return p.back().second;
    size_t lo = 0, hi = p.size() - 1;
    while (hi - lo > 1) {
      size_t m = (lo + hi) / 2;
      (p[m].first <= x ? lo : hi) = m;
    }
    double w = p[hi].first - p[lo].first;
    float t = w > 0 ? float((x - p[lo].first) / w) : 1.f;
    if (log) return p[lo].second * std::pow(p[hi].second / p[lo].second, t);
    return p[lo].second + (p[hi].second - p[lo].second) * t;
  }
  bool constant() const { return p.size() < 2; }
};

// ---------------------------------------------------------------- small complex FFT (table building)
inline void cfft(std::vector<std::complex<double>>& a, bool inv) {
  size_t n = a.size();
  for (size_t i = 1, j = 0; i < n; i++) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    double ang = 2 * M_PI / double(len) * (inv ? 1 : -1);
    std::complex<double> wl(std::cos(ang), std::sin(ang));
    for (size_t i = 0; i < n; i += len) {
      std::complex<double> w(1);
      for (size_t k = 0; k < len / 2; k++) {
        auto u = a[i + k], v = a[i + k + len / 2] * w;
        a[i + k] = u + v;
        a[i + k + len / 2] = u - v;
        w *= wl;
      }
    }
  }
}

// ---------------------------------------------------------------- band-limited wavetable oscillator
struct Wave {
  static constexpr int BITS = 12, N = 1 << BITS;
  struct Mip {
    float fmax;
    Buf t;
  };
  std::vector<Mip> m;
  // harm(k) returns the sine amplitude of harmonic k. rate is the sample rate the table will be played at.
  Wave(const std::function<float(int)>& harm, float rate = SR, float top = 21000.f) {
    const float step = std::exp2(0.25f);
    for (float f = 14.f; f < 12000.f; f *= step) {
      float fm = f * step;
      int K = std::min(N / 2 - 1, std::max(1, int(std::min(top, rate * 0.46f) / fm)));
      std::vector<std::complex<double>> a(N);
      for (int k = 1; k <= K; k++) {
        double w = harm(k);
        double x = double(k) / K;
        if (x > 0.85 && K > 8) w *= 0.5 + 0.5 * std::cos(M_PI * (x - 0.85) / 0.15);
        a[k] = std::complex<double>(0, -w * 0.5);
        a[N - k] = std::complex<double>(0, w * 0.5);
      }
      cfft(a, true);
      Mip mm;
      mm.fmax = fm;
      mm.t.resize(N + 4);
      for (int i = 0; i < N + 4; i++) mm.t[i] = float(a[(i + N - 1) % N].real());
      m.push_back(std::move(mm));
    }
  }
  inline const float* pick(float f) const {
    for (auto& x : m)
      if (f <= x.fmax) return x.t.data();
    return m.back().t.data();
  }
  static inline float read(const float* t, uint32_t ph) {
    uint32_t i = ph >> (32 - BITS);
    float f = float(ph & ((1u << (32 - BITS)) - 1)) * (1.f / float(1u << (32 - BITS)));
    const float *q = t + i, a = q[0], b = q[1], c = q[2], d = q[3];
    float c1 = 0.5f * (c - a), c2 = a - 2.5f * b + 2.f * c - 0.5f * d, c3 = 0.5f * (d - a) + 1.5f * (b - c);
    return ((c3 * f + c2) * f + c1) * f + b;
  }
};
inline uint32_t phInc(double f, double rate = SR) { return uint32_t(int64_t(f / rate * 4294967296.0)); }

inline const Wave& sawWave() {
  static const Wave w([](int k) { return (2.f / PI) * ((k & 1) ? 1.f : -1.f) / k; });
  return w;
}
inline const Wave& sawWave4() {  // for voices that run at 4x
  static const Wave w([](int k) { return (2.f / PI) * ((k & 1) ? 1.f : -1.f) / k; }, SR * 4, 30000.f);
  return w;
}
inline const Wave& squareWave() {
  static const Wave w([](int k) { return (k & 1) ? (4.f / PI) / k : 0.f; });
  return w;
}
// Soft glottal pulse: steeper than a saw, used by the choir.
inline const Wave& glottalWave() {
  static const Wave w([](int k) { return 1.1f / (k * std::sqrt(1.f + 0.05f * k * k)) * ((k % 3 == 0) ? 0.82f : 1.f); });
  return w;
}

// ---------------------------------------------------------------- filters
struct Svf {  // Zavalishin/Simper TPT state variable filter
  float s1 = 0, s2 = 0, a1 = 0, a2 = 0, a3 = 0, k = 1, lp = 0, bp = 0, hp = 0;
  inline void set(float fc, float q, float rate = SR) {
    fc = clampf(fc, 8.f, rate * 0.47f);
    float g = std::tan(PI * fc / rate);
    k = 1.f / q;
    a1 = 1.f / (1.f + g * (g + k));
    a2 = g * a1;
    a3 = g * a2;
  }
  inline void tick(float x) {
    float v3 = x - s2, v1 = a1 * s1 + a2 * v3, v2 = s2 + a2 * s1 + a3 * v3;
    s1 = 2.f * v1 - s1;
    s2 = 2.f * v2 - s2;
    lp = v2;
    bp = v1;
    hp = x - k * v1 - v2;
  }
};

struct Biquad {
  double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
  inline float tick(float x) {
    double y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return float(y);
  }
  void norm(double B0, double B1, double B2, double A0, double A1, double A2) {
    b0 = B0 / A0, b1 = B1 / A0, b2 = B2 / A0, a1 = A1 / A0, a2 = A2 / A0;
  }
  static Biquad lp(double f, double q) {
    Biquad b;
    double w = 2 * M_PI * f / SR, c = std::cos(w), al = std::sin(w) / (2 * q);
    b.norm((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al);
    return b;
  }
  static Biquad hp(double f, double q) {
    Biquad b;
    double w = 2 * M_PI * f / SR, c = std::cos(w), al = std::sin(w) / (2 * q);
    b.norm((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al);
    return b;
  }
  static Biquad bp(double f, double q) {
    Biquad b;
    double w = 2 * M_PI * f / SR, c = std::cos(w), al = std::sin(w) / (2 * q);
    b.norm(al, 0, -al, 1 + al, -2 * c, 1 - al);
    return b;
  }
  static Biquad ap(double f, double q) {
    Biquad b;
    double w = 2 * M_PI * f / SR, c = std::cos(w), al = std::sin(w) / (2 * q);
    b.norm(1 - al, -2 * c, 1 + al, 1 + al, -2 * c, 1 - al);
    return b;
  }
  static Biquad peak(double f, double q, double gdb) {
    Biquad b;
    double A = std::pow(10, gdb / 40), w = 2 * M_PI * f / SR, c = std::cos(w), al = std::sin(w) / (2 * q);
    b.norm(1 + al * A, -2 * c, 1 - al * A, 1 + al / A, -2 * c, 1 - al / A);
    return b;
  }
  static Biquad ls(double f, double gdb, double S = 0.8) {
    Biquad b;
    double A = std::pow(10, gdb / 40), w = 2 * M_PI * f / SR, c = std::cos(w), s = std::sin(w);
    double al = s / 2 * std::sqrt((A + 1 / A) * (1 / S - 1) + 2), q = 2 * std::sqrt(A) * al;
    b.norm(A * ((A + 1) - (A - 1) * c + q), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - q),
           (A + 1) + (A - 1) * c + q, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - q);
    return b;
  }
  static Biquad hs(double f, double gdb, double S = 0.8) {
    Biquad b;
    double A = std::pow(10, gdb / 40), w = 2 * M_PI * f / SR, c = std::cos(w), s = std::sin(w);
    double al = s / 2 * std::sqrt((A + 1 / A) * (1 / S - 1) + 2), q = 2 * std::sqrt(A) * al;
    b.norm(A * ((A + 1) + (A - 1) * c + q), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - q),
           (A + 1) - (A - 1) * c + q, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - q);
    return b;
  }
};

struct Eq {
  std::vector<Biquad> b;
  Eq& hp(double f, int order = 2) {
    if (order >= 4) {
      b.push_back(Biquad::hp(f, 0.5412));
      b.push_back(Biquad::hp(f, 1.3066));
    } else
      b.push_back(Biquad::hp(f, 0.7071));
    return *this;
  }
  Eq& lp(double f, int order = 2) {
    if (order >= 4) {
      b.push_back(Biquad::lp(f, 0.5412));
      b.push_back(Biquad::lp(f, 1.3066));
    } else
      b.push_back(Biquad::lp(f, 0.7071));
    return *this;
  }
  Eq& peak(double f, double q, double g) { return b.push_back(Biquad::peak(f, q, g)), *this; }
  Eq& ls(double f, double g) { return b.push_back(Biquad::ls(f, g)), *this; }
  Eq& hs(double f, double g) { return b.push_back(Biquad::hs(f, g)), *this; }
  void run(Buf& x) const {
    for (auto q : b)
      for (auto& v : x) v = q.tick(v);
  }
  void run(St& s) const { run(s.L), run(s.R); }
};

// Linkwitz-Riley 4th order two-way split. lo + hi is an allpass of the input.
inline void lr4(const Buf& x, double f, Buf& lo, Buf& hi) {
  Biquad l1 = Biquad::lp(f, M_SQRT1_2), l2 = l1, h1 = Biquad::hp(f, M_SQRT1_2), h2 = h1;
  lo.resize(x.size()), hi.resize(x.size());
  for (size_t i = 0; i < x.size(); i++) lo[i] = l2.tick(l1.tick(x[i])), hi[i] = h2.tick(h1.tick(x[i]));
}
inline void lr4ap(Buf& x, double f) {  // matching allpass for phase coherent band sums
  Biquad a = Biquad::ap(f, M_SQRT1_2);
  for (auto& v : x) v = a.tick(v);
}

// ---------------------------------------------------------------- real FFT convolution (vDSP)
struct FftPlan {
  static FFTSetup get(int log2n) {
    static std::mutex mu;
    static std::map<int, FFTSetup> plans;
    std::lock_guard<std::mutex> g(mu);
    auto it = plans.find(log2n);
    if (it != plans.end()) return it->second;
    return plans[log2n] = vDSP_create_fftsetup(log2n, kFFTRadix2);
  }
};
// y = x * h, truncated to x.size() + tail samples.
inline Buf convolve(const Buf& x, const Buf& h, size_t tail = 0) {
  size_t L = h.size(), outN = x.size() + tail;
  Buf y(outN, 0.f);
  if (!L || x.empty()) return y;
  int lg = 12;
  while ((size_t(1) << lg) < std::min<size_t>(L * 4, L + 700000)) lg++;
  size_t N = size_t(1) << lg, hop = N - L + 1;
  FFTSetup fs = FftPlan::get(lg);
  Buf Hr(N / 2), Hi(N / 2), Xr(N / 2), Xi(N / 2), tmp(N, 0.f);
  DSPSplitComplex H{Hr.data(), Hi.data()}, X{Xr.data(), Xi.data()};
  std::copy(h.begin(), h.end(), tmp.begin());
  vDSP_ctoz((DSPComplex*)tmp.data(), 2, &H, 1, N / 2);
  vDSP_fft_zrip(fs, &H, 1, lg, FFT_FORWARD);
  const float scale = 1.f / (4.f * float(N));
  for (size_t p = 0; p < x.size(); p += hop) {
    size_t n = std::min(hop, x.size() - p);
    bool any = false;
    for (size_t i = 0; i < n && !any; i += 7) any = x[p + i] != 0.f;
    if (!any) {
      for (size_t i = 0; i < n && !any; i++) any = x[p + i] != 0.f;
      if (!any) continue;
    }
    std::fill(tmp.begin(), tmp.end(), 0.f);
    std::copy(x.begin() + p, x.begin() + p + n, tmp.begin());
    vDSP_ctoz((DSPComplex*)tmp.data(), 2, &X, 1, N / 2);
    vDSP_fft_zrip(fs, &X, 1, lg, FFT_FORWARD);
    float dc = Xr[0] * Hr[0], ny = Xi[0] * Hi[0];
    vDSP_zvmul(&X, 1, &H, 1, &X, 1, N / 2, 1);
    Xr[0] = dc, Xi[0] = ny;
    vDSP_fft_zrip(fs, &X, 1, lg, FFT_INVERSE);
    vDSP_ztoc(&X, 1, (DSPComplex*)tmp.data(), 2, N / 2);
    size_t m = std::min(N, outN - p);
    for (size_t i = 0; i < m; i++) y[p + i] += tmp[i] * scale;
  }
  return y;
}

// ---------------------------------------------------------------- oversampling
template <int F>
struct OsFir {  // linear phase Kaiser low-pass at 24 kHz, 32 taps per phase plus one
  static constexpr int T = 32 * F + 1;
  float h[T];
  OsFir() {
    double beta = 9.0, sum = 0;
    auto i0 = [](double x) {
      double s = 1, t = 1;
      for (int k = 1; k < 40; k++) t *= (x / (2 * k)) * (x / (2 * k)), s += t;
      return s;
    };
    double w[T];
    for (int i = 0; i < T; i++) {
      double x = i - (T - 1) / 2.0, s = x == 0 ? 1.0 : std::sin(M_PI * x / F) / (M_PI * x / F);
      double r = 2.0 * i / (T - 1) - 1;
      w[i] = s * i0(beta * std::sqrt(std::max(0.0, 1 - r * r))) / i0(beta);
      sum += w[i];
    }
    for (int i = 0; i < T; i++) h[i] = float(w[i] / sum);
  }
  static const OsFir& get() {
    static const OsFir f;
    return f;
  }
};
// Runs fn(float* data, int n) on the signal at F times the rate. Zero net latency.
template <int F, class Fn>
void oversample(Buf& x, Fn fn) {
  const auto& f = OsFir<F>::get();
  constexpr int T = OsFir<F>::T, P = 32, B = 2048;
  const size_t n = x.size();
  // phase-major polyphase bank
  static thread_local std::vector<std::array<float, P + 1>> bank;
  bank.assign(F, {});
  for (int p = 0; p < F; p++)
    for (int k = 0; k <= P; k++) {
      int j = k * F + p;
      bank[p][P - k] = j < T ? f.h[j] * F : 0.f;
    }
  Buf in(P + B, 0.f), up((T - 1) + B * F, 0.f), out(n + P);
  size_t total = n + P;
  Buf rev(f.h, f.h + T);
  std::reverse(rev.begin(), rev.end());
  for (size_t pos = 0; pos < total; pos += B) {
    int m = int(std::min<size_t>(B, total - pos));
    for (int i = 0; i < m; i++) in[P + i] = pos + i < n ? x[pos + i] : 0.f;
    float* u = up.data() + (T - 1);
    for (int i = 0; i < m; i++)
      for (int p = 0; p < F; p++) {
        const float *a = bank[p].data(), *s = in.data() + i;
        float acc = 0;
        for (int k = 0; k <= P; k++) acc += a[k] * s[k];
        u[i * F + p] = acc;
      }
    fn(u, m * F);
    for (int i = 0; i < m; i++) {
      const float* s = up.data() + i * F;
      float acc = 0;
      for (int k = 0; k < T; k++) acc += rev[k] * s[k];
      out[pos + i] = acc;
    }
    std::copy(in.begin() + m, in.begin() + m + P, in.begin());
    std::copy(up.begin() + m * F, up.begin() + m * F + (T - 1), up.begin());
  }
  for (size_t i = 0; i < n; i++) x[i] = out[i + P];
}
// Decimates a signal that was synthesised at 4x. Centred, zero latency.
inline Buf decimate4(const Buf& hi) {
  const auto& f = OsFir<4>::get();
  constexpr int T = OsFir<4>::T, C = (T - 1) / 2;
  size_t n = hi.size() / 4;
  Buf pad(hi.size() + 2 * T, 0.f), y(n);
  std::copy(hi.begin(), hi.end(), pad.begin() + T);
  for (size_t i = 0; i < n; i++) {
    const float* s = pad.data() + T + i * 4 - C;
    float a = 0;
    for (int k = 0; k < T; k++) a += f.h[k] * s[k];
    y[i] = a;
  }
  return y;
}

// ---------------------------------------------------------------- envelopes
struct Adsr {
  float a, d, s, r;  // seconds, seconds, level, seconds (r is the time to about -52 dB)
};
struct AdsrRun {
  float v = 0, ca, cd, cr, s;
  long nA, gate, i = 0;
  AdsrRun(const Adsr& e, long gateSamples, float rate = SR) : s(e.s), gate(gateSamples) {
    nA = std::max(1L, long(e.a * rate));
    ca = 1.f - std::exp(-3.2f / float(nA));
    cd = std::exp(-1.f / std::max(1.f, e.d * rate));
    cr = std::exp(-6.f / std::max(1.f, e.r * rate));
  }
  inline float tick() {
    if (i < gate) {
      if (i < nA)
        v += (1.043f - v) * ca;
      else
        v = s + (v - s) * cd;
    } else
      v *= cr;
    i++;
    return v;
  }
};

// Raised cosine fades that keep one-shots free of clicks.
inline void fadeEdges(Buf& x, long in, long out) {
  long n = long(x.size());
  for (long i = 0; i < std::min(in, n); i++) x[i] *= 0.5f - 0.5f * std::cos(PI * (i + 0.5f) / in);
  for (long i = 0; i < std::min(out, n); i++) x[n - 1 - i] *= 0.5f - 0.5f * std::cos(PI * (i + 0.5f) / out);
}

// ---------------------------------------------------------------- mixing helpers
inline void mixAt(St& d, const St& s, long pos, float gl, float gr) {
  long a = std::max(0L, -pos), b = std::min(long(s.size()), long(d.size()) - pos);
  for (long i = a; i < b; i++) d.L[pos + i] += gl * s.L[i], d.R[pos + i] += gr * s.R[i];
}
inline void mixAt(St& d, const Buf& s, long pos, float gl, float gr) {
  long a = std::max(0L, -pos), b = std::min(long(s.size()), long(d.size()) - pos);
  for (long i = a; i < b; i++) d.L[pos + i] += gl * s[i], d.R[pos + i] += gr * s[i];
}
inline void panGains(float pan, float& l, float& r) {  // constant power, unity in the centre
  float a = (clampf(pan, -1.f, 1.f) + 1.f) * PI * 0.25f;
  l = std::cos(a) * 1.41421356f;
  r = std::sin(a) * 1.41421356f;
}
inline float peakOf(const Buf& b) {
  float m = 0;
  for (float x : b) m = std::max(m, std::fabs(x));
  return m;
}
inline float peakOf(const St& s) { return std::max(peakOf(s.L), peakOf(s.R)); }
inline void normalize(Buf& b, float p) {
  float m = peakOf(b);
  if (m > 0)
    for (auto& x : b) x *= p / m;
}
inline void normalize(St& s, float p) {
  float m = peakOf(s);
  if (m > 0) s.gain(p / m);
}

// ---------------------------------------------------------------- worker pool
inline void parallel(int threads, std::vector<std::function<void()>> jobs) {
  std::atomic<size_t> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < threads; t++)
    th.emplace_back([&] {
      for (;;) {
        size_t i = next++;
        if (i >= jobs.size()) return;
        jobs[i]();
      }
    });
  for (auto& t : th) t.join();
}

// ---------------------------------------------------------------- 32-bit float WAV
inline void writeWav(const std::string& path, const St& s, long from = 0, long to = -1) {
  if (to < 0) to = long(s.size());
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(1);
  }
  uint32_t n = uint32_t(to - from), data = n * 8, riff = 36 + data, fmtLen = 16, sr = SR, br = SR * 8;
  uint16_t tag = 3, ch = 2, ba = 8, bits = 32;
  std::fwrite("RIFF", 1, 4, f), std::fwrite(&riff, 4, 1, f), std::fwrite("WAVEfmt ", 1, 8, f);
  std::fwrite(&fmtLen, 4, 1, f), std::fwrite(&tag, 2, 1, f), std::fwrite(&ch, 2, 1, f), std::fwrite(&sr, 4, 1, f);
  std::fwrite(&br, 4, 1, f), std::fwrite(&ba, 2, 1, f), std::fwrite(&bits, 2, 1, f);
  std::fwrite("data", 1, 4, f), std::fwrite(&data, 4, 1, f);
  Buf il(size_t(n) * 2);
  for (long i = 0; i < long(n); i++) {
    long j = from + i;
    bool ok = j >= 0 && j < long(s.size());
    il[i * 2] = ok ? s.L[j] : 0.f, il[i * 2 + 1] = ok ? s.R[j] : 0.f;
  }
  std::fwrite(il.data(), 4, il.size(), f);
  std::fclose(f);
}
