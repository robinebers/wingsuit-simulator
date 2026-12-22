// band.hpp: the players. An arrangement fills in Parts (notes, hits, curves); band() turns them into mixer strips,
// so the arrangement stays separate from the sound.
#pragma once
#include "kit.hpp"

using FxFn = std::function<void(const Ctx&, St&)>;

struct Parts {
  std::string name;
  double beats = 0, tail = 4;
  Chords ch;
  std::function<int(double)> tonic;  // of a bar: 4 = E minor, 7 = G minor
  // drums
  Trigs kD, kH, sD, sH, gh, hc, ho, rd, cr, crS, tl, tm, th, bk, bs, bg;
  // intensity percussion
  Trigs sh16, tk, tkh, tb1, tb2;
  // bass
  Notes sub, reese, growl, grit;
  Curve reeseCut = 1500.f, reeseVol = 0.f, subVol = 0.f;
  // harmony
  Notes big, stab, pad, choir, choirHi, legato, arp, arp16, pianoR, pianoL, strings;
  Curve sawCut = 10000.f, padCut = 1500.f, padVol = 0.f, vowel = 2.f, choirVol = 0.f, legatoVol = 0.f, arpOpen = 1.f, arpFastOpen = 2.f;
  // leads
  Notes lead, octv, soft, glass;
  Curve leadCut = 10000.f, softCut = 5000.f, softVol = 0.f;
  // effects
  Notes braam;
  std::vector<std::pair<double, std::pair<int, float>>> hits;  // bar, {kit index: 0..2 small, 10..11 big}, gain
  std::vector<FxFn> subdrops, risers, falls, air;
  Curve airVol = -3.f;
};

struct Arranger {
  Parts& p;
  explicit Arranger(Parts& x) : p(x) {}

  static void cut(Trigs& t, double b0, double b1) {
    t.erase(std::remove_if(t.begin(), t.end(), [&](const Trig& x) { return x.beat >= b0 * 4 - 1e-6 && x.beat < b1 * 4 - 1e-6; }), t.end());
  }
  void cutBeat(double b0, double b1) {  // main groove only
    for (Trigs* t : {&p.kD, &p.sD, &p.gh, &p.bk, &p.bs}) cut(*t, b0, b1);
  }
  void cutAll(double b0, double b1) {
    for (Trigs* t : {&p.kD, &p.kH, &p.sD, &p.sH, &p.gh, &p.hc, &p.ho, &p.rd, &p.bk, &p.bs, &p.bg}) cut(*t, b0, b1);
  }
  // Drum and bass two-step. level 0: bare .. 3: break, open hats and ride.
  void dnb(double b0, int n, int level) {
    static const char* K[4] = {"9.........8.....", "9.........8..5..", "9.........8.....", "9..5......8....."};
    static const char* G[4] = {".......3.2.....2", "..2....3.3....2.", ".......3.2....32", ".2.....3.3.2..3."};
    static const char* BK[4] = {"8.6.......76....", "8.6.......7.....", "8.6.......76....", "8.....6...7..6.."};
    static const char* BS[4] = {"....8..3.3..8..3", "....8..3.3..8.3.", "....8..3.3..8..4", "....8..3.3....8."};
    for (int i = 0; i < n; i++) {
      double b = b0 + i;
      pat(p.kD, b, K[i % 4]), pat(p.sD, b, "....9.......9...");
      if (level >= 1) pat(p.gh, b, G[i % 4]);
      pat(p.hc, b, level == 0 ? "5.8.5.8.5.8.5.8." : (i & 1 ? "638263826382638." : "638263826.826382"));
      if (level >= 2) pat(p.ho, b, "..6...6...6...6."), pat(p.bk, b, BK[i % 4]), pat(p.bs, b, BS[i % 4]), pat(p.bg, b, "7.5.7.5.7.5.7.5.");
      if (level >= 3) pat(p.rd, b, "8.5.7.5.8.5.7.5.");
    }
  }
  // Half-time: snare once in two bars, kicks on the motif rhythm 3+3+2.
  void half(double b0, int pairs, int level) {
    static const char* K[4][2] = {{"9...........8...", "........8......."}, {"9.....5.....8...", "........8.....6."}, {"9...........8...", "........8..5...."}, {"9.....5.....8...", "......6.8......."}};
    for (int i = 0; i < pairs; i++) {
      double b = b0 + 2 * i;
      pat(p.kH, b, K[i % 4][0]), pat(p.kH, b + 1, K[i % 4][1]), pat(p.sH, b + 1, "9...............");
      pat(p.gh, b, "..............3."), pat(p.gh, b + 1, i & 1 ? "......2....3..2." : "......2.........");
      for (int k = 0; k < 2; k++) pat(p.hc, b + k, level ? "6243724362437243" : "6.4.7.4.6.4.7.4.");
      if (level) pat(p.ho, b, "......5.......5."), pat(p.ho, b + 1, "......5.........");
    }
  }

  float root(double bar) const { return pitch(chordAt(p.ch, bar).bass); }
  struct Step {
    double s, l;  // sixteenths
    int deg;      // scale steps above the chord bass, APPROACH leads into the next chord
    float v;
  };
  static constexpr int APPROACH = 99;
  // Two-bar bass figures.
  static const std::vector<Step>& figure(const std::string& n) {
    static const std::map<std::string, std::vector<Step>> f = {
        {"P1", {{0, 5.5, 0, 1}, {6, 2.8, 0, .85f}, {9, 1.6, 2, .8f}, {11, 4.4, 0, .95f}, {16, 5.5, 0, 1}, {22, 2.8, -1, .85f}, {25, 2.8, 0, .9f}, {28, 3.4, APPROACH, .9f}}},
        {"P2", {{0, 5.5, 0, 1}, {6, 2.8, 0, .85f}, {9, 1.6, 4, .8f}, {11, 4.4, 2, .95f}, {16, 2.8, 0, 1}, {19, 2.8, 0, .85f}, {22, 2.8, 1, .85f}, {25, 2.8, 2, .9f}, {28, 3.4, APPROACH, .9f}}},
        {"R1", {{0, 5.6, 0, 1}, {6, 3.6, 0, .85f}, {10, 5.6, 0, .95f}, {16, 5.6, 0, .95f}, {22, 5.6, 0, .9f}, {28, 3.6, 0, .85f}}},
        {"R2", {{0, 5.6, 0, 1}, {6, 3.6, 0, .85f}, {10, 5.6, 4, .95f}, {16, 5.6, 0, .95f}, {22, 3.6, 0, .9f}, {26, 1.8, 2, .8f}, {28, 3.6, APPROACH, .85f}}},
        {"M1", {{0, 5.4, 0, 1}, {6, 5.4, 4, .92f}, {12, 3.5, 8, .95f}, {16, 7, 9, 1}, {24, 2.6, 0, .9f}, {27, 1.6, -1, .85f}, {29, 2.6, APPROACH, .9f}}},
        {"M2", {{0, 5.4, 0, 1}, {6, 5.4, 4, .92f}, {12, 3.5, 8, .95f}, {16, 5.4, 9, 1}, {22, 3.4, 8, .9f}, {26, 1.8, 4, .85f}, {28, 3.4, APPROACH, .9f}}},
    };
    return f.at(n);
  }
  float stepPitch(double bar, const Step& e) const {
    double at = bar + e.s / 16;
    const Chord& c = chordAt(p.ch, at);
    int tn = p.tonic(at);
    float r = pitch(c.bass);
    if (e.deg == APPROACH) {
      float nx = root(bar + 2);
      if (int(nx) % 12 == int(r) % 12) return fitBass(degree(r, -3, tn), c);
      return fitBass(foldSub(degree(nx, foldSub(nx) > foldSub(r) ? -1 : 1, tn)), c);
    }
    return fitBass(degree(r, e.deg, tn), c);
  }
  void riff(double bar, const std::string& fig, bool lowReese) {
    for (auto& e : figure(fig)) {
      float q = stepPitch(bar, e), r = root(bar + e.s / 16);
      p.sub.push_back({bar * 4 + e.s * 0.25, e.l * 0.25, foldSub(q), e.v});
      p.reese.push_back({bar * 4 + e.s * 0.25, e.l * 0.25, lowReese ? foldSub(q) + 12 : q + (r < 34 ? 12 : 0), e.v});
    }
  }
  void bassLine(const std::string& t, double bar, float v = 1.f, float gate = 1.f) {
    Notes n = seq(bar * 4, t, v, gate);
    append(p.sub, n), append(p.reese, n);
  }
  void bass332(double bar) {  // sustained roots on the motif rhythm
    for (auto h : std::vector<std::array<double, 2>>{{0, 2.85}, {3, 2.85}, {6, 1.9}}) {
      float r = foldSub(root(bar + h[0] / 4));
      p.sub.push_back({bar * 4 + h[0], h[1], r, 1.f}), p.reese.push_back({bar * 4 + h[0], h[1], r + 12, 1.f});
    }
  }
  void growlFill(double bar) {  // half a bar of talking bass at the end of a phrase
    const Chord& c = chordAt(p.ch, bar + 0.5);
    int tn = p.tonic(bar);
    float r = foldSub(pitch(c.bass)) + 12;
    for (auto x : std::vector<std::array<double, 3>>{{0, .5, 0}, {.5, .25, 0}, {.75, .25, 2}, {1, .25, 0}, {1.25, .25, -1}, {1.5, .45, 0}}) p.growl.push_back({bar * 4 + 2 + x[0], x[1] * 0.88, fitBass(degree(r, int(x[2]), tn), c), 0.9f});
  }

  static void voice(Notes& out, const Chord& k, double t, double d, float v) {
    for (float m : chordNotes(k.pad)) out.push_back({t, d, m, v});
  }
  void wall332(double b, double e) {  // chords restruck on 3+3+2
    for (auto& k : p.ch) {
      if (k.bar < b - 1e-6 || k.bar >= e - 1e-6) continue;
      double t = k.bar * 4;
      if (k.len >= 2)
        for (auto h : std::vector<std::array<double, 2>>{{0, 2.8}, {3, 2.8}, {6, 1.85}}) voice(p.big, k, t + h[0], h[1], 0.95f), voice(p.stab, k, t + h[0], 0.7, 1.f);
      else
        voice(p.big, k, t, k.len * 4 - 0.1, 0.95f), voice(p.stab, k, t, 0.7, 1.f), voice(p.stab, k, t + 3, 0.6, 0.9f);
    }
  }
  void wallWide(double b, double e) {  // sustained chords plus syncopated stabs
    static const double S[6] = {0, 1.5, 3, 4, 5.5, 7};
    for (auto& k : p.ch) {
      if (k.bar < b - 1e-6 || k.bar >= e - 1e-6) continue;
      double t = k.bar * 4, d = k.len * 4;
      voice(p.big, k, t, d - 0.06, 0.92f);
      for (double x : S)
        if (x < d - 0.1) voice(p.stab, k, t + x, 0.45, x == 0 || x == 4 ? 1.f : 0.85f);
    }
  }
  void pads(double b, double e, float v) {
    for (auto& k : p.ch)
      if (k.bar >= b - 1e-6 && k.bar < e - 1e-6) voice(p.pad, k, k.bar * 4, k.len * 4 - 0.02, v);
  }
  void choirFull(double b, double e, float v) {
    for (auto& k : p.ch) {
      if (k.bar < b - 1e-6 || k.bar >= e - 1e-6) continue;
      auto n = chordNotes(k.pad);
      for (float m : n) p.choir.push_back({k.bar * 4, k.len * 4 - (k.len < 1 ? 0.5 : 0.1), m, v});
    }
  }
  void arp8(double b, double e, float v0, float v1) {  // the motif in eighths
    static const int order[16] = {0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 2, 3, 2};
    for (double bar = b; bar < e - 1e-6; bar += 0.125) {
      auto m = motifFor(chordAt(p.ch, bar), p.tonic(bar));
      int o = order[int(std::lround(bar * 8)) & 15];
      p.arp.push_back({bar * 4, 0.42, m[o], lerp(v0, v1, float((bar - b) / (e - b))) * (o == 0 ? 1.f : (o == 3 ? 0.95f : 0.72f))});
    }
  }
  void arp16(double b, double e, float v) {
    static const int order[16] = {0, 1, 2, 3, 1, 2, 0, 1, 3, 2, 1, 0, 1, 2, 3, 2};
    for (double bar = b; bar < e - 1e-6; bar += 0.0625) {
      auto m = motifFor(chordAt(p.ch, bar), p.tonic(bar));
      int i = int(std::lround(bar * 16)) & 15;
      p.arp16.push_back({bar * 4, 0.22, m[order[i]], v * (i % 6 == 0 ? 1.f : (i % 2 ? 0.55f : 0.75f))});
    }
  }

  // Intensity layer: sixteenth shakers, tom ostinato, bowed strings on the motif and a crushed break.
  void intensity(double b0, double b1, float g, bool tops) {
    static const char* T[4] = {"9..6..8..6..8.5.", "9..6..8..5.68.68", "9..6..8..6..8.5.", "9..6..8.6.686889"};
    static const char* H[4] = {".45.45.45.45.4.4", ".45.45.45.4.....", ".45.45.45.45.4.4", ".45.45.4........"};
    static const int ord[16] = {0, 0, 1, 0, 0, 1, 0, 2, 0, 0, 1, 0, 0, 1, 2, 1};
    for (double b = b0; b < b1 - 1e-6; b += 1) {
      int i = int(b - b0) & 3;
      Trigs a, t, h, x, y;
      pat(a, b, "8456865685658656", 0.25, g), pat(t, b, T[i], 0.25, g), pat(h, b, H[i], 0.25, g);
      if (tops) pat(x, b, i & 1 ? "8.6...6...7....." : "8.6.......76..6."), pat(y, b, i & 1 ? "....8..5.5.58.5." : "....8..5.4..8..5");
      auto put = [&](Trigs& d, const Trigs& s) {
        for (auto& k : s)
          if (k.beat < b1 * 4 - 1e-6) d.push_back(k);
      };
      put(p.sh16, a), put(p.tk, t), put(p.tkh, h), put(p.tb1, x), put(p.tb2, y);
      for (int k = 0; k < 16; k++) {
        double bar = b + k / 16.0;
        if (bar >= b1 - 1e-6) break;
        auto m = motifFor(chordAt(p.ch, bar), p.tonic(bar));
        float o = m[0] > 66 ? -12.f : 0.f, v = (k % 6 == 0 || k == 8 || k == 14) ? 1.f : 0.6f;
        p.strings.push_back({bar * 4, 0.2, m[ord[k]] + o, v * g});
        if (v == 1.f) p.strings.push_back({bar * 4, 0.2, m[ord[k]] + o - 12, v * g * 0.9f});
      }
    }
  }
  void gritFromReese(double b0, double b1) {  // sixteenth-note shadow of the bass line
    for (auto& x : p.reese) {
      if (x.t < b0 * 4 - 1e-6 || x.t >= b1 * 4 - 1e-6) continue;
      int n = std::max(1, int(std::floor(x.d / 0.25 + 0.2)));
      for (int i = 0; i < n; i++) p.grit.push_back({x.t + i * 0.25, 0.2, foldSub(x.p) + 12, i % 2 ? 0.6f : 0.95f});
    }
  }
  void rise(double b1, double bars, float a, uint64_t sd) {
    p.risers.push_back([=](const Ctx& c, St& o) { addRiser(c, o, (b1 - bars) * 4, b1 * 4, a, 350, 8500, sd); });
  }
  void toneRise(double b0, double b1, float note, float semis, float a, float tr1, uint64_t sd) {
    p.risers.push_back([=](const Ctx& c, St& o) { addToneRiser(c, o, b0 * 4, b1 * 4, note, semis, a, 1, tr1, sd); });
  }
  void fall(double b0, double bars, float a, uint64_t sd) {
    p.falls.push_back([=](const Ctx& c, St& o) { addDownlifter(c, o, b0 * 4, (b0 + bars) * 4, a, sd); });
  }
  void suck(double b, float a) {  // reversed crash that ends on the bar line
    p.falls.push_back([=](const Ctx& c, St& o) {
      static const St rv = reversed(Kit::get().crash[0]);
      mixAt(o, rv, c.at(b * 4) - long(rv.size()) + ms(40), a, a);
    });
  }
};

inline Song band(const Parts& P) {
  Song s;
  s.name = P.name, s.beats = P.beats, s.tail = P.tail;
  const Kit& kit = Kit::get();
  auto sp = std::make_shared<Parts>(P);
  const Parts& p = *sp;
  for (const Trigs* t : {&p.kD, &p.kH})
    for (auto& x : *t) s.kicks.push_back({x.beat, std::min(1.f, x.vel)});
  for (const Trigs* t : {&p.sD, &p.sH})
    for (auto& x : *t) s.snares.push_back(x);
  s.log("sub", p.sub), s.log("reese", p.reese), s.log("growl", p.growl), s.log("saws", p.big), s.log("stabs", p.stab), s.log("pad", p.pad), s.log("choir", p.choir), s.log("choir.hi", p.choirHi), s.log("strings", p.legato);
  s.log("arp", p.arp), s.log("arp16", p.arp16), s.log("piano", p.pianoR), s.log("piano.l", p.pianoL), s.log("lead", p.lead), s.log("lead.low", p.octv), s.log("soft", p.soft), s.log("glass", p.glass);
  s.log("braam", p.braam), s.log("int.strings", p.strings), s.log("int.grit", p.grit);

  // ------------------------------------------------------------------ drums
  auto drum = [&](const char* name, Trigs t, const std::vector<St>& v, float lufs, Play pl, std::array<float, NREV> rev, Stem stem = DRUMS) -> Strip& {
    uint64_t seed = hashStr(name);
    std::sort(t.begin(), t.end(), [](const Trig& a, const Trig& b) { return a.beat < b.beat; });
    Strip st;
    st.name = name, st.stem = stem, st.lufs = lufs, st.rev = rev;
    st.render = [t, &v, pl, seed](const Ctx& c, St& o) { play(c, o, t, v, pl, seed); };
    return s.add(st);
  };
  drum("kick.dnb", p.kD, kit.kick, -16.6f, {0, 0, 1.1f}, {0.03f, 0, 0, 0}).snare = {3, 0, 0};
  drum("kick.big", p.kH, kit.kickBig, -16.8f, {0, 0, 1.1f}, {0.05f, 0, 0.015f, 0});
  drum("snare.dnb", p.sD, kit.snare, -15.6f, {0, 0.6f, 1.25f, 0.25f}, {0.36f, 0.09f, 0, 0});
  drum("snare.big", p.sH, kit.snareBig, -15.4f, {0, 0, 1.2f}, {0.34f, 0.14f, 0.14f, 0});
  drum("ghost", p.gh, kit.ghost, -31.f, {6, 3, 1.2f, 0.5f, 0.1f}, {0.30f, 0, 0, 0});
  drum("hat.closed", p.hc, kit.hat, -34.0f, {5, 1.8f, 1.3f, 0.4f, 0.12f, 1, 0.18f}, {0.08f, 0, 0, 0}).snare = {0, 1, 2};
  drum("hat.open", p.ho, kit.hatOpen, -36.5f, {0, 1.5f, 1.2f, 0, 0.08f}, {0.08f, 0, 0, 0}).kick = {0, 1, 2};
  drum("ride", p.rd, kit.ride, -36.5f, {0, 2.f, 1.2f, 0.2f, 0.1f}, {0.06f, 0.03f, 0, 0}).pan = 0.22f;
  drum("crash.a", p.cr, kit.crash, -28.0f, {0, 0, 1.2f}, {0, 0.08f, 0.08f, 0}).kick = {0, 1.5f, 1.5f};
  drum("crash.b", p.crS, kit.crash, -30.0f, {0, 0, 1.2f}, {0, 0.08f, 0.08f, 0}).pan = -0.35f;
  drum("taiko.low", p.tl, kit.taikoLow, -24.5f, {0, 2, 1.2f, 0.2f}, {0.10f, 0, 0.26f, 0.03f}).kick = {4, 1, 0};
  drum("taiko.mid", p.tm, kit.taikoMid, -24.f, {0, 3, 1.2f, 0.2f, 0, 1, 0.3f}, {0.10f, 0, 0.24f, 0});
  drum("taiko.high", p.th, kit.taikoHigh, -25.f, {0, 3, 1.2f, 0.2f, 0, 1, 0.4f}, {0.10f, 0, 0.24f, 0});
  {  // the break: a second, roomier kit played with a looser hand, squashed and high-passed into the main drums
    Strip b;
    b.name = "break", b.stem = DRUMS, b.lufs = -24.f, b.rev = {0.35f, 0, 0, 0};
    b.render = [sp, &kit](const Ctx& c, St& o) {
      play(c, o, sp->bk, kit.bkKick, {5, 2.5f, 1.2f, 0.2f, 0.05f, 0.75f}, 901);
      play(c, o, sp->bs, kit.bkSnare, {7, 3.f, 1.15f, 0.4f, 0.08f, 0.8f}, 902);
      play(c, o, sp->bg, kit.hat, {0, 3.f, 1.3f, 0.4f, 0.15f, 0.42f}, 903);
    };
    b.insert = [](St& x) {
      Eq().hp(150, 4).peak(420, 1.0, -2).run(x);
      compress(x, {-24, 6, 6, 3, 70, 4});
      drive(x, 2.2f, 0.1f, 0.5f);
      Eq().peak(2600, 0.9, 2).hs(9000, -1).run(x);
    };
    s.add(b);
  }

  // ------------------------------------------------------------------ bass
  {
    Strip b;
    b.name = "sub", b.stem = BASS, b.lufs = -16.5f, b.vol = p.subVol, b.kick = {13, 13, 13}, b.snare = {6, 6, 6};
    b.render = [sp](const Ctx& c, St& o) { renderSub(c, sp->sub, o, {0.22f, 0.10f, 5, 26, 14}); };
    b.insert = [](St& x) { Eq().lp(220).run(x); };
    s.add(b);
  }
  {
    Strip b;
    b.name = "reese", b.stem = BASS, b.lufs = -20.5f, b.rev = {0.05f, 0, 0, 0}, b.vol = p.reeseVol, b.kick = {11, 9, 7}, b.snare = {7, 7, 6};
    ReeseSpec r;
    r.cut = p.reeseCut, r.detune = 17, r.envOct = 1.1f, r.glideMs = 30;
    r.lfo = [](double t) { return 0.45f * std::sin(TAU * float(std::fmod(t / 8.0, 1.0))) + 0.35f * std::sin(TAU * float(std::fmod(t / 1.5, 1.0))); };
    b.render = [sp, r](const Ctx& c, St& o) { renderReese(c, sp->reese, o, r, 5); };
    b.insert = [](St& x) {
      drive(x, 3.2f, 0.12f, 0.8f);
      Eq().hp(78, 4).peak(120, 0.9, 1.5).peak(260, 0.9, -2).peak(1000, 0.8, 2).run(x);
      ott(x, 0.45f, 180, 2200, {0, 1.5f, 2.f});
      drive(x, 1.6f, 0.05f, 0.5f);
      monoLow(x, 210);
    };
    s.add(b);
  }
  auto wob = [](double t) {  // rhythm of the vowel: slow opening, eighths, triplets, sixteenths in turn
    double phr = std::fmod(t / 4, 4.0), q = std::fmod(phr, 2.0);
    float rate = q < 0.75 ? 1.f : (q < 1.25 ? 2.f : (q < 1.625 ? 3.f : (phr >= 2 ? 6.f : 4.f)));
    if (phr >= 2 && q < 0.75) rate = 1.5f;
    float x = float(std::fmod(t * rate, 1.0));
    return std::pow(0.5f - 0.5f * std::cos(TAU * std::pow(x, 0.7f)), 0.8f);
  };
  {
    Strip b;
    b.name = "growl", b.stem = BASS, b.lufs = -22.0f, b.rev = {0.10f, 0.02f, 0, 0}, b.kick = {9, 8, 6}, b.snare = {7, 7, 6};
    GrowlSpec g;
    g.w = wob;
    b.render = [sp, g](const Ctx& c, St& o) { renderGrowl(c, sp->growl, o, g, 7); };
    b.insert = [](St& x) {
      drive(x, 2.6f, 0.18f, 0.8f);
      Eq().hp(105, 4).peak(330, 1.0, -2).peak(1500, 0.8, 2.5).run(x);
      ott(x, 0.6f, 200, 2400, {0, 1, 1});
      chorus(x, 0.5f, 1.2f, 7, 0.25f, 5);
      drive(x, 1.5f, 0, 0.5f);
      monoLow(x, 230);
    };
    s.add(b);
  }

  // ------------------------------------------------------------------ harmony
  {
    Strip b;
    b.name = "saws", b.stem = HARM, b.lufs = -19.8f, b.rev = {0, 0.14f, 0.12f, 0}, b.kick = {11, 9, 8}, b.snare = {8, 7.5, 7};
    SawSpec q;
    q.voices = 9, q.detune = 19, q.amp = {0.010f, 0.7f, 0.82f, 0.16f}, q.envOct = 0.6f, q.envMs = 260, q.oct = 0.5f, q.cut = p.sawCut;
    b.render = [sp, q](const Ctx& c, St& o) { renderSaws(c, sp->big, o, q, 21); };
    b.insert = [](St& x) {
      Eq().hp(150, 4).peak(330, 0.9, -2).peak(850, 1.0, -2).peak(1900, 0.9, -1.5).peak(4500, 0.8, 2).hs(9500, 1.5).run(x);
      ott(x, 0.35f, 200, 2600, {0, 0, 1.5f});
      drive(x, 1.35f, 0, 0.5f);
      width(x, 1.4f);
    };
    s.add(b);
  }
  {
    Strip b;
    b.name = "stabs", b.stem = HARM, b.lufs = -23.0f, b.rev = {0.05f, 0.18f, 0.08f, 0}, b.d8 = 0.10f, b.kick = {5, 4, 3}, b.snare = {6, 6, 5};
    SawSpec q;
    q.voices = 7, q.detune = 13, q.amp = {0.002f, 0.13f, 0.25f, 0.09f}, q.envOct = 2.0f, q.envMs = 75, q.cut = 2600.f, q.q = 1.1f, q.oct = 0.6f, q.sq = 0.3f;
    b.render = [sp, q](const Ctx& c, St& o) { renderSaws(c, sp->stab, o, q, 22); };
    b.insert = [](St& x) {
      Eq().hp(200, 4).peak(1200, 0.9, 1).run(x);
      transient(x, 4, -2);
      drive(x, 1.8f, 0.08f, 0.6f);
    };
    s.add(b);
  }
  {
    Strip b;
    b.name = "pad", b.stem = HARM, b.lufs = -24.f, b.rev = {0, 0.12f, 0.28f, 0.04f}, b.vol = p.padVol, b.kick = {8, 8, 7}, b.snare = {6, 6, 5};
    SawSpec q;
    q.voices = 7, q.detune = 15, q.amp = {0.09f, 1.f, 0.9f, 0.9f}, q.envOct = 0.f, q.oct = 0.12f, q.vibCents = 5, q.scatterMs = 30, q.cut = p.padCut;
    b.render = [sp, q](const Ctx& c, St& o) { renderSaws(c, sp->pad, o, q, 23); };
    b.insert = [](St& x) {
      Eq().hp(150, 4).peak(300, 0.9, -2).run(x);
      chorus(x, 0.35f, 2.2f, 9, 0.5f, 8);
      width(x, 1.35f);
    };
    s.add(b);
  }
  {
    Strip b;
    b.name = "choir", b.stem = HARM, b.lufs = -26.0f, b.rev = {0, 0.05f, 0.42f, 0.06f}, b.vol = p.choirVol, b.kick = {7, 7, 6}, b.snare = {6, 6.5, 6};
    ChoirSpec q;
    q.vowel = p.vowel, q.amp = {0.10f, 1.f, 0.92f, 0.5f}, q.scatterMs = 45, q.breath = 0.10f;
    b.render = [sp, q](const Ctx& c, St& o) { renderChoir(c, sp->choir, o, q, 31); };
    b.insert = [](St& x) {
      Eq().hp(170, 4).peak(780, 0.9, -3).peak(3000, 0.8, 4).hs(6500, 5).run(x);
      compress(x, {-24, 2.5f, 8, 20, 200, 2});
      chorus(x, 0.27f, 1.8f, 12, 0.3f, 9);
      width(x, 1.35f);
    };
    s.add(b);
    Strip h = b;
    h.name = "choir.hi", h.lufs = -28.f, h.vol = 0.f;
    q.vowel = 2.f, q.singers = 9, q.vibCents = 30;
    h.render = [sp, q](const Ctx& c, St& o) { renderChoir(c, sp->choirHi, o, q, 32); };
    s.add(h);
  }
  {
    Strip b;
    b.name = "arp", b.stem = HARM, b.lufs = -21.5f, b.rev = {0, 0.14f, 0.10f, 0}, b.d8 = 0.34f, b.kick = {5, 5, 4}, b.snare = {5, 5, 4};
    PluckSpec q;
    q.open = p.arpOpen;
    b.render = [sp, q](const Ctx& c, St& o) { renderPluck(c, sp->arp, o, q, 41); };
    b.insert = [](St& x) { Eq().hp(240, 4).peak(2500, 0.8, 2).run(x), drive(x, 1.4f, 0.05f, 0.5f); };
    s.add(b);
    Strip f = b;
    f.name = "arp16", f.lufs = -26.5f, f.d8 = 0.16f;
    q.decay = 0.085f, q.envMs = 45, q.fm = 0.5f, q.open = p.arpFastOpen;
    f.render = [sp, q](const Ctx& c, St& o) { renderPluck(c, sp->arp16, o, q, 42); };
    f.insert = [](St& x) { Eq().hp(380, 4).hs(7000, 2).run(x), width(x, 1.3f); };
    s.add(f);
  }
  if (!p.pianoR.empty()) {
    Strip b;
    b.name = "piano", b.stem = HARM, b.lufs = -21.f, b.rev = {0, 0.06f, 0.16f, 0.16f};
    b.render = [sp](const Ctx& c, St& o) { renderPiano(c, sp->pianoR, o, 51, 0.75f), renderPiano(c, sp->pianoL, o, 52, 1.f); };
    b.insert = [](St& x) {
      static const St body = pianoBody(77);
      St w = reverb(x, body, 0.1f);
      x.add(w, 0.35f);
      Eq().hp(60).peak(250, 1.0, -2).peak(3000, 0.8, 2).run(x);
      compress(x, {-22, 2.f, 8, 15, 180, 0});
    };
    s.add(b);
  }

  {
    Strip b;
    b.name = "strings", b.stem = HARM, b.lufs = -23.f, b.rev = {0, 0.06f, 0.34f, 0.05f}, b.vol = p.legatoVol, b.kick = {5, 5, 4}, b.snare = {5, 5, 4};
    SawSpec q;
    q.voices = 9, q.detune = 11, q.amp = {0.11f, 1.f, 0.95f, 0.32f}, q.cut = 4600.f, q.envOct = 0.4f, q.envMs = 500, q.vibCents = 13, q.scatterMs = 45, q.oct = 0, q.sub = 0, q.noise = 0.03f, q.driftCents = 4;
    b.render = [sp, q](const Ctx& c, St& o) { renderSaws(c, sp->legato, o, q, 24); };
    b.insert = [](St& x) {  // the resonances of a violin body
      Eq().hp(210, 4).peak(290, 1.6, 2).peak(480, 1.2, -2).peak(1150, 1.2, 2.5).peak(2900, 0.9, 4).hs(8000, 1).run(x);
      compress(x, {-24, 2.f, 8, 20, 200, 1});
      width(x, 1.4f);
    };
    s.add(b);
  }

  // ------------------------------------------------------------------ leads
  {
    Strip b;
    b.name = "lead", b.stem = LEAD, b.lufs = -17.0f, b.rev = {0, 0.16f, 0.12f, 0}, b.d8 = 0.10f, b.d4 = 0.16f, b.kick = {6, 4.5, 3.5}, b.snare = {6, 5, 4};
    LeadSpec q;
    q.cut = p.leadCut, q.scoop = 1.2f, q.formant = 0.35f;
    b.render = [sp, q](const Ctx& c, St& o) { renderLead(c, sp->lead, o, q, 61); };
    b.insert = [](St& x) {
      drive(x, 2.0f, 0.12f, 0.65f);
      Eq().hp(250, 4).peak(520, 1.0, -1.5).peak(900, 1.1, -1.5).peak(1750, 1.1, 2.5).peak(2700, 2.0, -2.5).peak(4500, 1.0, 1.5).hs(9000, 2).run(x);
      ott(x, 0.35f, 260, 2800, {0, 0, 1});
      transient(x, 3, 0);
      chorus(x, 0.6f, 0.9f, 6, 0.22f, 11);
    };
    s.add(b);
  }
  {
    Strip b;
    b.name = "lead.low", b.stem = LEAD, b.lufs = -22.5f, b.rev = {0, 0.14f, 0.2f, 0}, b.kick = {7, 6, 5}, b.snare = {6, 6, 5};
    LeadSpec q;
    q.voices = 7, q.detune = 9, q.cut = 3600.f, q.formant = 0.9f, q.sq = 0.5f, q.oct = 0.1f, q.vibCents = 12, q.atk = 14, q.rel = 180, q.glideMs = 30;
    b.render = [sp, q](const Ctx& c, St& o) { renderLead(c, sp->octv, o, q, 62); };
    b.insert = [](St& x) {
      drive(x, 2.4f, 0.2f, 0.7f);
      Eq().hp(180, 4).peak(700, 0.9, 1).run(x);
      chorus(x, 0.4f, 1.6f, 10, 0.45f, 12);
      width(x, 1.4f);
    };
    s.add(b);
  }
  {
    Strip b;
    b.name = "soft", b.stem = LEAD, b.lufs = -21.f, b.rev = {0, 0.14f, 0.26f, 0.05f}, b.d4 = 0.26f, b.vol = p.softVol, b.kick = {4, 4, 3}, b.snare = {4, 4, 3};
    LeadSpec q;
    q.voices = 5, q.detune = 7, q.sq = 0.55f, q.oct = 0.05f, q.atk = 18, q.rel = 260, q.glideMs = 60, q.vibCents = 20, q.formant = 0.8f, q.cut = p.softCut;
    b.render = [sp, q](const Ctx& c, St& o) { renderLead(c, sp->soft, o, q, 63); };
    b.insert = [](St& x) {
      drive(x, 1.6f, 0.15f, 0.6f);
      Eq().hp(230, 4).peak(1500, 0.8, 1.5).run(x);
      compress(x, {-24, 2.5f, 8, 12, 160, 1});
      chorus(x, 0.5f, 1.4f, 9, 0.4f, 13);
    };
    s.add(b);
  }
  {
    Strip b;
    b.name = "glass", b.stem = LEAD, b.lufs = -27.f, b.rev = {0, 0.10f, 0.22f, 0.16f}, b.d4 = 0.3f, b.kick = {3, 3, 2}, b.snare = {3, 3, 2};
    b.render = [sp](const Ctx& c, St& o) { renderGlass(c, sp->glass, o, 71, 1.5f, 1.f); };
    b.insert = [](St& x) { Eq().hp(400).run(x); };
    s.add(b);
  }

  // ------------------------------------------------------------------ atmosphere and effects
  auto fx = [&](const char* name, float lufs, bool norm, std::array<float, NREV> rev, Duck k, Duck sn, FxFn f, std::function<void(St&)> ins = nullptr) -> Strip& {
    Strip b;
    b.name = name, b.stem = ATMOS, b.lufs = lufs, b.normalise = norm, b.rev = rev, b.kick = k, b.snare = sn, b.render = std::move(f), b.insert = std::move(ins);
    return s.add(b);
  };
  fx("impacts", -15.f, false, {0, 0.05f, 0.12f, 0.10f}, {}, {2, 0, 0}, [sp, &kit](const Ctx& c, St& o) {
    for (auto& h : sp->hits) {
      const St& x = h.second.first >= 10 ? kit.impactBig[h.second.first - 10] : kit.impact[h.second.first];
      mixAt(o, x, c.at(h.first * 4), h.second.second, h.second.second);
    }
  });
  auto all = [](const std::vector<FxFn>& v) { return [v](const Ctx& c, St& o) { for (auto& f : v) f(c, o); }; };
  fx("subdrop", -11.f, false, {}, {6, 6, 6}, {}, all(p.subdrops));
  fx("risers", -25.f, true, {0, 0.12f, 0.2f, 0}, {5, 5, 5}, {5, 5, 5}, all(p.risers), [](St& x) { Eq().hp(220, 4).run(x), width(x, 1.3f); });
  fx("falls", -27.f, true, {0, 0.1f, 0.25f, 0.1f}, {4, 4, 4}, {5, 5, 5}, all(p.falls), [](St& x) { Eq().hp(260, 4).run(x); });
  fx("air", -35.f, true, {0, 0, 0.3f, 0.3f}, {3, 3, 3}, {}, all(p.air)).vol = p.airVol;
  fx("braam", -22.f, true, {0, 0.05f, 0.25f, 0.06f}, {8, 6, 4}, {6, 6, 5}, [sp](const Ctx& c, St& o) { renderBraam(c, sp->braam, o, 91); }, [](St& x) { Eq().hp(80, 4).run(x); });

  // ------------------------------------------------------------------ intensity
  drum("int.shaker", p.sh16, kit.shaker, -28.0f, {4, 1.5f, 1.2f, 0.3f, 0.1f}, {0.1f, 0, 0, 0}, INTENS).snare = {0, 5, 5};
  drum("int.taiko", p.tk, kit.taikoMid, -20.5f, {0, 3, 1.2f, 0.2f, 0.08f, 1, 0.45f}, {0.1f, 0, 0.18f, 0}, INTENS).insert = [](St& x) { Eq().hp(112).run(x); };
  s.strips.back().kick = {9, 5, 3};
  drum("int.tom", p.tkh, kit.tomHi, -24.0f, {0, 3, 1.2f, 0.2f, 0.1f, 1, 0.7f}, {0.1f, 0, 0.15f, 0}, INTENS).snare = {5, 6, 5};
  {
    Strip b;
    b.name = "int.break", b.stem = INTENS, b.lufs = -20.5f, b.rev = {0.25f, 0, 0, 0}, b.kick = {6, 3, 1}, b.snare = {2, 1, 0};
    b.render = [sp, &kit](const Ctx& c, St& o) {
      play(c, o, sp->tb1, kit.bkKick, {5, 2.5f, 1.1f, 0.1f, 0.05f, 0.6f}, 911);
      play(c, o, sp->tb2, kit.bkSnare, {7, 3.f, 1.0f, 0.3f, 0.08f, 0.9f}, 912);
    };
    b.insert = [](St& x) {
      Eq().hp(260, 4).run(x);
      compress(x, {-26, 8, 6, 1, 60, 6});
      drive(x, 5.f, 0.25f, 0.8f);
      Eq().peak(3200, 0.8, 3).lp(12000).run(x);
      width(x, 1.4f);
    };
    s.add(b);
  }
  {
    Strip b;
    b.name = "int.strings", b.stem = INTENS, b.lufs = -20.5f, b.rev = {0.12f, 0.05f, 0.16f, 0}, b.kick = {7, 6, 5}, b.snare = {6, 6, 5};
    b.render = [sp](const Ctx& c, St& o) { renderSpiccato(c, sp->strings, o, 95); };
    b.insert = [](St& x) { Eq().hp(170, 4).run(x), compress(x, {-24, 3, 6, 5, 90, 3}), drive(x, 1.5f, 0.05f, 0.5f), width(x, 1.35f); };
    s.add(b);
  }
  {
    GrowlSpec g;
    g.i1 = 3.2f, g.i2 = 1.2f, g.vowel = 0.6f, g.sub = 0.f, g.w = [](double t) { return 0.55f + 0.45f * std::sin(TAU * float(std::fmod(t / 6.0, 1.0))); };
    Strip b;
    b.name = "int.grit", b.stem = INTENS, b.lufs = -23.0f, b.rev = {0.08f, 0, 0, 0}, b.kick = {9, 8, 6}, b.snare = {7, 7, 6};
    b.render = [sp, g](const Ctx& c, St& o) { renderGrowl(c, sp->grit, o, g, 97); };
    b.insert = [](St& x) {
      drive(x, 3.f, 0.2f, 0.8f);
      Eq().hp(190, 4).peak(2200, 0.8, 2).lp(9500).run(x);
      width(x, 1.3f), monoLow(x, 260);
    };
    s.add(b);
  }
  return s;
}

// Pulls stems down between two beats, for held breaths before an entry. only: one bit per stem.
constexpr int ALL_STEMS = 63, TONAL = 1 << BASS | 1 << HARM | 1 << ATMOS;
inline void gateStems(const Ctx& c, std::vector<St>& st, double b0, double b1, float depth, float inMs, float outMs = 1, int only = ALL_STEMS) {
  long a = c.at(b0), e = c.at(b1), fi = ms(inMs), fo = ms(outMs);
  float d = db(depth);
  for (int k = 0; k < NSTEM; k++) {
    if (!(only >> k & 1)) continue;
    St& x = st[k];
    for (long i = std::max(0L, a); i < std::min(e, long(x.size())); i++) {
      float g = lerp(1.f, d, smooth01(float(i - a) / fi));
      if (e - i < fo) g = std::max(g, lerp(1.f, d, smooth01(float(e - i) / fo)));
      x.L[i] *= g, x.R[i] *= g;
    }
  }
}
