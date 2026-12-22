// scenes.hpp: title loop, countdown, canopy loop, landing and crash.
#pragma once
#include "kit.hpp"

inline Strip strip(const char* name, Stem st, float lufs, std::array<float, NREV> rev, std::function<void(const Ctx&, St&)> r, std::function<void(St&)> ins = nullptr) {
  Strip s;
  s.name = name, s.stem = st, s.lufs = lufs, s.rev = rev, s.render = std::move(r), s.insert = std::move(ins);
  return s;
}
inline Notes held(const std::vector<Chord>& c, float v, double over = 0) {
  Notes n;
  for (auto& k : c)
    for (float m : chordNotes(k.pad)) n.push_back({k.bar * 4, k.len * 4 + over, m, v});
  return n;
}

// ---------------------------------------------------------------- title: open fifths over an E pedal. The pitch G is absent.
inline const Chords& titleChords() {
  static const Chords c = {{0, 8, "E5(add9)", "E1", "E3 B3 F#4 B4"}, {8, 8, "Cmaj7#11/E (no5)", "E1", "C3 E3 B3 F#4 E4"}, {16, 8, "Am6/9/E", "E1", "A2 E3 C4 F#4 B4"}, {24, 8, "Bsus4/E", "E1", "B2 F#3 A3 E4 F#4"}};
  return c;
}
inline Song titleSong() {
  Song s;
  s.name = "title", s.beats = 128, s.loop = true, s.target = -20.5f, s.ceil = -3, s.glue = 0.5f, s.retDuck = 0;
  Notes pad = held(titleChords(), 0.8f, 6), choir;
  for (auto& k : titleChords())
    for (float m : chordNotes(k.pad)) choir.push_back({k.bar * 4 + 4, k.len * 4 - 6, m + (m < 50 ? 12 : 0), 0.7f});
  Notes glass, piano;
  auto g = [&](double bar, const char* t, float v) { append(glass, seq(bar * 4, t, v, 1.f)); };
  // call in the register of the countdown, answer an octave higher from the other side of the valley
  g(0, "E4:3 B4:3 F#5:2", 0.95f), g(5, "B5:3 F#6:5", 0.32f), g(8, "E5:3 B5:3 F#6:2", 0.75f), g(13, "E5:3 F#5:5", 0.45f);
  g(16, "E4:3 B4:3 F#5:2", 1.f), g(21, "B5:3 E6:3 F#6:2", 0.36f), g(24, "E5:3 B5:3 F#6:2", 0.8f), g(29, "A4:3 E5:3 B5:2", 0.5f);
  append(piano, seq(2 * 4, "E2:12@.7", 0.7f, 1.f)), append(piano, seq(3 * 4, "B4:3 F#5:9", 0.42f, 1.f));
  append(piano, seq(10 * 4, "C3:12@.6", 0.6f, 1.f)), append(piano, seq(11 * 4, "E4:3 B4:9", 0.42f, 1.f));
  append(piano, seq(18 * 4, "A2:12@.65", 0.6f, 1.f)), append(piano, seq(19 * 4, "C5:3 B4:3 F#4:6", 0.45f, 1.f));
  append(piano, seq(26 * 4, "B1:12@.7", 0.7f, 1.f)), append(piano, seq(27 * 4, "E4:3 A4:3 F#5:8", 0.45f, 1.f));
  s.log("pad", pad), s.log("choir", choir), s.log("glass", glass), s.log("piano", piano);

  SawSpec p;
  p.voices = 7, p.detune = 13, p.amp = {1.6f, 2.f, 0.95f, 2.2f}, p.oct = 0.06f, p.sub = 0.15f, p.envOct = 0, p.vibCents = 5, p.scatterMs = 220;
  p.cut = Curve({{0, 620}, {30, 1300}, {62, 700}, {94, 1500}, {126, 760}, {140, 620}}, true);
  Strip a = strip("pad", HARM, -30.f, {0, 0, 0.35f, 0.25f}, [=](const Ctx& c, St& o) { renderSaws(c, pad, o, p, 301); }, [](St& x) { Eq().hp(190, 4).peak(360, 0.8, -4).hs(3500, 3).run(x), chorus(x, 0.2f, 2.8f, 11, 0.5f, 31), width(x, 1.45f); });
  // every eight bars one long breath: the pad swells behind the motif and leaves the bar line to the silence
  a.vol.p = {{0, -9}};
  for (double b : {0.0, 32.0, 64.0, 96.0}) a.vol.p.push_back({b + 5, -7.f}), a.vol.p.push_back({b + 16, 1.f}), a.vol.p.push_back({b + 24, -1.f}), a.vol.p.push_back({b + 32, -9.f});
  a.vol.p.push_back({140, -9});
  s.add(a);
  ChoirSpec q;
  q.vowel = Curve({{0, 0.f}, {48, 0.5f}, {80, 0.1f}, {120, 0.9f}, {128, 0.f}}), q.amp = {1.8f, 2.f, 0.9f, 2.4f}, q.scatterMs = 260, q.breath = 0.16f, q.vibCents = 18;
  s.add(strip("choir", HARM, -31.5f, {0, 0, 0.5f, 0.35f}, [=](const Ctx& c, St& o) { renderChoir(c, choir, o, q, 302); }, [](St& x) { Eq().hp(220).peak(420, 0.9, -3).hs(4000, 4).run(x), chorus(x, 0.23f, 2.f, 14, 0.35f, 32), width(x, 1.35f); }));
  s.add(strip("glass", LEAD, -26.f, {0, 0, 0.18f, 0.3f}, [=](const Ctx& c, St& o) { renderGlass(c, glass, o, 303, 1.35f, 0.9f); })).d4 = 0.16f;
  s.add(strip("piano", LEAD, -25.f, {0, 0.05f, 0.25f, 0.45f}, [=](const Ctx& c, St& o) { renderPiano(c, piano, o, 304, 1.f, 4.f); }, [](St& x) {
    static const St body = pianoBody(78);
    x.add(reverb(x, body, 0.1f), 0.35f);
    Eq().hp(50).run(x);
  }));
  s.add(strip("drone", BASS, -33.f, {0, 0, 0.05f, 0}, [](const Ctx& c, St& o) {
    Notes n;
    for (int i = 0; i < 8; i++) n.push_back({i * 16.0, 17.5, 28, 0.8f});
    renderSub(c, n, o, {0.35f, 0.2f, 900, 900});
    SawSpec d;
    d.voices = 5, d.detune = 9, d.amp = {1.8f, 1, 1, 2.0f}, d.oct = 0, d.sub = 0.f, d.envOct = 0, d.noise = 0.02f, d.cut = Curve({{0, 150}, {40, 330}, {72, 170}, {110, 420}, {128, 150}, {144, 150}}, true);
    Notes m;
    for (int i = 0; i < 4; i++) m.push_back({i * 32.0, 33, 40, 0.8f}), m.push_back({i * 32.0, 33, 47, 0.5f});
    renderSaws(c, m, o, d, 305);
  }));
  s.add(strip("air", ATMOS, -30.5f, {0, 0, 0.3f, 0.3f}, [](const Ctx& c, St& o) {
    addTunedAir(c, o, 0, 128 + 5.4, {64, 71, 78}, 1.f, 306);
    addTunedAir(c, o, 0, 128 + 5.4, {83, 88}, 0.22f, 316);  // a thin whistle on the edge of the rock, now and then
    for (int ch = 0; ch < 2; ch++) {  // open wind below the whistles
      Rng r(307 + ch);
      Drift d(308, 0.16f, SR / 64.f), e(309 + ch, 0.3f, SR / 64.f);
      Svf f;
      Buf& b = ch ? o.R : o.L;
      long n = std::min(long(c.n()), c.at(133.4)), fd = secs(1.8);
      float g = 0;
      for (long i = 0; i < n; i++) {
        if ((i & 63) == 0) f.set(520.f * std::exp2(0.8f * d.tick() + 0.2f * e.tick()), 0.8f), g = 0.55f;
        f.tick(r.g());
        float ed = std::sqrt(clampf(std::min(float(i) / fd, float(n - i) / fd), 0.f, 1.f));
        b[i] += f.bp * 0.012f * g * ed;
      }
    }
  })).wid = 1.3f;
  const Kit& kit = Kit::get();
  std::vector<Trig> hb, far;
  for (int i = 0; i < 16; i++) hb.push_back({i * 8.0, 0.9f}), hb.push_back({i * 8.0 + 1.0, 0.55f});
  for (int i = 0; i < 4; i++) far.push_back({i * 32.0 + 16, 0.8f}), far.push_back({i * 32.0 + 28, 0.4f}), far.push_back({i * 32.0 + 30, 0.55f});
  s.add(strip("heartbeat", DRUMS, -31.f, {0, 0, 0.1f, 0.05f}, [=, &kit](const Ctx& c, St& o) { play(c, o, hb, kit.kickSoft, {0, 0, 1.3f}, 310); }, [](St& x) { Eq().lp(160).run(x); }));
  s.add(strip("far drums", ATMOS, -33.f, {0, 0, 0.3f, 0.6f}, [=, &kit](const Ctx& c, St& o) { play(c, o, far, kit.taikoLow, {0, 4, 1.3f, 0.6f, 0, 0.5f, 0.4f}, 311); }, [](St& x) { Eq().lp(900).run(x), x.gain(0.4f); }));
  s.add(strip("swells", ATMOS, -34.f, {0, 0, 0.3f, 0.3f}, [&kit](const Ctx& c, St& o) {
    St rv = reversed(kit.crash[1]);
    for (double b : {32.0, 64.0, 96.0, 128.0}) mixAt(o, rv, c.at(b) - long(rv.size()) + ms(60), 0.7f, 0.7f);
  }, [](St& x) { Eq().hp(500).lp(6500).run(x); }));
  return s;
}

// ---------------------------------------------------------------- countdown: one note of the motif per second
inline const Chords& countChords() {
  static const Chords c = {{0, 0.75, "F#m7b5", "F#1", "A3 C4 E4 A4 E5"}, {0.75, 0.75, "Am(add9)", "A1", "A3 C4 E4 B4 E5"}, {1.5, 0.5, "B7", "B1", "A3 D#4 F#4 B4 F#5"}};
  return c;
}
inline Song countdownSong() {
  Song s;
  s.name = "countdown", s.beats = 9, s.tail = 1, s.target = -15.5f, s.lufs1 = 8, s.ceil = -3.f, s.glue = 0.8f, s.retDuck = 2;
  const Kit& kit = Kit::get();
  std::vector<Trig> hits = {{0, 0.8f}, {3, 0.9f}, {6, 1.f}};
  for (auto& h : hits) s.kicks.push_back(h);
  Notes saws, stab, choir, sub, lead, glass, braam;
  const double at[3] = {0, 3, 6}, len[3] = {2.9, 2.9, 1.95};
  for (int i = 0; i < 3; i++) {
    const Chord& k = countChords()[i];
    float v = 0.7f + 0.15f * i, r = pitch(k.bass);
    for (float m : chordNotes(k.pad)) saws.push_back({at[i], len[i], m, v}), stab.push_back({at[i], 0.8, m, v}), choir.push_back({at[i], len[i], m, v});
    sub.push_back({at[i], len[i] - 0.05, r, v}), braam.push_back({at[i], len[i] - 0.3, r, v}), braam.push_back({at[i], len[i] - 0.3, r + 12, v * 0.8f});
  }
  append(lead, seq(0, "E4:3@.75 B4:3@.88 F#5:1.95@1", 1, 0.98f)), append(glass, seq(0, "E5:3@.7 B5:3@.85 F#6:2@1", 1, 1.f));
  s.log("saws", saws), s.log("choir", choir), s.log("sub", sub), s.log("lead", lead), s.log("glass", glass), s.log("braam", braam);
  s.add(strip("hits", DRUMS, -17.f, {0.08f, 0.05f, 0.22f, 0.12f}, [=, &kit](const Ctx& c, St& o) {
    for (int i = 0; i < 3; i++) {
      float g = 0.62f + 0.19f * i;
      mixAt(o, kit.impact[i], c.at(at[i]), g, g), mixAt(o, kit.kickBig[0], c.at(at[i]), g * 0.8f, g * 0.8f), mixAt(o, kit.taikoLow[i], c.at(at[i]), g * 0.9f, g * 0.9f);
      mixAt(o, kit.snareBig[i], c.at(at[i]), g * 0.35f, g * 0.35f);
    }
  }));
  std::vector<Trig> roll, tick, tom;
  pat(roll, 0.75, "3.3.3.4.4.4.", 0.25), pat(roll, 1.5, "44555566", 0.125), pat(roll, 1.75, "667777889999", 1.0 / 12);
  pat(tick, 0, "7.5.5.7.5.5.7.5.5.7.5.5.", 0.25), pat(tick, 1.5, "76757675", 0.25);
  pat(tom, 0.75, "........4.5.", 0.25), pat(tom, 1.5, "....6789", 0.25);
  s.add(strip("roll", DRUMS, -24.f, {0.25f, 0.06f, 0.08f, 0}, [=, &kit](const Ctx& c, St& o) { play(c, o, roll, kit.snare, {0, 1.5f, 1.3f, 0.4f, 0.05f}, 401), play(c, o, tom, kit.taikoMid, {0, 2, 1.2f, 0.2f, 0, 1, 0.4f}, 402); }));
  s.add(strip("ticks", DRUMS, -32.f, {0.1f, 0.04f, 0, 0}, [=, &kit](const Ctx& c, St& o) { play(c, o, tick, kit.tick, {0, 0, 1.2f, 0, 0.1f, 1, 0.5f}, 403); }));
  SawSpec p;
  p.detune = 18, p.amp = {0.006f, 0.8f, 0.75f, 0.12f}, p.envOct = 1.4f, p.envMs = 300, p.cut = Curve({{0, 900}, {3, 1700}, {6, 3600}, {8, 9000}}, true);
  Strip a = strip("saws", HARM, -20.f, {0, 0.12f, 0.16f, 0.05f}, [=](const Ctx& c, St& o) { renderSaws(c, saws, o, p, 404); }, [](St& x) { Eq().hp(160, 4).peak(330, 0.9, -2).hs(9000, 2).run(x), ott(x, 0.35f), width(x, 1.15f); });
  a.kick = {6, 4, 3}, a.vol = Curve({{0, -3}, {7.9, 1.5f}});
  s.add(a);
  ChoirSpec q;
  q.vowel = Curve({{0, 0.2f}, {4, 1.f}, {7, 2.f}}), q.amp = {0.09f, 1, 0.95f, 0.2f}, q.scatterMs = 35;
  Strip ch = strip("choir", HARM, -22.f, {0, 0.05f, 0.4f, 0.1f}, [=](const Ctx& c, St& o) { renderChoir(c, choir, o, q, 405); }, [](St& x) { Eq().hp(170, 4).peak(2800, 0.8, 3).hs(7000, 3).run(x), width(x, 1.2f); });
  ch.vol = Curve({{0, -4}, {7.9, 3}});
  s.add(ch);
  Strip sb = strip("sub", BASS, -20.f, {0, 0, 0, 0}, [=](const Ctx& c, St& o) { renderSub(c, sub, o, {0.25f, 0.12f, 6, 30, 60}); });
  sb.kick = {9, 9, 9};
  s.add(sb);
  Strip br = strip("braam", BASS, -21.f, {0, 0.05f, 0.25f, 0.06f}, [=](const Ctx& c, St& o) { renderBraam(c, braam, o, 406); }, [](St& x) { Eq().hp(75, 4).run(x); });
  br.kick = {5, 2, 1};
  s.add(br);
  LeadSpec l;
  l.cut = Curve({{0, 2500}, {8, 9500}}, true), l.scoop = 0.6f;
  s.add(strip("lead", LEAD, -20.f, {0, 0.14f, 0.18f, 0.05f}, [=](const Ctx& c, St& o) { renderLead(c, lead, o, l, 407); }, [](St& x) { drive(x, 1.8f, 0.12f, 0.6f), Eq().hp(230, 4).peak(1900, 0.8, 2).run(x), ott(x, 0.35f, 260, 2800); })).vol = Curve({{0, -2}, {7.9, 1.5f}});
  s.add(strip("glass", LEAD, -25.f, {0, 0.05f, 0.2f, 0.3f}, [=](const Ctx& c, St& o) { renderGlass(c, glass, o, 408, 1.8f, 1.1f); }));
  s.add(strip("riser", ATMOS, -21.f, {0, 0.08f, 0.15f, 0}, [](const Ctx& c, St& o) { addRiser(c, o, -0.5, 8, 1.f, 380, 9500, 409, 1.9f), addToneRiser(c, o, 0, 8, 47, 19, 1.3f, 1, 8, 410, 1.7f); }, [](St& x) { Eq().hp(200, 4).run(x), width(x, 1.3f); }));
  // the held breath: a quiet reversed gust inside the silent beat, on its own stem so the gate does not touch it
  Strip in = strip("breath", INTENS, -44.f, {0, 0, 0, 0}, [](const Ctx& c, St& o) { addRiser(c, o, 8.05, 8.97, 1.f, 900, 3800, 411, 1.4f, 0.8f); });
  s.add(in);
  s.edits.push_back([](const Ctx& c, std::vector<St>& st) {
    long a = c.at(8.0), f = ms(34);
    for (int i = 0; i < NSTEM; i++) {
      if (i == INTENS) continue;
      for (long k = std::max(0L, a); k < long(st[i].size()); k++) {
        float g = lerp(1.f, db(-36), smooth01(float(k - a) / f)) * clampf(1.f - float(k - c.at(9.0)) / ms(120), 0.f, 1.f);
        st[i].L[k] *= g, st[i].R[k] *= g;
      }
    }
  });
  return s;
}

// ---------------------------------------------------------------- canopy: the motif in G major, resolved to a major third
inline const Chords& canopyChords() {
  static const Chords c = {{0, 4, "Gadd9", "G1", "G3 B3 D4 A4"},   {4, 4, "D/F#", "F#1", "A3 D4 E4 F#4"},   {8, 4, "Em9", "E1", "G3 B3 D4 F#4"},   {12, 4, "Cmaj9", "C2", "G3 B3 D4 E4"},
                           {16, 4, "Gadd9/B", "B1", "G3 B3 D4 A4"}, {20, 4, "Cmaj9", "C2", "G3 B3 E4 D5"}, {24, 4, "Am9", "A1", "G3 C4 E4 B4"}, {28, 4, "D6sus4", "D2", "G3 A3 D4 B4"}};
  return c;
}
inline Song canopySong() {
  Song s;
  s.name = "canopy", s.beats = 128, s.loop = true, s.target = -16.f, s.ceil = -6, s.glue = 0.7f, s.retDuck = 2;
  const Kit& kit = Kit::get();
  std::vector<Trig> k, sn, sh, tm;
  for (int b = 0; b < 32; b += 2) {
    pat(k, b, b % 4 ? "8.........5....." : "8..............."), pat(k, b + 1, "........6.......");
    pat(sn, b + 1, "7...............");
    const float g = b >= 8 && b < 16 ? 0.6f : 1.f;  // the middle belongs to the piano
    pat(sh, b, "5.3.6.3.5.3.6.3.", 0.25, g), pat(sh, b + 1, "5.3.6.3.5.3.6.35", 0.25, g);
    if (b % 8 == 6) pat(tm, b + 1, "........4...5.6.");
  }
  for (auto& t : k) s.kicks.push_back({t.beat, t.vel * 0.8f});
  s.add(strip("kick", DRUMS, -23.f, {0.05f, 0, 0.03f, 0}, [=, &kit](const Ctx& c, St& o) { play(c, o, k, kit.kickSoft, {0, 2, 1.2f}, 501); }));
  s.add(strip("snap", DRUMS, -27.f, {0.2f, 0.1f, 0.25f, 0}, [=, &kit](const Ctx& c, St& o) { play(c, o, sn, kit.clap, {0, 2, 1.2f, 0.3f}, 502), play(c, o, sn, kit.rim, {0, 2, 1.2f, 0.3f, 0, 0.4f}, 503); }));
  s.add(strip("shaker", DRUMS, -34.f, {0.1f, 0.05f, 0.05f, 0}, [=, &kit](const Ctx& c, St& o) { play(c, o, sh, kit.shaker, {5, 2, 1.2f, 0.4f, 0.15f}, 504); })).pan = 0.2f;
  s.add(strip("toms", DRUMS, -31.f, {0.1f, 0, 0.4f, 0.1f}, [=, &kit](const Ctx& c, St& o) { play(c, o, tm, kit.taikoLow, {0, 3, 1.2f, 0.4f, 0, 1, 0.4f}, 505); }));
  Notes sub, pad = held(canopyChords(), 0.8f, 1.2), choir = held(canopyChords(), 0.7f, 0.5), mel, lh, arp;
  for (auto& c : canopyChords()) {
    float r = pitch(c.bass);
    sub.push_back({c.bar * 4, 9.8, r, 0.9f}), sub.push_back({c.bar * 4 + 10, 5.8, r, 0.8f});
    auto v = chordNotes(c.pad);
    static const int o[16] = {0, 1, 2, 3, 2, 1, 2, 3, 0, 1, 2, 3, 2, 3, 1, 2};
    for (int i = 0; i < 32; i++) arp.push_back({c.bar * 4 + i * 0.5, 0.45, v[o[i & 15]] + 12, (i % 3 == 0 ? 0.8f : 0.5f)});
    lh.push_back({c.bar * 4, 7.5, r + 12, 0.5f}), lh.push_back({c.bar * 4 + 1.5, 6, r + 19 - (c.name == "Am9" ? 0.f : 0.f), 0.35f});
    lh.push_back({c.bar * 4 + 3, 5, v[1], 0.35f}), lh.push_back({c.bar * 4 + 8, 7.5, v[0], 0.4f}), lh.push_back({c.bar * 4 + 9.5, 6, v[2], 0.33f});
  }
  for (auto& x : lh)
    if (std::fabs(std::fmod(x.t, 16.0) - 1.5) < 0.01 && std::fabs(x.t - 17.5) < 0.01) x.p = 57;  // D/F#: A instead of the fifth above F#
  append(mel, seq(0, "G4:3 D5:3 A5:2 B5:5 A5:1 G5:2 A5:6 F#5:2 E5:3 D5:5 "
                     "G4:3 D5:3 F#5:2 G5:5 F#5:1 D5:2 E5:6 D5:2 B4:3 D5:5 "
                     "G4:3 D5:3 A5:2 B5:5 D6:3 B5:6 A5:2 G5:3 E5:5 "
                     "E5:3 C5:3 B4:2 G5:5 E5:3 A5:4 G5:2 E5:2 D5:8", 0.72f, 0.98f));
  s.log("sub", sub), s.log("pad", pad), s.log("melody", mel), s.log("piano.l", lh), s.log("arp", arp);
  Strip sb = strip("sub", BASS, -24.f, {0, 0, 0, 0}, [=](const Ctx& c, St& o) { renderSub(c, sub, o, {0.3f, 0.12f, 18, 90, 40}); });
  sb.kick = {5, 5, 5};
  s.add(sb);
  SawSpec p;
  p.voices = 7, p.detune = 13, p.amp = {0.5f, 2, 0.95f, 1.3f}, p.envOct = 0, p.oct = 0.12f, p.sub = 0.3f, p.vibCents = 5, p.scatterMs = 60, p.cut = Curve({{0, 1500}, {64, 2600}, {112, 3000}, {128, 1500}, {150, 1500}}, true);
  Strip a = strip("pad", HARM, -22.f, {0, 0.05f, 0.3f, 0.1f}, [=](const Ctx& c, St& o) { renderSaws(c, pad, o, p, 506); }, [](St& x) { Eq().hp(120, 4).peak(300, 0.9, -1.5).run(x), chorus(x, 0.3f, 2.4f, 10, 0.5f, 51), width(x, 1.35f); });
  a.kick = {3, 3, 2};
  a.vol = Curve({{0, 0}, {28, 0}, {40, -4}, {58, -3}, {68, 1}, {100, 1}, {116, -2}, {128, 0}, {145, 0}});
  s.add(a);
  ChoirSpec q;
  q.vowel = Curve({{0, 0.8f}, {64, 1.4f}, {100, 1.6f}, {128, 0.8f}}), q.amp = {0.6f, 2, 0.95f, 1.2f}, q.scatterMs = 120, q.breath = 0.09f;
  s.add(strip("choir", HARM, -27.f, {0, 0.05f, 0.45f, 0.12f}, [=](const Ctx& c, St& o) { renderChoir(c, choir, o, q, 507); }, [](St& x) { Eq().hp(170).run(x), chorus(x, 0.25f, 2, 12, 0.3f, 52), width(x, 1.25f); }));
  s.strips.back().vol = Curve({{0, 0}, {28, -1}, {36, -14}, {58, -14}, {66, 1}, {100, 2}, {114, -5}, {128, 0}, {145, 0}});
  PluckSpec pl;
  pl.decay = 0.22f, pl.fm = 0.5f, pl.open = Curve({{0, 0.7f}, {80, 1.6f}, {128, 0.7f}}, true);
  s.add(strip("arp", HARM, -29.f, {0, 0.1f, 0.2f, 0.05f}, [=](const Ctx& c, St& o) { renderPluck(c, arp, o, pl, 508); }, [](St& x) { Eq().hp(260).run(x), width(x, 1.2f); })).d8 = 0.35f;
  s.strips.back().vol = Curve({{0, -9}, {30, -5}, {62, -3}, {70, 1}, {104, 1}, {128, -9}, {145, -9}});
  s.add(strip("piano", LEAD, -20.5f, {0, 0.08f, 0.2f, 0.06f}, [=](const Ctx& c, St& o) { renderPiano(c, mel, o, 509, 0.45f), renderPiano(c, lh, o, 510, 0.8f); }, [](St& x) {
    static const St body = pianoBody(79);
    x.add(reverb(x, body, 0.1f), 0.3f);
    Eq().hp(70).peak(260, 1, -2).peak(3000, 0.8, 2).run(x), compress(x, {-22, 2.2f, 8, 12, 160, 0});
  }));
  LeadSpec l;
  l.voices = 5, l.detune = 7, l.sq = 0.5f, l.oct = 0.05f, l.atk = 45, l.rel = 380, l.glideMs = 70, l.vibCents = 16, l.cut = Curve({{0, 1700}, {96, 3400}, {128, 1700}}, true);
  s.add(strip("soft", LEAD, -25.5f, {0, 0.1f, 0.35f, 0.08f}, [=](const Ctx& c, St& o) { renderLead(c, mel, o, l, 511); }, [](St& x) { Eq().hp(220).run(x), chorus(x, 0.4f, 1.5f, 10, 0.45f, 53); })).d4 = 0.2f;
  Notes glass;
  append(glass, seq(8, "B6:8 -:16 A6:8 -:16 D7:8 -:16 B6:8", 0.5f, 1.f));
  s.log("glass", glass);
  s.add(strip("glass", LEAD, -34.f, {0, 0, 0.3f, 0.3f}, [=](const Ctx& c, St& o) { renderGlass(c, glass, o, 512, 2.2f, 0.7f); }));
  s.add(strip("air", ATMOS, -38.f, {0, 0, 0.3f, 0.2f}, [](const Ctx& c, St& o) { addTunedAir(c, o, 0, 128 + 5.4, {74, 79, 86}, 1.f, 513); }));
  return s;
}

// ---------------------------------------------------------------- bloom: the parachute opens, G major over the start of the loop
inline Song bloomSong() {
  Song s;
  s.name = "bloom", s.beats = 8, s.tail = 14, s.target = -17.5f, s.ceil = -6, s.glue = 0.5f, s.retDuck = 1;
  const Kit& kit = Kit::get();
  Chords c = {{0, 1.6, "Gadd9", "G1", "G3 B3 D4 A4 B4"}};
  Notes n = held(c, 0.9f), gl = seq(0, "B5:1.5 D6:1.5 A6:1 B6:8", 0.7f, 1.f);
  s.log("choir", n), s.log("glass", gl);
  s.add(strip("boom", DRUMS, -20.f, {0.05f, 0, 0.3f, 0.2f}, [&kit](const Ctx& c, St& o) { mixAt(o, kit.impact[0], 0, 0.7f, 0.7f), mixAt(o, kit.taikoLow[0], 0, 0.8f, 0.8f), mixAt(o, kit.crash[1], 0, 0.45f, 0.45f); }, [](St& x) { Eq().lp(9000).run(x); }));
  ChoirSpec q;
  q.vowel = Curve({{0, 2.f}, {7, 0.8f}}), q.amp = {0.07f, 2, 0.9f, 2.6f}, q.scatterMs = 50;
  s.add(strip("choir", HARM, -19.f, {0, 0.05f, 0.5f, 0.2f}, [=](const Ctx& c, St& o) { renderChoir(c, n, o, q, 801); }, [](St& x) { Eq().hp(170).peak(780, 0.9, -2).peak(3000, 0.8, 4).run(x), width(x, 1.35f); }));
  SawSpec p;
  p.voices = 9, p.detune = 17, p.amp = {0.02f, 1.2f, 0.6f, 2.4f}, p.envOct = 1.2f, p.envMs = 900, p.cut = Curve({{0, 4500}, {10, 900}}, true);
  s.add(strip("saws", HARM, -19.f, {0, 0.08f, 0.35f, 0.12f}, [=](const Ctx& c, St& o) { renderSaws(c, n, o, p, 802); }, [](St& x) { Eq().hp(140, 4).run(x), width(x, 1.4f); }));
  s.add(strip("sub", BASS, -24.f, {0, 0, 0, 0}, [](const Ctx& c, St& o) { renderSub(c, {{0, 6, 31, 0.9f}}, o, {0.3f, 0.12f, 8, 1500, 0, 2.2f}); }));
  s.add(strip("glass", LEAD, -28.f, {0, 0, 0.3f, 0.3f}, [=](const Ctx& c, St& o) { renderGlass(c, gl, o, 803, 2.4f, 0.9f); }));
  s.add(strip("fall", ATMOS, -27.f, {0, 0.05f, 0.3f, 0.1f}, [](const Ctx& c, St& o) { addDownlifter(c, o, 0, 9, 1.f, 804); }, [](St& x) { Eq().hp(300).run(x), width(x, 1.4f); }));
  s.master = Curve({{0, 0}, {6, 0}, {20, -22}});
  return s;
}

// ---------------------------------------------------------------- landed: IV, V, I. The motif comes to rest.
inline Song landedSong() {
  Song s;
  s.name = "landed", s.beats = 24, s.tail = 9, s.target = -16.f, s.lufs1 = 16, s.ceil = -2, s.glue = 0.6f, s.retDuck = 1;
  const Kit& kit = Kit::get();
  Chords c = {{0, 1, "Cmaj9", "C2", "G3 B3 D4 E4"}, {1, 1, "D6sus4", "D2", "G3 A3 D4 B4"}, {2, 4, "Gadd9", "G1", "G3 B3 D4 A4 D5"}};
  Notes pad = held(c, 0.85f), choir = pad, mel, lh, sub;
  append(mel, seq(0, "G4:3@.7 D5:3@.75 A5:2@.8 B5:14@.9", 0.8f, 1.f));
  append(lh, seq(0, "C3:4 D3:4 G2:14", 0.55f, 1.f)), append(lh, seq(8, "G1:14", 0.6f, 1.f)), append(lh, seq(9.5, "D3:12", 0.4f, 1.f)), append(lh, seq(11, "B3:10", 0.35f, 1.f));
  append(sub, seq(0, "C2:3.9 -:.1 D2:3.9 -:.1 G1:12", 0.8f, 1.f));
  s.log("pad", pad), s.log("melody", mel), s.log("piano.l", lh), s.log("sub", sub);
  std::vector<Trig> k = {{0, 0.7f}, {8, 0.9f}}, t = {{6, 0.4f}, {7, 0.6f}, {7.5, 0.5f}, {8, 0.8f}};
  for (auto& x : k) s.kicks.push_back(x);
  s.add(strip("kick", DRUMS, -24.f, {0.05f, 0, 0.05f, 0}, [=, &kit](const Ctx& c, St& o) { play(c, o, k, kit.kickSoft, {}, 601), play(c, o, t, kit.taikoLow, {0, 3, 1.3f, 0.4f, 0, 0.5f, 0.3f}, 602); })).rev[HALL] = 0.25f;
  SawSpec p;
  p.voices = 7, p.detune = 13, p.amp = {0.14f, 2, 0.9f, 1.1f}, p.envOct = 0, p.cut = Curve({{0, 1800}, {8, 3600}, {24, 700}}, true), p.oct = 0.15f;
  Strip a = strip("pad", HARM, -22.f, {0, 0.05f, 0.35f, 0.12f}, [=](const Ctx& c, St& o) { renderSaws(c, pad, o, p, 603); }, [](St& x) { Eq().hp(120, 4).run(x), chorus(x, 0.3f, 2.4f, 10, 0.5f, 61), width(x, 1.35f); });
  a.vol = Curve({{0, 0}, {8, 0}, {24, -24}});
  s.add(a);
  ChoirSpec q;
  q.vowel = Curve({{0, 1.f}, {8, 1.8f}, {24, 0.4f}}), q.amp = {0.2f, 2, 0.95f, 1.6f}, q.scatterMs = 80;
  Strip h = strip("choir", HARM, -24.f, {0, 0.05f, 0.5f, 0.15f}, [=](const Ctx& c, St& o) { renderChoir(c, choir, o, q, 604); }, [](St& x) { Eq().hp(170).run(x), width(x, 1.25f); });
  h.vol = Curve({{0, 0}, {10, 0}, {24, -20}});
  s.add(h);
  s.add(strip("sub", BASS, -25.f, {0, 0, 0, 0}, [=](const Ctx& c, St& o) { renderSub(c, sub, o, {0.3f, 0.12f, 14, 700, 40, 2.4f}); }));
  s.add(strip("piano", LEAD, -19.f, {0, 0.08f, 0.22f, 0.12f}, [=](const Ctx& c, St& o) { renderPiano(c, mel, o, 605, 0.4f, 6), renderPiano(c, lh, o, 606, 0.7f, 6); }, [](St& x) {
    static const St body = pianoBody(80);
    x.add(reverb(x, body, 0.1f), 0.3f);
    Eq().hp(45).peak(3000, 0.8, 2).run(x);
  }));
  Notes gl = seq(8, "B6:8 G6:6", 0.6f, 1.f);
  s.add(strip("glass", LEAD, -31.f, {0, 0, 0.3f, 0.3f}, [=](const Ctx& c, St& o) { renderGlass(c, gl, o, 607, 2.6f, 0.8f); }));
  return s;
}

// ---------------------------------------------------------------- crash: a dry hit, room for the tape stop, then the boom
// The runtime slows the running music down for 0.95 s. The dark part answers exactly one second after the hit, and the
// motif breaks on F natural.
inline Song crashSong() {
  Song s;
  s.name = "crash", s.beats = 18, s.tail = 8, s.target = -14.f, s.lufs0 = 3, s.lufs1 = 9, s.ceil = -2.5f, s.glue = 0.6f, s.retDuck = 0;
  const Kit& kit = Kit::get();
  constexpr double B = 3;  // beat of the boom
  s.add(strip("hit", DRUMS, -13.f, {0.12f, 0.04f, 0.05f, 0}, [&kit](const Ctx& c, St& o) {
    St h = kit.impact[1];
    for (size_t i = 0; i < h.size(); i++) {
      float g = std::exp(-float(i) / (0.07f * SR));
      h.L[i] *= g, h.R[i] *= g;
    }
    mixAt(o, h, 0, 1.f, 1.f), mixAt(o, kit.snareBig[1], 0, 0.45f, 0.45f), mixAt(o, kit.taikoMid[2], ms(46), 0.3f, 0.2f), mixAt(o, kit.taikoHigh[1], ms(105), 0.12f, 0.2f);
  }));
  s.add(strip("boom", DRUMS, -15.f, {0, 0.05f, 0.25f, 0.25f}, [&kit](const Ctx& c, St& o) { mixAt(o, kit.impactBig[1], c.at(B), 1.f, 1.f), mixAt(o, kit.taikoLow[1], c.at(B) + ms(12), 0.5f, 0.6f); }));
  s.add(strip("sub", BASS, -21.f, {0, 0, 0, 0}, [](const Ctx& c, St& o) { addSubDrop(c, o, B, 95, 27, 2.8f, 1.f); }));
  Notes br = {{B, 4.5, 28, 1.f}, {B, 4.5, 29, 0.8f}, {B, 4.5, 34, 0.6f}}, ch = {{B, 4, 52, 0.9f}, {B, 4, 53, 0.9f}, {B, 4, 59, 0.8f}, {B, 4, 65, 0.8f}}, gl;
  append(gl, seq(B + 0.75, "E6:1.5 B5:1.5 F5:10", 0.8f, 1.f));
  s.log("braam", br), s.log("choir", ch), s.log("glass", gl);
  s.add(strip("braam", HARM, -20.f, {0, 0.05f, 0.3f, 0.2f}, [=](const Ctx& c, St& o) { renderBraam(c, br, o, 701); }, [](St& x) { drive(x, 2.5f, 0.2f, 0.6f), Eq().hp(60).lp(3500).run(x); }));
  ChoirSpec q;
  q.amp = {0.05f, 0.8f, 0.5f, 1.6f}, q.vowel = Curve({{B, 2}, {B + 4, 0}}), q.vibCents = 45;
  s.add(strip("choir", HARM, -24.f, {0, 0, 0.5f, 0.35f}, [=](const Ctx& c, St& o) { renderChoir(c, ch, o, q, 702); }, [](St& x) { Eq().hp(150).run(x); }));
  s.add(strip("glass", LEAD, -26.f, {0, 0, 0.25f, 0.5f}, [=](const Ctx& c, St& o) { renderGlass(c, gl, o, 703, 2.2f, 1.f); }));
  s.add(strip("wind", ATMOS, -33.f, {0, 0, 0.2f, 0.3f}, [](const Ctx& c, St& o) { addDownlifter(c, o, B, B + 12, 1.f, 704), addTunedAir(c, o, 1, 24, {64, 65, 71}, 0.8f, 705); }));
  s.master = Curve({{0, 0}, {14, 0}, {25, -30}});
  return s;
}
