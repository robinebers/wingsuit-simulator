// flight.hpp: drop, flight A, flight B, breakdown, second drop, flight C, and the first bars of A again so the
// loop back from C carries the right reverb tails.
#pragma once
#include "band.hpp"

inline Song flightSong() {
  Parts p;
  p.name = "flight", p.beats = FEND * 4 + 16, p.tail = 4;
  p.ch = flightChords();
  p.tonic = [](double bar) { return bar >= BD + 26 && bar < FEND ? 7 : 4; };
  Arranger a(p);
  auto &kD = p.kD, &kH = p.kH, &sD = p.sD, &sH = p.sH, &hc = p.hc, &tl = p.tl, &tm = p.tm, &th = p.th, &rd = p.rd, &cr = p.cr, &crS = p.crS;

  // ------------------------------------------------------------------ drop: half-time weight, sixteenth hats keep the speed
  a.half(DROP, 8, 0);
  for (double b : {8.0, 10.0, 12.0, 14.0}) pat(hc, b, ".3.4.3.4.3.4.3.4"), pat(hc, b + 1, ".3.4.3.4.3.4.3.4");
  for (double b : {3.0, 7.0, 11.0}) pat(hc, b + 0.75, "34567876", 0.125);
  for (int i = 0; i < 8; i++) {
    pat(tl, 2 * i, "9...........8..."), pat(tl, 2 * i + 1, i % 2 ? "........8......." : "........8.....5.");
    pat(tm, 2 * i + 1, i % 4 == 3 ? "....5.6.7.7.8..." : "....4......5.6..");
    if (i % 4 == 3) pat(th, 2 * i + 1, ".............789");
  }
  a.cut(kH, 15, 16), a.cut(hc, 15, 16), a.cut(sH, 15, 16);
  pat(sH, 15, "9..............."), pat(sD, 15, "....6.6.7.7.8..."), pat(kD, 15, "8.....7...7.....");
  pat(cr, 0, "9"), pat(cr, 8, "9"), pat(crS, 4, "7"), pat(crS, 12, "8");
  a.wall332(DROP, DROP + 16), a.choirFull(DROP, DROP + 16, 0.95f);
  append(p.choirHi, seq(0, kSoprano, 0.85f, 0.99f)), append(p.legato, seq(32, std::string(kSoprano).substr(std::string(kSoprano).find("E6:4")), 0.85f, 1.f));
  append(p.lead, seq(0, kTheme, 0.95f));
  for (auto& k : themeChords()) {
    float r = pitch(k.bass);
    double t = k.bar * 4;
    std::vector<std::array<double, 2>> h = k.len == 2 ? std::vector<std::array<double, 2>>{{0, 2.85}, {3, 2.85}, {6, 1.9}} : std::vector<std::array<double, 2>>{{0, 2.9}, {3, 0.95}};
    if (k.name == "B7") h = {{0, 2.0}, {2, 1.4}};
    for (auto& x : h) p.sub.push_back({t + x[0], x[1], r, 1.f}), p.reese.push_back({t + x[0], x[1], r < 34 ? r + 12 : r, 0.95f});
  }
  for (double b : {3.0, 7.0, 11.0}) a.growlFill(b);
  a.intensity(DROP, DROP + 8, 0.95f, false), a.intensity(DROP + 8, DROP + 15, 0.95f, true);

  // ------------------------------------------------------------------ flight A: drive over an E pedal, the motif as an arpeggio
  auto sectionA = [&](double b, int bars) {
    a.dnb(b, std::min(bars, 8), 1);
    pat(cr, b, "8");
    a.pads(b, b + bars, 0.85f);
    append(p.glass, seq(b * 4, "E5:3 B5:3 F#6:2 G6:8", 0.7f, 1.f));
    for (int i = 0; i < std::min(bars, 30) / 2; i++) a.riff(b + 2 * i, i % 2 ? "P2" : "P1", true);
    for (int i = 0; i < bars / 4; i++) a.growlFill(b + 4 * i + 3);
    a.intensity(b, b + (bars > 8 ? 31.5 : bars), 1.f, true);
    p.hits.push_back({b, {2, 0.7f}}), a.fall(b, 3, 0.5f, 2), a.suck(b, 0.5f);
    p.braam.push_back({b * 4, 3, 28, 0.7f});
    a.arp8(b, b + (bars > 8 ? 31.5 : bars), 0.7f, bars > 8 ? 1.f : 0.7f + 0.3f * bars / 31.5f);
    if (bars <= 8) return;
    a.cut(sD, b + 7, b + 8), a.cut(p.gh, b + 7, b + 8);
    pat(sD, b + 7, "....9.......9.67"), pat(th, b + 7, "..........5.6..."), pat(tm, b + 7, ".............7.8");
    a.dnb(b + 8, 8, 2);
    pat(crS, b + 8, "7");
    a.cut(sD, b + 15, b + 16), a.cut(kD, b + 15.5, b + 16);
    pat(sD, b + 15, "....9..6.6..8.88"), pat(tm, b + 15, "........6.7.7.8."), pat(tl, b + 15, "..............89");
    a.dnb(b + 16, 16, 2);
    pat(cr, b + 16, "9"), pat(crS, b + 24, "8");
    for (int i = 8; i < 14; i++) pat(rd, b + 16 + i, "8.5.7.5.8.5.7.5.");
    // last two bars: kick on every beat, snare rush, then the tape stops
    a.cutBeat(b + 30, b + 32);
    pat(kD, b + 30, "8...8...8...8..."), pat(sD, b + 30, "4.4.4.4.5.5.5.5."), pat(kD, b + 31, "8...8..."), pat(sD, b + 31, "66677788");
    a.cutAll(b + 31.5, b + 32);
    append(p.glass, seq((b + 4) * 4, "G5:3 B5:3 F#6:2 E6:8", 0.7f, 1.f)), append(p.glass, seq((b + 8) * 4, "E5:3 B5:3 F#6:2 G6:8", 0.8f, 1.f)), append(p.glass, seq((b + 12) * 4, "G5:3 D6:3 A6:2 F#6:4 A6:4", 0.8f, 1.f));
    a.bassLine("B1:1 B1:1 B1:1 B1:1 B1:.5 B1:.5 B1:.5 B1:.4", b + 30, 0.95f, 0.9f);
  };
  sectionA(FA, 32), sectionA(FEND, 4);
  append(p.soft, seq((FA + 16) * 4,
                     "E4:3 B4:3 F#5:2 G5:5 F#5:1 E5:2 "
                     "G4:3 D5:3 A5:2 B5:5 A5:1 G5:2 "
                     "E4:3 B4:3 F#5:2 G5:3 A5:1 B5:2 D6:2 "
                     "A5:3 F#5:3 E5:2 D#5:2 F#5:2 B5:1.9",
                     0.85f));

  // ------------------------------------------------------------------ flight B: the theme, then the hook, at full speed
  a.dnb(FB, 32, 3);
  for (int i = 0; i < 4; i++) pat(i % 2 ? crS : cr, FB + 8 * i, i % 2 ? "8" : "9");
  for (double b : {FB + 7, FB + 23}) a.cut(sD, b, b + 1), pat(sD, b, "....9..5.5..9.78"), pat(tm, b, "............6.7.");
  a.cutBeat(FB + 15, FB + 16);
  pat(kD, FB + 15, "9.....8..."), pat(sD, FB + 15, "....9....8..8.89"), pat(tl, FB + 15, "......7...7.8.89");
  a.cutAll(FB + 31, FB + 32);
  pat(kD, FB + 31, "9.....8....."), pat(sD, FB + 31, "....9....8.."), pat(tl, FB + 31, "9.....8.....");
  a.wallWide(FB, FB + 31);
  for (double x : {0.0, 1.5}) a.voice(p.big, chordAt(p.ch, FB + 31), (FB + 31) * 4 + x, 1.2, 1.f), a.voice(p.stab, chordAt(p.ch, FB + 31), (FB + 31) * 4 + x, 0.6, 1.f);
  for (int i = 0; i < 15; i++) a.riff(FB + 2 * i, i % 2 ? "R2" : "R1", true);
  for (int i = 0; i < 4; i++) a.growlFill(FB + 8 * i + 3);
  a.bassLine("B1:1.4 -:.1 B1:.9 -:.1 B1:1.4 -:.1 B1:1.4 -:.1 B1:1.3", FB + 30);
  append(p.lead, seq(FB * 4, kTheme, 0.92f));
  for (auto& x : seq((FB + 16) * 4, kHook, 0.9f, 0.92f))
    if (x.t < (FB + 31) * 4 + 2.9) p.lead.push_back(x);
  append(p.octv, window(seq(FB * 4, kTheme, 0.8f, 0.97f, -12), (FB + 8) * 4, (FB + 16) * 4));
  append(p.legato, seq(FB * 4, kSoprano, 0.75f, 1.f));
  for (auto& x : seq((FB + 16) * 4, kHook, 0.6f, 1.f))  // glass doubles the accents of the hook
    if (std::fmod(x.t, 4.0) < 0.1 && x.t < (FB + 31) * 4) p.glass.push_back({x.t, 2, x.p + 12, 0.6f});
  a.arp16(FB, FB + 31, 0.8f), a.intensity(FB, FB + 31, 1.f, true);

  // ------------------------------------------------------------------ breakdown: piano, then taiko on the motif rhythm, then the build
  for (double b : {BD + 0, BD + 8}) pat(tl, b, "7");
  for (int i = 0; i < 4; i++) {
    float g = 0.35f + 0.13f * i;
    pat(tl, BD + 16 + 2 * i, "9...........8...", 0.25, g), pat(tl, BD + 17 + 2 * i, "........8.......", 0.25, g);
    if (i >= 2) pat(tm, BD + 17 + 2 * i, "..........5.6.7.", 0.25, g);
  }
  for (int i = 0; i < 2; i++) pat(kD, BD + 24 + i, "6...6...7...7..."), pat(sD, BD + 24 + i, i ? "4...4...4.4.4.4." : "3...3...4...4...");
  for (int i = 0; i < 2; i++) pat(kD, BD + 26 + i, "8...8...8...8..."), pat(sD, BD + 26 + i, i ? "5.5.5.5.55555555" : "4.4.4.4.5.5.5.5.");
  pat(kD, BD + 28, "8...8...8...8..."), pat(sD, BD + 28, "5566556666776677"), pat(sD, BD + 29, "777777778888"), pat(kD, BD + 29, "8...8...8...");
  int hk = 0;
  for (double b : {BD + 29.75, BD + 30.5, BD + 31.25}) pat(kH, b, hk == 2 ? "9" : "8"), pat(tl, b, hk == 2 ? "9" : "8"), p.hits.push_back({b, {(hk + 1) % 3, 0.8f + 0.1f * hk}}), hk++;
  a.pads(BD, BD + 29.7, 0.9f), a.choirFull(BD + 4, BD + 16, 0.6f), a.choirFull(BD + 16, BD + 29.7, 0.85f), a.choirFull(BD + 29.7, D2, 0.95f);
  for (auto& k : p.ch) {
    double t = k.bar * 4, d = k.len * 4;
    float r = pitch(k.bass);
    if (k.bar >= BD + 4 && k.bar < BD + 29.7) p.sub.push_back({t, d - 0.08, foldSub(r), k.bar < BD + 16 ? 0.45f : 0.7f});
    if (k.bar >= BD + 16 && k.bar < BD + 29.7) p.reese.push_back({t, d - 0.05, foldSub(r) + 12, 0.8f});
    if (k.bar >= BD + 29.7 && k.bar < D2) {
      double l = k.bar > BD + 31 ? 1.6 : 2.4;
      p.sub.push_back({t, l, r, 0.95f}), p.reese.push_back({t, l, r, 1.f}), a.voice(p.big, k, t, l + 0.1, 1.f), a.voice(p.stab, k, t, 0.8, 1.f), p.braam.push_back({t, l, r, 0.9f});
    }
  }
  {  // the theme at half speed over the falling bass
    for (auto& x : seq(0, kTheme, 0.72f, 1.f))
      if (x.t < 32) p.pianoR.push_back({BD * 4 + x.t * 2, x.d * 2, x.p, x.t == 0 ? 0.85f : 0.6f + 0.15f * float(x.d >= 3)});
    static const char* L[4] = {"C3:2 G3:2 E4:2 D4:2 B3:4 G3:4", "B2:2 F#3:2 D4:2 A3:2 F#3:4 D3:4", "A2:2 E3:2 C4:2 G3:2 E3:4 B3:4", "G2:2 D3:2 B3:2 A3:2 D3:4 E3:4"};
    for (int i = 0; i < 4; i++) append(p.pianoL, seq((BD + 4 * i) * 4, L[i], 0.42f, 1.f));
    append(p.pianoR, seq((BD + 16) * 4, "B4:6 A4:2 G4:4 E4:4", 0.5f, 1.f));
  }
  append(p.soft, seq((BD + 16) * 4, "B5:6 A5:2 G5:4 E5:4 C6:6 B5:2 A5:4 G5:4 E6:6 D6:2 C6:4 D6:4 G5:2 C6:2 D6:3", 0.8f));
  for (auto& x : p.soft)
    if (x.t >= (BD + 16) * 4) p.legato.push_back({x.t, x.d * 1.02, x.p - 12, 0.85f});
  append(p.lead, seq((BD + 29.75) * 4, "G4:3 D5:3 A5:1.6", 1.f, 0.95f));
  append(p.glass, seq((BD + 2) * 4, "E5:3 B5:3 F#6:2", 0.5f, 1.f)), append(p.glass, seq((BD + 6) * 4, "F#5:3 B5:3 E6:2", 0.5f, 1.f)), append(p.glass, seq((BD + 10) * 4, "E5:3 B5:3 E6:2", 0.55f, 1.f)), append(p.glass, seq((BD + 14) * 4, "G5:3 D6:3 A6:2", 0.55f, 1.f));
  a.arp8(BD + 16, BD + 29.75, 0.35f, 1.f), a.intensity(BD + 4, BD + 16, 0.42f, false), a.intensity(BD + 16, BD + 29, 0.62f, false);

  // ------------------------------------------------------------------ second drop: a minor third higher, both feels at once
  a.dnb(D2, 24, 3);
  for (int i = 0; i < 12; i++) pat(tl, D2 + 2 * i, "8...........7..."), pat(tl, D2 + 2 * i + 1, "........7.......");
  for (int i = 0; i < 6; i++) pat(i % 2 ? crS : cr, D2 + 4 * i, i % 2 ? "8" : "9");
  for (double b : {D2 + 7, D2 + 15}) a.cut(sD, b, b + 1), pat(sD, b, "....9..6.6..9.89"), pat(tm, b, "..........7.7.8.");
  a.cutBeat(D2 + 23, D2 + 24);
  pat(kD, D2 + 23, "9.....8....."), pat(sD, D2 + 23, "....9....7.77.99"), pat(tm, D2 + 23, "........7.8.8.99");
  a.half(D2 + 24, 2, 1);  // half-time switch under the melodic peak
  for (int i = 0; i < 2; i++) pat(tl, D2 + 24 + 2 * i, "9...........9..."), pat(tl, D2 + 25 + 2 * i, "........9..5.6.7"), pat(tm, D2 + 25 + 2 * i, "....6.....6.7.8.");
  for (int i = 0; i < 4; i++) pat(rd, D2 + 24 + i, "8...7...8...7...");
  pat(cr, D2 + 24, "9"), pat(cr, D2 + 28, "9"), pat(crS, D2 + 26, "8");
  a.dnb(D2 + 28, 4, 3), a.cutAll(D2 + 31, D2 + 32);
  pat(kD, D2 + 31, "9.....8...8....."), pat(sD, D2 + 31, "....9....8.89999"), pat(hc, D2 + 31, "8.6.8.6.");
  a.wallWide(D2, D2 + 24), a.wall332(D2 + 24, D2 + 28), a.wallWide(D2 + 28, D2 + 32), a.choirFull(D2, D2 + 32, 0.95f);
  append(p.choirHi, seq(D2 * 4, kSoprano, 0.9f, 0.99f, 3)), append(p.legato, seq(D2 * 4, kSoprano, 0.9f, 1.f, 3));
  append(p.choirHi, window(seq((D2 + 16) * 4, kSoprano, 0.9f, 0.99f, 3), (D2 + 24) * 4, (D2 + 32) * 4)), append(p.legato, window(seq((D2 + 16) * 4, kSoprano, 0.9f, 1.f, 3), (D2 + 24) * 4, (D2 + 32) * 4));
  for (int i = 0; i < 12; i++) a.riff(D2 + 2 * i, i % 2 ? "R2" : "R1", true);
  a.bass332(D2 + 24), a.bass332(D2 + 26), a.riff(D2 + 28, "R1", true);
  a.bassLine("D2:1.4 -:.1 D2:.9 -:.1 D2:1.4 -:.1 D2:1.4 -:.1 D2:.9 -:.1 D2:1.4", D2 + 30);
  for (int i = 0; i < 3; i++) a.growlFill(D2 + 8 * i + 3);
  append(p.lead, seq(D2 * 4, kTheme, 0.95f, 0.97f, 3)), append(p.lead, seq((D2 + 16) * 4, kDescant, 0.92f, 0.92f));
  append(p.octv, seq(D2 * 4, kTheme, 0.85f, 0.97f, 3 - 12)), append(p.octv, seq((D2 + 16) * 4, kTheme, 1.f, 0.97f, 3 - 12));
  a.arp16(D2, D2 + 31, 0.85f), a.intensity(D2, D2 + 31, 1.f, true);

  // ------------------------------------------------------------------ flight C: dark and sparse, the motif as a bass riff, then back up to A
  a.half(FC, 4, 1);
  for (int i = 0; i < 4; i++) pat(tl, FC + 2 * i + 1, i % 2 ? "..........5.6.7." : "............5.6.");
  pat(cr, FC, "9"), a.cut(sH, FC + 7, FC + 8), pat(sH, FC + 7, "9..............."), pat(sD, FC + 7, "........6.6.7789");
  a.dnb(FC + 8, 16, 2);
  pat(cr, FC + 8, "8"), pat(crS, FC + 16, "8");
  for (int i = 0; i < 8; i++) pat(rd, FC + 16 + i, "8.5.7.5.8.5.7.5.");
  a.cut(sD, FC + 15, FC + 16), pat(sD, FC + 15, "....9..5.5..9.78"), pat(tm, FC + 15, "..........6.7.8.");
  a.dnb(FC + 24, 4, 2);
  for (int i = 0; i < 2; i++) pat(kD, FC + 28 + i, "8...8...8...8..."), pat(sD, FC + 28 + i, i ? "5.5.5.5.6.6.6.6." : "4...4...4.4.4.4."), pat(hc, FC + 28 + i, "6.8.6.8.6.8.6.8.");
  pat(kD, FC + 30, "8...8...8...8..."), pat(sD, FC + 30, "5555666666667777"), pat(kD, FC + 31, "8...8..."), pat(sD, FC + 31, "777788889...");
  pat(tm, FC + 31, "........7.8."), pat(crS, FC + 24, "7");
  a.pads(FC + 8, FEND, 0.85f), a.choirFull(FC + 24, FEND, 0.7f);
  for (int i = 0; i < 14; i++) {
    const std::string f = i % 2 ? "M2" : "M1";
    a.riff(FC + 2 * i, f, false);
    for (auto& e : a.figure(f)) {  // the growl takes over the answers once the full beat is back
      if (i >= 4 && i % 2 == 0 && e.s < 16) continue;
      float q = foldSub(a.stepPitch(FC + 2 * i, e)) + 12;
      p.growl.push_back({(FC + 2 * i) * 4 + e.s * 0.25, e.l * 0.25 * 0.92, q, e.v});
    }
  }
  a.bassLine("D2:3.9 -:.1 D2:3.9 -:.1 D2:1 D2:1 D2:1 D2:1 D2:.5 D2:.5 D2:.5 D2:.5 D2:.4", FC + 28, 0.9f, 0.95f);
  a.arp8(FC + 16, FC + 31.5, 0.6f, 1.f);
  append(p.soft, seq((FC + 16) * 4,
                     "G4:3 D5:3 A5:2 Bb5:5 A5:1 G5:2 "
                     "Bb4:3 F5:3 C6:2 D6:5 C6:1 Bb5:2 "
                     "G5:3 Bb5:3 D6:2 Eb6:5 D6:1 C6:2 "
                     "D6:4 G5:4 F#5:2 A5:2 D6:2 F#6:1.6",
                     0.85f));
  // a distant horn calls the motif over the bare groove
  append(p.octv, seq(FC * 4 + 8, "G3:3 D4:3 A4:2 Bb4:7 -:9 G3:3 D4:3 F4:2 A4:7", 0.8f, 0.98f));
  append(p.octv, seq((FC + 8) * 4 + 8, "Bb3:3 F4:3 G4:2 A4:7 -:1 C4:3 G4:3 A4:2 Bb4:7", 0.7f, 0.98f));
  append(p.glass, seq((FC + 8) * 4, "G5:3 D6:3 A5:2 Bb5:8", 0.7f, 1.f)), append(p.glass, seq((FC + 12) * 4, "F5:3 C6:3 G6:2 A6:8", 0.7f, 1.f));
  a.intensity(FC, FC + 31.5, 1.f, true);
  a.gritFromReese(DROP, BD), a.gritFromReese(D2, FEND + 4);

  // ------------------------------------------------------------------ effects
  for (auto h : std::vector<std::pair<double, std::pair<int, float>>>{{DROP, {10, 1.5f}}, {D2, {11, 1.6f}}, {FB, {0, 1.0f}}, {BD, {10, 1.1f}}, {FC, {1, 1.0f}}, {FA + 16, {1, 0.6f}}, {FB + 16, {2, 0.8f}}, {D2 + 16, {0, 0.9f}}, {D2 + 24, {11, 1.0f}}, {FC + 8, {2, 0.7f}}, {BD + 16, {0, 0.6f}}, {FC + 16, {1, 0.5f}}}) p.hits.push_back(h);
  p.subdrops.push_back([](const Ctx& c, St& o) { addSubDrop(c, o, DROP * 4, 160, 32.7f, 2.6f, 0.9f), addSubDrop(c, o, D2 * 4, 170, 38.9f, 2.6f, 1.0f), addSubDrop(c, o, BD * 4, 110, 32.7f, 3.4f, 0.7f), addSubDrop(c, o, (D2 + 24) * 4, 130, 38.9f, 2.0f, 0.6f); });
  a.rise(DROP + 8, 2, 0.35f, 1), a.rise(FA, 4, 0.6f, 2), a.rise(FA + 8, 2, 0.35f, 3), a.rise(FA + 16, 4, 0.6f, 4), a.rise(FA + 31.5, 7.5, 1.f, 5);
  a.rise(FB + 8, 2, 0.35f, 6), a.rise(FB + 16, 4, 0.6f, 7), a.rise(FB + 24, 2, 0.4f, 8), a.rise(BD + 16, 4, 0.3f, 9), a.rise(BD + 29.75, 13.75, 1.1f, 10);
  a.rise(D2 + 8, 2, 0.4f, 11), a.rise(D2 + 16, 4, 0.6f, 12), a.rise(D2 + 24, 4, 0.8f, 13), a.rise(FC, 2, 0.5f, 14), a.rise(FC + 8, 4, 0.6f, 15), a.rise(FC + 16, 2, 0.4f, 16), a.rise(FEND, 8, 1.f, 17);
  a.toneRise(BD + 22, BD + 29.75, 50, 12, 1.2f, 6, 18), a.toneRise(FA + 27, FA + 31.5, 47, 12, 0.8f, 4, 19), a.toneRise(FC + 27, FEND - 0.125, 50, 12, 0.9f, 4, 20);
  a.fall(DROP, 4, 0.8f, 1), a.fall(FB, 3, 0.6f, 3), a.fall(BD, 6, 0.9f, 4), a.fall(D2, 4, 0.9f, 5), a.fall(FC, 4, 0.7f, 6);
  for (auto x : std::vector<std::pair<double, float>>{{FA + 8, .35f}, {FA + 16, .5f}, {FB + 8, .4f}, {FB + 16, .5f}, {FB + 24, .4f}, {BD + 16, .4f}, {D2 + 8, .4f}, {D2 + 16, .5f}, {D2 + 24, .6f}, {FC, .5f}, {FC + 8, .5f}, {FC + 16, .4f}, {DROP + 8, .4f}}) a.suck(x.first, x.second);
  p.air.push_back([](const Ctx& c, St& o) { addTunedAir(c, o, 0, D2 * 4, {76, 83, 90}, 1.f, 81), addTunedAir(c, o, D2 * 4, FEND * 4 + 2, {79, 86, 93}, 1.f, 82), addTunedAir(c, o, FEND * 4 - 4, (FEND + 5) * 4, {76, 83, 90}, 1.f, 83); });
  for (double x : {DROP, DROP + 8}) p.braam.push_back({x * 4, 5.5, 36, 1.f}), p.braam.push_back({x * 4, 5.5, 43, 0.8f});
  for (double x : {D2, D2 + 8, D2 + 24}) p.braam.push_back({x * 4, 5.5, 39, 1.f}), p.braam.push_back({x * 4, 5.5, 46, 0.8f});
  p.braam.push_back({FC * 4, 5, 31, 1.f}), p.braam.push_back({(FC + 4) * 4, 5, 31, 0.9f});

  // ------------------------------------------------------------------ movement of the patches
  p.reeseCut = Curve({{0, 520}, {32, 1500}, {60, 2600}, {63.9, 900}, {64, 420}, {128, 1000}, {180, 2600}, {191, 3600}, {192, 1500}, {256, 2300}, {318, 3000}, {320, 260}, {384, 220}, {436, 2600}, {448, 1900}, {512, 2600}, {544, 3600}, {575, 3000}, {576, 700}, {640, 1300}, {688, 3200}, {703.9, 4200}, {704, 420}, {720, 565}}, true);
  p.subVol = Curve({{447, 0}, {448, 1.5f}, {575, 1.5f}, {576, 0}});
  p.reeseVol = Curve({{447, 0}, {448, 1.5f}, {575, 1.5f}, {576, 0}});
  p.sawCut = Curve({{0, 7500}, {32, 9000}, {60, 13000}, {192, 9000}, {256, 11000}, {318, 14000}, {438, 8000}, {448, 11000}, {512, 13000}, {575, 15000}}, true);
  p.padCut = Curve({{64, 520}, {124, 2000}, {128, 850}, {186, 5200}, {192, 900}, {320, 600}, {352, 800}, {384, 1300}, {416, 3000}, {438, 9000}, {608, 600}, {640, 1100}, {700, 7000}, {704, 520}, {720, 683}}, true);
  p.padVol = Curve({{318, 0}, {320, -7}, {352, -5}, {384, -3}, {416, 0}, {436, 3}, {448, 0}, {606, 2.5f}, {690, 2.5f}, {704, 0}});
  p.legatoVol = Curve({{0, -1}, {190, -1}, {192, -4}, {222, -3}, {224, -1}, {256, -1}, {384, -5}, {400, -3}, {438, 3}, {440, 0}, {448, 1}});
  p.vowel = Curve({{0, 2}, {320, 2}, {330, 0}, {384, 0.6f}, {430, 2}});
  p.choirVol = Curve({{319, 0}, {320, -9}, {352, -8}, {384, -5}, {416, -1}, {436, 2}, {448, 0}, {670, -3}, {704, 0}});
  p.arpOpen = Curve({{64, 0.6f}, {120, 1.6f}, {128, 1.1f}, {186, 3.2f}, {384, 0.5f}, {438, 4.f}, {640, 0.8f}, {700, 3.5f}, {704, 0.6f}, {720, 0.79f}}, true);
  p.arpFastOpen = Curve({{192, 1.4f}, {316, 3.f}, {448, 2.f}, {572, 3.6f}}, true);
  p.leadCut = Curve({{0, 8000}, {60, 11000}, {192, 9000}, {318, 12000}, {438, 9000}, {448, 11000}, {575, 13500}}, true);
  p.softCut = Curve({{128, 2200}, {186, 6500}, {384, 1800}, {438, 9000}, {640, 2400}, {700, 8000}}, true);
  p.softVol = Curve({{128, 4.5f}, {190, 4.5f}, {384, -1}, {400, 0}, {432, 3}, {439, 3}, {640, 2}, {704, 2}});
  p.airVol = Curve({{0, -3}, {318, -3}, {322, 6}, {384, 4}, {448, -3}});

  Song s = band(p);
  s.target = -9.6f, s.ceil = -2.6f;
  s.lufs0 = D2 * 4, s.lufs1 = (D2 + 32) * 4;
  s.stemVol[INTENS] = Curve(2.f);  // coming close to the rock has to be felt
  // The long arc in dB: drops on top, A steps back and grows, the breakdown opens a hole before the climb.
  s.master = Curve({{0, 0}, {63.9, 0}, {64, -3.2f}, {94, -2.6f}, {128, -2.0f}, {188, -0.8f}, {192, -0.3f}, {316, 0}, {320, -1.5f}, {330, -3.5f}, {352, -3.5f}, {384, -3}, {416, -2.2f}, {438, -1}, {447.9, -0.5f}, {448, 0.8f}, {575, 0.8f}, {576, -2.4f}, {608, -2.0f}, {640, -1.6f}, {700, -0.6f}, {703.9, -0.6f}, {704, -3.2f}, {734, -2.6f}});
  s.edits.push_back([](const Ctx& c, std::vector<St>& st) {
    for (auto& x : st) {
      tapeStop(x, c.at((FA + 31.5) * 4), long(1.75 * BEAT));
      stutter(x, c.at((FB + 15) * 4 + 3), {0.25, 0.25, 0.125, 0.125, 0.125, 0.0625, 0.0625});
      stutter(x, c.at((D2 + 31) * 4 + 3), {0.25, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625});
    }
    gateStems(c, st, FB * 4 - 0.34, FB * 4, -70, 12);  // closes before the tape has fully stopped
    gateStems(c, st, FA * 4 - 0.75, FA * 4, -22, 14);
    gateStems(c, st, BD * 4 - 1.25, BD * 4, -20, 60);
    gateStems(c, st, D2 * 4 - 1, D2 * 4, -34, 26);  // the held breath before the second drop
    gateStems(c, st, FEND * 4 - 0.75, FEND * 4, -22, 14);
    // bass, chords and air step aside under the fills
    for (double b : {FA + 8, FA + 16, FB + 8, FB + 24, D2 + 8, D2 + 24, FC + 8, FC + 16}) gateStems(c, st, b * 4 - 1, b * 4, -26, 12, 1, TONAL);
  });
  return s;
}
