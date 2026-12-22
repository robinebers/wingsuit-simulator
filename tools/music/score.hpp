// score.hpp: small notation helpers and the harmonic and melodic material of "Exit Point".
//
// The motif is three rising notes in stacked fifths, one per second: E, B, F sharp = "3, 2, 1".
// It hangs unresolved through the title and the countdown. The jump resolves it to G, a pitch class that the
// title and countdown never play. Every section after that is built from the same four notes.
#pragma once
#include "mix.hpp"

// ---------------------------------------------------------------- notation
inline float pitch(const std::string& s) {
  static const int base[7] = {9, 11, 0, 2, 4, 5, 7};  // A B C D E F G
  int p = base[s[0] - 'A'];
  size_t i = 1;
  while (i < s.size() && (s[i] == '#' || s[i] == 'b')) p += s[i++] == '#' ? 1 : -1;
  return float(p + 12 * (std::atoi(s.c_str() + i) + 1));
}
// "E4:3 B4:3 F#5:2@.8 -:1" pitch:beats[@velocity], - is a rest. gate scales the sounding length.
inline Notes seq(double beat, const std::string& txt, float vel = 0.85f, float gate = 0.97f, float trans = 0) {
  Notes n;
  size_t i = 0;
  while (i < txt.size()) {
    while (i < txt.size() && txt[i] == ' ') i++;
    size_t j = i;
    while (j < txt.size() && txt[j] != ' ') j++;
    if (j == i) break;
    std::string t = txt.substr(i, j - i);
    size_t c = t.find(':'), a = t.find('@');
    double d = std::atof(t.c_str() + c + 1);
    float v = a == std::string::npos ? vel : float(std::atof(t.c_str() + a + 1));
    if (t[0] != '-') n.push_back({beat, d * gate, pitch(t.substr(0, c)) + trans, v});
    beat += d;
    i = j;
  }
  return n;
}
inline std::vector<float> chordNotes(const std::string& txt, float trans = 0) {
  std::vector<float> v;
  size_t i = 0;
  while (i < txt.size()) {
    size_t j = txt.find(' ', i);
    if (j == std::string::npos) j = txt.size();
    if (j > i) v.push_back(pitch(txt.substr(i, j - i)) + trans);
    i = j + 1;
  }
  return v;
}
inline void append(Notes& a, const Notes& b) { a.insert(a.end(), b.begin(), b.end()); }
inline Notes window(const Notes& n, double b0, double b1) {
  Notes o;
  for (auto& x : n)
    if (x.t >= b0 - 1e-6 && x.t < b1 - 1e-6) o.push_back(x);
  return o;
}
inline Notes shift(Notes n, double beats, float semis = 0, float vel = 1) {
  for (auto& x : n) x.t += beats, x.p += semis, x.v *= vel;
  return n;
}
// One digit per step, 1..9 is velocity, anything else is a rest.
using Trigs = std::vector<Trig>;
inline void pat(Trigs& out, double bar, const std::string& s, double step = 0.25, float scale = 1.f) {
  for (size_t i = 0; i < s.size(); i++)
    if (s[i] >= '1' && s[i] <= '9') out.push_back({bar * 4 + i * step, scale * (s[i] - '0') / 9.f});
}

struct Chord {
  double bar, len;
  std::string name, bass, pad;
};
using Chords = std::vector<Chord>;
inline Chords moved(const Chords& c, double bars, float semis = 0, const std::vector<std::string>& names = {}, const std::vector<std::string>& bass = {}) {
  static const char* N[12] = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
  Chords o;
  for (size_t i = 0; i < c.size(); i++) {
    Chord k = c[i];
    k.bar += bars;
    if (semis != 0) {
      std::string p;
      for (float m : chordNotes(k.pad, semis)) p += std::string(p.empty() ? "" : " ") + N[int(m) % 12] + std::to_string(int(m) / 12 - 1);
      k.pad = p;
      float b = pitch(k.bass) + semis;
      k.bass = std::string(N[int(b) % 12]) + std::to_string(int(b) / 12 - 1);
    }
    if (i < names.size()) k.name = names[i];
    if (i < bass.size()) k.bass = bass[i];
    o.push_back(k);
  }
  return o;
}
inline const Chord& chordAt(const Chords& c, double bar) {
  for (auto& k : c)
    if (bar >= k.bar - 1e-6 && bar < k.bar + k.len - 1e-6) return k;
  return c.back();
}
inline bool minorChord(const std::string& n) {
  size_t i = 1 + (n.size() > 1 && (n[1] == '#' || n[1] == 'b'));
  return n.compare(i, 1, "m") == 0 && n.compare(i, 3, "maj") != 0;
}
inline int chordRoot(const std::string& n) {
  size_t i = 1 + (n.size() > 1 && (n[1] == '#' || n[1] == 'b'));
  return int(pitch(n.substr(0, i) + "4")) % 12;
}

// ---------------------------------------------------------------- the theme, sixteen bars
// Resolution and fall (3-1-2-2) alternate with the rising motif (3-3-2). Each climb resolves higher: G, G, B, C.
inline const char* kTheme =
    "G5:3 F#5:1 D5:2 E5:2 "   // C     the G that the countdown withheld
    "E4:3 B4:3 F#5:2 "        // D     motif
    "G5:3 F#5:1 E5:2 D5:2 "   // Em
    "G4:3 D5:3 A5:2 "         // G/B   motif, major form
    "B5:3 A5:1 G5:2 E5:2 "    // C
    "A4:3 E5:3 B5:2 "         // D     motif on A
    "C6:3 B5:1 A5:2 G5:2 "    // Am9
    "F#5:3 E5:1 D#5:2 F#5:2"; // B7sus4 - B7
// The top line moves in tenths with the bass, then holds B as a common tone; inner voices move by step.
inline const Chords& themeChords() {
  static const Chords c = {
      {0, 2, "Cmaj9", "C2", "C3 G3 B3 D4 E4"},      {2, 2, "Dadd9", "D2", "D3 A3 D4 E4 F#4"},
      {4, 2, "Em7", "E1", "E3 G3 B3 D4 G4"},        {6, 2, "G/B", "B1", "D3 G3 D4 G4 B4"},
      {8, 2, "Cmaj9", "C2", "C3 G3 D4 E4 B4"},      {10, 2, "Dadd9", "D2", "D3 A3 E4 F#4 A4"},
      {12, 2, "Am9", "A1", "A3 C4 E4 G4 B4"},       {14, 1, "B7sus4", "B1", "F#3 B3 E4 F#4 A4"},
      {15, 1, "B7", "B1", "F#3 B3 D#4 F#4 A4"},
  };
  return c;
}
// Names and a deeper bass line for the theme a minor third higher.
inline const std::vector<std::string> kThemeGmNames = {"Ebmaj9", "Fadd9", "Gm7", "Bb/D", "Ebmaj9", "Fadd9", "Cm9", "D7sus4", "D7"};
inline const std::vector<std::string> kThemeGmBass = {"Eb1", "F1", "G1", "D2", "Eb2", "F1", "C2", "D2", "D2"};

// Soprano descant above the theme: long notes in thirds, fourths and sixths with it, closing on a 4-3 suspension.
inline const char* kSoprano = "B5:8 A5:8 B5:8 D6:8 E6:4 D6:4 D6:8 E6:8 E6:4 D#6:4";

// Second hook, dotted quarters: the motif rhythm twice as fast.
inline const char* kHook =
    "B5:1.5 G5:1.5 F#5:1 E5:1.5 F#5:1.5 D5:1 "   // Em
    "E5:1.5 G5:1.5 F#5:1 D5:1.5 E5:1.5 G5:1 "    // C
    "B5:1.5 A5:1.5 G5:1 D5:1.5 G5:1.5 A5:1 "     // G
    "A5:1.5 F#5:1.5 E5:1 D5:1.5 E5:1.5 F#5:1 "   // D/F#
    "B5:1.5 G5:1.5 F#5:1 E5:1.5 F#5:1.5 B5:1 "   // Em
    "D6:1.5 C6:1.5 B5:1 G5:1.5 B5:1.5 D6:1 "     // C
    "E6:1.5 D6:1.5 C6:1 B5:1.5 A5:1.5 G5:1 "     // Am9
    "A5:1.5 F#5:1.5 E5:1 D#5:1.5 F#5:1.5 B5:1";  // B7sus4 - B7
inline const Chords& hookChords() {
  static const Chords c = {
      {0, 2, "Em7", "E1", "E3 B3 D4 G4 B4"},     {2, 2, "Cadd9", "C2", "E3 G3 D4 G4 C5"},
      {4, 2, "G", "G1", "D3 B3 D4 G4 D5"},       {6, 2, "D/F#", "F#1", "D3 A3 D4 F#4 D5"},
      {8, 2, "Em7", "E1", "E3 B3 D4 G4 B4"},     {10, 2, "Cadd9", "C2", "E3 G3 D4 G4 C5"},
      {12, 2, "Am9", "A1", "E3 A3 C4 G4 B4"},    {14, 1, "B7sus4", "B1", "F#3 A3 E4 F#4 B4"},
      {15, 1, "B7", "B1", "F#3 A3 D#4 F#4 B4"},
  };
  return c;
}
// Descant in G minor that fits on top of the theme, so the last chorus can play both at once.
inline const char* kDescant =
    "D6:1.5 Bb5:1.5 A5:1 Bb5:1.5 D6:1.5 Eb6:1 "    // Eb
    "F6:1.5 C6:1.5 A5:1 G5:1.5 A5:1.5 C6:1 "       // F
    "D6:1.5 Bb5:1.5 A5:1 Bb5:1.5 D6:1.5 C6:1 "     // Gm
    "D6:1.5 C6:1.5 Bb5:1 F5:1.5 Bb5:1.5 C6:1 "     // Bb/D
    "F6:1.5 D6:1.5 Eb6:1 D6:1.5 Eb6:1.5 D6:1 "     // Eb
    "F6:1.5 C6:1.5 A5:1 C6:1.5 D6:1.5 F6:1 "       // F
    "G6:1.5 Eb6:1.5 F6:1 Eb6:1.5 G6:1.5 D6:1 "     // Cm9
    "D6:1.5 C6:1.5 Bb5:1 A5:1.5 D6:1.5 F#6:1";     // D7sus4 - D7

// ---------------------------------------------------------------- flight layout in bars
constexpr double DROP = 0, FA = 16, FB = 48, BD = 80, D2 = 112, FC = 144, FEND = 176;

inline Chords flightChords() {
  Chords c = themeChords();
  auto add = [&](const Chords& x) { c.insert(c.end(), x.begin(), x.end()); };
  add({
      {FA + 0, 4, "Em9", "E1", "E3 B3 D4 F#4 B4"},     {FA + 4, 4, "Cadd9/E", "E1", "E3 G3 C4 D4 G4"},
      {FA + 8, 4, "Am9", "A1", "E3 A3 C4 E4 B4"},      {FA + 12, 2, "Cadd9", "C2", "E3 G3 C4 D4 G4"},
      {FA + 14, 2, "D", "D2", "F#3 A3 D4 F#4"},        {FA + 16, 2, "Em9", "E1", "E3 B3 D4 F#4 B4"},
      {FA + 18, 2, "Em7", "E1", "E3 B3 D4 G4 B4"},
      {FA + 20, 4, "Gadd9/B", "B1", "D3 G3 B3 D4 A4"}, {FA + 24, 4, "Cmaj9", "C2", "E3 G3 B3 D4 G4"},
      {FA + 28, 2, "Dadd9", "D2", "D3 A3 D4 E4 F#4"},  {FA + 30, 2, "B7", "B1", "D#3 A3 B3 F#4 A4"},
  });
  add(moved(themeChords(), FB));
  add(moved(hookChords(), FB + 16));
  add({  // the bass falls C B A G F E Eb D, then climbs A C D into the second drop
      {BD + 0, 4, "Cmaj9", "C2", "E3 G3 B3 D4"},        {BD + 4, 4, "Bm11", "B1", "D3 F#3 A3 D4 E4"},
      {BD + 8, 4, "Am9", "A1", "C3 E3 G3 B3 E4"},       {BD + 12, 4, "G6/9", "G1", "B2 D3 A3 D4 E4"},
      {BD + 16, 4, "Fmaj7#11", "F1", "C3 A3 B3 E4 G4"}, {BD + 20, 4, "Fmaj7#11", "F1", "C4 E4 A4 B4"},
      {BD + 24, 2, "C/E", "E1", "G3 C4 E4 G4 C5"},      {BD + 26, 2, "Cm/Eb", "Eb1", "G3 C4 Eb4 G4 C5"},
      {BD + 28, 1.75, "D7sus4", "D2", "A3 C4 D4 G4 C5"}, {BD + 29.75, 0.75, "Am7b5", "A1", "A3 C4 Eb4 G4"},
      {BD + 30.5, 0.75, "Cm(add9)", "C2", "G3 C4 Eb4 G4 D5"}, {BD + 31.25, 0.75, "D7", "D2", "A3 C4 F#4 A4 D5"},
  });
  add(moved(themeChords(), D2, 3, kThemeGmNames, kThemeGmBass));
  add(moved(themeChords(), D2 + 16, 3, kThemeGmNames, kThemeGmBass));
  add({
      {FC + 0, 8, "Gm9", "G1", "G3 Bb3 D4 F4 A4"},       {FC + 8, 4, "Ebmaj7", "Eb1", "G3 Bb3 D4 G4"},
      {FC + 12, 4, "Fadd9", "F1", "F3 A3 C4 G4"},        {FC + 16, 4, "Gm9", "G1", "G3 Bb3 D4 F4 A4"},
      {FC + 20, 4, "Bbadd9/D", "D2", "F3 Bb3 D4 F4 C5"}, {FC + 24, 2, "Ebmaj7", "Eb2", "G3 Bb3 D4 G4 D5"},
      {FC + 26, 2, "Cm9", "C2", "G3 Bb3 Eb4 G4 D5"},     {FC + 28, 2, "Dsus4", "D2", "G3 A3 D4 G4 D5"},
      {FC + 30, 2, "D", "D2", "F#3 A3 D4 F#4 D5"},       {FEND, 4, "Em9", "E1", "E3 B3 D4 F#4 B4"},
  });
  return c;
}

// ---------------------------------------------------------------- pitch helpers
// Moves along the natural minor scale of the tonic (4 = E minor, 7 = G minor).
inline float degree(float root, int steps, int tonic) {
  static const int sc[7] = {0, 2, 3, 5, 7, 8, 10};
  if (steps == 0) return root;
  int rel = ((int(root) - tonic) % 12 + 12) % 12, i = 0;
  while (i < 7 && sc[i] < rel) i++;
  bool exact = i < 7 && sc[i] == rel;
  int base = int(root) - rel, k = i + steps + (exact ? 0 : (steps > 0 ? -1 : 0)), o = 0;
  while (k < 0) k += 7, o -= 12;
  while (k > 6) k -= 7, o += 12;
  return float(base + o + sc[k]);
}
inline float foldSub(float p) {
  while (p > 40.5f) p -= 12;
  while (p < 26.5f) p += 12;
  return p;
}
// Keeps bass figures inside the chord: raised thirds on dominants, no fourths or flat ninths on inversions.
inline float fitBass(float q, const Chord& c) {
  int pc = ((int(q) % 12) + 12) % 12, root = chordRoot(c.name), third = (root + (minorChord(c.name) ? 3 : 4)) % 12;
  std::vector<int> ok = {root, (root + 7) % 12, (root + 2) % 12, int(pitch(c.bass)) % 12};
  if (c.name.find("sus") == std::string::npos) ok.push_back(third);
  if (minorChord(c.name) || c.name.find("7") != std::string::npos)
    if (c.name.find("maj") == std::string::npos) ok.push_back((root + 10) % 12);
  for (float m : chordNotes(c.pad)) ok.push_back(int(m) % 12);
  for (int d : {0, 1, -1, 2, -2})
    if (std::find(ok.begin(), ok.end(), ((pc + d) % 12 + 12) % 12) != ok.end()) return q + d;
  return q;
}
// Three stacked fifths and their resolution, chosen so that they sit inside the chord.
inline std::array<float, 4> motifFor(const Chord& c, int tonic) {
  const std::string& n = c.name;
  const bool em = tonic == 4, mi = minorChord(n);
  auto q = [](const char* a, const char* b, const char* c, const char* d) { return std::array<float, 4>{pitch(a), pitch(b), pitch(c), pitch(d)}; };
  switch (chordRoot(n)) {
    case 0: return mi ? q("C4", "G4", "D5", "Eb5") : q("E4", "B4", "F#5", "G5");
    case 2: return em ? q("D4", "A4", "E5", "F#5") : (n == "D7" || n == "D" ? q("D4", "A4", "F#5", "A5") : q("D4", "A4", "G5", "A5"));
    case 3: return q("Eb4", "Bb4", "F5", "G5");
    case 5: return em ? q("A4", "E5", "B5", "C6") : q("F4", "C5", "G5", "A5");
    case 7: return em ? q("G4", "D5", "A5", "B5") : q("G4", "D5", "A5", "Bb5");
    case 9: return n == "Am7b5" ? q("A4", "C5", "G5", "Eb5") : q("E4", "B4", "F#5", "G5");
    case 10: return q("Bb3", "F4", "C5", "D5");
    case 11: return n.rfind("B7", 0) == 0 ? (n == "B7" ? q("B4", "F#5", "A5", "D#5") : q("B4", "F#5", "A5", "E5")) : q("E4", "B4", "F#5", "D5");
  }
  return q("E4", "B4", "F#5", "G5");
}
