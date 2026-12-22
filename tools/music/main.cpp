// "Exit Point": renders the soundtrack to 32-bit float WAV files.
//   music <out-dir> [flight title countdown bloom canopy landed crash] [--bars a b] [--solo x,y] [--mute x,y] [--dry] [--threads n]
#include "flight.hpp"
#include "scenes.hpp"

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  size_t i = 0;
  while (i <= s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    if (j > i) v.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return v;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: music <out-dir> [songs] [--bars a b] [--solo a,b] [--mute a,b] [--dry] [--threads n]\n");
    return 1;
  }
  std::string out = argv[1];
  std::vector<std::string> want;
  Options opt;
  std::string tag;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--bars" && i + 2 < argc)
      opt.from = std::atof(argv[++i]) * 4, opt.to = std::atof(argv[++i]) * 4;
    else if (a == "--solo" && i + 1 < argc)
      opt.solo = split(argv[++i]);
    else if (a == "--mute" && i + 1 < argc)
      opt.mute = split(argv[++i]);
    else if (a == "--threads" && i + 1 < argc)
      opt.threads = std::atoi(argv[++i]);
    else if (a == "--tag" && i + 1 < argc)
      tag = std::string("_") + argv[++i];
    else if (a == "--level")
      opt.level = true;
    else if (a == "--dry")
      opt.dry = true;
    else
      want.push_back(a);
  }
  if (want.empty()) want = {"flight", "title", "countdown", "bloom", "canopy", "landed", "crash"};
  double t0 = now();
  sawWave(), sawWave4(), squareWave(), glottalWave(), Halls::get(), Kit::get();
  std::printf("kit and halls ready in %.1f s\n", now() - t0);
  for (auto& w : want) {
    if (w == "kit") {  // every one-shot on its own, for inspection
      const Kit& k = Kit::get();
      const std::vector<std::pair<const char*, const std::vector<St>*>> all = {{"kick", &k.kick}, {"kickBig", &k.kickBig}, {"kickSoft", &k.kickSoft}, {"snare", &k.snare}, {"snareBig", &k.snareBig}, {"ghost", &k.ghost}, {"hat", &k.hat}, {"hatOpen", &k.hatOpen}, {"ride", &k.ride}, {"crash", &k.crash}, {"shaker", &k.shaker}, {"taikoLow", &k.taikoLow}, {"taikoMid", &k.taikoMid}, {"taikoHigh", &k.taikoHigh}, {"tomHi", &k.tomHi}, {"bkKick", &k.bkKick}, {"bkSnare", &k.bkSnare}, {"impact", &k.impact}, {"impactBig", &k.impactBig}, {"clap", &k.clap}, {"rim", &k.rim}};
      for (auto& x : all) writeWav(out + "/kit_" + x.first + ".wav", (*x.second)[0]);
      const char* rn[] = {"room", "plate", "hall", "alps"};
      for (int i = 0; i < NREV; i++) writeWav(out + "/ir_" + rn[i] + ".wav", Halls::get().ir[i]);
      continue;
    }
    GainCache gc;
    gc.load(out + "/gains_" + w + ".txt");
    FILE* sc = std::fopen((out + "/score_" + w + tag + ".csv").c_str(), "w");
    std::fprintf(sc, "song,track,beat,dur,pitch,vel\n");
    FILE* cc = std::fopen((out + "/chords_" + w + tag + ".csv").c_str(), "w");
    std::fprintf(cc, "song;beat;dur;name;bass;pad\n");
    auto chords = [&](const char* n, const Chords& c) {
      for (auto& k : c) std::fprintf(cc, "%s;%.4f;%.4f;%s;%s;%s\n", n, k.bar * 4, k.len * 4, k.name.c_str(), k.bass.c_str(), k.pad.c_str());
    };
    Song s;
    if (w == "flight") s = flightSong(), chords("flight", flightChords());
    else if (w == "bloom") s = bloomSong();
    else if (w == "title") s = titleSong(), chords("title", titleChords());
    else if (w == "countdown") s = countdownSong(), chords("countdown", countChords());
    else if (w == "canopy") s = canopySong(), chords("canopy", canopyChords());
    else if (w == "landed") s = landedSong();
    else if (w == "crash") s = crashSong();
    else {
      std::fprintf(stderr, "unknown song %s\n", w.c_str());
      return 1;
    }
    for (auto& x : s.score) std::fprintf(sc, "%s,%s,%.4f,%.4f,%.2f,%.3f\n", s.name.c_str(), x.track.c_str(), x.n.t, x.n.d, x.n.p, x.n.v);
    FILE* hc = std::fopen((out + "/hits_" + w + tag + ".csv").c_str(), "w");
    std::fprintf(hc, "kind,beat,vel\n");
    for (auto& x : s.kicks) std::fprintf(hc, "kick,%.4f,%.3f\n", x.beat, x.vel);
    for (auto& x : s.snares) std::fprintf(hc, "snare,%.4f,%.3f\n", x.beat, x.vel);
    std::fclose(hc);
    Rendered r = renderSong(s, gc, opt);
    if (w == "flight") {  // limiter gain, one value per 48 samples
      Buf g;
      for (size_t i = 0; i + 48 <= r.limiter.size(); i += 48) g.push_back(*std::min_element(r.limiter.begin() + i, r.limiter.begin() + i + 48));
      FILE* f = std::fopen((out + "/limiter" + tag + ".f32").c_str(), "wb");
      std::fwrite(g.data(), 4, g.size(), f), std::fclose(f);
    }
    if (s.loop && opt.from < 0) {  // second pass of the loop with real audio on both sides
      long N = std::lround(s.beats * BEAT), pre = BEAT / 2, post = BEAT / 2;
      writeWav(out + "/" + w + tag + ".wav", r.mix, N - pre, 2 * N + post);
    } else {
      if (w != "flight") fadeEdges(r.mix.L, 0, ms(400)), fadeEdges(r.mix.R, 0, ms(400));  // cues end in true silence
      writeWav(out + "/" + w + tag + ".wav", r.mix);
      if (w == "flight")
        for (int i = 0; i < NSTEM; i++) writeWav(out + "/flight_" + stemName(i) + tag + ".wav", r.stems[i]);
    }
    if (opt.from < 0 && opt.solo.empty() && opt.mute.empty()) gc.save();
    std::fclose(sc), std::fclose(cc);
  }
  std::printf("total %.1f s\n", now() - t0);
}
