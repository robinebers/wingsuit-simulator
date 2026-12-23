# Soundtrack: "Exit Point"

Original music, composed, synthesised, mixed and mastered entirely in code. No samples, no presets, no downloads, no
generative audio. 180 BPM, E minor, G minor and G major.

## The idea

180 BPM makes one second exactly three beats and one bar exactly 64 000 samples. So the countdown can *be* the motif:

> **E (3), B (2), F sharp (1)**, stacked fifths, one note per second. The jump resolves them to **G**.

The pitch class G does not occur anywhere in the title or the countdown, in no melody, chord or bass note. It arrives
with the jump, over C major where the ear expects E minor (B7 to C, a deceptive cadence). The same trick happens again
before the second drop: G, D, A resolve to B flat, which has not been heard until then.

| Where | What the motif does |
|---|---|
| Title | glass calls E B F sharp in the register of the countdown, answers an octave higher, and never resolves it, over an E pedal in open fifths |
| Countdown | one note per second over F#m7b5, Am(add9), B7, then a beat of near silence |
| Drop | the theme: resolution and fall, then the motif again, each climb resolving higher (G, G, B, C) |
| Flight A | in eighths as the arpeggio, and as the melody of the second half |
| Flight B | the theme at full speed, then a second hook in dotted quarters |
| Breakdown | the theme at half speed on felt piano over a falling bass: C B A G F E Eb D |
| Drop 2 | a minor third higher, in the end theme and descant at the same time |
| Flight C | as the bass riff G D A Bb, answered by a distant horn |
| Canopy, landed | in G major: G D A B, resolved to a major third |
| Crash | broken: E B F natural |

## Preview

One simulated flight, played by the real `music.ts` in Chrome (`preview.m4a`, in the git history: `git show 6fd4114:public/music/preview.m4a`).

| Time | Section | Key | LUFS |
|---|---|---|---|
| 0:00 | Title loop: glass, wind in gusts, choir, a heartbeat, far drums | E minor, open | -20.5 |
| 0:10 | Countdown: three hits, riser, silence at 0:12.7 | V of E minor | -15.7 |
| 0:13 | **Drop**: half-time, theme in the lead, choir, soprano descant from the first bar | C to B7 | -10.3 |
| 0:34 | **Flight A**: two-step at full speed, rolling reese over an E pedal, arpeggio opens up, melody from 0:56 | E minor | -13 to -10 |
| 1:03 | a cloud: the flight stems go dull until 1:10 | | |
| 1:16 | tape stop | | |
| 1:17 | **Flight B**: theme with strings, the hook from 1:38 | E minor | -10.1 |
| 2:00 | **Breakdown**: felt piano, choir; taiko and strings from 2:21; build from 2:32 | C falling to D | -19 to -10 |
| 2:39 | three hits one second apart, silence | V of G minor | |
| 2:42 | **Drop 2**: everything, descant over theme from 3:04, half-time at the melodic peak 3:14 | G minor | -9.8 |
| 3:25 | **Flight C**: half-time growl riff, horn calls, full beat from 3:36, build from 4:02 | G minor | -12 to -10 |
| 4:08 | C has handed over to A, the flight loops from here | E minor | |
| 4:09 | parachute leaves the pack: drums stop, everything closes down | | |
| 4:13 | **Canopy** loop: bloom, piano, soft beat | G major | -16 |
| 4:56 | **Landed**: C, D, G | G major | -17 |

## Runtime (`src/audio/music.ts`)

```ts
createMusic(ctx, out): Promise<Music>   // resolves when title, countdown and drop are ready
music.update(state)                     // every frame, before the events are cleared
music.dispose()
```

- **Jump:** the drop starts in the next block of audio after the `jump` event. Not quantised.
- **Countdown:** follows `state.phaseTime`, so it survives pauses and late events.
- **Canopy and landing** wait for the next beat.
- **Crash:** immediate. A dry hit, the running music slows to a stop within 0.95 s, then `crash.ogg` answers with the boom
  and the broken motif, one second after the hit.
- **Intensity stem:** closer than about 25 m to anything, or faster than about 60 m/s. In within 0.2 s, out in 1.5 s.
  A near miss pushes it for three seconds.
- **Clouds** low-pass the flight stems, slow motion and the opening parachute do so more. **Pause** ducks by 10 dB behind
  a 650 Hz low-pass. **Storm** lifts the atmosphere stem a little.
- **Memory:** compressed files stay loaded (18 MB). Decoded: the drop, the current and the next chunk (50 MB each) and
    the short cues (30 MB).
- **Peaks:** a curve at the very end is straight below -3.2 dBFS and bends into -2 dBFS above. It catches codec ripple and
  overlapping cues and adds no latency.

## Files in `public/music`

`music.json` is the manifest. All audio is Ogg Opus, 48 kHz stereo. Ogg because Chrome reproduces it to the sample; the
same stream in WebM comes out 24 samples short and in MP4 312 samples late (measured).

- `flight/<stem>_<00..10>.ogg`: drums, bass, harmony, lead, atmos, intensity in chunks of 16 bars (21.33 s), each with
  0.1 s of the neighbouring music at both ends. The runtime puts the six stems of a chunk into one twelve-channel buffer,
  so they start with one call and cannot drift apart. Chunk 10 is four bars longer: it already plays the start of A with
  the tails of C, then the flight continues in chunk 1 at bar 4.
- `title.ogg`, `canopy.ogg`: 32 bar loops with half a beat of real audio around the loop points. They are rendered from a
  periodic signal (voice tails folded back, effects run over two passes), so the music needs no crossfade at the seam.
  The runtime only blends the last 10 ms, because the codec noise differs on both sides.
- `countdown.ogg`, `bloom.ogg` (over the start of the canopy loop), `landed.ogg`, `crash.ogg`.

The six stems add up exactly to the mastered mix: after the stem buses the master only uses gains and linear filters that
are computed on the sum and applied to every stem.

## Checked

Measured on the renderer's files and on what `music.ts` plays in Chrome (`tools/music/test/run.mjs`).

| | |
|---|---|
| Loudness, integrated | drop -10.3, A -11.2, B -10.1, breakdown -13.8, drop 2 -9.8, C -10.9 LUFS with the intensity stem, 0.5 to 0.8 LU less without. FFmpeg's ebur128 agrees within 0.1 |
| True peak as played, after Opus and mixing | -1.1 dBTP or lower in every scenario |
| Kick and snare against the 60 ms before them | +4.0 to +5.8 dB and +3.6 to +5.1 dB in the beat sections, limiter at most 3 dB |
| Kick against bass, 40 to 130 Hz | kick leads by 17 to 20 dB at the hit, bass takes over afterwards |
| Mono sum | -0.5 LU, correlation below 120 Hz 1.00 |
| Lead audible against the rest | 94 to 96 % of all frames in the drops and in B |
| Jump to first sample | 0.04 ms typical, 5.4 ms worst with a busy main thread |
| Decoded files | exact in length and position |
| Loop seams as played | the waveform is as smooth there as in the second around them |
| Single tones | none carries more than -12 dB of the title's loudness, so no whistle on headphones |
| Score | no note outside its chord's scale, no parallel fifths or octaves between bass and top voice, no G before the jump |

Nobody has listened to it yet. Everything above is measured, not heard.

## Making it (`tools/music`)

```sh
tools/music/build.sh /tmp/music                       # clang++, about 5 s
/tmp/music <wav-dir>                                  # everything, faster than real time on 3 threads
/tmp/music <wav-dir> flight --bars 112 128 --level    # one excerpt, about 3 s
node tools/music/encode.mjs <wav-dir> public/music
```

| File | Content |
|---|---|
| `dsp.hpp`, `fx.hpp` | oscillators, filters, FFT convolution, oversampling; saturation, dynamics, delays, reverbs, limiter, metering |
| `inst.hpp`, `kit.hpp` | drum models, reese and FM basses, supersaws, lead, choir, strings, piano, glass, risers, impacts |
| `score.hpp` | motif, theme, hook, descants, chords, layout |
| `band.hpp` | patches and mix |
| `flight.hpp`, `scenes.hpp` | the arrangements |
| `mix.hpp`, `main.cpp` | mixer, sidechain, music bus, master; command line |
| `score_check.py` | every note against its chord, voice leading, repetition, the withheld G |
| `analyze.py` | loudness, true peak, balance, masking, punch, stereo, plots |
| `test/run.mjs` | drives `music.ts` in Chrome: simulated flights to WAV, live jump latency, decode accuracy |
