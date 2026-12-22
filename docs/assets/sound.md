# Sound

Everything you hear except the music is computed. There is not one recording in it: no samples, no downloads. The wind,
the suit, the water and the rain are synthesised live on the audio thread, bells and cracks are painted once at start-up
in a worker, and every clap of thunder is painted for its own flash.

## Use

```ts
const audio = createAudio();                    // paints the one-shots in a worker right away, no sound yet
window.addEventListener('keydown', () => audio.init(), { once: true });
audio.update(state);                            // every frame, after the sim, before events are cleared
audio.setMuted(true);                           // on top of state.muted
audio.setListenerWorld({ falls, surfaceAt, groundAt });
```

`update` never throws. `init` may be called again at any time. Without `setListenerWorld` the engine loads
`world/hydro.json` itself and uses built-in places for rivers, bells, cattle and cableways (`places.ts`).

Worth passing in when the shell has it:

- `surfaceAt(x, z)`: surface class. Decides between grass, snow, rock and gravel for steps and landing, meadow or forest for rain.
- `groundAt(x, z)`: elevation. Tells where a lightning channel ends. Without it the ground is guessed 1,300 m below the cloud.

## How it is built

| File | Does |
|---|---|
| `index.ts` | life cycle and the public API |
| `sense.ts` | game state to what ears, lungs, heart and fear of the pilot report: 60 numbers per frame |
| `scene.ts`, `places.ts` | falls, river, cattle, bells, birds, ice, cable car at their real places |
| `cues.ts` | what happens on every game event. A cinematic camera far away hears it late, dull and from over there |
| `graph.ts` | all audio nodes: buses, HRTF spots, rooms, one-shots, thunder |
| `params.ts` | the control block and messages that both threads share |
| `dsp/processor.ts` | the audio thread: sources, long reverb, master |
| `dsp/*.ts` | one file per kind of sound, plain TypeScript, nothing allocated while running |
| `bank/*.ts` | painters for one-shots, rooms and thunder |

`music.ts` belongs to the music. It gets the music bus and is optional.

## Physics behind the layers

- **Wind** (`dsp/wind.ts`). Level follows the 5.5th power of speed. The spectrum is a turbulent wall-pressure spectrum (Goody's
  form) for three eddy sizes: wake of helmet and shoulders (22 cm), collar gap (9 cm), skin of the shell (18 mm), so everything
  slides up with speed. Each ear has its own noise. A cascade of random signals from 0.2 to 140 Hz makes gusts modulate buffets
  and buffets modulate grain; without it this would be a hissing radio. Ears in quiet hear more: coming from the summit the roar is
  up to 9 dB louder and settles within half a minute, and acceleration adds up to 9 dB more. That makes the exit frightening and
  five minutes bearable.
- **Cloth** (`dsp/fabric.ts`). A free edge flutters at about 0.2 × speed / length. Every beat ends in a snap. Taut cloth buzzes,
  slack cloth flogs: before the suit is full, in a stall, and while the parachute opens.
- **Proximity** (`dsp/near.ts`). Below 40 m: shear roar from the side of the wall, three reflections of the pilot's own noise whose
  delay is the distance, and ledges or treetops that stream past with Doppler, denser the closer you are.
- **Weather** (`dsp/weather.ts`, `bank/thunder.ts`). Rain is what it is: random impacts into the resonances of shell, cloth or
  parachute. Their number grows with airspeed, so taps turn into a hard hiss by themselves. Snow ticks, sleet rattles.
  Thunder sums the shock waves of some 10,000 points along a crooked channel with branches and restrikes (after Few, Ribner and Roy).
  Distance decides whether that is a tearing crack or a long roll. It is stored as pressure plus two directions, so it stays in its
  place in the sky while you turn your head.
- **Places**. HRTF panners, treble lost with distance, and much more of it in fog and falling snow.
- **Rooms**. Painted from geometry: the valley with walls 0.6 and 1.5 s away, the summit with a few blurred returns, rock at arm's
  length. The two long ones run in our own partitioned FFT convolver at 16 kHz (`dsp/space.ts`): 0.6 % of a core for both, where
  one native ConvolverNode with five seconds of response takes 4.2 %.
- **Desk** (`dsp/master.ts`). A wall ducks the wind instead of piling up on it, hits duck everything, the kick of the music takes the
  bottom out of the wind. Then glue, a guard against harsh build-up at 3.3 kHz, a loudness governor that leans in above
  -13.5 LUFS, and a limiter that looks 4 ms ahead and between samples.

Bus levels live in one table, `FADERS` in `dsp/master.ts`. The music is mastered at -9 LUFS and sits at -7.5 dB there.

## Tests

```sh
node tools/sfx/render.mjs all                 # every scripted flight: WAV per bus, spectrograms, loudness, limits
node tools/sfx/render.mjs wall rain --cost    # processor time, percent of one core
node tools/sfx/render.mjs --bench             # processor time of every layer on its own
node tools/sfx/render.mjs --eval tools/tests/audio/robust.js   # broken numbers, pause, mute, reset, frozen game
node tools/tests/audio/record.mjs flight.json # flies the real sim headless and records its state (--weather storm)
node tools/sfx/render.mjs --flight flight.json
```

The exit code is 1 when a flight breaks a limit (peaks, loudness, offset, harshness, broken samples; `LIMITS` in
`tools/sfx/analyze.py`). `analyze.py <dir> wall@11.4` zooms into two seconds. For ears: `pnpm dev` and open `/tools/sfx/`.

## Sources

Made by our own code: every sound, all impulse responses. Read from data: places and flows of waterfalls from
`public/world/hydro.json`. Built-in coordinates of rivers, churches and cableways: © OpenStreetMap contributors, ODbL 1.0.
Heights and open meadows: Federal Office of Topography swisstopo.
