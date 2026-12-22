# Interface

One typeface, two lines, two numbers. No panels, icons, gradients or logos. When in doubt, it is not there.

## The idea

Type behaves like an instrument. Every property of a letter stands for one physical thing, on every screen:

| Property | Means | Where |
|---|---|---|
| Position | height | The bottom line is the ground. Speed stands on it, the height number floats above it and touches down with the pilot |
| Width | direction | Horizontal quantities (speed, distance) are set wide, vertical ones (height, drop, countdown) tall. Two numbers are told apart by shape, so they need no labels |
| Weight | force | Speed gains weight from 430 at 40 km/h to 700 at 250 km/h. The countdown gets heavier from 3 to 1. "Landed" is heavy, "You died" is light |

One number lives through the whole game: while loading it climbs the real mountain, on the title screen it is the exit height, in
flight it is the height above ground, after a landing it is the vertical drop.

## Screens

- **Loading**: black. The terrain from the valley to the exit as one line at true scale, the number climbs along it.
- **Title**: place, exit height, "Press Space to jump", the two other exits, the weather, the three controls one needs, the data credit.
  Who presses Space before the trees and houses are there reads "Loading the valley" until the countdown starts.
- **Countdown**: 3, 2, 1 from the top line to the ground line, on the side where the pilot is not. Cuts, no fades.
- **Flight and parachute**: speed and height. "Press Space to open the parachute" appears until the player has done it once.
- **Landed** (1.7 s after the touchdown): five numbers on the ground line, R to go again.
- **You died**: black in the frame of the impact. After 0.7 s the words, alone, while the place slowly comes up in the dark. After
  2.4 s top speed, height flown, the closest pass if there was one, and "Press R to try again". Any restart clears it at once.
- **Paused**: "Paused", "Esc resume", "R restart", "T change spot".
- **Error**: full screen message, `NO_WEBGPU` has the text for a missing WebGPU.

## On glass

Tap an exit or the weather to change it. Tap elsewhere to jump. Drag from anywhere to steer, down to pull up or flare,
up to dive. Both thumbs work at once. Tuck and Parachute sit below the ground line, out of the way of the numbers.
Pinch to change the camera distance. Pause also has the camera, sound, restart and the way back to the title.

The words follow the last input: touch, keyboard or gamepad. The margins follow the safe area and the browser bars.
The screen stays awake in flight where supported. Leaving the game pauses it; coming back does not start it again.

## Speed unit

One unit everywhere: `speedUnit(navigator.language)` in `src/ui/speed-unit.ts`. mph when the most likely region of the language is the
US, the UK, Liberia or one of their territories, otherwise km/h. Heights and distances are always metric.
`node --test tools/tests/ui/speed-unit.test.mjs`

## Files

- `src/ui/index.ts` `createUI(root)`, all states. `dom.ts` small building blocks, `section.ts` the terrain line, `copy.ts` every word,
  `ui.css` all styling and timing. `touch.ts` the buttons and the screen lock. `src/sim/input.ts` reads the drags and pinches.
- `src/ui/section-data.ts` 704 heights every 15 m, 10.5 km: up the valley floor, then straight to the Jungfrau. From swissALTI3D,
  made by `tools/tests/ui/section.py`.
- `public/fonts/special-gothic.woff2` 59 kB, 220 glyphs, variable `wght` 400 to 700 and `wdth` 75 to 125. Its tabular figures keep
  one advance at every weight (862, 614 and 470 units at width 125, 100 and 75), so the speed can gain weight without moving and
  every number is one plain text run.

## API

```ts
const ui = createUI(document.getElementById('ui')!);
ui.setLoading(progress, label);      // 0..1 and a short label; the pen never runs ahead of the real value
ui.setExits(exitFile.exits, index);  // takes the entries of public/world/exits.json as they are
ui.setWeathers(list, index);         // [{ id, label }], one quiet line, title screen only
ui.update(state);                    // every frame, after the sim, before state.events is cleared
ui.showError(title, detail);         // stays
ui.showUnsupported(reason);          // GPU error, with advice for the current device
ui.dispose();
```

Read from the state: `phase`, `phaseTime`, `time`, `dt`, `paused`, `muted`, `airspeed`, `agl`, `pos`, `hint` (only `deploy`), `exitId`, `camera`,
`stats`, and the events `countdown` and `nearMiss`. The interface handles no keys. A new `state.exitId` switches the exit on screen by
itself; weather changes need a `setWeathers` call. M shows "Sound off" or "Sound on" for 1.3 s.

## Readability

White type over snow is carried by a fine dark contour of 1 to 3 pixels in the shadow, not by a box. `contrast.mjs` and `contrast.py`
measure the contrast right at the glyph edges, over snow, white cloud and falling snow.

## Performance

- Text is written only when the shown value changes, at most 15 times a second, and at most one thing is written per frame.
- Every number is a layout island (fixed size, contained, not a flex item): a new digit touches 2 objects, not the page.
- The height number gets a new place ten times a second and the compositor fills the frames in between. Its first place after
  the jump is a cut.
- Layout is read once per resize.

## Tests

All in `tools/tests/ui/`, all close what they open. Pictures come from `backdrops.py` (needs the raw survey data) and are not shipped.
Headless Chrome is en-US and shows mph; `--lang de-CH` shows km/h.

```sh
node tools/tests/ui/overflow.mjs                                     # 11 window sizes, both units: nothing cut off, no overlap, the timing of an impact
node --test tools/tests/ui/speed-unit.test.mjs
node tools/tests/ui/shoot.mjs --bg <pictures> --out <dir>            # every state at 1440x900 and 2560x1440
node tools/tests/ui/strip.mjs --bg <pictures> --out <dir> --from 3 --to 8 --every 0.5   # timing, add --crash
node tools/tests/ui/live.mjs --out <dir> --line expert               # plays the real game with real keys, or --crash
node tools/tests/ui/perf.mjs --size 3008x1692 --dpr 2                # main thread cost, add --detail for the scope of every pass
```
