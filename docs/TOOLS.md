# Tools to see and measure the game

Run from the root of your copy of the project. Every tool has `--help`, starts its own server and browser, closes both in
every case (also Ctrl-C, timeout, kill -9) and prints absolute paths of what it wrote. Look at pictures with the Read tool.
Output goes to `$S/shots`, `$S/clips`, `$S/diff`, `$S/perf`, `$S/inspect` unless you give `--out dir`.

| I want to | Command |
|---|---|
| see my change | `node tools/shot/shot.mjs --view @quick --sheet` |
| see all cameras, or list them | `node tools/shot/shot.mjs --view all --sheet`, `--list` |
| look from anywhere | `node tools/shot/shot.mjs --pos -2150,1200,700 --yaw 6 --pitch -7 --fov 85` |
| every weather | `node tools/shot/shot.mjs --view @weather --sheet`, or one place: `--view valley-flight --weather all --sheet` |
| another sun | `--sun 255,8` (azimuth, elevation in degrees) |
| the HUD as the player sees it | `node tools/shot/shot.mjs --hud --size 1440x900 --dpr 2` |
| stills of a scripted flight | `node tools/shot/shot.mjs --auto <line> --at 5,20,60 --sheet` |
| judge motion | `node tools/shot/clip.mjs --fly wall --seconds 3 --strip 15` (mp4 and filmstrip, camera paths: `--list`) |
| record the real game | `node tools/shot/clip.mjs --auto <line> --from 20 --seconds 10 --audio mix.wav` |
| find flicker | `node tools/shot/diff.mjs flicker --view treetops-10m,west-wall-15m` |
| compare before and after | `shot.mjs --view @near --out $S/a`, change, `--out $S/b`, then `node tools/shot/diff.mjs $S/a $S/b` |
| check exposure and colour | `node tools/shot/inspect.mjs shot.png photo.jpg --map` (`--at x,y` reads one colour) |
| measure speed | `node tools/shot/perf.mjs` (views of @perf), `--fly wall`, `--auto <line>` |
| what does my module cost | `node tools/shot/perf.mjs --cost trees` |
| before and after | `perf.mjs --save mine`, change, `perf.mjs --against mine` |
| measure and film on a phone, or any other device | `pnpm build`, `node tools/shot/device.mjs`, an https tunnel to its port, then open the address with `?device` there |

Sets: `@quick` 4 views, `@near` close-ups, `@weather`, `@exits`, `@perf`. Common options: `--off trees,sky`, `--only ...`,
`--debug <buffer>`, `--weather <id>`, `--query "a=1&b=2"`, `--size`, `--dpr`, `--scale`, `--page /path/to/your-test.html`.

**Exit codes:** 0 clean. 1 the page had errors, all printed: console, exceptions with original line numbers, WebGPU validation,
WGSL with source lines, missing files, and which files under `src/` just changed. 2 the tool failed.
`!!` in front of a shot means it is one single colour.

**What a camera should see:** `$S/shots/reference/<view>.png` (all: `sheet.png`) shows the aerial photo on the survey surface from the same cameras
(composition and colours; cliffs are smeared because the photo was taken from above). Any other place: `--mock --pos ...`.

## How to read the numbers

- **perf.mjs** waits until no other tool uses the GPU and runs the app's own loop at full speed, two frames in flight, at the
  resolution of the budget (1728x1117 dpr 2, scale 0.5) in `broken` weather, and compares with the baseline `main`. `frame ms` is the real interval between finished frames. Pass times are exclusive
  means that add up to the GPU time; `p95` shows passes that are cheap on average but sometimes expensive, `worst` is the most expensive view. Times inside the app (`stats()`) are far too high for fullscreen passes, because on Apple GPUs a pass
  begins with its vertex stage while earlier passes still run. It names other programs that used the GPU meanwhile.
- **diff.mjs flicker**: `shimmer` counts steps that go back and forth and stand out from the film grain, so drifting clouds and grain hardly
  count. Below 0.05 is calm, above 0.2 is visible. `--dt 0.00001` stops the world, then only noise and aliasing are left. Regions: A1 is top left.
- Pictures are the exact canvas pixels, before the browser touches them. HDR canvases are clipped at SDR white, the peak is printed.
- Every shot waits until the app has nothing left to load, then starts with a cut and a clean camera glass. `! not ready: photo 2` says what
  was still missing when the wait ran out. Two runs of the same code with the same views in the same order differ by a mean of 0.0 to 0.1
  steps; above 0.2 in `diff.mjs` is a real change.
- The tools open the page with `?still`, which skips the warm-up behind the loading screen, and with `?pace=off`, which keeps every frame at
  full resolution (`src/app/pace.ts`). Both work in the address of the game, too.
- If your module loads or builds things over several frames, give it `pending` (how many are left): the tools wait for 0. If it keeps
  other state from earlier frames, give it a `reset()`: the tools call it before every view.

## Living together: GPU slots

At most 6 jobs use the GPU at the same time on this machine, in order of arrival. `perf.mjs` waits until it is alone. All tools and every
script that uses `openApp()` take a slot by themselves when the page opens and give it back when it closes; image maths, encoding and
sheets happen afterwards. Waiting does not count for `--timeout`. If the GPU times out ("device lost ... Timeout"), the run is repeated once.

```js
import { gpuSession } from '../../shot/lib/app.mjs';      // your own test script
const { app, result } = await gpuSession(o, {}, async (app) => { await app.apply(view); await app.step(60); return app.grab(true); });
const code = app.report();                                 // page and slot are closed here, work on `result` now

import { withGpuSlot } from '../../shot/lib/lock.mjs';     // anything else that renders
await withGpuSlot('my bake', async () => { /* only the GPU work */ });      // { exclusive: true } as third argument to measure alone
```

- Any command, for example Blender: `node tools/shot/lock.mjs -- <command>`. Who runs, who waits, who uses the GPU: `--status`.
- `WING_SINCE=1` in front of a tool puts it at the head of the queue, `WING_SINCE=2` right behind that.
- Close the page (`app.finish()`) as soon as you have your pixels: others are waiting.
- After changing a tool: `node tools/shot/selftest.mjs`. Cameras are computed by `make-views.py` from the survey data.

## What the page must provide

`window.__wing` with `ready`, `error`, `setCamera`, `setTime`, `setWeather`, `setPhase`, `step`, `freeze`, `stats`, `playAutopilot`, `state`, `capture`. Everything is
optional: tools say what is missing and work around it. Angles are sent in degrees. Two optional extras:
`idle(): Promise<void>` resolves when everything for the current camera is loaded (without it tools wait until no request has run for
150 ms), and `playAutopilot` returning `false` for an unknown name.
