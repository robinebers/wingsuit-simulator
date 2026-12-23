# Renderer contract

World frame and file formats are in `docs/BRIEF.md`.

## How a frame runs

`src/engine/engine.ts` owns the device, targets, frame uniforms, shadow passes, G-buffer pass and transparent pass. Modules plug
in through hooks. Order inside a frame, modules in registration order inside each hook:

`update` (CPU) → `prepare` (compute) → `shadow` (4 cascades) → `gbuffer` → `shade` → `transparent` → `post`

Registration order: terrain, ground, trees, buildings, pilot, life, water, weather, lighting, sky, post (`MODULE_ORDER` in `src/main.ts`).
A module is the default export of `src/render/<name>/index.ts`: `export default function create(): Module`. It is picked up as
soon as the file exists. A module that throws is dropped or skipped with a console error; the rest keeps running.

URL flags: `?off=trees,sky`, `?only=terrain,lighting,sky,post`, `?scale=0.5` (render scale), `?dpr=1`, `?pace=off`. If another module is
broken while you work, switch it off and carry on.

## How the game starts

The first picture comes as early as it can look finished, and everything else follows while the title is up.

1. `main.ts` asks for the device, the workers, the sound device and all code at once. `pipelines` of every module runs as soon as the device exists.
2. `World.load` fetches heights, classes and the photos of L1 to L3, and the photo tiles of L0 around the first exit. Photo tiles of L1 to L3
   that the first view of the title does not show come with half their resolution, and the rest of it after the first picture (`docs/assets/imagery.md`).
3. Right behind it `init` of every module runs, side by side, and loads the files of the module. `await eng.loaded` comes before any use of
   `eng.world`. A module joins the frame when it and the world are ready. The first picture waits only for `FIRST` in `src/engine/compile.ts`: terrain,
   pilot, lighting, sky, post, and the simulation. Another module may join later, so nobody may count on it being there.
   Its files carry a `rank` and wait until those of the first picture are there (`docs/assets/assets.md`).
4. Warm frames: only `update` and `prepare` run (`f.warm`), one after the other, until `eng.pending` is 0. A module that builds its surroundings
   over several frames says in `pending` how much is left, and does as much as the GPU takes while `f.warm` is set.
5. A few hidden frames let the exposure settle, then the loading screen goes.

What comes later must not cost a frame: download and decode in workers, spread uploads and GPU work over frames, compile pipelines beforehand.
While the game starts, write whatever has megabytes with `inTurn()` from `src/engine/assets`: a write that finds no room in the browser's memory for commands stops
the page until there is some.

## Even frames

`src/app/pace.ts` keeps the rhythm of the display. Frame times are whole beats, so motion stays even when a callback comes late. When the GPU cannot fill every
beat, the render scale goes down a little, and up again when there is room. Before that shows, to 60 % for 60 frames per second and 75 % for 120, every second
beat gets a frame instead. A page can also miss beats although the GPU has time. Fewer pixels are tried against that once, and come back when they do not help.
So the render scale changes at any time during a flight. `eng.setScale()` makes no new targets: the picture then fills only the upper left part of them, and
every history survives. Take the size of the picture from `frame.renderSize` or `eng.renderSize`, never from `textureDimensions()`, and set the viewport of
your own passes on the targets.
`?scale=` and `?pace=off` switch it off, and the tools always do.
Phones keep 90 % for 60 frames per second and hold 30 otherwise: working hard for a few more frames makes them hot, and then everything slower.

On a phone the canvas has at most two pixels per CSS pixel. Its three cannot be told apart, but upscaling, motion blur and bloom would work on all of them.

## Bind groups

| Group | Content | Include |
|---|---|---|
| 0 | frame uniform, samplers, blue noise, world rasters. `eng.layouts.frame`, bound for you in engine passes | `shaders/frame.wgsl`, `shaders/world.wgsl` |
| 1 | lighting textures, `eng.layouts.light`. In `shadow` hooks it is the cascade uniform instead (`eng.layouts.shadowPass`) | `shaders/light.wgsl` or `shaders/shadowpass.wgsl` |
| 2, 3 | yours | |

Unused group 1 in a G-buffer pipeline: put an empty bind group layout there. WGSL has `#include "path from src"`, `#if NAME`, `@{NAME}`
(`src/engine/wgsl.ts`); compile with `eng.shader(path, defines)`, errors point at the real file and line.
Also shared: `shaders/noise.wgsl`, `shaders/brdf.wgsl`, `shaders/fullscreen.wgsl`, `shaders/gbuffer.wgsl`.

## Compiling

`src/engine/compile.ts` stands behind `create*PipelineAsync` of the device, nobody has to call it. It takes the loaders first,
then the modules of the first picture. Safari compiles one pipeline at a time, so there it builds them in six workers with devices
of their own and then takes them from the system's shader cache; the workers end when nothing is left. There, `slim.ts` also gives
every pipeline its own layouts without the kinds of textures it does not use, and exchanges the bind groups when a pass sets the
pipeline. And `unroll.ts` writes out the short loops of the shaders in `UNROLLED`, because Safari counts the rounds of each in memory, which can
make a shader twice as slow. It needs loops like `for (var i = 0; i < 4; i++)` with bounds that are numbers or constants, and `break` or `continue`
only as the end of an `if` without `else`. `?compile=safari` does all that in Chrome, for tests.

## Conventions

- Positions named `rel` are camera-relative in world axes; `abs` = `rel + frame.camPos`. Do the subtraction on the CPU in doubles.
- Call `curve(rel)` right before projecting in camera passes (earth curvature) and `uncurve()` after reconstructing from depth.
  Do not use it in shadow passes.
- Reverse-Z, infinite far, `depth32float`, clear 0, compare `greater`. Use `OPAQUE_DEPTH` and `TRANSPARENT_DEPTH`.
- G-buffer layout, `Surface`, `packGBuffer()` and the shading model ids are in `shaders/gbuffer.wgsl`.
- Every opaque pixel writes a correct motion vector: `staticMotion(rel)`, or `motionVector(rel, prevRel)` when it moves, where
  `prevRel` is relative to last frame's camera (`prevAbs - prevCamPos`). Massive motion blur and temporal AA depend on it.
- Light units: klux and kcd/m². Full sun is about 100 klux, clear sky 3 to 8 kcd/m². Albedo is linear and physically plausible.
- Dither with `ign()` or blue noise plus `frame.index`; temporal AA resolves it. Texture lookups use `frame.mipBias`.
- `frame.cut == 1` means: drop your history.
- **r16unorm / rg16unorm textures are not filterable in Chrome** (an earlier note said otherwise). Heights go through `sampleHeight()`,
  `groundHeight()` and friends in `shaders/world.wgsl`, which filter by hand; your own 16-bit unorm textures need sampleType
  `unfilterable-float` and `textureLoad`. r32float is filterable here, rgba16float too.
- Never allocate GPU objects per frame when you can keep them, and no large JavaScript objects either: collecting them makes frames late. Create bind group layouts and pipelines (async variants) in `pipelines(eng)`:
  it runs as soon as the device exists, long before the world files are there. `init(eng, compiled)` loads and creates resources, and awaits
  `eng.loaded` before it reads the world and `compiled` before it uses a pipeline of its own.
- Compile time decides how long a first visit takes. In Safari's engine nearly all of it goes into **kinds of textures**: sample type or
  storage access, plus dimension. Every kind that an entry point uses costs 0.35 s on an M1, code hardly anything. So use few kinds per
  entry point, however many textures they have; read depth as `texture_2d<f32>` (`unfilterable-float`), it is the same kind as a colour.
  Textures made once at start are best written to a buffer and copied (`src/engine/grown.ts` does that, mips included).
  Every entry point and every value of a define or `override` counts in full, so prefer a uniform; only blend, depth and cull state are free.
- `discard` does not end a shader: Chrome computes the rest for the discarded pixels as well. Where much follows, write `discard; return Out();`.
- Create size-dependent textures in `resize`, as large as `eng.targets.hdr`; it runs again when the display changes, not when the render scale does.
- The alpha of `eng.targets.hdr` belongs to the sky: 0, or the distance of the cloud in front of an opaque surface, for the motion vectors of post.
- Wrap your own passes with `timestampWrites: eng.profiler.pass('name')`.

## Who owns what

| Area | Files | Provides |
|---|---|---|
| engine, shaders/ (shared) | `src/engine/*.ts`, `src/shaders/`, `src/main.ts` | the core everything else plugs into |
| terrain | `src/render/terrain/` | ground geometry and materials; `surface.wgsl` with `surfaceHeight(p)` and `surfaceNormal(p)` for everything that stands on the ground |
| ground | `src/render/ground/` | grass, flowers, boulders and scree close to the camera |
| trees, buildings, pilot, life | `src/render/<name>/` | see their briefs |
| water | `src/render/water/` | waterfalls, rivers, lakes, spray, snow spindrift, airborne particles |
| weather | `src/game/weather.ts`, `src/render/weather/` | the weather itself (state, presets, evolution), falling snow and rain, lightning, `api.wgsl` with windAt, freshSnowAt, wetnessAt, precipitationAt, applyWeather |
| lighting | `src/render/lighting/` | cascades (`eng.cascades`), terrain-scale shadows, AO, bounce light, deferred resolve, `api.wgsl` |
| sky | `src/render/sky/` | atmosphere, clouds, valley haze, light shafts, `api.wgsl`; writes `state.inCloud` from a GPU readback |
| post | `src/render/post/`, `public/noise/blue128.png` | temporal AA and upscaling, motion blur, exposure, bloom, lens, colour, HDR output |

`shaders/light.wgsl` pulls in both `api.wgsl` files. Their function signatures are fixed; the baseline bodies get replaced by the owners.
Everybody else shades forward geometry with `sunLight`, `sunVisibility`, `ambientLight`, `environment` and `applyAtmosphere` only.
Resources in group 1 are replaced with `eng.setShared(name, view)`; formats and extents are commented in `shaders/light.wgsl`
(change a format only if the binding type stays compatible).

The bare-earth raster is what physics collides with. The terrain owner may add displacement on rock, but the visible surface must
stay between 3 m behind and 0.5 m in front of the raster, so nobody crashes into air or flies through visible rock.

## Weather

The weather changes from run to run and during a flight: sunny and windy, broken cloud, sunlit snow flurries on the summit that turn
into rain below the freezing level, showers with clearing sun, a storm front with lightning, golden evening haze.

- One state: `WeatherState` in `src/game/state.ts` (CPU) and `frame.weather` in `shaders/frame.wgsl` (GPU), same meaning.
  Only the weather owner writes it. Everything must look and sound right for every combination and while values move.
- `shaders/weather.wgsl` has the shared functions. `windAt(abs, time)` is the one gust field: trees, grass, fabric, spray and
  snow all bend to the same travelling gusts. For motion vectors evaluate it at `frame.time - frame.dt` as well.
- New snow and wet surfaces are applied once, centrally: the deferred resolve calls `applyWeather()` on every opaque pixel. Modules
  do not paint their own fresh snow or wetness.
- Clouds, haze, fog and cloud shadows follow `frame.weather` (owner: sky). Falling snow and rain near the camera, distant
  shower curtains and lightning bolts belong to weather. Spindrift, waterfall spray and dust belong to water.
- `__wing.setWeather(id)` and `?weather=<id>` select a preset for tests.

## Data

`eng.world` (`src/engine/world.ts`) holds the real rasters, on the GPU through group 0 and on the CPU: `height[]`, `color[]`, `surf[]`, `bounds[]`
(min/max height pyramids), `rasters[]` (u16 heights) and `classes[]` (surface classes with roads, water and houses merged in, two per byte). L0 has 1 m heights and 0.5 m
de-lit colour in the flight corridor; L1, L2, L3 reach out to 131 km. The photo of L0 is the only raster that is not kept as a whole: `src/engine/photo.ts`
holds the tiles around the camera in an atlas. Read ground colour with `groundColor()` or `photoColor()` (`shaders/world.wgsl`), never from `color[0]` directly.
Asset loading helpers (BC7 encoder, mips, layer arrays, GLB) are in `src/engine/assets/`.

Default sun: azimuth 128°, elevation 36° (late summer morning: west wall, waterfalls and valley floor lit, Jungfrau exit backlit).
Everything must hold for any sun position above the horizon; `__wing.setTime({sunAzimuth, sunElevation})` in degrees.

## Budget

GPU milliseconds on an M5 Max at 1728x1117 internal, output 3456x2234. These are ceilings, not goals:
terrain 1.3, ground 0.5, trees 2.0, buildings 0.3, pilot 0.2, all shadow maps 1.0, lighting with AO 1.2, sky with clouds and haze 1.5,
water and particles 0.4, post 1.5. CPU for all modules together 2 ms per frame. An M3 Max has roughly 60 percent of this GPU.
Measure with nobody else rendering (the tools take a lock).

## Seeing your work

`docs/TOOLS.md` documents `tools/shot/shot.mjs` (screenshots from named views, console and validation errors), `perf.mjs`, `clip.mjs`,
`diff.mjs`. Use them for every visual change, look at the PNGs, and always check motion and flicker, not only stills.
Run `pnpm check` for types. Compare with what a real camera would have recorded at that spot: that is the bar.
