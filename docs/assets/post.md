# Post-processing: the action camera

`src/render/post/` turns the lit HDR image into what a small wide camera on a helmet would record. Look targets: `docs/LOOK.md`.

## Passes, in order

| Pass | File | What it does | Size |
|---|---|---|---|
| prep (hook `shade`) | `prep.wgsl` | motion of the nearest surface in 3x3, sky motion, disocclusion, brightness statistics over time | render |
| encode | `encode.wgsl` | the finished picture in the working space of the upscaler | render |
| upscale | `upscale.wgsl` | temporal anti-aliasing and upscaling in one step, directly into lens space | display |
| blur setup, tiles, fine, wide | `blur*.wgsl` | motion blur over the exposure time | display / 2 above 3.2 MP |
| bloom | `bloom.wgsl` | seven blur levels, no threshold, energy-conserving | half of that |
| exposure, sun | `exposure.wgsl`, `sun.wgsl` | histogram, camera-like adaptation, visible part of the sun disc | |
| glass | `lens.wgsl`, `droplets.ts` | rain, mist, snow, condensation. Skipped when the lens is dry | display / 4 |
| glare | `glare.wgsl`, `starburst.ts` | bloom, veil, diffraction star, ghosts | blur size |
| final | `final.wgsl`, `grade.wgsl`, `look.ts` | sharpening, lateral colour, vignette, film curve and colour (3D table), grain, canvas | display |

- **Lens.** `source = d / (1 + lambda d^2)` in units of tan(angle), with an exact inverse. History, blur, bloom and everything after live in lens
  space, so the picture is resampled once. The same mapping carries rolling shutter and vibration (17 rows, `lens.ts`).
- **History** is YCoCg of exposed, range-compressed colour; alpha = frames of samples in it. It survives a change of render scale, and so do
  the statistics of `prep.wgsl`, which look up last frame's size in `post.prevRenderSize`.
- **Exposed light:** 1 is where a sensor clips, 0.10 is mid grey. The curve is in `look.ts` as control points (stops to display value).
- **Motion blur** has two stages (6 x 10 samples along the streak) and two layers: the own surface, and faster things that pass in front. Slower
  things in front, like the pilot, never leak into the streaks.
- **HDR:** `rgba16float`, Display P3, extended tone mapping when `(dynamic-range: high)` matches; otherwise P3 or sRGB. `?hdr=1` and `?hdr=0` force it.

Encode, upscale, blur setup, glare and final are render passes. Apple GPUs keep render targets compressed, but not textures with storage use, and
these are the largest pictures.

## For other modules

`inputs.ts`:
- `exposureTime(state)`: seconds the shutter is open. Rain, snow, spray and birds that draw their own streaks must use it:
  `streak = velocity relative to the camera * exposureTime(state)`.
- `lensProject(x, y)`: rectilinear NDC to screen NDC, for HUD marks that stick to the world.
- `postInputs.spray` (0..1, owner water): water in the air that is neither rain nor cloud. `postInputs.blurAmount`: for a settings menu.

**Motion vectors** decide everything. Moving opaque things need `motionVector(rel, prevRel)`. The sky writes the motion of clouds.
**Transparent things** need nothing: their contribution is found by comparing the image before and after the transparent pass.
**Thin geometry** (cables, parachute lines, fence wire) below one render pixel breaks into dashes in fast motion, because most pixels never hit it.
Widen it in the vertex shader to at least one pixel (`radius = max(radius, 0.5 * distance * frame.pixelAngle)`) and discard with
`ign()` in proportion to the true coverage. The upscaler then gives an even line of the right strength.

## Switches

- `?debug=motion|frames|tiles|streaks|glare|glass|flicker|histogram|sharp`
- `?post=blur:0,grain:0,sharpen:0` sets any value of `defaults` in `index.ts` or `look.ts`
- `?posttest=pilot,lines,trees,cables` draws hard test objects without the other modules

## Tests (`tools/tests/post/`)

- `run.mjs`: exact scripted flights with crops, parameter sweeps, `--flicker`, `--rescale 50:0.8`, `--cut 40:meadow`, and `--truth blur|sharp`, which
  compares with a real integral over hundreds of samples
- `exposure.mjs`: chart and table of the exposure over a scripted flight
- `dump.mjs`: HDR images as `.npy` to work on the look offline
- `bluenoise.py`: makes `public/noise/blue128.png`, four independent tiling void-and-cluster channels with a flat histogram
