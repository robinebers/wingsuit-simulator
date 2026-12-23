# Sky: atmosphere, clouds, haze, light shafts, cloud shadows

Owner of `src/render/sky/`, `tools/tests/sky/`, `public/sky/phase.bin`. Everything follows `frame.weather` and the sun and may change at any
moment. Public functions are in `api.wgsl` (through `shaders/light.wgsl`), units klux and kcd/m².

## What others can use

| Function | Meaning |
|---|---|
| `sunLight(abs)` | sun illuminance after air and clouds, without terrain shadow |
| `cloudShadow(abs)` | 0..1 of it that the clouds let through, right above, inside and below the deck |
| `skyRadiance(dir)` | clear sky in a direction, no sun disc, no clouds |
| `skyIrradiance(n)` | light of sky and clouds on a surface facing n. **No light from the ground**: a surface facing down gets almost nothing |
| `applyAtmosphere(color, rel)` | air, haze, fog, rain **and clouds** in front of a forward shaded pixel |
| `rainbow(dir)` | colour of sunlit drops in a view direction, for spray: multiply with sun illuminance and the optical depth of the drops |
| `state.inCloud` | 0..1 cloud density around the camera, from a GPU readback, 2 to 3 frames late |

## Frame

`prepare`: tables → light volume of the clouds (a part of `BUILD` in `index.ts` per frame) → cloud shadow map (a 32nd per frame, less above 30 frames per
second) → sky light probe → camera probe. `shade`: air volume, each column as deep as the picture is there → tiles → cloud rays → composite. The composite
leaves the distance of a cloud that covers a surface in the alpha of the lit image; the post module's `prep.wgsl` moves such a pixel with the wind.

| File | Job |
|---|---|
| `atmosphere.wgsl`, `luts.wgsl` | air model and its tables (Hillaire 2020 layout) |
| `noise3d.wgsl`, `cirrus.wgsl` | tiling noise, made once on the GPU |
| `terrain_features.wgsl`, `env_map.wgsl` | where clouds may stand |
| `clouds.wgsl` | the cloud field, one function of position, terrain and weather |
| `volume.wgsl` | light volume and empty-space field |
| `cloud_light.wgsl` | light inside clouds |
| `tiles.wgsl`, `trace.wgsl`, `composite.wgsl` | drawing |
| `air.wgsl` | haze, fog, rain, light shafts |
| `cloud_shadow.wgsl`, `probe.wgsl`, `camera_probe.wgsl` | light for everybody else |

## Air

Computed at four wavelengths (440, 510, 560, 620 nm) and turned into linear sRGB by a fitted matrix. Reference is a 48-band model
(`tools/tests/sky/spectral.py`); the GPU matches it within 0.05 % (sun) and 0.3 % (sky) rms, `physics.mjs` checks that.
Published values for a clear sky are met as well: zenith 1.7 kcd/m² at 36° sun (Kittler: 1.1 to 2.1 for turbidity 2.5 to 3.5), 99 klux direct sun and
10 klux sky at 850 m, 112 and 5 klux at 4,100 m.

`frame.sunIlluminance` is not used. The solar spectrum is part of the matrix: 144.8 / 129.4 / 127.2 klux outside the atmosphere.

## Clouds

- **Shape.** One 3D noise texture gives soft cells of 1.3 km and 600 m with smaller billows. `evenOut()` spreads its values evenly over 0..1, so the threshold in
  the environment map is a share of the sky. A column reaches as high as its noise exceeds the threshold; the base is flat. Detail noise then cuts creases of up to 62 m
  into the body, in octaves of 96, 48, 24, 13, 7, 3 m and, close to the camera, down to 0.5 m.
- **Place** (`env_map.wgsl`). Cover from the weather, denser where slopes rise through the base, thinner over open valleys and high plateaus. Three openings
  in broken weather: the sight lines from the exit to the valley floor, the sun's path to it, and the valley itself. A small bank stands on the lip of the valley at
  (-560, 800). Clear air 260 m around the exit. Thick cloud over every shower (`showerAt`). Storm cells grow up to 5 km above the deck.
- **Light.** Direct beam with the exact droplet phase function, a broad lobe for the next few scatterings, and radiative diffusion in closed form for the rest (see
  `cloudRadiance`). Sunlit tops come out at 20 to 25 kcd/m², undersides at 4 to 7, storm bases below 1.
- **Light volume.** 384 x 384 x 48 texels on a warped grid (43 m in the middle, coarser outside, 65 km each way), rebuilt over 21 frames into a second copy and swapped. Nothing here may be
  computed completely in one frame of a flight: a frame takes every n-th group of rows (`spreadRow`), so that each costs about the same. Only a cut, new
  terrain or a sudden change of haze computes everything at once.
- **Drawing.** One ray per 3 x 3 pixels, another pixel each frame; one per 4 x 4 inside a cloud. The history follows the clouds, a depth-aware upsample fills in
  what the history cannot. A coarse pass finds the parts of each ray that can hit cloud first.

## Optical phenomena

`public/sky/phase.bin` holds Lorenz-Mie phase functions made by `tools/tests/sky/mie.py`: droplets of 8.5 µm (glory, fogbow, corona) and rain of 0.35 mm (both
rainbows, bright inside, dark band between). They appear where physics puts them. `GLORY_LIFT` and `BOW_LIFT` in `atmosphere.wgsl` make them a little stronger than
real, because a tone curve flattens such faint rings. The pilot's shadow on the cloud has the penumbra of the real sun, so it fades out after some 200 m.

## Tests (`tools/tests/sky/`, run with node)

| Script | Shows |
|---|---|
| `shots.mjs view,view` | pictures from the bench: real sky with frozen baseline terrain, lighting and tone curve (`--query live=terrain,lighting,post` for the real ones) |
| `matrix.mjs` | contact sheet of views against weather presets and sun positions |
| `descent.mjs` | flight through the deck, frame by frame, with luminance and `inCloud` |
| `physics.mjs ref.json` | numbers against the spectral reference and published values |
| `gaps.mjs` | the empty-space field never hides a cloud |
| `steps.mjs`, `perf.mjs` | march steps per ray, GPU milliseconds per part |
