# Water, spray, spindrift and small things in the air

Owner: water. Code in `src/render/water/`, tests and offline tools in `tools/tests/water/`.
Input: `public/world/hydro.bin.gz` (see `vectors.md`). Nothing is simulated from frame to frame: every particle and
every pattern is a function of its number and the water clock. So there is no warm-up, a camera cut costs nothing, slow motion and
pause just work, and two runs give the same picture.

## Files

| File | What it does |
|---|---|
| `index.ts` | module, water clock, uniform (`WaterU`), `?waterOff=` switches |
| `hydro.ts` | reads the fall table, the stream pieces and the lakes, which `tools/pack/hydro.ts` builds |
| `falls.ts` | culling, sorting, buffers and pipelines of the falls |
| `fall_table.wgsl` | compute, per visible fall: where the water is at 128 heights right now, blown by the shared wind, and its light |
| `fall_body.wgsl` | the body: a tube around the water, ray-marched |
| `comet_move.wgsl`, `comet_draw.wgsl` | clumps on their way down, and small shreds in the nearest fall |
| `mist.wgsl` | spray clouds where water hits rock, this is where most of the rainbow stands |
| `streak.wgsl` | one capsule for everything that draws a line while the shutter is open |
| `streaks.wgsl` | drops in the nearest fall, splashes on rock |
| `layer.wgsl`, `river.wgsl`, `streams.ts` | rivers, brooks, wet banks, wet rock and threads on it: painted into the G-buffer |
| `river_near.wgsl` | real wave geometry for the river within 75 m |
| `lakes.ts`, `lake.wgsl` | the 52 small lakes and reservoirs of L1. Thun and Brienz belong to terrain |
| `air.ts`, `air.wgsl` | snow plumes on ridges, blown grains, ice crystals, dust and pollen, insects, cloud droplets, spray at the camera |
| `volume_noise.wgsl` | tiling 3D noise (96 x 96 x 256), made on the GPU at start (`src/engine/grown.ts`) |

## How a fall works

- **Pattern space.** Noise is looked up in (offset from the axis / radius, time since the water left the lip). So it falls and
  stretches exactly like the simulated parcel in `hydro.bin`. `fall_speed.py` measures 23 to 25 m/s for the clumps on film.
- **Wind.** Every frame the table looks back at 24 s of `windAt()` at the fall. Fine spray follows within 0.5 s, veils in 2 s, clumps
  in 4 s. `offWall()` keeps the water out of the rock behind it.
- **Clumps** come from a real two-way simulation (`comet_sim.py`): 520,000 drops coupled to the air they drag along. Dense clumps outrun
  the spray they shed, which is what makes the comets of tall falls. 8 clumps at 6 ages are the sprites in `data/comets.bin.gz`.
- **Light.** `sprayRadiance()`: single scattering from a Mie table (`phase_mie.py`: forward glow, both rainbows, Alexander's dark band)
  plus a two-stream term that turns thick spray white. Shadows from `terrainSunVisibility`, haze from `applyAtmosphere`.
- **Rainbow.** `bow_angle.py` measures it in a picture: red at 41.9, blue at 40.6 degrees from the antisolar point (true 42.4 and 40.5),
  the secondary bow at 51 to 53 degrees with reversed colours.

- **Brightness** is set against photographs: `wall_ratio.py` compares water and wall in view `hero8`. Photos 0.93 (upper half) and 0.69
  (lower half), we have 1.25 and 0.77. Knobs: drop size in `fall_table.wgsl` (density), `sprayRadiance()` (light).
- **Far falls** (over 300 to 450 m) are painted into the G-buffer (`fsBodyFar`), because temporal AA cannot steady thin bright things in the
  transparent pass.

## Rivers

Boxes along the centre line find the ground behind each pixel and change its material, so water always lies on the terrain. Standing
waves are fixed in space with the length 2 pi v^2 / g, foam and ripples travel through them. Their phases are integrals along the
stream (`waveLength`, `foamSize` in `tools/pack/hydro.ts` must match `river.wgsl`). White water grows with slope and, on the big rivers, stands
where the aerial photo shows it. The river writes its own motion vectors.

## What others can use or should know

- **Weather.** `wetness` swells falls and rivers by up to 2.7 times and turns them brown, wind tears and bends the falls, plumes grow with
  the cube of the wind over about 5 m/s and only above the freezing level, rain grounds pollen and insects.
- **Lens.** `postInputs.spray` (0 to 1) is set when the camera is inside spray. Post puts drops on the glass.
- **Wet rock.** The water module darkens and polishes rock beside falls itself. It leaves out what `applyWeather()` will darken again.
- **Exposure.** Streaks use `exposureTime(state)` from post.
- `?waterOff=body,comets,mist,drops,bank,rock,stream,ground,plumes,air` switches parts off.

## Data files (`src/render/water/data/`)

| File | Format | Made by |
|---|---|---|
| `comets.bin.gz` | r8, 48 layers of 128 x 512 with 8 mips, mip by mip; value = sqrt(optical depth / 12) for 10 kg | `comet_sim.py` (once per seed), `comet_atlas.py` |
| `phase.bin` | f32 rgb, 1801 scattering angles x 2 drop sizes (spray, fine mist), per steradian | `phase_mie.py`, `comet_atlas.py` |
| `ridges.bin.gz` | 4096 x 8 f32: x, y, z, sharpness, direction x, z, exposure, length; strongest first | `ridges.py` from the 2 m terrain |

## Tests

```sh
node tools/tests/water/unit.mjs                                   # data checks without a GPU, half a second
node tools/tests/water/strip.mjs --game --views valley,near20 --query "weather=storm"     # stills and film strips, cameras in views.mjs
node tools/tests/water/strip.mjs --game --views through --times 2.0,2.2,2.4               # flight through the Staubbach
node tools/tests/water/cost.mjs --views valley,summit             # GPU ms of every part, whole frame with and without it
node tools/tests/water/air_probe.mjs                              # what the particles add, same moment rendered twice
node tools/tests/water/probe.mjs --view valley                    # table of one fall, read back from the GPU
node tools/tests/water/noise_stats.mjs                            # the noise channels must stay evenly spread
$S/env/geo/bin/python -I tools/tests/water/bow_angle.py <png> <yaw> <pitch> <fov>          # angle of the rainbow in a picture
```

`view.html` runs the real engine with only terrain, water, lighting and sky and a plain tone mapper.
