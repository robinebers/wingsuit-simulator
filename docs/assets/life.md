# Life: gliders, birds, cows, people, trains, cars

Module `src/render/life/`, data `public/life/`, tools `tools/blender/life/`, tests `tools/tests/life/`.

## For the sim, the sound engine and replays: `src/render/life/actors.ts`

```ts
import { actors, herds, lifeClock } from '../render/life/actors';
for (const a of actors()) { a.kind; a.pos; a.vel; a.radius; a.forward; a.halfLength; }
```

- `actors()` is valid after the module's `update` and empty while loading. The array and its objects live for the whole game; read, never write.
- Kinds: `canopy` (sphere of 3.9 or 4.6 m around the middle of the wing), `glider pilot`, `chough`, `swift`, `train`, `bus`, `car`, `cow`, `person`.
  Trains, buses and cars are capsules: `halfLength` metres along `forward` to both sides, `radius` around it.
- Ids are stable. A glider that stays on the ground because of the weather sits at y = -100,000.
- `herds()` lists the middle of the 16 herds, in the form of `ListenerWorld.herds` for the cowbells.
- `lifeClock.t` is the only time anything here depends on. It counts `dt * timeScale` and starts again at 0 with every `reset` event, so
  a replay from the start meets the same gliders at the same places. A replay that starts in the middle sets `lifeClock.t` to the recorded
  value. `lifeClock.rate = 0` holds the world still (tests).
- Three things react and therefore need the same pilot to repeat: flocks that fly off, cows that look up, people who watch.

## What is there

| What | Where | Movement |
|---|---|---|
| 14 paragliders, 4 of them tandems | west wall, Mürren, Winteregg, valley centre, Wengen, Wengernalp | baked laps of 300 to 600 s, the whole sky repeats after 30 min |
| 53 choughs in 6 flocks, 34 alpine swifts in 3 | the Jungfrau and Silberhorn exits, summit, two rocky heads, Mürren edge; three walls | baked loops of 80 to 104 s, wing beat and folded wings baked along |
| 170 cows in 16 herds, two files of walkers | open grass found on slope, surface model and aerial photo | 60 s of grazing with looks up, 32 s alert, walk |
| 50 or so hikers, 24 spectators | OpenStreetMap paths, edges of 7 landing meadows | walk, stand, watch |
| 6 train sections (WAB, BLM, JB), 9 cars, a post bus | real tracks and the valley road | shuttles between stations, one speed profile for the road |
| 2 condensation trails | 10,700 m | only in dry, fairly clear weather |

- Gliders bank as the turn demands (`atan(a / g)`), the inner brake pulls the trailing edge down, the wing swings over the pilot.
  They stay down when it storms, rains hard or blows, the careful ones first, and when their round would touch the clouds. None appears
  or vanishes in view.
- A flock is startled by anything faster than 8 m/s that will pass within 45 m. Every bird leaves the line of flight before the pilot arrives.
- Spectators turn towards a pilot within 900 to 1800 m and follow with their eyes, some shade them with a hand.
- Every train shuttles on its own section between stations with a passing loop, so none ever meets another head-on.
- Everything on the ground takes its height from `surfaceHeight()` of the terrain, at four points around its feet. Legs follow the slope,
  bodies stay upright sideways.

## How it is drawn

`index.ts` hooks · `actors.ts` where everything is · `cast.ts` meshes, clothes, motions · `bodies.ts` + `solid.wgsl` one pipeline for all bodies ·
`palette.wgsl` poses and ground contact (compute) · `wings.ts` + `canopy.wgsl` canopies and lines · `contrail.*` · `data.ts` loader.

- One vertex and one instance format for all bodies, one draw per mesh and level of detail. Levels switch by size on the screen, bodies smaller
  than 1 to 1.8 pixels are left out. Shadows go into every cascade whose texels are small enough to show them.
- Poses are blended from up to three baked layers on the GPU, for this frame and the last one, so motion vectors contain limbs and wing beats.
- The canopy mesh is smooth. The shader adds the bulge of each cell, seams, panels, and the light that comes through both skins, dimmed by every
  rib on the way: the ribs show as crisp shadows that move with the sun. The canopy is not in its own shadow; it shadows what hangs below it.
- Lines are ribbons at least a pixel wide with dithered coverage, drawn up to 140 m.
- Coats of cows are computed from the animal's seed, so no two are alike. Tints: see the head of each model script.
- Shading model `CLOTH` for fabric and feathers, `GLASS` for windows and sunglasses, everything else `DEFAULT` or `METAL`.

Cost on an M5 Max at 1728 x 1117 (`cost.mjs`, whole frame with and without): GPU at most 0.11 ms, which is about the noise of the
measurement, CPU 0.08 to 0.11 ms.

## Files: `life.bin.gz`

Packed from `life-2.json` and `life-2.bin` (`assets.md`), which it becomes again when it is loaded. The binary is little-endian, all offsets in the
JSON are bytes. `?life=<name>` loads `<name>.bin.gz` instead.

- `meshes.<name>`: `scale`, `center`, `radius`, `lods[]` (`vertices`, `vertexCount`, `indices` u16, `indexCount`). A vertex has 28 bytes: position snorm16x4
  times scale, normal octahedral snorm16x2, colour unorm8x4 (rgb with gamma 2, a = openness), bytes tint slot, surface, pattern, parameter,
  joints uint8x4, weights unorm8x4. For the coat of cows rgb are linear masks: light parts, bare dark skin, back.
- `frames`: frames x bones x 16 bytes: rotation snorm16x4, position of the joint snorm16x4 times `tscale`. Frame 0 is the bind pose. `clips.<name>`: `start`, `frames`, `fps`; loops repeat
  their first frame at the end. `watch` and `shade` are fans of poses: frame = elevation of the thing looked at / 10°. `extra.stride` metres per walk cycle.
- `canopy`: `lods[]` with 24-byte vertices: position snorm16x4 times `scale`, normal, span and chord f16x2, cell f32, layer f32 (0 upper, 1 lower, 2 inside
  the openings, 3 tip rib). `lines`: 16 floats per segment, see `struct Line` in `canopy.wgsl`.
- `gliders.list[]`: `path` = n x 3 f32 control points of a periodic uniform cubic B-spline, `rate` per second. `birds.list[]`: `path` samples x birds x 3 f32,
  `state` samples x birds x 2 u8 (wing beat, folded wings).
- `ground.herds[]`, `ground.people[]`: x, z, heading, time offset, seed, breed or figure. `ground.paths[]`: points every 2 m.
- `lines.list[]`: points every 3 m on the rails or the road, `tunnels` in metres from the start. `roadClock`: seconds since the start at every point of the road.

## Rebuilding

About one minute in total. `PY=$S/env/life/bin/python` (numpy, scipy, numba, scikit-image, pillow, pyproj, trimesh, pyfqmr), `R=$S/raw/life/out`,
`T=tools/blender/life`, `W=public/world`.

```sh
blender -b --factory-startup --disable-autoexec -P $T/models/extract_bodies.py -- human_base_meshes_bundle.blend $R/bodies.npz
blender -b --factory-startup -P $T/models/rig_weights.py -- $R/bodies.npz $R/weights.npz
$PY -I $T/data/gliders.py $S $R/gliders.npz                    # flies the paths, checks clearance, distances, ropeways
$PY -I $T/data/birds.py $S $W $R/birds.npz                     # needs exits.json
$PY -I $T/data/ground.py $S $W $R/ground.npz [picture.png]     # needs vectors.json, hydro.json, exits.json
$PY -I $T/data/lines.py $S $W $R/lines.npz [picture.png]
$PY -I $T/models/canopy.py $R/canopy.npz
$PY -I $T/models/people.py $R/bodies.npz $R/weights.npz $R
$PY -I $T/models/birds.py $R; $PY -I $T/models/cow.py $R; $PY -I $T/models/vehicles.py $R
$PY -I $T/pack.py $R <plain>/life && node tools/pack/pack.mjs <plain> life
blender -b --factory-startup -P $T/models/view_mesh.py -- $R/mesh_cow.npz cow.png --clip graze:20,230     # quick look
```

Run `birds.py` and `ground.py` again when exits or landing meadows move.

## Checks

```sh
node tools/tests/life/check.mjs     # repeatable, clear of the ground and of each other, speeds, startled birds, motion vectors
node tools/tests/life/cost.mjs      # GPU and CPU cost, takes the measuring lock
node tools/tests/life/look.mjs --shots "canopy#3,d=12,yaw=sun+30,t=40; cow#5,d=5; chough#3,d=2,strip=8,dt=0.05"
```
