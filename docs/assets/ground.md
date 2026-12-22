# Ground cover: grass, flowers, shrubs, loose rock

Module `src/render/ground/`. Everything is placed on the GPU, on world-anchored lattices, from the surface class, the aerial photo and
the terrain shape. Nothing is stored per plant or stone, there is no level data to load and no seed to share: the same spot always
grows the same meadow.

## How it works

| File | What it does |
|---|---|
| `fields.ts`, `common.wgsl` | The module's uniform and the **turf clipmap**: three windows of 256² cells (0.25 m, 1 m, 4 m) around the camera with height, colour, grass height, flowers, wetness, shrubs, loose rock. Only cells that scroll in are computed, in strips of 8. |
| `classify.wgsl`, `turf.wgsl` | The rules: what grows and lies where. Change densities and habitats here. |
| `wind.wgsl` | Samples the shared gusts (`windAt`) on a 2 m grid, adds the pressure wave of a low pass; keeps the trample map around the pilot. |
| `grow.wgsl`, `grass.wgsl`, `finish.wgsl`, `grass.ts` | Grass. Five octaves of blades, each drawn to 12 tiles; a blade shrinks into the ground at the end of its range. Far blades take exactly the ground's colour. `finish.wgsl` thins all blades evenly when a buffer would overflow. An index of the camera's blades holds level, blade and vertex, so one pipeline draws all levels. |
| `plants.wgsl`, `plant.wgsl`, `plants.ts` | Nine meadow plants and four woody ones, real meshes. Far flowers are dots in the petal colour. |
| `stones.wgsl`, `rock.wgsl`, `rocks.ts` | Loose rock and broken snow in six octaves of size (5 cm to 3.2 m). Talus is sorted: fine rubble at the foot of the cliff, blocks at the toe. |
| `api.wgsl` | `underGrass(rel, share)` for the terrain shader: how dark the soil between the blades is. |

View distance and density fall with speed (`Fields.reach`), because motion blur hides the difference.

## Files in `public/ground/`

Little-endian. The two meshes are shipped as `plants.bin.gz` and `rocks.bin.gz` (`assets.md`) and become this again when they are loaded.

- `plants.bin`, `plants.json`: made by `tools/blender/ground/build_plants.py OUT_DIR`. Vertices of 16 bytes, then u16 indices relative to
  each mesh's first vertex. `4 x snorm16` position in units of `size` and tint (1 follows the meadow's colour, 0 own colour),
  `4 x snorm8` normal and occlusion, `4 x unorm8` sqrt(linear albedo) and translucency.
- `rocks.bin`, `rocks.json`: vertices of 8 bytes (`4 x snorm16`, divide-by-1.2 of the largest half extent, w unused), then u16 indices.
  Four levels of about 1800, 280, 64 and 20 triangles per shape.
- `rock_n_<i>.avif` 1024², `rock_c_<i>.avif` 512², in `small/` an eighth of that per side (assets.md, "Small images first"): **octahedral maps by direction from the rock's centre**. `n`: object-space normal and
  occlusion. `c`: colour relative to the rock's mean and roughness. All levels of detail share them, so a change of level is invisible
  in the shading, and nothing needs UVs or tangents. A gutter of 8 / 1024 mirrors the other side of the fold. BC7 on load.

## Making the assets again

```sh
blender -t 3 -b --factory-startup -P tools/blender/ground/bake_rock.py -- scan.gltf object_name out.npz 1024   # one scan, a few seconds
python tools/blender/ground/snow_chunk.py out.npz 1 512
python tools/blender/ground/pack_rocks.py <plain>/ground BAKES a01:angular ... n06:round r01:round s01:snow s02:snow
python tools/blender/ground/build_plants.py <plain>/ground
node tools/pack/pack.mjs <plain> ground
python tools/textures/pack.py <plain> public ground/
```
The shapes in use and their order: a01 a02 a04 a06 b07 b11 b13 n03 (angular), n06 r01 (round), s01 s02 (snow). Needs numpy, scipy, Pillow.

## Tests in `tools/tests/ground/`

- `look.mjs --at "name:x,z,height,yaw,pitch;..."` pictures in the game from cameras above the ground. After a jump the terrain needs about
  200 frames until its finest chunks are there; before that its coarse surface may cover the grass.
- `cost.mjs --at ...` GPU cost with the module on and off in one page load, and instance counts.
- `zoo.mjs --rows "daisy0,daisy1;fern0"` single plants, `--kind rocks --rows "3:0,3:1"` single stones.
- `offset.mjs`, `offsetmap.mjs` how far the drawn terrain lies from the height raster.
- `index.html` a self-contained page with a 1 km crop, simple shadows and temporal AA.
