# Trees

1,568,419 surveyed trees and shrubs (`public/world/trees.*`, see heights.md) drawn with 11 modelled shapes. Everything below is made by
`tools/blender/trees/` and drawn by `src/render/trees/`.

## Files in `public/trees/`

| File | Content |
|---|---|
| `trees.json` | manifest: counts, offsets, shapes, colours, impostor frames |
| `mesh_<level>.bin.gz` | the triangles of a level, packed (`assets.md`). Unpacked: all corners, 16 bytes each, no index buffer. Levels 2 and 3 come before the first picture, 1, 0 and 4 after it |
| `color_<mip>_<layer>.avif` | impostors: albedo + coverage (sRGB) |
| `light_<mip>_<layer>.avif` | impostors: open direction + open share |
| `detail_<mip>_<layer>.avif` | 512 x 512 needle, leaf, twig and bark tiles |

An image holds one mip of several layers, one below the other from `<layer>` on. `tools/blender/trees/pack.py` writes `impostor.bin.gz` and `detail.bin.gz` with BC7
blocks, `tools/textures/trees.py` turns them into these images. The first picture waits for mips 2 and coarser (assets.md, "Small images first").

Shapes, in layer order: `spruce_a` (32 m, bare lower stem, for dense stands), `spruce_b` (25 m, full crown), `spruce_c` (16 m), `spruce_d` (7.5 m),
`larch_a`, `larch_b`, `maple`, `beech`, `ash`, `alder` (shrub), `mugo` (mountain pine). `place.wgsl` picks one per tree from species, height, slimness and
how closed the stand is, and scales it to the surveyed height and crown.

### Triangle corner (4 x u32, little-endian)

| Word | Bits | Meaning |
|---|---|---|
| 0 | 0-15, 16-31 | x, z as snorm16, times `scale[0]` metres |
| 1 | 0-15 | y as unorm16: `scale[1] + v * scale[2]` metres |
| 1 | 16-23, 24-31 | branch phase, flex (0 at the stem .. 1 at 4 m), for the wind |
| 2 | 0-7, 8-15 | open direction (foliage) or normal (wood), octahedral snorm8, tree space |
| 2 | 16-23, 24-31 | open share of the sphere, colour ramp (0 old needle .. 1 fresh tip) |
| 3 | 0-7, 8-15 | texture coordinates: foliage in centimetres, v along growth. Wood: u around the stem |
| 3 | 16-23, 24-31 | material (0 foliage, 1 wood, 2 cone, 3 dead twig), sky share |

Corner `c` of shape `s` in level `l`: `firstVertex[l] + s * trianglesPerLevel[l] * 3 + c`. All shapes have the same number of triangles in a level, so one
`drawIndirect` draws a whole level. Level 0: 32,768 (not for shrubs). 1: 9,216. 2: 2,048. 3: 96, shadows only. 4: 98,304, near level, the four spruces only.

### Impostors

One layer per shape, 8 columns (azimuth, 45 degrees apart, from +z towards +x) and 5 rows (elevations -28, 0, 24, 48, 78 degrees), 96 x 192 texels each.
`half[row]` is the half size of the frame in metres around the point `centre` metres up the stem. Coverage is preserved in the mips.

## Light

A crown is a cloud of leaves turned every which way. It does not follow N.L. The shaders write `SHADE_CANOPY` with `custom` =
`leafPhase(angle) * crownSun(...)`: the mean of randomly turned Lambertian leaves (30 % transmission) times the share of sun that gets through the crown,
read from a stored cone of open sky. Checked against Cycles path tracing: block correlation 0.90 with ray marched transmittance; the cone itself has mean 1.04,
rms error 0.175 (`fit_light.py`, `fit_cone.py`). Forest to meadow brightness seen from above equals the swisstopo photo: loose stand 0.39 / 0.39, dense 0.21 / 0.17
(`tools/tests/trees/aerial.py`).

Close to the camera every spray is shaded by the way it is turned. Fine shadow maps show how a crown shades itself; in coarse ones casters stand back by one
crown radius and the cone does it. Beyond the maps the height of the neighbours (worked out once per tree) takes the light away.

## Levels and cost

Compute: 64 m cells -> chunks of 64 trees -> 17 draw lists with 10 % wide dithered fades. Solid lists first, those with holes (fading, cut-out needles) last,
because each switch makes the tile GPU shade what it had hidden. Distances are in `index.ts` (`LOD`, `THIN`) for a 25 m tree and scale with size, lens and resolution.

## Survey corrections

`tools/pack` works these into the tree list, so drawing and physics see the same trees. `survey.ts`: ground steeper than 70 degrees (over 8 m) keeps only small plants on ledges (7 m at most), from 55 to 70 degrees the
height limit falls from 30 to 14 m, elsewhere spruce 45, larch 42, broadleaf 38 m.
`ledges.ts` stands trees on the wall field. All other feet are put on the ground when the game starts.

## Build

```sh
E=$S/env/trees/bin/python          # numpy numba scipy pillow, etcpak==0.9.13 (newer ones crash on macOS arm64)
$E -I detail.py <polyhaven_textures> <build>   # 30 s
$E -I build_all.py <build> [names]             # 140 s with 3 processes; <build>/prev has pictures of all levels
$E -I pack.py <build> <plain>/trees            # 10 s. Impostors, detail and trees.json go to public/ as they are
node tools/pack/pack.mjs <plain> crowns
```

Checks: `node tools/tests/trees/wgsl.mjs` compiles all shaders in a second, `bench.mjs --sets parts|lod` measures lists and distances against a noisy GPU,
`cycles_ref.py` + `compare_ref.py` path trace a shape for comparison.
