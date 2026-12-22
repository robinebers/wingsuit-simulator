# Terrain

`src/render/terrain/`. The ground from one metre to 131 km: geometry, materials, shadows.

## For everybody else

- `#include "render/terrain/surface.wgsl"` gives `surfaceHeight(p)`, `surfaceNormal(p)` and `surfaceAt(p)` (height and both slopes in
  one go) for an abs (x, z). Needs only bind group 0. This is the smooth surface that is drawn: a B-spline through the survey raster,
  usually within a few centimetres of the straight-line raster that physics uses. 16 texture loads per call.
- Steep bare rock is displaced on top of that, up to 0.45 m outwards and 2.9 m inwards. Nothing should stand there.
- G-buffer: rock, scree and meadow are `SHADE_DEFAULT`, snow `SHADE_SNOW`, bare glacier ice `SHADE_ICE`, class 8 water `SHADE_WATER`
  (rivers and small lakes are covered by the water module). `albedo.a` holds the occlusion of the material and of the wall relief.
- Fresh snow and wetness are not painted here, the deferred resolve does that.
- **Shadow receivers:** distant ground is a coarse mesh. It may lie up to about 0.4 % of the view distance below the raster. A shadow
  that is computed from the raster needs that much bias (`0.004 * distance`), otherwise far slopes shadow themselves in spots.

## How the ground is made

There is no height grid. The ground is a solid: `field(p) < 0` is rock, `> 0` is air (`field.wgsl`). Its parts:

1. the smooth height raster, blended across the borders of the four nested levels,
2. measured valley walls from laser points (`cliff.wgsl`, `docs/assets/cliffs.md`), blended in with their mask, overhangs included,
3. displacement of steep rock (`rock.wgsl`).

A GPU mesher (`mesh.wgsl`, `mesher.ts`) cuts the surface out of that solid in cubes of 32³ voxels, by dual contouring. Triangles are
evenly sized in all three dimensions, so a vertical wall gets as many as a meadow. An octree (`lod.ts`) keeps cubes in 15 levels
around the camera, voxels from 6 cm to 1 km, each level out to 190 of its voxels.

Most of a cube is rock or air, so the mesher narrows the work down step by step, and every step runs over a list that the one before has
written: columns (ground elevation and wall share), bricks of 4³ voxels the surface can touch, the field at their corners, the voxels
and edges with a change of sign, the exact crossings on those edges, the vertices, the quads. 0.06 to 0.1 ms per cube on an M1.

- **No popping:** every vertex also stores where the vertex of its parent voxel sits and slides there with distance. When a level ends
  it is already identical to the next one.
- **No cracks:** three rules make neighbouring levels fit exactly. The field is the same function at every level (only normals are
  filtered). Positions are integers on a lattice until the last step of the vertex shader. The slide of a level ends before its
  border can begin, and the next level starts its own slide behind it (`ChunkTree.morphRange`).
- **No loading after a cut:** a chunk is drawn in the frame it is meshed, from the mesher's slot and with draw arguments written on the
  GPU. A few frames later the CPU knows its size and moves it into the pools.
- **Even frames:** new cubes get 15 % of a frame, 2.5 ms of GPU time at 60 fps, and 8 ms or more while something in view is missing after
  a cut. `Mesher.affords()` knows from the last frames how many that is. Behind the loading screen it is 40 ms, and the screen goes when
  everything in view is there. What is needed is looked up every 8 frames, or when the camera has moved so far that a level could end too
  early.
- **Small pictures:** the levels reach shorter when the picture has fewer pixels than 1728 x 1117. Triangles keep their size in pixels.
- **Memory:** the pools start at half their size and grow once when that gets full. After that, cubes that nobody needs go first. Only
  when the pools are full of cubes in use, all levels give way a little (`thrift`).
- **Standing on it:** `TerrainModule.heights()` reads the drawn triangles below a few points back (`probe.ts`), for the pilot's shoes.

Rebuild rules if you change something: a new term in `field()` must not depend on the level, must be reflected in the elevation bounds
in `ChunkTree.elevations()`, and must stay between `ROCK_DEEPEST` and `ROCK_HIGHEST` unless the early exit in `fieldInColumn()` is adapted.

## Materials

Colour comes from the aerial photo, everything finer from `public/materials` (`materials.ts`, `docs/assets/materials.md`).

The G-buffer is made in two steps. Triangles are only a few pixels large, and a GPU shades the pixels at their edges several times. So the
mesh (`draw.wgsl`) writes little more than its normal and marks its pixels with `SHADE_TERRAIN`. After all modules have drawn, the pass
"terrain material" (`terrain.wgsl`) gives every marked pixel its material, exactly once and only where no grass or stone covers it. It
takes positions from depth and the size of a pixel on the ground from the neighbouring depths.

- **Walls** (`rock.wgsl`): the photo is useless on a wall, one pixel is stretched over tens of metres. `guide.wgsl` therefore averages
  the colour of the rock alone (without meadows and trees beside it). On top: the 128 m wall relief, scans at natural size, and the
  same scans at a fifth of their size close up. Projection is horizontal and follows the dipping strata, the finest scale follows the
  local normal. Limestone in massive plates and blocky zones, mossy ledges where the photo is green, gneiss above 2,350 to 2,950 m.
  `paintRock()` adds black water streaks, ochre under overhangs and shades between beds.
- **Ground** (`ground.wgsl`): the two strongest classes around a pixel, with borders broken up by noise and decided by height. Steep
  snow, ice and turf are projected from the side. Ice follows the direction of flow.
- **No repetition:** a slow noise divides everything into irregular patches that use another part of the texture, mirrored or turned.
- **Distance:** each scale ends where a pixel covers it. Far away the shares of snow, ice and water come from maps with mips
  (`cover.wgsl`), so nothing flickers.

## Files made at load

| Texture | Size | Content |
|---|---|---|
| normals0..3 | full raster, bc5 | normal of the smooth raster, hemi-octahedral, all mips |
| guide0, 1 | 2048² rgba8 | averaged wall direction, share of bare rock, share of green |
| tint0, 1 | 1024² rgba16f | colour of the rock alone |
| cover0..3 | 2048² rgba8 | shares of snow, ice, lake, loose stone |
| noise | 64³ rgba8 | smooth noise. The curve is in the texels because filter hardware has only 256 steps between two of them |

## Tools

Run in your workspace. `tools/tests/terrain/index.html` is a bench: the real engine and terrain with plain fixed lighting.

```sh
node tools/tests/terrain/look.mjs --set wall|high|ground|staub|all [--app] --name x   # many views in one go, sheet in $S/shots/terrain/x
node tools/tests/terrain/seams.mjs --view a,b      # reads the drawn mesh back and counts open edges, must be 0
node tools/tests/terrain/flight.mjs --speed 60     # GPU and CPU cost in fast flight (takes the exclusive lock)
node tools/tests/terrain/cut.mjs                   # how complete the frames after a camera jump are
```

URL flags: `terrain=lod` colours the levels, `detail=1.4` scales the triangle density, `cliffs=<folder>/` loads other laser walls.
