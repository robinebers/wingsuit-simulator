# Buildings, water, lines, roads

Everything man-made plus the course of water. World frame as in `docs/BRIEF.md`. All binaries are little-endian, gzipped,
and described by the JSON file next to them. The game loads them packed (`assets.md`): `$W` is the folder with the plain files, afterwards run
`node tools/pack/pack.mjs <plain> water lines buildings`, put the overlay into the class files with `tools/geo/world/pack.py`, and pack
`buildings_roofs.webp` with `python tools/textures/pack.py <plain> public world/`. Built by `tools/geo/vectors/` with at most three workers, about 90 s in total without downloads:

```sh
PY="nice -n 10 $S/env/geo/bin/python"; T=tools/geo/vectors; R=$S/raw/vectors; W=<plain>/world
$PY -I $T/fetch_buildings.py $S/raw/index/ch.swisstopo.swissbuildings3d_3_0.json $R
$PY -I $T/fetch_osm.py $R/osm
$PY -I $T/parse_citygml.py $R/citygml $R/parsed
$PY -I $T/footprints.py $R/parsed $S/raw/shared $R          # footprints_L0/L1.npy, dilated by 1 m
$PY -I $T/flow.py $S/raw/shared $R/flow.npz                 # catchment areas, for discharge
$PY -I $T/hydro.py $R/osm $S/raw/shared $R/flow.npz $W $R
$PY -I $T/lines.py $R/osm $S/raw/shared $W $R
$PY -I $T/buildings.py $R/parsed $R/osm $S/raw/shared $R/buildings.pkl
$PY -I $T/overlay.py $R/osm $S/raw/shared $W $R
$PY -I $T/fetch_photo.py $S/raw/index/ch.swisstopo.swissimage-dop10.json $R/buildings.pkl $R/photo   # 61 km squares at 0.2 m, 4.5 GB unpacked
$PY -I $T/roof_atlas.py $R/buildings.pkl $R/photo $W/buildings_roofs.webp $R/roof_rects.pkl
$PY -I $T/pack_buildings.py $R $S/raw/shared $W
```

## hydro.json, hydro.bin.gz

The binary is one `f32[points][10]` array. `start` and `count` in the JSON index rows of it.

**falls** (305). Paths are simulated water parcels: ballistic flight with air drag from the real cliff edge, sliding with friction
wherever they touch the 1 m terrain. They never pass through rock and really stand off the wall while they fall free.

| Row | | |
|---|---|---|
| 0..2 | x, y, z | path from the lip down to the pool |
| 3 | width | metres, spreads with the distance fallen |
| 4 | speed | m/s |
| 5 | standoff | metres of air between water and rock behind it |
| 6 | time | seconds since the lip. Scroll textures with it |
| 7 | free | 1 falling free, 0 running over rock |
| 8, 9 | nx, nz | horizontal unit vector pointing away from the wall |

`strands` lists `[start, count]` of 0 to 6 more parcels beside the main one. Use them to fan broad falls over the rock.
Other fields: `name`, `flow` m³/s, `cls` 0..4 (see `flowClasses`), `drop`, `freeDrop` (sum of free parts), `longestFree`, `lip`, `foot`,
`widthLip`, `widthFoot`, `maxStandoff`, `fallTime`, `out` (mean direction away from the wall), `stream` (id of its stream).
Sorted by importance. Well-known ones: Staubbachfall, Mürrenbachfall, Spissbachfall, Buchenbachfall, Ägertenbachfall (upper) and
"Ägertenbach fall" (lower), Schmadribachfälle, Talbachfall, Hodrifall (Holdri), Sefinenfall, Hasenbachfall, Staldenbach, Mattenbach.
The Trümmelbach falls themselves run inside the mountain; its stream continues from the gorge.

**streams** (463 chains, always downstream). Rows: x, y, z, width, speed (surface, m/s), slope (m per m), distance along the stream,
flag, tx, tz (unit flow direction). `flag` 0 draw it, 1 culvert or tunnel, 2 replaced by a waterfall. `y` is the ground or water
surface of the terrain raster and never rises downstream. `dry` streams only carry water after rain. Widths of the Lütschine rivers are measured.
Discharge is catchment area times 0.085 m³/s per km², a normal summer day. Scale it with rain.

**lakes** (52): `y`, `area`, `rings` (outer first, then islands) as `[x, z]`.

**In the game:** `world/hydro.bin.gz` holds what `tools/pack/hydro.ts` makes of this: the table of 128 heights per fall, the stream points with their
wave phases, the triangles of the lakes. `falls.json` is the short list for the sound.

## lines.json

`lines[]`: `kind` (tram, 3s, gondola, chair, tbar, goods, power, minor), `name`, `length`, `gauge`, `supports[]` (`type`, `x`, `y` ground, `z`, `h` rope
height above ground, `yaw`, `mapped` false if we had to add it), `ropes` (indices), `lanes[]` (`offset`, `length`, `p` = path of the cars), `cars`:

- `mode: shuttle`: `count` cabins on their own lanes run in opposite phase, `speed` m/s, `dwell` s in the station.
- `mode: loop`: up lane 0, down lane 1, `count` cars, `spacing` metres, `speed`.

`ropes[]`: `line`, `role` (track, haul, carry, phase, earth), `r` radius, `p` flat x, y, z. Ropes sag like the real ones (parabola with the rope's
catenary parameter, chord error under 6 cm) and clear the ground everywhere.

**collision**: `data` is a flat array, 7 numbers per capsule: x0, y0, z0, x1, y1, z1, radius. 9,397 capsules: every rope, pylon and cross-arm.

## vectors.json, overlay tiles

For tools only, so the game ships neither: `tools/blender/life` routes traffic along the lines, and `tools/geo/world` puts the overlay into the class
files. Both stay with the plain files (`docs/assets/heights.md`).

`roads[]` and `rails[]`: `k` kind, `n` name, `w` width, `s` surface class, `b` bridge, `t` tunnel or gallery, `p` flat x, y, z (at most 14 m apart, on the
ground; bridges are straight between their ends).

`overlay_L0_<tx>_<ty>.gz` and `overlay_L1_<tx>_<ty>.gz`: 2048² u8 on the height grid. 6 dirt or gravel, 7 asphalt, 8 water, 9 building,
10 riverbed, 255 no override. Bare ground between houses, roads and rails that the photo classifier calls rock or scree becomes 7 or 6 (reads
`surf_*` tiles, so rerun `overlay.py` after they change). Bridges and tunnels are left out, so the river under a bridge stays water.

## buildings.json, buildings.bin.gz, buildings_roofs.avif

`sections` in the JSON gives offset, stride and count of each block. Cells are 256 m, 4096 possible, in an order that keeps neighbours together.

| Section | Stride | Content |
|---|---|---|
| positions | 12 | f32 x, y, z relative to the origin of the cell |
| normals | 4 | snorm16 octahedral |
| uvs | 4 | i16, centimetres. Walls: along the wall (left to right from outside), height above the building's ground. Roofs: along the eave, up the slope |
| faceIds | 4 | bits 0..19 face, 20..31 cell |
| indices, indicesFar | 4 | u32 triangles, CCW from outside. `indicesFar` drops soffits, fascias and tiny walls |
| faces | 32 | see below |
| buildings | 64 | see below |
| boxes | 32 | instanced detail, see below |
| cells | 112 | f32 origin xyz, 0, min xyz, 0, max xyz, 0; u32 first index, count, first far index, count, then first box, count for tier 0 boxes, tier 0 cylinders, tier 1 boxes, tier 1 cylinders, tier 2 boxes, tier 2 cylinders. Boxes of one group are contiguous over neighbouring cells |

**Face** (8 x u32): 0 building (16), surface type (4), finish (8), flags (4: 1 show side, 2 wall hidden by a neighbour) · 1 length cm, height cm ·
2 roofline height at the left and right end, cm · 3 u of the gable peak cm, bottom of the wall cm (i16) · 4 terrain at both ends relative to the
building's ground, cm (i16) · 5 window columns, storeys, window width, height in 2 cm · 6 balcony bit per storey, sill in 2 cm, chance that a window
is missing, seed · 7 roofs: photo colour sRGB8; walls: roof overhang above the wall in 2 cm, then start and end of the balconies along
the wall in 1/255 of its length. Roofs use words 2 and 3 for their rectangle in the photo texture: x, y, width, height in texels.

**Building** (16 x u32): f32 x, ground, z, height, axis x, axis z, half length, half width, eave height · u8 category, finish, roof kind, flags
(1 flat, 2 open) · seed · height of the plaster storey cm, storey height cm · sRGB8 wood, plaster, shutter (a = has shutters), trim. The alpha
bytes of wood, plaster and trim hold the mean roof colour.
The first eight values are an oriented box, good enough for physics.

**Box** (8 x u32): f32 centre in the cell, half size in 2 mm (3 x u16), material u8, cylinder flag u8, quaternion snorm16 xyzw, building u16, cell u16.
Tier 0 is large structure (pylons), tier 1 balconies, purlins and chimneys, tier 2 rafters, flowers, gutters, firewood.

`buildings_roofs.avif` (4096 x 8192, made from the WebP by `tools/textures/pack.py`): every roof of the valley villages from the 0.2 m aerial photo, unrolled along eave and slope, 5 texels per
metre. A texel is `sqrt(ratio / 4)` against the mean colour of its roof, so 0.5 changes nothing. Tree shadows and foliage are levelled out.

`places[]` lists named buildings with position. The game does not use it, so it is not shipped.

**In the game:** `buildings.bin.gz` holds the houses, cells and pylons, `buildings_detail.bin.gz` the boxes of tiers 1 and 2, which come after the first
picture. Positions are kept to 2 mm along the axes of the house.

## Footprints and checks

`tools/tests/buildings/check_data.py $W $S/raw/shared` checks all plain files in about 10 s: indices, bounds, winding, closed volumes, rope
clearance, water against the terrain. It also checks roads and water in the class files that the game loads.

- `$S/raw/shared/footprints_L0.npy` and `_L1.npy`: u8 8192², 1 inside a building footprint dilated by 1 m.
- Closed: of 7,460 closed buildings none shows more than 6 % back faces from outside, 21 show more than 1 % (missing parts in the survey).
- Drops against published values: Mürrenbach 416 m (417), Staubbach 275 m to the talus (297 with talus), Sprutz, Sefinen by eye on the photo.
- Overlay, footprints and falls were checked on the 0.5 m aerial photo; roads differ from it by 0.07 m on average.
