# Terrain heights and trees

Built from swisstopo survey data by the scripts in `tools/geo/heights/` (order at the end). Frame, extents and grids are those of `docs/BRIEF.md`.

| File | What |
|---|---|
| `public/world/height_L0_<tx>_<ty>.bin` | 64 tiles, 1 m cells, 13.5 MB together |
| `public/world/height_L1_<tx>_<ty>.bin` | 58 tiles, 2 m cells, 10.8 MB together |
| `public/world/heights.json` | extent, cell, min, max, tile list with sizes and checksums |
| `public/world/trees.bin.gz` | 1,568,419 real trees and shrubs, 5.9 MB, packed from the three below (`assets.md`) |
| `trees.bin.gz` | the plain list, 11.9 MB |
| `trees_cells.bin.gz` | start offset of every 64 m cell |
| `trees.json` | counts, field layout, cell grid |

## heights.json

`levels.L0` and `levels.L1` each hold `x0, z0, x1, z1` (metres), `cell`, `size` (samples per side, 8192), `tile` (1024), `min`, `max`, `lsb`
(metres per step, about 5 cm), `bytes` and `tiles`. A tile entry has `tx, ty, file, bytes` and two checksums of its u16 samples:
`sum` is the plain sum, `wsum` is the sum of `value * ((index mod 65521) + 1)`, both modulo 2^32.

L1 also has `inner {x, y, size, margin}`: this square of samples is the 2x2 mean of L0, made when the game loads. Tiles that lie wholly inside are
not in the list, the others hold nothing useful there. L0 begins `margin` samples further out, where it fades into L1.

## Height tiles

`metres = min + v * (max - min) / 65535`, with `min` and `max` **of the level**. The files are made by `tools/geo/world/` from the rasters that the
build scripts below write, in a format of our own: `codec.py` writes and reads it, `src/engine/assets/decode.ts` reads it in the browser.

- Every sample is predicted from seven neighbours that are known already: three to the west, three in the row above to the north-west, and the
  north-east. Their weights are fitted per tile. The file holds what is left, in steps, with integers only, so every machine gets the same bits.
- **Steps.** Each block of 16 x 16 samples has its own, from 5 cm up. An error may add at most half of the roughness that the slope has there
  anyway, so snow, ice and meadows stay fine while rock and forest floor take more. Roads, water, houses and the river bed keep steps below
  14 cm, lakes stay level, and within 60 m of the exits nothing is lost.
- **Distance.** `reach.py` marches rays from everywhere a wingsuit or a parachute can get to, by the glides of `glide.mjs`. Ground that is only
  seen from afar takes larger steps, and what nobody can see in L2 and L3 is smoothed, though its ridges keep their height for shadows.
- **Entropy coding** is static rANS: 27 tables of 11 bits, 11 of them for the samples by how large the differences around are, 16 for the steps.

A file holds, little-endian: u16 first sample; 7 x i16 weights / 4096 (W, WW, WWW, NW, NWW, NWWW, NE, each minus N); the tables (u8 number of
symbols, then a frequency each: one byte below 128, else low 7 bits with the top bit set and a second byte); padding to 16 bits; the u16 words of the coder.
The decoder has to end in its start state with no words left, otherwise the tile is damaged.

**Measured** by `verify.py` against the reference, with the slope as the renderer takes it:

| Level | Files | Largest error | Mean error (rms) | Error of the slope | as part of its roughness | Local tops |
|---|---|---|---|---|---|---|
| L0 | 13.5 MB, was 32.3 | 0.47 m | 0.11 m | 0.056 | 10 % | 0.00 m |
| L1, seen from less than 500 m (95 %) | 10.8 MB, was 41.0 | 0.75 m | 0.18 m | 0.046 | 12 % | -0.01 m |
| L2, seen from less than 5 km (19 %) | 3.4 MB, was 17.0 | 1.1 m | 0.52 m | 0.017 | 7 % | 0.00 m |
| L2, seen from farther (24 %) | | 8.9 m | 1.4 m | 0.045 | 21 % | -0.05 m |
| L3, seen (34 %) | 3.1 MB, was 18.9 | 22 m from more than 50 km | 4.1 m | 0.033 | 24 % | -0.05 m |

On L0 the mean error is 16 cm on rock, 11 cm on snow and forest floor, 7 cm on grass and at most 4 cm on roads, water and houses.

`check.mjs` decodes the shipped files with the game's decoder and compares every checksum. A tile takes about 15 ms on an M1.

**For the renderer.** The 5 cm step adds 0.6° of noise to normals taken over neighbouring samples. Rock and forest hide it. On snow, ice and water
take the normal over 3 m or more.

## How the terrain was made

- Source is swissALTI3D (bare earth, 0.5 m). L0 is the true 2x2 average of the 0.5 m data. The ready-made 1 m and 2 m overviews inside those files
  were not used, because they only pick one pixel in four, which shifts the ground by 0.25 m and is off by more than a metre on cliffs.
- L1 inside L0 is the 2x2 average of L0, so switching levels does not move the ground. Over the outermost 48 m L0 fades into bilinear L1 and equals it
  exactly on the rim.
- Neighbouring km squares are sometimes surveyed years apart, which leaves steps on moving glaciers. Those are spread over 60 m on both sides.
- Near-vertical walls had vertical raster stripes. They are averaged along the contour lines only, so lips, ledges and gullies stay sharp.
  At most 1.6 % of the cells change by more than 10 cm.
- A search for flat interpolation triangles on steep ground found no facets. The 13 planar patches above 200 m² all lie on snow and ice between
  3480 and 4060 m. (The search does find a planted one.)

**Limit you should know about.** A height field stores one height per point. The Lauterbrunnen walls drop up to 330 m within one or two cells, so there
the ground is a smooth curtain with no ledges, layers or overhangs. Those walls need rock detail from the material, or meshes built from the raw
swissSURFACE3D laser points, which do cover the wall faces (about 0.4 points per m² at the Staubbach wall, tested on one square).

## Trees

`trees.bin.gz` is one gzip stream of 12-byte records: `f32 x, f32 z, u8 height (0.25 m), u8 crown radius (0.1 m), u8 species, u8 random seed`.
Species: 0 spruce, 1 larch, 2 broadleaf, 3 shrub or dwarf pine. The foot of a tree stands on the terrain at (x, z).

`trees_cells.bin.gz` is `u32[65537]`: the first record of each 64 m cell, row-major over L1 (`cell = cz * 256 + cx`, `cx = floor((x + 8192) / 64)`),
then the total. Cell `i` owns records `start[i] .. start[i + 1]`.

**Thinning.** Drawing the first k records of a cell gives an evenly spread subset with the tall trees first. In dense cells the first 25 % are 1.43 times
as evenly spaced as chance would give (a random draw scores 1.00) and average 22.3 m tall against 15.4 m for the whole cell.
When you thin a distant forest, widen the remaining crowns by about `sqrt(all / drawn)` to keep it closed. The fullest cell holds 637 records.

**How they were found.** Canopy height is the surface model minus the terrain. Crowns are the basins of a watershed on it, merged where the dip between
two tops is too shallow for two trees. Canopy left uncovered gets a plant of its own height, and an isolated patch no larger than one crown is one tree.
1 m data inside L0, 2 m data outside, calibrated on 158,000 trees that both found. Species comes from crown colour relative to the spruce belt nearby,
elevation and shape: 930,656 spruce, 7,044 larch, 289,833 broadleaf, 340,886 shrubs.

**Checked** by `verify_trees.py`: no stem on a roof, asphalt or water, none on the 56 km² of mapped glaciers, none above 2200 m, 217 per hectare in the
Wengwald spruce stand. Inside L0 the crowns cover 80 % of all canopy above 3 m and 93 to 97 % of canopy above 15 m, while 3 % of the crown area lies over
ground without canopy.

**Weak spots.** Only crowns visible from above are listed, young trees under a closed canopy are missing. Species is an estimate without ground truth.
Larch is a guess based on bright crowns, and in deep shadow the elevation decides. A few parked cars next to village roads may pass as small bushes.

## Rebuild

`$S` is the scratch folder, all scripts run with `$S/env/geo/bin/python -I`:
`fetch_index.py`, `fetch_files.py` (2 m terrain), `fetch_cog.py` (0.5 m terrain, surface model), `mosaic.py` (four arrays), `repair.py`,
`build_heights.py` (`.hz` files: gzip of the residuals of `hz.py`), `detect_trees.py L0`, `detect_trees.py L1`, `build_trees.py`, `verify_trees.py`, `tools/pack/pack.mjs <plain> trees` (also after every change of the shipped heights), `verify_hz.mjs`, `facts.py`, `facts_md.py`.
`hillshade.py`, `view.py` (perspective) and `check_seams.py` are for looking at the result.

These scripts, and those for the photo, the classes and the far terrain, write the **reference**: the rasters with nothing lost, 296 MB. The last
state of it is in the git history. `tools/geo/world/` packs it for the game (numpy, scipy, numba, pillow, opencv, and `avifenc` 1.4 with libaom 3.15):

```sh
T=tools/geo/world; R=$S/raw/public/world
mkdir -p $S/raw && git archive 6fd4114 public/world | tar x -C $S/raw
$PY $T/reach.py $R $S/world                                     # 12 minutes, only when heights or glides change
$PY $T/pack.py $R $S/world public/world heights classes colour  # 1 minute, 1 minute, 15 minutes
node $T/check.mjs; $PY $T/verify.py $R $S/world public/world relief.png
```

`rasters.py` gives other tools the shipped rasters as arrays.

<!-- fact sheet: generated by tools/geo/heights/facts.py + facts_md.py -->

## Terrain fact sheet for the flight designer

Headings are compass degrees (0 north, 90 east), so a unit step is `(sin h, -cos h)` in (x, z). All heights come from the shipped L0 terrain.

### Jungfrau summit

`x 2192.25, z 2923.25, y 4158.3` (LV95 E 2640192.25, N 1154076.75), read from the 0.5 m source. The official height is 4158.2 m. The brief's rough landmark (2100, 3100) is about 200 m south-west of it.

### Exit edges between 3700 and 4150 m

Every edge has at least 14 m of drop within 10 m and footing 2.5 m behind it. *Launch gap* is the smallest distance between the ground and a realistic launch curve along the heading (falls 18 m in the first 10 m, 88 m by 50 m, 142 m by 100 m, 212 m by 200 m, 312 m by 400 m). *Clears* is how far a straight glide from the edge gets before it meets the ground. The valley heading is the one on which a straight 2:1 glide gets furthest and ends over the Lauterbrunnen valley.

| # | x | z | y | heading | launch gap | drop at 10 m / 50 m | 1:1 clears | 2:1 clears | 2.5:1 clears | valley heading | 2:1 on it | ends at x, z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2261.5 | 2562.5 | 4057.3 | 5 | 44.4 m | 90.1 / 223.3 m | 679 m | 3757 m | 5407 m | 315 | 6269 m | -2171, -1870 |
| 2 | 2566.5 | 2344.5 | 3952.0 | 305 | 18.4 m | 60.4 / 117.6 m | 599 m | 5965 m | 6129 m | 310 | 6179 m | -2167, -1627 |
| 3 | 2470.5 | 2465.5 | 3962.2 | 325 | 14.9 m | 33.4 / 117.4 m | 605 m | 4381 m | 7927 m | 310 | 6117 m | -2215, -1466 |
| 4 | 2030.5 | 2619.5 | 3995.8 | 275 | 39.5 m | 68.7 / 127.9 m | 429 m | 805 m | 841 m | 315 | 6033 m | -2235, -1646 |
| 5 | 1913.5 | 2697.5 | 3921.1 | 335 | 14.6 m | 45.2 / 108.0 m | 363 m | 4243 m | 6301 m | 320 | 6145 m | -2036, -2010 |
| 6 | 1763.5 | 2707.5 | 3852.2 | 335 | 17.8 m | 36.9 / 118.7 m | 315 m | 4189 m | 5941 m | 325 | 4447 m | -787, -935 |
| 7 | 2426.5 | 2330.5 | 3777.1 | 325 | 16.5 m | 39.2 / 105.3 m | 405 m | 4063 m | 5241 m | 310 | 5903 m | -2095, -1464 |
| 8 | 2647.5 | 3896.5 | 3715.6 | 265 | 36.8 m | 77.7 / 150.0 m | 395 m | 2017 m | 2289 m + | 265 | 2017 m | 638, 4072 |
| 9 | 1683.5 | 3235.5 | 3723.6 | 235 | 49.1 m | 202.3 / 237.0 m | 415 m | 1499 m + | 1499 m + | 275 | 4539 m | -2838, 2840 |
| 10 | 2398.5 | 3684.5 | 3792.2 | 235 | 85.9 m | 175.2 / 250.9 m | 717 m + | 717 m + | 717 m + | 265 | 1705 m | 700, 3833 |
| 11 | 2736.5 | 2008.5 | 3790.5 | 5 | 18.8 m | 42.4 / 116.9 m | 677 m | 3121 m | 4517 m | 305 | 5921 m | -2114, -1388 |
| 12 | 2225.5 | 3144.5 | 3981.8 | 225 | 15.9 m | 42.9 / 112.1 m | 1199 m | 1345 m + | 1345 m + | 265 | 433 m | 1794, 3182 |

`+` means the line leaves L0 before it touches anything.

Drop below the exit in metres, along the listed heading:

| # | 5 m | 10 m | 25 m | 50 m | 100 m | 200 m | 300 m | 400 m | 500 m | 750 m | 1000 m | 1250 m | 1500 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 65 | 90 | 155 | 223 | 270 | 402 | 492 | 605 | 647 | 679 | 837 | 997 | 1263 |
| 2 | 45 | 60 | 85 | 118 | 169 | 329 | 483 | 549 | 577 | 617 | 701 | 808 | 965 |
| 3 | 27 | 33 | 78 | 117 | 183 | 310 | 429 | 550 | 583 | 618 | 719 | 862 | 1049 |
| 4 | 62 | 69 | 100 | 128 | 183 | 283 | 360 | 423 | 434 | 419 | 389 | 506 | 777 |
| 5 | 35 | 45 | 65 | 108 | 172 | 292 | 341 | 384 | 459 | 516 | 749 | 855 | 1017 |
| 6 | 30 | 37 | 76 | 119 | 192 | 286 | 311 | 333 | 340 | 442 | 645 | 814 | 1006 |
| 7 | 26 | 39 | 66 | 105 | 169 | 316 | 377 | 404 | 419 | 442 | 590 | 775 | 936 |
| 8 | 69 | 78 | 115 | 150 | 214 | 333 | 386 | 395 | 485 | 815 | 892 | 934 | 908 |
| 9 | 187 | 202 | 219 | 237 | 261 | 275 | 367 | 413 | 500 | 688 | 810 | 896 | 1084 |
| 10 | 163 | 175 | 180 | 251 | 358 | 505 | 617 | 713 | 784 | 975 | 1010 | 1025 | 1024 |
| 11 | 33 | 42 | 74 | 117 | 189 | 318 | 460 | 576 | 626 | 705 | 904 | 1028 | 1130 |
| 12 | 35 | 43 | 65 | 112 | 177 | 288 | 379 | 497 | 613 | 864 | 1124 | 1211 | 1216 |

### Valley floor

River bed (lowest point of each west-east line) and the flat ground around it, from the north edge of L0 to Stechelberg:

| z | river x | floor y | flat from x | to x | width |
|---|---|---|---|---|---|
| -4000 | -1956 | 760.7 | -2026 | -1866 | 160 m |
| -3750 | -1918 | 770.5 | -1963 | -1914 | 49 m |
| -3500 | -1914 | 777.5 | -1916 | -1852 | 64 m |
| -3250 | -1946 | 782.4 | -2094 | -1853 | 241 m |
| -3000 | -1888 | 786.0 | -1998 | -1578 | 420 m |
| -2750 | -1792 | 789.6 | -1940 | -1537 | 403 m |
| -2500 | -1728 | 792.9 | -1904 | -1470 | 434 m |
| -2250 | -1660 | 796.0 | -1841 | -1418 | 423 m |
| -2000 | -1682 | 799.7 | -1910 | -1420 | 490 m |
| -1750 | -1678 | 803.0 | -2066 | -1433 | 633 m |
| -1500 | -1664 | 806.9 | -2067 | -1507 | 560 m |
| -1250 | -1726 | 811.4 | -2113 | -1561 | 552 m |
| -1000 | -1746 | 816.0 | -2179 | -1613 | 566 m |
| -750 | -1658 | 821.3 | -2208 | -1655 | 553 m |
| -500 | -1700 | 826.3 | -2163 | -1692 | 471 m |
| -250 | -2096 | 832.4 | -2261 | -1798 | 463 m |
| 0 | -2168 | 838.3 | -2240 | -1995 | 245 m |
| 250 | -2308 | 844.2 | -2411 | -2067 | 344 m |
| 500 | -2324 | 850.9 | -2537 | -2178 | 359 m |
| 750 | -2370 | 856.8 | -2640 | -2249 | 391 m |
| 1000 | -2490 | 864.7 | -2707 | -2312 | 395 m |
| 1250 | -2638 | 872.1 | -2739 | -2378 | 361 m |
| 1500 | -2614 | 878.9 | -2672 | -2326 | 346 m |
| 1750 | -2650 | 885.6 | -2740 | -2373 | 367 m |
| 2000 | -2682 | 895.9 | -2683 | -2617 | 66 m |
| 2250 | -2514 | 912.9 | -2511 | -2268 | 243 m |

### Landing meadows

Checked against the surface model (nothing taller than 0.45 m), the road, water and building overlay, the 2024 photo and the cable and power line data.

| meadow | centre x, z | y | size | axis | slope along / across | bumps (rms) | corners (x, z) |
|---|---|---|---|---|---|---|---|
| Stechelberg | -2389.0, 1544.0 | 885.3 | 150 x 80 m | 0° | -3.3° / 0.4° | 0.42 m | -2429.0, 1619.0; -2429.0, 1469.0; -2349.0, 1469.0; -2349.0, 1619.0 |
| Lauterbrunnen | -1644.6, -2589.0 | 793.2 | 200 x 100 m | 160° | 0.8° / 0.1° | 0.17 m | -1631.8, -2700.0; -1563.4, -2512.1; -1657.4, -2477.9; -1725.8, -2665.8 |

The Lauterbrunnen meadow lies between the river and the road, directly north of the real heliport. The nearest cable is 360 m away. A small hut stands just outside its east side. The Stechelberg meadow is 750 m north of the village, east of the hamlet. A low garden bed touches its north-west corner. Its east side borders tall forest, so approach along the axis. The nearest wire is 285 m away.
