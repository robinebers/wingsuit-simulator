# Ground colour and surface classes (L0, L1)

De-lit surface albedo and surface classes, made from six years of swisstopo aerial photos by `tools/geo/imagery/`.
Frame, extents and grids are those of `docs/BRIEF.md`.

| File | What |
|---|---|
| `public/world/photo_L0_<tx>_<ty>.avif` | 8 x 8 tiles of 2048², 0.5 m, sRGB encoded albedo, 45.1 MB. With 8 pixels of each neighbour, so 2064² |
| `public/world/photo_L1_<tx>_<ty>.avif` | 4 x 4 tiles of 2048², 2 m, 9.9 MB |
| `public/world/photo_L1s_<tx>_<ty>.avif` | 8 of these tiles once more with 1024², 4 m, 2.2 MB, see "Photo files" |
| `public/world/classes_L0_<tx>_<ty>.bin` | 4 x 4 tiles of 2048² u8, 1 m, on the L0 height grid, 0.65 MB |
| `public/world/classes_L1_<tx>_<ty>.bin` | 4 x 4 tiles of 2048² u8, 2 m, on the L1 height grid, 0.72 MB |
| `public/world/imagery.json` | manifest, always written last |

`tx` counts east, `ty` south, row 0 is north. The manifest holds `levels.<L>.<color|surf>` with `size`, `tile`, `cell`, `bytes` and
`tiles[] {tx, ty, file, bytes}`, plus `extent` as `[x0, z0, x1, z1]` and `classes`, the class names by id. `border` is the rim of the L0 photo,
`inner` the part of the L1 classes that comes from L0, and `sum` and `wsum` are checksums, both as in `docs/assets/heights.md`.

## What is in a texel

Albedo only. Sunlight, cast shadows, sky light and haze of the survey flights are removed. Linear values after decoding sRGB,
set to the reflectances measured in `docs/LOOK.md`:

| Surface | Albedo | |
|---|---|---|
| Snow and firn | 0.65 to 0.80 | dirty firn 0.35 to 0.6 |
| Bare glacier ice | 0.3 to 0.45 | |
| Limestone walls | 0.20 to 0.36 | cream, grey and ochre patches kept |
| Weathered limestone above 2,400 m | 0.14 to 0.25 | |
| Gneiss (Jungfrau, Moench, Trugberg) | 0.11 to 0.18 | warm: r > g > b |
| Meadow | 0.07 to 0.12 | hue 70 to 90 degrees |
| Conifer forest | median 0.034 | crowns to 0.09, gaps to 0.01 |

- **Walls steeper than about 70°:** the photo shows them edge on, as a few smeared texels mixed with trees from the rim. Those texels were
  rebuilt from rock pixels nearby and carry only large colour patches. Rock structure must come from the material.
- **Forest** shows crowns from above, without the shadows between terrain parts. Towards clearings it gets a little darker and browner.
- **Houses, cars and roads** are still in the colour. Tree shadows on meadows are mostly gone; a crown may leave a dark spot under its 3D tree.

## Photo files

AVIF with 8 bits and full colour resolution (4:4:4: with 4:2:0 small green patches fade, and turf and moss are placed by the green of the photo),
quality 70 for L0 and 65 for the rest, packed by `tools/geo/world/pack.py`. The L1 photo inside L0 is the L0 photo, reduced with the filter of
the game's own mips, so that one can take over from the other. Ground that can only be seen from afar (`reach.py`) is softened to what a pixel shows
from there. That hardly touches L1, but it is most of L2 and L3.

21 tiles of L1 to L3 do not show their finest mip in the first view of the title screen. In the manifest they have a `small` with `file` and `bytes`: the
same picture with 1024² pixels at quality 80. The game starts with that as mip 1 and enlarged as mip 0, and every coarser mip is made from it.
The tile itself goes over mip 0 after the first picture, which brings 4.6 MB less before it. Another start exit or first view needs
`pack.py ... small` again.

## Classes

0 rock, 1 scree, 2 snow, 3 glacier ice, 4 grass, 5 forest floor, 6 dirt or gravel, 7 asphalt, 8 water, 9 building, 10 riverbed. The scripts here never
set 6 and 7: the packer lays roads and the exact water and houses over them, from the overlay in `docs/assets/vectors.md`. Snow and rock follow the photo of August 2024, late
summer with little snow. Walls steeper than 66° are always rock.

**Class files** hold yes and no answers. A block of 8 x 8 samples is of one class: that of the sample above it, or a number of 4 bits. Otherwise each
sample answers: like the one to the left? above? above to the right? If none, the number. Each question keeps its own probability per pattern of
neighbours, the mean of a quick and a slow running average (1/16 and 1/128), and binary rANS with 12 bits stores the answers. Nothing is lost where
ground can be seen. Encoder in `tools/geo/world/codec.py`, decoder in `src/engine/assets/decode.ts`.

## How it is made

1. `index_years.py`, `fetch_m2.py`, `fetch_l0.py`, `mosaic_raw.py`: photos of 2017/18, 2020/21 and 2023/24. Three pictures of every spot.
2. `fit_sun.py`, `strip_times.py`, `label_strips.py`: which flight strip each pixel comes from. The strip ids carry the UTC time, so the sun
   direction follows from astronomy (azimuth 108° to 219°), not from a guess. Predicted against real shading correlates at 0.69 to 0.82.
3. `prep_l1.py`, `prep_l0.py`, `relief.py`: soft ray-cast shadows (surface model, sun disc), N.L and sky openness per year.
4. `response.py`: how photo brightness depends on light, measured on ground seen under different suns. Albedo cancels out.
5. `fields.py`: smooth exposure of every year. 2024 was partly under cloud; its direct and diffuse light are solved in 160 m windows.
6. `shade.py`: brightness and colour of shade, matched where another year shows the same ground in the sun.
7. `apply.py`: for every pixel, all years vote on "sun or shade", then the best lit year wins. 14.5 % of L0 was never in the sun.
8. `landcover.py`, `classes.py`: classes from colour, slope, roughness, canopy height and the land cover of the base map.
9. `finish.py`: shade takes its colour from sunlit ground of the same class nearby and keeps its own detail; noise is shrunk by its signal to
   noise ratio; old penumbra lines are bridged; walls are rebuilt; albedo is calibrated per class.
10. `publish.py`: tiles, then the manifest. These are the reference, `docs/assets/heights.md` says how the game's files are packed from them. `relight.py` renders perspective checks under any sun.

```sh
PY=$S/env/imagery/bin/python; T=tools/geo/imagery; R=$S/raw/imagery; H=$S/raw/shared     # env: numpy scipy numba rasterio pillow opencv
$PY -I $T/index_years.py $R/index; $PY -I $T/fetch_m2.py $R/index $R
for y in 2024 2021 2018; do $PY -I $T/fetch_l0.py $R/index $R $y 12; done
$PY -I $T/mosaic_raw.py l1 $R $H/ortho_L1_rgb.npy; $PY -I $T/mosaic_raw.py l0 $R 2024 $H/ortho_L0_rgb.npy    # C; 2018 and 2021 to $R/l0/A_rgb.npy, B_rgb.npy
for y in 2017 2018 2020 2021 2023 2024; do $PY -I $T/fit_sun.py $R $H $y 5; done; $PY -I $T/strip_times.py $R $H 2017 2018 2020 2021 2023 2024
for e in A B C; do $PY -I $T/label_strips.py $R $H $e; $PY -I $T/prep_l1.py $R $H $e; $PY -I $T/prep_l0.py $R $H $e; done; $PY -I $T/prep_l1.py $R $H sky
$PY -I $T/response.py $R $H; $PY -I $T/fields.py $R $H; $PY -I $T/shade.py $R $H; $PY -I $T/landcover.py $R/vt
for l in L1 L0; do $PY -I $T/apply.py $R $H $l; done; $PY -I $T/classes.py $R $H; $PY -I $T/finish.py $R $H stats
for l in L1 L0; do $PY -I $T/finish.py $R $H $l; done; $PY -I $T/publish.py $R public/world all 90 90
$PY -I $T/relight.py $R $H $R/check/v 255 32
```

Raw mosaics for offline use: `$S/raw/shared/ortho_L1_rgb.npy` (u8, 8192² x 3, 2 m) and `ortho_L0_rgb.npy` (u8, 16384² x 3, 0.5 m), both 2024.
