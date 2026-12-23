# World frame and data formats

Shared conventions of the renderer, the simulation and the data tools. `$P` in other documents is the project folder, `$S` a scratch
folder for downloads and intermediate files outside of it.

## World frame

- Metres, seconds, radians. Right-handed: **x = east, y = up, z = south**. `y` is true elevation above sea level.
- Swiss LV95 origin `E0 = 2638000, N0 = 1157000`. `x = E - E0`, `z = N0 - N`.
- Rasters: row 0 is north (min z), column 0 is west (min x). Pixel-is-area: the centre of sample `i` is `x0 + (i + 0.5) * cell`.

| Level | Extent in x | Extent in z | Height raster | Colour raster |
|---|---|---|---|---|
| L0 inner (flight corridor) | -4608 .. 3584 | -4096 .. 4096 | 8192² at 1 m | 16384² at 0.5 m |
| L1 outer | -8192 .. 8192 | -8192 .. 8192 | 8192² at 2 m | 8192² at 2 m |
| L2 region | -32768 .. 32768 | -32768 .. 32768 | 4096² at 16 m | 8192² at 8 m |
| L3 far | -131072 .. 131072 | -131072 .. 131072 | 4096² at 64 m | 4096² at 64 m |

Rough landmarks as (x, z): Jungfrau (2100, 3100), Moench (4800, 700), Eiger (5400, -1500), Muerren (-3250, 550),
Stechelberg (-2500, 2300), Lauterbrunnen village (-2000, -3200), Kleine Scheidegg (2000, -2300).

### File formats

- **Height tiles** `public/world/height_<L>_<tx>_<ty>.bin`, 1024² samples per tile, `tx` counts east and `ty` counts south.
  u16 value, `metres = min + v * (max - min) / 65535` with `min`/`max` per level in the manifest. The encoding is ours, see
  `docs/assets/heights.md`.
- **Colour tiles** `public/world/photo_<L>_<tx>_<ty>.avif`, 2048² pixels, for L0 with 8 more on every side that repeat the neighbours. The
  texel is **de-lit surface albedo**, sRGB encoded.
  Sane linear albedo: fresh snow 0.8 to 0.9, limestone 0.25 to 0.4, meadow about 0.08 to 0.14, spruce forest 0.03 to 0.06.
- **Surface class tiles** `public/world/classes_<L>_<tx>_<ty>.bin`, 2048² u8 per tile on the *height* raster grid, encoding in
  `docs/assets/imagery.md`.
  0 rock, 1 scree, 2 snow, 3 glacier ice, 4 grass, 5 forest floor, 6 dirt or gravel road, 7 asphalt, 8 water, 9 building, 10 riverbed.
- **L1 inside L0** is not in the files: the loaders make heights and classes there from L0, see `inner` in the manifests.
- **Manifests** `public/world/<area>.json` describe each producer's files (extent, cell, min, max, counts, tile lists).
- **Meshes** are plain `.glb` (no Draco, no meshopt). Forward is -Z, up is +Y, metres.
- Custom binaries are little-endian and documented in `docs/assets/<area>.md`.
