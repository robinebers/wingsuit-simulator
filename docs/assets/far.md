# Far terrain: L2 (65 km) and L3 (262 km)

Everything beyond the 16 km play area: the Bernese Alps, the Valais with Monte Rosa, Dom and Weisshorn, Mont Blanc, Lakes Thun and Brienz, the
plateau and the Jura. All of it is measured, nothing is invented. Sources and licences are in `docs/credits/far.md`.

## Files in `public/world/`

| Files | Raster | Content |
|---|---|---|
| `height_L2_{0..3}_{0..3}.bin` | 4096² at 16 m | elevation, format in `docs/assets/heights.md` |
| `height_L3_{0..3}_{0..3}.bin` | 4096² at 64 m | same |
| `photo_L2_{0..3}_{0..3}.avif` | 8192² at 8 m | de-lit albedo, sRGB encoded |
| `photo_L3_{0,1}_{0,1}.avif` | 4096² at 64 m | same |
| `photo_L2s_*.avif`, `photo_L3s_*.avif` | 16 m and 128 m | 13 of these tiles at half the resolution for the start, see `docs/assets/imagery.md` |
| `classes_L2_{0,1}_{0,1}.bin` | 4096² u8 at 16 m | class ids of the brief, on the height grid, format in `docs/assets/imagery.md` |
| `classes_L3_{0,1}_{0,1}.bin` | 4096² u8 at 64 m | same |
| `far.json` | | manifest, written last |

`far.json` → `levels.L2` / `levels.L3` → `height`, `color`, `surf`, each with `size`, `tile`, `cell`, `bytes` and
`tiles[{tx, ty, file, bytes}]`. `height` also has `min`, `max`, `lsb`, and per tile the checksums `sum` and `wsum` defined in
`docs/assets/heights.md`. `levels.*.lakes` lists the 40 largest lakes with centre, level and area.

Most of this land hides behind mountains from everywhere a pilot can get to. There heights and colour are smoothed and the numbers under
"Measured" do not hold. They are those of the reference that `build_all.sh` writes, before `tools/geo/world/` packs it (`docs/assets/heights.md`).

## Using it

- **Heights are fitted for bilinear filtering.** The samples are the least-squares fit of the bilinear surface to the source, not cell
  averages, so sample them bilinearly and take normals from a slightly wider stencil (central differences over one cell or more).
- **Water is class 8.** Every lake cell holds one single height value, so the surface is exactly level. River cells (Aare, Rhone, Rhine and
  others) keep their fall and are smoothed along the river. Look the class up with nearest filtering. The colour under water is the light coming
  back out of the lake (luminance 0.01 to 0.07 for most lakes, up to 0.2 for milky reservoirs); add reflection on top.
- **Class 9 means "town"** here (roofs, streets and gardens mixed), not a single building. Class 5 means forest seen from above: the canopy is
  in the colour, while the heights are bare ground without trees.
- **Snow and ice** are as they were on 8 August 2025, in colour and in class: old snow above about 3000 m, bare ice on the glacier tongues.
- **Level borders.** L2 ends exactly on the bilinear L3 surface (eased over its last 768 m), so there is no step and no crack there. Where L1
  ends, both levels show the same survey, but a 2 m and a 16 m surface still differ on steep ground (numbers below): keep a skirt or a morph.
  The L2 colour takes over the tone of `color_L1` at the border and fades to its own over 5 km. L3 colour inside L2 is the average of L2.
- **The world ends 131 km out.** From 4200 m that edge lies about 0.3° below the true horizon. Haze has to cover that thin gap.

## How it was made

1. **Heights.** swissALTIRegio (10 m, bare earth, LV95 and LN02 like the inner terrain) instead of the Copernicus DEM: it covers all of L3 and
   needs no datum shift. It also keeps the summits: on seven of them Copernicus GLO-30 is 98 m too low on average (Finsteraarhorn -198 m,
   Matterhorn -171 m), swissALTIRegio at most 2 m on the six inside L2. Inside L1 the 2 m swissALTI3D replaces it; what differs at the border fades out over 2 km.
   Each level is composed on a four times finer grid, then reduced by the least-squares fit plus a third of the measured crest lift. Official summit
   heights pin the peaks.
   Trap for others: the overviews of that GeoTIFF keep the north-west pixel of each block, which shifts them by up to 15 m. Corrected here.
2. **Lakes and rivers.** Areas of constant height in the DEM, joined with ESA WorldCover and the Copernicus water mask.
3. **Colour.** Sentinel-2 surface reflectance of one clear day (2025-08-08, 15 granules, two passes ten minutes apart), so there are no seasons to
   stitch. Brightness-dependent corrections solved over all overlaps bring the granules from 6 to 9 % mismatch down to about 1 %. Clouds, only at
   the southern edge, come from other clear days.
   Leftover shading and cast shadow are removed with the terrain model and medians per land cover and sun angle. A matrix turns the satellite
   bands into camera colour. Inside Switzerland a local colour regression adds SWISSIMAGE detail only where the photo explains the satellite
   image, which keeps the photo's shadows, seams and seasons out.
4. **Albedo scale.** Values of the brief, cross-checked with the de-lit aerial albedo of L1.
5. **Classes.** Land cover votes per cell, slope for rock against scree, the finished albedo for snow against ice.

## Measured

On the reference by `verify.py`. The datum, the count over all lakes and the hue comparison were measured during the build.

| Check | Result |
|---|---|
| Size | reference 62 MB: L2 17.0 heights, 16.3 colour, 1.3 classes; L3 18.9, 7.0, 1.8. Shipped: L2 3.4, 4.8, 0.35; L3 3.1, 1.8, 0.53 |
| Height step (quantisation) | L2 5.8 cm, L3 7.3 cm |
| Datum against swissALTI3D inside L1 | median 0.000 m, 1.7 m rms (4 m cells, all terrain) |
| Summits, L2 / L3 | Jungfrau 4158 / 4158, Eiger 3967 / 3967, Finsteraarhorn 4274 / 4274, Aletschhorn 4194 / 4194, Matterhorn - / 4481, Dufourspitze - / 4633, Mont Blanc - / 4806. Mönch 4106 / 4106: swissNAMES3D says 4106, other sources 4110 |
| Skyline from 4180 m over the Jungfrau, beyond 8 km | 0.08 mrad rms, 0.37 mrad p99 against the source grids. One pixel of a 3456 px wide 90° view is 0.58 mrad |
| Step L1 to L2 | median -0.15 m, 1.9 m rms, 7.7 m p99 (2 m against 16 m cells on steep ground) |
| Step L2 to L3 | median 0.00 m, 0.45 m rms, 2.0 m p99 |
| Lakes | 204 in L2, 1208 in L3, each on one single value. Thun 557.66 m, Brienz 563.74 m, Geneva 372.12 m |
| Median albedo, L2 | snow 0.73, bare ice 0.34, rock 0.22, scree 0.22, town 0.16, grass 0.11, forest 0.054 |
| Hue against the independent L1 albedo, before the tones were joined | red/green within 4 % and blue/green within 3 % for rock, snow and town; meadow red/green 4 %, blue/green 9 % |

## Rebuild

Downloads are cached in `$S/raw/far/` (roughly 1 GB of transfer). `PY` is the shared geo environment.

```sh
for w in dem wbm wc vec; do $PY -I tools/geo/far/fetch_static.py $RAW $w; done
$PY -I tools/geo/far/fetch_wmts.py $RAW L2 21 8                             # SWISSIMAGE, 8 requests per second
for w in L3 L2 corner alpine; do $PY -I tools/geo/far/fetch_s2.py $RAW $w; done
tools/geo/far/build_all.sh $PY $RAW $S/raw/shared/dtm_L1_2m.npy public/world
```

When only `color_L1` changed, `build_all.sh ... color` is enough; when only the L1 terrain changed, `build_all.sh ... heights`.

## Ray caster

`tools/geo/far/raycast.py` draws what the L1, L2 and L3 files of the reference look like, with earth curvature, refraction, sun shadows, haze and optional
summit labels, in a few seconds and without a browser:

```sh
$PY -I tools/geo/far/raycast.py $S/raw/public/world out.jpg --pos 2100 3100 4180 --look 180 -5 --fov 95 --sun 128 36
```

`verify.py` repeats the checks above on the reference in under a minute.
