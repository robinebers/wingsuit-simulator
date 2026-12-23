# Buildings renderer

`src/render/buildings/`: 7,540 buildings, 289 bridges, pylons, ropes and cable cars. Data formats: `docs/assets/vectors.md`.

| File | Does |
|---|---|
| `index.ts` | culling per 256 m cell, merged draws, G-buffer and shadow hooks |
| `data.ts` | loads `buildings.bin.gz`, `buildings_detail.bin.gz`, `buildings_roofs.avif` |
| `houses.wgsl` | mesh vertex and fragment stage, picks wall, roof, soffit or deck |
| `facade.wgsl` | walls: 16 finishes, window grid, casements with reveal, shutters, doors, gates, church clock, lamps at dusk and in storms |
| `roof.wgsl` | tiles, slate, metal, shingles over the real roof photo; decks, soffits, fascias |
| `boxes.wgsl`, `boxshape.wgsl` | balconies, purlins, rafters, geraniums, chimneys, gutters, firewood, steelwork as instanced boxes and cylinders |
| `depth.wgsl` | sun shadows of all of it |
| `lines.ts`, `ropes.wgsl` | ropes and wires |
| `cabins.ts`, `cars.wgsl` | cabins and their timetable |

- **Distance.** Up to 750 m the full mesh (563k triangles in the whole region), beyond it a list without soffits, fascias and tiny walls (240k). Boxes come in
  three tiers with a reach of 7.5 km (pylons), 520 m (balconies) and 190 m (fine detail).
- **No shimmer.** Every pattern is filtered over the pixel footprint and fades to its mean. Members thinner than a pixel are drawn one pixel wide with
  dithered coverage. Ropes above 1.15 pixels are opaque with motion vectors, thinner ones are blended with their true coverage.
- **Window rule.** `windowExists()` and `findOpening()` in `facade.wgsl` must match `window()` and `door_at()` in `tools/geo/vectors/pack_buildings.py`, which
  hang flower boxes on them.
- **Timetable.** Trams shuttle with dwell and real speed, gondolas circulate. Chairlifts and T-bars stand still in summer. Cabins swing a little with the wind.
- **Lamps** come on when the sun is lower than about 7 degrees and in dark storms.
- URL flag `?bdetail=0.5` scales the detail distances. `globalThis.__buildings` holds counts of the last frame.

## Test page

`tools/tests/buildings/index.html` shows terrain and buildings with stand-in light, shadows and temporal AA, independent of the other modules:

```sh
node tools/shot/shot.mjs --page /tools/tests/buildings/index.html --view muerren-air,chalet-20m
node tools/shot/shot.mjs --page /tools/tests/buildings/index.html --view muerren-air --query "ride=tram&side=10"   # beside a cabin
node tools/shot/perf.mjs --page /tools/tests/buildings/index.html --view muerren-air --cost buildings
```
