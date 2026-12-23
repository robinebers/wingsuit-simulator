# Cliffs: the valley walls as a solid

The height raster stores one height per point, so a wall becomes a vertical curtain and everything under an overhang is lost. At the
Staubbach the real wall stands up to 40 m behind that curtain. These files give the walls back as a **signed distance field**
built from the laser points of swissSURFACE3D. Frame and L0 grid are those of `docs/BRIEF.md`. Scripts: `tools/geo/heights/cliff_*.py`.

| File | What |
|---|---|
| `public/world/cliffs.json` | manifest of everything below |
| `public/world/cliffs_<n>.bin.gz` | fine field, 1 m lattice, sparse bricks, for the terrain renderer |
| `public/world/cliffmask_L0_<tx>_<ty>.gz` | where the field replaces the height raster |
| `public/world/cliffs_sdf.bin.gz` | coarse field, 2 m lattice, reaches 12 m, for physics |

The two `.bin.gz` are shipped packed (`assets.md`, `node tools/pack/pack.mjs <plain> cliffs`) and become exactly what is described here again.

**Sign everywhere: negative inside the rock, positive in the air.** Distances are metres.

## Fine field

- Samples sit on whole multiples of `cell` (1 m) of the world frame: x east, y up, z south.
- A brick has 4 cells and 5 x 5 x 5 samples per side. Its last sample is the first one of the next brick, so neighbours agree exactly and
  interpolation never leaves a brick. Order inside a brick: x fastest, then y, then z: `sample[x + 5 * (y + 5 * z)]`.
- One signed byte per sample: `round(clamp(d / 3, -1, 1) * 127)`, so `d = byte * 3 / 127` (steps of 2.4 cm).
- A brick exists where a sample has |d| < 1.5 m, and, inside the mask, also for every 4 m cell in which the sign of the field differs
  anywhere from the sign of the height raster (below the raster = rock, above = air). Such bricks simply saturate at +127 or -127.
- **So a missing brick means: no surface here, and the height raster is right about inside and outside.**

`cliffs.json`:

| Field | Meaning |
|---|---|
| `cell`, `brick`, `samples`, `range` | 1, 4, 5, 3 |
| `count` | bricks in all files |
| `box` | `[x0, y0, z0, x1, y1, z1]` in metres around all bricks |
| `files[]` | `file, count, bytes` (gzip), `raw` (unpacked), `box`, `name` of the wall |
| `mask` | `tiles[]` with `tx, ty, file, bytes`. A tile that is not listed is all zero |
| `sdf` | the coarse field, see below |

One file, after gunzip, little-endian, `n = count`:

| Offset | Type | Content |
|---|---|---|
| 0 | `i16[3 n]` | brick corners `i, j, k` in units of 4 cells. World corner = `(i, j, k) * 4 * cell` |
| 6 n | `u8[n]` | 0 = measured by the laser .. 255 = not seen, filled in by us, values between are transitions |
| 7 n | `i8[125 n]` | samples, brick after brick |

Every brick sits in exactly one file.

## Mask

`cliffmask_L0_<tx>_<ty>.gz` is 2048 x 2048 `u8` on the L0 height grid (sample centres at half metres, row 0 north), gzip.
0 = the height raster is the ground. 255 = the raster is wrong here, use only the field. In between is the overlap band, about 6 m wide:
`field = mix(rasterField, cliffField, mask / 255)`. There both surfaces agree within about 1 m, and towards mask 0 they become the same.

Wherever the mask is above 0, **every** surface in that column is in the bricks, at any height: plateau, lip, overhang, ledges, foot. The space
under an overhang is there too, as air bricks, because the raster calls it rock.

## Coarse field for physics

Made from the same final surface, including the raster ground around the walls. So in every column that has an entry, use this field and
ignore the raster. In all other columns use the raster as before. The rule of the fine field holds here too: a brick exists where the surface is
nearer than 12 m or where the sign differs from the raster, so a place without a brick is 12 m or more from any surface and has the raster's sign.

- 2 m lattice, 8 x 8 x 8 samples per brick, last sample shared with the neighbour: bricks repeat every 7 cells = 14 m.
  Order x fastest, then y, then z. `d = byte * 12 / 127`.
- `cliffs.json` → `sdf`: `file, bytes, cell` (2), `samples` (8), `stride` (7), `range` (12), `i0, k0, nx, nz` (brick columns), `slots`, `count`.

After gunzip, little-endian, `c = nx * nz`:

| Type | Content |
|---|---|
| `u32[c + 1]` | first slot of every column, row-major: `column = (k - k0) * nx + (i - i0)`. Equal neighbours mean: no entry, use the raster |
| `i32[c]` | brick index `j` of the lowest slot of the column |
| `i32[slots]` | per slot, going up: brick number, or no brick: -1 = air, -2 = rock (12 m or more from any surface) |
| `i8[512 count]` | samples |

```ts
/** Metres to the surface, negative in rock, clamped to 12. NaN: no cliff in this column, ask the raster. */
function cliffDistance(x: number, y: number, z: number): number {
  const S = 14, i = Math.floor(x / S), j = Math.floor(y / S), k = Math.floor(z / S);
  if (i < i0 || k < k0 || i >= i0 + nx || k >= k0 + nz) return NaN;
  const c = (k - k0) * nx + (i - i0), first = column[c], n = column[c + 1] - first;
  if (!n) return NaN;
  const q = j - lowest[c];
  if (q < 0) return -12;
  if (q >= n) return 12;
  const b = slot[first + q];
  if (b < 0) return b === -1 ? 12 : -12;
  const u = (x - i * S) / 2, v = (y - j * S) / 2, w = (z - k * S) / 2;          // 0 .. 7
  const a = Math.min(u | 0, 6), e = Math.min(v | 0, 6), f = Math.min(w | 0, 6), fu = u - a, fv = v - e, fw = w - f;
  const o = b * 512 + a + 8 * (e + 8 * f), d = samples;                          // steps: x 1, y 8, z 64
  const lerp = (p: number, r: number, t: number) => p + (r - p) * t;
  const plane = (m: number) => lerp(lerp(d[m], d[m + 1], fu), lerp(d[m + 8], d[m + 9], fu), fv);
  return lerp(plane(o), plane(o + 64), fw) * 12 / 127;
}
```

The gradient of the same trilinear value points away from the rock.
