# Surface materials

Close-range detail for the ground: 12 tileable layers and one large cliff relief in `public/materials/`, described by
`materials.json`. The aerial photo gives the colour at 0.5 m and coarser, these files give everything finer.

## Files

Every image is 2048 x 2048 and repeats in both directions.

| File | r | g | b | a |
|---|---|---|---|---|
| `<id>_<name>_dh.avif` | detail / 2 | detail / 2 | detail / 2 | height |
| `<id>_<name>_nra.avif` | normal x | normal y | roughness | occlusion |
| `macro_cliff_n.avif` | normal x | normal y | occlusion | opaque |

`macro_cliff_h.bin` is the height of the relief in the format of the height tiles. `small/` has mip 3 of every image and mip 1 of `macro_cliff_n`, which
the game loads first (assets.md, "Small images first").

Load with `loadLayerArray(device, urls, { kind: 'detail-height' })` and `loadLayerArray(..., { kind: 'normal-rough-ao' })`. Layer order = `id`. Ids and
names do not change.

The mesh of the terrain reads heights of the layers from mip 3 on, the height of the relief from mip 0 on and its normals from mip 1 on. It is made only once,
so these have to be there before.

## Conventions

- **Detail** is a factor on *linear* albedo: `albedo = photo * rgb * 2`. 0.5 means unchanged. Never decode it as sRGB. Its average
  is 1 over any area wider than `detailNeutralAbove_m`, so the photo keeps its colour. Without a photo use `meanAlbedo * rgb * 2`.
- **Height** in metres, outwards positive, 0 = mean surface: `(a - heightMid) * heightRange_m`.
- **Normal**: x = right in the image, y = **up** in the image (OpenGL), `z = sqrt(1 - x² - y²)`. Computed from the height with
  the same amplitude. When you scale the displacement, scale the slopes `-x/z` and `-y/z` by the same factor.
- **Row 0 is the top.** On a wall the top of the image is up, so v runs against world y.
- **Roughness** is perceptual and absolute. **Occlusion** is for sky light only, not for the sun.

```wgsl
// p: position on the surface in metres, x along the wall (or east), y up (or north). flip: 1.0 or -1.0 to mirror.
let uv = vec2f(p.x * flip, -p.y) / size;
let dh = textureSample(detailTex, repeat, uv, layer);
let nr = textureSample(surfaceTex, repeat, uv, layer);
let n = nr.rg * 2.0 - 1.0;
let slope = -n / sqrt(max(1.0 - dot(n, n), 0.05)) * vec2f(flip, 1.0);   // d height / d p
let albedo = photo * dh.rgb * 2.0;
let height = (dh.a - heightMid) * heightRange;
```

`wall: true` layers (0, 1, 2, 11) have beds, joints and water streaks that only make sense upright: mirror them, do not rotate them.
Snow: wind blows towards +v, crests run along u. Ice: bands run along v, which is the direction of flow. `rotate: true` layers have no
direction.

## Layers

| id | name | tile | relief | sharp beyond | what it shows |
|---|---|---|---|---|---|
| 0 | limestone_a | 20 m | 0.38 m | 9 m | blocky, bedded limestone, joints, small ledges |
| 1 | limestone_b | 20 m | 0.22 m | 9 m | smooth, massive limestone with dark and ochre water streaks |
| 2 | gneiss | 14 m | 0.26 m | 6 m | fractured high alpine gneiss |
| 3 | scree | 8 m | 0.30 m | 4 m | angular stones, 3 to 60 cm |
| 4 | snow | 12.8 m | 0.14 m | 6 m | wind-packed snow, sastrugi, drift |
| 5 | ice | 12.8 m | 0.30 m | 6 m | bare, dusty glacier ice with foliation |
| 6 | meadow | 4 m | 0.09 m | 2 m | grass, clover, buttercup, daisy, hawkbit, yarrow |
| 7 | forest | 5 m | 0.12 m | 2 m | needles, moss, wood sorrel, twigs, cones |
| 8 | gravel | 5 m | 0.06 m | 2 m | compacted gravel road |
| 9 | riverbed | 7 m | 0.21 m | 3 m | rounded cobbles in grit |
| 10 | asphalt | 5 m | 0.01 m | 2 m | worn mountain road |
| 11 | ledges | 12 m | 0.31 m | 5 m | limestone steps with moss and grass |

"Sharp beyond" is the distance at which one texel covers one pixel (118° lens, 1117 lines). Closer than that, multiply the same layer
once more at `closeUp.scale` of its size, see `classes` in the manifest.

**macro_cliff**: 128 m tile, 3.3 m relief, upright like the wall layers. Beds with recessed partings, joint-bounded pillars and slabs,
rockfall scars, gullies. Around the mean it reaches 1.0 m forwards and 2.3 m back, so shift it back by
0.5 m to stay inside the collision limits. The file has whole numbers from 0 to 2047, steps of 1.6 mm, which r16float holds exactly:
`metres = (number / 2047 - heightMid) * heightRange_m`.

## Suggested use

`classes` in the manifest maps every surface class to layers with slope and elevation limits (degrees, metres), scale, tint, roughness
range and strengths. Tint is white everywhere because the photo carries the colour. Slope and elevation limits are starting values
chosen from the photos and the look guide, not measurements.

Two layers of the same kind blend best by height: `w = smoothstep(0.25, 0.75, w + (heightA - heightB) / (rangeA + rangeB))`.

If a wall layer is multiplied at several scales, its hue variation adds up. It is kept low for that reason (log red/blue 0.06).

## Quality, measured on the shipped files

`python -I tools/materials/verify.py` and `composite.py` print these.

| Layer | wrap edge | height vs normal | height error | photo colour shift | contrast 0.2 to 0.8 m, ours : real 10 cm photo |
|---|---|---|---|---|---|
| limestone_a | 0.87 | 0.995 | 3.4 mm | 0.12 % | 0.131 : 0.079 |
| limestone_b | 0.86 | 0.996 | 2.0 mm | 0.54 % |  |
| gneiss | 0.86 | 0.996 | 2.3 mm | 0.07 % | 0.119 : 0.100 |
| scree | 0.78 | 0.991 | 2.6 mm | 0.02 % | 0.124 : 0.076 |
| snow | 0.91 | 0.999 | 0.3 mm | 0.10 % | 0.043 : 0.052 |
| ice | 0.96 | 0.983 | 2.5 mm | 0.22 % | 0.117 : 0.160 |
| meadow | 0.94 | 0.994 | 0.8 mm | 0.10 % and 0.12 % | 0.059 : 0.057 and 0.063 : 0.118 |
| forest | 0.98 | 0.968 | 2.2 mm | 0.47 % |  |
| gravel | 0.87 | 0.977 | 0.9 mm | 0.06 % |  |
| riverbed | 0.81 | 0.979 | 2.6 mm | 0.03 % |  |
| asphalt | 0.95 | 0.962 | 0.1 mm | 0.01 % |  |
| ledges | 0.84 | 0.990 | 2.8 mm | 0.50 % | 0.179 : 0.079 |
| macro_cliff | 0.78 | 0.995 | 0.2 mm |  |  |

- **Wrap edge**: step across the tile edge divided by the largest step between neighbouring lines inside. Above 1 would be a seam.
- **Height vs normal**: correlation of the slopes at the size of a displaced triangle (8 texels).
- **Colour shift**: composite over real 16 m photo crops, worst channel. For limestone_b, forest, gravel, riverbed
  and asphalt the crop shows another surface, which tests colour but not contrast. Local brightness of every detail image varies by 0.8 % at most.
- **Contrast** at the scale just below a photo pixel lies between 0.5 and 1.7 times the real one. Wall and scree are stronger than the photo,
  dry pasture is weaker. Ledges has 2.3 times the real contrast, which is why `classes` uses its colour at 0.7.
- **Bit exact**: the originals reach a WebGPU texture byte for byte in Chrome with the options of our asset loader, also under alpha 0
  (`verify_gpu.mjs`). Stored alpha never goes below 8 all the same.
- **Encoding**: `pack.py` writes near-lossless WebP, at most 4/255 off per channel. Asphalt, forest, gravel and riverbed at most 8/255.
  The game gets them as AVIF.

## Known limits

- One tile seen from far away at 3 x 3 still shows its rhythm. Break it up with random offsets, mirroring or a second layer.
- Grass, moss and flowers are a height field: fine from above and from 2 m, not a replacement for blades in front of the lens.
- Flowers in the meadow layer are faint: a factor of at most 2 cannot turn green grass into white petals. Draw real ones up close.
- Height has 8 bits, about 1 to 2 mm steps. Use the normal map for shading, the height for displacement.
- ambientCG gives no size for some scans. Those were set by eye from bed thickness and stone size (`SIZE` in `scans.py`).

## Rebuild

Needs Python 3.12 with numpy, scipy, numba, pillow, imagecodecs and PyMaxflow, and `cwebp`. `RAW` is a scratch directory.

```sh
python -I tools/materials/fetch.py ph RAW 4k <ids>         # scans, ids are in docs/credits/materials.md
python -I tools/materials/fetch.py acg RAW 4K-PNG <ids>
tools/materials/run.sh SCRATCH layers_rock:limestone_a layers_snowice:snow      # build and preview, 3 threads at most
python -I tools/materials/pack.py RAW ORIGINALS/materials 40 limestone_a snow
python -I tools/materials/manifest.py RAW ORIGINALS/materials
python tools/textures/pack.py ORIGINALS public              # originals of today: git archive 217ddc4 public
```

| Script | Layers |
|---|---|
| `layers_rock.py` | limestone_a, limestone_b, gneiss |
| `layers_ground.py` | scree, gravel, riverbed, asphalt |
| `layers_snowice.py` | snow, ice |
| `layers_plants.py` | meadow, forest |
| `layers_cliffveg.py` | ledges, macro_cliff |

Scan layers are patches of several scans joined along graph-cut seams that follow cracks (`quilt.py`). Slopes are blended, not heights, and
integrated once, so there are no steps and height and normals agree. Shading left in the scans is regressed out against occlusion and normal.
