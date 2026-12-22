# Asset pipeline

Code in `src/engine/assets/`, usage example at the top of its `index.ts`. It depends on a `GPUDevice` and nothing else.

## Which loader for what

| Data | Call | Result |
|---|---|---|
| `height_*.bin` | `loadHeightLevel(device, level, onProgress, { finer, half })` | `texture` r16unorm with averaged mips, `minmax` rg16unorm from 16 x 16 samples up, `cpu` samples, `peaks` for the simulation. A level with `inner` takes that part from `finer`, which was loaded with `half` |
| `classes_*.bin` | `loadSurfaceLevel(device, level, onProgress, { finer, half })` | `texture` r8uint, `cpu` classes |
| `photo_*.avif` | `loadColorLevel(device, level, { onProgress })` | bc7-rgba-unorm-srgb with all mips, alpha has no meaning |
| material colour + height | `loadLayerArray(device, urls, { kind: 'detail-height' })` | bc7-rgba-unorm array, with `srgb: true` bc7-rgba-unorm-srgb |
| material normal, roughness, occlusion | `loadNormalLayers(device, urls)` | two bc5-rg-unorm arrays: `normal` (x, y) and `roughAo` (roughness, occlusion) |
| the same at half the memory | `loadLayerArray(device, urls, { kind: 'normal-rough-ao' })` | one bc7-rgba-unorm array |
| any single image | `loadTexture(device, url, { srgb, compress, wrap })` | rgba8unorm(-srgb) or compressed, with mips |
| `.glb` | `loadGLB(url)` | typed arrays: meshes, morph targets, skins, nodes, animations, materials, embedded images |
| anything else | `loadBytes`, `loadGzip`, `loadJSON` | |

## Packing of material images

Lossless WebP or PNG, 2048², one file per layer, the images repeat.

- **Colour and height:** detail colour in rgb, height 0..1 in alpha.
- **Normal, roughness, occlusion:** r = x * 0.5 + 0.5, g = y * 0.5 + 0.5, b = perceptual roughness (alpha = roughness²),
  a = ambient occlusion. z is positive and not stored: `z = sqrt(max(0, 1 - x*x - y*y))`. The loader does not flip green.
- Alpha is data here. Everything arrives bit for bit, also under alpha 0, as long as the file itself is lossless.
- Mips keep normals at length 1. The length that averaging took away goes into the roughness (Toksvig), so distant rock
  does not start to glitter: `alpha'² = mean(alpha²) + 2 (1 - r) / r`, r = length of the mean normal.

## Measured quality

PSNR in dB, decoded by the GPU's own hardware. Material values are from four scans (cliff, rock, gravel, grass and rock).

| | bits per texel | |
|---|---|---|
| Aerial image, bc7 | 8 | 48.1, worst tile 44.6, mips 1 to 9 between 42.5 and 46.6 |
| De-lit albedo L2 and L3, bc7 | 8 | 48.0 and 46.2 |
| Colour + height, bc7 | 8 | 39 to 50 |
| Normals in `loadNormalLayers` | 16 for all four channels | 34.6 to 44.8, roughness 48 to 53, occlusion 37 to 52 |
| Normals in `normal-rough-ao` | 8 for all four channels | 26.9 to 40.3, roughness 31 to 38, occlusion 25 to 39 |

Four channels that have nothing to do with each other are the worst case for BC7, and the encoder is at the limit of the
format there. Use `loadNormalLayers` for everything that is seen up close.

## Tests

`make_test_data.py`, `make_real_materials.py`, `make_glb.py` and `make_glb_blender.py` in `tools/tests/assets/` write the test
files, usage in their first lines. Then, in real headless Chrome:

```sh
node tools/tests/assets/run.mjs list                      # names of all tests
node tools/tests/assets/run.mjs bc7exact seams height     # correctness, exit code 1 when something is wrong
node tools/tests/assets/run.mjs color:src=real,level=L2   # the project's own files instead of test data
node tools/tests/assets/run.mjs color:fast=1 --time       # timing, alone on the machine
node tools/tests/assets/run.mjs glb textures --built      # the production bundle, --plain for Chrome without flags
node tools/tests/assets/startup.mjs --time                # where the time goes until the game is ready
```

- `bc7exact`: the encoder predicts the error of every block, the hardware must agree on 1.8 million blocks. All partitions
  and rotations are used.
- `seams`: the same picture as 1, 4 and 16 tiles gives identical texels in every mip.
- `height`: samples against the producer's checksums, mips and bounds against brute force, `peaks` against `src/sim/world.ts`.
- `layers`: mips against a reference in double precision. `bc4best`: BC4 against all 65536 pairs of end points.
- `glb`: against numbers from Python. `failures`: every error names its file and leaves nothing on the GPU.
