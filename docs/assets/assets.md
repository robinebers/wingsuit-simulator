# Asset pipeline

Code in `src/engine/assets/`, usage example at the top of its `index.ts`. It depends on a `GPUDevice` and nothing else.

## Which loader for what

| Data | Call | Result |
|---|---|---|
| `height_*.bin` | `loadHeightLevel(device, level, onProgress, { finer, half })` | `texture` r16unorm with averaged mips, `minmax` rg16unorm from 16 x 16 samples up, `cpu` samples, `peaks` for the simulation. A level with `inner` takes that part from `finer`, which was loaded with `half` |
| `classes_*.bin` | `loadSurfaceLevel(device, level, onProgress, { finer, half })` | `texture` r8uint and `cpu`, two classes per byte: `classTexel()` in `world.wgsl` and `classIn()` in `decode.ts` read them |
| `photo_*.avif` | `loadColorLevel(device, level, { onProgress })` | bc7-rgba-unorm-srgb with all mips, alpha has no meaning |
| material colour + height | `loadLayerArray(device, urls, { kind: 'detail-height' })` | bc7-rgba-unorm array, with `srgb: true` bc7-rgba-unorm-srgb |
| material normal, roughness, occlusion | `loadLayerArray(device, urls, { kind: 'normal-rough-ao' })` | bc7-rgba-unorm array |
| mips made offline, several layers per image | `loadStacks(device, stacks, { size, layers, ... })` | bc7-rgba-unorm(-srgb) array |
| any single image | `loadTexture(device, url, { srgb, compress, wrap })` | rgba8unorm(-srgb) or compressed, with mips |
| packed meshes, lists and fields, see below | `loadPacked(shape, url)` | typed arrays, ready for the GPU |
| `.glb` | `loadGLB(url)` | typed arrays: meshes, morph targets, skins, nodes, animations, materials, embedded images |
| anything else | `loadBytes`, `loadGzip`, `loadJSON` | |

`{ shared: true }` downloads and unpacks a file once for everybody who asks, until `forgetFiles()`. `later(name, job)` puts loading off until the
first picture is on screen and every module has joined (`startLater()` in `main.ts`), one job after the other. `__pending()` lists what is still
to come, the tools wait for it.

Files of modules that the first picture does not wait for carry a `rank`: 1 for the ground, 2 for trees and houses, 3 for life and water. They
wait until no file without a rank is left to load (`holdFiles()` and `firstAsked()` in `main.ts`), then lower numbers come first, and half of the
places in the workers stay free for photos that are needed at once. Everybody who shares a file has to give it the same rank.

## Packed files

The builders under `tools/geo` and `tools/blender` write plain files, laid out like `public/`. `tools/pack` turns them into what the game downloads,
at about half the size, and checks with the game's own code that everything comes back:

```sh
node tools/pack/pack.mjs <folder with the plain files> [trees crowns life buildings pilot water lines ground cliffs]   # 2 minutes for all
python -I tools/pack/squeeze.py <file.gz> ...          # last of all, saves up to 6 percent more
```

The other pages describe the plain files. Those of the last build are in the git history: `git show 6fd4114:public/world/hydro.json`. Never pack a packed file.

| Shape | File | Plain files | Difference |
|---|---|---|---|
| `trees` | `world/trees.bin.gz` | `world/trees.bin.gz`, `trees_cells.bin.gz` | survey corrections and wall trees are worked out (`trees.md`) |
| `crowns` | `trees/mesh_<level>.bin.gz` | `trees/mesh.bin.gz` | order of the triangles inside a shape |
| `houses`, `boxes` | `world/buildings.bin.gz`, `buildings_detail.bin.gz` | `world/buildings.bin.gz` + `.json` | corners within 1.5 mm, ends of beams within 4 mm |
| `figure` | `pilot/pilot.bin.gz`, `canopy.bin.gz` | the `.glb` files | under 0.02 mm |
| `bricks` | `world/cliffs_*.bin.gz` | the same names | none |
| `records` | `life/life`, `world/hydro`, `world/lines`, `ground/plants`, `ground/rocks` | `.bin` or `.bin.gz` + `.json` | water within 4 mm up and down, 8 mm sideways |

A packed file is one gzip stream (`packed/columns.ts`): a JSON head, then one column per value. A column holds differences to the value before, to
the one above it or to a guess that the shape makes from its neighbours, with the low and high bytes apart, so that gzip finds what repeats. The
tree list also has columns with an arithmetic coder, which gzip could not make smaller. `VERBOSE=1` prints what each column takes.

## Packing of material images

One file per layer, in any format the browser decodes. The shipped ones are AVIF, see below.

- **Colour and height:** detail colour in rgb, height 0..1 in alpha.
- **Normal, roughness, occlusion:** r = x * 0.5 + 0.5, g = y * 0.5 + 0.5, b = perceptual roughness (alpha = roughness²),
  a = ambient occlusion. z is positive and not stored: `z = sqrt(max(0, 1 - x*x - y*y))`. The loader does not flip green.
- Alpha is data here. Everything arrives as the file has it, also under alpha 0.
- Mips keep normals at length 1. The length that averaging took away goes into the roughness (Toksvig), so distant rock
  does not start to glitter: `alpha'² = mean(alpha²) + 2 (1 - r) / r`, r = length of the mean normal.

## Measured quality

PSNR in dB, decoded by the GPU's own hardware. Material values are from four scans (cliff, rock, gravel, grass and rock).

| | bits per texel | |
|---|---|---|
| Aerial image, bc7 | 8 | 48.1, worst tile 44.6, mips 1 to 9 between 42.5 and 46.6 |
| De-lit albedo L2 and L3, bc7 | 8 | 48.0 and 46.2 |
| Colour + height, bc7 | 8 | 39 to 50 |
| Normals in `normal-rough-ao` | 8 for all four channels | 26.9 to 40.3, roughness 31 to 38, occlusion 25 to 39 |

Four channels that have nothing to do with each other are the worst case for BC7, and the encoder is close to the limit of the
format there.

## Small images first

The images of the materials, the rocks, the pilot, the trees and the roofs are not there for the first picture. Their loaders wait only for small
versions, which are one of the mips and stay in use for it and all coarser ones. The images follow while the game runs (`finer.ts`):

1. A `FinerSet` names the mip of the small versions and the place in the queue. Pass it to `loadLayerArray`, `loadTexture` or `loadStacks` as `finer`.
2. Look the texture up with `finerSampler(device, set.mip)`: nothing finer than that mip is read. The finest mips are empty until the images are in them.
3. Set `set.onFiner` when the bind groups are made. When every image of the set is there, it gets a mip that falls to 0 within a second or two.
   Make the sampler and the bind group again each time.

Workers download, decode and cut the images into strips. `GradualEncoder` uploads and compresses them on the GPU in slices of about
1.5 ms per frame, 3 ms on the title screen (`src/engine/streaming.ts`). Its costs per texel are from an M1, and timestamps tell how much faster or slower the device is.

Phones (`src/engine/lean.ts`, `?lean=1` by hand) get the materials, the pilot and the roofs at half the size: `half/<file>` takes the place of the
image, and `finerSet()` counts its mips. Full images would not only take four times the memory, decoding and compressing the largest one also
needs half a gigabyte for a moment. The far heights and photos, the terrain shadow and the horizon map are halved as well.

`tools/textures/pack.py` makes the files from the lossless originals, `tools/textures/trees.py` those of the trees. AVIF with 8 bits and full colour resolution,
data channels without colour transform. The files are a little better than what BC7 leaves of them.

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

- `bc7exact`: the encoder predicts the error of every block, the hardware must agree on 1.8 million blocks. All
  rotations are used.
- `seams`: the same picture as 1, 4 and 16 tiles gives identical texels in every mip.
- `height`: samples against the producer's checksums, mips and bounds against brute force, `peaks` against `src/sim/world.ts`.
- `layers`: mips against a reference in double precision. `bc4best`: BC4 against all 65536 pairs of end points.
- `glb`: against numbers from Python. `failures`: every error names its file and leaves nothing on the GPU.
