# Lighting

Owner files: `src/render/lighting/`, `tools/tests/lighting/`. Everything is computed at run time from the height and colour rasters.
There is no data file and no third-party asset.

## What other modules use

Include `shaders/light.wgsl` and call these. They work in every shader stage.

| Function | Gives |
|---|---|
| `sunVisibility(rel, n, viewDepth)` | 0..1 sun visibility of a surface point: cascades plus terrain. `n` is the geometric normal |
| `terrainSunVisibility(abs)` | the same from the terrain alone, one texture sample, right for any point in the air |
| `ambientLight(abs, n)` | klux from sky and lit surroundings, occlusion by the terrain included |
| `environment(abs, dir, roughness)` | kcd/m² for reflections: sky plus soft, coloured terrain that need not be on the screen |

Multiply `sunVisibility` with `sunLight(abs)` (sky module), which already contains clouds. Names starting with `lt` are internal.

## How it works

**Terrain-scale shadows** (`terrain_shadow.wgsl`, `terrainShadow.ts`). One compute dispatch sweeps a height raster away from the sun. Each
invocation follows two neighbouring lines and carries the highest shadow edge along, so the cost is one step per texel. Stored per texel:
the elevation below which the sun's upper edge (r) and lower edge (g) are hidden. Between the two lies the penumbra, which is therefore right
for any distance to the ridge. L3 feeds L2 and L2 feeds L1 at their borders, and the curvature of the earth is included.
The maps are rg16unorm and hold elevations from 0 to 5000 m; `shadowEdges()` filters them.

- `terrainShadowL2`: 4096² at 16 m. `terrainShadowL1`: 4096 x 6144, all ridges at 4 m on top, and below at 8 m only the ridges beyond the reach
  of the cascades. Inside the cascades that second tile is used, because the visible rock may lie up to 3 m behind the raster and would
  otherwise be shadowed by it.
- At the laser-scanned walls (`docs/assets/cliffs.md`) the raster hangs like a curtain in front of overhanging rock. `cliffFloor.ts` takes the lowest
  ground of every column from the coarse field `cliffs_sdf.bin.gz` at load time and uses it instead of the raster: for these shadows, for
  openness, for bounce light and for fitting the cascades. New walls are picked up from `cliffs.json` without a code change. What is lost is
  the shade of the roof beyond the cascades.
- A sun that stands still costs nothing. A creeping sun is followed 512 rows per frame, a jump is computed at once.

**Cascades** (`cascades.ts`). 88 rays per frame are marched against the height rasters on the CPU to find the ground the camera really sees. The
maps are fitted around it, in sun space, with separate sizes along both axes. Sizes move in steps with hysteresis and positions snap to
texels. While the pilot is within 80 m of the camera, cascade 0 follows the pilot: the shadow on the ground lies in the same column of
light, so one small map (about 4 mm per texel) holds both. A pixel takes the first cascade that contains it.

- Casters are kept up to 260 m towards the sun (`REACH`).
- Cascades 0 and 1 are drawn every frame, 2 every second and 3 every fourth. `eng.cascades[i].enabled` is false in the frames between; the map
  stays valid, only its matrix moves with the camera.
- Filter: 16 comparisons sort out fully lit and fully dark points, then a blocker search sets the penumbra width.

**Openness** (`horizon.wgsl`, once per set of height rasters, for the first time as soon as they are loaded). 16 directions per texel out to about 15 km. `horizonTex` stores the vector sum of the
visible sky directions divided by pi (rgb) and the height of the surroundings (a), which opens the sky again for points above ground.

**Bounce light** (`bounce.wgsl`, `groundLight.ts`). A round never ends: light leaving the ground at 8 m (sun, clouds, sky, new snow, wetness),
then what arrives from it at each spot at 16 m. A slice per frame, with its mips. One round takes about 3.5 s at 60 fps and adds
one more bounce. While loading, `pending` counts six whole rounds, one per warm frame.

`bounceTex` is a 2048 x 4096 atlas with mips:

| Texels | Content |
|---|---|
| 0,0 2048² | L1 at 8 m: radiance leaving the ground, a = elevation minus 2400 m |
| 0,2048 1024² | L1 at 16 m: mean radiance of the visible surroundings |
| 1024,2048 1024² | L1 at 16 m: direction of their bright part |
| 0,3072 1024² | L2 at 64 m: like the first |
| 1024,3072 and 1536,3072 512² | L2 at 128 m: like the second and third |

**AO** (`ao.wgsl`): GTAO at half resolution, radius 0.4 to 9 m growing with distance, 16 frames of history, upsampled by depth.

**Resolve** (`resolve.wgsl`, `shading.wgsl`): unpacks the G-buffer, calls `applyWeather()`, then shades every model of `shaders/gbuffer.wgsl`.
Diffuse is EON (energy-preserving Oren-Nayar), specular is GGX. Snow, ice and plain ground share the same diffuse base and their special behaviour
fades in with `translucency`, so a change of model inside a surface leaves no line. Lightning adds a direct light with a ridge test and a
shadowless glow from the cloud base.

## Checks

Pictures: `--debug <name>` in `tools/shot/shot.mjs`, or several at once from one page load with `tools/tests/lighting/look.mjs`: `ao`, `sun`, `ambient`, `normal`, `face`, `albedo`, `cascades`, `bounce`, `openness`,
`terrainshadow`, `cascadeshadow`, `ground`, `environment`, `clay` (everything white), `model` (shading model by colour). `?lighttest` puts spheres and
boxes of every model on the landing meadow, `?lighttest=x,z,yaw` anywhere else, `?lighttest=pilot` a stand-in body at the pilot.

| Tool in `tools/tests/lighting/` | Question it answers |
|---|---|
| `sweep.mjs` | Does the shadow map match a CPU ray march, in the air, on the ground and on the scanned walls? Does the incremental update end at the one-shot result? |
| `irradiance.mjs` | How many klux in the sun and in the shade at real spots? |
| `robust.mjs` | Any broken pixels under extreme suns, all weathers, high and low cameras? |
| `flicker.mjs` | How much does the image flicker while the camera drifts? |
| `pilotShadow.mjs` | Is the pilot's shadow visible and crisp at several heights? |
| `look.mjs` | Several debug views of one camera on one sheet |
| `weather.mjs` | The same scene in sun, storm and under a lightning flash |
| `cost.mjs` | What do resolve, AO, bounce light and shadow maps really cost? |
| `ids.mjs` | Do shading model ids survive the 8-bit G-buffer? |

`cost.mjs` exists because GPU timestamps of single passes overlap: the first pass after the G-buffer also contains the wait for it.

## Memory

About 0.4 GB: terrain shadows 168 MB, horizon map 84 MB, bounce atlas 89 MB, height pyramids 45 MB.
