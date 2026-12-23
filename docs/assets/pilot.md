# Pilot, suit and parachute

## Files in `public/pilot/`

| File | Content |
|---|---|
| `pilot.bin.gz` | packed from `pilot.glb`: skeleton, suit, harness, gear, helmet, visor, 13 clips, 14 morph targets |
| `canopy.bin.gz` | packed from `canopy.glb`: parachute with 12 morph targets for the opening, slider, ribs, pilot chute; line topology in the mesh `extras`. Comes after the first picture, before the first flight |
| `suit_color.avif`, `gear_color.avif` 4096², `canopy_color.avif` 2048² | sRGB albedo, alpha = sheen (cloth) or F0 scale (hard gear) |
| `suit_nra.avif`, `gear_nra.avif` 4096², `canopy_nra.avif` 2048² | tangent normal x, y (0.5 = 0, y along +v, down in the image), roughness, occlusion. The layout of `loadLayerArray('normal-rough-ao')` |

The images are made from PNG originals by `tools/textures/pack.py`, `small/` has a quarter of the pixels per side (assets.md, "Small images first").

## Frame and skeleton

Root frame as in `src/game/state.ts`: -Z forward, +Y up, +X right, metres. Origin = pelvis. Soles of all standing clips at
y = -0.98 (`HIPS` in `src/sim/sim.ts`). Bind pose = neutral flight. 56 bones: hips, spine1, spine2, neck, head; per side clavicle,
upperarm, forearm, hand, thumb1-2, index/middle/ring/pinky1-3, thigh, shin, foot, toe; helpers `sleeve_*` (forearm without twist,
carries the suit), `grip_*` (gripper bar), `pack`, `pc` (pilot chute handle), `needle` (altimeter). A bone's global rotation maps the
axes of the standing rest pose into the root frame, so "turn the head left" is a turn about +Y of `head`.

Clips at 30 fps: stand_idle, exit_push (2.6 s), fly_neutral, fly_left, fly_right, fly_dive, fly_flare, fly_pov (arms further forward, helmet
view), deploy (2.5 s, the hand lets go at 0.62 s), canopy_sit, canopy_brake, land_flare, stand_land. The flight clips are meant to be added on top of
fly_neutral by weight. Every clip also animates the morph weights.

Morph targets: base shape = empty suit; `inflate` = full pressure; one correction per pose (fly_dive ... stand_land), each from its
own cloth simulation, stored in bind space. Suit and harness carry them.

## Meshes

Names and attributes are those of the `.glb` files. The packed ones hold the buffers of `skin.wgsl`, `draw.wgsl` and `canopy.wgsl`.

`suit` 25 842 vertices, 50 688 triangles. `suit_lod1` 12 672, `suit_lod2` 3 168 triangles. `harness`, `gear`, `head`, `visor` together 26 600 triangles, each with
`_lod1` and `_lod2`. In the coarse meshes TEXCOORD_1.x is the number of the vertex in the exporter's full list. `head` and `visor` are separate so that the
helmet view can hide them. COLOR_0: R flutter amplitude, G phase, B thinness, A shading model / 255.

`suit_links` / `canopy_links` (not in the scene): per vertex JOINTS_0 = neighbours left, right, up, down; POSITION = tangent weights a, b and side s.
`N = s * normalize(cross(p[D] - p[U], p[R] - p[L]))`, `T = a * (p[R] - p[L]) + b * (p[D] - p[U])`, bitangent = `-s * cross(N, T)`. The normal maps are baked
against exactly these frames.

## Rebuilding

`tools/blender/pilot/`, in this order (`W` = work folder, Python with numpy, scipy, numba, scikit-image, opencv, pillow):

1. `blender -b -P 01_body.py -- <bundle.blend> W` base body, skeleton, heat weights
2. `02_neutral.py W 1,2,4` suit pattern and inflation (406k vertices, about 30 s)
3. `03_poses.py W <pose> 1,2` for every name in `LOAD`
4. `04_suit_bake.py W`, `05_suit_paint.py W public/pilot` UVs, panels, seams, zips
5. `06_gear.py W public/pilot [task,...|all]` helmet, pack, boots, gloves ... (cached per task)
6. `07_export.py W public/pilot`
7. `08_canopy.py W`, `09_canopy_export.py W public/pilot`
8. move the two `.glb` to `<plain>/pilot`, then `node tools/pack/pack.mjs <plain> pilot` (`assets.md`)

`look.py` renders any of it in Cycles, `view.py` in clay. Set `DYLD_FALLBACK_LIBRARY_PATH` to a folder with libomp for a faster solver.

## Runtime, `src/render/pilot/`

`anim.ts` pose from the game state (clip layers, head look, buffeting, wind lean, foot IK), `footing.ts` asks the terrain what it draws below the shoes,
`skin.wgsl` morphs, flutter, skinning and frames in two compute passes, `canopy.ts` / `canopy.wgsl` opening, brakes, collapse, `lines.wgsl` lines thinner than a
pixel, `draw.wgsl` G-buffer, `shadow.wgsl` cascades 0 and 1. Positions of the last frame stay in a second buffer, so motion vectors
include skinning, flutter and unfolding. In the helmet view `wideLens()` bends the body around the rim of the picture like an ultra-wide lens.

Test pictures without the simulation: `node tools/tests/pilot/look.mjs --list`, phase times of a scripted flight: `phases.mjs`.
