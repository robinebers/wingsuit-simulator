# LOOK: what the real place looks like

Version 3, measured. Art direction for terrain, sky, clouds, forest, water, pilot, lighting, post and camera.
Photos: `$S/reference/` with `index.md` (133 pictures, codes like **V04**; never shipped). Start with **R01 to R17**: frames of one real wingsuit flight from
3,842 m over glacier, rock, forest and gorge to a parachute landing. That video is the bar.

**Corrected in version 3 (17:08 and later). If you used one of these before, check it again:** haze percentages and sky brightness from the Jungfraujoch (chapters 2, 3), snow against rock (5), gneiss colour (6), width of the Staubbach
mist (8), forest against meadow (9), rock in sun against shade (1).

**[M]** measured in photographs, **[C]** calculated, **[L]** literature. For 22 photos the camera pose was solved against the survey data (good to about 0.2°, checked with
the moon), so distance, slope, shadow and sun of every pixel are known. Absolute light comes from the exposure data, plus or minus 0.4 stops.

## 0. Numbers and how to check your work

- **Display** = sRGB 0..255 in the finished picture. **Scene** = light before any tone curve (kcd/m², or ratios).
- Cameras do not show `sRGB(scene)`: they expose about 1 stop under and lift the middle. Display-linear 0.18 is scene 0.10 of clipping, 0.52 is 0.26, 0.75 is 0.46,
  0.89 is 0.65, 0.975 is 0.86 [L]. The top third of the display range holds more than a stop of highlights.
- **One exposure per frame.** Snow, rock, meadow, forest and shade keep their physical ratios. Do not brighten a material so that it "reads".
- **Same yardstick for our frames:** `$S/env/look/bin/python -I tools/tests/look/render_stats.py $P $S <out dir> --only 7,11` renders hero cameras in clear weather and prints
  colour and light per material, sun or shade and distance, in the same units as below. `heroes.py` puts all 12 hero shots next to their references.

### Light levels in July, sun 38 to 50° high [M: G06 G07 G08 W02 W03 T04 G09]

| Surface | kcd/m² | Against sunlit meadow |
|---|---|---|
| Sunlit snow, 3,000 to 4,100 m | 18 to 22, facing the sun up to 28 | 8 |
| Clean cream limestone, west wall in morning sun | 6 to 7 | 2.7 |
| Dark upper rock (Schwarzmoench, Jungfrau flanks) | 2.8 to 4.8 | 1.5 |
| Meadow | 2.0 to 2.6 | 1 |
| Spruce slope at 2 km | 0.9 to 1.2 | 0.45 |
| Rock in open shade at 1.5 to 2.5 km | 0.65 to 0.9 | 0.3 |
| Clear sky, 12 / 20 / 28 / 32° above the horizon, 90 to 130° from the sun | 5.8 / 4.7 / 3.5 / 2.4 to 3.1 | 2.5 to 1.2 |
| Clear sky steeply above the wall edge, away from the sun | 1.2 to 1.4 | 0.6 |

Reflectance [M]: spruce canopy **0.03**, meadow **0.05 to 0.11** (0.2 in low evening side light, G09), dark upper rock **0.08 to 0.18**, cream west wall **0.25 to 0.30**, its blue-grey
skin 0.15 to 0.18, July snow **0.65 to 0.75**. Sun at normal incidence [C]: 112 klux at 4,000 m, 96 klux on the valley floor.

## 1. Sun and shade

- **Real:** shade is blue and always readable. The step from warm sunlit limestone to blue shaded limestone is the strongest colour contrast in the valley (V08).
- **Targets [M]:** same material, sun : shade in scene light

| | Ratio | Reference |
|---|---|---|
| West wall in frontal sun against wall in shade | **8.7 : 1** | V08 |
| Lit west wall against shaded east wall, 1.5 km of morning haze | 3.9 : 1 | V04 |
| Upper rock, sun 38 to 49° high | 5.4 to 5.7 : 1 | G07, G21 |
| Upper rock, sun 22° high | 3.6 : 1 | G09 |
| Snow, shaded side sees only blue sky | 12 : 1 | G04 |
| Snow, shaded side faces bright snow or cloud | 4 : 1 | G05 |

- Colour of light, red / green / blue: sunlit limestone 1.09 / 1 / 0.87, the same rock in shade **0.61 / 1 / 1.47** (V08).
- **Hue of blue shade:** limestone 206 to 208° (sRGB 50 74 92, 47 67 85, 32 50 65), snow 214 to 216° (43 74 122, 16 49 98). Over 22 solved photos from 8 cameras, 80 % of all blue shade and
  haze lies between **203 and 223°** (median 212°) and only 2 % above 228°; blue sky lies between 203 and 221°. Shade that turns violet is wrong.
- **Mistakes:** violet or navy shade; grey shade; shade 20 to 30 times darker than sun; black crevices; yellow sun at 36°.

## 2. Sky

- **Real:** at 3,500 to 4,200 m the top is deep blue, the horizon band thin and pale (S01, S09). In the valley the strip of sky between the walls is paler. Brightness rises steadily towards the horizon and
  towards the sun. **Sunlit snow and cloud are always clearly brighter than the blue sky next to them** (4 : 1 at 20° elevation).
- **Targets [M]:** July afternoon from 1,700 m, elevation 12 / 20 / 28 / 32°: sRGB 90 147 223, 70 133 213, 56 111 195, 50 104 189 (hue 214 to 217°, saturation 0.60 to 0.74).
  Light r/g 0.40 to 0.55, b/g 2.0 to 3.0. From the Jungfraujoch towards the sun (G10): 12.7 kcd/m² at 3°, 7.3 at 11°, 5.1 at 19°; 110° away from it (S04): 8.9 at 2°, 5.1 at 10°, 3.6 at 18°. From the summit (S01): horizon 118 144 184, at 11° 54 83 148.
- **Mistakes:** same blue everywhere; saturated cyan horizon; sky brighter than snow; vertical streaks or any structure that does not follow perspective: high cloud converges at the horizon and thins out overhead.

## 3. Distance and haze

- **Real:** dark things go first. Spruce and shaded rock turn blue within 2 to 3 km, snow stays white and only gets a little duller. Haze is a layer: from above 3,000 m the valley is veiled while peaks at the same distance stay crisp.
- **Clear day from altitude [M: S08, 2,970 m]:** land at 18 / 34 / 54 / 83 km has reached 35 / 59 / 76 / 88 % of the horizon sky, nearly the same in red, green and blue. That is one extinction of
  **0.025 per km** along paths from 3,000 m down to 700 m.
- **Distance is blue, not grey [M].** S04 and S05 look in the direction of our exit (yaw 332), from the Jungfraujoch, with two different cameras:

| Sunlit land at | S04, May | S05, October haze | S08, September | Saturation |
|---|---|---|---|---|
| 9 km (forest) | 47 91 132 | 100 131 167 | | 0.40 to 0.64 |
| 11 to 13 km | 95 121 158 | 126 148 183 | | 0.31 to 0.40 |
| 18 to 21 km | 83 127 170 | 141 177 217 | 70 117 159 | **0.35 to 0.56** |
| 47 to 54 km | 106 150 181 | 133 176 224 | 117 173 211 | 0.41 to 0.45 |
| 83 to 88 km | 116 157 185 | 147 185 232 | 129 185 221 | 0.37 to 0.42 |

- **Inside the valley, hazy evening [M: V05]:** **0.046 per km** (red 0.033, blue 0.047), about twice the value from altitude. Shaded spruce in scene light: 0.4 km 0.015, 1.2 km 0.033, 2.3 km 0.073, 3.7 km 0.088, 6 km 0.10 to 0.12, 8.4 km 0.14, with the horizon sky at 0.53.
- **Light added by the air per km near the camera [M], red / green / blue kcd/m²:** summer noon from 2,970 m, 48° from the sun 0.08 / 0.19 / 0.47 (S06, S07); morning inside the valley, 70 to 90° from the sun
  0.11 / 0.19 / 0.29 (V10, V11). At 5 km the air adds as much light as shaded rock has itself, at 8 km ten times as much as shaded spruce.
- **How spruce looks with distance** (V14, July, 70° from the sun): 3 km 31 59 83, 5 km 37 71 101, 7 km 54 95 130, 9 km 66 108 146, 14 km 88 134 177.
- **Into the sun** (V06, V02): walls at 1 to 3 km become flat shapes, 81 138 171 and 39 87 117, without rock detail.
- **Mistakes:** same fog colour in every direction; haze tinting things closer than 500 m; valley invisible from the exit; far ridges darker than near ones.

## 4. Clouds

- **Real:** hard, cauliflower outline on growing sides (C04, C06), torn veils where air mixes (C05, T01). Flat bases. In a cumulus field the gaps are as large as the clouds, and the dark forest shows through (C01, C02).
  Cloud shadows on the ground sell the scale (C09). On the side away from the sun the shadow of the mountain or pilot falls on the cloud, with a glory around it (C13).
- **Targets [M]:** sunlit top to shaded side **3.7 : 1** (C09, C10). Top to upper sky 2.6 : 1, to horizon sky 1.5 : 1, to forest seen from 3 km above 6.5 : 1 (C01). Ground in cloud shadow **3.3 times** darker than next to it (C09).
  Tops in display values 206 204 196 to 232 232 201, near ones 230 to 250 neutral white. Shaded sides 134 142 141 to 150 151 126: **light grey, not dark**.
- **Inside [M: C07]:** black suits in one formation keep 70 % and 30 % contrast: visibility about 50 to 70 m if the nearer one is 5 m away [C]. The white is even, with no sun disc, and slightly blue when exposed darker (122 134 158); brighter towards the sun.
- Weather model default: base 2,450 m, top 3,050 m. Cells 150 to 600 m wide [L].
- **Mistakes:** beige or grey tops; closed carpet instead of broken cells; no shadow on terrain; brown fog inside.

## 5. Snow and glacier

- **Real:** firn is smooth and matte with wind ripples; its shading follows every bump (G04, G11). Shaded snow is clearly blue. Rock islands, dirt lines and blue-grey ice in the lower fall (G02, G08). Seracs are layered blocks 10 to 40 m high with
  vertical breaks and dark cracks, blue only deep inside (G15). From 2 km the ice fall reads as fine white-grey relief, not as smooth dunes (G01, G02). G17 and G18 show our exact slope from a balloon.
- **Targets [M]:** sunlit snow 208 to 236 in all channels, difference between channels under 12 (G04, G06, G08). Shade see chapter 1. Snow : rock beside it in the sun = 3 : 1 to 4.2 : 1 (G06, G07, G08). Bare ice 0.3 to 0.5 of fresh snow [L].
- **Mistakes:** faceted, polygon-like crevasse walls; cyan game ice; clean snow line; snow on faces steeper than 60°; warm or beige snow at noon.

## 6. High rock

- **Real:** dark and broken, dusted on every ledge (G12, G13). Warm brown gneiss on top (G14), grey banded limestone below (G06, W09). Snow follows ledges and gullies, never an altitude line.
- **Targets [M]:** sunlit 2 to 4.5 km away 99 98 90 to 138 140 151; shaded 40 46 60 at 1.6 km, 47 68 110 at 4.6 km. Sunlit gneiss of the summit region (G14): 55 53 41 to 80 73 57, hue 41 to 51°, saturation 0.25 to 0.29, r/g 1.05 to 1.08, b/g 0.73 to 0.79.

## 7. The limestone walls

- **Real: two rocks in one wall** (W01, W02, V08). Exposed faces carry a **blue-grey weathered skin**; where an overhang keeps them dry, or a slab broke off, the rock is **cream to orange**. The borders between them are vertical and hard. Dark water
  streaks start at a ledge or crack and run straight down. Near the Staubbach the bedding is folded, so the lines run diagonally (W03). Ledges carry grass, bushes and single spruces.
- **Targets [M], light relative to clean cream rock in the same sun:**

| | Light | sRGB when exposed for the wall | Hue, saturation |
|---|---|---|---|
| Cream | 1 | 222 207 194, brightest 248 244 241 | 28°, 0.05 to 0.13 |
| Blue-grey skin | **0.60** | 125 128 138 (cream next to it 170 163 158) | 226°, 0.08 |
| Wet brown and ochre by the falls | **0.46 to 0.49** | 160 137 101, 159 144 125 | 35°, 0.21 to 0.37 |
| Dark streaks | **0.35** | 94 94 102, 126 119 119 | neutral |

- **Colour shares [M: W01, W02, W03, F02]:** 15 to 20 % of a sunlit wall and 65 % of a shaded one is blue-grey (blue above red), 21 to 46 % is cream (red more than 8 % above blue). The rest is neutral. A wall in one tint is wrong.
- **Structure [M, `structure.py`], contrast in stops for detail of a given size, up the wall / along it:**

| | 0.7 m | 1.5 m | 3 m | 6 m | 12 m | 25 m |
|---|---|---|---|---|---|---|
| Four real walls | 0.14 to 0.21 / 0.11 to 0.19 | 0.16 to 0.19 / 0.12 to 0.19 | 0.14 to 0.20 / 0.12 to 0.18 | 0.12 to 0.18 / 0.12 to 0.17 | 0.09 to 0.14 / 0.10 to 0.15 | 0.08 to 0.10 / 0.07 to 0.12 |

- So contrast is strongest from 1 to 6 m, and **changes up the wall are as strong as changes along it, usually stronger**. The strong shapes are curved overhangs with black shadow under them (5 to 20 m wide) and folded bedding, not vertical lines (W02 left and right of the
  fall). Dark streaks are 1 to 3 m wide, start under an overhang and end after 10 to 40 m [estimated from W02, scale from the fall].
- **Mistakes:** the aerial photo stretched down the wall; streaks everywhere at one strength; one even beige; no overhang shadows; blur in the texture itself.

## 8. Waterfalls

- **Real:** the Staubbach leaves the lip as a white rope 2 to 4 m wide, frays into comet-shaped bursts after 60 to 100 m, and arrives as mist 10 to 20 m wide [M: W02], wider when the wind pulls at it (F01). The Muerrenbach is different: braided strands that slide
  over wet rock and split (F02, F03). The rock around both is wet, dark and ochre far beyond the water.
- **Targets [M: W02, W03]:** water against the cream wall beside it: lip 0.87, upper half **0.93**, lower half **0.69** (rock shows through). Colour neutral to slightly blue (201 198 204). In front of shaded rock it is the brightest thing.
- Survey: Staubbach lip (-2240, 1105, -2946), foot (-2211, 830, -2944). Bursts reach 35 to 45 m/s, mist 8 to 12 m/s [C].
- **Mistakes:** one even white band; opaque to the bottom; no mist; dry pale rock behind it; F06 is a 3 s exposure, do not copy its silk.

## 9. Forest

- **Real:** the darkest natural surface in the valley. Pointed crowns of uneven height, lit side against near-black gaps (R11, R14, T03, T04). Single dead grey trees. Beech, maple and larch are lighter and yellower and sit along edges, streams and the wall rim (W03).
- **Targets [M]:** spruce slope against meadow 0.39 to 0.50 (V04, G21), against the lit wall 0.33 (V04), in scene light. Spruce at 1 to 2 km: 49 63 44 to 64 68 64, hue 95 to 125°, **saturation under 0.30**. Broadleaf 70 107 34 to 118 143 85, hue 86 to 90°, saturation 0.4 to 0.68. In action camera footage near conifers in the sun are yellower: 96 105 38, hue 68° (R11).
  **Closed canopy: what you see between the crowns is darker than the crowns** (T04, M04, R16), never pale ground. Sunlit ground shows only in real clearings with a clear edge.
- **Mistakes:** bare green slopes where there is forest; one height; round crowns; saturated or blue-green; soft carpet in the distance.

## 10. Meadow and valley floor

- **Real:** strips of different age: deep green, yellow-green, straw (M01). Yellower and brighter when you look towards the sun. Paths, fences, barns, single maples and the pilot's own shadow give scale (**R09**).
- **Targets [M]:** lit meadow hue **62 to 85°**, saturation 0.41 to 0.65: 114 144 51 (W02), 146 171 72 (M01), 141 159 94 (V08). Mown strips hue 54°, 1.2 to 1.6 times brighter. Alpine meadow at 3 km 103 113 85. Shaded meadow: hue 106° from the ground (V04), bluish 188° through 800 m of air (V08).
  Grass near the lens in full sun is bright: 191 198 113 (R17).
- **Mistakes:** hue above 95° in the sun; blue-green or black meadow; one even colour.

## 11. Villages

- **Real:** timber burnt almost black (50 34 16), white plaster base (206 202 213), brown-grey roofs from the air (118 116 90 to 140 136 110, M02) that shine grey at a flat angle (161 159 164, M05), some red tile. Wide eaves with deep shade, flower boxes, gables towards the valley (M02, M04, M05, M06).
- **Mistakes:** orange wood; roofs of one colour; no eaves shadow; houses without gardens, paths and parked things around them.

## 12. Pilot and parachute

- **Real:** the suit is a tight, ribbed air mattress with visible seams, prints and flutter only at trailing edges (A10, C04). Colours stay saturated in the sun. Against the sun the pilot is almost black (11 8 5 in A06, 19 18 9 in C02) while the landscape keeps its exposure.
  At low height the **sharp black shadow of the pilot runs over the ground** (R09). Canopy fabric is lit through from above, cells and ribs visible (P01, P03).
- **Mistakes:** plastic shine; pilot lighter than the scene allows; no shadow on the ground; loose cloth.

## 13. The camera

- **Tone [M]:** percentiles of the finished frame (1, 5, 50, 95, 99 %)

| | p1 | p5 | p50 | p95 | p99 | clipped |
|---|---|---|---|---|---|---|
| Real wingsuit video (19 frames) | 1 | 14 | 144 | 253 | 254 | 4 to 31 % |
| Wingsuit stills (16) | 12 | 25 | 132 | 219 | 239 | 0.3 % |
| Valley, good cameras (15) | 13 | 34 | 116 | 228 | 249 | 2 % |
| High mountain, good cameras (14) | 20 | 40 | 119 | 225 | 238 | 0.5 % |
| **Our target in sun** | **3 to 12** | **15 to 30** | **115 to 145** | **225 to 248** | **at least 240** | **0.5 to 5 %** |

- Black level in haze and wet air: V05, V10, V12, V16, M09, T01 still have p1 between 3 and 22. Only V02, against the morning sun from high up, sits at 48.
- **Motion [M: R10 and its neighbours]:** a few metres above the bushes the picture moves **60 to 130 px per frame** (1,920 px wide, 48 fps) but is blurred by only **2 to 3.5 px**: the shutter was open 1/500 to 1/2000 s. Real sunlit footage is sharp and jumps.
  The client wants massive blur, which is the look of an ND filter: keep it physical, **1/120 to 1/60 s**. That gives 25 to 100 px near the lower edge of the frame in a skim, 0.4 px for a wall 2 km away.
- Blur length in px at 1,920 wide and 90° horizontal view: 960 · v · t / d for motion across the view. At 55 m/s and 1/60 s: 59 px at 15 m, 18 px at 50 m, 4 px at 200 m [C]. A fixed camera has **no** blur. The horizon and the pilot stay sharp.
- **Lens:** wide setting 118° × 69°, close to equidistant: r = f · θ with f = 0.485 × image width [L]. Corner falloff at most 30 % of the light [M, upper bound]. The horizon bends when it leaves the centre (R04, C03).
- **Sun in frame:** a blown disc with a wide soft glow over a tenth to a third of the width when the lens is dirty or the air is hazy (R03), small and clean at altitude (A06), one or two round pink ghosts opposite the sun (A09). Starburst only with small apertures (C11).
- **Mistakes:** frame that never reaches white; lifted grey blacks; blur in still views; flare without a sun; heavy vignette; grain in daylight.

## 14. The 12 hero shots

Default sun 128° / 36° (the `sunny` preset brings its own, 234° / 41°), weather `broken` (cloud base 2,450 m, top 3,050 m). World frame; yaw clockwise from north, pitch up, vertical field of view. Machine-readable in `tools/tests/look/heroes.json`.

| # | Shot | Position | Yaw, pitch, fov | References | What must be right |
|---|---|---|---|---|---|
| 1 | Exit ledge | 2163, 4046, 2591 (behind the pilot) | 333, -13, 70 | R02 S02 S04 | You stand in the mountain's own blue shade; cloud field and valley in full sun below; deep sky |
| 2 | First drop | 2110, 3880, 2400 | 325, -32, 80 | R04 R05 G04 | Snow and rock in blue shade against the sunlit slope, hard shadow edge |
| 3 | Glacier | 1690, 3247, 1727 | 350, -26, 65 | G02 G08 G15 | Layered seracs, dirt lines, blue cracks, no facets |
| 4 | Above the clouds | 900, 3500, 1700 | 318, -24, 75 | C01 C04 C09 | Broken white cells with flat bases, dark valley in the gaps, shadows on the ground |
| 5 | Inside the cloud | -350, 2750, 1350 | 315, -15, 80 | C07 C05 C10 | Bright even white, 50 to 70 m visibility, shapes fading in |
| 6 | The reveal | -1500, 2300, 900 | 338, -24, 80 | V04 V07 C05 | Veil tears open: lit west wall, green floor, blue east side |
| 7 | Wall proximity | -2465, 1231, -270 | 342, -6, 75 | W01 V08 W02 | Two-rock pattern, streaks, ledges, cracks at 15 m; far end sharp |
| 8 | Waterfall pass | -2060, 985, -2870 | 293, 0, 80 | W02 W03 F02 | Sunlit wall, white rope into mist, wet ochre rock |
| 9 | Treetop skim | -2754, 1691, -808 | 20, -18, 70 | R10 R11 R14 | Dark pointed crowns with black gaps, streaking below, sharp far away |
| 10 | Village | -2560, 1880, 120 | 242, -22, 60 | M02 M04 M07 | Muerren on its terrace: roofs, gardens, forest, cliff edge |
| 11 | Canopy flight | -2400, 1150, 900 | 8, -10, 75 | R16 V04 V10 | Slow and sharp, lit west wall, haze layers northwards |
| 12 | Landing | -2531, 893, 1726 | 8, 6, 70 | R17 V15 M01 | Single grass blades, yellow-green meadow, walls towering |
