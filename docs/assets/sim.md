# Simulation

How the game plays: physics, controls, cameras, game flow, scripted flights. Everything in `src/sim/`, exits in
`public/world/exits.json`, types in `src/game/exits.ts`. The sim writes `GameState`, everybody else reads it.

```ts
const sim = await createSimFromEngine(engineWorld, canvas); // loads exits, ropes, cliffs, trees, buildings; missing files are skipped
sim.update(realDt);                 // once per frame, after weather.update()
sim.reset('silberhorn');            // stand on an exit (title)
sim.playAutopilot('expert');        // scripted flight, '' gives the controls back
sim.onWeather = (step) => {};       // up / down on the title
sim.onMute = () => {};              // M. Without it the sim flips state.muted
```

`createSim(new SimWorld({ heights, trees, buildings, cables }), input)` runs without a browser. `events` and `camera.cut` are only
raised here; the caller clears them after each frame.

The title does not wait for the trees and the houses: none is near the two high exits. `sim.obstacles` resolves when they and the parachute are
there and can be drawn. Whoever presses Space, picks Mürren or asks for a scripted flight before that gets it in the first frame after it
(`state.hint` is `wait` until then), unless a reset or `playAutopilot('')` cancels it. A file that fails is skipped. With `?still` the simulation
has them from the start.

For the console and tools: `__sim.skip(40)` jumps 40 seconds ahead, `__sim.spawn({ x, y, z, heading, speed, dive })` starts in mid-air,
`__sim.rig.mode = 'helmet'`.

## Time

Physics, controls and cameras run in fixed steps of 1/240 s. A frame only blends the last two steps, so 30, 60, 120 and 144 fps give the
same flight to the last digit. `phaseTime`, `stats.airtime` and the physics use simulated time, which slows to 0.2 for 0.9 s of real
time at the push-off and snaps back. `state.time` and `state.dt` are real time.

## Phases

`title` → Space → `countdown` (events 3, 2, 1, one per second) → `exit` (event jump, about 4 s, event pressurized) → `flight` → Space →
`deploy` → `canopy` (event canopyOpen) → `landed` or `crashed`. R goes back to the countdown from anywhere, also while paused.
`landed` lasts until R. A fatal impact ends the flight on the spot: velocity zero, `camera.cut`, and a still, wide view of the place with the
horizon in frame (one metre of drift in 24 s). The pilot is not meant to be drawn in `crashed`. R, Space or Enter start again from 0.8 s after the impact.

Root frame: origin at the pelvis, 0.98 m above the soles. Until the push-off the root is upright (only heading). In the exit it pitches
down with the falling body while the clip goes from standing to lying. Under the parachute +Y points along the lines to the canopy, so
the canopy can hang rigidly on the root.

## Suit

Six degrees of freedom: 85 kg, 2.0 m² (1.2 m² tucked), standard atmosphere, lift and drag from angle of attack including separation,
side force, induced drag with ground effect, suit pressure that follows the flow, g limit of the arms (3.6 g). The pilot is part of
the loop: stick input sets the attitude the pilot holds, moments grow with dynamic pressure. All numbers are at the top of
`wingsuit.ts`.

| Steady flight at 2,000 m | km/h | sink m/s | glide |
|---|---|---|---|
| hands off | 185 | 16.0 | 3.05 |
| gentle pull | 133 | 12.6 | 2.74 |
| full pull | 115 | 12.5 | 2.36 |
| push | 284 | 52 | 1.14 |
| tuck | 290 | 56 | 1.03 |
| tuck and push | 323 | 84 | 0.36 |

- Exit, hands off: 95 m down and 34 m out after 5 s, 166 / 106 m after 8 s, 239 / 229 m after 12 s. Suit pressurised after 3.7 s.
- Dive from 4,000 m: 280 km/h after 9 to 11 s, top 331 km/h. Best flare: 34 m of height from 266 km/h.
- Turns at 2,000 m: 35° bank 7.7°/s, 52° 14.7°/s with 157 m radius, 66° 31°/s with 47 m radius while speed and height drain.
- 45° of bank after 0.38 s, full reversal 0.9 s.
- Soft protections: slow means a lower angle limit, so pulling never leads into a stall for long. If nothing is pushed and the ground
  comes up, the body flares by exactly what is needed (`Pilot.danger`). Hands off, a small reflex damps porpoising.

## Air

`src/game/wind.ts` (weather) is the one wind field. `air.ts` adds what only the pilot notices: head-on wind turns up along close walls,
and three sizes of eddies that grow with wind, rock, crests, lee, cloud and storm. Only half of the wind above 8 m/s pushes the pilot,
otherwise nobody could reach the valley in a storm. The start is a lull that fades within 24 s.

## Parachute

22 m² seven-cell. Throw to open: 4.1 s and 57 m from cruise with 3.5 g, 3.3 s and 118 m from 317 km/h with 8.1 g, which tears cells
(`canopyDamage`): it sinks faster and turns by itself. Below about 70 m it does not finish in time. Full glide 35 km/h and 4 m/s down.
Braking 2 to 4 m above the ground gives a soft landing; hands off the pilot brakes late and lands hard but safe.

## Contact

`nearest()` measures to the ground, tree cones (shrubs left out), oriented building boxes and capsules of ropes and pylons. The body is
an ellipsoid of 1.7 x 0.4 x 1.9 m, so a flat pilot can pass much lower than a banked one. Contact is found by moving the free distance,
so nothing is ever stepped over. Where `cliffs_sdf.bin.gz` has data (`cliffs.ts`), the distance field is the rock and the height raster is
ignored, so one can fly under an overhang. `ground(x, z, y)` gives the first ground below a height. Outer twigs only whip (camera kick). Snow and ice below 5.5 m/s into the slope: a belly slide
(`sliding`), which can lift off again. Under the parachute trees up to 17 m/s and roofs up to 9 m/s are survivable.

## Controls

| | Keyboard | Gamepad | Touch | Mouse, trackpad |
|---|---|---|---|---|
| exit, weather | left/right, up/down | D-pad | tap a place or the weather | |
| bank, toggles | A D, arrows | left stick | drag left or right | |
| pull, flare / dive | S / W, arrows | left stick | drag down / up | |
| jet | hold Space | hold A | hold Boost | |
| fast, slow | hold Shift, X | RT, LT | hold Fast, Slow | |
| barrel roll | Q, E, two taps on A or D | X, LB | Roll, to the side of the turn | |
| start | Space, Enter | A | tap | |
| parachute | F | D-pad down | Parachute | |
| camera, restart | C, R | Y or RB, B | Camera or Restart in pause | |
| pause, resume | P or Esc | Start | Pause, Resume | click to resume |
| mute | M | | Sound in pause | |
| back to the title | T | X | Change spot in pause or after a flight | |
| camera distance | + and - | | pinch | wheel, two-finger scroll, pinch |

A tap on a key is a small correction, a held key asks for more over two seconds. On glass each thumb starts from neutral
where it touches down. At 64 points it asks for everything, beyond that the centre follows it. Lift to let go.

## Rings and arcade wings

People fly with `arcade.ts` after the wingsuit of Riders Republic: the stick points the path itself. `?wings=real`, scripted flights and every `Sim`
without `arcade: true` keep the forces of `wingsuit.ts`. The body still takes the attitude such a path would need, so poses, camera and sound follow.

- **Wings**: normal 205 km/h, swept 350, spread 120. A dive buys the climb after it.
- **Letting go**: without a hand on the stick the path keeps its direction and eases back to the glide (below 1.9 g), it never jumps.
- **Jet**: two turbines on the pack that need a moment to spool up. 5 s of fuel, faster and steeply up. A ring puts 7 % back, one through the middle 14 %.
- **Rings** (`course.ts`, `rings.ts`): one course per exit. A ring gives 250 points, 500 through the middle, more for every one in a row, a kick forwards
  and a step on the multiplier (up to 10). A missed one costs two steps. All of them: 5000 on top.
- **Kinds of gates**: orange ones, green ones that swing sideways, small golden ones for three times the points and 40 % fuel, blue ones that fill the
  tank and shoot forwards, and the chequered last one.
- **Combo**: flying within 30 m of anything, near misses and rolls add points. After 4 s without any of it, with the last ring, the parachute or a
  landing it counts times the multiplier. A crash or a scrape loses the multiplier, the bare points count.
- **Scrapes**: a graze throws the pilot off the ground again, anything steeper is the end.

`node tools/tests/sim/write-rings.mjs` lays the courses along the scripted lines, `rings.test.mjs` flies them with a bot.
Drawn by `src/render/life/props.*` (gates, drones, turbines), `rings.*` (their light, confetti) and `wake.*` (trails, streaks, flame), display `src/ui/combo.ts`.

## Cameras

- **chase**: a second wingsuiter. Follows the path, not the body, reacts late to accelerations, leans 42 % of the bank, drops back from
  3.2 to 4.6 m and opens from 61° to 80° with speed, looks into the turn, climbs over rising ground instead of cutting into it.
- **helmet**: on the helmet, holds the horizon better than the shoulders, 74° to 90°.
- **cinematic**: picks shots from the coming path: fixed cameras on ground and walls that pan along, telephoto, drone, front, wing, boot, top.
- **title**: the views in exits.json. **countdown**: one cut per second. After a parachute landing it cuts to the front.

The zoom (0.5 to 3, `rig.zoom`) scales the whole chase arm and opens the helmet lens a little. It stays for the session.
Every camera keeps off ground, trees, houses and cliffs.

Shake is rotation from turbulence, dynamic pressure and stall, plus damped kicks from near misses, openings and impacts.

## exits.json

`start`, `exits[]` (`id`, `name`, `about`, `x`, `z`, `y` ground, `heading` in degrees from north, `views[]` title cameras), `landings[]` (free meadows with
measured radius). `tools/tests/sim/find-exits.mjs` finds places where the real start arc clears the rock with three push-offs and ±12°.

| Exit | Elevation | Drop after 5 / 20 / 150 / 400 m |
|---|---|---|
| jungfrau | 4,040 m | 28 / 111 / 340 / 644 |
| silberhorn | 3,694 m | 31 / 84 / 240 / 444 |
| muerren | 1,590 m | 17 / 120 / 555 / 776 |

## Scripted flights

`?auto=<name>`. They steer at a point on a planned path with the player's body, limits and air. When wind makes the end unreachable they
choose another meadow in time. Any clear input takes over.

| Name | Also | From | What |
|---|---|---|---|
| `expert` | base, full, glacier, gorge | Jungfrau | along the edge of the mountain's shadow, 15 m over the glacier at 270 km/h, through the Trümmelbach gorge |
| `valley` | long, glide | Jungfrau | the long glide over Wengernalp to the lip of Staubbachfall |
| `slabs` | silberhorn | Silberhorn | limestone slabs at 12 m, under the cable car ropes to Mürrenbachfall |
| `wall` | proximity, falls | Mürren wall | 13 m from the rock past Buchenbachfall |
| `trees` | forest, treetops | Jungfrau | 1.8 km of treetops above Wengen, then out over Lauterbrunnen |

New lines: draw a track in `plan-lines.py`, then
`node starts.mjs s.json && python plan-lines.py public/world s.json plan.json && node write-lines.mjs plan.json && node lines.test.mjs`.

## Tests

In `tools/tests/sim/`, plain node, together about a minute: `world.test` (queries against brute force), `polar.test`, `controls.test`, `canopy.test`,
`lean.test` (the halved heights of phones), `physics.test` (frame rates, 430 shots at walls, trees, roofs and ropes, state contract, cost), `lines.test` (65 scripted flights in five weathers),
`rings.test` (ring courses, wings, jet), `players.test 40` (simulated beginners), `flow.test` (crash, restart, pause, zoom), `cliffs.test`. `look.mjs`, `strip.mjs` and `ends.mjs` take pictures in
the real engine. The worker pool uses 3 threads, `WORKERS=1` for less.
