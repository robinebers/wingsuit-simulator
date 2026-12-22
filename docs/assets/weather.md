# Weather

What the air does during a flight, everything that falls out of it, and what it leaves on the ground. No asset files: the
snowflake pictures are grown on the GPU at start, everything else is computed.

| File | Content |
|---|---|
| `src/game/weather.ts` | presets, the stories of `auto`, showers, new snow and wetness over time, lightning. Writes `state.weather` |
| `src/game/wind.ts` | the wind for physics and sound, CPU twin of the shader functions |
| `src/render/weather/api.wgsl` | wind, showers, light of a flash, new snow and water on surfaces. Include `shaders/weather.wgsl` |
| `src/render/weather/fall*.wgsl`, `fall.ts` | falling snow and rain near the camera |
| `src/render/weather/bolt.wgsl`, `bolt.ts` | the visible channel of a strike |

## Presets and stories

`?weather=<id>` or `__wing.setWeather('<id>')`: `sunny`, `broken`, `flurries`, `snow`, `storm`, `clearing`, `golden`. A preset is a set of
targets that fit together physically, plus a sun position. The sun is set once when a preset starts at once, so
`__wing.setTime()` afterwards still wins. A soft change (`set(id, false)`) never moves the sun.

`auto` (the default) picks one of eight stories per run, `auto:3` a certain one. A story blends presets while the pilot flies, its clock
starts with the jump. The first visit always gets story 0: glittering snow in the sun on the summit, a broken deck below, a rain-washed
valley. Later runs count upwards (localStorage key `wing.weather.runs`), a new run begins when the pilot is back on the ledge.
The same seed and the same flight give the same weather.

Each story has wishes: how much should fall at a place at a moment. From the endless shower field the controller picks the piece of sky
that fits them best. That is how the squall stands where the pilot flies out of it, and how a sunlit shower stands exactly where the
rainbow belongs.

## The shower field

`precipitationAt(abs)` is a pure function of position and `frame.weather`: two octaves of noise in the drifting air mass, cut at a
threshold that follows `precipitation`. Cells are 1 to 3 km wide. Below the cloud base the shafts lag behind the cloud, weak showers dry
up on the way down, storm cells reach far above the layer. The value is proportional to extinction: 1 is about 550 m of sight in snow and
3 km in rain. `showerAt(p, drift)` is the strength of the cloud above, for the sky module.

`state.weather.precipHere` is `precipitationAt` at the camera, plus ice crystals above the layer when high thin cloud is around. Those are
far too few to dim a view, but against the light every one of them sparkles.

Everything rides on `weather.drift`, never on `time * windSpeed`: a pattern multiplied by the clock would race when the wind changes.
`drift` starts tens of kilometres away from zero, that is the seed. Use it in noise coordinates only as `position - drift` (or a multiple of
`drift`), and never rotate that difference by the wind direction.

## Wind

`windAt(abs, time)`: mean wind with travelling gust fronts of about 60 m and eddies of 13 m, faster over crests, sheltered and unsteady in the
lee, along the axis inside the valley, up the windward and the sunny slopes. It needs 8 height texels and 8 hashes, so evaluate it once per
instance where you can. `openWindAt` is the same without terrain for half the price. For motion vectors evaluate it at
`frame.time - frame.dt` too. In TypeScript `openWindAt` has the signature of the sim's `WindField`; the sim bends the air itself, so it wants
this one and not `windAt`.

## Lightning

Pauses of 12 to 40 s, then one flash or a cluster of two or three, mostly 3 to 10 km away, one in eight close by. Seconds before a flash the
wind rises and the cloud above the valley thickens. `state.weather.lightning` is the mean brightness of the flash during this frame, so no
stroke falls between two frames. `lightningPos` at the cloud base means a strike to the ground with a visible channel, higher up a flash
inside the cloud. Strikes prefer places in front of the camera with a free line of sight. An event `{ type: 'lightning', pos, energy }` is
raised in `weather.update()`, before the sim runs, so events must be cleared at the end of a frame. Light surfaces and air with
`lightningAt(abs)`.

## Falling snow and rain

Three boxes of particles nested around the camera (10, 38 and 140 m, 124,000 particles). Each box repeats endlessly through the world, so a
flake stays where it is in the air while the camera flies past. A compute pass moves them with `windAt`, small eddies, sinking speed by size
and flutter, culls them and lights them once each. Cold air has small dry crystals, near the freezing level flakes clump, grow, melt and
turn into rain. A particle is drawn along its true path during the exposure (`exposureTime()` of post), and its light is spread over that
path. A resting camera uses a shorter exposure for flakes, otherwise they would never look like flakes.

## Surfaces

`applyWeather(surface, abs, dist)` is called once per pixel by the deferred resolve. New snow lies by height (a ragged line, lower in the
shade), slope, wind (blown off crests, gathered behind them) and ground: ledges in rock keep a white line, stones stick out until enough has
fallen, forest floors get less. Water darkens porous ground, runs down walls in streaks and collects in puddles on asphalt, gravel and rock.
Snow and wetness gather while it falls and go again in sun and wind.

## Tests

| Command | Checks |
|---|---|
| `node tools/tests/weather/model.mjs [--map out.png]` | smooth values, same seed same weather at any frame rate, lightning schedule |
| `node tools/tests/weather/twins.mjs` | WGSL and TypeScript formulas agree on 4096 points per preset |
| `node tools/tests/weather/look.mjs` | presets from fixed cameras or on a flight, `--amount` forces what falls, `--flash 2600,-14` places a strike |
| `node tools/tests/weather/story.mjs --seed 0` | a whole run from ledge to meadow as a contact sheet |
| `node tools/tests/weather/cost.mjs`, `surface-cost.mjs` | GPU time of falling snow, and of `applyWeather` alone |
