# Jungfrau wingsuit

A wingsuit flight from the Jungfrau into the Lauterbrunnen valley, in the browser. Real survey terrain, own WebGPU renderer, original soundtrack.

Needs desktop Chrome on an Apple Silicon Mac, M3 or newer with a Pro or Max GPU recommended.

```
pnpm install
pnpm dev                      # development
pnpm build && pnpm preview    # finished version, http://localhost:4173
```

| Key | |
|---|---|
| Space | jump, then parachute |
| W A S D or arrows | steer |
| Shift | go faster |
| Scroll, pinch, + and - | zoom |
| C / M | camera / sound |
| Esc | pause |
| R / T | restart / change spot (T from pause or after a flight) |

On the title screen, left and right choose the spot, up and down the weather. `?weather=storm` and `?auto=expert` (a scripted flight) work in the address.

Data sources and licences: `docs/credits/`. How it is built: `docs/ARCHITECTURE.md`. Measuring tools: `docs/TOOLS.md`.
