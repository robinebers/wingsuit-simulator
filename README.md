# Jungfrau wingsuit

A wingsuit flight from the Jungfrau into the Lauterbrunnen valley, in the browser. Real survey terrain, own WebGPU renderer, original soundtrack.

Runs in Chrome and Safari on a Mac with Apple Silicon. A GPU that cannot fill every beat of the display gets fewer pixels, never less scenery. Safari on an
iPhone gets touch controls and the same picture, but needs a GPU that reads BC textures (`src/engine/gpu.ts` lists what is required). It has been tried in Safari's
engine on a Mac so far, not on a phone.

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

On a phone, drag to steer, pull down to flare, push up to dive. Buttons for everything else appear when they are needed.

On the title screen, left and right choose the spot, up and down the weather. `?weather=storm` and `?auto=expert` (a scripted flight) work in the address.

Data sources and licences: `docs/credits/`. How it is built: `docs/ARCHITECTURE.md`. Measuring tools: `docs/TOOLS.md`.
