/** Loading that can wait until the first picture is on screen: one job after the other, in the order in which they were given. */
import type { Engine } from '../engine';

const jobs: { name: string; run: () => Promise<void> }[] = [];
let started = false;
let working = false;

/** Jobs that are not done yet. For the tools that wait until everything is there. */
export const pending = (): string[] => jobs.map((j) => j.name);
(globalThis as Record<string, unknown>).__pending = pending;

export function later(name: string, run: () => Promise<void>) {
  jobs.push({ name, run });
  if (started) void work();
}
/** main.ts calls this when the first picture is on screen and all modules have joined. */
export function startLater() {
  if (started) return;
  started = true;
  void work();
}
async function work() {
  if (working) return;
  working = true;
  await nextFrame();
  while (jobs.length) {
    try {
      await jobs[0].run();
    } catch (e) {
      console.error(`[${jobs[0].name}] could not be loaded:`, e);
    }
    jobs.shift();
  }
  working = false;
}

const SLICE = 1 << 20;
/** Frames do not come while the page is hidden, but the loading goes on. */
const nextFrame = () => new Promise<void>((done) => {
  const t = setTimeout(done, 100);
  requestAnimationFrame(() => { clearTimeout(t); setTimeout(done); });
});
/** Fills a buffer without anybody noticing: a little in every frame. */
export async function uploadSlowly(eng: Engine, buffer: GPUBuffer, offset: number, data: ArrayBufferView<ArrayBuffer>) {
  for (let at = 0; at < data.byteLength; at += SLICE) {
    eng.queue.writeBuffer(buffer, offset + at, data.buffer, data.byteOffset + at, Math.min(SLICE, data.byteLength - at));
    await nextFrame();
  }
}
