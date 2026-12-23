/** Hands out the GPU time that a frame has for compressing pictures: tiles of the photo first, they are where the camera is, then full images. */
import type { Finer } from './assets';
import type { Engine, FrameInfo, Module } from './engine';
import type { Photo } from './photo';

/** Milliseconds per frame: in flight, on the title screen, where nothing moves fast, and when nobody plays: behind the loading screen and for the tools. */
const WORK = 1.5;
const TITLE = 3;
const WARM = 12;

export const streaming = (photo: () => Photo | undefined, finer: Finer, still: boolean): Module => ({
  name: 'streaming',
  prepare(_: Engine, f: FrameInfo) {
    const all = f.warm || still ? WARM : f.state.phase === 'title' ? TITLE : WORK;
    let ms = all;
    for (const s of [photo(), finer]) if (s) ms = s.encode(f.encoder, ms, ms === all);
  },
});
