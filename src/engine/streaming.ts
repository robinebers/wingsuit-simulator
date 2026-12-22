/** Hands out the GPU time that a frame has for compressing pictures: tiles of the photo first, they are where the camera is, then full images. */
import type { Finer } from './assets';
import type { Engine, FrameInfo, Module } from './engine';
import type { Photo } from './photo';

/** Milliseconds per frame, and behind the loading screen. */
const WORK = 1.5;
const WARM = 12;

export const streaming = (photo: Photo | undefined, finer: Finer): Module => ({
  name: 'streaming',
  prepare(_: Engine, f: FrameInfo) {
    const all = f.warm ? WARM : WORK;
    let ms = all;
    for (const s of [photo, finer]) if (s) ms = s.encode(f.encoder, ms, ms === all);
  },
});
