/**
 * Brings in the images whose small versions the first picture was drawn with. They are downloaded and decoded in the workers in order of need,
 * and compressed a slice per frame into the finest mips of the textures that are already in use. When a set is complete it fades in: its
 * owner looks it up with a sampler whose `lodMinClamp` falls to 0, so no shader has to know.
 */
import type { Engine, FrameInfo, Module } from '../engine';
import { GradualEncoder, type GradualOptions, type Place } from './gradual';
import { pool, type Strips } from './pool';
import { AssetError } from './fetch';

/** Decoded images that wait for the GPU. */
const AHEAD = 2;
/** GPU time per frame, milliseconds. */
const WORK = 1.5;
/** Mips per second. */
const FADE = 1.5;

/** Images that belong together. */
export interface FinerSet {
  /** Sets with a lower number come first. */
  order: number;
  /** Mip of the small versions. It and the coarser ones stay as the small files have them. */
  mip: number;
  /** The finest mip that may be looked up from now on, in every frame of the fade. Before the first call that is `mip`. */
  onFiner: (mip: number) => void;
}

interface Picture { url: string; options: GradualOptions & { size: [number, number] }; texture: GPUTexture; to: Place; set: FinerSet }

/** Loads a picture for GradualEncoder and checks its size. */
export async function loadStrips(url: string, [w, h]: [number, number], o: { signal?: AbortSignal; onBytes?: (n: number, total: number) => void } = {}): Promise<Strips> {
  const picture = await pool.run<'strips'>({ kind: 'strips', url }, o);
  if (picture.width === w && picture.height === h) return picture;
  for (const s of picture.strips) s.close();
  throw new AssetError(url, `The image has ${picture.width} x ${picture.height} pixels instead of ${w} x ${h}`);
}

export class Finer implements Module {
  readonly name = 'finer textures';
  private waiting: Picture[] = [];
  private loaded: { p: Picture; strips: Promise<Strips> }[] = [];
  private left = new Map<FinerSet, number>();
  private fading = new Map<FinerSet, number>();
  private encoder?: GradualEncoder;
  private kind = '';
  private busy = false;
  private warm = false;

  constructor(private device: GPUDevice) {}

  /** Sets that are not completely in use yet, except behind the loading screen, which must not wait for them. One with a broken image stays small. */
  get pending() { return this.warm ? 0 : this.left.size + this.fading.size; }

  add(p: Picture) {
    this.waiting.push(p);
    this.waiting.sort((a, b) => a.set.order - b.set.order);
    this.left.set(p.set, (this.left.get(p.set) ?? 0) + 1);
  }

  update(_: Engine, { dt, warm }: FrameInfo) {
    this.warm = warm;
    while (this.waiting.length && this.loaded.length < AHEAD) {
      const p = this.waiting.shift()!;
      const strips = loadStrips(p.url, p.options.size);
      strips.catch(() => {}); // handled when it is its turn
      this.loaded.push({ p, strips });
    }
    if (!this.busy && this.loaded.length) void this.compress();
    for (const [set, mip] of this.fading) {
      const now = Math.max(0, mip - dt * FADE);
      set.onFiner(now);
      if (now) this.fading.set(set, now);
      else this.fading.delete(set);
    }
  }

  prepare(_: Engine, f: FrameInfo) { if (!f.warm) this.encoder?.encode(f.encoder, WORK); }

  private async compress() {
    this.busy = true;
    const { p, strips } = this.loaded[0];
    const { set } = p;
    try {
      const picture = await strips;
      const kind = JSON.stringify(p.options);
      if (this.kind !== kind) {
        this.encoder?.destroy();
        this.encoder = undefined;
        this.encoder = await GradualEncoder.create(this.device, p.options);
        this.kind = kind;
      }
      await this.encoder!.add(picture, p.texture, p.to);
      const n = this.left.get(set);
      if (n) this.left.set(set, n - 1);
      if (n === 1) {
        this.left.delete(set);
        this.fading.set(set, set.mip);
      }
    } catch (e) {
      console.error('[finer textures]', e);
      this.left.delete(set);
    }
    this.loaded.shift();
    if (!this.loaded.length && !this.waiting.length) {
      this.encoder?.destroy();
      this.encoder = undefined;
      this.kind = '';
    }
    this.busy = false;
  }
}

const all = new WeakMap<GPUDevice, Finer>();
/** The one of this device. It has to be among the engine's modules. */
export function finer(device: GPUDevice): Finer {
  let f = all.get(device);
  if (!f) all.set(device, (f = new Finer(device)));
  return f;
}
