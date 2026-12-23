/**
 * Brings in the images whose small versions the first picture was drawn with. They are downloaded and decoded in the workers in order of need,
 * and compressed a slice per frame into the finest mips of the textures that are already in use. When a set is complete it fades in: its
 * owner looks it up with a sampler whose `lodMinClamp` falls to 0, so no shader has to know.
 */
import type { Engine, FrameInfo, Module } from '../engine';
import { GradualEncoder, type GradualOptions, type Place } from './gradual';
import { pool, type RunOptions, type Strips } from './pool';
import { AssetError } from './fetch';
import { LEAN } from '../lean';

/** Decoded images that wait for the GPU. */
const AHEAD = 2;
/** Mips per second. */
const FADE = 1.5;

/** Images that belong together. */
export interface FinerSet {
  /** Sets with a lower number come first. */
  order: number;
  /** Mip of the small versions, which stay in use for it and the coarser ones. */
  mip: number;
  /**
   * Gets the finest mip that may be looked up, in every frame of the fade. Before the first call that is `mip`. The owner sets this when all
   * textures of the set are made and in use, and nothing fades before.
   */
  onFiner?: (mip: number) => void;
  /** The textures have half the size of the images: `half/<file>` takes the place of each. */
  half?: boolean;
}

/** A set whose small versions are `mip` of the full images. Phones never get beyond mip 1 of those, see lean.ts. */
export const finerSet = (order: number, mip: number): FinerSet => (LEAN ? { order, mip: mip - 1, half: true } : { order, mip });

/** For textures of a set: trilinear, and nothing finer than `mip`. */
export const finerSampler = (device: GPUDevice, mip: number, o: GPUSamplerDescriptor = {}) =>
  device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', lodMinClamp: mip, ...o });

/** An image, and which part of which texture it fills. */
export interface Picture { url: string; options: GradualOptions & { size: [number, number] }; texture: GPUTexture; to: Place }

/** Loads a picture for GradualEncoder and checks its size. */
export async function loadStrips(url: string, [w, h]: [number, number], o: RunOptions = {}): Promise<Strips> {
  const picture = await pool.run<'strips'>({ kind: 'strips', url }, o);
  if (picture.width === w && picture.height === h) return picture;
  for (const s of picture.strips) s.close();
  throw new AssetError(url, `The image has ${picture.width} x ${picture.height} pixels instead of ${w} x ${h}`);
}

interface Waiting extends Picture { set: FinerSet }

export class Finer implements Module {
  readonly name = 'finer textures';
  private waiting: Waiting[] = [];
  private loaded: { p: Waiting; strips: Promise<Strips> }[] = [];
  private left = new Map<FinerSet, number>();
  private fading = new Map<FinerSet, number>();
  private encoder?: GradualEncoder;
  private kind = '';
  private busy = false;
  private warm = false;

  constructor(private device: GPUDevice) {}

  /** Sets that are not complete yet, except behind the loading screen, which must not wait for them. One with a broken image stays small. */
  get pending() { return this.warm ? 0 : this.left.size; }

  add(set: FinerSet, pictures: Picture[]) {
    this.waiting.push(...pictures.map((p) => ({ ...p, set })));
    this.waiting.sort((a, b) => a.set.order - b.set.order);
    this.left.set(set, (this.left.get(set) ?? 0) + pictures.length);
  }

  update(_: Engine, { dt, cut, warm }: FrameInfo) {
    this.warm = warm;
    if (warm) return;
    pool.open(); // at the latest: from now on photos may never pause
    while (this.waiting.length && this.loaded.length < AHEAD) {
      const p = this.waiting.shift()!;
      const strips = loadStrips(p.url, p.options.size, { rank: 3 });
      strips.catch(() => {}); // handled when it is its turn
      this.loaded.push({ p, strips });
    }
    if (!this.busy && this.loaded.length) void this.compress();
    for (const [set, n] of this.left) {
      if (n || !set.onFiner) continue;
      this.left.delete(set);
      this.fading.set(set, set.mip);
    }
    for (const [set, mip] of this.fading) {
      const now = cut ? 0 : Math.max(0, mip - dt * FADE);
      set.onFiner!(now);
      if (now) this.fading.set(set, now);
      else this.fading.delete(set);
    }
  }

  /** See GradualEncoder. */
  encode(encoder: GPUCommandEncoder, ms: number, must: boolean) { return this.encoder?.encode(encoder, ms, must) ?? ms; }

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
      if (this.left.has(set)) this.left.set(set, this.left.get(set)! - 1);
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
