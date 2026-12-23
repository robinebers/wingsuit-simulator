/**
 * The 0.5 m photo of level 0. All 64 tiles of 1024 m would take 360 MB, but only the ground within REACH of a camera can show them, so
 * just those are kept, side by side in an atlas. Everywhere else, and until a tile has arrived, the 2 m photo of level 1 stands in:
 * photoColor() in shaders/world.wgsl looks up which tile is where in the table that write() puts into the frame uniform.
 */
import type { Vec3 } from '../game/state';
import { createBlockTexture, type TileLevel } from './assets';
import { loadStrips } from './assets/finer';
import type { GradualEncoder } from './assets/gradual';
import { fileUrl } from './assets/tiles';
import type { Engine, FrameInfo, Module } from './engine';
import { LEVELS } from './world';

const SIDE = 8;
/**
 * A tile file has its own 2048 texels and 8 of each neighbour, so that filtering never sees a border. The mips show 0.5, 1 and 2 m. The last
 * one looks like level 1, which takes over there.
 */
export const PHOTO = { texels: 2064, mips: 3 };
/** Places in the atlas. The camera sees 19 tiles on average, and those it will need soon wait next to them. */
const COLUMNS = 7;
const ROWS = 4;
/** A pixel covers 2 m at this distance, metres. */
const REACH = 1900;
/** The loading screen waits for tiles this near only: everywhere else the change is hard to see. */
const FIRST_REACH = 300;
/** Around the exits that the title screen offers. */
const HOME_REACH = 700;
/** Grass takes its colour from the photo this far from the camera, see render/ground/fields.ts. */
const TURF = 140;
const PARALLEL = 3;
const FADE = 0.5;
/** Milliseconds until a tile that could not be loaded is asked for again. Networks come back. */
const AGAIN = 10e3;

interface Tile { file: string; x: number; z: number; slot: number; share: number; state: 'none' | 'loading' | 'there'; distance: number; after: number }

export class Photo implements Module {
  readonly name = 'photo';
  readonly texture: GPUTexture;
  /** Goes up when a tile next to the camera is there: whatever keeps ground colours for later has to read them again. */
  version = 0;
  /** Where a flight can begin. While the title screen is up, the photo there is kept ready. */
  homes: readonly Readonly<Vec3>[] = [];
  private tiles: Tile[];
  private free: number[];
  private loading = 0;
  private warm = false;

  constructor(device: GPUDevice, level: TileLevel, private encoder: GradualEncoder) {
    this.texture = createBlockTexture(device, 'photo tiles', 'bc7-rgba-unorm-srgb', PHOTO.texels * COLUMNS, PHOTO.texels * ROWS, 1, PHOTO.mips);
    this.free = Array.from({ length: COLUMNS * ROWS }, (_, i) => i);
    const { x0, z0, size } = LEVELS[0];
    this.tiles = Array.from({ length: SIDE * SIDE }, (_, i) => ({ file: '', x: x0 + ((i % SIDE) * size) / SIDE, z: z0 + (Math.floor(i / SIDE) * size) / SIDE, slot: -1, share: 0, state: 'none', distance: Infinity, after: 0 }));
    for (const t of level.tiles) this.tiles[t.ty * SIDE + t.tx].file = fileUrl(t.file);
  }

  /** Loads the tiles for the first picture together with the other files of the world. */
  expect(place: Readonly<Vec3>) {
    this.want(place, place, 0, REACH - FIRST_REACH);
    this.load();
  }

  get pending() {
    const reach = this.warm ? FIRST_REACH : REACH, now = performance.now();
    let n = 0;
    for (const t of this.tiles) if (t.state !== 'there' && t.file && t.distance < reach && t.after <= now) n++;
    return n;
  }

  update(_: Engine, { state, dt, cut, warm }: FrameInfo) {
    const { camera } = state;
    this.warm = warm;
    for (const t of this.tiles) {
      t.distance = Infinity;
      if (t.state !== 'there' || t.share === 1) continue;
      t.share = cut ? 1 : Math.min(1, t.share + dt / FADE);
      if (t.share === 1 && away(t, camera.pos[0], camera.pos[2]) < TURF) this.version++;
    }
    // What the camera sees now comes first, then what it and the pilot will be over soon.
    this.want(camera.pos, camera.vel, 0, 0);
    this.want(camera.pos, camera.vel, 3, 200);
    // Tools look at places far from the pilot.
    if (Math.hypot(state.pos[0] - camera.pos[0], state.pos[2] - camera.pos[2]) < FIRST_REACH) this.want(state.pos, state.vel, 5, 300);
    // The exits get what places are left.
    if (state.phase === 'title') for (const h of this.homes) for (const t of this.tiles) if (away(t, h[0], h[2]) < HOME_REACH) t.distance = Math.min(t.distance, REACH);
    this.load();
  }

  /** Compresses tiles that have arrived, see GradualEncoder. */
  encode(encoder: GPUCommandEncoder, ms: number, must: boolean) { return this.encoder.encode(encoder, ms, must); }

  /** Counts tiles around a place where something will be in `seconds`, as if they were `extra` metres farther away. */
  private want(pos: Readonly<Vec3>, vel: Readonly<Vec3>, seconds: number, extra: number) {
    const x = pos[0] + vel[0] * seconds;
    const z = pos[2] + vel[2] * seconds;
    for (const t of this.tiles) t.distance = Math.min(t.distance, away(t, x, z) + extra);
  }

  private load() {
    const now = performance.now();
    while (this.loading < PARALLEL) {
      let next: Tile | undefined;
      let last: Tile | undefined;
      for (const t of this.tiles) {
        if (t.state === 'none' && t.file && t.after <= now && t.distance <= REACH && (!next || t.distance < next.distance)) next = t;
        if (t.state === 'there' && (!last || t.distance > last.distance)) last = t;
      }
      if (!next) return;
      let slot = this.free.pop();
      if (slot === undefined) {
        if (!last || last.distance === next.distance || last.distance < Math.min(REACH, next.distance + LEVELS[0].size / SIDE / 2)) return;
        slot = last.slot;
        last.state = 'none';
      }
      void this.fetch(next, slot);
    }
  }

  private async fetch(t: Tile, slot: number) {
    t.state = 'loading';
    this.loading++;
    try {
      const picture = await loadStrips(t.file, [PHOTO.texels, PHOTO.texels]);
      await this.encoder.add(picture, this.texture, { x: (slot % COLUMNS) * PHOTO.texels, y: Math.floor(slot / COLUMNS) * PHOTO.texels });
      Object.assign(t, { state: 'there', slot, share: 0 });
    } catch (e) {
      this.free.push(slot);
      Object.assign(t, { state: 'none', after: performance.now() + AGAIN });
      console.error('[photo]', e);
    }
    this.loading--;
  }

  /** Two tiles per word: slot + 1 in the low byte, how far it has faded in in the high byte. */
  write(a: Uint32Array, offset: number) {
    for (let i = 0; i < SIDE * SIDE; i += 2) a[offset + i / 2] = word(this.tiles[i]) | (word(this.tiles[i + 1]) << 16);
  }
}

const word = (t: Tile) => (t.state === 'there' ? (t.slot + 1) | (Math.round(t.share * 255) << 8) : 0);

/** Horizontal distance to the edge of a tile, metres. */
function away(t: Tile, x: number, z: number) {
  const size = LEVELS[0].size / SIDE;
  const dx = Math.max(t.x - x, 0, x - t.x - size);
  const dz = Math.max(t.z - z, 0, z - t.z - size);
  return Math.sqrt(dx * dx + dz * dz);
}
