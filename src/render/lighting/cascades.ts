import { CASCADES, SHADOW_SIZE, type Engine, type FrameInfo } from '../../engine/engine';
import { LEVELS } from '../../engine/world';
import { v3 } from '../../engine/math';
import type { CliffFloor } from './cliffFloor';
import type { Vec3 } from '../../game/state';

/** Things on the ground (trees, houses) reach this high. */
const LAYER = 40;
/** Casters this far towards the sun are kept. The far tile of the terrain-scale map takes over beyond it. */
export const REACH = 260;
/** The pilot's shadow dissolves in its own penumbra beyond this distance. */
const PILOT_REACH = 420;
/** Frames between two updates of each cascade, and the frame in that cycle on which it is drawn. */
const RATE: [number, number][] = [[1, 0], [1, 0], [2, 0], [4, 1]];
const COARSE = 1024;

/** One fitted box in sun space, absolute coordinates in doubles. */
interface Fit {
  u: number;
  v: number;
  halfU: number;
  halfV: number;
  wMin: number;
  wMax: number;
  split: number;
  valid: boolean;
}

/**
 * Fits four orthographic shadow maps around what the camera really sees of the ground: rays are marched against the height
 * rasters on the CPU, so nothing is spent on empty air whether the camera is one metre or three kilometres above ground.
 *
 * While the pilot is near the camera, cascade 0 follows the pilot. Its shadow lies in the same column of light as the
 * pilot, so that one small map holds the self-shadow and the crisp shadow on the ground below.
 *
 * Sizes move in steps with hysteresis and positions snap to whole texels, both fixed to the world: no shimmer.
 */
export class CascadeFit {
  private fits: Fit[] = Array.from({ length: CASCADES }, () => ({ u: 0, v: 0, halfU: 0, halfV: 0, wMin: 0, wMax: 1, split: 0, valid: false }));
  private coarse: Float32Array | null = null;
  private basis = { u: [1, 0, 0] as Vec3, v: [0, 0, 1] as Vec3, w: [0, 1, 0] as Vec3 };

  /** Rays must reach the rock under an overhang instead of stopping at the raster in front of it. */
  floor: CliffFloor | null = null;

  constructor(private eng: Engine, private tune: { cascades: 'auto' | 'all' | 'off' }) {}

  /** 16 m averages of L1: cheap to march through. */
  rebuild() {
    const r = this.eng.world.rasters[1];
    if (!r) return;
    const k = r.samples / COARSE;
    const out = new Float32Array(COARSE * COARSE);
    const scale = (r.max - r.min) / 65535 / 4;
    const a = Math.floor(k / 4);
    const b = Math.floor((3 * k) / 4);
    for (let j = 0; j < COARSE; j++) {
      const r0 = (j * k + a) * r.samples;
      const r1 = (j * k + b) * r.samples;
      for (let i = 0; i < COARSE; i++) {
        const c0 = i * k + a;
        const c1 = i * k + b;
        out[j * COARSE + i] = r.min + (r.data[r0 + c0] + r.data[r0 + c1] + r.data[r1 + c0] + r.data[r1 + c1]) * scale;
      }
    }
    this.coarse = out;
  }

  private height(x: number, z: number, near: boolean): number {
    const low = this.floor?.at(x, z);
    if (low !== null && low !== undefined) return low;
    const l = LEVELS[1];
    const u = ((x - l.x0) / l.size) * COARSE - 0.5;
    const v = ((z - l.z0) / l.size) * COARSE - 0.5;
    if (near || !this.coarse || u < 0 || v < 0 || u >= COARSE - 1 || v >= COARSE - 1) return this.eng.world.heightAt(x, z);
    const iu = u | 0;
    const iv = v | 0;
    const fu = u - iu;
    const fv = v - iv;
    const k = iv * COARSE + iu;
    const d = this.coarse;
    return (d[k] * (1 - fu) + d[k + 1] * fu) * (1 - fv) + (d[k + COARSE] * (1 - fu) + d[k + COARSE + 1] * fu) * fv;
  }

  /** Distance to the object layer and to the ground along a ray, or null when it leaves towards the sky. */
  private march(o: Vec3, d: Vec3, max: number): [number, number] | null {
    let t = 0;
    let layer = -1;
    let prevT = 0;
    let prevH = 0;
    for (let i = 0; i < 90; i++) {
      const y = o[1] + d[1] * t;
      if (y > 4400 && d[1] >= 0) return null;
      const h = y - this.height(o[0] + d[0] * t, o[2] + d[2] * t, t < 120);
      if (layer < 0 && h < LAYER) layer = t;
      if (h <= 0) {
        const hit = i === 0 ? 0 : prevT + ((t - prevT) * prevH) / (prevH - h);
        return [Math.min(layer, hit), hit];
      }
      prevT = t;
      prevH = h;
      t += Math.max(0.4 + t * 0.06, h * 0.45);
      if (t > max) return layer >= 0 ? [layer, max] : null;
    }
    return layer >= 0 ? [layer, t] : null;
  }

  update(f: FrameInfo, sun: Vec3) {
    const { eng } = this;
    const { view, state } = f;
    const w = sun;
    const u = v3.normalize(v3.cross([0, 1, 0], w));
    const v = v3.cross(w, u);
    const turned = v3.dot(w, this.basis.w) < 0.9999999;
    this.basis = { u, v, w };

    const pilotNear = Math.hypot(state.pos[0] - view.pos[0], state.pos[1] - view.pos[1], state.pos[2] - view.pos[2]) < 80 && state.phase !== 'loading';
    const due = (i: number) => this.tune.cascades === 'all' || f.cut || turned || !this.fits[i].valid || f.index % RATE[i][0] === RATE[i][1];
    const draw = this.fits.map((_, i) => due(i));

    // What the camera sees of the ground.
    const NX = 11;
    const NY = 8;
    const far = 6000;
    const ty = Math.tan(view.fovY / 2);
    const tx = ty * view.aspect;
    const rays: { d: Vec3; near: number; far: number }[] = [];
    let nearest = Infinity;
    let farthest = 0;
    for (let j = 0; j < NY; j++) {
      for (let i = 0; i < NX; i++) {
        const a = ((i / (NX - 1)) * 2 - 1) * tx;
        const b = ((j / (NY - 1)) * 2 - 1) * ty;
        const d = v3.normalize([
          view.fwd[0] + view.right[0] * a + view.up[0] * b,
          view.fwd[1] + view.right[1] * a + view.up[1] * b,
          view.fwd[2] + view.right[2] * a + view.up[2] * b,
        ]);
        const hit = this.march(view.pos, d, far);
        if (!hit) continue;
        rays.push({ d, near: hit[0], far: hit[1] });
        nearest = Math.min(nearest, hit[0]);
        farthest = Math.max(farthest, hit[1]);
      }
    }

    const first = pilotNear ? 1 : 0;
    if (pilotNear) {
      if (draw[0]) this.fitPilot(f);
    }
    const near = Math.max(nearest, 2.5);
    const end = Math.min(Math.max(farthest, near * 2), Math.max(1300, Math.min(near * 9, 3400)));
    const count = CASCADES - first;
    for (let i = first; i < CASCADES; i++) {
      if (!draw[i]) continue;
      const at = (k: number) => (k <= 0 ? 0 : Math.max(near * Math.pow(end / near, k / count), 14 * k));
      const k = i - first;
      if (!rays.length) this.fits[i].valid = false;
      else this.fitRays(i, rays, view.pos, k === 0 ? 0 : at(k) * 0.7, at(k + 1));
    }

    // Matrices relative to this frame's camera, also for maps that keep last frame's content.
    const cu = v3.dot(view.pos, u);
    const cv = v3.dot(view.pos, v);
    const cw = v3.dot(view.pos, w);
    this.fits.forEach((q, i) => {
      const c = eng.cascades[i];
      c.enabled = q.valid && draw[i] && this.tune.cascades !== 'off';
      c.split = q.split;
      c.texel = q.valid ? (2 * Math.max(q.halfU, q.halfV)) / SHADOW_SIZE : 0;
      if (!q.valid) return;
      const iu = 1 / q.halfU;
      const iv = 1 / q.halfV;
      const iw = 1 / (q.wMax - q.wMin);
      c.viewProj.set([
        u[0] * iu, v[0] * iv, w[0] * iw, 0,
        u[1] * iu, v[1] * iv, w[1] * iw, 0,
        u[2] * iu, v[2] * iv, w[2] * iw, 0,
        (cu - q.u) * iu, (cv - q.v) * iv, (cw - q.wMin) * iw, 1,
      ]);
    });
    eng.shadowParams[0] = 1;
    eng.shadowParams[1] = pilotNear ? 1 : 0;
  }

  private fitPilot(f: FrameInfo) {
    const { state } = f;
    const { u, v, w } = this.basis;
    const open = state.canopy;
    const up = 4.2 * open;
    const p: Vec3 = [state.pos[0], state.pos[1] + up, state.pos[2]];
    const down: Vec3 = [-w[0], -w[1], -w[2]];
    const hit = this.march(state.pos, down, PILOT_REACH);
    const ground = hit ? hit[1] : 0;
    const q = this.fits[0];
    const radius = 3.6 + 6.4 * open + 0.0047 * ground;
    this.place(q, v3.dot(p, u), v3.dot(p, v), radius, radius);
    const c = v3.dot(p, w);
    q.wMin = c - Math.max(radius * 2, ground + 12);
    q.wMax = c + 60;
    q.split = Math.hypot(...v3.sub(state.pos, f.view.pos)) + radius;
    q.valid = true;
  }

  private fitRays(i: number, rays: { d: Vec3; near: number; far: number }[], o: Vec3, from: number, to: number) {
    const { u, v, w } = this.basis;
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity, w0 = Infinity, w1 = -Infinity;
    const ou = v3.dot(o, u), ov = v3.dot(o, v), ow = v3.dot(o, w);
    let found = false;
    for (const r of rays) {
      if (r.near > to || r.far < from) continue;
      found = true;
      const du = v3.dot(r.d, u), dv = v3.dot(r.d, v), dw = v3.dot(r.d, w);
      for (const t of [Math.max(r.near, from), Math.min(r.far, to)]) {
        const a = ou + du * t, b = ov + dv * t, c = ow + dw * t;
        if (a < u0) u0 = a;
        if (a > u1) u1 = a;
        if (b < v0) v0 = b;
        if (b > v1) v1 = b;
        if (c < w0) w0 = c;
        if (c > w1) w1 = c;
      }
    }
    const q = this.fits[i];
    if (!found) {
      q.valid = false;
      return;
    }
    // Room for what lies between the rays, and for the way the camera moves until the next update.
    const pad = 2 + to * 0.02 * RATE[i][0];
    this.place(q, (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) * 0.53 + pad, (v1 - v0) * 0.53 + pad);
    q.wMin = w0 - 30 - to * 0.05;
    q.wMax = w1 + REACH;
    q.split = to;
    q.valid = true;
  }

  /** Centre on whole texels, sizes in steps of 2^(1/3) that only shrink when there is clearly too much room. */
  private place(q: Fit, u: number, v: number, halfU: number, halfV: number) {
    const step = (want: number, have: number) => (q.valid && want <= have && want > have * 0.6 ? have : Math.pow(2, Math.ceil(Math.log2(want) * 3) / 3));
    q.halfU = step(halfU, q.halfU);
    q.halfV = step(halfV, q.halfV);
    const tu = (2 * q.halfU) / SHADOW_SIZE;
    const tv = (2 * q.halfV) / SHADOW_SIZE;
    q.u = Math.round(u / tu) * tu;
    q.v = Math.round(v / tv) * tv;
  }
}
