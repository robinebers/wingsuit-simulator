// Ribbons from the wingtips and streaks of air for flights by hand. The faster and the wilder, the more there is of both.
import { HDR_FORMAT, TRANSPARENT_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import { smoothstep } from '../../engine/math';
import { clamp, lerp, qrot } from '../../sim/math';
import type { Vec3 } from '../../game/state';
import { NOZZLE, onPack, TURBINES } from './props';

/** As in wake.wgsl. */
const POINTS = 48, BOX = 46;
const STREAKS = 150;
/** Metres between two points of a ribbon at least. */
const GAP = 0.6;

const tip: Vec3 = [0, 0, 0];
const mod = (v: number) => v - Math.floor(v / BOX) * BOX;

export class Wake {
  private readonly data = new Float32Array(2 * POINTS * 4 + 20 + POINTS);
  /** Newest first: left and right tip in the world, and how strong the ribbon was there. */
  private points: { left: Vec3; right: Vec3; strength: number; burn: number }[] = [];
  private buf!: GPUBuffer;
  private bind!: GPUBindGroup;
  private layout!: GPUBindGroupLayout;
  private ribbon!: GPURenderPipeline;
  private streak!: GPURenderPipeline;
  private flame!: GPURenderPipeline;
  private vapour!: GPURenderPipeline;
  private burn = 0;
  private smoke = false;
  private streaks = 0;

  init(eng: Engine): void {
    this.buf = eng.buffer('life wake', this.data.byteLength, GPUBufferUsage.UNIFORM);
    this.bind = eng.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.buf } }] });
  }

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device, module = eng.shader('render/life/wake.wgsl');
    this.layout = d.createBindGroupLayout({ label: 'life wake', entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: {} }] });
    const over: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
    const make = (entryPoint: string) => d.createRenderPipelineAsync({
      label: `life wake ${entryPoint}`, layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.layout), vertex: { module, entryPoint },
      fragment: { module, entryPoint: 'fs', targets: [{ format: HDR_FORMAT, blend: { color: over, alpha: over } }] }, primitive: { topology: 'triangle-list' }, depthStencil: TRANSPARENT_DEPTH,
    });
    [this.ribbon, this.streak, this.flame, this.vapour] = await Promise.all([make('ribbon'), make('streak'), make('flame'), make('vapour')]);
  }

  update(eng: Engine, f: FrameInfo): void {
    const s = f.state, { flow } = s, cam = f.view.pos;
    if (!flow.on || s.events.some((e) => e.type === 'reset')) {
      this.points.length = this.streaks = this.burn = 0;
      return;
    }
    const speed = Math.hypot(...s.vel);
    this.streaks = clamp(0.75 * smoothstep(52, 100, speed) + 0.6 * flow.rush, 0, 1);
    const strength = clamp(0.5 * smoothstep(45, 95, speed) + 0.45 * smoothstep(1.5, 3.4, s.gLoad) + 0.3 * flow.rush + (flow.spin ? 0.6 : 0), 0, 0.9);
    // Swept wings are narrower and their tips sit further back.
    const out = lerp(0.86, 0.5, s.controls.tuck), back = lerp(0.05, 0.4, s.controls.tuck);
    const at = (side: number): Vec3 => {
      qrot(tip, s.quat, [side * out, 0, back]);
      return [s.pos[0] + tip[0], s.pos[1] + tip[1], s.pos[2] + tip[2]];
    };
    const now = { left: at(-1), right: at(1), strength, burn: flow.burn }, last = this.points[1];
    const moved = last ? Math.hypot(now.left[0] - last.left[0], now.left[1] - last.left[1], now.left[2] - last.left[2]) : Infinity;
    // The first point sits on the wing. It becomes part of the ribbon once it is far enough from the one before.
    if (moved < GAP) this.points[0] = now;
    else {
      this.points.unshift(now);
      if (this.points.length > POINTS) this.points.pop();
    }
    const { data } = this, n = this.points.length;
    for (let i = 0; i < POINTS; i++) {
      const p = this.points[Math.min(i, n - 1)], end = i < n - 1 ? p.strength : 0;
      for (let k = 0; k < 3; k++) {
        data[i * 4 + k] = p.left[k] - cam[k];
        data[(POINTS + i) * 4 + k] = p.right[k] - cam[k];
      }
      data[i * 4 + 3] = data[(POINTS + i) * 4 + 3] = end;
    }
    data.set([mod(cam[0]), mod(cam[1]), mod(cam[2]), this.streaks, 0.85 * smoothstep(4, 10, flow.mult)], 2 * POINTS * 4);
    // The flames leave the nozzles of the turbines on the pack.
    this.burn = flow.burn;
    const o = 2 * POINTS * 4 + 8, blast: Vec3 = [0, 0, 0];
    TURBINES.forEach(([x, y, z], i) => {
      onPack(s.quat, [x, y, z + NOZZLE], tip);
      onPack(s.quat, [x, y, z + NOZZLE + 1], blast);
      for (let k = 0; k < 3; k++) data[o + i * 4 + k] = s.pos[k] + tip[k] - cam[k];
    });
    data.set([blast[0] - tip[0], blast[1] - tip[1], blast[2] - tip[2], this.burn], o + 8);
    this.smoke = false;
    for (let i = 0; i < POINTS; i++) {
      data[o + 12 + i] = this.points[i]?.burn ?? 0;
      this.smoke ||= data[o + 12 + i] > 0.05;
    }
    eng.queue.writeBuffer(this.buf, 0, data);
  }

  draw(pass: GPURenderPassEncoder): void {
    if (this.points.length < 3) return;
    pass.setBindGroup(2, this.bind);
    pass.setPipeline(this.ribbon);
    pass.draw((POINTS - 1) * 6, 2);
    if (this.streaks > 0.02) {
      pass.setPipeline(this.streak);
      pass.draw(6, STREAKS);
    }
    if (this.smoke) {
      pass.setPipeline(this.vapour);
      pass.draw((POINTS - 1) * 6, 2);
    }
    if (this.burn < 0.02) return;
    pass.setPipeline(this.flame);
    pass.draw(6, 6);
  }
}
