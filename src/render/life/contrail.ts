// Two condensation trails high above the Alps. Only in dry, mostly clear weather, and far enough away to be scenery.
import { HDR_FORMAT, TRANSPARENT_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import { smoothstep } from '../../engine/math';
import type { Vec3 } from '../../game/state';
import { lifeClock } from './actors';
import { seen } from './bodies';

const SEGMENTS = 48;
const LEVEL = 10700; // m above sea level

/** A straight airway: where the aircraft is at clock 0, where it is going, how fast. */
interface Airway { at: Vec3; heading: number; speed: number; age: number; seed: number }
const AIRWAYS: Airway[] = [
  // Coming from Italy over the Finsteraarhorn towards the Channel.
  { at: [26000, LEVEL, 21000], heading: 318, speed: 236, age: 0, seed: 0.31 },
  // Made a while ago by somebody going south-west, now drifting with the wind.
  { at: [-21000, LEVEL + 600, -3000], heading: 38, speed: 240, age: 260, seed: 0.77 },
];

export class Contrails {
  private readonly data = new Float32Array(2 * 12);
  private buf!: GPUBuffer;
  private bind!: GPUBindGroup;
  private pipeline!: GPURenderPipeline;
  private visible = false;
  private readonly inView = [false, false];

  private layout!: GPUBindGroupLayout;

  init(eng: Engine): void {
    this.buf = eng.buffer('life contrails', this.data.byteLength, GPUBufferUsage.UNIFORM);
    this.bind = eng.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.buf } }] });
  }

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device;
    this.layout = d.createBindGroupLayout({ label: 'life contrails', entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} }] });
    const module = eng.shader('render/life/contrail.wgsl');
    const add: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one' };
    this.pipeline = await d.createRenderPipelineAsync({
      label: 'life contrails', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.layout), vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: HDR_FORMAT, blend: { color: add, alpha: add } }] }, primitive: { topology: 'triangle-list' }, depthStencil: TRANSPARENT_DEPTH,
    });
  }

  update(eng: Engine, f: FrameInfo): void {
    const w = f.state.weather;
    const clear = (1 - smoothstep(0.55, 0.85, w.cloudCover)) * (1 - smoothstep(0.2, 0.5, w.storm)) * (1 - smoothstep(0.1, 0.4, w.precipitation));
    this.visible = clear > 0.01;
    if (!this.visible) return;
    AIRWAYS.forEach((a, i) => {
      // A new aircraft follows every ten minutes; most of its way lies outside anybody's view.
      const t = a.age ? lifeClock.t % 600 : (lifeClock.t % 600) - 20;
      const h = (a.heading * Math.PI) / 180, x = Math.sin(h), z = -Math.cos(h);
      const gone = a.age ? 0 : a.speed * t;
      // Upper wind carries the old trail along.
      const drift = a.age ? 14 * t : 0;
      const o = i * 12, cam = f.view.pos;
      this.data.set([a.at[0] + x * gone + drift - cam[0], a.at[1] - cam[1], a.at[2] + z * gone + 0.3 * drift - cam[2], a.age ? 34000 : 42000, -x, 0, -z, a.age ? a.age + t : 0], o);
      this.inView[i] = false;
      for (let k = 0; k <= 12 && !this.inView[i]; k++) {
        const s = (k / 12) * this.data[o + 3];
        this.inView[i] = seen(f.view.planes, this.data[o] - x * s, this.data[o + 1], this.data[o + 2] - z * s, 2200);
      }
      this.data.set([clear * (a.age ? 0.8 : 1), a.seed, a.speed, 0], o + 8);
    });
    eng.queue.writeBuffer(this.buf, 0, this.data);
  }

  draw(pass: GPURenderPassEncoder): void {
    if (!this.visible || !(this.inView[0] || this.inView[1])) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(2, this.bind);
    this.inView.forEach((v, i) => v && pass.draw(SEGMENTS * 6, 1, 0, i));
  }
}
