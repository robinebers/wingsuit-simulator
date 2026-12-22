/** Life in the air: ridge plumes, blown snow, ice crystals, dust, insects, cloud droplets and spray. See air.wgsl. */
import { loadGzip } from '../../engine/assets';
import { HDR_FORMAT, TRANSPARENT_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import { saturate, smoothstep } from '../../engine/math';
import type { Vec3 } from '../../game/state';
import { sunDirection } from '../../game/state';
import { windAt, windGround, type GroundSample } from '../../game/wind';
import { PREMULTIPLIED, type Falls } from './falls';
import { off, type WaterClock } from './index';

/** Instance numbers per kind, keep in sync with KIND in air.wgsl. */
const KIND = 4096;
/** Most particles of each kind: grains, crystals, dust, insects, cloud droplets, spray. */
const MOST = [3000, 700, 260, 40, 1300, 2200];
/** All boxes repeat after this many metres. */
const WRAP = 32;
const PLUMES = 2600;

export class Air {
  private uniform: GPUBuffer;
  private data = new Float32Array(16);
  private airPipe!: GPURenderPipeline;
  private plumePipe!: GPURenderPipeline;
  private layout!: GPUBindGroupLayout;
  private group!: GPUBindGroup;
  private ground!: GroundSample;
  /** Metres the air at the camera has moved, modulo WRAP. */
  private moved: Vec3 = [0, 0, 0];
  private wind: Vec3 = [0, 0, 0];
  readonly counts = MOST.map(() => 0);
  private plumes = 0;
  /** 0 .. 1 spray from falls at the camera, smoothed. */
  spray = 0;

  constructor(private eng: Engine, private falls: Falls) {
    this.uniform = eng.buffer('air', this.data.byteLength, GPUBufferUsage.UNIFORM);
  }

  async init() {
    const { eng } = this;
    this.ground = windGround(eng.world);
    const ridges = eng.buffer('ridges', await loadGzip(new URL('./data/ridges.bin.gz', import.meta.url).href, { rank: 2 }), GPUBufferUsage.STORAGE);
    this.group = eng.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.uniform } }, { binding: 1, resource: { buffer: ridges } }] });
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.layout = d.createBindGroupLayout({
      label: 'air', entries: [{ binding: 0, visibility: VF, buffer: {} }, { binding: 1, visibility: VF, buffer: { type: 'read-only-storage' } }],
    });
    const module = eng.shader('render/water/air.wgsl');
    const pipe = (label: string, vs: string, fs: string) =>
      d.createRenderPipelineAsync({
        label, layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.falls.drawLayout, this.layout),
        vertex: { module, entryPoint: vs },
        fragment: { module, entryPoint: fs, targets: [{ format: HDR_FORMAT, blend: PREMULTIPLIED, writeMask: GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE }] },
        primitive: { topology: 'triangle-strip', cullMode: 'none' }, depthStencil: TRANSPARENT_DEPTH,
      });
    [this.airPipe, this.plumePipe] = await Promise.all([pipe('air life', 'vsAir', 'fsStreak'), pipe('ridge plumes', 'vsPlume', 'fsPlume')]);
  }

  update(f: FrameInfo, clock: WaterClock) {
    const { state, view } = f;
    const w = state.weather;
    const [x, y, z] = view.pos;
    const sun = sunDirection(state.sunAzimuth, state.sunElevation);
    windAt(x, y, z, w, sun, this.ground, this.wind);
    for (let k = 0; k < 3; k++) this.moved[k] = (this.moved[k] + this.wind[k] * clock.dt) % WRAP;
    const speed = Math.hypot(this.wind[0], this.wind[2]);
    const below = this.eng.world.heightAt(x, z);
    const agl = y - below;
    const cold = smoothstep(-150, 150, y - w.freezingLevel);
    const dry = 1 - saturate(w.precipHere * 5 + w.wetness * 0.6);
    const day = smoothstep(0.02, 0.15, sun[1]);

    const snow = smoothstep(2550, 2950, below) * smoothstep(-150, 150, below - w.freezingLevel) * (1 - smoothstep(12, 45, agl)) * (0.6 + 0.4 * w.freshSnow);
    const glitter = Math.max(smoothstep(2500, 3100, y) * (1 - smoothstep(60, 400, agl)), w.precipHere * 0.5) * cold * day * (1 - state.inCloud);
    const dust = (1 - smoothstep(1500, 2500, y)) * dry * (1 - state.inCloud) * day * (0.35 + 0.65 * (1 - smoothstep(60, 500, agl)));
    const insects = (1 - smoothstep(1700, 2100, below)) * (1 - smoothstep(12, 40, agl)) * dry * day * (1 - smoothstep(5, 9, speed));
    const spray = this.falls.sprayAt(x, y, z);
    // Drops hang in the air for a moment after the camera has left the fall.
    this.spray += (spray - this.spray) * (f.cut ? 1 : 1 - Math.exp(-clock.dt / (spray > this.spray ? 0.05 : 0.35)));

    const share = [snow * smoothstep(3, 8, speed), glitter, dust, insects, state.inCloud, this.spray];
    MOST.forEach((n, i) => (this.counts[i] = share[i] > 0.02 ? Math.min(Math.round(n * Math.min(share[i] * 1.4, 1)), KIND) : 0));
    // Plumes need wind and are only drawn when a snowy ridge can be in sight.
    this.plumes = w.windSpeed * (1 + w.gust) > 5 ? PLUMES : 0;

    const mod = (v: number) => ((v % WRAP) + WRAP) % WRAP;
    this.data.set([mod(x), mod(y), mod(z), snow, ...this.moved, glitter, ...this.wind, this.spray, agl, dust, insects, state.inCloud]);
    this.eng.queue.writeBuffer(this.uniform, 0, this.data);
  }

  draw(pass: GPURenderPassEncoder) {
    pass.setBindGroup(2, this.falls.drawGroup);
    pass.setBindGroup(3, this.group);
    if (this.plumes && !off.has('plumes')) {
      pass.setPipeline(this.plumePipe);
      pass.draw(4, this.plumes * 2);
    }
    if (this.counts.some(Boolean) && !off.has('air')) {
      pass.setPipeline(this.airPipe);
      this.counts.forEach((n, i) => n && pass.draw(4, n, 0, i * KIND));
    }
  }
}
