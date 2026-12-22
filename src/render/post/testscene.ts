import { GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import { DEG, quat, v3 } from '../../engine/math';
import type { Quat, Vec3 } from '../../game/state';

/**
 * Objects that are hard for motion blur and temporal anti-aliasing, for tests without the other modules.
 *   ?posttest=pilot         a sharp body in front of the camera while the world streams past
 *   ?posttest=pilot,lines   plus parachute lines of 3 mm and a canopy
 *   ?posttest=trees,cables  trees made of thousands of twigs, and 5 cm cables across the flight path
 * The pilot follows state.pos / state.quat like the real one.
 */
export interface TestScene {
  gbuffer(eng: Engine, f: FrameInfo, pass: GPURenderPassEncoder): void;
}

const FLOATS = 16;

export async function createTestScene(eng: Engine, what: string[]): Promise<TestScene> {
  const d = eng.device;
  const boxes: number[] = [];
  const add = (group: 0 | 1, centre: Vec3, q: Quat, half: Vec3, color: Vec3) => boxes.push(...centre, group, ...q, ...half, 0, ...color, 1);
  let seed = 9;
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 16777216;
  const bar = (group: 0 | 1, a: Vec3, b: Vec3, r: number, color: Vec3) => {
    const dir = v3.sub(b, a);
    add(group, v3.lerp(a, b, 0.5), quat.lookAlong(dir, Math.abs(dir[1]) > 0.9 * v3.length(dir) ? [1, 0, 0] : [0, 1, 0]), [r, r, v3.length(dir) / 2], color);
  };

  if (what.includes('pilot')) {
    const id = quat.identity();
    const orange: Vec3 = [0.75, 0.16, 0.02];
    const black: Vec3 = [0.03, 0.03, 0.035];
    add(1, [0, 0, 0], id, [0.2, 0.13, 0.36], black);
    add(1, [0, 0.03, -0.52], id, [0.1, 0.12, 0.13], [0.8, 0.8, 0.8]);
    add(1, [0, 0.17, 0.02], id, [0.15, 0.06, 0.24], orange);
    for (const s of [-1, 1]) {
      add(1, [s * 0.52, 0, -0.02], quat.fromAxisAngle([0, 1, 0], s * -0.35), [0.36, 0.018, 0.27], orange);
      add(1, [s * 0.17, -0.02, 0.8], quat.fromAxisAngle([0, 1, 0], s * 0.16), [0.075, 0.075, 0.46], black);
    }
    add(1, [0, -0.03, 0.78], id, [0.2, 0.012, 0.42], [0.85, 0.85, 0.8]);
  }
  if (what.includes('lines'))
    for (let i = 0; i < 9; i++) {
      const x = (i / 8 - 0.5) * 7.5;
      const top = 6.4 - (x * x) / 14;
      for (const z of [-1, -0.2, 0.7]) bar(1, [Math.sign(x) * 0.18, 0.2, 0.1], [x, top, z], 0.0015, [0.6, 0.6, 0.6]);
      add(1, [x, top + 0.1, -0.1], quat.fromAxisAngle([0, 0, 1], -x / 7), [0.47, 0.1, 1.25], i % 2 ? [0.7, 0.1, 0.05] : [0.75, 0.75, 0.75]);
    }

  // World objects are placed around the camera of the last cut.
  let bind: GPUBindGroup | null = null;
  let data: GPUBuffer | null = null;
  let origin: Vec3 | null = null;
  const own = boxes.length;
  const place = (f: FrameInfo) => {
    origin = [Math.round(f.view.pos[0]), Math.round(f.view.pos[1]), Math.round(f.view.pos[2])];
    boxes.length = own;
    seed = 9;
    data?.destroy();
    bind = data = null;
    const flat = v3.normalize([f.view.fwd[0], 0, f.view.fwd[2]]);
    const side: Vec3 = [-flat[2], 0, flat[0]];
    const ground = (x: number, z: number) => eng.world.heightAt(origin![0] + x, origin![2] + z) - origin![1];
    if (what.includes('trees'))
      for (let t = 0; t < 420; t++) {
        const along = 12 + 620 * rand();
        const across = (rand() - 0.5) * (50 + along * 0.7);
        const x = flat[0] * along + side[0] * across;
        const z = flat[2] * along + side[2] * across;
        const y = ground(x, z);
        const h = 9 + 13 * rand();
        const green = 0.6 + 0.7 * rand();
        bar(0, [x, y, z], [x, y + h, z], 0.12, [0.09, 0.06, 0.04]);
        const twigs = along < 200 ? 170 : 60;
        for (let i = 0; i < twigs; i++) {
          const k = Math.sqrt(rand());
          const r = (0.2 + 0.19 * h * k) * (0.5 + 0.5 * rand());
          const a = rand() * Math.PI * 2;
          const yy = y + h * (1 - k * 0.92);
          add(0, [x + Math.cos(a) * r * 0.55, yy - r * 0.12, z + Math.sin(a) * r * 0.55], quat.mul(quat.fromAxisAngle([0, 1, 0], -a), quat.fromAxisAngle([0, 0, 1], -0.25 - 0.3 * rand())),
            [r * 0.5, 0.02, 0.05 + 0.12 * rand()], [0.028 * green, 0.052 * green, 0.018 * green]);
        }
      }
    if (what.includes('cables'))
      for (let i = 0; i < 6; i++) {
        const along = 40 + i * i * 14;
        const y = 3 + i * 4;
        const at = (s: number): Vec3 => [flat[0] * (along + s * 0.2) + side[0] * s, y - 0.0004 * (900 - s * s), flat[2] * (along + s * 0.2) + side[2] * s];
        for (let s = -150; s < 150; s += 15) bar(0, at(s), at(s + 15), 0.025, i % 2 ? [0.05, 0.05, 0.05] : [0.5, 0.5, 0.5]);
      }
  };

  const layout = d.createBindGroupLayout({
    label: 'post test', entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: {} },
      { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
    ],
  });
  const module = eng.shader('render/post/testscene.wgsl');
  const pipeline = await d.createRenderPipelineAsync({
    label: 'post test', layout: eng.pipelineLayout(eng.layouts.frame, d.createBindGroupLayout({ entries: [] }), layout),
    vertex: { module }, fragment: { module, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
    primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: OPAQUE_DEPTH,
  });
  const uni = eng.buffer('post test groups', 96, GPUBufferUsage.UNIFORM);
  let prevCam: Vec3 | null = null;
  let prevPilot: { pos: Vec3; quat: Quat } | null = null;

  return {
    gbuffer(eng, f, pass) {
      if (f.state.camera.cut || !origin) {
        prevCam = prevPilot = null;
        place(f);
      }
      if (!bind) {
        data = eng.buffer('post test boxes', new Float32Array(boxes), GPUBufferUsage.STORAGE);
        bind = d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: data } }] });
      }
      const cam = f.view.pos;
      // Without a sim the pilot hangs in front of the camera.
      const free = v3.length(f.state.pos) < 1;
      const pilot = {
        pos: free ? v3.addScaled(v3.addScaled(cam, f.view.fwd, 4.2), f.view.up, -0.9) : ([...f.state.pos] as Vec3),
        quat: free ? quat.mul(f.view.quat, quat.fromAxisAngle([1, 0, 0], -8 * DEG)) : ([...f.state.quat] as Quat),
      };
      prevCam ??= [...cam];
      prevPilot ??= pilot;
      eng.queue.writeBuffer(uni, 0, new Float32Array([
        ...v3.sub(origin!, cam), 0, ...v3.sub(origin!, prevCam), 0,
        ...v3.sub(pilot.pos, cam), 0, ...v3.sub(prevPilot.pos, prevCam), 0,
        ...pilot.quat, ...prevPilot.quat,
      ]));
      prevCam = [...cam];
      prevPilot = pilot;
      pass.setPipeline(pipeline);
      pass.setBindGroup(2, bind);
      pass.draw(36, boxes.length / FLOATS);
    },
  };
}
