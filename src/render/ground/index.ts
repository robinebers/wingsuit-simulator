/** Everything small that stands on the terrain near the camera: grass, flowers, rocks, shrubs. See docs/assets/ground.md. */
import type { Engine, Module } from '../../engine/engine';
import { Fields } from './fields';
import { Grass } from './grass';
import { Plants } from './plants';
import { Rocks } from './rocks';

export default function createGround(): Module {
  let fields: Fields;
  let grass: Grass;
  let plants: Plants;
  let rocks: Rocks;
  /** `count` (instances drawn by the last frame) and `parts` are for tests. */
  const module: Module & { count(eng: Engine): Promise<Record<string, unknown>>; parts(): { fields: Fields; grass: Grass; plants: Plants; rocks: Rocks } } = {
    name: 'ground',
    async pipelines(eng) {
      fields = new Fields(eng);
      grass = new Grass(eng, fields);
      plants = new Plants(eng, fields);
      rocks = new Rocks(eng, fields);
      await Promise.all([fields.pipelines(), grass.pipelines(), plants.pipelines(), rocks.pipelines()]);
    },
    async init() {
      await Promise.all([fields.init(), plants.init(grass.tiles), rocks.init()]);
    },
    update(_eng, f) {
      fields.update(f);
    },
    prepare(eng, f) {
      grass.clear(f.encoder);
      plants.clear(f.encoder);
      rocks.clear(f.encoder);
      const pass = f.encoder.beginComputePass({ label: 'ground', timestampWrites: eng.profiler.pass('ground') });
      pass.setBindGroup(0, eng.bind.frame);
      fields.encode(pass);
      grass.encode(pass);
      plants.encode(pass, grass.tiles);
      rocks.encode(pass);
      pass.end();
    },
    shadow(_eng, _f, pass, cascade) {
      grass.shadow(pass, cascade);
      plants.shadow(pass, cascade);
      rocks.shadow(pass, cascade);
    },
    gbuffer(_eng, _f, pass) {
      grass.gbuffer(pass);
      plants.gbuffer(pass);
      rocks.gbuffer(pass);
    },
    parts: () => ({ fields, grass, plants, rocks }),
    async count(eng) {
      const g = await readback(eng, grass.args, 80);
      const p = await readback(eng, plants.args, plants.args.size);
      const names = Object.fromEntries(plants.bins.map((b, i) => [`${b.name}${b.mesh ? b.lod : ''}`, b.mesh ? p[i * 5 + 1] : p[i * 5] / 6]).filter(([, n]) => n));
      const r = await readback(eng, rocks.args, rocks.args.size);
      const stones = [0, 1, 2, 3, 4].map((k) => rocks.file.shapes.reduce((a, _, i) => a + r[(i * 5 + k) * 5 + 1], 0));
      return { grass: [g[0] / 33, g[5] / 21, g[10] / 9, g[15] / 3], rocks: stones.join(' '), ...names };
    },
  };
  return module;
}

async function readback(eng: Engine, from: GPUBuffer, bytes: number) {
  const to = eng.device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = eng.device.createCommandEncoder();
  enc.copyBufferToBuffer(from, 0, to, 0, bytes);
  eng.queue.submit([enc.finish()]);
  await to.mapAsync(GPUMapMode.READ);
  const out = [...new Uint32Array(to.getMappedRange())];
  to.destroy();
  return out;
}
