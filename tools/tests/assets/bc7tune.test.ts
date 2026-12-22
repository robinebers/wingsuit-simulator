/** Quality and speed of the BC7 shader for different settings on real aerial tiles, decoded by the GPU itself. */
import shader from '../../../src/engine/assets/bc7.wgsl?raw';
import { preprocess } from '../../../src/engine/assets/gpu';
import { errors, makeDevice, type TestResult } from './harness';
import { compare, psnrOf, timedPass } from './measure';

type Defs = Record<string, number | string | boolean>;

async function load(device: GPUDevice, name: string): Promise<GPUTexture> {
  const b = await createImageBitmap(await (await fetch(name)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const t = device.createTexture({ format: 'rgba8unorm', size: [b.width, b.height], usage: 0x1f & ~8 });
  device.queue.copyExternalImageToTexture({ source: b }, { texture: t }, [b.width, b.height]);
  return t;
}

export const tests = {
  async bc7tune(q: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice();
    // Tiles chosen by eye: forest and cliffs, meadow, village, glacier and snow, rock.
    const names = (q.get('tiles') ?? '3_3+2_1+1_5+5_6+6_4+4_2').split('+');
    const file = (n: string) => (/^\d_\d$/.test(n) ? `color_L0_${n}.webp` : `${n}.png`);
    const tiles = await Promise.all(names.map((n) => load(device, `/testdata/${file(n)}`)));
    const all: Record<string, Defs> = {
      opaque: { FREE_P: true }, exactAlpha: {},
      s1: { ALPHA: true, WEIGHTS: 'vec4f(1)', SPLITS: 1 }, s3: { ALPHA: true, WEIGHTS: 'vec4f(1)', SPLITS: 3 }, s12: { ALPHA: true, WEIGHTS: 'vec4f(1)', SPLITS: 12 },
      w50: { ALPHA: true, WEIGHTS: 'vec4f(1, 1, 0.5, 0.5)', SPLITS: 3 }, w25: { ALPHA: true, WEIGHTS: 'vec4f(1, 1, 0.25, 0.25)', SPLITS: 3 }, w12: { ALPHA: true, WEIGHTS: 'vec4f(1, 1, 0.12, 0.12)', SPLITS: 3 },
    };
    const pick = (q.get('v') ?? Object.keys(all).join('+')).split('+');
    const out: Record<string, unknown> = {};
    const blocks = device.createBuffer({ size: 512 * 512 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bc = device.createTexture({ format: 'bc7-rgba-unorm', size: [2048, 2048], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const u = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(u, 0, new Uint32Array([0, 0, 512, 512, 2047, 2047, 0, 512]));
    for (const v of pick) {
      const t0 = performance.now();
      const module = device.createShaderModule({ code: preprocess(shader, all[v]) });
      const info = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error').map((m) => `${m.lineNum}:${m.linePos} ${m.message}`);
      if (info.length) return { ok: false, v, info };
      const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
      const compile = performance.now() - t0;
      let mse = 0, ms = 0; const per: Record<string, unknown> = {};
      for (const [i, t] of tiles.entries()) {
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: t.createView() }, { binding: 1, resource: { buffer: blocks } }, { binding: 2, resource: { buffer: u } }] });
        const run = () => timedPass(device, (p) => { p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(64, 64); });
        let least = await run();
        for (let k = 0; k < 4; k++) least = Math.min(least, await run());
        ms += least;
        const e = device.createCommandEncoder();
        e.copyBufferToTexture({ buffer: blocks, bytesPerRow: 8192 }, { texture: bc }, [2048, 2048]);
        device.queue.submit([e.finish()]);
        const r = await compare(device, t.createView(), bc.createView(), [2048, 2048]);
        const all = (r.mse * 3 + 65025 / 10 ** (r.psnrA / 10)) / 4, four = !!all && !/_/.test(names[i][1]);
        mse += four ? all : r.mse; per[names[i]] = four ? r.channels : +r.psnr.toFixed(2);
      }
      out[v] = { psnr: psnrOf(mse / tiles.length), gpuMsPerTile: +(ms / tiles.length).toFixed(2), compileMs: Math.round(compile), per };
    }
    return { ok: !errors.length, errors, out };
  },
};
