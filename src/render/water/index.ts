/** Water and everything that floats in the air. See docs/assets/water.md. */
import { loadPacked } from '../../engine/assets';
import type { Engine, Module } from '../../engine/engine';
import { saturate, smoothstep } from '../../engine/math';
import { exposureTime, postInputs } from '../post/inputs';
import { Air } from './air';
import { Falls } from './falls';
import { readHydro } from './hydro';
import { Lakes } from './lakes';
import { Streams } from './streams';

/** ?waterOff=body,comets,mist,drops,bank,rock,stream,ground,plumes,air switches parts off, to measure them. */
export const off = new Set((typeof location === 'undefined' ? '' : (new URLSearchParams(location.search).get('waterOff') ?? '')).split(','));

export interface WaterClock {
  /** Seconds of water time. Follows slow motion, stands still when paused. */
  time: number;
  dt: number;
  /** Flow compared with a dry summer day. */
  swell: number;
}

/** Tests look inside through `parts`. */
export interface WaterModule extends Module { readonly parts: { falls: Falls; streams: Streams; lakes: Lakes; air: Air; off: Set<string> } }

export default function createWater(): WaterModule {
  const clock: WaterClock = { time: 100, dt: 0, swell: 1 };
  const data = new ArrayBuffer(32);
  const f32 = new Float32Array(data);
  const u32 = new Uint32Array(data);
  let uniform: GPUBuffer;
  let falls: Falls;
  let streams: Streams;
  let lakes: Lakes;
  let air: Air;

  return {
    name: 'water',
    get parts() {
      return { falls, streams, lakes, air, off };
    },
    async pipelines(eng: Engine) {
      uniform = eng.buffer('water', data.byteLength, GPUBufferUsage.UNIFORM);
      falls = new Falls(eng, uniform);
      streams = new Streams(eng, falls, uniform);
      lakes = new Lakes(eng, uniform);
      air = new Air(eng, falls);
      await Promise.all([falls.pipelines(), streams.pipelines(), lakes.pipelines(), air.pipelines()]);
    },
    async init(_eng, compiled) {
      const hydro = readHydro(await loadPacked('records', 'hydro.bin.gz', { shared: true, rank: 2 }));
      streams.init(hydro.segments);
      lakes.init(hydro.lakes);
      await Promise.all([falls.init(hydro, compiled), air.init()]);
    },
    resize() {
      falls.resize();
      streams.resize(falls.volume);
    },
    update(eng, f) {
      const { state } = f;
      const w = state.weather;
      clock.dt = state.paused ? 0 : f.dt * state.timeScale;
      clock.time += clock.dt;
      clock.swell = 1 + 1.7 * w.wetness;
      falls.update(f, clock);
      streams.update(f, clock);
      lakes.update(f);
      air.update(f, clock);
      postInputs.spray = air.spray;
      f32.set([clock.time, clock.dt, exposureTime(state), clock.swell, smoothstep(0.2, 1, w.wetness)]);
      u32[5] = falls.count;
      u32[6] = Falls.COMETS;
      f32[7] = saturate(w.precipHere * 5 + w.wetness * 0.5);
      eng.queue.writeBuffer(uniform, 0, data);
    },
    prepare(_, f) {
      falls.prepare(f);
    },
    gbuffer(_, __, pass) {
      streams.gbuffer(pass);
      lakes.gbuffer(pass);
    },
    shade(_, f) {
      streams.shade(f);
    },
    transparent(_, __, pass) {
      falls.draw(pass);
      air.draw(pass);
    },
  };
}
