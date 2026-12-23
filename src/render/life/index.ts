/** Everything alive or on the move: paragliders, birds, cows, people, trains, cars. See docs/assets/life.md. */
import type { Engine, FrameInfo, Module } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import { Actors, lifeClock } from './actors';
import { Bodies } from './bodies';
import { Cast } from './cast';
import { Contrails } from './contrail';
import { loadLife } from './data';
import { Props } from './props';
import { Rings } from './rings';
import { Wake } from './wake';
import { Wings } from './wings';

export interface LifeModule extends Module {
  /** What the last frame drew: for tests. */
  stats(): Record<string, number>;
}

export default function createLife(): LifeModule {
  let actors: Actors;
  const bodies = new Bodies();
  const wings = new Wings();
  let cast: Cast;
  const contrails = new Contrails();
  const wake = new Wake();
  const rings = new Rings();
  const props = new Props();
  let prevCam: Vec3 | null = null;

  return {
    name: 'life',
    stats: () => ({ ...bodies.stats, ...wings.stats }),
    async pipelines(eng) {
      await Promise.all([bodies.pipelines(eng), wings.pipelines(eng), contrails.pipelines(eng), wake.pipelines(eng), rings.pipelines(eng), props.pipelines(eng)]);
    },
    async init(eng) {
      const [data] = await Promise.all([loadLife(), eng.loaded]);
      actors = new Actors(data, (x, z) => eng.world.heightAt(x, z));
      const bin = eng.buffer('life data', new Uint8Array(data.bin), GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE);
      bodies.init(eng, data, bin);
      wings.init(eng, data, bin);
      contrails.init(eng);
      wake.init(eng);
      rings.init(eng);
      props.init(eng);
      cast = new Cast(actors, bodies, eng.world);
    },
    update(eng: Engine, f: FrameInfo) {
      const { state, view } = f;
      const restart = state.events.some((e) => e.type === 'reset');
      if (restart) lifeClock.t = 0;
      const dt = state.paused ? 0 : state.dt * state.timeScale * lifeClock.rate;
      lifeClock.t += dt;
      const first = prevCam === null;
      actors.update(state, dt, restart || first);
      if (f.cut || first) prevCam = [...view.pos];
      const pixelAngle = (2 * Math.tan(view.fovY / 2)) / eng.displaySize[1];
      wings.update(eng, f, prevCam!, actors.gliders, pixelAngle, restart || first);
      contrails.update(eng, f);
      wake.update(eng, f);
      rings.update(eng, f);
      props.update(eng, f, prevCam!, restart || first);
      bodies.begin();
      cast.offer(eng, f, prevCam!, pixelAngle, dt, restart || first);
      bodies.end(eng);
      prevCam = [...view.pos];
    },
    prepare(eng, f) {
      bodies.prepare(eng, f);
    },
    shadow(_eng, _f, pass, cascade) {
      wings.draw(pass, 1 + cascade);
      bodies.draw(pass, 1 + cascade);
      props.draw(pass, 1 + cascade);
    },
    gbuffer(_eng, _f, pass) {
      bodies.draw(pass, 0);
      wings.draw(pass, 0);
      props.draw(pass, 0);
    },
    transparent(_eng, _f, pass) {
      contrails.draw(pass);
      rings.draw(pass);
      wake.draw(pass);
    },
  };
}
