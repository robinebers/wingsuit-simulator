import type { Module } from '../../engine/engine';
import { setWeatherGround } from '../../game/weather';
import { Bolt } from './bolt';
import { Fall } from './fall';

/** Falling snow and rain near the camera and lightning. The weather itself is src/game/weather.ts, surfaces are api.wgsl. */
export default function createWeatherModule(): Module & { force?: number } {
  const fall = new Fall();
  const bolt = new Bolt();
  return {
    name: 'weather',
    /** Tests can set how much falls at the camera, 0 .. 1. */
    force: undefined,
    async pipelines(eng) {
      await Promise.all([fall.pipelines(eng), bolt.pipelines(eng)]);
    },
    async init(eng, compiled) {
      setWeatherGround((x, z) => eng.world.heightAt(x, z));
      fall.init(eng);
      bolt.init(eng);
      await compiled;
      await fall.growAtlas(eng);
    },
    resize: (eng) => fall.resize(eng),
    update(eng, f) {
      fall.update(eng, f, this.force ?? f.state.weather.precipHere);
      bolt.update(eng, f);
    },
    prepare: (eng, f) => fall.prepare(eng, f),
    transparent(_eng, _f, pass) {
      bolt.transparent(pass);
      fall.transparent(pass);
    },
  };
}
