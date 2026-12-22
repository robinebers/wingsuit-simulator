import { loadGzip, loadJSON } from '../engine/assets';
import type { World as EngineWorld } from '../engine/world';
import type { ExitFile } from '../game/exits';
import { cleanSurvey } from '../render/trees/survey';
import { windAt, windGround } from '../game/wind';
import { CliffField, type CliffInfo } from './cliffs';
import { createInput } from './input';
import { LINES } from './lines';
import { idleInput } from './pilot';
import { Sim, type InputSource, type SimOptions } from './sim';
import { parseBuildings, parseTrees } from './files';
import { SimWorld, type BuildingData, type CableData, type TreeData } from './world';

export { Sim, STEP, type InputSource, type SimOptions } from './sim';
export { CliffField, type CliffInfo } from './cliffs';
export { SimWorld, buildPyramid, assembleTiles, SURFACE } from './world';
export type { WorldData, HeightRaster, TreeData, BuildingData, CableData, Hit } from './world';
export type { InputFrame } from './pilot';
export type { FlightLine } from './autopilot';
export { createInput } from './input';
export { LINES } from './lines';

/** The simulation on any world with any input. Without input nobody touches the controls. */
export function createSim(world: SimWorld, input: InputSource = { poll: idleInput }, options: SimOptions = {}): Sim {
  return new Sim(world, input, { lines: LINES, ...options });
}

const optional = async <T>(what: string, load: () => Promise<T>): Promise<T | undefined> => {
  try {
    return await load();
  } catch (e) {
    console.info(`[sim] flying without ${what}:`, (e as Error)?.message ?? e);
    return undefined;
  }
};

const remember = {
  get: (k: string) => {
    try {
      return sessionStorage.getItem(`wing.${k}`);
    } catch {
      return null;
    }
  },
  set: (k: string, v: string) => {
    try {
      sessionStorage.setItem(`wing.${k}`, v);
    } catch {
      /* private window: the choice lasts until the reload */
    }
  },
};

/** Everything the game shell needs: rasters from the engine, the rest from public/world. Missing files are skipped. */
export async function createSimFromEngine(engine: EngineWorld, canvas: HTMLCanvasElement): Promise<Sim> {
  const [exits, trees, buildings, cables, cliffs] = await Promise.all([
    optional('exits.json', () => loadJSON<ExitFile>('exits.json')),
    optional('trees', () => loadTrees(engine)),
    optional('buildings', loadBuildings),
    optional('cables', loadCables),
    optional('cliffs', loadCliffs),
  ]);
  const world = SimWorld.fromRasters(engine.rasters, { trees, buildings, cables, cliffs, surfaces: engine.classes });
  const ground = windGround(engine);
  const wind: SimOptions['wind'] = (x, y, z, weather, sun, out) => windAt(x, y, z, weather, sun, ground, out);
  const sim = createSim(world, createInput(canvas), { exits, wind });
  // The camera distance stays for the session, also after a reload.
  const kept = Number(remember.get('zoom'));
  if (kept) sim.rig.zoomBy(Math.log(kept));
  window.addEventListener('pagehide', () => remember.set('zoom', String(sim.rig.zoom)));
  // For the console and for tools: __sim.skip(40), __sim.spawn({ x, y, z, heading }), __sim.rig.mode = 'helmet'.
  (window as unknown as { __sim: Sim }).__sim = sim;
  return sim;
}

interface TreeFile {
  count: number;
  file: string;
  stride: number;
  species: { id: number; name: string }[];
}
async function loadTrees(engine: EngineWorld): Promise<TreeData> {
  const m = await loadJSON<TreeFile>('trees.json');
  const raw = await loadGzip(m.file, { size: m.count * m.stride });
  // The same corrections as on screen, so that nobody hits a tree that is not drawn. A height of 0 means there is none.
  cleanSurvey(raw, m.count, (x, z) => engine.heightAt(x, z));
  let kept = 0;
  for (let o = 0; o < m.count * m.stride; o += m.stride) {
    if (!raw[o + 8]) continue;
    if (o !== kept * m.stride) raw.copyWithin(kept * m.stride, o, o + m.stride);
    kept++;
  }
  return parseTrees(raw.subarray(0, kept * m.stride), { ...m, count: kept });
}
async function loadBuildings(): Promise<BuildingData> {
  const m = await loadJSON<{ bin: string; rawBytes: number; sections: { buildings: { offset: number; stride: number; count: number } } }>('buildings.json');
  return parseBuildings(await loadGzip(m.bin, { size: m.rawBytes }), m.sections.buildings);
}
async function loadCliffs(): Promise<CliffField> {
  const { sdf } = await loadJSON<{ sdf: CliffInfo & { file: string; raw?: number } }>('cliffs.json');
  return new CliffField(await loadGzip(sdf.file, { size: sdf.raw }), sdf);
}
const loadCables = async (): Promise<CableData> => Float32Array.from((await loadJSON<{ collision: { data: number[] } }>('lines.json')).collision.data);
