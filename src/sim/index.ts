import { loadJSON, loadPacked } from '../engine/assets';
import { yieldToMain } from '../engine/assets/gpu';
import type { World as EngineWorld } from '../engine/world';
import type { ExitFile } from '../game/exits';
import { windAt, windGround } from '../game/wind';
import { CliffField, type CliffInfo } from './cliffs';
import { createInput } from './input';
import { LINES } from './lines';
import { idleInput } from './pilot';
import { Sim, type InputSource, type SimOptions } from './sim';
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

/** The camera distance stays for the session, also after a reload. Read early: the first look into this storage can take a while. */
const zoom = Number(remember.get('zoom'));

/** Everything the game shell needs: rasters from the engine, the rest from public/world. Missing files are skipped. */
export async function createSimFromEngine(engine: EngineWorld, canvas: HTMLCanvasElement): Promise<Sim> {
  const [exits, trees, buildings, cables, cliffs] = await Promise.all([
    optional('exits.json', () => loadJSON<ExitFile>('exits.json')),
    optional('trees', loadTrees),
    optional('buildings', loadBuildings),
    optional('cables', loadCables),
    optional('cliffs', loadCliffs),
  ]);
  // Three short tasks instead of a long one.
  await yieldToMain();
  const world = SimWorld.fromRasters(engine.rasters, { trees, buildings, cables, cliffs, surfaces: engine.classes });
  await yieldToMain();
  const ground = windGround(engine);
  const wind: SimOptions['wind'] = (x, y, z, weather, sun, out) => windAt(x, y, z, weather, sun, ground, out);
  const sim = createSim(world, createInput(canvas), { exits, wind });
  if (zoom) sim.rig.zoomBy(Math.log(zoom));
  window.addEventListener('pagehide', () => remember.set('zoom', String(sim.rig.zoom)));
  // For the console and for tools: __sim.skip(40), __sim.spawn({ x, y, z, heading }), __sim.rig.mode = 'helmet'.
  (window as unknown as { __sim: Sim }).__sim = sim;
  return sim;
}

// Modules that draw these things have asked for the same files already.
const shared = { shared: true };
const loadTrees = async (): Promise<TreeData> => { const { solid } = await loadPacked('trees', 'trees.bin.gz', shared); return solid; };
const loadBuildings = async (): Promise<BuildingData> => (await loadPacked('houses', 'buildings.bin.gz', shared)).solid;
async function loadCliffs(): Promise<CliffField> {
  const { sdf } = await loadJSON<{ sdf: CliffInfo & { file: string } }>('cliffs.json');
  return new CliffField(await loadPacked('bricks', sdf.file, shared), sdf);
}
async function loadCables(): Promise<CableData> {
  const { data, about } = await loadPacked('records', 'lines.bin.gz', shared);
  return new Float32Array(data.buffer, about.at[1], (about.at[2] - about.at[1]) / 4);
}
