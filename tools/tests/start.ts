import { finer, forgetFiles, startLater } from '../../src/engine/assets';
import type { Engine } from '../../src/engine/engine';
import { streaming } from '../../src/engine/streaming';
import type { World } from '../../src/engine/world';

/** Starts the engine of a test page as main.ts does it: with everything that streams in, and with what the modules load later. */
export async function start(eng: Engine, world: World) {
  eng.add(finer(eng.device));
  eng.add(streaming(() => world.photo, finer(eng.device), new URLSearchParams(location.search).has('still')));
  if (world.photo) eng.add(world.photo);
  await Promise.all(eng.init(world).values());
  forgetFiles();
  startLater();
}
