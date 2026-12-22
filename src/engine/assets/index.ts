/**
 * Asset pipeline: turns the files in public/ into GPU textures and typed arrays without stalling the page.
 *
 *   import { AssetProgress, loadColorLevel, loadHeightLevel, loadLayerArray, warmUpWorkers } from './engine/assets';
 *
 *   warmUpWorkers();                          // first thing on the page, they start while the rest of the code loads
 *   const progress = new AssetProgress();
 *   const [height, color, rock] = await Promise.all([
 *     loadHeightLevel(device, levels.L0, progress.task('heights', levels.L0.bytes)),
 *     loadColorLevel(device, colors.L0, { onProgress: progress.task('aerial', colors.L0.bytes) }),
 *     loadLayerArray(device, ['rock.avif', 'scree.avif'], { kind: 'normal-rough-ao', base: '/materials/', onProgress: progress.task('rock', 9e6) }),
 *   ]);
 *   // meanwhile in every frame: bar.value = progress.tick(dt)
 *   // height.texture, height.minmax for the GPU; height.cpu, height.peaks, height.min, height.max for the simulation
 *
 * Good to know
 * - File names are relative to `world/`. Pass `base` for another folder, or an address that starts with `/`.
 * - Downloads, unpacking and decoding run in up to six module workers, compression and mips on the GPU. Start all loaders
 *   at the same time: together they keep their temporary memory below 600 MB and wait for each other if they have to.
 * - A loader rejects with an AssetError whose `url` names the file. Network errors and 5xx answers are tried three more times.
 * - The device needs ASSET_FEATURES. Height rasters are r16unorm and rg16unorm, which WebGPU cannot filter: bind them as
 *   `unfilterable-float` and use textureLoad.
 * - Packing of material images, measured quality and the tests are described in docs/assets/assets.md.
 */
export { ASSET_FEATURES, inTurn, temporaryMemory } from './gpu';
export { AssetError, fetchBytes, type FetchOptions, type ProgressFn } from './fetch';
export { AssetProgress } from './progress';
export type { LoadOptions, TileLevel, TileRef } from './tiles';
export { loadHeightLevel, loadSurfaceLevel, MINMAX_BLOCK, type HeightLevel, type HeightLevelInfo, type Peaks, type SurfaceLevel } from './heights';
export { laterTiles, loadColorLevel } from './color';
export { loadLayerArray, loadStacks, loadTexture, type LayerKind, type LayerOptions, type Stack, type TextureOptions } from './textures';
export { finer, finerSampler, type Finer, type FinerSet } from './finer';
export { GradualEncoder, gradualPipelines, type GradualOptions, type Place } from './gradual';
export { forgetFiles, loadBytes, loadGLB, loadGzip, loadJSON, loadPacked } from './files';
export { later, pending, startLater, uploadSlowly } from './later';
export { parseGLB, type GLB, type GLBAnimation, type GLBChannel, type GLBImage, type GLBMaterial, type GLBMesh, type GLBMorph, type GLBNode, type GLBPrimitive, type GLBSkin } from './glb';
export { BlockEncoder, blockTextureFormat, createBlockTexture, type BlockFormat } from './bcn';
export { generateMips, type MipFilter } from './mips';

import { colorPipelines } from './color';
import { heightPipelines } from './heights';
import { pool } from './pool';
import { texturePipelines } from './textures';
/** Requests the pipelines of all loaders before the first file is there. A loader waits for the ones it needs. */
export const compileLoaders = (device: GPUDevice): void => void Promise.all([heightPipelines(device), colorPipelines(device), texturePipelines(device)]).catch(() => {});
/** Starts the workers early, for example while the page fetches its manifests. */
export const warmUpWorkers = (): void => void pool.warmUp();
/** Files with a `rank` wait from now on until those without one are there, and firstAsked() tells that no more of these will be asked for. */
export const holdFiles = (): void => pool.hold();
export const firstAsked = (): void => pool.firstAsked();
/** Ends the workers and frees their memory. They also end by themselves after 15 idle seconds. */
export const stopWorkers = () => pool.dispose();
