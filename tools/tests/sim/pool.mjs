// Runs test jobs in parallel worker threads that share one copy of the terrain.
// usage: import { runJobs } from './pool.mjs'; await runJobs(new URL('./jobs/x.mjs', import.meta.url), jobs, { workers: 3 })
// A job module exports `run(job, world)` and returns plain data.
import { constants, getPriority, setPriority } from 'node:os';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { loadHeights, loadObstacles, SimWorld } from './load.mjs';

// The machine is shared: stay polite.
if (isMainThread && getPriority() < constants.priority.PRIORITY_BELOW_NORMAL) setPriority(constants.priority.PRIORITY_BELOW_NORMAL);

export async function runJobs(module, jobs, { workers = Number(process.env.WORKERS ?? 3), obstacles = true } = {}) {
  const heights = loadHeights(), { cliffs: _, ...extra } = obstacles ? loadObstacles() : {}, out = new Array(jobs.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(workers, jobs.length) }, () => new Promise((ok, no) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { module: String(module), heights, extra } });
    const give = () => { if (next < jobs.length) { const i = next++; w.postMessage({ i, job: jobs[i] }); } else { w.terminate(); ok(); } };
    w.on('message', (m) => { if (m.ready) return give(); if (m.error) return no(new Error(m.error)); out[m.i] = m.result; give(); });
    w.on('error', no);
  })));
  return out;
}

if (!isMainThread && workerData?.module) {
  const { run } = await import(workerData.module), { cliffs } = loadObstacles('cliffs'), world = new SimWorld({ heights: workerData.heights, ...workerData.extra, cliffs });
  parentPort.on('message', async ({ i, job }) => {
    try { parentPort.postMessage({ i, result: await run(job, world) }); } catch (e) { parentPort.postMessage({ error: `job ${JSON.stringify(job)}: ${e.stack}` }); }
  });
  parentPort.postMessage({ ready: true });
}
