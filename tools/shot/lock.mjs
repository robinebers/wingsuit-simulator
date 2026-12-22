// Runs any command in a GPU slot, for example a Blender render or your own test script:
//   node tools/shot/lock.mjs -- blender -b -P render.py             one slot
//   node tools/shot/lock.mjs --exclusive -- node my-benchmark.mjs   alone
//   node tools/shot/lock.mjs --status                               who holds slots, who waits, who uses the GPU
//   node tools/shot/lock.mjs --slots 3                              how many may render at once, for the whole machine
import path from 'node:path';
import { spawn } from 'node:child_process';
import { UserError, onEnd, run, sleep } from './lib/common.mjs';
import { describeUsers, watchGpu } from './lib/gpu-users.mjs';
import { gpuSlots, lockStatus, setGpuSlots, withGpuSlot } from './lib/lock.mjs';

await run(async () => {
  const a = process.argv.slice(2), cut = a.indexOf('--');
  if (a.includes('--status')) {
    const s = lockStatus(), done = watchGpu();
    await sleep(1000);
    const line = (o) => `${o.what} (pid ${o.pid}, ${Math.round((Date.now() - Date.parse(o.since)) / 1000)} s${o.kind === 'exclusive' ? ', wants all slots' : ''})`;
    console.log(`slots:    ${s.shared.length} of ${s.slots} in use\nrunning:  ${[...(s.exclusive ? [s.exclusive] : []), ...s.shared].map(line).join(', ') || 'nobody'}\nwaiting:  ${s.queue.map(line).join(', ') || 'nobody'}\nGPU now:  ${describeUsers(done()) || 'idle'}`);
    return 0;
  }
  if (a[0] === '--slots') {
    const n = Number(a[1]);
    if (!Number.isInteger(n) || n < 1 || n > 32) throw new UserError('--slots needs a number from 1 to 32');
    setGpuSlots(n);
    console.log(`${gpuSlots()} jobs may use the GPU at the same time from now on`);
    return 0;
  }
  const [cmd, ...args] = cut < 0 ? [] : a.slice(cut + 1);
  if (!cmd) throw new UserError('usage: node tools/shot/lock.mjs [--exclusive] -- command args...   or --status, --slots n');
  return withGpuSlot([path.basename(cmd), ...args].join(' ').slice(0, 50), () => {
    const p = spawn(cmd, args, { stdio: 'inherit' });
    onEnd(() => p.kill());
    return new Promise((ok, no) => { p.on('error', (e) => no(new UserError(e.message))); p.on('exit', (code, sig) => ok(sig ? 1 : code)); });
  }, { exclusive: a.slice(0, cut).includes('--exclusive') });
});
