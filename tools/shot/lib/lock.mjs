// The GPU slots of this machine: a counting semaphore for everybody who renders, first come first served.
//
//   locks/slots                      how many may render at the same time (a number; 6 when the file is missing)
//   locks/queue/<time>-<pid>-<n>     who waits, in order of arrival
//   locks/shared/<pid>-<n>.json      who holds one slot
//   locks/exclusive/owner.json       the one that measures and holds all slots
//   locks/mutex                      held for about a millisecond while somebody looks and decides
//
// A measurement goes when everybody who came earlier is done; whoever comes later waits for it. If a long job keeps it waiting,
// it lets the others pass from time to time, so nobody starves. Entries of dead processes do not count: the pid must exist and
// must have started when the entry says it did. WING_SINCE=1 goes to the head of the queue.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { S, UserError, note, onEnd, pauseTimeout, sleep } from './common.mjs';

const DIR = path.join(S, 'locks'), QUEUE = path.join(DIR, 'queue'), SHARED = path.join(DIR, 'shared'), EXCL = path.join(DIR, 'exclusive'), MUTEX = path.join(DIR, 'mutex'), SLOTS = path.join(DIR, 'slots');
const HOLD_BACK = 45e3, LET_PASS = 30e3; // a waiting measurement keeps later ones out for 45 s, then lets them pass for 30 s, and so on

/** How many jobs may use the GPU at the same time, for the whole machine. Change it with: node tools/shot/lock.mjs --slots 3 */
export function gpuSlots() {
  try { return Math.max(1, Math.floor(Number(fs.readFileSync(SLOTS, 'utf8')))) || 6; } catch { return 6; }
}
export function setGpuSlots(n) { fs.mkdirSync(DIR, { recursive: true }); fs.writeFileSync(SLOTS, String(n)); }

// ------------------------------------------------------------------------------------------------- entries

function startedAt(pid) {
  try { return execFileSync('/bin/ps', ['-o', 'lstart=', '-p', String(pid)], { encoding: 'utf8', env: { LC_ALL: 'C' } }).trim(); } catch { return ''; }
}
const known = new Map(); // pid + start time that ps has confirmed once; from then on a signal test is enough
function alive(o) {
  if (!o?.pid) return false;
  try { process.kill(o.pid, 0); } catch (e) { if (e.code !== 'EPERM') return false; }
  const key = `${o.pid} ${o.started}`;
  if (!known.has(key)) known.set(key, !o.started || startedAt(o.pid) === o.started);
  return known.get(key);
}
const readJson = (f) => { try { return JSON.parse(fs.readFileSync(f, 'utf8')); } catch { return null; } };
const age = (f) => Date.now() - (fs.statSync(f, { throwIfNoEntry: false })?.mtimeMs ?? 0);

/** Live entries of a directory in the order of their names. Removes the ones of dead processes. */
function entries(dir) {
  let names = [];
  try { names = fs.readdirSync(dir).sort(); } catch { return []; }
  const out = [];
  for (const n of names) {
    const file = path.join(dir, n), o = readJson(file);
    if (o && alive(o)) out.push({ ...o, file });
    else if (o || age(file) > 3000) fs.rmSync(file, { force: true });
  }
  return out;
}
function exclusiveOwner() {
  if (!fs.existsSync(EXCL)) return null;
  const o = readJson(path.join(EXCL, 'owner.json'));
  if (o ? alive(o) : age(EXCL) < 3000) return o ?? { what: 'a measurement that is starting', pid: 0 };
  fs.rmSync(EXCL, { recursive: true, force: true });
  return null;
}

/** Runs fn (synchronous!) while no other process looks at or changes the entries. */
async function critical(fn) {
  for (;;) {
    try { fs.mkdirSync(MUTEX); } catch (e) {
      if (e.code === 'ENOENT') fs.mkdirSync(DIR, { recursive: true });
      else if (e.code !== 'EEXIST') throw e;
      else if (fs.existsSync(MUTEX) && age(MUTEX) > 3000) { try { fs.rmdirSync(MUTEX); } catch { /* somebody was faster */ } } else await sleep(2 + Math.random() * 10);
      continue;
    }
    try { return fn(); } finally { try { fs.rmdirSync(MUTEX); } catch { /* taken for stale */ } }
  }
}

const secs = (iso) => Math.round((Date.now() - Date.parse(iso)) / 1000);
const who = (l) => l.map((o) => `${o.what}${o.since ? ` ${secs(o.since)} s` : ''}`).join(', ');
const holdsBack = (q) => !q.head || (Date.now() - q.head) % (HOLD_BACK + LET_PASS) < HOLD_BACK;

/** Takes the slot if it is this ticket's turn. Returns null on success, else the reason to wait. Runs inside critical(). */
function admit(me) {
  const queue = entries(QUEUE), pos = queue.findIndex((q) => q.file === me.file), ahead = pos < 0 ? [] : queue.slice(0, pos);
  const running = entries(SHARED), owner = exclusiveOwner(), slots = gpuSlots();
  if (pos < 0) fs.writeFileSync(me.file, JSON.stringify(me)); // cannot happen unless somebody tidied up the directory by hand
  const mine = { pid: me.pid, started: me.started, what: me.what, since: new Date().toISOString() };
  if (owner) return `${owner.what} measures and needs the GPU for itself`;
  if (me.kind === 'exclusive') {
    if (ahead.length || running.length) {
      if (!ahead.length && !me.head) { me.head = Date.now(); fs.writeFileSync(me.file, JSON.stringify(me)); }
      return `it needs all ${slots} slots, in use: ${who(running) || 'none'}${ahead.length ? `, ${ahead.length} came earlier` : ''}`;
    }
    fs.mkdirSync(EXCL);
    fs.writeFileSync(path.join(EXCL, 'owner.json'), JSON.stringify(mine));
  } else {
    const wall = ahead.find((q) => q.kind === 'exclusive' && holdsBack(q)), first = ahead.filter((q) => q.kind === 'shared').length;
    if (wall) return `${wall.what} came earlier and waits to measure alone`;
    if (first >= slots - running.length) return `${running.length} of ${slots} slots in use (${who(running)})${first ? `, ${first} came earlier` : ''}`;
    fs.mkdirSync(SHARED, { recursive: true });
    fs.writeFileSync(me.entry, JSON.stringify(mine));
  }
  fs.rmSync(me.file, { force: true });
  return null;
}

// ------------------------------------------------------------------------------------------------- the lock

let seq = 0;
/** When this process first asked. It keeps its place when it asks again: whoever holds a loaded game should be done with it soon. */
let arrived = Number(process.env.WING_SINCE ?? 0);
/** What this process holds. It never needs more than one slot: taking it again inside only counts. */
const held = { kind: null, depth: 0, free: null };

async function acquire(kind, what, maxWaitS) {
  if (held.kind) {
    if (kind === 'exclusive' && held.kind === 'shared') throw new UserError('this process already holds a normal GPU slot, take the exclusive one first');
    held.depth++;
    return release;
  }
  fs.mkdirSync(QUEUE, { recursive: true });
  const n = seq++, started = startedAt(process.pid);
  arrived ||= Date.now();
  const me = { pid: process.pid, started, what, kind, since: new Date().toISOString(), file: path.join(QUEUE, `${String(arrived).padStart(14, '0')}-${process.pid}-${n}.json`), entry: path.join(SHARED, `${process.pid}-${n}.json`) };
  fs.writeFileSync(me.file, JSON.stringify(me));
  const free = onEnd(() => {
    fs.rmSync(me.file, { force: true });
    fs.rmSync(me.entry, { force: true });
    if (kind === 'exclusive' && readJson(path.join(EXCL, 'owner.json'))?.pid === process.pid) fs.rmSync(EXCL, { recursive: true, force: true });
  });
  const goOn = pauseTimeout(), t0 = Date.now(); // waiting for others is not the tool's own time
  let said = false;
  for (;;) {
    const why = await critical(() => admit(me));
    if (!why) break;
    if (!said && Date.now() - t0 > 400) { said = true; note(`waiting for the GPU: ${why}`); }
    if (Date.now() - t0 > maxWaitS * 1000) { await free(); throw new UserError(`no GPU slot after ${maxWaitS} s: ${why}`); }
    await sleep(120 + Math.random() * 160);
  }
  goOn();
  if (said) note(`${kind === 'exclusive' ? 'alone on the GPU' : 'got a GPU slot'} after ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  Object.assign(held, { kind, depth: 1, free });
  return release;
}
async function release() {
  if (!held.kind || --held.depth > 0) return;
  await freeSlot();
}

/** Gives the slot back now, however often it was taken. openApp does this when its page closes. */
export async function freeSlot() {
  const { free } = held;
  Object.assign(held, { kind: null, depth: 0, free: null });
  await free?.();
}
export const slotKind = () => held.kind;

/** Waits for one of the GPU slots. Returns the function that gives it back. */
export const lockShared = (what, maxWaitS = 3600) => acquire('shared', what, maxWaitS);
/** Waits until nobody else uses the GPU and keeps everybody out. For measuring. Returns the function that gives it back. */
export const lockExclusive = (what, maxWaitS = 3600) => acquire('exclusive', what, maxWaitS);

/**
 * Runs fn while holding a GPU slot (or all of them) and returns its result:
 *   const pixels = await withGpuSlot('my bake', () => renderSomething());
 * Do only the GPU work inside: encode, compare and write files afterwards.
 */
export async function withGpuSlot(name, fn, { exclusive = false } = {}) {
  const done = await (exclusive ? lockExclusive : lockShared)(name);
  try { return await fn(); } finally { await done(); }
}

export function lockStatus() {
  return { slots: gpuSlots(), exclusive: exclusiveOwner(), shared: entries(SHARED), queue: entries(QUEUE) };
}
