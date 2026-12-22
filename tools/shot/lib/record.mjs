// Deterministic recording: the page steps frame by frame with a fixed time step, every finished frame is read back and
// handed over in order. Used by clip.mjs and diff.mjs flicker. Also turns way points into camera poses.
import { UserError } from './common.mjs';

/**
 * o: { frames, dt, poses?, inflight? }. poses[i] = { pos, yaw, pitch, fov }. onFrame(i, raw) gets { w, h, format, space, data } in
 * canvas format and may return a promise; the page waits when it falls behind.
 */
export async function record(app, o, onFrame) {
  const got = new Map();
  let next = 0, failed = null;
  const pump = async () => {
    for (; got.has(next); next++) { const { frame, done } = got.get(next); got.delete(next); try { await onFrame(next, frame); } catch (e) { failed ??= e; } done(); }
  };
  let chain = Promise.resolve();
  // A frame that arrives twice (its first answer got lost) is simply confirmed again.
  app.ingest.onStream = (i, frame) => (i < next || got.has(i) ? Promise.resolve() : new Promise((done) => { got.set(i, { frame, done }); chain = chain.then(pump); }));
  try {
    await app.ev('recording', 60e3 + o.frames * 2000, async (cfg) => window.__wingTools.record(cfg), { frames: o.frames, dt: o.dt, poses: o.poses ?? null, inflight: o.inflight ?? 3 });
    await chain;
  } finally { app.ingest.onStream = null; }
  if (failed) throw failed;
  if (next !== o.frames) throw new UserError(`only ${next} of ${o.frames} frames arrived`);
}

const add = (a, b, k = 1) => a.map((v, i) => v + b[i] * k), sub = (a, b) => a.map((v, i) => v - b[i]), len = (a) => Math.hypot(...a);

/** Centripetal Catmull-Rom through the way points, flown at constant speed. Looks where it flies, a little ahead. */
export function flightPoses({ points, speed, fov = 80, lookAhead = 40, pitchOffset = 0 }, frames, fps) {
  if (points.length < 2) throw new UserError('a flight needs at least two way points');
  const P = [add(points[0], sub(points[0], points[1])), ...points, add(points.at(-1), sub(points.at(-1), points.at(-2)))];
  const line = [];
  for (let s = 1; s < P.length - 2; s++) {
    const [a, b, c, d] = [P[s - 1], P[s], P[s + 1], P[s + 2]], t0 = 0, t1 = t0 + Math.sqrt(len(sub(b, a))), t2 = t1 + Math.sqrt(len(sub(c, b))), t3 = t2 + Math.sqrt(len(sub(d, c)));
    const mix = (p, q, u, v, t) => p.map((x, i) => (x * (v - t) + q[i] * (t - u)) / (v - u));
    for (let k = 0; k < 200; k++) {
      const t = t1 + ((t2 - t1) * k) / 200, A1 = mix(a, b, t0, t1, t), A2 = mix(b, c, t1, t2, t), A3 = mix(c, d, t2, t3, t), B1 = mix(A1, A2, t0, t2, t), B2 = mix(A2, A3, t1, t3, t);
      line.push(mix(B1, B2, t1, t2, t));
    }
  }
  line.push(points.at(-1));
  const at = [0];
  for (let i = 1; i < line.length; i++) at.push(at[i - 1] + len(sub(line[i], line[i - 1])));
  const total = at.at(-1), end = sub(line.at(-1), line.at(-2)), dir = end.map((v) => v / len(end));
  let j = 0;
  const where = (s) => {
    if (s >= total) return add(line.at(-1), dir, s - total);
    if (at[j] > s) j = 0;
    while (at[j + 1] < s) j++;
    const u = (s - at[j]) / (at[j + 1] - at[j]);
    return add(line[j], sub(line[j + 1], line[j]), u);
  };
  const poses = [];
  for (let f = 0; f < frames; f++) {
    const s = (f / fps) * speed, pos = where(s), d = sub(where(s + lookAhead), pos);
    poses.push({ pos, yaw: ((Math.atan2(d[0], -d[2]) * 180) / Math.PI + 360) % 360, pitch: (Math.atan2(d[1], Math.hypot(d[0], d[2])) * 180) / Math.PI + pitchOffset, fov });
  }
  return { poses, length: total, duration: total / speed };
}
