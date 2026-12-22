// The gap field must never promise more free space than there is. Samples random points around the deck and walks the promised
// distance in random directions, looking for cloud. Prints violations by distance from the centre of the maps.
import { done, openBench } from './bench.mjs';
const b = await openBench({ size: [320, 200] });
let bad = 0;
try {
  await b.view('valley', { frames: 30 });
  const n = 60000, pts = Array.from({ length: n }, (_, i) => { const r = 200 * Math.pow(300, Math.random()), a = Math.random() * 6.283; return [-500 + r * Math.cos(a), 2350 + Math.random() * 900, 900 + r * Math.sin(a), Math.random()]; });
  const out = await b.ev((p) => __sky.cloudWgsl(`fn f(v: vec4f) -> vec4f {
    let gap = decodeGap(textureSampleLevel(lightA, sLinearClamp, volumeUvw(v.xyz), 0.0).a);
    let a = v.w * 6.283; let y = fract(v.w * 97.0) * 0.6 - 0.3; let d = vec3f(cos(a) * sqrt(1.0 - y * y), y, sin(a) * sqrt(1.0 - y * y));
    var worst = -1e3; var at = 0.0;
    for (var i = 0; i < 24; i++) { let t = gap * f32(i) / 24.0; let q = v.xyz + d * t; let s = cloudAt(q, envAt(q.xz), 12.0); if (s.ext > 0.0 && s.depth > worst) { worst = s.depth; at = t; } }
    return vec4f(gap, worst, at, length(v.xz - vec2f(-500.0, 900.0))); }`, p), pts);
  for (const [lo, hi] of [[0, 1000], [1000, 3000], [3000, 8000], [8000, 20000], [20000, 60000]]) {
    const s = out.filter((o) => o[3] >= lo && o[3] < hi), free = s.filter((o) => o[0] > 0), v = free.filter((o) => o[1] > 0);
    const rate = v.length / Math.max(free.length, 1);
    if (rate > 0.004) bad++;
    console.log(`${lo / 1000} to ${hi / 1000} km: free ${(100 * free.length / s.length).toFixed(0)} %, mean gap ${(free.reduce((a, o) => a + o[0], 0) / Math.max(free.length, 1)).toFixed(0)} m, violations ${(100 * rate).toFixed(2)} %`);
  }
} finally { await b.close(); }
done(bad || b.errors.length ? 1 : 0);
