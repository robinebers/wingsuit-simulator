#include "render/water/common.wgsl"

// Clumps of water on their way down. Stateless: slot c of a fall releases a clump again and again, everything about it
// follows from its number and the time since it left the lip, so there is nothing to warm up and nothing to drift.

@group(2) @binding(0) var<uniform> water: WaterU;
@group(2) @binding(1) var<storage, read> table: array<vec4f>;
@group(2) @binding(2) var<storage, read> falls: array<FallInfo>;
@group(2) @binding(3) var<storage, read> visible: array<Visible>;
@group(2) @binding(4) var<storage, read> sway: array<vec4f>;
@group(2) @binding(5) var<storage, read_write> comets: array<Comet>;

struct Place { p: vec3f, fell: f32, air: f32, radius: f32, free: f32, row: f32 }

/** Where a clump is `time` seconds after the lip. */
fn place(id: u32, slot: u32, time: f32, side: vec2f) -> Place {
  let base = id * FALL_ROWS * 3u;
  var lo = 0u; var hi = FALL_ROWS - 1u;
  while (hi - lo > 1u) { let m = (lo + hi) / 2u; if (table[base + m * 3u].w > time) { hi = m; } else { lo = m; } }
  let a0 = table[base + lo * 3u]; let a1 = table[base + hi * 3u];
  let f = clamp((time - a0.w) / max(a1.w - a0.w, 1e-3), 0.0, 1.0);
  let a = mix(a0, a1, f);
  let b = mix(table[base + lo * 3u + 1u], table[base + hi * 3u + 1u], f);
  let c = mix(table[base + lo * 3u + 2u], table[base + hi * 3u + 2u], f);
  let w = mix(sway[slot * FALL_ROWS + lo], sway[slot * FALL_ROWS + hi], f).zw;
  let xz = a.xy + w + side * a.z;
  return Place(vec3f(xz.x, c.w, xz.y), b.x, b.y, a.z, c.z, f32(lo) + f);
}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3u) {
  let slot = gid.x / water.comets;
  let c = gid.x % water.comets;
  var o: Comet;
  if (slot >= water.falls) { return; }
  let vis = visible[slot];
  if (c >= vis.comets) { comets[gid.x] = o; return; }
  let id = vis.id;
  let info = falls[id];
  let flow = swollen(info.flow, water.swell);

  // vis.comets clumps share the time a clump needs to come down, so the lip releases them at an even rate.
  let life = info.time / 1.12;
  let own = hashUf(c * 7919u + id * 104729u);
  let clock = water.time / life + (f32(c) + own * 0.8) / f32(vis.comets);
  let age = fract(clock) * life;
  let run = u32(floor(clock)) * 193u + c * 7919u + id * 104729u;
  let r1 = hashUf(run + 1u); let r2 = hashUf(run + 2u); let r3 = hashUf(run + 3u); let r4 = hashUf(run + 4u); let r5 = hashUf(run + 5u);

  // Big clumps fall faster than small ones, and more water comes in surges.
  let mass = exp(1.3 * (r1 - 0.45)) * (0.45 + 1.1 * smoothstep(0.25, 0.8, 0.5 + 0.5 * vnoise2(vec2f((water.time - age) / 2.3, info.seed * 91.0))));
  let speed = 1.14 + 0.24 * pow(mass, 0.4) * (0.6 + 0.4 * r2);
  let ang = r3 * 6.2831853;
  let side = vec2f(cos(ang), sin(ang)) * (0.80 * sqrt(r4));
  let time = age * speed;
  if (time >= info.time) { comets[gid.x] = o; return; }
  let now = place(id, slot, time, side);
  let was = place(id, slot, max(time - 0.55 * speed, 0.0), side);

  let kg = flow * 1000.0 * 0.45 * life / f32(vis.comets) * mass;
  var size = clamp(pow(kg / 10.0, 0.333), 0.22, 2.2);
  var gain = kg / 10.0 / (size * size);
  // The simulated clumps end after 46 m. Lower down they keep reforming out of the crowd: hold them at different ages.
  o.stage = clamp(sqrt(torn(now.fell, info.lip.y - now.p.y) / (2.0 * size)) - 1.0, 0.0, 2.3 + 2.6 * r5);
  let spread = 1.0 + 0.0045 * now.fell;
  size *= spread; gain /= spread * spread;
  // Gathers out of the smooth jet, bursts on rock, frays in gusts.
  gain *= smoothstep(1.5, 12.0, now.fell) * smoothstep(0.35, 0.9, now.free) * smoothstep(1.0, 0.985, time / info.time);
  gain *= 1.0 - 0.45 * r2 * smoothstep(1.5, 7.0, length(sway[MAX_FALLS * FALL_ROWS + slot].xyz));
  // Bursts stand out in the upper part and dissolve into veils and dust on the way down.
  gain *= mix(0.45, 0.12, smoothstep(60.0, 220.0, info.lip.y - now.p.y));
  gain *= 1.0 - farShare(distance(now.p, frame.camPos));
  if (gain < 0.01) { comets[gid.x] = o; return; }

  o.head = now.p - frame.camPos;
  o.size = size;
  o.axis = normalize(was.p - now.p + vec3f(0.0, 0.01, 0.0));
  o.gain = gain;
  let lit = now.p;
  o.sun = sunLight(lit) * terrainSunVisibility(lit) * silt(water.turbid);
  o.amb = (ambientLight(lit, vec3f(0.0, 1.0, 0.0)) + ambientLight(lit, vec3f(0.0, -1.0, 0.0))) / (2.0 * PI) * silt(water.turbid);
  o.look = (floor(r1 * 7.999) + 0.15) * select(1.0, -1.0, r2 > 0.5);
  comets[gid.x] = o;
}

// Shreds: small torn clumps around the height of the camera, only in the fall next to it. They give the water depth and
// sharp strands where the body alone would be a soft cloud.
const SHREDS = @{SHREDS}u;
const SPAN = 56.0;

@compute @workgroup_size(64) fn shreds(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= SHREDS) { return; }
  let at = MAX_FALLS * water.comets + i;
  var o: Comet;
  let slot = water.falls - 1u;
  let vis = visible[slot];
  if (vis.dist > 140.0) { comets[at] = o; return; }
  let info = falls[vis.id];
  let base = vis.id * FALL_ROWS * 3u;
  let h1 = hashUf(i * 9u + 1u);
  let speed = 15.0 + 8.0 * hashUf(i * 9u + 2u);
  let phase = (h1 * SPAN - speed * water.time - frame.camPos.y) / SPAN;
  let y = (fract(phase) - 0.5) * SPAN;
  let r = i * 9u + (u32(i32(floor(phase))) & 0xffffu) * 7919u;       // a new look for every pass through the window
  let h2 = hashUf(r + 3u); let h3 = hashUf(r + 4u); let h4 = hashUf(r + 5u); let h5 = hashUf(r + 6u);
  let v = (info.lip.y - frame.camPos.y - y) / info.drop;
  if (v <= 0.0 || v >= 1.0) { comets[at] = o; return; }
  let row = min(u32(v * f32(FALL_ROWS - 1u)), FALL_ROWS - 2u);
  let f = v * f32(FALL_ROWS - 1u) - f32(row);
  let a = mix(table[base + row * 3u], table[base + row * 3u + 3u], f);
  let b = mix(table[base + row * 3u + 1u], table[base + row * 3u + 4u], f);
  let c = mix(table[base + row * 3u + 2u], table[base + row * 3u + 5u], f);
  let w0 = sway[slot * FALL_ROWS + row]; let w1 = sway[slot * FALL_ROWS + row + 1u];
  let w = mix(w0, w1, f);
  let side = vec2f(cos(h2 * 6.2831853), sin(h2 * 6.2831853)) * (0.95 * sqrt(h3)) * a.z;
  let p = vec3f(a.x + w.x, info.lip.y - v * info.drop, a.y + w.y) + vec3f(side.x, 0.0, side.y);
  let flow = swollen(info.flow, water.swell);
  o.head = p - frame.camPos;
  let dist = length(o.head);
  let edge = 1.0 - smoothstep(SPAN * 0.34, SPAN * 0.5, abs(y));
  o.size = (0.22 + 0.34 * h4) * clamp(0.6 + a.z * 0.10, 0.6, 1.5);
  o.gain = edge * smoothstep(6.0, 26.0, b.x) * smoothstep(0.4, 0.9, c.z) * (1.0 - smoothstep(70.0, 140.0, dist)) * (0.5 + 2.2 * h5 * h5) * clamp(sqrt(flow) * 2.0, 0.3, 1.4);
  if (o.gain < 0.01) { o.size = 0.0; comets[at] = o; return; }
  let lean = (w1.xy - w0.xy) / (info.drop / f32(FALL_ROWS - 1u));    // the veil's slope in the wind
  o.axis = normalize(vec3f(-lean.x, 1.0, -lean.y));
  o.stage = 2.9 + 2.05 * h3;
  o.sun = sunLight(p) * terrainSunVisibility(p) * silt(water.turbid);
  o.amb = (ambientLight(p, vec3f(0.0, 1.0, 0.0)) + ambientLight(p, vec3f(0.0, -1.0, 0.0))) / (2.0 * PI) * silt(water.turbid);
  o.look = (floor(h4 * 7.999) + 0.72) * select(1.0, -1.0, h2 > 0.5);
  comets[at] = o;
}
