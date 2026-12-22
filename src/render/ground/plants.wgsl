// Plants the flowers, broad leaves and dwarf shrubs. Runs on the same visible tiles as the grass (grow.wgsl) with the same
// idea: octaves of a world-anchored lattice, every plant belongs to one octave and shrinks away at the end of its range.
#include "render/ground/common.wgsl"
#include "render/ground/instance.wgsl"

struct DrawArgs { indexCount: u32, instanceCount: atomic<u32>, firstIndex: u32, baseVertex: u32, firstInstance: u32 }
struct TilesRead { count: u32, y: u32, z: u32, _pad: u32, list: array<vec4i> }

const FLOWERS = 9u;                       // meshes 0..8 are meadow plants, then shrubs
const SPECIES = 13u;
const BINS = @{BINS}u;                    // two levels per meadow plant, three per shrub, then the dots
const DOTS = BINS - 1u;
const CAPS = array<u32, BINS>(@{CAPS});
const BASES = array<u32, BINS>(@{BASES});
const HEIGHT = array<f32, SPECIES>(@{HEIGHTS});
const SIZE = array<f32, SPECIES>(@{SIZES});
const TILE0 = 0.625;
const REACH = 12.0;

// Far flowers are coloured dots: petal colour and width of the bloom in metres.
const BLOOM = array<vec4f, FLOWERS>(
  vec4f(0.80, 0.54, 0.012, 0.030), vec4f(0.84, 0.54, 0.010, 0.032), vec4f(0.52, 0.19, 0.34, 0.034), vec4f(0.78, 0.76, 0.66, 0.048), vec4f(0.29, 0.19, 0.55, 0.040),
  vec4f(0.80, 0.80, 0.79, 0.050), vec4f(0.42, 0.10, 0.34, 0.040), vec4f(0.68, 0.64, 0.57, 0.018), vec4f(0.0));

@group(3) @binding(0) var<storage, read> tiles: TilesRead;
@group(3) @binding(1) var<storage, read_write> args: array<DrawArgs, BINS>;
@group(3) @binding(2) var<storage, read_write> plants: array<Inst>;

fn bin(species: u32, lod: u32) -> u32 { return select(FLOWERS * 2u + (species - FLOWERS) * 3u + lod, species * 2u + lod, species < FLOWERS); }

fn emit(b: u32, i: Inst) {
  let n = atomicAdd(&args[b].instanceCount, 1u);
  if (n < CAPS[b]) { plants[BASES[b] + n] = i; }
}

/** Patches where a species likes to grow, 0..1. */
fn patchy(p: vec2f, size: f32, seed: f32, share: f32) -> f32 {
  let v = 0.5 + 0.5 * (0.75 * vnoise2(p / size + seed) + 0.4 * vnoise2(p / (size * 0.27) + seed * 1.7));
  return smoothstep(1.0 - share - 0.17, 1.0 - share + 0.17, v);
}

@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) i: u32) {
  let tile = tiles.list[wg.x];
  let k = u32(tile.x) & 15u;
  if (u32(tile.x) > 15u || i >= 61u) { return; } // one layer is enough
  if (i < 36u) { flower(tile, k, i); } else if (k >= 2u) { shrub(tile, k, i - 36u); }
}

fn flower(tile: vec4i, k: u32, i: u32) {
  let s = TILE0 * f32(1u << k) / 6.0;
  let cell = tile.yz * 6 + vec2i(i32(i) % 6, i32(i) / 6);
  let r = rand4(cell, k * 7u + 40u);
  let p = (vec2f(cell) + 0.5 + (r.xy - 0.5) * 1.2) * s;
  let t = turfAt(p, u32(tile.w));
  if (t.cover < 0.25) { return; }
  let rel = relOf(vec3f(p.x, t.y, p.y));
  let d = length(rel);
  let grow = 1.0 - smoothstep(0.66, 1.0, d / (REACH * TILE0 * f32(1u << k) * ground.reach * (0.86 + 0.14 * r.w)));
  if (grow <= 0.02 || !sphereVisible(rel, 0.6)) { return; }
  let h = frame.camPos.y + rel.y;
  let alpine = smoothstep(1350.0, 1900.0, h);
  let mown = 1.0 - t.wild;

  var w: array<f32, FLOWERS>;
  w[0] = patchy(p, 19.0, 1.3, 0.42) * mix(0.10, 0.55, t.wild) * (1.0 - 0.7 * t.dry);
  w[1] = patchy(p, 13.0, 9.1, 0.45) * mix(0.16, 0.38, t.wild);
  w[2] = patchy(p, 11.0, 4.4, 0.45) * mix(0.10, 0.42, t.wild);
  w[3] = patchy(p, 16.0, 6.8, 0.36) * mix(0.03, 0.46, t.wild) * (1.0 - t.wet);
  w[4] = patchy(p, 9.0, 12.7, 0.34) * 0.6 * alpine * t.wild * (0.35 + 0.65 * t.dry);
  w[5] = patchy(p, 7.0, 15.2, 0.60) * 1.6 * t.wet * mix(0.15, 1.0, alpine);
  w[6] = patchy(p, 15.0, 18.9, 0.22) * 0.10 * t.wild;
  let leaves = (1.0 - smoothstep(9.0, 15.0, d)) * t.cover * (1.0 - 0.5 * t.shade);
  w[7] = leaves * mix(0.30, 0.20, t.wild) * (0.12 + 0.88 * patchy(p, 4.0, 23.0, 0.42));
  w[8] = leaves * 0.05 * (0.3 + 0.7 * patchy(p, 3.0, 31.0, 0.4));
  for (var j = 0u; j < 7u; j++) { w[j] *= t.flowers * 0.62; }

  var x = r.z; var sp = 99u;
  for (var j = 0u; j < FLOWERS; j++) { if (x < w[j]) { sp = j; break; } x -= w[j]; }
  if (sp == 99u) { return; }
  let q = rand4(cell, k * 7u + 41u);

  // Flowers stand a little above the grass they grow in.
  var tall = HEIGHT[sp] * mix(0.72, 1.18, q.x);
  if (sp < 4u || sp == 6u) { tall = min(tall, max(t.tall * mix(1.05, 1.75, q.x), 0.07)); }
  if (sp == 7u || sp == 8u) { tall *= mix(0.75, 1.0, q.w); }
  tall *= grow;
  let bend = bending(p, tall, r, q, t);
  let px = max(tall, 1.5 * SIZE[sp] / HEIGHT[sp] * tall) * ground.pixels / max(d, 0.1) * mix(0.9, 1.1, q.w);
  var o: Inst;
  o.rel = rel;
  o.tip = pack2x16float(bend.xy); o.old = pack2x16float(bend.zw);
  // Flat leaves catch more light than upright blades, so they are darker to begin with.
  let leaf = t.albedo * mix(0.62, 0.92, q.z);
  if (px > 30.0 || sp >= 7u) {
    o.shape = packShape(6.2831853 * r.w, tall, u32(SIZE[sp] / HEIGHT[sp] * tall * 1000.0));
    o.color = pack4x8unorm(vec4f(sqrt(clamp(leaf, vec3f(0.0), vec3f(1.0))), 1.0));
    o.misc = pack4x8unorm(vec4f(t.normal.xz * 0.5 + 0.5, smoothstep(6.0, 30.0, d), 0.0)) | (u32(q.w * 15.0) << 28u);
    emit(bin(sp, select(1u, 0u, px > 118.0)), o);
  } else {
    let b = BLOOM[sp];
    // One dot stands for the flowers of the octaves that already ended.
    let wide = max(b.w * tall / HEIGHT[sp] * mix(1.2, 1.7, q.y), 1.25 * d / ground.pixels) * sqrt(grow);
    o.shape = packShape(0.0, tall, u32(wide * 5000.0));
    o.color = pack4x8unorm(vec4f(sqrt(b.rgb * mix(0.8, 1.1, q.z)), 0.5));
    o.misc = pack4x8unorm(vec4f(t.normal.xz * 0.5 + 0.5, 1.0, 0.0));
    emit(DOTS, o);
  }
}

fn shrub(tile: vec4i, k: u32, i: u32) {
  let s = TILE0 * f32(1u << k) / 5.0;
  let cell = tile.yz * 5 + vec2i(i32(i) % 5, i32(i) / 5);
  let r = rand4(cell, k * 7u + 60u);
  let p = (vec2f(cell) + 0.5 + (r.xy - 0.5) * 1.2) * s;
  let l = u32(tile.w);
  let w = textureSampleLevel(turfWoody, sLinearRepeat, p / (TURF_SIZE * turfCell(l)), l, 0.0) * vec4f(0.62, 0.60, 0.42, select(0.10, 0.0, frame.camPos.y > 2300.0));
  var x = r.z; var sp = 99u;
  for (var j = 0u; j < 4u; j++) { if (x < w[j]) { sp = FLOWERS + j; break; } x -= w[j]; }
  if (sp == 99u) { return; }
  let t = turfAt(p, l);
  let rel = relOf(vec3f(p.x, t.y, p.y));
  let d = length(rel);
  let grow = 1.0 - smoothstep(0.72, 1.0, d / (REACH * TILE0 * f32(1u << k) * ground.reach * (0.86 + 0.14 * r.w)));
  if (grow <= 0.02 || !sphereVisible(rel, 1.4)) { return; }
  let q = rand4(cell, k * 7u + 61u);
  // Bigger ones live in the coarser octaves, which are seen from further away.
  let tall = HEIGHT[sp] * mix(0.55, 1.15, q.x) * (0.75 + 0.18 * f32(k - 2u)) * grow;
  var bend = bending(p, tall, r, q, t) * 0.32;
  if (sp == 12u) { bend = vec4f(0.0); }
  let px = tall * ground.pixels / max(d, 0.1) * mix(0.9, 1.1, q.w);
  let far = smoothstep(18.0, 80.0, d);
  var leaf = mix(t.albedo, vec3f(0.095, 0.150, 0.048), 0.72 * (1.0 - 0.6 * far));
  leaf *= mix(0.8, 1.2, q.z);
  var o: Inst;
  o.rel = rel - vec3f(0.0, 0.03 * tall, 0.0);
  o.tip = pack2x16float(bend.xy); o.old = pack2x16float(bend.zw);
  o.shape = packShape(6.2831853 * r.w, tall, u32(SIZE[sp] / HEIGHT[sp] * tall * 1000.0));
  o.color = pack4x8unorm(vec4f(sqrt(clamp(leaf, vec3f(0.0), vec3f(1.0))), 1.0));
  o.misc = pack4x8unorm(vec4f(t.normal.xz * 0.5 + 0.5, far, 0.0)) | (u32(q.w * 15.0) << 28u);
  emit(bin(sp, select(select(2u, 1u, px > 38.0), 0u, px > 135.0)), o);
}

/** Lean of a plant this frame (xy) and last frame (zw). */
fn bending(p: vec2f, tall: f32, r: vec4f, q: vec4f, t: Turf) -> vec4f {
  let w = swayAt(p);
  let soft = 0.30 + 0.9 * smoothstep(0.05, 0.5, tall);
  let beat = 3.5 + 3.5 * q.z;
  let phase = 6.2831853 * r.x;
  let lean = (q.yz - 0.5) * 0.35 + t.normal.xz * 0.3;
  let cross0 = vec2f(-w.y, w.x);
  let press = pressAt(p);
  return vec4f(pressed(lean + w.xy * soft + cross0 * sin(frame.time * beat + phase) * 0.22, press.xy, q.w),
    pressed(lean + w.zw * soft + cross0 * sin((frame.time - frame.dt) * beat + phase) * 0.22, press.zw, q.w));
}
