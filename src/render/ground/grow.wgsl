// Grows the grass: every frame, visible tiles of a world-anchored lattice become blade instances.
//
// Five octaves of blades lie on top of each other. Octave k has tiles of 0.625 * 2^k m with 24 x 24 blades (LAYERS times)
// and is drawn to 12 tiles around the camera, so each octave costs the same and near ground collects all of them, about
// 8700 blades per m2, while only the coarsest reaches 120 m. A blade belongs to one octave for ever; towards the end of its range it shrinks into the
// ground, so nothing ever pops, however fast the camera is.
#include "render/ground/common.wgsl"
#include "render/ground/instance.wgsl"

struct DrawArgs { indexCount: u32, instanceCount: atomic<u32>, firstIndex: u32, baseVertex: u32, firstInstance: u32 }
struct Tiles { count: atomic<u32>, y: u32, z: u32, _pad: u32, list: array<vec4i> }
struct TilesRead { count: u32, y: u32, z: u32, _pad: u32, list: array<vec4i> }

const OCTAVES = 5u;
const TILE0 = 0.625;
const REACH = 12.0;   // tiles
const SIDE = 24;      // blades per tile side
const LAYERS = array<u32, OCTAVES>(5u, 3u, 2u, 2u, 1u);
const BINS = 4u;       // levels of detail
const CAPS = array<u32, BINS>(@{CAP0}u, @{CAP1}u, @{CAP2}u, @{CAP3}u);
const BASES = array<u32, BINS>(0u, @{CAP0}u, @{CAP0}u + @{CAP1}u, @{CAP0}u + @{CAP1}u + @{CAP2}u);

fn tileSize(k: u32) -> f32 { return TILE0 * f32(1u << k); }

#if TILES
@group(3) @binding(0) var<storage, read_write> tiles: Tiles;

@compute @workgroup_size(9, 9) fn tilesMain(@builtin(global_invocation_id) id: vec3u) {
  let k = id.z;
  let s = tileSize(k);
  let far = REACH * s * ground.reach;
  let c = vec2i(floor(frame.camPos.xz / s)) - 13 + vec2i(id.xy);
  let mid = (vec2f(c) + 0.5) * s;
  let off = abs(mid - frame.camPos.xz);
  if (length(max(off - 0.5 * s, vec2f(0.0))) > far) { return; }
  let l = turfLevel(max(off.x, off.y) + s, 0.5);
  let t = turfAt(mid, l);
  let r = 0.72 * s / max(t.normal.y, 0.4) + 0.4;
  let rel = relOf(vec3f(mid.x, t.y, mid.y));
  if (length(rel) - r > far || !sphereVisible(rel, r)) { return; }
  // Skip bare ground. Cover is smooth over a metre, so a few taps find every tuft.
  var cover = t.cover;
  let e = 0.36 * s;
  for (var i = 0u; i < 4u; i++) {
    let d = vec2f(select(-e, e, (i & 1u) == 1u), select(-e, e, i > 1u));
    cover = max(cover, turfAt(mid + d, l).cover);
  }
  if (cover < 0.02) { return; }
  let n = LAYERS[k];
  let i = atomicAdd(&tiles.count, n);
  for (var j = 0u; j < n; j++) { if (i + j < arrayLength(&tiles.list)) { tiles.list[i + j] = vec4i(i32(k | (j << 4u)), c.x, c.y, i32(l)); } }
}
#endif

#if BLADES
@group(3) @binding(0) var<storage, read> tiles: TilesRead;
@group(3) @binding(1) var<storage, read_write> args: array<DrawArgs, BINS>;
@group(3) @binding(2) var<storage, read_write> blades: array<Inst>;
@group(3) @binding(3) var<storage, read> keep: f32; // share of the blades there is room for, from finish.wgsl

var<workgroup> have: array<atomic<u32>, BINS>;
var<workgroup> base: array<u32, BINS>;

@compute @workgroup_size(576) fn bladesMain(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) i: u32) {
  let tile = tiles.list[wg.x];
  var inst: Inst;
  let bin = blade(tile, i, &inst);
  // One atomic per workgroup and level instead of one per blade.
  var slot = 0u;
  if (bin < BINS) { slot = atomicAdd(&have[bin], 1u); }
  workgroupBarrier();
  if (i < BINS) { base[i] = atomicAdd(&args[i].instanceCount, atomicLoad(&have[i])); }
  workgroupBarrier();
  if (bin < BINS) {
    let at = base[bin] + slot;
    if (at < CAPS[bin]) { blades[BASES[bin] + at] = inst; }
  }
}

const NONE = 99u;

/** Builds blade i of a tile. Returns its level of detail or NONE. */
fn blade(tile: vec4i, i: u32, out: ptr<function, Inst>) -> u32 {
  let k = u32(tile.x) & 15u;
  let salt = u32(tile.x) * 7u;
  let s = tileSize(k) / f32(SIDE);
  let cell = tile.yz * SIDE + vec2i(i32(i) % SIDE, i32(i) / SIDE);
  let r = rand4(cell, salt + 1u);
  let p = (vec2f(cell) + 0.5 + (r.xy - 0.5) * 1.1) * s;
  let t = turfAt(p, u32(tile.w));
  if (r.z >= t.cover) { return NONE; }

  let rel = relOf(vec3f(p.x, t.y, p.y));
  let d = length(rel);
  let far = REACH * tileSize(k) * ground.reach * (0.86 + 0.14 * r.w);
  let q = rand4(cell, salt + 2u);
  let grow = (1.0 - smoothstep(0.62, 1.0, d / far)) * select(saturate1((keep * 1.1 - fract(q.x + q.z * 7.0)) * 10.0), 1.0, keep >= 1.0);
  if (grow <= 0.02 || !sphereVisible(rel, t.tall * 2.0 + 0.1)) { return NONE; }

  // Tufts: the nearest of the four jittered centres around the blade.
  let g = 0.21;
  let u = p / g - 0.5;
  let u0 = vec2i(floor(u));
  var best = 1e9; var tuft = vec4f(0.0); var out2 = vec2f(0.0);
  for (var j = 0; j < 4; j++) {
    let c = u0 + vec2i(j & 1, j >> 1u);
    let h = rand4(c, 91u);
    let v = u - vec2f(c) - (h.xy - 0.5) * 0.7;
    let dd = dot(v, v);
    if (dd < best) { best = dd; tuft = h; out2 = v; }
  }
  let wild = t.wild;

  // Shape.
  var tall = t.tall * mix(1.0, mix(0.55, 1.45, tuft.z), 0.25 + 0.75 * wild) * mix(0.6, 1.18, q.x);
  let culm = q.y < mix(0.004, 0.045, wild) * (1.0 - 0.6 * t.wet) && d < 40.0 && k < 3u;
  let dead = !culm && q.y > 1.0 - mix(0.035, 0.13, wild) * (0.6 + 1.2 * t.dry);
  if (culm) { tall *= 1.7; }
  if (dead) { tall *= 0.7; }
  tall *= grow;
  var width = mix(0.0030, 0.0072, tuft.w * tuft.w) * mix(0.7, 1.35, q.z) * (0.75 + 1.1 * tall);
  if (culm) { width = 0.0024; }

  let a = 6.2831853 * r.w;
  let facing = vec2f(cos(a), sin(a));
  var lean = facing * (0.10 + 0.42 * q.w * q.w + select(0.0, 0.3, dead)) + out2 * (0.25 + 0.75 * wild) + t.normal.xz * 0.45;
  if (culm) { lean *= 0.35; }
  // Wind, this frame and last frame.
  let w = swayAt(p);
  let soft = (0.42 + 1.1 * smoothstep(0.05, 0.45, tall)) * mix(0.8, 1.2, q.x);
  let beat = 5.0 + 6.0 * q.z;
  let phase = 6.2831853 * r.x + dot(p, vec2f(1.7, 2.3));
  let cross0 = vec2f(-facing.y, facing.x);
  var tipNow = lean + w.xy * soft + cross0 * (sin(frame.time * beat + phase) * 0.11 * length(w.xy));
  var tipOld = lean + w.zw * soft + cross0 * (sin((frame.time - frame.dt) * beat + phase) * 0.11 * length(w.zw));
  let press = pressAt(p);
  tipNow = pressed(tipNow, press.xy, q.w);
  tipOld = pressed(tipOld, press.zw, q.w);

  // Far blades turn towards the camera and never get thinner than a pixel, otherwise they would flicker.
  let px = tall * ground.pixels / max(d, 0.1);
  let bin = select(select(select(3u, 2u, px > 13.0), 1u, px > 34.0), 0u, px > 90.0);
  var side = normalize(cross0 + facing * 0.001);
  let across = normalize(vec2f(-rel.z, rel.x) + vec2f(1e-4, 0.0));
  side = normalize(mix(side, across * select(-1.0, 1.0, dot(side, across) >= 0.0), smoothstep(6.0, 22.0, d) * 0.85));
  let drawn = max(width, select(0.95, 1.5, bin == 3u) * d / ground.pixels);
  // A blade drawn wider than it is stands for several and the gaps between them, so it shows less contrast.
  let above = max(-rel.y, 0.0) / d;
  let flatness = saturate1(1.12 - (1.5 - 0.9 * above) * width / drawn);
  width = drawn * (0.75 + 0.25 * grow);

  // Colour: the photo's colour, livelier up close where single leaves show, exactly the ground's colour far away.
  let vary = 1.0 - 0.8 * flatness;
  let patchy = 1.0 - smoothstep(12.0, 70.0, d);
  let hue = (tuft.x - 0.5) * patchy;
  var c = t.albedo * mix(vec3f(1.0), vec3f(1.5, 1.42, 1.08), 1.0 - flatness);
  c *= 1.0 + vary * (q.x - 0.5) * 0.5 + patchy * (tuft.y - 0.5) * 0.34;
  c *= vec3f(1.0 + 0.5 * hue, 1.0 + 0.10 * hue, 1.0 - 0.5 * abs(hue)); // yellowish to deep green, never blue
  let light = luma3(t.albedo);
  if (dead) { c = mix(c, vec3f(1.9, 1.45, 0.72) * light * (0.8 + 0.6 * q.z), 0.85 * vary); }
  if (culm) { c = mix(c, vec3f(1.75, 1.35, 0.85) * light, 0.75 * vary); }

  (*out).rel = rel - vec3f(0.0, 0.012, 0.0);
  (*out).tip = pack2x16float(tipNow);
  (*out).old = pack2x16float(tipOld);
  (*out).shape = packShape(atan2(side.y, side.x), tall, u32(max(width * 5000.0, 1.0)));
  (*out).color = pack4x8unorm(vec4f(sqrt(clamp(c, vec3f(0.0), vec3f(1.0))), select(0.8, 0.35, dead || culm)));
  (*out).misc = pack4x8unorm(vec4f(t.normal.xz * 0.5 + 0.5, flatness, 0.0)) | (select(0u, 1u, culm) << 24u) | (u32(q.w * 15.0) << 28u);
  return bin;
}

fn luma3(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
#endif
