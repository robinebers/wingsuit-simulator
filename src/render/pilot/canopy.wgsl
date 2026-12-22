#include "render/pilot/common.wgsl"
// Parachute: blends two frames of the solved opening, bends the tail with the brakes, adds ripples, places it over the pilot.

struct Canopy {
  align: mat3x4f,     // canopy space to root space (rows)
  chute: mat3x4f,     // pilot chute to root space
  total: u32, frameA: u32, frameB: u32, chuteStart: u32,
  mixAB: f32, extract: f32, time: f32, ripple: f32,
  brake: vec2f, floorY: f32, flat_: f32,
  pack: vec3f, gust: f32,
  damage: vec4f,      // x 0..1 torn cells, y side (-1 left, 1 right), z 0..1 stalled
  slider: vec4f,      // x first vertex of its 7 x 7 grid, y 0..1 stowed behind the head
}
@group(0) @binding(0) var<uniform> P: Canopy;
@group(0) @binding(1) var<storage, read> verts: array<PilotVertex>;
@group(0) @binding(2) var<storage, read> shapes: array<vec2u>;   // frames - 1 blocks of offsets, 8 m range
@group(0) @binding(3) var<storage, read> links: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> frames_: array<vec2u>;

/** Rates are whole multiples of this: the clock wraps every 60 s. */
const W = 0.104719755;
const PI_ = 3.14159265;

fn offsetOf(k: u32, i: u32) -> vec3f {
  if (k == 0u) { return vec3f(0.0); }
  let d = shapes[(k - 1u) * P.total + i];
  return vec3f(unpack2x16snorm(d.x), unpack2x16snorm(d.y).x) * 8.0;
}

@compute @workgroup_size(64) fn shape(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= P.total) { return; }
  let v = verts[i];
  let base = vec3f(v.x, v.y, v.z);
  let look = unpack4x8unorm(v.look);
  let ph = look.y * 6.2831853;
  if (i >= P.chuteStart) {
    var c = base;
    c += vec3f(c.x, 0.0, c.z) * look.x * 0.10 * sin(P.time * W * 220.0 + ph + atan2(c.z, c.x) * 3.0);
    pos[i] = vec4f(vec4f(c, 1.0) * P.chute, 1.0);
    return;
  }
  var p = base + mix(offsetOf(P.frameA, i), offsetOf(P.frameB, i), P.mixAB);
  // Once the canopy flies the pilot pulls the slider down and gathers it behind the helmet.
  let k = i - u32(P.slider.x);
  if (i >= u32(P.slider.x) && k < 49u && P.slider.y > 0.0) {
    let g = vec2f(f32(k % 7u), f32(k / 7u)) / 6.0;
    let strip = vec3f(mix(-0.205, 0.205, g.x), 0.945 - 0.075 * sin(PI_ * g.x) - 0.035 * g.y, 0.10 + 0.05 * g.y + 0.018 * sin(g.x * 25.0 + g.y * 4.0) * g.y);
    p = mix(p, strip, P.slider.y);
  }
  // Torn cells: the outer part of one side loses its air, folds under and flogs.
  let torn = P.damage.x * smoothstep(0.9, 2.6, base.x * P.damage.y);
  if (torn > 0.001) {
    p = mix(p, base + offsetOf(8u, i) + vec3f(-0.35 * P.damage.y, -0.25, 0.25), 0.62 * torn);
    p.y += torn * 0.16 * sin(P.time * W * 420.0 + base.z * 6.0 + base.x * 4.0);
  }
  // A stalled wing sinks in the middle and its nose tucks under.
  let limp = P.damage.z * step(2.5, base.y);
  p += vec3f(0.0, -0.55 * (1.0 - smoothstep(0.0, 3.2, abs(base.x))) - 0.35 * smoothstep(0.6, -1.3, base.z), 0.45 * smoothstep(0.6, -1.3, base.z)) * limp;
  // Brakes pull the last third of the chord down, each side its own.
  let side = smoothstep(-0.9, 0.9, base.x);
  let b = mix(P.brake.x, P.brake.y, side) * smoothstep(0.25, 1.9, base.z);
  p += vec3f(0.0, -0.62, -0.16) * b * b * step(2.5, base.y);
  let n = pilotOct(unpack2x16snorm(v.normal));
  let t = P.time * W;
  let wave = sin(4.6 * base.z - 201.0 * t + ph) * 0.6 + sin(9.0 * base.z + 2.0 * base.x - 325.0 * t + ph * 2.0) * 0.35 + sin(2.1 * base.x + 105.0 * t) * 0.3;
  p += n * wave * (look.x + 0.8 * torn + 0.5 * limp) * (P.ripple + 0.05 * torn + 0.10 * limp);
  // Slow breathing of the whole wing in gusts.
  p.y += 0.02 * P.gust * sin(30.0 * t + base.x * 1.3) * step(2.5, base.y);
  var q = vec4f(p, 1.0) * P.align;
  q = mix(P.pack, q, P.extract);
  if (P.flat_ > 0.0) {
    // Lying down: what is left of the height are folds.
    let folds = 0.05 + max(q.y - P.floorY, 0.0) * 0.07 + 0.05 * sin(base.x * 5.0 + base.z * 3.0) * sin(base.z * 7.0 - base.x * 2.0) + 0.04 * select(0.0, 1.0, n.y > 0.0);
    q.y = mix(q.y, P.floorY + max(folds, 0.015), smoothstep(0.35, 0.95, P.flat_));
  }
  let sink = P.floorY - q.y;
  if (sink > 0.0) { q.y = P.floorY + 0.01 + 0.03 * look.y; }
  pos[i] = vec4f(q, 1.0);
}

@compute @workgroup_size(64) fn frames(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= P.total) { return; }
  let l = links[i];
  let dc = pos[l.x >> 16u].xyz - pos[l.x & 0xffffu].xyz;
  let dr = pos[l.y >> 16u].xyz - pos[l.y & 0xffffu].xyz;
  let c = cross(dr, dc) * select(-1.0, 1.0, l.w == 1u);
  let len = length(c);
  let n = select(vec3f(0.0, 1.0, 0.0), c / len, len > 1e-10);
  var t = dc - n * dot(dc, n);
  let tl = length(t);
  t = select(normalize(cross(n, vec3f(0.31, 0.2, 0.93))), t / tl, tl > 1e-8);
  frames_[i] = vec2u(pilotOctPack(n), pilotOctPack(t));
}
