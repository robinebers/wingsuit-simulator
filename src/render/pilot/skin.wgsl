#include "render/pilot/common.wgsl"
// Pass 1 `skin`: morphs, flutter and skinning into root space for every vertex.
// Pass 2 `frames`: normals and tangents of the suit from its deformed neighbours, so folds and flutter shade correctly.

struct Params {
  suit: u32, total: u32, morphCount: u32, soft: u32,   // soft: suit and harness, everything that follows the cloth shapes
  index: vec4u, index2: vec4u,
  weight: vec4f, weight2: vec4f,
  // time in simulated seconds, dynamic pressure relative to 60 m/s, 1 - suit pressure, roughness of the air
  time: f32, q: f32, slack: f32, rough: f32,
  // breeze in the root frame (m/s) while standing or hanging
  breeze: vec3f, hang: f32,
  phase: vec4f,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> verts: array<PilotVertex>;
@group(0) @binding(2) var<storage, read> morphs: array<vec2u>;
@group(0) @binding(3) var<storage, read> links: array<vec4u>;
@group(0) @binding(4) var<storage, read> bones: array<mat3x4f>;
@group(0) @binding(5) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> frames_: array<vec2u>;

/** All fixed rates are whole multiples of this, so the clock can wrap every 60 s without a jump and never loses precision. */
const W = 0.104719755;

/** Displacement of the skin in metres. z runs downstream. P.phase holds wind-driven phases, integrated on the CPU. */
fn flutter(amp: f32, cell: f32, p: vec3f) -> f32 {
  if (amp < 0.004) { return 0.0; }
  let t = P.time * W;
  let ph = cell * 6.2831853;
  // Travelling ripples run towards the trailing edge. A full suit only shivers, an empty one flogs.
  let r1 = sin(38.0 * p.z - 745.0 * t + ph) * (0.65 + 0.35 * sin(86.0 * t + ph * 3.0));
  let r2 = sin(23.0 * p.z + 9.0 * p.x - 506.0 * t + ph * 2.3);
  let r3 = sin(61.0 * p.z - 14.0 * p.x - 1155.0 * t + ph * 4.1);
  let tight = (0.5 * r1 + 0.3 * r2 + 0.35 * r3) * 0.0042 * P.q * (1.0 + 2.6 * P.rough);
  let b1 = sin(11.0 * p.z + 5.0 * p.x - 315.0 * t + ph) + 0.6 * sin(19.0 * p.z - 449.0 * t + ph * 1.7);
  let flog = b1 * 0.030 * P.slack * min(1.0, P.q * 5.0 + 0.02);
  // On the ledge and under the parachute the loose cloth follows the breeze.
  let g1 = sin(7.0 * p.y + 4.0 * p.x - P.phase.x + ph) + 0.5 * sin(15.0 * p.y - P.phase.y + ph * 2.0);
  let loose = g1 * 0.0022 * P.hang * min(length(P.breeze), 14.0) * 0.55;
  return amp * (tight + flog + loose);
}

@compute @workgroup_size(64) fn skin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= P.total) { return; }
  let v = verts[i];
  var p = vec3f(v.x, v.y, v.z);
  let n = pilotOct(unpack2x16snorm(v.normal));
  if (i < P.soft) {
    for (var k = 0u; k < P.morphCount; k++) {
      let m = select(P.index[k & 3u], P.index2[k & 3u], k > 3u);
      let w = select(P.weight[k & 3u], P.weight2[k & 3u], k > 3u);
      let d = morphs[m * P.soft + i];
      p += w * vec3f(unpack2x16snorm(d.x), unpack2x16snorm(d.y).x);
    }
    let look = unpack4x8unorm(v.look) * f32(i < P.suit);
    // Both skins of a cell move the same way, otherwise they would cross at the trailing edge where they are sewn together.
    p += normalize(n * sign(n.y + 1e-4) + vec3f(0.0, 1.5, 0.0)) * flutter(look.x, look.y, vec3f(v.x, v.y, v.z));
  }
  let j = unpack4xU8(v.joints);
  let w = unpack4x8unorm(v.weights);
  let s = 1.0 / (w.x + w.y + w.z + w.w);
  let m = bones[j.x] * (w.x * s) + bones[j.y] * (w.y * s) + bones[j.z] * (w.z * s) + bones[j.w] * (w.w * s);
  pos[i] = vec4f(vec4f(p, 1.0) * m, 1.0);
  if (i >= P.suit) {
    let t = pilotOct(unpack2x16snorm(v.tangent));
    frames_[i] = vec2u(pilotOctPack(normalize(vec4f(n, 0.0) * m)), pilotOctPack(normalize(vec4f(t, 0.0) * m)));
  }
}

@compute @workgroup_size(64) fn frames(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= P.suit) { return; }
  let l = links[i];
  let dc = pos[l.x >> 16u].xyz - pos[l.x & 0xffffu].xyz;
  let dr = pos[l.y >> 16u].xyz - pos[l.y & 0xffffu].xyz;
  let ab = unpack2x16snorm(l.z);
  let c = cross(dr, dc) * select(-1.0, 1.0, l.w == 1u);
  let len = length(c);
  let n = select(vec3f(0.0, 1.0, 0.0), c / len, len > 1e-12);
  var t = dc * ab.x + dr * ab.y;
  t -= n * dot(t, n);
  let tl = length(t);
  t = select(normalize(cross(n, vec3f(0.31, 0.2, 0.93))), t / tl, tl > 1e-9);
  frames_[i] = vec2u(pilotOctPack(n), pilotOctPack(t));
}
