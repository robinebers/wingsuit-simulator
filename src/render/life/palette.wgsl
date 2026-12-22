// Before drawing: poses of all skinned bodies that can be seen, and the ground under everything that stands on it.
#include "render/terrain/surface.wgsl"

struct Job {
  bones: u32,        // number of bones
  frames: u32,       // first word of the mesh's frame table
  out: u32,          // first bone of this frame's pose; last frame's follows right behind
  tscale: f32,
  now: vec4f,        // up to three layers: frame of each, w unused
  was: vec4f,
  mix_: vec4f,       // share of layer 1 and 2 now, share of layer 1 and 2 last frame
}
struct Bone { q: vec4f, t: vec4f }
struct Foot { at: vec2f, y: f32, step: f32 }  // abs x, z; camera height subtracted; metres between the samples

@group(1) @binding(0) var<storage, read> jobs: array<Job>;
@group(1) @binding(1) var<storage, read> bin: array<u32>;
@group(1) @binding(2) var<storage, read_write> bones: array<Bone>;
@group(1) @binding(3) var<storage, read> feet: array<Foot>;
@group(1) @binding(4) var<storage, read_write> ground: array<vec4f>;

fn key(j: Job, b: u32, f: u32) -> Bone {
  let w = j.frames + (f * j.bones + b) * 4u;
  return Bone(vec4f(unpack2x16snorm(bin[w]), unpack2x16snorm(bin[w + 1u])), vec4f(unpack2x16snorm(bin[w + 2u]), unpack2x16snorm(bin[w + 3u])) * j.tscale);
}
fn blend(a: Bone, b: Bone, k: f32) -> Bone {
  let q = select(b.q, -b.q, dot(a.q, b.q) < 0.0);
  return Bone(normalize(mix(a.q, q, k)), mix(a.t, b.t, k));
}
fn sample_(j: Job, b: u32, f: f32) -> Bone {
  let i = u32(max(f, 0.0));
  let k = f - f32(i);
  if (k < 0.001) { return key(j, b, i); }
  return blend(key(j, b, i), key(j, b, i + 1u), k);
}
fn pose(j: Job, b: u32, f: vec4f, m: vec2f) -> Bone {
  var r = sample_(j, b, f.x);
  if (m.x > 0.001) { r = blend(r, sample_(j, b, f.y), m.x); }
  if (m.y > 0.001) { r = blend(r, sample_(j, b, f.z), m.y); }
  return r;
}

fn qrot(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
/** From "the joint is here, turned like this" to a transform of the unposed mesh. Frame 0 holds the joints at rest. */
fn skin(j: Job, b: u32, p: Bone) -> Bone { return Bone(p.q, vec4f(p.t.xyz - qrot(p.q, key(j, b, 0u).t.xyz), 0.0)); }

@compute @workgroup_size(32) fn poses(@builtin(global_invocation_id) id: vec3u) {
  let j = jobs[id.y];
  if (id.x >= j.bones) { return; }
  bones[j.out + id.x] = skin(j, id.x, pose(j, id.x, j.now, j.mix_.xy));
  bones[j.out + j.bones + id.x] = skin(j, id.x, pose(j, id.x, j.was, j.mix_.zw));
}

@compute @workgroup_size(16) fn stand(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&feet)) { return; }
  let f = feet[id.x];
  if (f.step <= 0.0) { return; }
  let e = f.step;
  let a = surfaceHeight(f.at + vec2f(e, 0.0)); let b = surfaceHeight(f.at - vec2f(e, 0.0));
  let c = surfaceHeight(f.at + vec2f(0.0, e)); let d = surfaceHeight(f.at - vec2f(0.0, e));
  let m = surfaceHeight(f.at);
  // The plane through the four feet, never above the middle by more than a hoof.
  let y = min(0.25 * (a + b + c + d), m + 0.03);
  ground[id.x] = vec4f(y - f.y, clamp(vec2f(a - b, c - d) / (2.0 * e), vec2f(-0.7), vec2f(0.7)), 0.0);
}
