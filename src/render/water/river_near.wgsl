#include "shaders/noise.wgsl"
#include "shaders/gbuffer.wgsl"

// Real waves for the river next to the camera: a fine grid over each piece of stream, lifted by the same surface function
// that layer.wgsl paints with. It only provides shape and depth, colour and normals come from the layer afterwards.

struct WaterU {
  time: f32, dt: f32, shutter: f32, swell: f32,
  turbid: f32, falls: u32, comets: u32, grounded: f32,
}
@group(2) @binding(0) var<uniform> water: WaterU;
@group(2) @binding(1) var spray3: texture_3d<f32>;
@group(2) @binding(2) var<storage, read> points: array<vec4f>;
#include "render/water/river.wgsl"

const ACROSS = @{ACROSS}u;
const ALONG = @{ALONG}u;
const REACH = @{REACH}.0;      // metres from the camera where the waves have faded out

struct NearIn { @builtin(position) pos: vec4f, @location(0) rel: vec3f }

@vertex fn vsNear(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> NearIn {
  var o: NearIn;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let a0 = points[i * 3u]; let a1 = points[i * 3u + 1u]; let a2 = points[i * 3u + 2u];
  let b0 = points[i * 3u + 3u]; let b1 = points[i * 3u + 4u]; let b2 = points[i * 3u + 5u];
  if ((u32(a1.w) & 16u) != 0u) { return o; }
  let quad = vi / 6u;
  let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 1u))[vi % 6u];
  let f = f32(quad / ACROSS + c.y) / f32(ALONG);
  let g = f32(quad % ACROSS + c.x) / f32(ACROSS) * 2.0 - 1.0;
  let p = mix(a0, b0, f);
  var q: Spot;
  q.t = normalize(mix(a2.xy, b2.xy, f));
  q.width = p.w;
  q.n = g * p.w * 0.5;
  q.speed = mix(a1.x, b1.x, f);
  q.slope = max(mix(a1.y, b1.y, f), 0.0);
  q.phase = mix(a2.zw, b2.zw, f);
  let flat_ = p.xyz - frame.camPos + vec3f(-q.t.y, 0.0, q.t.x) * q.n;
  let dist = length(flat_);
  q.foot = max(dist * frame.pixelAngle, 0.12);                          // no detail finer than the grid
  let near = 1.0 - smoothstep(REACH * 0.55, REACH, dist);
  let rim = 1.0 - smoothstep(0.88, 1.0, abs(g));
  // Just over the bed, sinking under it at the rim and far away, so that the grid has no visible edge.
  let level = 0.05 + 0.035 * q.width * (water.swell - 1.0);
  let y = (runningWater(q, 0.0, 0.0, 0.5).h + level) * near * rim - 0.16 * (1.0 - near * rim);
  let rel = flat_ + vec3f(0.0, y, 0.0);
  o.rel = rel;
  o.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  return o;
}

@fragment fn fsNear(in: NearIn) -> GBuffer {
  var s = defaultSurface();
  s.albedo = vec3f(0.24, 0.33, 0.33);
  s.roughness = 0.1;
  s.shade = SHADE_WATER;
  s.velocity = staticMotion(in.rel);
  return packGBuffer(s);
}
