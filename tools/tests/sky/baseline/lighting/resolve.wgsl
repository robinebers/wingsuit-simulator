// BASELINE deferred lighting. The lighting owner replaces this file.
#include "shaders/light.wgsl"
#include "shaders/gbuffer.wgsl"
#include "shaders/brdf.wgsl"

@group(2) @binding(0) var gAlbedo: texture_2d<f32>;
@group(2) @binding(1) var gNormal: texture_2d<f32>;
@group(2) @binding(2) var gMaterial: texture_2d<f32>;
@group(2) @binding(3) var gDepth: texture_depth_2d;
@group(2) @binding(4) var hdrOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= vec2u(frame.renderSize))) { return; }
  let depth = textureLoad(gDepth, id.xy, 0);
  if (depth == 0.0) { textureStore(hdrOut, id.xy, vec4f(0.0)); return; }
  let uv = (vec2f(id.xy) + 0.5) * frame.invRenderSize;
  let rel = relFromDepth(uv, depth);
  let world = rel + frame.camPos;
  let a = textureLoad(gAlbedo, id.xy, 0);
  let m = textureLoad(gMaterial, id.xy, 0);
  let n = octDecode(textureLoad(gNormal, id.xy, 0).rg);
  let v = normalize(-rel);
  let l = frame.sunDir;
  let nl = max(dot(n, l), 0.0);
  let h = normalize(v + l);
  let vis = sunVisibility(rel, n, linearDepth(depth));
  let sun = sunLight(world) * vis;
  let f0 = vec3f(0.08 * m.a);
  var c = a.rgb * sun * nl * diffuseBurley(max(dot(n, v), 1e-3), nl, max(dot(v, h), 0.0), m.r);
  c += sun * specularGGX(n, v, l, m.r, f0);
  c += a.rgb * ambientLight(world, n) / BRDF_PI * a.a;
  textureStore(hdrOut, id.xy, vec4f(c, 1.0));
}
