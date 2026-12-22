// Shadow casters for the coarse cascades: the outline of a tree in the plane through its stem that faces the sun.
#include "render/trees/common.wgsl"
#include "shaders/shadowpass.wgsl"

@group(2) @binding(0) var<uniform> U: View;
@group(2) @binding(1) var<storage, read> variants: array<Variant, VARIANTS>;
@group(2) @binding(3) var<storage, read> instances: array<Instance>;

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let i = instances[ii];
  let v = i.what & 15u;
  let shape = variants[v];
  let size = unpack2x16float(i.size);
  let conifer = v < 6u;
  // Kite: foot of the crown, two shoulders, top. Half width and heights keep the area of the real outline.
  let k = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u)[vi];
  let shoulder = select(0.52, 0.30, conifer);
  let foot = select(0.12, select(0.12, 0.30, v == 0u), conifer) * step(f32(v), 8.5);
  let y = select(select(shoulder, 1.0, k == 3u), foot, k == 0u) * shape.scale.w * size.y;
  let x = select(0.0, select(-1.0, 1.0, k == 2u), k == 1u || k == 2u) * shape.size.x * size.x * select(1.12, 1.18, conifer);
  let side = normalize(vec3f(cascade.sunDir.z, 0.0, -cascade.sunDir.x) + vec3f(1e-5, 0.0, 0.0));
  let back = cascade.sunDir * (shape.size.x * size.x * 1.15 * U.cascadeSoft[cascade.index]);
  return cascade.viewProj * vec4f(i.rel + side * x + vec3f(0.0, y, 0.0) - back, 1.0);
}
