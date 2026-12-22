#include "shaders/shadowpass.wgsl"
#include "render/buildings/boxshape.wgsl"

@group(2) @binding(0) var<storage, read> cells: array<vec4f>;

@vertex fn house(@location(0) pos: vec3f, @location(1) id: u32) -> @builtin(position) vec4f {
  return cascade.viewProj * vec4f(pos + cells[id >> 20u].xyz, 1.0);
}

fn place(i: BoxIn, c: Corner) -> vec4f {
  let half = max(vec3f(i.half.xyz) * 0.002, vec3f(0.35 * cascade.texel));
  // a member much thinner than a shadow texel would throw a shadow that is far too wide
  let thin = min(f32(i.half.x), min(f32(i.half.y), f32(i.half.z))) * 0.002;
  let keep = select(0.0, 1.0, thin > 0.12 * cascade.texel);
  return cascade.viewProj * vec4f(i.pos + cells[i.ids.y].xyz + turn(normalize(i.quat), c.p * half * keep), 1.0);
}
@vertex fn box(i: BoxIn, @builtin(vertex_index) vi: u32) -> @builtin(position) vec4f { return place(i, cubeCorner(vi)); }
@vertex fn cylinder(i: BoxIn, @builtin(vertex_index) vi: u32) -> @builtin(position) vec4f { return place(i, cylinderCorner(vi)); }
