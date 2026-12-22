// BASELINE terrain: quadtree patches displaced by the height rasters. The terrain owner replaces this file.
#include "shaders/world.wgsl"
#include "shaders/gbuffer.wgsl"

struct Node { origin: vec2f, size: f32, lod: f32 } // origin is relative to the camera in x, z
@group(2) @binding(0) var<storage, read> nodes: array<Node>;

struct VOut { @builtin(position) pos: vec4f, @location(0) rel: vec3f }

fn vertexRel(v: vec2f, i: u32) -> vec3f {
  let n = nodes[i];
  let grid = v / @{GRID}.0;                       // -1/GRID .. 1+1/GRID, the outside ring is the skirt
  let g = clamp(grid, vec2f(0.0), vec2f(1.0));
  let xz = n.origin + g * n.size;
  var y = groundHeight(xz + frame.camPos.xz) - frame.camPos.y;
  if (any(grid != g)) { y -= n.size * 0.06; }
  return vec3f(xz.x, y, xz.y);
}

@vertex fn vs(@location(0) v: vec2f, @builtin(instance_index) i: u32) -> VOut {
  let rel = vertexRel(v, i);
  return VOut(frame.viewProj * vec4f(curve(rel), 1.0), rel);
}

@fragment fn fs(in: VOut) -> GBuffer {
  let p = in.rel.xz + frame.camPos.xz;
  let dist = length(in.rel);
  var s = defaultSurface();
  s.normal = groundNormal(p, max(4.0, dist * frame.pixelAngle));
  s.albedo = groundColor(p, dist * frame.pixelAngle);
  s.roughness = 0.9;
  s.velocity = staticMotion(in.rel);
  return packGBuffer(s);
}
