#include "shaders/shadowpass.wgsl"
#include "render/pilot/common.wgsl"
@group(2) @binding(0) var<uniform> root: PilotRoot;
@group(2) @binding(1) var<storage, read> pos: array<vec4f>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return cascade.viewProj * vec4f(vec4f(pos[i].xyz, 1.0) * root.now, 1.0);
}
