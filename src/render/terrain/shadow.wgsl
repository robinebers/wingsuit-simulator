#include "shaders/shadowpass.wgsl"
#include "render/terrain/vertex.wgsl"

@vertex fn vs(v: VertexIn) -> @builtin(position) vec4f {
  return cascade.viewProj * vec4f(chunkVertex(v).rel, 1.0);
}
