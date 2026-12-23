#include "shaders/frame.wgsl"

// Vertex side of all terrain passes. Positions are integers on the lattice of their level until the very last step, so a vertex
// that two chunks share comes out bit-identical in both and no pixel can fall between them.

struct ChunkInstance {
  origin: vec3i,  // relative to the anchor, in 1/1024 voxels
  level: u32,
}
struct TerrainView {
  anchorToCam: vec3f,         // camera minus anchor (the camera rounded to whole metres)
  _pad: f32,
  morph: array<vec4f, 16>,    // per level: distance where the slide to the parent begins, 1 / its length
}
@group(2) @binding(0) var<uniform> terrain: TerrainView;
@group(2) @binding(1) var<storage, read> chunks: array<ChunkInstance>;

struct VertexIn {
  @location(0) a: vec2u,                      // own x, y
  @location(1) b: vec4u,                      // own z, parent x, y, z
  @location(2) normals: vec4f,                // base normal, own and parent, octahedral
  @location(3) rock: vec4f,                   // share of the laser field and projection plane, own and parent
  @builtin(instance_index) instance: u32,
}

struct ChunkVertex { rel: vec3f, slide: f32 }
/** Camera-relative position after morphing and how far it slid to the parent. Vertices start one voxel below the chunk's origin. */
fn chunkVertex(v: VertexIn) -> ChunkVertex {
  let c = chunks[v.instance];
  let unit = f32(1u << c.level) / 16384.0;
  let own = vec3f(c.origin + vec3i(vec3u(v.a, v.b.x)) - 1024) * unit - terrain.anchorToCam;
  let parent = vec3f((c.origin >> vec3u(1u)) + vec3i(v.b.yzw) - 1024) * (unit * 2.0) - terrain.anchorToCam;
  let m = terrain.morph[c.level];
  let t = saturate((length(own) - m.x) * m.y);
  return ChunkVertex(own * (1.0 - t) + parent * t, t);
}
