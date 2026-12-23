// For shaders that make a rgba8unorm texture once at start, see src/engine/grown.ts. They call put() from an entry point `grow`.
struct Level { size: vec3u, row: u32, finer: vec3u, finerRow: u32, at: u32, finerAt: u32, z: u32, pad: u32 }   // all in texels, z = where this slice of a solid texture begins
@group(0) @binding(0) var<storage, read_write> texels: array<u32>;
@group(0) @binding(1) var<uniform> level: Level;

fn put(p: vec3u, v: vec4f) { texels[level.at + (p.z * level.size.y + p.y) * level.row + p.x] = pack4x8unorm(v); }

/** The next level, every texel the mean of the eight below it. */
@compute @workgroup_size(4, 4, 4) fn shrink(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= level.size)) { return; }
  var s = vec4f(0.0);
  for (var i = 0u; i < 8u; i++) {
    let p = min(id * 2u + vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u), level.finer - 1u);
    s += unpack4x8unorm(texels[level.finerAt + (p.z * level.finer.y + p.y) * level.finerRow + p.x]);
  }
  put(id, s / 8.0);
}
