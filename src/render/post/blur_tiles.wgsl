#include "render/post/post.wgsl"

// Motion blur tiles, 16x16 pixels of the motion blur image.
//   gather    longest, shortest and mean streak inside each tile
//   scatter   each tile tells every tile its streak can reach how far and in which direction it smears. A plain
//             neighbour-max of 3x3 would stop at 16 pixels, ours follows the streak as long as it is.
//   classify  0 nothing moves, 1 everything moves alike (plain directional blur), 2 needs the depth-aware filter

struct Tile {
  longest: vec2f,
  shortest: f32,    // length
  aligned: f32,     // 1 when all streaks point the same way
}
struct Args { x: atomic<u32>, y: u32, z: u32, _pad: u32 }

const TILE = 16u;
@group(2) @binding(1) var streak: texture_2d<f32>;
@group(2) @binding(2) var<storage, read_write> tiles: array<Tile>;
@group(2) @binding(3) var<storage, read_write> reach: array<atomic<u32>>;   // length * 64 in the high half, direction in the low half
@group(2) @binding(4) var<storage, read_write> args: array<Args, 3>;
@group(2) @binding(5) var<storage, read_write> lists: array<u32>;           // three lists of packed tile coordinates

fn tileCount() -> vec2u { return (vec2u(post.mbSize) + TILE - 1u) / TILE; }

var<workgroup> longest: array<vec3f, 16>;
var<workgroup> stats: array<vec4f, 16>;

@compute @workgroup_size(4, 4) fn gather(
  @builtin(workgroup_id) tile: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  // Every invocation reads a 4x4 block, then the first one merges.
  var best = vec3f(0.0);
  var s = vec4f(0.0, 0.0, 0.0, 1e9);
  let last = vec2u(post.mbSize) - 1u;
  for (var i = 0u; i < 16u; i++) {
    let v = textureLoad(streak, min(tile.xy * TILE + lid.xy * 4u + vec2u(i % 4u, i / 4u), last), 0).xyz;
    if (v.z > best.z) { best = v; }
    s = vec4f(s.xy + v.xy, s.z + v.z, min(s.w, v.z));
  }
  longest[li] = best;
  stats[li] = s;
  workgroupBarrier();
  if (li != 0u) { return; }
  for (var i = 1u; i < 16u; i++) {
    if (longest[i].z > best.z) { best = longest[i]; }
    s = vec4f(s.xyz + stats[i].xyz, min(s.w, stats[i].w));
  }
  let n = tileCount();
  let at = tile.y * n.x + tile.x;
  tiles[at] = Tile(best.xy, s.w, length(s.xy) / max(s.z, 1e-3));
  atomicStore(&reach[at], pack(best.xy));
}

fn pack(v: vec2f) -> u32 {
  let len = length(v);
  if (len < 0.4) { return 0u; }
  let angle = u32((atan2(v.y, v.x) / (2.0 * PI) + 0.5) * 65535.0);
  return (u32(min(len * 64.0, 65535.0)) << 16u) | angle;
}
fn unpack(p: u32) -> vec2f {
  let angle = (f32(p & 0xffffu) / 65535.0 - 0.5) * 2.0 * PI;
  return vec2f(cos(angle), sin(angle)) * (f32(p >> 16u) / 64.0);
}

@compute @workgroup_size(8, 8) fn scatter(@builtin(global_invocation_id) id: vec3u) {
  let n = tileCount();
  if (any(id.xy >= n)) { return; }
  let v = tiles[id.y * n.x + id.x].longest;
  let len = length(v);
  if (len < 1.0) { return; }
  let p = pack(v);
  let dir = v / len;
  let side = vec2f(-dir.y, dir.x);
  let steps = i32(ceil(len / f32(TILE))) + 1;
  for (var i = -steps; i <= steps; i++) {
    for (var j = -1; j <= 1; j++) {
      let t = vec2i(floor(vec2f(id.xy) + 0.5 + dir * f32(i) + side * f32(j)));
      if (all(t >= vec2i(0)) && all(t < vec2i(n))) { atomicMax(&reach[u32(t.y) * n.x + u32(t.x)], p); }
    }
  }
}

@compute @workgroup_size(1) fn reset() {
  for (var i = 0; i < 3; i++) { atomicStore(&args[i].x, 0u); args[i].y = 1u; args[i].z = 1u; }
}

@compute @workgroup_size(8, 8) fn classify(@builtin(global_invocation_id) id: vec3u) {
  let n = tileCount();
  if (any(id.xy >= n)) { return; }
  let at = id.y * n.x + id.x;
  let v = unpack(atomicLoad(&reach[at]));
  let len = length(v);
  var kind = 0u;
  if (len >= 0.5) {
    kind = 1u;
    // Anything along the streak that moves less or in another direction, like the pilot, needs care.
    let steps = i32(ceil(len / f32(TILE))) + 1;
    let dir = v / len;
    for (var i = -steps; i <= steps && kind == 1u; i++) {
      for (var j = -1; j <= 1; j++) {
        let t = clamp(vec2i(id.xy) + vec2i(round(dir * f32(i) + vec2f(-dir.y, dir.x) * f32(j))), vec2i(0), vec2i(n) - 1);
        let o = tiles[u32(t.y) * n.x + u32(t.x)];
        let far = f32(max(abs(i), 1));   // streaks may change smoothly over distance
        if (o.shortest < len * (0.72 - 0.045 * far) || o.aligned < 0.97) { kind = 2u; break; }
      }
    }
  }
  let slot = atomicAdd(&args[kind].x, 1u);
  lists[kind * (n.x * n.y) + slot] = id.x | (id.y << 16u);
}
