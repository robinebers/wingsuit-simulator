// Runs once after loading (and again when finer heights arrive): puts every tree on the ground, picks its shape, and works
// out from its real neighbours how deep it stands in the shade of the stand.
#include "render/terrain/surface.wgsl"
#include "render/trees/common.wgsl"
#include "shaders/noise.wgsl"

struct Raw { x: f32, z: f32, what: u32 }   // public/world/trees.bin.gz: u8 height, radius, species, seed
@group(2) @binding(0) var<storage, read> raw: array<Raw>;
@group(2) @binding(1) var<storage, read> starts: array<u32>;       // first tree of every cell of the 256 x 256 grid
@group(2) @binding(2) var<storage, read_write> trees: array<Tree>;
@group(2) @binding(3) var<storage, read_write> cells: array<Cell>;
struct Job { first: u32, count: u32, _a: u32, _b: u32 }
@group(2) @binding(4) var<uniform> job: Job;
@group(2) @binding(5) var<storage, read> feet: array<f32>;       // elevation for trees on the valley walls, NaN = on the terrain

const GRID0 = vec2f(-8192.0);
/** A group takes one cell and shares its trees out among this many invocations. */
const LANES = 32u;
var<workgroup> lows: array<f32, LANES>;
var<workgroup> highs: array<f32, LANES>;

fn pick(species: u32, h: f32, r: f32, dense: f32, y: f32, seed: u32) -> u32 {
  let q = hashUf(seed * 7919u + u32(h * 4.0) * 131u + 17u);
  switch (species) {
    case 0u: {
      if (h < 9.5 + 2.5 * q) { return 3u; }
      if (h < 17.0 + 6.0 * q) { return 2u; }
      return select(1u, 0u, q < mix(0.12, 0.85, dense));
    }
    case 1u: { return select(4u, 5u, h < 15.0 + 6.0 * q); }
    case 2u: {
      let slim = h / max(r, 0.5);
      if (slim < 3.6) { return 6u; }
      // A free standing tree keeps its low branches.
      if (dense < 0.2) { return select(8u, 6u, slim < 5.0); }
      if (h < 12.0 + 4.0 * q) { return select(8u, 6u, slim < 4.4); }
      return select(select(7u, 6u, q < 0.30), 8u, q > 0.88);
    }
    default: { return select(9u, 10u, q < smoothstep(1450.0, 1950.0, y) * 0.65); }
  }
}

@compute @workgroup_size(LANES) fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let c = job.first + id.x + id.y * 256u;
  if (c >= job.first + job.count) { return; }
  let cell = cells[c];
  let col = cell.ij & 0xffffu;
  let row = cell.ij >> 16u;
  let origin = GRID0 + vec2f(f32(col), f32(row)) * 64.0;
  var lo = 1e9;
  var hi = -1e9;
  for (var k = lane; k < cell.count; k += LANES) {
    let i = cell.first + k;
    let t = raw[i];
    let p = vec2f(t.x, t.z);
    let h = f32(t.what & 255u) * 0.25;
    let r = f32((t.what >> 8u) & 255u) * 0.1;
    let species = (t.what >> 16u) & 255u;
    let seed = t.what >> 24u;
    // NaN has all exponent bits set. Comparing bits is safe, comparing floats may be optimised away.
    let wall = (bitcast<u32>(feet[i]) & 0x7f800000u) != 0x7f800000u;
    var y = feet[i];
    if (!wall) { y = surfaceHeight(p) - 0.05; }
    if ((t.what & 255u) == 0u) { trees[i] = Tree(0u, y, 0u, 0u); continue; }

    // Neighbours within 18 m: how high the stand closes around this tree, relative to its own top.
    var closed = 0.0;
    var level = 0.0;
    var weight = 0.0;
    for (var dz = -1; dz <= 1; dz++) {
      for (var dx = -1; dx <= 1; dx++) {
        let nc = vec2i(i32(col) + dx, i32(row) + dz);
        // Only cells that the 18 m circle can touch.
        let near = clamp(p, GRID0 + vec2f(nc) * 64.0, GRID0 + vec2f(nc + 1) * 64.0) - p;
        if (any(nc < vec2i(0)) || any(nc > vec2i(255)) || dot(near, near) > 324.0) { continue; }
        let g = u32(nc.y) * 256u + u32(nc.x);
        for (var j = starts[g]; j < starts[g + 1u]; j++) {
          if (j == i) { continue; }
          let q = raw[j];
          let d = distance(p, vec2f(q.x, q.z));
          if (d > 18.0) { continue; }
          let qh = f32(q.what & 255u) * 0.25;
          let qr = f32((q.what >> 8u) & 255u) * 0.1;
          let w = qr * qr * exp(-d * d / 110.0);
          closed += w;
          level += w * min(qh, h * 1.4);
          weight += w;
        }
      }
    }
    // Share of the ground that crowns cover around the tree.
    let cover = clamp(closed / 62.0, 0.0, 1.0);
    let shade = clamp(select(0.0, level / max(weight, 1e-4) / max(h, 1.0), weight > 0.0) * smoothstep(0.05, 0.75, cover), 0.0, 1.2);
    let v = pick(species, h, r, smoothstep(0.35, 0.8, cover), y, seed);

    // Colour: every tree differs a little, and follows the aerial photo a little.
    let a = hashUf(i * 3u + 1u);
    let b = hashUf(i * 3u + 2u);
    let f = hashUf(i * 3u + 3u);
    let photo = groundColor(p, 7.0);
    let lum = dot(photo, vec3f(0.2126, 0.7152, 0.0722)) + 1e-4;
    let hue = clamp(photo / lum, vec3f(0.55), vec3f(1.6));
    let green = select(vec3f(0.93, 1.05, 0.72), vec3f(0.95, 1.06, 0.60), species == 2u);
    var tint = vec3f(0.70 + 0.36 * a) * mix(vec3f(1.0), vec3f(1.20, 1.02, 0.84), (b - 0.55) * 0.55);
    tint *= mix(vec3f(1.0), hue / green, 0.22) * pow(clamp(lum / 0.045, 0.5, 2.0), 0.18);
    var dead = 0u;
    if (species == 0u && h > 8.0 && f < 0.011) { dead = 1u; }

    let local = clamp((p - origin) / 64.0, vec2f(0.0), vec2f(1.0));
    var o: Tree;
    o.xz = pack2x16unorm(local);
    o.y = y;
    o.what = (t.what & 0xffffu) | (v << 16u) | (dead << 20u) | (seed << 24u);
    o.look = pack4x8unorm(vec4f(clamp(tint * 0.5, vec3f(0.0), vec3f(1.0)), shade / 1.2));
    trees[i] = o;
    lo = min(lo, y);
    hi = max(hi, y + h * 1.05);
  }
  lows[lane] = lo;
  highs[lane] = hi;
  workgroupBarrier();
  if (lane > 0u) { return; }
  for (var l = 1u; l < LANES; l++) {
    lo = min(lo, lows[l]);
    hi = max(hi, highs[l]);
  }
  cells[c].yMin = lo;
  cells[c].yMax = hi;
}
