// GPU culling: visible cells -> chunks of up to 64 trees -> draw lists with level of detail, fades and wind.
#include "shaders/weather.wgsl"
#include "render/trees/common.wgsl"
#include "shaders/noise.wgsl"

@group(2) @binding(0) var<uniform> U: View;
@group(2) @binding(1) var<storage, read> variants: array<Variant, VARIANTS>;
@group(2) @binding(2) var<storage, read> cells: array<Cell>;
@group(2) @binding(3) var<storage, read> trees: array<Tree>;
@group(2) @binding(4) var<storage, read_write> chunks: array<vec2u>;           // cell, first tree in it | count << 16 | views << 24
@group(2) @binding(5) var<storage, read_write> dispatch: array<atomic<u32>, 4>;
@group(2) @binding(6) var<storage, read_write> args: array<atomic<u32>>;       // drawIndirect, 4 words per list
@group(2) @binding(7) var<storage, read_write> instances: array<Instance>;

fn cellRel(ij: u32) -> vec2f {
  let c = vec2i(i32(ij & 0xffffu), i32(ij >> 16u)) - vec2i(128);
  return vec2f(c - U.camCell) * 64.0 - U.camLocal.xz;
}

fn outside(p: vec4f, lo: vec3f, hi: vec3f) -> bool { return dot(p.xyz, select(lo, hi, p.xyz > vec3f(0.0))) + p.w < 0.0; }

/** Share of the trees that is drawn at a distance. Those that stay grow a little to cover for the others. */
fn keepShare(d: f32) -> f32 { return clamp(pow(U.thin.x / max(d, 1.0), U.thin.y), U.thin.z, 1.0); }

@compute @workgroup_size(64) fn cellMain(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= U.cellCount) { return; }
  let cell = cells[id.x];
  let o = cellRel(cell.ij);
  let lo = vec3f(o.x - 9.0, cell.yMin - U.camLocal.y - 2.0, o.y - 9.0);
  let hi = vec3f(o.x + 73.0, cell.yMax - U.camLocal.y + 2.0, o.y + 73.0);
  let near = length(clamp(vec3f(0.0), lo, hi)) * U.lodScale;
  if (near > U.lod.w) { return; }
  var views = 1u;
  // Earth curvature lowers far cells by up to 8 m at 11 km, the box is loose enough for that.
  for (var i = 0; i < 5; i++) { if (outside(U.planes[i], lo - vec3f(0.0, 9.0, 0.0), hi)) { views = 0u; break; } }
  for (var c = 0u; c < 4u; c++) {
    if (U.shadowOn[c] == 0u) { continue; }
    var inside = true;
    for (var i = 0u; i < 6u; i++) { if (outside(U.cascadePlanes[c * 6u + i], lo, hi)) { inside = false; break; } }
    if (inside) { views |= 2u << c; }
  }
  if (views == 0u) { return; }
  let n = u32(ceil(f32(cell.count) * keepShare(near)));
  let parts = (n + 63u) / 64u;
  let at = atomicAdd(&dispatch[0], parts);
  for (var i = 0u; i < parts; i++) {
    if (at + i < U.chunkCap) { chunks[at + i] = vec2u(id.x, (i * 64u) | (min(64u, n - i * 64u) << 16u) | (views << 24u)); }
  }
}

@compute @workgroup_size(1) fn clampChunks() { atomicMin(&dispatch[0], U.chunkCap); }

fn cap(list: u32) -> u32 { return U.caps[list / 4u][list % 4u]; }
fn put(list: u32, i: Instance) {
  let k = atomicAdd(&args[list * 4u + 1u], 1u);
  if (k < cap(list)) { instances[U.firsts[list / 4u][list % 4u] + k] = i; }
}

/** How far the top of a tree of height h leans, metres. Static lean from drag plus a slow swing at its own frequency. */
fn lean(at: vec3f, h: f32, seed: f32, time: f32) -> vec2f {
  let v = windAt(at, time).xz;
  let s = length(v);
  let k = 0.0135 * pow(s, 1.5) * h / 25.0 / max(s, 0.1);
  let f = 6.2831 * mix(0.62, 0.21, saturate1(h / 38.0));
  let swing = sin(time * f + seed * 40.0);
  let cross_ = sin(time * f * 0.83 + seed * 71.0);
  return v * (k * (1.0 + 0.38 * swing)) + vec2f(-v.y, v.x) * (k * 0.24 * cross_);
}

@compute @workgroup_size(64) fn treeMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let chunk = chunks[wid.x];
  if (li >= ((chunk.y >> 16u) & 255u)) { return; }
  let views = chunk.y >> 24u;
  let cell = cells[chunk.x];
  let k = (chunk.y & 0xffffu) + li;
  let t = trees[cell.first + k];
  if ((t.what & 255u) == 0u) { return; }     // was rock, see cliffs.ts
  let xz = cellRel(cell.ij) + unpack2x16unorm(t.xz) * 64.0;
  let rel = vec3f(xz.x, t.y - U.camLocal.y, xz.y);
  let v = (t.what >> 16u) & 15u;
  let kind = variants[v];
  let h = f32(t.what & 255u) * 0.25;
  var sy = h / kind.scale.w;
  // The laser sees the area of a crown. Extreme values are detection errors, so the shape stays near the model's.
  var sx = clamp(f32((t.what >> 8u) & 255u) * 0.1 / kind.size.x, sy * 0.62, sy * 1.5);

  let d = length(rel + vec3f(0.0, h * 0.5, 0.0)) * U.lodScale;
  let share = keepShare(d);
  let rank = (f32(k) + 0.5) / f32(cell.count);
  var grow = 1.0;
  if (share < 1.0) {
    let x = saturate1((share - rank) / (share * 0.18));
    if (x <= 0.0) { return; }
    // Fewer trees, so the others spread out. The last ones to stay shrink away before they go.
    grow = mix(1.0, pow(share, -0.42), 0.9) * x * (2.0 - x);
    sx *= grow;
    sy *= mix(1.0, x, 0.6);
  }
  let reach = kind.size.y * sx + 1.0;
  let mid = rel + vec3f(0.0, h * 0.5, 0.0);
  let radius = length(vec2f(reach, h * 0.55));

  var inst: Instance;
  inst.rel = rel;
  let seed = t.what >> 24u;
  let phase = leafPhase(dot(rel + vec3f(0.0, h * 0.6, 0.0), frame.sunDir) / -max(length(rel + vec3f(0.0, h * 0.6, 0.0)), 1.0));
  let base = v | (((t.what >> 20u) & 1u) << 4u) | (seed << 8u) | (u32(phase * 510.0 + 0.5) << 24u);
  inst.size = pack2x16float(vec2f(sx, sy));
  inst.look = t.look;

  var seen = (views & 1u) != 0u;
  if (seen) { for (var i = 0; i < 5; i++) { if (dot(U.planes[i].xyz, mid) + U.planes[i].w < -radius) { seen = false; break; } } }
  let shadows = views >> 1u;
  if (!seen && shadows == 0u) { return; }

  let small = pow(clamp(h / 25.0, 0.08, 1.4), 0.7);
  let lod = U.lod.xyz * small * kind.reach.xyz;
  if (d < U.lod.z * 1.6) {
    let at = rel + frame.camPos + vec3f(0.0, h * 0.7, 0.0);
    let sd = f32(seed) / 255.0;
    inst.bend = pack2x16float(lean(at, h, sd, frame.time));
    inst.bendOld = pack2x16float(lean(at, h, sd, frame.time - frame.dt));
  }

  if (seen) {
    let shrub = v >= 9u;
    // Position in the chain: 0..1 between two switch distances, with a soft zone of 10 percent around each of them.
    var level = 3u;
    if (d < lod.x) { level = 0u; } else if (d < lod.y) { level = 1u; } else if (d < lod.z) { level = 2u; }
    var other = level;
    var fade = 1.0;
    for (var i = 0u; i < 3u; i++) {
      let x = (d / lod[i] - 0.95) / 0.10;
      if (x > 0.0 && x < 1.0 && !(i == 2u && lod.y >= lod.z)) {
        level = i;
        other = select(i + 1u, 3u, i == 1u && lod.y >= lod.z);   // broad crowns go straight to pictures
        fade = 1.0 - x;
      }
    }
    // Shrubs have no level 0.
    if (shrub) { level = max(level, 1u); other = max(other, 1u); if (level == other) { fade = 1.0; } }
    // The near level replaces level 0 within a few crown widths of the camera.
    let gap = length(rel + vec3f(0.0, clamp(-rel.y, 0.0, h), 0.0)) - reach + 1.0;
    let nx = select(1.0, saturate1((gap - U.thin.w) / 3.0), kind.reach.w > 0.5 && level == 0u);
    let bucket = LIST_IMPOSTOR + min(IMPOSTOR_BUCKETS - 1u, u32(max(0.0, log2(d / U.lod.z) * 1.35 + 0.6)));
    // Fade byte: 0..127 draws where noise < fade, 128..255 draws where noise >= fade - 1. Both halves together fill every pixel.
    let f = u32(round(fade * 127.0));
    inst.what = base | (f << 16u);
    if (nx < 1.0) {
      let g = u32(round((1.0 - nx) * 127.0));
      inst.what = (inst.what & 0xff00ffffu) | (g << 16u);
      put(LIST_NEAR, inst);
      if (nx > 0.0) {
        inst.what = (inst.what & 0xff00ffffu) | ((g + 128u) << 16u);
        put(LIST_MESH + 3u, inst);
      }
      seen = false;
    }
    let holes = fade < 1.0 || (gap < CUT_FAR && level == select(0u, 1u, shrub));
    if (seen) {
    if (level < 3u) { put(LIST_MESH + level + select(0u, 3u, holes), inst); } else { put(bucket, inst); }
    if (other != level) {
      inst.what = base | ((f + 128u) << 16u);
      if (other < 3u) { put(LIST_MESH + other + 3u, inst); } else { put(bucket, inst); }
    }
    }
  }
  for (var c = 0u; c < 4u; c++) {
    if ((shadows & (1u << c)) == 0u) { continue; }
    var inside = true;
    for (var i = 0u; i < 6u; i++) {
      let p = U.cascadePlanes[c * 6u + i];
      if (dot(p.xyz, mid) + p.w < -radius) { inside = false; break; }
    }
    if (!inside) { continue; }
    // In coarse maps a tree is a few texels wide: fewer and broader outlines throw the same shadow. The choice depends on the tree alone.
    let part = U.cascadeShare[c];
    if (rank > part * share) { continue; }
    inst.what = base | (127u << 16u);
    inst.size = pack2x16float(vec2f(sx / sqrt(part), sy));
    put(LIST_SHADOW + c, inst);
  }
}

/** Lists that ran over keep what fits. */
@compute @workgroup_size(1) fn finish() {
  for (var i = 0u; i < LISTS; i++) { atomicMin(&args[i * 4u + 1u], cap(i)); }
}
