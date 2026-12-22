#include "render/terrain/field.wgsl"

// GPU mesher: dual contouring of field.wgsl on a lattice of cubes, one chunk of 32³ voxels per job.
//
// Every voxel that the surface crosses gets one vertex. A vertex also stores where the vertex of its parent voxel (one level
// coarser) sits. The vertex shader slides from one to the other with distance, so a chunk turns into exactly the mesh of the
// next level before that takes over: no popping, no cracks, no skirts. That only works if a parent vertex comes out bit-identical
// in both levels, therefore both grids (0 the chunk's own, 1 the parent's) go through the same entry points.
//
// Passes per batch: columns, corners, place, emit, count, arguments, quads. The draw arguments are written here as well, so a chunk
// can be drawn in the same frame without the CPU knowing how big it is.

struct Job {
  origin: vec3i,  // north-west-bottom corner in voxels of `level`, a multiple of 32
  level: u32,     // voxel size is 2^(level - 4) metres
  slot: u32,      // where the result goes
}
struct Batch { first: u32 }

@group(2) @binding(0) var<uniform> batch: Batch;
@group(2) @binding(1) var<storage, read> jobs: array<Job>;
@group(2) @binding(2) var<storage, read_write> columns: array<Column>;
@group(2) @binding(3) var<storage, read_write> corners: array<f32>;
@group(2) @binding(4) var<storage, read_write> cells: array<vec4u>;     // vertex inside the voxel and its attributes, y 0 = none
@group(2) @binding(5) var<storage, read_write> cellIndex: array<u32>;
struct Counts {
  vertices: atomic<u32>,
  quads: array<atomic<u32>, 8>,    // per octant
  cursor: array<atomic<u32>, 8>,   // where the next quad of an octant goes
}
@group(2) @binding(6) var<storage, read_write> counts: array<Counts>;
@group(2) @binding(7) var<storage, read_write> outVertices: array<u32>; // 5 words each, see vertex.wgsl
@group(2) @binding(8) var<storage, read_write> outQuads: array<u32>;    // 3 words = 6 u16 indices each, sorted by octant
struct DrawArguments { indexCount: u32, instanceCount: u32, firstIndex: u32, baseVertex: u32, firstInstance: u32 }
@group(2) @binding(9) var<storage, read_write> outArguments: array<array<DrawArguments, 9>>;  // each octant, then the whole chunk

// Corners and voxels start one below the chunk's origin because quads on its lower faces need the voxels next door.
const CORNERS = array<u32, 2>(34u, 18u);
const COLUMN_BASE = array<u32, 2>(0u, 34u * 34u);
const CORNER_BASE = array<u32, 2>(0u, 34u * 34u * 34u);
const CELL_BASE = array<u32, 2>(0u, 33u * 33u * 33u);
const COLUMNS_PER_JOB = 34u * 34u + 18u * 18u;
const CORNERS_PER_JOB = 34u * 34u * 34u + 18u * 18u * 18u;
const CELLS_PER_JOB = 33u * 33u * 33u + 17u * 17u * 17u;
const FINE_CELLS = 33u * 33u * 33u;
const MAX_VERTICES = @{MAX_VERTICES}u;
const MAX_QUADS = @{MAX_QUADS}u;
const FIRST_INSTANCE = @{FIRST_INSTANCE}u;

fn voxelSize(level: u32) -> f32 { return exp2(f32(level) - 4.0); }
fn unflatten(i: u32, n: u32) -> vec3u { return vec3u(i % n, (i / n) % n, i / (n * n)); }
fn flatten(c: vec3u, n: u32) -> u32 { return c.x + n * (c.y + n * c.z); }

@compute @workgroup_size(64) fn columnsMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let g = wid.z;
  let n = CORNERS[g];
  let i = wid.x * 64u + li;
  let job = jobs[batch.first + wid.y];
  if (i == 0u && g == 0u) {
    atomicStore(&counts[job.slot].vertices, 0u);
    for (var k = 0u; k < 8u; k++) { atomicStore(&counts[job.slot].quads[k], 0u); }
  }
  if (i >= n * n) { return; }
  let s = voxelSize(job.level + g);
  let c = (job.origin.xz >> vec2u(g)) + vec2i(i32(i % n), i32(i / n)) - 1;
  columns[wid.y * COLUMNS_PER_JOB + COLUMN_BASE[g] + i] = columnAt(vec2f(c) * s);
}

@compute @workgroup_size(64) fn cornersMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let g = wid.z;
  let n = CORNERS[g];
  let i = wid.x * 64u + li;
  if (i >= n * n * n) { return; }
  let job = jobs[batch.first + wid.y];
  let s = voxelSize(job.level + g);
  let c = unflatten(i, n);
  let col = columns[wid.y * COLUMNS_PER_JOB + COLUMN_BASE[g] + c.z * n + c.x];
  let p = vec3f((job.origin >> vec3u(g)) + vec3i(c) - 1) * s;
  corners[wid.y * CORNERS_PER_JOB + CORNER_BASE[g] + i] = fieldInColumn(p, col);
}

/** Voxel plus position inside it in 1/1024. The fraction is rounded alone: chunks that share a voxel number it differently. */
fn pack(c: vec3u, v: vec3f) -> vec3u { return c * 1024u + vec3u(round(v * 1024.0)); }

const EDGES = array<vec2u, 12>(
  vec2u(0, 1), vec2u(2, 3), vec2u(4, 5), vec2u(6, 7), vec2u(0, 2), vec2u(1, 3), vec2u(4, 6), vec2u(5, 7), vec2u(0, 4), vec2u(1, 5), vec2u(2, 6), vec2u(3, 7));

fn mixColumn(a: Column, b: Column, t: f32) -> Column {
  return Column(mix(a.slope, b.slope, t), mix(a.facing, b.facing, t), mix(a.h, b.h, t), mix(a.k, b.k, t), mix(a.rock, b.rock, t), mix(a.green, b.green, t), mix(a.cliff, b.cliff, t));
}
/** Column between two lattice columns. Voxels smaller than the raster cells need no new lookups. */
fn columnBetween(a: Column, b: Column, t: f32, p: vec2f, s: f32) -> Column {
  if (s < 0.6) { return mixColumn(a, b, t); }
  return columnAt(p);
}

struct Crossing { t: f32, column: Column }
/** Where the surface crosses the segment a..b (0..1), given field values of opposite sign. Illinois method. */
fn crossing(a: vec3f, b: vec3f, ca: Column, cb: Column, fa: f32, fb: f32, s: f32) -> Crossing {
  let upright = a.x == b.x && a.z == b.z;
  var t0 = 0.0; var t1 = 1.0; var f0 = fa; var f1 = fb;
  var t = f0 / (f0 - f1);
  var c = ca;
  for (var i = 0; i < 4; i++) {
    let p = mix(a, b, t);
    if (!upright) { c = columnBetween(ca, cb, t, p.xz, s); }
    let f = fieldInColumn(p, c);
    if (abs(f) < s * 0.01) { break; }
    if ((f < 0.0) == (f1 < 0.0)) { t1 = t; f1 = f; f0 *= 0.5; } else { t0 = t; f0 = f; f1 *= 0.5; }
    t = t0 + (t1 - t0) * f0 / (f0 - f1);
  }
  return Crossing(t, c);
}

@compute @workgroup_size(64) fn placeMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let g = wid.z;
  let n = CORNERS[g];
  let i = wid.x * 64u + li;
  if (i >= (n - 1u) * (n - 1u) * (n - 1u)) { return; }
  let job = jobs[batch.first + wid.y];
  let c = unflatten(i, n - 1u);
  let base = wid.y * CORNERS_PER_JOB + CORNER_BASE[g];
  let out = wid.y * CELLS_PER_JOB + CELL_BASE[g] + i;

  var f: array<f32, 8>;
  var mask = 0u;
  for (var k = 0u; k < 8u; k++) {
    f[k] = corners[base + flatten(c + vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u), n)];
    mask |= select(0u, 1u << k, f[k] < 0.0);
  }
  if (mask == 0u || mask == 255u) { cells[out] = vec4u(0u); return; }

  let s = voxelSize(job.level + g);
  let p0 = vec3f((job.origin >> vec3u(g)) + vec3i(c) - 1) * s;
  let columnBase = wid.y * COLUMNS_PER_JOB + COLUMN_BASE[g] + c.z * n + c.x;
  var points: array<vec3f, 12>;
  var normals: array<vec3f, 12>;
  var count = 0u;
  var mean = vec3f(0.0);
  for (var e = 0u; e < 12u; e++) {
    let k = EDGES[e];
    if (((mask >> k.x) & 1u) == ((mask >> k.y) & 1u)) { continue; }
    let a = vec3f(vec3u(k.x & 1u, (k.x >> 1u) & 1u, k.x >> 2u));
    let b = vec3f(vec3u(k.y & 1u, (k.y >> 1u) & 1u, k.y >> 2u));
    let ca = columns[columnBase + (k.x & 1u) + (k.x >> 2u) * n];
    let cb = columns[columnBase + (k.y & 1u) + (k.y >> 2u) * n];
    let hit = crossing(p0 + a * s, p0 + b * s, ca, cb, f[k.x], f[k.y], s);
    let q = mix(a, b, hit.t);
    points[count] = q;
    normals[count] = fieldNormal(p0 + q * s, s, hit.column);
    mean += q;
    count++;
  }
  mean /= f32(count);
  // Pull the mean onto the tangent planes of all crossings. Finds crests and ledge edges, stays put on smooth ground.
  var v = mean;
  for (var it = 0; it < 6; it++) {
    var d = vec3f(0.0);
    for (var k = 0u; k < count; k++) { d += normals[k] * dot(normals[k], points[k] - v); }
    v += d / f32(count) * 1.4;
  }
  v = clamp(v, vec3f(0.0), vec3f(1.0));
  let q = pack(c, v);
  cells[out] = vec4u(q.x | (q.y << 16u), q.z | 0x80000000u, attributesAt(p0 + v * s, s));
}

/** What the pixel shader cannot find out from the position: base normal, share of the laser field and the plane the rock is projected on. */
fn attributesAt(p: vec3f, s: f32) -> vec2u {
  let c = columnAt(p.xz);
  let n = baseNormal(p, s, c);
  let a = abs(faceAt(p, c).facing);
  let wx = smoothstep(-0.12, 0.12, (a.x - a.y) / max(a.x + a.y, 1e-3));
  var e = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.0) { e = (1.0 - abs(e.yx)) * select(vec2f(-1.0), vec2f(1.0), e >= vec2f(0.0)); }
  return vec2u(pack4x8snorm(vec4f(e, 0.0, 0.0)) & 0xffffu, pack4x8unorm(vec4f(c.cliff, wx, 0.0, 0.0)) & 0xffffu);
}

struct Parent { at: vec3u, attributes: vec2u }
/** Vertex of a parent voxel. Where the parent misses a detail (no sign change) all its children collapse into one point. */
fn parentVertex(job: Job, row: u32, c: vec3u) -> Parent {
  let v = cells[row * CELLS_PER_JOB + CELL_BASE[1] + flatten(c, 17u)];
  if (v.y != 0u) { return Parent(vec3u(v.x & 0xffffu, v.x >> 16u, v.y & 0xffffu), v.zw); }
  let s = voxelSize(job.level + 1u);
  let p0 = vec3f((job.origin >> vec3u(1u)) + vec3i(c) - 1) * s;
  var q = vec3f(0.5);
  for (var it = 0; it < 3; it++) {
    let p = p0 + q * s;
    let k = columnAt(p.xz);
    q = clamp(q - fieldNormal(p, s, k) * (fieldInColumn(p, k) / s), vec3f(0.0), vec3f(1.0));
  }
  return Parent(pack(c, q), attributesAt(p0 + q * s, s));
}

@compute @workgroup_size(64) fn emitMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wid.x * 64u + li;
  if (i >= FINE_CELLS) { return; }
  let v = cells[wid.y * CELLS_PER_JOB + i];
  if (v.y == 0u) { return; }
  let job = jobs[batch.first + wid.y];
  let id = atomicAdd(&counts[job.slot].vertices, 1u);
  cellIndex[wid.y * FINE_CELLS + i] = min(id, MAX_VERTICES);
  if (id >= MAX_VERTICES) { return; }
  let c = unflatten(i, 33u);
  let q = parentVertex(job, wid.y, (c + 1u) / 2u);
  let at = (job.slot * MAX_VERTICES + id) * 5u;
  outVertices[at] = v.x;
  outVertices[at + 1u] = (v.y & 0xffffu) | (q.at.x << 16u);
  outVertices[at + 2u] = q.at.y | (q.at.z << 16u);
  outVertices[at + 3u] = v.z | (q.attributes.x << 16u);
  outVertices[at + 4u] = v.w | (q.attributes.y << 16u);
}

fn finePosition(row: u32, i: u32) -> vec3f {
  let v = cells[row * CELLS_PER_JOB + i];
  return vec3f(f32(v.x & 0xffffu), f32(v.x >> 16u), f32(v.y & 0xffffu));
}

const CORNER_STEP = vec3u(1u, 34u, 34u * 34u);
const CELL_STEP = vec3u(1u, 33u, 33u * 33u);
fn octantOf(c: vec3u) -> u32 { return (c.x >> 4u) | ((c.y >> 4u) << 1u) | ((c.z >> 4u) << 2u); }

/** Lattice edges that start at a corner and cross the surface: one bit per axis, bit 3 set when the corner is outside. */
fn crossingEdges(row: u32, c: vec3u) -> u32 {
  let at = row * CORNERS_PER_JOB + flatten(c + 1u, 34u);
  let out = corners[at] >= 0.0;
  var bits = select(0u, 8u, out);
  for (var a = 0u; a < 3u; a++) { if ((corners[at + CORNER_STEP[a]] >= 0.0) != out) { bits |= 1u << a; } }
  return bits;
}

@compute @workgroup_size(64) fn countMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wid.x * 64u + li;
  if (i >= 32u * 32u * 32u) { return; }
  let c = unflatten(i, 32u);
  let n = countOneBits(crossingEdges(wid.y, c) & 7u);
  if (n > 0u) { atomicAdd(&counts[jobs[batch.first + wid.y].slot].quads[octantOf(c)], n); }
}

@compute @workgroup_size(1) fn argumentsMain(@builtin(workgroup_id) wid: vec3u) {
  let slot = jobs[batch.first + wid.y].slot;
  var first = 0u;
  for (var o = 0u; o < 8u; o++) {
    let n = min(atomicLoad(&counts[slot].quads[o]), MAX_QUADS - first);
    atomicStore(&counts[slot].cursor[o], first);
    outArguments[slot][o] = DrawArguments(n * 6u, 1u, (slot * MAX_QUADS + first) * 6u, slot * MAX_VERTICES, FIRST_INSTANCE + slot);
    first += n;
  }
  outArguments[slot][8] = DrawArguments(first * 6u, 1u, slot * MAX_QUADS * 6u, slot * MAX_VERTICES, FIRST_INSTANCE + slot);
}

@compute @workgroup_size(64) fn quadsMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wid.x * 64u + li;
  if (i >= 32u * 32u * 32u) { return; }
  let c = unflatten(i, 32u);
  let bits = crossingEdges(wid.y, c);
  if ((bits & 7u) == 0u) { return; }
  let slot = jobs[batch.first + wid.y].slot;
  let cell = flatten(c + 1u, 33u);
  let row = wid.y * FINE_CELLS;
  for (var a = 0u; a < 3u; a++) {
    if ((bits & (1u << a)) == 0u) { continue; }
    // The four voxels around the edge, counter-clockwise seen from outside.
    let b = CELL_STEP[(a + 1u) % 3u];
    let d = CELL_STEP[(a + 2u) % 3u];
    var q = array<u32, 4>(cell - b - d, cell - d, cell, cell - b);
    if ((bits & 8u) != 0u) { let t = q[1]; q[1] = q[3]; q[3] = t; }
    let e = finePosition(wid.y, q[0]) - finePosition(wid.y, q[2]);
    let g = finePosition(wid.y, q[1]) - finePosition(wid.y, q[3]);
    // An index that did not fit is MAX_VERTICES: collapse the quad.
    var v = vec4u(cellIndex[row + q[0]], cellIndex[row + q[1]], cellIndex[row + q[2]], cellIndex[row + q[3]]);
    if (any(v >= vec4u(MAX_VERTICES))) { v = vec4u(0u); }
    let id = atomicAdd(&counts[slot].cursor[octantOf(c)], 1u);
    if (id >= MAX_QUADS) { return; }
    let o = (slot * MAX_QUADS + id) * 3u;
    let short = dot(e, e) <= dot(g, g);
    outQuads[o] = v[0] | (v[1] << 16u);
    outQuads[o + 1u] = select(v[3] | (v[1] << 16u), v[2] | (v[0] << 16u), short);
    outQuads[o + 2u] = v[2] | (v[3] << 16u);
  }
}
