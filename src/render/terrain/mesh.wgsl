#include "render/terrain/field.wgsl"

// GPU mesher: dual contouring of field.wgsl on a lattice of cubes, one chunk of 32³ voxels per job.
//
// Every voxel that the surface crosses gets one vertex. A vertex also stores where the vertex of its parent voxel (one level
// coarser) sits. The vertex shader slides from one to the other with distance, so a chunk turns into exactly the mesh of the
// next level before that takes over: no popping, no cracks, no skirts. That only works if a parent vertex comes out bit-identical
// in both levels, therefore voxels and their parents go through the same code: a parent is a voxel of twice the size whose
// corners are every second lattice point.
//
// The surface fills one voxel in thirty, and most of the lattice is known to be rock or air from the height of its column. So
// each pass writes a list of what the next one has to look at:
//   columns    what the raster knows about each column of the lattice
//   bricks     which cubes of 4³ the surface can cross, and in which of them rock is displaced
//   corners    the field in displaced bricks. Everywhere else it is the height above the raster
//   scan       which voxels and which lattice edges the surface crosses
//   edges      where exactly it crosses an edge, and its normal there. Up to four voxels share an edge
//   place      the vertices, parents first
//   arguments  where the quads of each octant go. The draw arguments are written here, so a chunk can be drawn in the same frame
//              without the CPU knowing how big it is
//   quads

struct Job {
  origin: vec3i,  // north-west-bottom corner in voxels of `level`, a multiple of 32
  level: u32,     // voxel size is 2^(level - 4) metres
  slot: u32,      // where the result goes
  low: i32,       // lattice heights between which laser walls can be
  high: i32,
}
const BATCH = @{BATCH}u;
const BATCHES = @{BATCHES}u;
struct Batch { index: u32, jobs: array<Job, BATCH> }

@group(2) @binding(0) var<uniform> batch: Batch;
@group(2) @binding(1) var<storage, read_write> columns: array<Column>;
struct Work {
  count: array<atomic<u32>, 8 * BATCHES>,  // entries in each list
  lists: array<u32, LIST_WORDS>,
  grid: array<u32>,                        // per job, see below
}
@group(2) @binding(2) var<storage, read_write> work: Work;
@group(2) @binding(3) var<storage, read_write> edges: array<vec4u>;   // first what to solve, then the solution
struct DrawArguments { indexCount: u32, instanceCount: u32, firstIndex: u32, baseVertex: u32, firstInstance: u32 }
struct Mesh {
  draws: array<DrawArguments, 9>,  // each octant, then the whole chunk
  vertices: atomic<u32>,
  quads: array<atomic<u32>, 8>,    // per octant
  cursor: array<atomic<u32>, 8>,   // where the next quad of an octant goes
  _pad: array<u32, 2>,             // 256 bytes
}
@group(2) @binding(4) var<storage, read_write> meshes: array<Mesh>;
@group(2) @binding(5) var<storage, read_write> outVertices: array<u32>; // 5 words each, see vertex.wgsl
@group(2) @binding(6) var<storage, read_write> outQuads: array<u32>;    // 3 words = 6 u16 indices each, sorted by octant

/** The dispatches over the lists. Those a pass is dispatched with cannot be bound to it, so they are in two buffers. */
struct Dispatch { groups: atomic<u32>, y: u32, z: u32, _pad: u32 }
@group(1) @binding(0) var<storage, read_write> dispatches: array<Dispatch, 8 * BATCHES>;
@group(1) @binding(1) var<uniform> parents: u32;                      // 1 while placeMain works on the parents

// The lattice of a job starts two points below the chunk's origin: quads on its lower faces need the voxels next door, and those
// have parents that reach one further. It ends on the chunk's upper faces.
const SIDE = 35u;
const POINTS = SIDE * SIDE * SIDE;
const COLUMNS = SIDE * SIDE;
const PARENT_SIDE = 18u;           // parent voxels per side, the first one starts at lattice point -2
const FIELD = 0u;                  // where each part of a job's grid begins: field at the lattice points,
const VERTEX = POINTS;             // vertex of the voxel that starts there,
const EDGE = 2u * POINTS;          // first edge that starts there * 8, and in the low bits which axes have one
const PARENT_EDGE = 3u * POINTS;   // the same for parents
const PARENT = PARENT_EDGE + PARENT_SIDE * PARENT_SIDE * PARENT_SIDE;  // vertex of a parent, 4 words
const GRID = PARENT + 4u * PARENT_SIDE * PARENT_SIDE * PARENT_SIDE;

const BRICKS = 10u;                // per side. The first one holds the lattice points -4 .. -1
const MAX_BRICKS = BATCH * BRICKS * BRICKS * BRICKS;
const MAX_VERTICES = @{MAX_VERTICES}u;
const MAX_CELLS = BATCH * MAX_VERTICES;
const MAX_EDGES = @{MAX_EDGES}u;
const MAX_QUADS = @{MAX_QUADS}u;
const FIRST_INSTANCE = @{FIRST_INSTANCE}u;
// The lists. Edges are kept in a buffer of their own.
const EVALUATE = 0u;   // bricks
const SCAN = 1u;       // bricks
const VOXELS = 2u;     // two words: where, and the corners in rock
const PARENTS = 3u;    // the same
const SOLVE = 4u;      // edges
const LIST = array<u32, 4>(0u, MAX_BRICKS, 2u * MAX_BRICKS, 2u * MAX_BRICKS + 2u * MAX_CELLS);
const LIST_WORDS = 2u * MAX_BRICKS + 3u * MAX_CELLS;
const ROOM = array<u32, 5>(MAX_BRICKS, MAX_BRICKS, MAX_CELLS, MAX_CELLS / 2u, MAX_EDGES);

/** Not exp2(): that is only nearly right on some GPUs, and levels must agree on every lattice point to the last bit. */
fn voxelSize(level: u32) -> f32 { return f32(1u << level) / 16.0; }
fn cube(i: u32, n: u32) -> vec3u { return vec3u(i % n, (i / n) % n, i / (n * n)); }
fn point(c: vec3i) -> u32 { let q = vec3u(c + 2); return q.x + SIDE * (q.y + SIDE * q.z); }
fn parentPoint(c: vec3i) -> u32 { let q = vec3u((c + 2) >> vec3u(1u)); return q.x + PARENT_SIDE * (q.y + PARENT_SIDE * q.z); }
fn columnOf(job: u32, x: i32, z: i32) -> u32 { return job * COLUMNS + u32(z + 2) * SIDE + u32(x + 2); }
/** Lattice point of a chunk from -4 on in the low 18 bits, room for 14 bits above. */
fn packPoint(c: vec3i) -> u32 { let q = vec3u(c + 4); return q.x | (q.y << 6u) | (q.z << 12u); }
fn unpackPoint(v: u32) -> vec3i { return vec3i(vec3u(v, v >> 6u, v >> 12u) & vec3u(63u)) - 4; }

/** Makes room for n more entries, `width` of which one workgroup takes. Returns the first. */
fn append(list: u32, n: u32, width: u32) -> u32 {
  let at = atomicAdd(&work.count[batch.index * 8u + list], n);
  atomicMax(&dispatches[batch.index * 8u + list].groups, (min(at + n, ROOM[list]) + width - 1u) / width);
  return at;
}
fn lengthOf(list: u32) -> u32 { return min(atomicLoad(&work.count[batch.index * 8u + list]), ROOM[list]); }

@compute @workgroup_size(64) fn columnsMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wid.x * 64u + li;
  let job = batch.jobs[wid.y];
  if (i == 0u) {
    atomicStore(&meshes[job.slot].vertices, 0u);
    for (var k = 0u; k < 8u; k++) { atomicStore(&meshes[job.slot].quads[k], 0u); }
  }
  if (i >= COLUMNS) { return; }
  let c = job.origin.xz + vec2i(i32(i % SIDE), i32(i / SIDE)) - 2;
  columns[wid.y * COLUMNS + i] = columnAt(vec2f(c) * voxelSize(job.level));
}

/** The displaced part of fieldInColumn() has to be evaluated here, everything else follows from the height of the column. */
fn displaced(d: f32, most: f32) -> bool { return !(most < 0.004 || d > ROCK_HIGHEST * most || d < ROCK_DEEPEST * most); }

/** Bricks between two lattice heights. */
fn layers(low: f32, high: f32) -> vec2i { return vec2i(clamp(vec2f(low, high), vec2f(-2.0), vec2f(32.0))) + 4; }

@compute @workgroup_size(100) fn bricksMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let job = batch.jobs[wid.y];
  let s = voxelSize(job.level);
  let first = vec2i(vec2u(li % BRICKS, li / BRICKS)) * 4 - 4;
  var surface = vec2f(1e9, -1e9);   // lattice heights between which the field can change its sign, also in the next columns
  var rock = vec2f(1e9, -1e9);      // where it is displaced
  for (var i = 0; i < 25; i++) {
    let c = first + vec2i(i % 5, i / 5);
    if (any(c < vec2i(-2)) || any(c > vec2i(32))) { continue; }
    let col = columns[columnOf(wid.y, c.x, c.y)];
    let most = max(col.rock, col.cliff);
    var band = vec2f(col.h) + select(vec2f(0.0), vec2f(ROCK_DEEPEST, ROCK_HIGHEST) * most / col.k, most >= 0.004);
    band = band / s - f32(job.origin.y) + vec2f(-0.1, 0.1);
    if (col.cliff > 0.0) { band = vec2f(f32(job.low), f32(job.high)); }
    surface = vec2f(min(surface.x, band.x), max(surface.y, band.y));
    if ((most >= 0.004 || col.cliff > 0.0) && all(c < first + 4)) { rock = vec2f(min(rock.x, band.x), max(rock.y, band.y)); }
  }
  for (var k = 0u; k < 2u; k++) {
    // A voxel counts when the surface can touch any of its corners.
    let band = select(rock, vec2f(surface.x - 1.0, surface.y), k == SCAN);
    if (band.x > band.y || band.x > 32.0 || band.y < -2.0) { continue; }
    let y = layers(floor(band.x), ceil(band.y)) / 4;
    let n = u32(y.y - y.x + 1);
    let at = LIST[k] + append(k, n, 1u);
    for (var j = 0u; j < n; j++) { work.lists[at + j] = packPoint(vec3i(first.x, (y.x + i32(j)) * 4 - 4, first.y)) | (wid.y << 18u); }
  }
}

@compute @workgroup_size(64) fn cornersMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let e = work.lists[LIST[EVALUATE] + wid.x];
  let j = e >> 18u;
  let c = unpackPoint(e) + vec3i(cube(li, 4u));
  if (any(c < vec3i(-2)) || any(c > vec3i(32))) { return; }
  let job = batch.jobs[j];
  let p = vec3f(job.origin + c) * voxelSize(job.level);
  work.grid[j * GRID + FIELD + point(c)] = bitcast<u32>(fieldInColumn(p, columns[columnOf(j, c.x, c.z)]));
}

var<workgroup> field: array<f32, 125>;
var<workgroup> found: array<atomic<u32>, 4>;   // edges, voxels, parents, quads
var<workgroup> base: array<u32, 4>;            // where they go: edges, voxels, parents, vertex numbers

/** The eight corners of a voxel of 1 or 2 lattice steps: one bit each, set in rock. */
fn insideMask(at: u32, step: u32) -> u32 {
  var mask = 0u;
  for (var k = 0u; k < 8u; k++) {
    let f = field[at + step * ((k & 1u) + 5u * ((k >> 1u) & 1u) + 25u * (k >> 2u))];
    mask |= select(0u, 1u << k, f < 0.0);
  }
  return mask;
}
/** Which of the three edges that start at corner 0 cross the surface. */
fn crossedAxes(mask: u32) -> u32 { return (((mask >> 1u) & 3u) | ((mask >> 2u) & 4u)) ^ select(0u, 7u, (mask & 1u) == 1u); }

@compute @workgroup_size(125) fn scanMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let e = work.lists[LIST[SCAN] + wid.x];
  let j = e >> 18u;
  let job = batch.jobs[j];
  let first = unpackPoint(e);
  {
    let c = first + vec3i(cube(li, 5u));
    var f = 0.0;
    if (all(c >= vec3i(-2)) && all(c <= vec3i(32))) {
      let col = columns[columnOf(j, c.x, c.z)];
      f = (f32(job.origin.y + c.y) * voxelSize(job.level) - col.h) * col.k;
      var evaluated = displaced(f, max(col.rock, col.cliff));
      if (col.cliff > 0.0) {
        evaluated = c.y >= job.low && c.y <= job.high;
        f = f32(c.y - job.low);
      }
      if (evaluated) { f = bitcast<f32>(work.grid[j * GRID + FIELD + point(c)]); }
    }
    field[li] = f;
  }
  workgroupBarrier();

  let q = cube(li % 64u, 4u);
  let at = q.x + 5u * q.y + 25u * q.z;
  let c = first + vec3i(q);
  var mask = 0u; var axes = 0u; var parentMask = 0u; var parentAxes = 0u;
  var voxel = false; var parent = false; var lost = false;
  if (li < 64u && all(c >= vec3i(-1)) && all(c <= vec3i(32))) {
    // On the upper faces of the chunk only edges that lie in the face are left.
    let inside = c < vec3i(32);
    mask = insideMask(at, 1u);
    axes = crossedAxes(mask) & dot(vec3u(inside), vec3u(1u, 2u, 4u));
    voxel = all(inside) && mask != 0u && mask != 255u;
    if (voxel && all(c >= vec3i(0))) { atomicAdd(&found[3], countOneBits(axes)); }
  }
  if (li < 64u && all((q & vec3u(1u)) == vec3u(0u)) && all(c >= vec3i(-2)) && all(c <= vec3i(32))) {
    let inside = c < vec3i(32);
    parentMask = insideMask(at, 2u);
    parentAxes = crossedAxes(parentMask) & dot(vec3u(inside), vec3u(1u, 2u, 4u));
    if (all(inside)) {
      // Is there a vertex in one of its voxels, although its own corners may all be on the same side?
      var n = 0u;
      for (var k = 0u; k < 27u; k++) {
        let o = cube(k, 3u);
        n += select(0u, 1u, field[at + o.x + 5u * o.y + 25u * o.z] < 0.0);
      }
      parent = n != 0u && n != 27u;
      lost = parent && (parentMask == 0u || parentMask == 255u);
    }
  }
  let edgeCount = countOneBits(axes) + countOneBits(parentAxes) + u32(lost);
  var mine = array<u32, 3>();
  if (edgeCount > 0u) { mine[0] = atomicAdd(&found[0], edgeCount); }
  if (voxel) { mine[1] = atomicAdd(&found[1], 1u); }
  if (parent) { mine[2] = atomicAdd(&found[2], 1u); }
  workgroupBarrier();
  if (li == 0u) {
    let n = vec4u(atomicLoad(&found[0]), atomicLoad(&found[1]), atomicLoad(&found[2]), atomicLoad(&found[3]));
    if (n.x > 0u) { base[0] = append(SOLVE, n.x, 64u); }
    if (n.y > 0u) { base[1] = append(VOXELS, n.y, 64u); base[3] = atomicAdd(&meshes[job.slot].vertices, n.y); }
    if (n.z > 0u) { base[2] = append(PARENTS, n.z, 64u); }
    // Bricks begin at multiples of 4, so all voxels of one lie in the same octant.
    if (n.w > 0u) { atomicAdd(&meshes[job.slot].quads[octantOf(first)], n.w); }
  }
  workgroupBarrier();

  let g = j * GRID;
  let code = packPoint(c) | (j << 18u);
  var edge = base[0] + mine[0];
  if (edgeCount > 0u && edge + edgeCount <= MAX_EDGES) {
    for (var k = 0u; k < 2u; k++) {
      let bits = select(axes, parentAxes, k == 1u);
      if (bits != 0u) {
        if (k == 0u) { work.grid[g + EDGE + point(c)] = (edge << 3u) | bits; } else { work.grid[g + PARENT_EDGE + parentPoint(c)] = (edge << 3u) | bits; }
      }
      for (var a = 0u; a < 3u; a++) {
        if ((bits & (1u << a)) == 0u) { continue; }
        edges[edge] = vec4u(code | (a << 22u) | (k << 24u), bitcast<vec2u>(vec2f(field[at], field[at + (k + 1u) * array<u32, 3>(1u, 5u, 25u)[a]])), 0u);
        edge++;
      }
    }
    if (lost) {
      work.grid[g + PARENT_EDGE + parentPoint(c)] = edge << 3u;
      edges[edge] = vec4u(code | (3u << 22u) | (1u << 24u), 0u, 0u, 0u);
    }
  }
  if (voxel) {
    let id = base[3] + mine[1];
    work.grid[g + VERTEX + point(c)] = min(id, MAX_VERTICES);
    let to = base[1] + mine[1];
    if (to < ROOM[VOXELS]) { work.lists[LIST[VOXELS] + to * 2u] = code; work.lists[LIST[VOXELS] + to * 2u + 1u] = mask; }
  }
  if (parent) {
    let to = base[2] + mine[2];
    if (to < ROOM[PARENTS]) { work.lists[LIST[PARENTS] + to * 2u] = code; work.lists[LIST[PARENTS] + to * 2u + 1u] = select(parentMask, 0u, lost); }
  }
}

/** Column between two lattice columns. Voxels smaller than the raster cells need no new lookups. */
fn mixColumn(a: Column, b: Column, t: f32) -> Column {
  return Column(mix(a.slope, b.slope, t), mix(a.facing, b.facing, t), mix(a.h, b.h, t), mix(a.k, b.k, t), mix(a.rock, b.rock, t), mix(a.green, b.green, t), mix(a.cliff, b.cliff, t));
}

/**
 * Where the surface crosses a lattice edge, 0..1, by the Illinois method, and the normal at that point. Or, for a parent that misses a
 * detail of its voxels (no sign change), the point of the voxel closest to the surface: all its children collapse into that.
 */
@compute @workgroup_size(64) fn edgesMain(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= lengthOf(SOLVE)) { return; }
  let e = edges[id.x];
  let code = e.x;
  let j = (code >> 18u) & 15u;
  let axis = (code >> 22u) & 3u;
  let job = batch.jobs[j];
  let step = 1 + i32(code >> 24u);
  let s = voxelSize(job.level) * f32(step);
  let c = unpackPoint(code);
  let a = vec3f(job.origin + c) * voxelSize(job.level);
  let lost = axis == 3u;
  let way = select(vec3f(0.0), vec3f(1.0), vec3u(axis) == vec3u(0u, 1u, 2u));
  let ca = columns[columnOf(j, c.x, c.z)];
  let cb = columns[columnOf(j, min(c.x + select(0, step, axis == 0u), 32), min(c.z + select(0, step, axis == 2u), 32))];
  var t0 = 0.0; var t1 = 1.0; var f0 = bitcast<f32>(e.y); var f1 = bitcast<f32>(e.z);
  var t = f0 / (f0 - f1);
  var q = vec3f(0.5);
  var col = ca;
  var n = vec3f(0.0);
  for (var i = 0; i < 5; i++) {
    let p = a + select(way * t, q, lost) * s;
    var there = !lost && i == 4;
    var f = 0.0;
    if (!there) {
      if (lost || (axis != 1u && s >= 0.6)) { col = columnAt(p.xz); } else if (axis != 1u) { col = mixColumn(ca, cb, t); }
      f = fieldInColumn(p, col);
      there = !lost && abs(f) < s * 0.01;
    }
    if (lost || there) { n = fieldNormal(p, s, col); }
    if (there) { break; }
    if (lost) {
      q = clamp(q - n * (f / s), vec3f(0.0), vec3f(1.0));
      if (i == 2) { break; }
      continue;
    }
    if ((f < 0.0) == (f1 < 0.0)) { t1 = t; f1 = f; f0 *= 0.5; } else { t0 = t; f0 = f; f1 *= 0.5; }
    t = t0 + (t1 - t0) * f0 / (f0 - f1);
  }
  edges[id.x] = bitcast<vec4u>(select(vec4f(n, t), vec4f(q, 0.0), lost));
}

const EDGES = array<vec2u, 12>(
  vec2u(0, 1), vec2u(2, 3), vec2u(4, 5), vec2u(6, 7), vec2u(0, 2), vec2u(1, 3), vec2u(4, 6), vec2u(5, 7), vec2u(0, 4), vec2u(1, 5), vec2u(2, 6), vec2u(3, 7));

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

@compute @workgroup_size(64) fn placeMain(@builtin(global_invocation_id) id: vec3u) {
  let list = VOXELS + parents;
  if (id.x >= lengthOf(list)) { return; }
  let code = work.lists[LIST[list] + id.x * 2u];
  let mask = work.lists[LIST[list] + id.x * 2u + 1u];
  let j = code >> 18u;
  let g = j * GRID;
  let job = batch.jobs[j];
  let c = unpackPoint(code);
  let step = 1 + i32(parents);
  let s = voxelSize(job.level) * f32(step);

  var v: vec3f;
  if (mask == 0u) {
    v = bitcast<vec3f>(edges[work.grid[g + PARENT_EDGE + parentPoint(c)] >> 3u].xyz);
  } else {
    var points: array<vec3f, 12>;
    var normals: array<vec3f, 12>;
    var count = 0u;
    var mean = vec3f(0.0);
    for (var e = 0u; e < 12u; e++) {
      let k = EDGES[e];
      if (((mask >> k.x) & 1u) == ((mask >> k.y) & 1u)) { continue; }
      let a = vec3u(k.x & 1u, (k.x >> 1u) & 1u, k.x >> 2u);
      let from0 = c + vec3i(a) * step;
      let bits = select(work.grid[g + EDGE + point(from0)], work.grid[g + PARENT_EDGE + parentPoint(from0)], parents == 1u);
      let axis = e / 4u;
      let hit = bitcast<vec4f>(edges[(bits >> 3u) + countOneBits(bits & ((1u << axis) - 1u))]);
      let q = vec3f(a) + select(vec3f(0.0), vec3f(hit.w), vec3u(axis) == vec3u(0u, 1u, 2u));
      points[count] = q;
      normals[count] = hit.xyz;
      mean += q;
      count++;
    }
    mean /= f32(count);
    // Pull the mean onto the tangent planes of all crossings. Finds crests and ledge edges, stays put on smooth ground.
    v = mean;
    for (var it = 0; it < 6; it++) {
      var d = vec3f(0.0);
      for (var k = 0u; k < count; k++) { d += normals[k] * dot(normals[k], points[k] - v); }
      v += d / f32(count) * 1.4;
    }
    v = clamp(v, vec3f(0.0), vec3f(1.0));
  }
  // Voxel plus position inside it in 1/1024. The fraction is rounded alone: chunks that share a voxel number it differently.
  let q = vec3u((c + step) / step) * 1024u + vec3u(round(v * 1024.0));
  let attributes = attributesAt(vec3f(job.origin + c) * voxelSize(job.level) + v * s, s);
  if (parents == 1u) {
    let at = g + PARENT + parentPoint(c) * 4u;
    work.grid[at] = q.x | (q.y << 16u); work.grid[at + 1u] = q.z; work.grid[at + 2u] = attributes.x; work.grid[at + 3u] = attributes.y;
    return;
  }
  let number = work.grid[g + VERTEX + point(c)];
  if (number >= MAX_VERTICES) { return; }
  let p = g + PARENT + parentPoint(c) * 4u;
  let at = (job.slot * MAX_VERTICES + number) * 5u;
  outVertices[at] = q.x | (q.y << 16u);
  outVertices[at + 1u] = q.z | (work.grid[p] << 16u);
  outVertices[at + 2u] = (work.grid[p] >> 16u) | (work.grid[p + 1u] << 16u);
  outVertices[at + 3u] = attributes.x | (work.grid[p + 2u] << 16u);
  outVertices[at + 4u] = attributes.y | (work.grid[p + 3u] << 16u);
}

fn octantOf(c: vec3i) -> u32 { let q = vec3u(c) >> vec3u(4u); return q.x | (q.y << 1u) | (q.z << 2u); }

@compute @workgroup_size(1) fn argumentsMain(@builtin(workgroup_id) wid: vec3u) {
  let slot = batch.jobs[wid.x].slot;
  var first = 0u;
  for (var o = 0u; o < 8u; o++) {
    let n = min(atomicLoad(&meshes[slot].quads[o]), MAX_QUADS - first);
    atomicStore(&meshes[slot].cursor[o], first);
    meshes[slot].draws[o] = DrawArguments(n * 6u, 1u, (slot * MAX_QUADS + first) * 6u, slot * MAX_VERTICES, FIRST_INSTANCE + slot);
    first += n;
  }
  meshes[slot].draws[8] = DrawArguments(first * 6u, 1u, slot * MAX_QUADS * 6u, slot * MAX_VERTICES, FIRST_INSTANCE + slot);
}

fn positionOf(slot: u32, number: u32) -> vec3f {
  let at = (slot * MAX_VERTICES + number) * 5u;
  let xy = outVertices[at];
  return vec3f(f32(xy & 0xffffu), f32(xy >> 16u), f32(outVertices[at + 1u] & 0xffffu));
}

@compute @workgroup_size(64) fn quadsMain(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= lengthOf(VOXELS)) { return; }
  let code = work.lists[LIST[VOXELS] + id.x * 2u];
  let mask = work.lists[LIST[VOXELS] + id.x * 2u + 1u];
  let c = unpackPoint(code);
  if (any(c < vec3i(0))) { return; }
  let j = code >> 18u;
  let slot = batch.jobs[j].slot;
  let axes = crossedAxes(mask);
  let voxel = j * GRID + VERTEX + point(c);
  for (var a = 0u; a < 3u; a++) {
    if ((axes & (1u << a)) == 0u) { continue; }
    // The four voxels around the edge, counter-clockwise seen from outside.
    let steps = array<u32, 3>(1u, SIDE, SIDE * SIDE);
    let b = steps[(a + 1u) % 3u];
    let d = steps[(a + 2u) % 3u];
    var v = vec4u(work.grid[voxel - b - d], work.grid[voxel - d], work.grid[voxel], work.grid[voxel - b]);
    if ((mask & 1u) == 0u) { v = v.xwzy; }
    // A vertex that did not fit is MAX_VERTICES: collapse the quad.
    if (any(v >= vec4u(MAX_VERTICES))) { v = vec4u(0u); }
    let number = atomicAdd(&meshes[slot].cursor[octantOf(c)], 1u);
    if (number >= MAX_QUADS) { return; }
    let e = positionOf(slot, v[0]) - positionOf(slot, v[2]);
    let f = positionOf(slot, v[1]) - positionOf(slot, v[3]);
    let o = (slot * MAX_QUADS + number) * 3u;
    let short = dot(e, e) <= dot(f, f);
    outQuads[o] = v[0] | (v[1] << 16u);
    outQuads[o + 1u] = select(v[3] | (v[1] << 16u), v[2] | (v[0] << 16u), short);
    outQuads[o + 2u] = v[2] | (v[3] << 16u);
  }
}
