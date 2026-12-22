#include "render/terrain/raster.wgsl"
#include "render/terrain/resources.wgsl"
#include "render/terrain/rock.wgsl"
#include "render/terrain/cliff.wgsl"

// The ground as a solid: field(p) < 0 inside, > 0 in the air, roughly metres near the surface. The mesher extracts the zero set,
// so steep walls get as many vertices as meadows and rock may overhang.
//
// The field must be ONE function of position, the same for every level of detail. If neighbouring levels disagreed about the
// sign at a shared lattice point, the seam between them would open. Only slopes may be filtered (they just steer vertices).

struct Column {   // 40 bytes, see mesher.ts. render/pilot/probe.wgsl reads h, k and rock
  slope: vec2f,
  facing: vec2f,
  h: f32,
  k: f32,         // 1 / length of the unnormalised gradient
  rock: f32,
  green: f32,
  cliff: f32,     // share of the laser field
}

/** The coarsest level that is loaded decides where the world ends. */
fn insideWorld(p: vec2f) -> bool {
  let l = select(select(1u, 2u, frame.levels[2].valid > 0.5), 3u, frame.levels[3].valid > 0.5);
  let q = p - frame.levels[l].origin;
  return all(q > vec2f(0.0)) && all(q < vec2f(frame.levels[l].size));
}

fn columnAt(p: vec2f) -> Column {
  // Beyond the edge there is only air. The cut faces outwards, so nobody inside sees it.
  if (!insideWorld(p)) { return Column(vec2f(0.0), vec2f(0.0), -1e4, 1.0, 0.0, 0.0, 0.0); }
  let g = groundAt(p, 0.0);
  let guide = guideAt(p, 0.0);
  let cliff = cliffShare(p);
  return Column(g.yz, guide.facing, g.x, inverseSqrt(1.0 + dot(g.yz, g.yz)), guide.rock, guide.green, cliff);
}

/** Smallest rock structure in the mesh, metres. The same at all levels, see above. */
const MESH_DETAIL = 0.1;

/** Distance to the undisplaced ground: height raster, laser field, or both in their overlap. */
fn baseDistance(p: vec3f, c: Column) -> f32 {
  let d = (p.y - c.h) * c.k;
  if (c.cliff <= 0.0) { return d; }
  let f = cliffDistance(p);
  return select(d, mix(clamp(d, -3.0, 3.0), f.x, c.cliff), f.y > 0.5);
}

/** Which way the ground faces around p and how much of it is bare steep rock. Measured walls turn corners and lean over in
    places where the raster, which only knows them from above, has a meadow. */
struct Face { facing: vec2f, rock: f32 }
fn faceAt(p: vec3f, c: Column) -> Face {
  if (c.cliff <= 0.0) { return Face(c.facing, c.rock); }
  let e = 1.6;
  let x1 = cliffDistance(p + vec3f(e, 0.0, 0.0)); let x0 = cliffDistance(p - vec3f(e, 0.0, 0.0));
  let z1 = cliffDistance(p + vec3f(0.0, 0.0, e)); let z0 = cliffDistance(p - vec3f(0.0, 0.0, e));
  let known = c.cliff * min(min(x1.y, x0.y), min(z1.y, z0.y));
  var g = vec2f(x1.x - x0.x, z1.x - z0.x) / (2.0 * e);
  g /= max(length(g), 1.0);
  return Face(mix(c.facing, g, known), mix(c.rock, steepShare(length(g)), known));
}

/** Large invented relief gives way to the measured one. */
fn placeAt(p: vec3f, c: Column, f: Face) -> RockPlace {
  var r = rockPlace(p, Guide(f.facing, f.rock, c.green));
  r.macro_ *= 1.0 - 0.6 * c.cliff;
  return r;
}

fn fieldInColumn(p: vec3f, c: Column) -> f32 {
  let d = baseDistance(p, c);
  let most = max(c.rock, c.cliff);
  // Displacement can only change the sign inside its own range.
  if (most < 0.004 || d > ROCK_HIGHEST * most || d < ROCK_DEEPEST * most) { return d; }
  let f = faceAt(p, c);
  if (f.rock < 0.004) { return d; }
  return d - f.rock * rockDepth(p, placeAt(p, c, f), MESH_DETAIL);
}
fn fieldAt(p: vec3f) -> f32 { return fieldInColumn(p, columnAt(p.xz)); }

/** Normal of the undisplaced ground for a mesh with voxels of `s` metres. */
fn baseNormal(p: vec3f, s: f32, c: Column) -> vec3f {
  var slope = c.slope;
  if (s > 1.5) { slope = groundAt(p.xz, s).yz; }
  var n = normalize(vec3f(-slope.x, 1.0, -slope.y));
  if (c.cliff > 0.0) {
    let e = clamp(s, 0.7, 1.6);
    let a = cliffDistance(p + vec3f(e, -e, -e)); let b = cliffDistance(p + vec3f(-e, -e, e));
    let d = cliffDistance(p + vec3f(-e, e, -e)); let f = cliffDistance(p + vec3f(e, e, e));
    let g = vec3f(1.0, -1.0, -1.0) * a.x + vec3f(-1.0, -1.0, 1.0) * b.x + vec3f(-1.0, 1.0, -1.0) * d.x + vec3f(1.0) * f.x;
    if (a.y * b.y * d.y * f.y > 0.5 && dot(g, g) > 1e-4) { n = normalize(mix(n, normalize(g), c.cliff)); }
  }
  return n;
}

/** The same with the rock displacement. */
fn fieldNormal(p: vec3f, s: f32, c: Column) -> vec3f {
  let n = baseNormal(p, s, c);
  if (s > 3.0 || max(c.rock, c.cliff) < 0.004) { return n; }
  let f = faceAt(p, c);
  if (f.rock < 0.004) { return n; }
  return normalize(n - f.rock * rockAt(p, placeAt(p, c, f), vec3f(0.0), vec3f(0.0), max(MESH_DETAIL, s * 0.5)).gradient);
}
