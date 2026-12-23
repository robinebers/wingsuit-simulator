#include "render/terrain/raster.wgsl"
#include "render/terrain/resources.wgsl"

// Rock walls. The survey has one sample per metre of ground, which on a vertical wall is nothing at all. Here the wall gets its beds,
// blocks, cracks and colour back: a 128 m relief and scanned rock at two sizes, projected horizontally onto the wall and following
// the strata. The mesher displaces the ground with rockDepth(), the pixel shader evaluates the same functions for normals and
// colour. Nothing in here knows where position and normal come from.

const ROCK_FORWARD = -0.42;   // metres. Moves the mean so that the whole relief fits into the envelope
const ROCK_DEEPEST = -2.9;
const ROCK_HIGHEST = 0.45;
const SKIN = 0.21;            // the finest scale repeats the scans at this size

struct Guide {
  facing: vec2f,   // horizontal part of the averaged normal
  rock: f32,       // 0..1 bare steep rock
  green: f32,      // 0..1 how much of the photo is vegetation
}
fn guideAt(p: vec2f, footprint: f32) -> Guide {
  let w0 = levelWeight(0u, p, LEVEL_MARGIN.x);
  var g = vec4f(0.5, 0.5, 0.0, 0.0);
  if (w0 < 1.0) {
    let w1 = levelWeight(1u, p, LEVEL_MARGIN.y);
    let lod = log2(max(footprint, 1.0) / frame.levels[1].size * f32(textureDimensions(guide1).x));
    if (w1 > 0.0) { g = mix(g, textureSampleLevel(guide1, sLinearClamp, levelUvOf(1u, p), lod), w1); }
  }
  if (w0 > 0.0) {
    let lod = log2(max(footprint, 1.0) / frame.levels[0].size * f32(textureDimensions(guide0).x));
    g = mix(g, textureSampleLevel(guide0, sLinearClamp, levelUvOf(0u, p), lod), w0);
  }
  return Guide(g.rg * 2.0 - 1.0, g.b, g.a);
}

/** Share of bare rock from the horizontal length of a unit normal: nothing up to 33 degrees, all from 52. */
fn steepShare(horizontal: f32) -> f32 { return smoothstep(0.55, 0.79, horizontal); }

/** Four smooth random fields 0..1 with features of about `spacing` metres. */
fn noiseAt(p: vec3f, spacing: f32) -> vec4f { return textureSampleLevel(noiseTex, sLinearRepeat, p / (spacing * 8.0), 0.0); }

/** Height within the rock layers. They dip gently and are folded a little. No texture here: its steps would cut the scans. */
fn strataAt(p: vec3f) -> f32 {
  return p.y + 0.03 * p.x - 0.06 * p.z + 9.0 * sin(p.x * 0.0051 + p.z * 0.0023 + 0.9) + 7.0 * sin(p.z * 0.0043 - p.x * 0.0019)
    + 1.5 * sin(p.x * 0.031 + p.z * 0.023 + p.y * 0.009) + 0.8 * sin(p.z * 0.047 - p.x * 0.011 + 2.0);
}

/** One texel of a wall material in wall coordinates: x along the wall, y up. */
struct Wall {
  height: f32,     // metres outwards from the mean surface
  slope: vec2f,    // d height / d x, d y
  detail: vec3f,   // colour factor, mean 1
  rough: f32,
  occlusion: f32,
}
struct Footprint { dx: vec2f, dy: vec2f, metres: f32 }

fn mixWall(a: Wall, b: Wall, w: f32) -> Wall {
  return Wall(mix(a.height, b.height, w), mix(a.slope, b.slope, w), mix(a.detail, b.detail, w), mix(a.rough, b.rough, w), mix(a.occlusion, b.occlusion, w));
}

fn hash21(i: f32, seed: f32) -> vec4f {
  var q = fract(vec4f(i + seed * 17.31) * vec4f(0.1031, 0.1030, 0.0973, 0.1099));
  q += dot(q, q.wzxy + 33.33);
  return fract((q.xxyz + q.yzzw) * q.zywx);
}

/** Slow fields that steer the rock around a point. */
struct RockPlace {
  strata: f32,     // height within the layers
  patches: vec2f,  // patch index of the macro relief and of the scans
  alpine: f32,     // 0 limestone .. 1 gneiss
  ledges: f32,     // 0..1 share of vegetated steps
  massive: f32,    // 0..1 smooth plates instead of blocks
  wx: f32,         // 1 = seen along x, 0 = along z
  hue: f32,        // 0..1 grey to ochre
  macro_: f32,     // strength of the 128 m relief
}
fn rockPlace(p: vec3f, g: Guide) -> RockPlace {
  let far = noiseAt(p, 150.0);
  let near = noiseAt(p, 31.0);
  // A wall that faces east or west is seen along x, one that faces north or south along z.
  let a = abs(g.facing);
  let steep = length(g.facing);   // sine of the averaged slope
  // Smooth massive plates, 30 to 80 m wide, between zones that break into beds and blocks.
  let massive = smoothstep(0.86, 0.95, steep) * smoothstep(0.42, 0.56, mix(far.g, near.g, 0.3));
  return RockPlace(
    strataAt(p),
    vec2f(far.r, near.r) * 5.0,
    smoothstep(2350.0, 2950.0, p.y + (far.b - 0.5) * 420.0),
    smoothstep(0.25, 0.6, g.green + (near.b - 0.5) * 0.3) * smoothstep(0.985, 0.90, steep) * smoothstep(2400.0, 2100.0, p.y),
    massive,
    smoothstep(-0.12, 0.12, (a.x - a.y) / max(a.x + a.y, 1e-3)),
    mix(far.a, near.a, 0.4),
    mix(1.0, 0.38, massive));
}

struct Pick { size: f32, relief: f32, flip: f32, offset: vec2f }
fn pickPart(layer: u32, index: f32, seed: f32, scale: f32) -> Pick {
  let r = hash21(index, seed);
  return Pick(materials.shape[layer].x * scale, materials.shape[layer].y * scale, select(-1.0, 1.0, r.z > 0.5), r.wx * 7.0);
}
fn wallUv(uv: vec2f, c: Pick) -> vec2f { return vec2f(uv.x * c.flip, -uv.y) / c.size + c.offset; }

fn slopeOf(rg: vec2f, flip: f32) -> vec2f {
  let n = rg * 2.0 - 1.0;
  let s = -n / sqrt(max(1.0 - dot(n, n), 0.05));
  return vec2f(s.x * flip, s.y);
}

fn wallTexel(uv: vec2f, f: Footprint, layer: u32, index: f32, seed: f32, scale: f32) -> Wall {
  let c = pickPart(layer, index, seed, scale);
  let st = wallUv(uv, c);
#if MESH
  let lod = log2(f.metres * f32(textureDimensions(detailTex).x) / c.size);
  let d = vec4f(0.5, 0.5, 0.5, textureSampleLevel(detailTex, sLinearRepeat, st, layer, lod).a);
  let s = textureSampleLevel(surfaceTex, sLinearRepeat, st, layer, lod);
#else
  let k = finest(layer, vec2f(f.dx.x * c.flip, -f.dx.y) / c.size, vec2f(f.dy.x * c.flip, -f.dy.y) / c.size);
  let d = textureSampleGrad(detailTex, rockSampler, st, layer, k[0], k[1]);
  let s = textureSampleGrad(surfaceTex, rockSampler, st, layer, k[0], k[1]);
#endif
  return Wall((d.a - materials.shape[layer].z) * c.relief, slopeOf(s.rg, c.flip), d.rgb * 2.0, s.b, s.a);
}

const PATCH_LOW = 0.40;
const PATCH_HIGH = 0.60;
/** Where two materials meet, whichever stands out further wins: the border follows blocks instead of fading. */
fn meet(t: f32, ha: f32, hb: f32, relief: f32) -> f32 { return smoothstep(0.3, 0.7, t + (hb - ha) / relief * 0.6); }

// Nearly everywhere one patch, one kind of rock and one projection plane are enough, at the borders two. All functions below go
// through both in a loop and skip what has no share. Written out as branches the same maths grows to several times the code.

/** Is part 0 or 1 of a pair without a share, when `t` is the share of part 1? */
fn unused(part: i32, t: f32) -> bool { return select(t >= 1.0, t <= 0.0, part == 1); }

/** A scan without visible repetition: irregular patches of the wall use different parts of it, some mirrored. */
fn wallPatches(uv: vec2f, f: Footprint, layer: u32, patches: f32, seed: f32, scale: f32) -> Wall {
  let i = floor(patches);
  let t = smoothstep(PATCH_LOW, PATCH_HIGH, patches - i);
  var w: Wall;
  for (var k = 0; k < 2; k++) {
    if (unused(k, t)) { continue; }
    let next = wallTexel(uv, f, layer, i + f32(k), seed, scale);
    if (k == 0 || t >= 1.0) { w = next; } else { w = mixWall(w, next, meet(t, w.height, next.height, materials.shape[layer].y * scale)); }
  }
  return w;
}

/** The strongest and the second kind of rock at a place, and how much of the second. */
struct Kinds { a: u32, b: u32, t: f32 }
fn rockKinds(r: RockPlace) -> Kinds {
  // At most two at a time: limestone gives way to ledges where it is green, and everything to gneiss higher up.
  if (r.alpine > 0.0) { return Kinds(select(LIMESTONE_A, LIMESTONE_B, r.massive > 0.5), GNEISS, r.alpine); }
  if (r.ledges > 0.0) { return Kinds(select(LIMESTONE_A, LIMESTONE_B, r.massive > 0.5), LEDGES, r.ledges); }
  return Kinds(LIMESTONE_A, LIMESTONE_B, r.massive);
}

/** The scans at natural size: one kind of rock, or two where they meet. */
fn wallRock(uv: vec2f, f: Footprint, r: RockPlace, patches: f32, seed: f32, scale: f32) -> Wall {
  let kinds = rockKinds(r);
  var w: Wall;
  for (var k = 0; k < 2; k++) {
    if (unused(k, kinds.t)) { continue; }
    let next = wallPatches(uv, f, select(kinds.a, kinds.b, k == 1), patches, seed, scale);
    if (k == 0 || kinds.t >= 1.0) { w = next; } else { w = mixWall(w, next, meet(kinds.t, w.height, next.height, 0.4 * scale)); }
  }
  return w;
}

/** The 128 m relief: xy slope, z occlusion. */
fn macroSurface(uv: vec2f, f: Footprint, index: f32) -> vec3f {
  let c = pickPart(MACRO_CLIFF, index, 1.0, 1.0);
#if MESH
  let s = textureSampleLevel(macroSurfaceTex, sLinearRepeat, wallUv(uv, c), max(1.0, log2(f.metres * 16.0))); // mip 0 may not be there yet
#else
  let s = textureSampleGrad(macroSurfaceTex, macroSampler, wallUv(uv, c), vec2f(f.dx.x * c.flip, -f.dx.y) / c.size, vec2f(f.dy.x * c.flip, -f.dy.y) / c.size);
#endif
  return vec3f(slopeOf(s.rg, c.flip), s.b);
}
/** Its height in metres. `lod` 0 is 6 cm. */
fn macroHeight(uv: vec2f, index: f32, lod: f32) -> f32 {
  let c = pickPart(MACRO_CLIFF, index, 1.0, 1.0);
  return (textureSampleLevel(macroHeightTex, sLinearRepeat, wallUv(uv, c), lod).r - materials.shape[MACRO_CLIFF].z) * c.relief;
}
/** Both: xy slope, z occlusion, w height, which is only looked up where something is mixed by it. */
fn macroWall(uv: vec2f, f: Footprint, r: RockPlace) -> vec4f {
  let i = floor(r.patches.x);
  let t = smoothstep(PATCH_LOW, PATCH_HIGH, r.patches.x - i);
  let mixed = (t > 0.0 && t < 1.0) || (r.wx > 0.0 && r.wx < 1.0);
  let lod = max(0.0, log2(f.metres * 16.0));
  var m = vec4f(0.0);
  for (var k = 0; k < 2; k++) {
    if (unused(k, t)) { continue; }
    var next = vec4f(macroSurface(uv, f, i + f32(k)), 0.0);
    if (mixed) { next.w = macroHeight(uv, i + f32(k), lod); }
    if (k == 0 || t >= 1.0) { m = next; } else { m = mix(m, next, meet(t, m.w, next.w, 3.3)); }
  }
  return m;
}

fn planeMix(wx: f32, hx: f32, hz: f32) -> f32 { return smoothstep(0.25, 0.75, wx + (hx - hz) * 0.25); }

/** Only the height of the scans. One lookup instead of two, this is what the mesher asks for most of the time. */
fn scanHeight(uv: vec2f, metres: f32, layer: u32, patches: f32) -> f32 {
  let i = floor(patches);
  let t = smoothstep(PATCH_LOW, PATCH_HIGH, patches - i);
  var h = 0.0;
  for (var k = 0; k < 2; k++) {
    if (unused(k, t)) { continue; }
    let c = pickPart(layer, i + f32(k), 2.0, 1.0);
    let next = (textureSampleLevel(detailTex, sLinearRepeat, wallUv(uv, c), layer, log2(metres * f32(textureDimensions(detailTex).x) / c.size)).a - materials.shape[layer].z) * c.relief;
    if (k == 0 || t >= 1.0) { h = next; } else { h = mix(h, next, meet(t, h, next, materials.shape[layer].y)); }
  }
  return h;
}
fn wallHeight(uv: vec2f, metres: f32, r: RockPlace) -> f32 {
  let i = floor(r.patches.x);
  let t = smoothstep(PATCH_LOW, PATCH_HIGH, r.patches.x - i);
  let kinds = rockKinds(r);
  var m = 0.0;
  var s = 0.0;
  for (var k = 0; k < 2; k++) {
    if (!unused(k, t)) {
      let next = macroHeight(uv, i + f32(k), 0.0);
      if (k == 0 || t >= 1.0) { m = next; } else { m = mix(m, next, meet(t, m, next, 3.3)); }
    }
    if (!unused(k, kinds.t)) {
      let next = scanHeight(uv, metres, select(kinds.a, kinds.b, k == 1), r.patches.y);
      if (k == 0 || kinds.t >= 1.0) { s = next; } else { s = mix(s, next, meet(kinds.t, s, next, 0.4)); }
    }
  }
  return m * r.macro_ + s;
}
/** Displacement of the wall in metres, outwards. */
fn rockDepth(p: vec3f, r: RockPlace, metres: f32) -> f32 {
  var h = vec2f(0.0);   // seen along z, along x
  for (var k = 0; k < 2; k++) {
    if (!unused(k, r.wx)) { h[k] = wallHeight(vec2f(select(p.x, p.z, k == 1), r.strata), metres, r); }
  }
  let w = select(planeMix(r.wx, h.y, h.x), r.wx, r.wx <= 0.0 || r.wx >= 1.0);
  return clamp(mix(h.x, h.y, w) + ROCK_FORWARD, ROCK_DEEPEST, ROCK_HIGHEST);
}

/** The relief and the scans on one projection plane. */
fn wallScales(uv: vec2f, f: Footprint, r: RockPlace) -> Wall {
  let m = macroWall(uv, f, r);
  var w = Wall(m.w * r.macro_, m.xy * r.macro_, vec3f(1.0), 0.8, mix(1.0, m.z, r.macro_));
  // Beyond a few hundred metres the scans average out to nothing.
  if (f.metres < 1.6) {
    let s = wallRock(uv, f, r, r.patches.y, 2.0, 1.0);
    let fade = 1.0 - smoothstep(0.9, 1.6, f.metres);
    w.height += s.height;
    w.slope += s.slope * fade;
    w.detail = mix(vec3f(1.0), s.detail, fade);
    w.rough = mix(w.rough, s.rough, fade);
    w.occlusion *= mix(1.0, s.occlusion, fade);
  }
  return w;
}

struct Rock {
  gradient: vec3f,  // of the displacement, in world axes
  detail: vec3f,
  rough: f32,
  occlusion: f32,
}

/** Rock at an absolute position. dx and dy are the screen derivatives of p; `metres` the size of a pixel or voxel. */
fn rockAt(p: vec3f, r: RockPlace, dx: vec3f, dy: vec3f, metres: f32) -> Rock {
  var w: Wall;
  var gradient = vec3f(0.0);
  for (var k = 0; k < 2; k++) {
    if (unused(k, r.wx)) { continue; }
    let x = k == 1;   // seen along x, else along z
    let next = wallScales(vec2f(select(p.x, p.z, x), r.strata), Footprint(vec2f(select(dx.x, dx.z, x), dx.y), vec2f(select(dy.x, dy.z, x), dy.y), metres), r);
    let g = select(vec3f(next.slope, 0.0), vec3f(0.0, next.slope.yx), x);
    if (k == 0 || r.wx >= 1.0) { w = next; gradient = g; continue; }
    let t = planeMix(r.wx, next.height, w.height);
    w = mixWall(w, next, t);
    gradient = mix(gradient, g, t);
  }
  return Rock(gradient, w.detail, w.rough, w.occlusion);
}

#if MESH
#else
/** The skin of the rock from a few metres away. Projected along the two strongest axes of the local normal n, so ledges and the
    sides of blocks are as sharp as the face. */
fn rockSkin(p: vec3f, n: vec3f, r: RockPlace, dx: vec3f, dy: vec3f, metres: f32) -> Rock {
  let patches = noiseAt(p, 5.3).r * 5.0;
  let a = abs(n);
  var w = a / max(a.x, max(a.y, a.z));
  w = smoothstep(vec3f(0.72), vec3f(1.0), w);
  w /= w.x + w.y + w.z;
  let layer = select(select(LIMESTONE_A, LIMESTONE_B, r.massive > 0.5), GNEISS, r.alpine > 0.5);
  var out = Rock(vec3f(0.0), vec3f(0.0), 0.0, 0.0);
  for (var k = 0; k < 3; k++) {
    let share = w[k];
    if (share <= 0.01) { continue; }
    // The plane that is seen along axis k: right and up in the image.
    let u = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), k == 0);
    let v = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), k == 1);
    let f = Footprint(vec2f(dot(dx, u), dot(dx, v)), vec2f(dot(dy, u), dot(dy, v)), metres);
    let t = wallPatches(vec2f(dot(p, u), dot(p, v)), f, layer, patches, array<f32, 3>(3.0, 5.0, 4.0)[k], SKIN);
    out = Rock(out.gradient + (u * t.slope.x + v * t.slope.y) * share, out.detail + t.detail * share, out.rough + t.rough * share, out.occlusion + t.occlusion * share);
  }
  return out;
}

/** Large stains of a wall: the water streaks of the massive limestone, enlarged. Mean about 1, down to 0.2 in the streaks. */
fn wallStains(p: vec3f, r: RockPlace, dx: vec3f, dy: vec3f) -> f32 {
  let x = r.wx > 0.5;
  let uv = vec2f(select(p.x, p.z, x), p.y);
  let gx = vec2f(select(dx.x, dx.z, x), dx.y); let gy = vec2f(select(dy.x, dy.z, x), dy.y);
  let c = pickPart(LIMESTONE_B, floor(r.patches.x + 0.5), 6.0, 7.3);
  let k = vec2f(c.flip, -1.0) / c.size;
  let g = finest(LIMESTONE_B, gx * k, gy * k);
  let s = dot(textureSampleGrad(detailTex, rockSampler, wallUv(uv, c), LIMESTONE_B, g[0], g[1]).rgb, vec3f(0.4252, 1.4304, 0.1444));
  return clamp(1.0 + (s - 1.0) * 1.9, 0.2, 1.7);
}
#endif
