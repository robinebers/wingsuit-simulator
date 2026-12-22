#include "shaders/gbuffer.wgsl"
#include "shaders/noise.wgsl"

// Building data, see docs/assets/vectors.md. Group 2 of every pipeline in this module.

struct House {
  pos: vec3f,        // abs centre, y = ground
  height: f32,
  axis: vec2f,
  half: vec2f,
  eave: f32,
  kind: u32,         // category, finish, roof kind, flags
  seed: u32,
  storey: u32,       // plaster height cm, storey height cm
  wood: u32,
  plaster: u32,
  shutter: u32,
  trim: u32,
}
struct Face {
  ids: u32,
  size: u32,
  line: u32,
  peak: u32,
  ground: u32,
  grid: u32,
  extra: u32,
  color: u32,
}

@group(2) @binding(0) var<storage, read> cells: array<vec4f>;  // cell origin relative to the camera, computed in doubles
@group(2) @binding(1) var<storage, read> faces: array<Face>;
@group(2) @binding(2) var<storage, read> houses: array<House>;

const T_ROOF = 0u; const T_WALL = 1u; const T_GABLE = 2u; const T_FASCIA = 3u; const T_SOFFIT = 4u; const T_FLAT = 5u; const T_FLOOR = 6u; const T_POST = 7u;
const F_CHALET = 0u; const F_BOARDS = 1u; const F_TIMBER = 2u; const F_BARN = 3u; const F_PLASTER = 4u; const F_PLASTER_WOOD = 5u; const F_STONE = 6u;
const F_SHINGLE = 7u; const F_SHEET = 8u; const F_GARAGE = 9u; const F_MODERN = 10u; const F_GLASS = 11u; const F_DOME = 12u; const F_DECK = 13u;
const F_STEEL = 14u; const F_CHURCH = 15u; const F_CONCRETE = 16u; const F_ROAD = 17u; const F_RAIL = 18u; const F_PARKING = 19u;

fn linearColor(c: u32) -> vec3f {
  let s = unpack4x8unorm(c).rgb;
  return s * (s * (s * 0.305306011 + 0.682171111) + 0.012522878);
}
fn cmLo(v: u32) -> f32 { return f32(v & 0xffffu) * 0.01; }
fn cmHi(v: u32) -> f32 { return f32(v >> 16u) * 0.01; }
fn scmLo(v: u32) -> f32 { return f32(bitcast<i32>(v << 16u) >> 16u) * 0.01; }
fn scmHi(v: u32) -> f32 { return f32(bitcast<i32>(v) >> 16u) * 0.01; }
fn byteOf(v: u32, i: u32) -> u32 { return (v >> (i * 8u)) & 255u; }

/** Same as hash01() in tools/geo/vectors/pack_buildings.py. */
fn hash3(seed: u32, a: u32, b: u32) -> f32 {
  var h = (seed * 0x9E3779B1u) ^ (a * 0x85EBCA6Bu) ^ (b * 0xC2B2AE35u);
  h ^= h >> 15u; h *= 0x2C1B3C6Du; h ^= h >> 12u; h *= 0x297A2D39u; h ^= h >> 15u;
  return f32(h & 0xffffu) / 65535.0;
}

// Filtered pattern helpers. `w` is the width of the pixel footprint in the unit of x.
/** Coverage of the interval c - h .. c + h. */
fn pulse(x: f32, c: f32, h: f32, w: f32) -> f32 { return saturate1((h - abs(x - c)) / max(w, 1e-4) + 0.5); }
/** Mean over the footprint of a periodic pulse: on while fract(x) < duty. */
fn stripes(x: f32, duty: f32, w: f32) -> f32 {
  let v = max(w, 1e-3);
  let a = x - 0.5 * v; let b = x + 0.5 * v;
  return saturate1((floor(b) * duty + min(fract(b), duty) - floor(a) * duty - min(fract(a), duty)) / v);
}
/** 1 while a feature of size s is larger than the footprint, 0 when it is far below. */
fn seen(s: f32, w: f32) -> f32 { return saturate1(1.6 - 1.6 * w / s); }

/** What a wall, roof or box looks like at one point. The normal is in the face frame: x along, y up, z out. */
struct Mat {
  albedo: vec3f,
  normal: vec3f,
  rough: f32,
  occ: f32,
  shade: u32,
  custom: f32,
}
fn mat(albedo: vec3f, rough: f32) -> Mat { return Mat(albedo, vec3f(0.0, 0.0, 1.0), rough, 1.0, SHADE_DEFAULT, 0.5); }
fn mixMat(a: Mat, b: Mat, t: f32) -> Mat {
  if (t <= 0.0) { return a; }
  if (t >= 1.0) { return b; }
  return Mat(mix(a.albedo, b.albedo, t), mix(a.normal, b.normal, t), mix(a.rough, b.rough, t), mix(a.occ, b.occ, t), select(a.shade, b.shade, t > 0.5), select(a.custom, b.custom, t > 0.5));
}
fn grey(c: vec3f, t: f32) -> vec3f { return mix(c, vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722))), t); }

/**
 * Timber surface. `p.x` runs along the boards, `p.y` across, `size` is the board width, `fw` the footprint in the same axes.
 * `age` 0 fresh and protected .. 1 burnt dark by the sun and washed grey. Normal is (along, across).
 */
fn timber(p: vec2f, fw: vec2f, size: f32, base: vec3f, seed: f32, age: f32, gap: f32) -> Mat {
  let row = floor(p.y / size);
  let f = p.y / size - row;
  let r = hash12(vec2f(row, seed));
  let len = 2.7 + 2.1 * hash12(vec2f(row + 7.0, seed * 1.7));
  let sx = p.x / len + r * 5.0;
  let piece = hash12(vec2f(floor(sx) + 31.0 * r, row + seed));
  let see = seen(size, fw.y);
  var c = base * mix(1.0, mix(0.68, 1.34, piece), see);
  c = mix(c, vec3f(dot(c, vec3f(0.3, 0.5, 0.2))) * vec3f(1.04, 1.0, 0.95), (0.12 + 0.5 * age) * (0.55 + 0.45 * r));
  // grain: long soft streaks, then fine fibres and knots close up
  let g1 = vnoise2(vec2f(p.x * 0.9 + piece * 50.0, p.y / size * 5.0));
  let g2 = vnoise2(vec2f(p.x * 3.5 + piece * 90.0, p.y * 190.0)) * seen(0.011, fw.y);
  c *= 1.0 + 0.16 * g1 * seen(size * 0.4, fw.y) + 0.2 * g2;
  let knot = hash12(vec2f(floor(sx * 4.0), row * 3.0 + seed));
  if (knot > 0.86 && fw.x < 0.02) {
    let k = vec2f((fract(sx * 4.0) - 0.5) * len / 4.0, (f - 0.3 - 0.4 * fract(knot * 77.0)) * size);
    c *= mix(0.45, 1.0, smoothstep(0.006, 0.02, length(k * vec2f(0.7, 1.0))));
  }
  let joint = stripes(p.y / size + 0.5 * gap / size, gap / size, fw.y / size);
  let butt = pulse(fract(sx), 0.0, 0.004, fw.x / len) * see;
  c *= 1.0 - 0.72 * joint - 0.5 * butt;
  var m = mat(c, 0.82 - 0.12 * age);
  let bevel = smoothstep(0.32, 0.5, abs(f - 0.5)) * sign(f - 0.5) * seen(size * 0.5, fw.y);
  m.normal = normalize(vec3f(0.02 * g2, 0.5 * bevel + 0.05 * g2, 1.0));
  m.occ = 1.0 - 0.5 * joint;
  return m;
}

/** Lime plaster: rolled texture, faint cloudy stains. */
fn plasterMat(p: vec2f, fw: vec2f, base: vec3f, seed: f32) -> Mat {
  let q = p + 24.0 * hash22(vec2f(seed, seed * 0.37));     // small offsets keep the fine noise precise
  let a = vnoise2(q * 0.55);
  let b = vnoise2(q * 2.7);
  let fine = vnoise2(q * 60.0) * seen(0.03, max(fw.x, fw.y));
  var m = mat(base * (0.93 + 0.05 * a + 0.03 * b + 0.05 * fine), 0.92);
  if (max(fw.x, fw.y) < 0.02) {
    m.normal = normalize(vec3f(vnoise2(q * 60.0 + 3.1) * 0.12, fine * 0.12, 1.0));
  }
  return m;
}

/** Rubble masonry with mortar. */
fn stoneMat(p: vec2f, fw: vec2f, seed: f32, tone: vec3f) -> Mat {
  let rh = 0.27;
  let row = floor(p.y / rh);
  let r = hash12(vec2f(row, seed));
  let bw = 0.34 + 0.3 * r;
  let x = p.x / bw + r * 9.0 + 0.16 * vnoise2(p * 3.0);
  let y = p.y / rh + 0.13 * vnoise2(p * 2.3 + 9.0);
  let id = vec2f(floor(x) + 57.0 * r, floor(y));
  let h = hash22(id + seed);
  let f = vec2f(fract(x) - 0.5, fract(y) - 0.5);
  let w = max(fw.x / bw, fw.y / rh);
  let edge = max(abs(f.x) * 1.04, abs(f.y));
  let mortar = smoothstep(0.43 - 0.5 * w, 0.47 + 0.5 * w, edge);
  let see = seen(rh, fw.y);
  let grain = vnoise2(p * 26.0) * seen(0.06, fw.y);
  var c = tone * mix(1.0, 0.72 + 0.6 * h.x, see) * (1.0 + 0.18 * grain) * mix(vec3f(1.0), vec3f(1.05, 1.0, 0.92), h.y);
  c = mix(c, tone * 1.12, mortar * mix(0.3, 0.8, see));
  var m = mat(c, 0.93);
  let round = smoothstep(vec2f(0.25), vec2f(0.48), abs(f)) * sign(f) * see;
  m.normal = normalize(vec3f(round * 0.55 + 0.12 * grain, 1.0));
  m.occ = 1.0 - 0.35 * mortar * see;
  return m;
}
