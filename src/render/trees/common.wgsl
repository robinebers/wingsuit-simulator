#include "shaders/frame.wgsl"
// Data layouts and the crown light model shared by all tree shaders. Formats: docs/assets/trees.md.

const VARIANTS = 11u;
const LISTS = 17u;
// Draw lists. Solid lists hold trees that need no dithering, so that their pixels can use hidden surface removal.
const LIST_MESH = 0u;        // 0 1 2 levels 0 to 2 solid; 3 4 5 the same levels with holes: fading, or so close that needles are cut out
const LIST_IMPOSTOR = 6u;    // 6..11 near to far
const IMPOSTOR_BUCKETS = 6u;
const LIST_SHADOW = 12u;     // 12..15 one per cascade
const LIST_NEAR = 16u;       // spruces close enough to see single shoots, always with holes

struct Variant {
  scale: vec4f,              // half extent x and z, lowest y, y range, nominal height
  size: vec4f,               // crown radius, reach of the longest branch, foliage tile (1/m), bark tile (1/m)
  low: vec4f,                // albedo of old needles; w = foliage layer
  high: vec4f,               // albedo of fresh needles; w = bark layer
  bark: vec4f,               // albedo of the bark; w = height of the impostor centre
  gains: array<vec4f, 4>,    // brightness correction per mesh level
  frame: array<vec4f, 5>,    // half width and half height of the impostor picture per elevation row
  sprig: vec4f,              // card layer for the closest level, covered share, 1 = kite (0 = triangle), spare
  reach: vec4f,              // factors on the three switch distances, w = 1 when there is a near level
  nearGain: vec4f,           // brightness correction of the near level
  fine: vec4f,               // card layer and covered share of the near level
}

struct Tree {                // 16 bytes, written once by place.wgsl
  xz: u32,                   // 2 x unorm16 inside the 64 m cell
  y: f32,                    // elevation of the foot
  what: u32,                 // height 0.25 m u8, radius 0.1 m u8, variant 4 bits, dead 1 bit, spare 3 bits, seed u8
  look: u32,                 // tint rgb 3 x u8 (0..2), u8 relative height below which neighbours take the light
}

struct Cell {
  ij: u32,                   // column u16, row u16
  first: u32,
  count: u32,
  _pad: u32,
  yMin: f32,                 // elevation range from the lowest foot to the highest top
  yMax: f32,
  _pad1: f32,
  _pad2: f32,
}

struct Instance {            // 32 bytes, written every frame by cull.wgsl
  rel: vec3f,                // foot, camera-relative
  what: u32,                 // variant 4 bits, dead 1 bit, spare 3 bits, seed u8, fade u8, phase u8 (leafPhase * 510)
  size: u32,                 // 2 x f16: horizontal and vertical scale
  bend: u32,                 // 2 x f16: how far the wind moves the top now, metres x and z
  bendOld: u32,              // the same one frame ago
  look: u32,                 // as in Tree
}

/** Trees closer than this get needles and leaves cut out of their triangles, metres. */
const CUT_NEAR = 15.0;
const CUT_FAR = 27.0;


struct View {
  planes: array<vec4f, 5>,         // camera frustum, camera-relative
  cascadePlanes: array<vec4f, 24>, // 6 per cascade
  camCell: vec2i,                  // cell the camera is in; positions are split so that they stay exact
  cellCount: u32,
  chunkCap: u32,
  camLocal: vec3f,                 // camera inside that cell (x, z) and its elevation (y)
  lodScale: f32,                   // 1 with the game's lens at 1117 lines
  lod: vec4f,                      // switch distances for a 25 m tree: 0-1, 1-2, 2-impostor; w = far end
  thin: vec4f,                     // distance where thinning starts, exponent, smallest share, metres from the crown to the near level
  shadowOn: vec4u,                 // per cascade: 0 off, else mesh level + 1
  cascadeTexel: vec4f,
  cascadeEnd: vec4f,
  /**
   * Per cascade: 0 where the map is fine enough to show how a crown shades itself, 1 where the stored cone has to do it. Casters in
   * coarse maps stand back by one crown radius, so that no tree lies in its own shadow twice. Eased over time on the CPU.
   */
  cascadeSoft: vec4f,
  cascadeShare: vec4f,             // share of the trees that throw a shadow into each cascade
  caps: array<vec4u, 5>,           // instances per list
  firsts: array<vec4u, 5>,         // first instance per list
}

fn rotY(p: vec3f, c: f32, s: f32) -> vec3f { return vec3f(p.x * c + p.z * s, p.y, p.z * c - p.x * s); }
fn seedOf(what: u32) -> f32 { return f32((what >> 8u) & 255u) / 255.0; }
fn yawOf(what: u32) -> f32 { return f32(((what >> 8u) & 255u) * 157u % 256u) * 0.0245436926; }
fn tintOf(look: u32) -> vec3f { return vec3f(f32(look & 255u), f32((look >> 8u) & 255u), f32((look >> 16u) & 255u)) / 127.5; }

fn oct(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

/** Mean radiance of randomly turned Lambertian leaves that pass on 30 percent of the scattered light. vl = dot(to viewer, to sun). */
fn leafPhase(vl: f32) -> f32 {
  let c = clamp(vl, -1.0, 1.0);
  let a = acos(c);
  let s = sqrt(1.0 - c * c);
  return 0.2122066 * (0.70 * (s + (PI - a) * c) + 0.30 * (s - a * c));
}
