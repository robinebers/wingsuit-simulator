// Instanced detail: oriented boxes and cylinders, generated from the vertex index.

struct BoxIn {
  @location(0) pos: vec3f,      // centre in the cell
  @location(1) half: vec4u,     // half size in 2 mm, w = material | cylinder << 8
  @location(2) quat: vec4f,
  @location(3) ids: vec2u,      // building, cell
}
struct Corner { p: vec3f, n: vec3f }

fn turn(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

fn cubeCorner(vi: u32) -> Corner {
  let side = vi / 6u; let c = vi % 6u; let axis = side >> 1u;
  let s = select(1.0, -1.0, (side & 1u) == 1u);
  let a = select(-1.0, 1.0, c == 1u || c == 2u || c == 4u) * s;
  let b = select(-1.0, 1.0, c == 2u || c == 4u || c == 5u);
  if (axis == 0u) { return Corner(vec3f(s, a, b), vec3f(s, 0.0, 0.0)); }
  if (axis == 1u) { return Corner(vec3f(b, s, a), vec3f(0.0, s, 0.0)); }
  return Corner(vec3f(a, b, s), vec3f(0.0, 0.0, s));
}

const SIDES = 10u;                       // 60 side vertices, then two caps of 24
const CYL_VERTICES = 108u;
fn cylinderCorner(vi: u32) -> Corner {
  if (vi < SIDES * 6u) {
    let k = vi / 6u; let c = vi % 6u;
    let far = c == 1u || c == 2u || c == 4u; let top = c == 2u || c == 4u || c == 5u;
    let a = -f32(k + select(0u, 1u, far)) * 6.2831853 / f32(SIDES);
    let d = vec2f(cos(a), sin(a));
    return Corner(vec3f(d.x, select(-1.0, 1.0, top), d.y), vec3f(d.x, 0.0, d.y));
  }
  let j = vi - SIDES * 6u; let t = j / 3u; let c = j % 3u; let up = t < 8u; let i = t % 8u;
  var k = 0u;
  if (c == 1u) { k = i + 1u; } else if (c == 2u) { k = i + 2u; }
  let a = f32(k) * 6.2831853 / f32(SIDES) * select(1.0, -1.0, up);
  return Corner(vec3f(cos(a), select(-1.0, 1.0, up), sin(a)), vec3f(0.0, select(-1.0, 1.0, up), 0.0));
}
