// One growing thing, 32 bytes, written by the compute passes and read by the vertex shaders, and how it bends.
struct Inst {
  rel: vec3f,   // root
  tip: u32,     // 2 x f16: horizontal offset of the tip in units of the length, this frame
  old: u32,     // the same last frame
  shape: u32,   // 10 bits angle, 11 bits length in mm, 11 bits blade width in 0.2 mm (plants: metres of 1.0 in the mesh, in mm)
  color: u32,   // rgb sqrt(albedo), a translucency
  misc: u32,    // 2 x 8 bits ground normal xz, 8 bits flatness (0 single leaves .. 1 plain ground look), 4 bits kind (0 blade, 1 stalk), 4 bits random
}

fn packShape(angle: f32, len: f32, wide: u32) -> u32 {
  return (u32(fract(angle * 0.15915494 + 0.5) * 1023.0)) | (u32(clamp(len * 1000.0, 0.0, 2047.0)) << 10u) | (min(wide, 2047u) << 21u);
}
fn lengthOf(shape: u32) -> f32 { return f32((shape >> 10u) & 2047u) * 0.001; }

/** Adds wind and trampling to the way something leans. Same formula for this and the last frame. */
fn pressed(tip: vec2f, press: vec2f, r: f32) -> vec2f {
  let s = length(press);
  var v = tip;
  if (s > 0.01) { v = mix(tip, press / s * (0.9 + 0.09 * r), smoothstep(0.05, 0.8, s)); }
  let l = length(v);
  return v * (min(l, 0.985) / max(l, 1e-4));
}

struct Curve { at: vec3f, tangent: vec3f }

/** Point t of a blade of length `len` whose tip leans by `tip` (in units of the length). Its length stays the same. */
fn curveAt(t: f32, len: f32, tip: vec2f) -> Curve {
  let r2 = min(dot(tip, tip), 0.97);
  let h = len * sqrt(1.0 - 0.8 * r2);
  let droop = 0.55 * smoothstep(0.35, 1.0, sqrt(r2));
  let lie = tip * len;
  let b = 0.22; // a little lean from the root, the rest bends
  return Curve(vec3f(lie.x * mix(t * t, t, b), h * t * (1.0 + droop - droop * t), lie.y * mix(t * t, t, b)),
    vec3f(lie.x * mix(2.0 * t, 1.0, b), h * (1.0 + droop - 2.0 * droop * t), lie.y * mix(2.0 * t, 1.0, b)));
}

fn sideOf(shape: u32) -> vec3f { let a = (f32(shape & 1023u) / 1023.0 - 0.5) * 6.2831853; return vec3f(cos(a), 0.0, sin(a)); }
