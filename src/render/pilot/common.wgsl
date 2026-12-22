// Data shared by the pilot's compute and draw shaders.

/** One vertex in the bind pose (neutral flight, root frame). */
struct PilotVertex {
  x: f32, y: f32, z: f32,
  look: u32,      // unorm8: flutter amplitude, phase, thinness; top byte: shading model | bitangent sign << 4 | texture layer << 5
  joints: u32,    // 4 x u8
  weights: u32,   // 4 x unorm8
  normal: u32,    // octahedral snorm16
  tangent: u32,
  u: f32, v: f32,
}

struct PilotRoot {
  now: mat3x4f,    // rows: root frame to camera-relative world
  prev: mat3x4f,   // last frame, relative to last frame's camera
  cloth: vec4f,    // x: ripstop squares per unit of uv on texture layer 0, y: 0..1 strength of the helmet view's wide lens, z: 1 dissolves close to the lens
  prevRight: vec4f, prevUp: vec4f, prevFwd: vec4f,   // last frame's camera axes
}

fn pilotOct(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}
fn pilotOctPack(n: vec3f) -> u32 {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  let s = select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  return pack2x16snorm(select((1.0 - abs(p.yx)) * s, p, n.z >= 0.0));
}
