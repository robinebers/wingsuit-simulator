/** Hemi-octahedral code of a unit vector with y > 0, both parts in -1..1, and back. */
fn hemiEncode(n: vec3f) -> vec2f {
  let p = n.xz / (abs(n.x) + abs(n.y) + abs(n.z));
  return vec2f(p.x + p.y, p.x - p.y);
}
fn hemiDecode(e: vec2f) -> vec3f {
  let t = vec2f(e.x + e.y, e.x - e.y) * 0.5;
  return normalize(vec3f(t.x, 1.0 - abs(t.x) - abs(t.y), t.y));
}
