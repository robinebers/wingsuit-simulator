/** The terrain shadow maps store elevations from 0 to 5000 m, 8 cm per step. Their format can only be loaded: this is a linear filter. */
const SHADOW_EDGE_TOP = 5000.0;
fn shadowEdges(t: texture_2d<f32>, uv: vec2f) -> vec2f {
  let last = vec2i(textureDimensions(t)) - 1;
  let st = uv * vec2f(last + 1) - 0.5;
  let a = vec2i(floor(st));
  let f = fract(st);
  let p = clamp(a, vec2i(0), last);
  let q = clamp(a + 1, vec2i(0), last);
  return SHADOW_EDGE_TOP * mix(mix(textureLoad(t, p, 0).rg, textureLoad(t, vec2i(q.x, p.y), 0).rg, f.x),
                               mix(textureLoad(t, vec2i(p.x, q.y), 0).rg, textureLoad(t, q, 0).rg, f.x), f.y);
}
