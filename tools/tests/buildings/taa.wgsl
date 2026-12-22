@group(1) @binding(0) var cur: texture_2d<f32>;
@group(1) @binding(1) var old: texture_2d<f32>;
@group(1) @binding(2) var vel: texture_2d<f32>;
@group(1) @binding(3) var dep: texture_depth_2d;
@group(1) @binding(4) var outT: texture_storage_2d<rgba16float, write>;
fn tm(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b)) * 0.1); }
fn itm(c: vec3f) -> vec3f { return c / max(1.0 - max(c.r, max(c.g, c.b)) * 0.1, 1e-3); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(frame.renderSize);
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  var m1 = vec3f(0.0); var m2 = vec3f(0.0); var c = vec3f(0.0); var w = 0.0; var best = -1.0; var bp = p;
  let j = frame.jitter * 0.5 * frame.renderSize * vec2f(1.0, -1.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = clamp(p + vec2i(x, y), vec2i(0), size - 1);
    let s = tm(textureLoad(cur, q, 0).rgb);
    let d = vec2f(f32(x), f32(y)) - j;
    let k = exp(-2.2 * dot(d, d));
    c += s * k; w += k; m1 += s; m2 += s * s;
    let z = textureLoad(dep, q, 0);
    if (z > best) { best = z; bp = q; }
  } }
  c /= w; m1 /= 9.0; let sd = sqrt(max(m2 / 9.0 - m1 * m1, vec3f(0.0)));
  let v = textureLoad(vel, bp, 0).rg;
  let uv = (vec2f(p) + 0.5) * frame.invRenderSize - v;
  if (frame.cut < 0.5 && all(uv > vec2f(0.0)) && all(uv < vec2f(1.0))) {
    // 5-tap Catmull-Rom history
    let sp = uv * frame.renderSize; let tc = floor(sp - 0.5) + 0.5; let f = sp - tc;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2; let t0 = (tc - 1.0) * frame.invRenderSize; let t3 = (tc + 2.0) * frame.invRenderSize; let t12 = (tc + w2 / w12) * frame.invRenderSize;
    var h = textureSampleLevel(old, sLinearClamp, vec2f(t12.x, t0.y), 0.0) * w12.x * w0.y + textureSampleLevel(old, sLinearClamp, vec2f(t0.x, t12.y), 0.0) * w0.x * w12.y
      + textureSampleLevel(old, sLinearClamp, t12, 0.0) * w12.x * w12.y + textureSampleLevel(old, sLinearClamp, vec2f(t3.x, t12.y), 0.0) * w3.x * w12.y + textureSampleLevel(old, sLinearClamp, vec2f(t12.x, t3.y), 0.0) * w12.x * w3.y;
    let hw = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    h /= hw;
    let moving = length(v * frame.renderSize);
    let g = mix(1.75, 1.0, clamp(moving * 0.5, 0.0, 1.0));
    let hc = clamp(tm(max(h.rgb, vec3f(0.0))), m1 - sd * g, m1 + sd * g);
    c = mix(hc, c, 0.07);
  }
  textureStore(outT, id.xy, vec4f(itm(c), 1.0));
}
