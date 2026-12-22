// Self-contained: does not include the game's light or sky code, which other people change while we test.
struct Light { cascadeViewProj: array<mat4x4f, 4>, cascadeSplit: vec4f, cascadeTexel: vec4f }
@group(1) @binding(0) var<uniform> light: Light;
@group(1) @binding(1) var shadowCascades: texture_depth_2d_array;
fn sunLight(a: vec3f) -> vec3f { return frame.sunIlluminance * vec3f(0.80, 0.72, 0.60) * smoothstep(-0.02, 0.1, frame.sunDir.y); }
fn skyRadiance(dir: vec3f) -> vec3f {
  let h = max(dir.y, 0.0);
  let glow = pow(max(dot(dir, frame.sunDir), 0.0), 12.0) * vec3f(5.0, 4.4, 3.4);
  return mix(vec3f(5.2, 6.3, 7.6), vec3f(0.9, 2.0, 4.6), pow(h, 0.45)) + glow;
}
fn ambientLight(a: vec3f, n: vec3f) -> vec3f { return mix(vec3f(3.5, 4.0, 3.0), vec3f(9.0, 13.0, 19.0), n.y * 0.5 + 0.5); }
fn haze(c: vec3f, rel: vec3f) -> vec3f {
  let d = length(rel); let t = exp(-d * vec3f(0.9, 1.3, 2.2) * 1.6e-5);
  return c * t + skyRadiance(normalize(vec3f(rel.x, max(rel.y, 0.0) + d * 0.02, rel.z))) * (1.0 - t);
}

@group(2) @binding(0) var gAlbedo: texture_2d<f32>;
@group(2) @binding(1) var gNormal: texture_2d<f32>;
@group(2) @binding(2) var gMaterial: texture_2d<f32>;
@group(2) @binding(3) var gDepth: texture_depth_2d;
@group(2) @binding(4) var hdrOut: texture_storage_2d<rgba16float, write>;

fn shadowAt(rel: vec3f, n: vec3f, vz: f32, px: vec2f) -> f32 {
  var c = 0u;
  while (c < 4u && vz > light.cascadeSplit[c]) { c++; }
  if (c == 4u) { return 1.0; }
  let texel = light.cascadeTexel[c];
  let p = rel + n * texel * 1.2 + frame.sunDir * texel * 1.5;
  let q = light.cascadeViewProj[c] * vec4f(p, 1.0);
  let uv = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
  let a = 6.2831853 * fract(52.9829189 * fract(dot(px + 5.588238 * f32(frame.index % 64u), vec2f(0.06711056, 0.00583715))));
  var s = 0.0;
  for (var i = 0; i < 5; i++) {
    let r = sqrt((f32(i) + 0.5) / 5.0) * max(1.3, 0.006 / texel); let t = a + f32(i) * 2.399963;
    s += textureSampleCompareLevel(shadowCascades, sShadow, uv + vec2f(cos(t), sin(t)) * r / 2048.0, c, q.z);
  }
  return s / 5.0;
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= vec2u(frame.renderSize))) { return; }
  let depth = textureLoad(gDepth, id.xy, 0);
  let uv = (vec2f(id.xy) + 0.5) * frame.invRenderSize;
  if (depth == 0.0) { textureStore(hdrOut, id.xy, vec4f(skyRadiance(rayDir(uv)), 1.0)); return; }
  let rel = relFromDepth(uv, depth);
  let world = rel + frame.camPos;
  let a = textureLoad(gAlbedo, id.xy, 0);
  let m = textureLoad(gMaterial, id.xy, 0);
  let n = octDecode(textureLoad(gNormal, id.xy, 0).rg);
  let id2 = shadeId(m);
  let v = normalize(-rel);
  let l = frame.sunDir;
  let nl = max(dot(n, l), 0.0);
  let h = normalize(v + l);
  let vis = shadowAt(rel, select(n, l, id2 == SHADE_FOLIAGE), linearDepth(depth), vec2f(id.xy));
  let sun = sunLight(world) * vis;
  let f0 = vec3f(0.08 * m.a);
  var c = a.rgb * sun * nl * diffuseBurley(max(dot(n, v), 1e-3), nl, max(dot(v, h), 0.0), m.r);
  c += sun * specularGGX(n, v, l, m.r, f0);
  // mirror of the sky and of a dim valley, enough to judge panes and wet metal
  let rd = reflect(-v, n); let fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(n, v), 0.0), 5.0);
  let env = mix(vec3f(0.55, 0.8, 0.6), skyRadiance(rd), smoothstep(-0.02, 0.35, rd.y + 0.12 * m.r));
  c += env * mix(fr, vec3f(0.0), m.r) * a.a * select(1.0, 1.6, id2 == SHADE_GLASS);
  if (id2 == SHADE_METAL) { c = a.rgb * (env + sun * specularGGX(n, v, l, m.r, vec3f(1.0))); }
  if (id2 == SHADE_FOLIAGE) {
    let through = max(dot(-n, l), 0.0) * 0.75 + 0.25 * pow(max(dot(-v, l), 0.0), 4.0);
    c += a.rgb * vec3f(1.05, 1.15, 0.55) * sun * through * m.b / BRDF_PI;
  }
  if (id2 == SHADE_SNOW) { c += a.rgb * sun * vec3f(0.9, 1.0, 1.1) * (0.12 * m.b * max(dot(n, l) + 0.6, 0.0)) / BRDF_PI; }
  c += a.rgb * ambientLight(world, n) / BRDF_PI * a.a;
  textureStore(hdrOut, id.xy, vec4f(haze(c, rel), 1.0));
}
