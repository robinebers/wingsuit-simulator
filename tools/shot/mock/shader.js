// Height field ray marcher of the tool test page: survey surface heights with the aerial photo draped over them.
// Good enough to judge where a camera stands, what it sees and which colours are really there.
export const SHADER = /* wgsl */ `
struct Level { x0: f32, z0: f32, extent: f32, cell: f32 };
struct U {
  pos: vec3f, tanHalf: f32,
  right: vec3f, aspect: f32,
  up: vec3f, frame: f32,
  fwd: vec3f, noise: f32,
  sun: vec3f, load: f32,
  lv: array<Level, 2>,
  hmin: f32, hrange: f32, debug: f32, photo: f32,
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var h0: texture_2d<f32>;
@group(0) @binding(3) var h1: texture_2d<f32>;
@group(0) @binding(4) var c0: texture_2d<f32>;
@group(0) @binding(5) var c1: texture_2d<f32>;
@group(0) @binding(6) var src: texture_2d<f32>;

struct V { @builtin(position) p: vec4f, @location(0) ndc: vec2f, @location(1) @interpolate(flat) layer: u32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) layer: u32) -> V {
  let c = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  return V(vec4f(c, 0.0, 1.0), c, layer);
}

fn uvOf(l: u32, p: vec2f) -> vec2f { return (p - vec2f(u.lv[l].x0, u.lv[l].z0)) / u.lv[l].extent; }
fn within(t: vec2f, m: f32) -> bool { return all(t > vec2f(m)) && all(t < vec2f(1.0 - m)); }
// r16unorm is not filterable, not even with texture-formats-tier1.
fn bilinear(t: texture_2d<f32>, uv: vec2f) -> f32 {
  let n = vec2i(textureDimensions(t)); let q = uv * vec2f(n) - 0.5; let i = vec2i(floor(q)); let f = q - floor(q); let m = n - 1;
  let a = textureLoad(t, clamp(i, vec2i(0), m), 0).r; let b = textureLoad(t, clamp(i + vec2i(1, 0), vec2i(0), m), 0).r;
  let c = textureLoad(t, clamp(i + vec2i(0, 1), vec2i(0), m), 0).r; let d = textureLoad(t, clamp(i + vec2i(1, 1), vec2i(0), m), 0).r;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
fn height(p: vec2f) -> f32 {
  let a = uvOf(0u, p);
  if (within(a, 0.0005)) { return u.hmin + u.hrange * bilinear(h0, a); }
  return u.hmin + u.hrange * bilinear(h1, uvOf(1u, p));
}
fn photo(p: vec2f) -> vec3f {
  let a = uvOf(0u, p);
  if (within(a, 0.0005)) { return textureSampleLevel(c0, smp, a, 0.0).rgb; }
  return textureSampleLevel(c1, smp, uvOf(1u, p), 0.0).rgb;
}
fn hash(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(12.9898, 78.233))) * 43758.5453); }

fn sky(d: vec3f) -> vec3f {
  let h = max(d.y, 0.0);
  var c = mix(vec3f(0.62, 0.74, 0.9), vec3f(0.13, 0.28, 0.62), pow(h, 0.5));
  let s = max(dot(d, u.sun), 0.0);
  c += vec3f(1.0, 0.85, 0.6) * (pow(s, 400.0) * 2.0 + pow(s, 12.0) * 0.25) + select(0.0, 60.0, s > 0.99996);
  return c;
}

@fragment fn fs_scene(v: V) -> @location(0) vec4f {
  // More than one layer only for ?load=n. The alpha must not be a constant, or the driver drops the hidden layers.
  return vec4f(scene(v), select(0.5, 1.0, v.layer == 0u));
}

fn scene(v: V) -> vec3f {
  let d = normalize(u.fwd + u.right * v.ndc.x * u.tanHalf * u.aspect + u.up * v.ndc.y * u.tanHalf);
  var t = 0.05; var prev = 0.0; var hit = false;
  for (var i = 0; i < 900; i++) {
    let p = u.pos + d * t;
    if (!within(uvOf(1u, p.xz), 0.0) || (p.y > 4300.0 && d.y > 0.0)) { break; }
    let g = p.y - height(p.xz);
    if (g < 0.0) { hit = true; break; }
    prev = t;
    t += max(g * 0.3, 0.03 + 0.0005 * t);
  }
  if (!hit) { return sky(d); }
  for (var i = 0; i < 12; i++) { let m = 0.5 * (prev + t); let p = u.pos + d * m; if (p.y < height(p.xz)) { t = m; } else { prev = m; } }
  let p = u.pos + d * t;
  let e = max(1.0, t * 0.001);
  let n = normalize(vec3f(height(p.xz - vec2f(e, 0.0)) - height(p.xz + vec2f(e, 0.0)), 2.0 * e, height(p.xz - vec2f(0.0, e)) - height(p.xz + vec2f(0.0, e))));
  if (u.debug > 0.5) { return n * 0.5 + 0.5; }

  var sh = 1.0; var s = 6.0;
  for (var i = 0; i < 70; i++) { let q = p + n * 1.5 + u.sun * s; if (q.y > 4300.0) { break; } sh = min(sh, 10.0 * (q.y - height(q.xz)) / s); if (sh < 0.0) { break; } s *= 1.11; }
  let direct = max(dot(n, u.sun), 0.0) * clamp(sh, 0.0, 1.0);
  var c: vec3f;
  if (u.photo > 0.5) {
    c = photo(p.xz) * 1.5 * (vec3f(0.30, 0.36, 0.46) * (0.6 + 0.4 * n.y) + direct * vec3f(1.15, 1.08, 0.98));
  } else {
    var a = mix(vec3f(0.30, 0.28, 0.25), vec3f(0.09, 0.12, 0.04), smoothstep(0.62, 0.8, n.y));
    a = mix(a, vec3f(0.82, 0.85, 0.9), smoothstep(2500.0, 2900.0, p.y) * smoothstep(0.45, 0.65, n.y));
    c = a * (direct * vec3f(3.2, 3.0, 2.7) + vec3f(0.35, 0.45, 0.65) * (0.5 + 0.5 * n.y));
  }
  return mix(c, vec3f(0.55, 0.68, 0.86), 1.0 - exp(-t / 26000.0));
}

@fragment fn fs_post(v: V) -> @location(0) vec4f {
  var c = textureLoad(src, vec2i(v.p.xy), 0).rgb * 0.8;
  c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
  c = pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  // Noise on the left half only: the flicker report must point exactly there.
  if (v.ndc.x < 0.0) { c += (hash(v.p.xy + u.frame * 7.13) - 0.5) * u.noise; }
  return vec4f(c, 1.0);
}

@fragment fn fs_blit(v: V) -> @location(0) vec4f { return textureLoad(src, vec2i(v.p.xy), 0); }
// A strip of 2.5 times SDR white on top, for the HDR statistics.
@fragment fn fs_blit_hdr(v: V) -> @location(0) vec4f { return select(textureLoad(src, vec2i(v.p.xy), 0), vec4f(2.5, 2.5, 2.5, 1.0), v.ndc.y > 0.8); }
`;
