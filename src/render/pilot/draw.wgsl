#include "shaders/gbuffer.wgsl"
#include "render/pilot/common.wgsl"
#include "shaders/noise.wgsl"

@group(2) @binding(0) var<uniform> root: PilotRoot;
@group(2) @binding(1) var<storage, read> verts: array<PilotVertex>;
@group(2) @binding(2) var<storage, read> pos: array<vec4f>;
@group(2) @binding(3) var<storage, read> prevPos: array<vec4f>;
@group(2) @binding(4) var<storage, read> frames_: array<vec2u>;
@group(2) @binding(5) var colorTex: texture_2d_array<f32>;
@group(2) @binding(6) var nraTex: texture_2d_array<f32>;
@group(2) @binding(7) var images: sampler;

struct V2F {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) normal: vec3f,
  @location(2) tangent: vec3f,
  @location(3) rel: vec3f,
  @location(4) prevRel: vec3f,
  @location(5) thin: f32,
  @location(6) @interpolate(flat, either) look: u32,
  @location(7) @interpolate(flat, either) squares: vec2f,   // y: 1 dissolves close to the lens
}

/**
 * Helmet view only: what sits beside or behind the lens moves towards the rim of the picture, like the edge of an ultra-wide
 * action camera. Straight ahead nothing changes, so hands and forearms enter the frame while the back stays out of it.
 */
fn wideLens(p: vec3f, right: vec3f, up: vec3f, fwd: vec3f) -> vec3f {
  let c = vec3f(dot(p, right), dot(p, up), dot(p, fwd));
  let s = length(c.xy);
  let d = length(c);
  let a = atan2(s, c.z);
  let over = 0.13 * log(1.0 + exp((a - 0.50) / 0.13));
  // A hand reaching out sideways (97 degrees off axis) lands at 84 percent of the half width, whatever the window's shape.
  let b = a - root.cloth.y * clamp((1.70 - atan(0.90 * frame.tanHalfFov.x)) / 1.20, 0.5, 0.86) * over;
  let k = d * sin(b) / max(s, 1e-5);
  return right * (c.x * k) + up * (c.y * k) + fwd * (d * cos(b));
}

@vertex fn vs(@builtin(vertex_index) i: u32) -> V2F {
  let v = verts[i];
  let f = frames_[i];
  let R = root.now;
  var o: V2F;
  o.rel = vec4f(pos[i].xyz, 1.0) * R;
  o.prevRel = vec4f(prevPos[i].xyz, 1.0) * root.prev;
  if (root.cloth.y > 0.0) {
    o.rel = wideLens(o.rel, frame.camRight, frame.camUp, frame.camFwd);
    o.prevRel = wideLens(o.prevRel, root.prevRight.xyz, root.prevUp.xyz, root.prevFwd.xyz);
  }
  o.clip = frame.viewProj * vec4f(curve(o.rel), 1.0);
  o.normal = vec4f(pilotOct(unpack2x16snorm(f.x)), 0.0) * R;
  o.tangent = vec4f(pilotOct(unpack2x16snorm(f.y)), 0.0) * R;
  o.uv = vec2f(v.u, v.v);
  o.thin = unpack4x8unorm(v.look).z;
  o.look = v.look >> 24u;
  o.squares = root.cloth.xz;
  return o;
}

/** Ripstop nylon: a fine grid of thicker threads. Returns the tangent-space slope and fades before it can alias. */
fn ripstop(uv: vec2f, dx: vec2f, dy: vec2f, squares: f32) -> vec3f {
  let cells = uv * squares;
  let foot = max(length(dx), length(dy)) * squares;
  let k = saturate1(1.15 - foot * 2.2);
  if (k <= 0.0) { return vec3f(0.0); }
  let d = fract(cells + 0.5) - 0.5;
  let g = exp(-d * d * 260.0);
  let th = sin(cells * 6.2831853 * 11.0) * saturate1(1.0 - foot * 18.0) * 0.05;
  return vec3f((d * g * 5.2 + th) * k, max(g.x, g.y) * k);
}

@fragment fn fs(i: V2F, @builtin(front_facing) front: bool) -> GBuffer {
  let layer = (i.look >> 5u) & 3u;
  let c = textureSampleBias(colorTex, images, i.uv, layer, frame.mipBias);
  let m = textureSampleBias(nraTex, images, i.uv, layer, frame.mipBias);
  let shade = i.look & 15u;
  let w = select(1.0, -1.0, (i.look & 16u) != 0u);
  var t = vec3f(m.rg * 2.0 - 1.0, 0.0);
  var rough = m.b;
  let dx = dpdx(i.uv);
  let dy = dpdy(i.uv);
  if (shade == SHADE_CLOTH && layer == 0u) {
    let r = ripstop(i.uv, dx, dy, i.squares.x);
    t = vec3f(t.xy + r.xy * 0.20, 0.0);
    rough -= r.z * 0.05;
  }
  t.z = sqrt(max(1.0 - dot(t.xy, t.xy), 0.02));
  let N = i.normal;
  let T = i.tangent;
  var n = normalize(T * t.x + cross(N, T) * w * t.y + N * t.z);
  if (!front) { n = -n; }
  var s = defaultSurface();
  s.albedo = c.rgb;
  s.normal = n;
  s.roughness = rough;
  s.occlusion = m.a;
  s.shade = shade;
  s.translucency = i.thin;
  s.custom = select(0.5, c.a, shade == SHADE_CLOTH);
  // Hard gear uses the lacquer model: diffuse, highlight and mirror image, and the weather leaves no snow or water on it.
  if (shade == SHADE_DEFAULT) { s.shade = SHADE_GLASS; }
  if (i.squares.y > 0.5 && smoothstep(1.5, 3.2, length(i.rel)) <= ign(i.clip.xy, frame.index)) { discard; }
  s.velocity = motionVector(i.rel, i.prevRel);
  return packGBuffer(s);
}
