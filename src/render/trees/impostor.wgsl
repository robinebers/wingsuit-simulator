// Trees too far away for meshes: one quad each with a picture from the nearest of 8 x 5 directions, lit anew.
#include "render/trees/crown.wgsl"

@group(2) @binding(0) var<uniform> U: View;
@group(2) @binding(1) var<storage, read> variants: array<Variant, VARIANTS>;
@group(2) @binding(3) var<storage, read> instances: array<Instance>;
@group(2) @binding(5) var colorTex: texture_2d_array<f32>;   // albedo, coverage
@group(2) @binding(6) var lightTex: texture_2d_array<f32>;   // open direction (octahedral), open share
@group(2) @binding(8) var pictures: sampler;

const COLS = 8.0;
const ROWS = 5.0;
const ELEV = array<f32, 5>(-0.488692, 0.0, 0.418879, 0.837758, 1.361357);

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,                         // inside the frame, 0..1
  @location(1) @interpolate(flat) cell: vec4f,    // column, next column share, row, next row share
  @location(2) @interpolate(flat) look: vec4u,    // what, look, yaw as f32 bits, mip as f32 bits
  @location(3) @interpolate(flat) sun: vec3f,     // sun direction in tree space
  @location(4) height: f32,
  @location(5) cur: vec3f,
  @location(6) old: vec3f,
}

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let i = instances[ii];
  let v = i.what & 15u;
  let shape = variants[v];
  let size = unpack2x16float(i.size);
  let centre = i.rel + vec3f(0.0, shape.bark.w * size.y, 0.0);
  let dist = length(centre);
  let f = -centre / dist;
  let flat_ = max(length(f.xz), 1e-4);
  let az = atan2(f.x, f.z);
  let el = asin(clamp(f.y, -1.0, 1.0));
  let yaw = yawOf(i.what);

  // Which pictures: two columns and two rows, the fragment shader mixes them with noise.
  let turn = fract((az - yaw) / 6.2831853 + 2.0) * COLS;
  let col = floor(turn);
  let bc = smoothstep(0.30, 0.70, turn - col);
  var row = 0.0;
  for (var k = 1; k < 4; k++) { if (el > ELEV[k]) { row = f32(k); } }
  let e0 = ELEV[u32(row)];
  let er = saturate1((el - e0) / (ELEV[u32(row) + 1u] - e0));
  let br = smoothstep(0.25, 0.75, er);

  let right = vec3f(f.z, 0.0, -f.x) / flat_;
  let up = cross(f, right);
  let half_ = mix(shape.frame[u32(row)].xy, shape.frame[u32(row) + 1u].xy, er);
  let hx = half_.x * size.x;
  let hy = half_.y * length(vec2f(size.y * flat_, size.x * f.y));
  let q = vec2f(f32(vi & 1u), f32(vi >> 1u));      // strip: 00 10 01 11
  let s = q * 2.0 - 1.0;
  var p = centre + right * (s.x * hx) + up * (s.y * hy);
  let t = clamp((p.y - i.rel.y) / (shape.scale.w * size.y), 0.0, 1.1);
  let base = p;
  let bend = unpack2x16float(i.bend) * (t * t);
  p += vec3f(bend.x, 0.0, bend.y);
  let bendOld = unpack2x16float(i.bendOld) * (t * t);

  var o: VOut;
  let at = vec4f(curve(p), 1.0);
  o.pos = frame.viewProj * at;
  o.cur = (frame.viewProjNoJitter * at).xyw;
  o.old = (frame.prevViewProj * vec4f(curve(base + vec3f(bendOld.x, 0.0, bendOld.y) + frame.camDelta), 1.0)).xyw;
  o.uv = vec2f(q.x, 1.0 - q.y);
  o.cell = vec4f(col, bc, row, br);
  let mip = clamp(log2(192.0 * dist * frame.pixelAngle / (2.0 * hy)) + 0.35 * frame.mipBias - 0.25, 0.0, 4.0);
  o.look = vec4u(i.what, i.look, bitcast<u32>(yaw), bitcast<u32>(mip));
  let l = frame.sunDir;
  o.sun = rotY(l, cos(yaw), -sin(yaw));
  o.height = (p.y - i.rel.y) / (shape.scale.w * size.y);
  return o;
}

@fragment fn fs(in: VOut) -> GBuffer {
  // Which of the four nearest pictures a texel shows is decided by noise that sticks to the tree, not to the frame: while the
  // direction changes every texel switches exactly once, and nothing alternates between frames.
  let seed = f32((in.look.x >> 8u) & 255u);
  let texel = floor(in.uv * vec2f(96.0, 192.0) * exp2(-round(bitcast<f32>(in.look.w))));
  let n0 = ign(texel + vec2f(seed * 3.0, seed), 0u);
  let n1 = ign(texel.yx + vec2f(17.0 + seed, 31.0 + seed * 5.0), 0u);
  let fade = (in.look.x >> 16u) & 255u;
  if (fade != 127u && dithered(in.pos.xy, fade)) { discard; return GBuffer(); }
  let col = (in.cell.x + select(0.0, 1.0, n0 < in.cell.y)) % COLS;
  let row = in.cell.z + select(0.0, 1.0, n1 < in.cell.w);
  let uv = (vec2f(col, row) + clamp(in.uv, vec2f(0.004, 0.002), vec2f(0.996, 0.998))) / vec2f(COLS, ROWS);
  let v = in.look.x & 15u;
  let mip = bitcast<f32>(in.look.w);
  let a = textureSampleLevel(colorTex, pictures, uv, v, mip);
  if (a.a < 0.5) { discard; return GBuffer(); }
  let b = textureSampleLevel(lightTex, pictures, uv, v, mip);
  let local = oct(b.xy * 2.0 - 1.0);
  let yaw = bitcast<f32>(in.look.z);
  let open = rotY(local, cos(yaw), sin(yaw));
  let nl = dot(local, in.sun);
  let phase = f32(in.look.x >> 24u) / 510.0;
  let own = crownSun(nl, b.z, phase);
  let stand = standLight(in.height, f32(in.look.y >> 24u) / 255.0 * 1.2);
  let dist = in.cur.z;
  let far = smoothstep(0.75, 1.0, dist / max(U.cascadeEnd.w, 1.0));
  let direct = phase * own * mix(1.0, stand.y, far);
  let sky = crownSky(b.z) * stand.x;
  var albedo = a.rgb * tintOf(in.look.y);
  if ((in.look.x & 16u) != 0u) { albedo = vec3f(0.125, 0.095, 0.072) * (dot(a.rgb, vec3f(0.3, 0.6, 0.1)) / 0.09); }
  return packCrown(albedo, open, direct, sky, velocityOf(in.cur, in.old));
}
