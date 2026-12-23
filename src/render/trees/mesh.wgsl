// Mesh levels of detail. One draw per level for all shapes: every shape has the same number of triangles, the vertex shader
// fetches its corner itself. Defines: FIRST, COUNT (vertices per shape), LEVEL, HOLES (fading and cut-out needles), SHADOW,
// CARDS (this level shows whole twigs instead of a tiling texture), NEAR (the finest level, spruces only).
#include "render/trees/crown.wgsl"
#if SHADOW
#include "shaders/shadowpass.wgsl"
#endif

@group(2) @binding(0) var<uniform> U: View;
@group(2) @binding(1) var<storage, read> variants: array<Variant, VARIANTS>;
@group(2) @binding(2) var<storage, read> verts: array<vec4u>;
@group(2) @binding(3) var<storage, read> instances: array<Instance>;
#if !SHADOW
@group(2) @binding(4) var detailTex: texture_2d_array<f32>;
@group(2) @binding(7) var tiles: sampler;
#endif

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) open: vec3f,
  @location(2) uv: vec2f,
  @location(3) light: vec4f,                      // open share, colour ramp, sky share, relative height
  @location(4) @interpolate(flat) info: vec3u,    // instance what, look, kind
  @location(5) cur: vec3f,
  @location(6) old: vec3f,
#if CARDS
  @location(7) @interpolate(flat) cut: f32,
#endif
}

/** Wind at one moment. p is the corner in tree space (scaled, turned), t its relative height. */
fn swayed(p: vec3f, t: f32, bend: vec2f, flex: f32, phase: f32, time: f32) -> vec3f {
  let s = length(bend);
  let along = bend * t * t;
  let a = time * (5.2 + 3.1 * phase) + phase * 44.0;
  let bob = flex * (0.035 + 0.30 * min(s, 1.6)) * step(0.001, s);
  let q = p + vec3f(along.x, -dot(along, along) * 0.5 / max(p.y, 2.0), along.y);
  return q + vec3f(bend.x * 0.10 * flex + 0.35 * bob * sin(a * 0.77 + 1.0), bob * sin(a), bend.y * 0.10 * flex + 0.35 * bob * cos(a * 0.71));
}

fn corner(at: u32, shape: Variant) -> vec3f {
  let c = verts[at].xy;
  let xz = unpack2x16snorm(c.x) * shape.scale.x;
  return vec3f(xz.x, f32(c.y & 0xffffu) / 65535.0 * shape.scale.z + shape.scale.y, xz.y);
}

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let i = instances[ii];
  let v = i.what & 15u;
  let shape = variants[v];
  let c = verts[@{FIRST}u + v * @{COUNT}u + vi];
  let xz = unpack2x16snorm(c.x) * shape.scale.x;
  let size = unpack2x16float(i.size);
  var p = vec3f(xz.x, f32(c.y & 0xffffu) / 65535.0 * shape.scale.z + shape.scale.y, xz.y);
  let kind = (c.w >> 16u) & 3u;
#if !SHADOW
  var card = vec2f(0.0);
  var cut = 0.0;
#if CARDS
  // Which corner of its card this is, and how much of the card is cut away. Cut cards grow to cover as much as before.
  let twig = kind == 0u && (@{LEVEL}u != 1u || v >= 9u);   // shrubs have no level 0
  if (twig) {
    let kite = shape.sprig.z > 0.5;
    let k = select(vi % 3u, vi % 6u, kite);
    if (kite) {
      card = array<vec2f, 6>(vec2f(0.5, 0.0), vec2f(1.0, 0.5), vec2f(0.5, 1.0), vec2f(0.5, 0.0), vec2f(0.5, 1.0), vec2f(0.0, 0.5))[k];
    } else {
      card = vec2f(f32(k) * select(1.0, 0.25, k == 2u), select(0.0, 1.0, k == 2u));
    }
#if NEAR
    cut = 1.0;
#endif
#if HOLES
#if !NEAR
    cut = 1.0 - smoothstep(CUT_NEAR, CUT_FAR, length(i.rel + vec3f(0.0, clamp(-i.rel.y, 0.0, shape.scale.w * size.y), 0.0)) - shape.size.y * size.x);
#endif
    if (cut > 0.0) {
      let first = @{FIRST}u + v * @{COUNT}u + vi - k;
      if (kite) {
        let m = (corner(first, shape) + corner(first + 2u, shape)) * 0.5;
        p = m + (p - m) * mix(1.0, 1.0 / sqrt(@{COVER}), cut);
      } else if (k < 2u) {
        let m = (corner(first, shape) + corner(first + 1u, shape)) * 0.5;
        p = m + (p - m) * mix(1.0, 0.95 / @{COVER}, cut);
      }
    }
#endif
  }
#endif
#endif
  let t = p.y / shape.scale.w;
  p *= vec3f(size.x, size.y, size.x);
  let yaw = yawOf(i.what);
  let cs = cos(yaw);
  let sn = sin(yaw);
  p = rotY(p, cs, sn);
  let phase = f32((c.y >> 16u) & 255u) / 255.0;
  let flex = f32(c.y >> 24u) / 255.0;
  let tc = clamp(t, 0.0, 1.1);
  let rel = i.rel + swayed(p, tc, unpack2x16float(i.bend), flex, phase, frame.time);

  var o: VOut;
#if SHADOW
  o.pos = cascade.viewProj * vec4f(rel - cascade.sunDir * (shape.size.x * size.x * 1.15 * U.cascadeSoft[cascade.index]), 1.0);
#else
  let old = i.rel + swayed(p, tc, unpack2x16float(i.bendOld), flex, phase, frame.time - frame.dt) + frame.camDelta;
  let at = vec4f(curve(rel), 1.0);
  o.pos = frame.viewProj * at;
  o.cur = (frame.viewProjNoJitter * at).xyw;
  o.old = (frame.prevViewProj * vec4f(curve(old), 1.0)).xyw;
  o.rel = rel;
  o.open = rotY(oct(unpack4x8snorm(c.z).xy), cs, sn);
  let duv = vec2f(f32(c.w & 255u), f32((c.w >> 8u) & 255u));
  let tri = f32(vi / 3u);
  // Foliage tiles are at true scale, every triangle shows another piece. Bark runs around the stem.
  o.uv = select((duv * 0.01 + vec2f(fract(tri * 0.7548777), fract(tri * 0.5698403)) * 3.0) * shape.size.z,
                vec2f(duv.x / 127.5 * 2.0, p.y * shape.size.w), kind == 1u);
#if CARDS
  if (twig) {
    // Four different cards per layer: side by side for triangles, two by two for kites. Kept off the borders between them.
    let pick = (vi / select(3u, 6u, shape.sprig.z > 0.5)) * 7u + 3u * v;
    let q = card * 0.985 + 0.0075;
    o.uv = select(vec2f((q.x + f32(pick & 3u)) * 0.25, q.y), (q + vec2f(f32(pick & 1u), f32((pick >> 1u) & 1u))) * 0.5, shape.sprig.z > 0.5);
  }
  o.cut = cut;
#endif
  o.light = vec4f(f32((c.z >> 16u) & 255u), f32(c.z >> 24u), f32(c.w >> 24u), 0.0) / 255.0;
  o.light.w = t;
  o.info = vec3u(i.what, i.look, kind);
#endif
  return o;
}

#if !SHADOW
@fragment fn fs(in: VOut) -> GBuffer {
#if CARDS
  let g = cross(dpdx(in.rel), dpdy(in.rel));      // normal of the flat triangle, either side
#endif
  let shape = variants[in.info.x & 15u];
  let kind = in.info.z;
  let wood = kind == 1u;
  let layer = u32(select(shape.low.w, shape.high.w, wood));
#if CARDS
  let twig = kind == 0u && (@{LEVEL}u != 1u || (in.info.x & 15u) >= 9u);
  var d = textureSampleBias(detailTex, tiles, in.uv, select(layer, u32(@{CARD}), twig), frame.mipBias);
  if (twig) {
    // Up close the gaps of a twig are holes, further away they are painted dark, which looks the same and draws faster.
    let gap = mix(0.10, 1.0, d.b) / (0.10 + 0.90 * @{COVER});
    d.r *= mix(gap, 1.0, in.cut);
  }
#else
  let d = textureSampleBias(detailTex, tiles, in.uv, layer, frame.mipBias);
#endif
#if HOLES
  if (dithered(in.pos.xy, (in.info.x >> 16u) & 255u)) { discard; return GBuffer(); }
#if CARDS
  if (twig && d.b < in.cut * (0.35 + 0.25 * ign(in.pos.xy + 11.0, frame.index))) { discard; return GBuffer(); }
#endif
#endif
  var albedo: vec3f;
  let ramp = in.light.y;
  if (kind == 0u) {
    var lo = shape.low.rgb;
    var hi = shape.high.rgb;
    if ((in.info.x & 16u) != 0u) { lo = vec3f(0.085, 0.066, 0.052); hi = vec3f(0.175, 0.130, 0.098); }
    albedo = mix(lo, hi, saturate1(ramp + (d.g - 0.5) * 0.8)) * tintOf(in.info.y);
  } else if (wood) {
    albedo = shape.bark.rgb * (0.55 + 0.9 * ramp) * (1.0 + (d.g - 0.5) * vec3f(0.7, 0.0, -0.7));
  } else if (kind == 2u) {
    albedo = vec3f(0.118, 0.076, 0.045) * (0.65 + 0.7 * ramp);
  } else {
    albedo = vec3f(0.125, 0.100, 0.080) * (0.6 + 0.8 * ramp);
  }
#if NEAR
  albedo *= shape.nearGain.rgb * (2.0 * d.r);
#else
  albedo *= shape.gains[@{LEVEL}].rgb * (2.0 * d.r);
#endif

  let open = normalize(in.open);
  let l = frame.sunDir;
  let dist = length(in.rel);
  let phase = f32(in.info.x >> 24u) / 510.0;
  let nl = dot(open, l);
  let stand = standLight(in.light.w, f32(in.info.y >> 24u) / 255.0 * 1.2);
  // Where the shadow maps are fine enough they show the crown's own shadow, further out the stored cone takes over.
  var coarse = 1.0;
  for (var i = 0u; i < 4u; i++) {
    if (U.cascadeTexel[i] > 0.0 && dist < U.cascadeEnd[i]) { coarse = U.cascadeSoft[i]; break; }
  }
  let far = smoothstep(0.8, 1.0, dist / max(U.cascadeEnd.w, 1.0));
  let own = mix(1.0, crownSun(nl, in.light.x, phase), 0.60 + 0.40 * coarse);
  // A spray of twigs is a flat thing: up close each one is bright or dark by the way it is turned. On average that is `phase`.
  var shine = select(phase, max(nl, 0.0), wood);
#if CARDS
  if (twig) {
    let c = dot(g, l) / max(length(g), 1e-12) * -sign(dot(g, in.rel));
    shine = mix(phase, select(-0.30 * c, 0.70 * c, c > 0.0) + 0.03, 0.75 * (1.0 - smoothstep(18.0, 60.0, dist)));
  }
#endif
  let direct = shine * own * mix(1.0, stand.y, far);
  let sky = select(crownSky(in.light.x), in.light.x, wood) * stand.x;
  return packCrown(albedo, open, direct, sky, velocityOf(in.cur, in.old));
}
#endif
